"""Étape 2b – Évaluation de la baseline (CPU par défaut, GPU uniquement si enable_llm_judge: true).

Métriques :
  1. statuts : JSON valide, sortie invalide, dépassement de contexte ;
  2. taux de complétude des champs renseignés dans structured_abstract (Field Coverage) ;
  3. score BLEU par champ (NLTK) et F1 sur les lemmes médicaux (spaCy) ;
  4. exactitude par champ face à structured_abstract (codes, libellés, modes, durée) ;
  5. nombres et codes CIM-10 / CCAM non sourcés (anti-hallucination) ;
  6. optionnel : LLM-as-a-Judge LangChain (exactitude médicale + absence d'hallucination) ;
  7. décision automatique par rapport au seuil cible (95 %) -> fine-tuning.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from typing import Any

import mlflow
import nltk
import pandas as pd
import spacy
from mlflow.entities import Feedback
from mlflow.genai import scorer
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rapidfuzz import fuzz

from common import extract_numbers, load_config, normalize_text, output_dir, read_jsonl
from mlflow_tracking import backup_mlflow, find_run_id, setup_mlflow

CIM10_RE = re.compile(r"\b[A-Z]\d{2}(?:\.?\d{1,2})?\b")
CCAM_RE = re.compile(r"\b[A-Z]{4}\d{3}\b")
MEDICAL_POS_TAGS = {"NOUN", "ADJ", "PROPN"}

nltk.download("punkt", quiet=True)
try:
    NLP = spacy.load("fr_core_news_sm")
except OSError:
    from spacy.cli import download
    download("fr_core_news_sm")
    NLP = spacy.load("fr_core_news_sm")


def code_norm(code: str | None) -> str:
    return re.sub(r"[^A-Z0-9]", "", (code or "").upper())


def codes_in_text(text: str) -> set[str]:
    upper = text.upper()
    return {code_norm(c) for c in CIM10_RE.findall(upper) + CCAM_RE.findall(upper)}


def best_similarity(refs: list[str], preds: list[str]) -> float | None:
    """Similarité lexicale maximale (0-1) entre libellés de référence et prédits."""
    refs = [r for r in refs if r]
    if not refs:
        return None
    preds = [p for p in preds if p]
    if not preds:
        return 0.0
    return max(fuzz.token_set_ratio(normalize_text(r), normalize_text(p)) for r in refs for p in preds) / 100


def code_match(refs: list[dict], preds: list[dict], n_chars: int | None = None) -> bool | None:
    """Vrai si un code prédit égale un code de référence (option : n premiers caractères)."""
    cut = (lambda c: c[:n_chars]) if n_chars else (lambda c: c)
    ref_codes = {cut(code_norm(r.get("code"))) for r in refs} - {""}
    if not ref_codes:
        return None
    pred_codes = {cut(code_norm(p.get("code"))) for p in preds} - {""}
    return bool(ref_codes & pred_codes)


def clean_tokens_bleu(text: str) -> list[str]:
    """Nettoie ponctuation et balises avant tokenisation pour le score BLEU."""
    cleaned = re.sub(r'[\{\}\[\]"\':;,.!?()/\\_-]+', " ", text.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.split() if cleaned else []


def extract_medical_lemmas(text: str) -> set[str]:
    """Extrait les lemmes des noms, adjectifs et noms propres médicaux (hors mots vides)."""
    doc = NLP(text.lower())
    return {
        tok.lemma_.strip()
        for tok in doc
        if tok.pos_ in MEDICAL_POS_TAGS
        and not tok.is_stop
        and not tok.is_punct
        and len(tok.lemma_.strip()) > 1
    }


def compute_field_coverage_and_nlp(ref: dict[str, Any], pred: dict[str, Any]) -> dict[str, float | None]:
    """Calcule Field Coverage, BLEU par champ et F1 lemmes spaCy sur les champs renseignés."""
    los = ref.get("length_of_stay") or {}
    checks = [
        (bool(ref.get("primary_diagnosis")), bool(pred.get("diagnostic_principal"))),
        (bool(ref.get("primary_procedure")), bool(pred.get("acte_principal"))),
        (bool((ref.get("admission_mode") or "").strip()), bool((pred.get("mode_entree") or "").strip())),
        (bool((ref.get("discharge_mode") or "").strip()), bool((pred.get("mode_sortie") or "").strip())),
        (los.get("value") is not None, pred.get("duree_sejour_jours") is not None),
    ]
    applicable = [has_p for has_r, has_p in checks if has_r]
    coverage = (sum(applicable) / len(applicable)) if applicable else None

    # Paires textuelles non vides (référence vs prédiction) pour BLEU et F1 spaCy
    ref_diag_txt = " ".join(r.get("description") or "" for r in ref.get("primary_diagnosis") or []).strip()
    pred_diag_txt = " ".join(p.get("description") or "" for p in pred.get("diagnostic_principal") or []).strip()
    ref_acte_txt = " ".join(r.get("description") or "" for r in ref.get("primary_procedure") or []).strip()
    pred_acte_txt = " ".join(p.get("description") or "" for p in pred.get("acte_principal") or []).strip()

    text_pairs = [
        (ref_diag_txt, pred_diag_txt),
        (ref_acte_txt, pred_acte_txt),
        ((ref.get("admission_mode") or "").strip(), (pred.get("mode_entree") or "").strip()),
        ((ref.get("discharge_mode") or "").strip(), (pred.get("mode_sortie") or "").strip()),
    ]
    valid_pairs = [(r, p) for r, p in text_pairs if r and p]

    if not valid_pairs:
        return {
            "taux_completude_champs": round(coverage, 3) if coverage is not None else None,
            "bleu_moyen": 0.0 if applicable else None,
            "spacy_lemme_f1": 0.0 if applicable else None,
        }

    smooth = SmoothingFunction().method1
    bleu_vals: list[float] = []
    f1_vals: list[float] = []

    for r_txt, p_txt in valid_pairs:
        r_toks = clean_tokens_bleu(r_txt)
        p_toks = clean_tokens_bleu(p_txt)
        if r_toks and p_toks:
            bleu_vals.append(float(sentence_bleu([r_toks], p_toks, smoothing_function=smooth)))

        r_lem = extract_medical_lemmas(r_txt)
        p_lem = extract_medical_lemmas(p_txt)
        if r_lem and p_lem:
            inter = len(r_lem & p_lem)
            prec = inter / len(p_lem)
            rec = inter / len(r_lem)
            f1_vals.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
        elif not r_lem and not p_lem:
            f1_vals.append(1.0)
        else:
            f1_vals.append(0.0)

    return {
        "taux_completude_champs": round(coverage, 3) if coverage is not None else None,
        "bleu_moyen": round(sum(bleu_vals) / len(bleu_vals), 3) if bleu_vals else 0.0,
        "spacy_lemme_f1": round(sum(f1_vals) / len(f1_vals), 3) if f1_vals else 0.0,
    }


def evaluate_record(rec: dict[str, Any], threshold: float) -> dict[str, Any]:
    ref, pred, source = rec["reference"], rec["prediction"], rec["source_text"]
    row: dict[str, Any] = {"patient_id": rec["patient_id"], "specialty": rec["specialty"]}

    row.update(compute_field_coverage_and_nlp(ref, pred))

    for name, ref_key, pred_key in [("diag", "primary_diagnosis", "diagnostic_principal"),
                                    ("acte", "primary_procedure", "acte_principal")]:
        refs, preds = ref[ref_key], pred[pred_key]
        row[f"{name}_code_exact"] = code_match(refs, preds)
        row[f"{name}_code_3car"] = code_match(refs, preds, n_chars=3)
        row[f"{name}_sim"] = best_similarity([r.get("description") for r in refs],
                                             [p.get("description") for p in preds])

    row["entree_sim"] = best_similarity([ref["admission_mode"]], [pred["mode_entree"]])
    row["sortie_sim"] = best_similarity([ref["discharge_mode"]], [pred["mode_sortie"]])

    los = ref.get("length_of_stay") or {}
    if los.get("value") is not None and str(los.get("unit") or "").lower().startswith("j"):
        diff = None if pred["duree_sejour_jours"] is None else abs(pred["duree_sejour_jours"] - los["value"])
        row["duree_exacte"] = diff == 0
        row["duree_plus_moins_1"] = diff is not None and diff <= 1
    else:
        row["duree_exacte"] = row["duree_plus_moins_1"] = None

    pred_text = " ".join(
        [i["description"] for i in pred["diagnostic_principal"] + pred["acte_principal"]]
        + [pred["mode_entree"] or "", pred["mode_sortie"] or "", pred["synthese"]]
        + pred["antecedents"] + pred["traitements_sortie"]
    )
    numbers = extract_numbers(pred_text)
    unsourced = sorted(numbers - extract_numbers(source))
    row["n_nombres"], row["n_nombres_non_sources"] = len(numbers), len(unsourced)
    row["nombres_non_sources"] = ", ".join(unsourced)

    pred_codes = {code_norm(i["code"]) for i in pred["diagnostic_principal"] + pred["acte_principal"]} - {""}
    bad_codes = sorted(pred_codes - codes_in_text(source))
    row["n_codes"], row["n_codes_non_sources"] = len(pred_codes), len(bad_codes)
    row["codes_non_sources"] = ", ".join(bad_codes)

    row["latence_s"] = rec.get("latency_s")
    row["tokens_entree"] = rec.get("usage", {}).get("input_tokens")
    row["tokens_sortie"] = rec.get("usage", {}).get("output_tokens")
    row["a_relire"] = bool(
        unsourced or bad_codes or row["diag_code_exact"] is False
        or (row["diag_sim"] is not None and row["diag_sim"] < threshold)
    )
    return row


def run_llm_as_a_judge(ok_records: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Évalue un échantillon avec LangChain (labeled_score_string + labeled_criteria)."""
    from langchain.evaluation import load_evaluator
    from langchain_openai import ChatOpenAI

    s2 = cfg["step2"]
    max_samples = int(s2.get("judge_max_samples", 50))
    sample = (
        random.Random(cfg["seed"]).sample(ok_records, k=min(max_samples, len(ok_records)))
        if len(ok_records) > max_samples else ok_records
    )

    judge_llm = ChatOpenAI(
        model=cfg["model"]["name"],
        base_url=cfg["model"]["base_url"],
        api_key="EMPTY",
        temperature=0.0,
        max_tokens=256,
    )

    score_eval = load_evaluator(
        "labeled_score_string",
        llm=judge_llm,
        criteria={
            "exactitude_medicale": (
                "Le résumé JSON prédit restitue-t-il fidèlement les diagnostics, actes et informations "
                "cliniques présents dans la référence sans omission majeure ?"
            )
        },
    )
    halluc_eval = load_evaluator(
        "labeled_criteria",
        llm=judge_llm,
        criteria={
            "absence_hallucination": (
                "La prédiction ne contient-elle aucune information clinique inventée ou absente "
                "du document source et de la référence ?"
            )
        },
    )

    acc_scores: list[float] = []
    no_halluc_scores: list[float] = []

    for rec in sample:
        ref_filtered = {k: v for k, v in rec["reference"].items() if v not in (None, [], "")}
        if not ref_filtered:
            continue
        ref_str = json.dumps(ref_filtered, ensure_ascii=False)
        pred_str = json.dumps(rec["prediction"], ensure_ascii=False)
        src_str = rec["source_text"][:2000]
        try:
            r1 = score_eval.evaluate_strings(prediction=pred_str, reference=ref_str, input=src_str)
            if r1.get("score") is not None:
                acc_scores.append(float(r1["score"]) / 10.0)
            r2 = halluc_eval.evaluate_strings(prediction=pred_str, reference=ref_str, input=src_str)
            if r2.get("score") is not None:
                no_halluc_scores.append(float(r2["score"]))
        except Exception as err:
            print(f"AVERTISSEMENT LLM-as-a-Judge ({rec['patient_id']}) : {err}")

    return {
        "judge_n_evalues": len(acc_scores),
        "judge_exactitude_pct": round(100 * sum(acc_scores) / len(acc_scores), 1) if acc_scores else None,
        "judge_sans_hallucination_pct": (
            round(100 * sum(no_halluc_scores) / len(no_halluc_scores), 1) if no_halluc_scores else None
        ),
    }


def rate(series: pd.Series) -> float | None:
    """Moyenne (en %) en ignorant les cas non applicables (None)."""
    s = series.dropna().astype(float)
    return None if s.empty else round(100 * s.mean(), 1)


# ------------------------------------------------------------------ MLflow GenAI
_THRESHOLD = {"value": 0.70}
_SCORE_KEYS = [
    "taux_completude_champs", "bleu_moyen", "spacy_lemme_f1",
    "diag_code_exact", "diag_code_3car", "diag_sim", "acte_code_exact", "acte_sim",
    "entree_sim", "sortie_sim", "duree_exacte", "duree_plus_moins_1",
]


@scorer
def metriques_patient(inputs: dict, outputs: Any, expectations: dict) -> list[Feedback]:
    """Mêmes métriques que le CSV, une colonne par métrique dans l'interface MLflow."""
    if not isinstance(outputs, dict):
        return [Feedback(name="json_valide", value=0.0, rationale="Sortie non conforme au schéma ou coupée")]
    reference = {
        "primary_diagnosis": [], "primary_procedure": [], "admission_mode": None,
        "discharge_mode": None, "length_of_stay": None, **(expectations or {}),
    }
    rec = {
        "patient_id": inputs["patient_id"], "specialty": inputs["specialty"],
        "reference": reference, "prediction": outputs, "source_text": inputs["documents"],
    }
    row = evaluate_record(rec, _THRESHOLD["value"])
    feedbacks = [Feedback(name="json_valide", value=1.0)]
    for key in _SCORE_KEYS:
        if row[key] is not None:
            feedbacks.append(Feedback(name=key, value=float(row[key])))
    feedbacks += [
        Feedback(name="nombres_non_sources", value=row["n_nombres_non_sources"],
                 rationale=row["nombres_non_sources"] or "aucun"),
        Feedback(name="codes_non_sources", value=row["n_codes_non_sources"],
                 rationale=row["codes_non_sources"] or "aucun"),
        Feedback(name="a_relire", value=float(row["a_relire"])),
    ]
    return feedbacks


def log_to_mlflow(cfg: dict[str, Any], records: list[dict[str, Any]], summary: dict[str, Any],
                  out_files: list[str]) -> None:
    """Ajoute l'évaluation au run de la génération (ou en crée un s'il n'existe pas)."""
    s2 = cfg["step2"]
    exp_id = setup_mlflow(cfg, "step2")
    run_id = find_run_id(exp_id, s2["run_name"])
    with mlflow.start_run(run_id=run_id, run_name=None if run_id else s2["run_name"]):
        mlflow.log_metrics({
            k: float(v) for k, v in summary.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        })
        if "decision_finetuning" in summary:
            mlflow.set_tag("decision_finetuning", summary["decision_finetuning"])
        for f in out_files:
            mlflow.log_artifact(f)

        called = [r for r in records if r["status"] in ("ok", "invalid_output")]
        if not called:
            return
        data = [{
            "inputs": {"patient_id": r["patient_id"], "specialty": r["specialty"],
                       "documents": r["source_text"]},
            "outputs": r["prediction"] if r["status"] == "ok" else r.get("raw_output", ""),
            "expectations": {k: v for k, v in r["reference"].items() if v is not None},
        } for r in called]
        _THRESHOLD["value"] = s2["similarity_threshold"]
        try:
            mlflow.genai.evaluate(data=data, scorers=[metriques_patient])
        except Exception as err:
            print(f"AVERTISSEMENT : vue par patient non créée ({type(err).__name__}: {err})")


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    s2 = cfg["step2"]
    out = output_dir(cfg, "step2")
    records = read_jsonl(out / f"{s2['run_name']}.jsonl")
    if not records:
        raise SystemExit("Aucun résultat : lancer step2_generate.py d'abord.")

    statuses = pd.Series([r["status"] for r in records]).value_counts()
    ok = [r for r in records if r["status"] == "ok"]
    df = pd.DataFrame([evaluate_record(r, s2["similarity_threshold"]) for r in ok])
    df.to_csv(out / f"{s2['run_name']}_par_patient.csv", index=False)

    n = len(records)
    summary: dict[str, Any] = {
        "run_name": s2["run_name"],
        "n_patients": n,
        "pct_json_valide": round(100 * statuses.get("ok", 0) / n, 1),
        "pct_sortie_invalide": round(100 * statuses.get("invalid_output", 0) / n, 1),
        "pct_depassement_contexte": round(100 * statuses.get("skipped_context_overflow", 0) / n, 1),
    }
    if not df.empty:
        summary.update({
            "taux_completude_pct": rate(df["taux_completude_champs"]),
            "bleu_moyen": round(df["bleu_moyen"].dropna().mean(), 3) if df["bleu_moyen"].notna().any() else None,
            "spacy_lemme_f1_moyen": (
                round(df["spacy_lemme_f1"].dropna().mean(), 3) if df["spacy_lemme_f1"].notna().any() else None
            ),
            "diag_code_exact_pct": rate(df["diag_code_exact"]),
            "diag_code_3car_pct": rate(df["diag_code_3car"]),
            "diag_sim_moyenne": round(df["diag_sim"].dropna().mean(), 3) if df["diag_sim"].notna().any() else None,
            "acte_code_exact_pct": rate(df["acte_code_exact"]),
            "acte_sim_moyenne": round(df["acte_sim"].dropna().mean(), 3) if df["acte_sim"].notna().any() else None,
            "entree_sim_moyenne": round(df["entree_sim"].dropna().mean(), 3) if df["entree_sim"].notna().any() else None,
            "sortie_sim_moyenne": round(df["sortie_sim"].dropna().mean(), 3) if df["sortie_sim"].notna().any() else None,
            "duree_exacte_pct": rate(df["duree_exacte"]),
            "duree_plus_moins_1_pct": rate(df["duree_plus_moins_1"]),
            "pct_nombres_non_sources": round(100 * df["n_nombres_non_sources"].sum() / max(df["n_nombres"].sum(), 1), 1),
            "pct_codes_non_sources": round(100 * df["n_codes_non_sources"].sum() / max(df["n_codes"].sum(), 1), 1),
            "latence_moyenne_s": round(df["latence_s"].mean(), 2),
            "latence_p90_s": round(df["latence_s"].quantile(0.9), 2),
            "tokens_entree_moyen": round(df["tokens_entree"].mean(), 1),
            "tokens_sortie_moyen": round(df["tokens_sortie"].mean(), 1),
            "n_a_relire": int(df["a_relire"].sum()),
        })

        if s2.get("enable_llm_judge", False):
            print(f"Lancement LLM-as-a-Judge sur max {s2.get('judge_max_samples', 50)} patients...")
            summary.update(run_llm_as_a_judge(ok, cfg))

        ft_threshold = float(s2.get("finetuning_threshold", 95.0))
        comp_ok = (summary["taux_completude_pct"] or 0.0) >= ft_threshold
        f1_ok = ((summary["spacy_lemme_f1_moyen"] or 0.0) * 100) >= ft_threshold
        needs_ft = not (comp_ok and f1_ok)
        summary["seuil_finetuning_pct"] = ft_threshold
        summary["besoin_finetuning"] = int(needs_ft)
        summary["decision_finetuning"] = "fine-tuning_requis" if needs_ft else "seuil_atteint"

    (out / f"{s2['run_name']}_resume.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    out_files = [str(out / f"{s2['run_name']}_resume.json")]
    if not df.empty:
        out_files.append(str(out / f"{s2['run_name']}_par_patient.csv"))
    log_to_mlflow(cfg, records, summary, out_files)
    backup_mlflow(cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    main(parser.parse_args().config)