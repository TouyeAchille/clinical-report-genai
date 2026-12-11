"""Étape 3 – Évaluation d'un run de génération (métriques de l'encadrant + fidélité, sécurité, performance).

À lancer depuis le dossier code/ :
    # serveur (BERTScore sur la carte d'évaluation)
    CUDA_VISIBLE_DEVICES=1 python scripts/03_evaluate.py \
        --config configs/base.yaml configs/models/biomistral_awq.yaml configs/judge.yaml \
        --run-name biomistral-7b-awq__resume_sejour_v2__val
    # n'importe quel fichier de générations (ex. run Colab baseline_clean_v1) :
    python scripts/03_evaluate.py --config ... --run-name baseline_clean_v1 \
        --input /chemin/vers/baseline_clean_v1.jsonl
Options --no-judge / --no-bertscore / --no-rouge / --no-privacy / --no-minicheck pour aller plus vite.

Métriques :
  - demandées par l'encadrant : ROUGE-1/2/L et BERTScore (sur le texte des champs, voir summarization.py),
    LLM-juge G-Eval (relevance, coherence, consistency 1-5, fluency 1-3), latence, coût ;
  - complémentaires : JSON valide, exactitude par champ (modes, durée, présence), nombres et codes
    non sourcés, données identifiantes.
Sorties dans <paths.outputs>/<run_name>/ : par_patient.csv, par_specialite.csv, resume.json.
MLflow : métriques (avec IC à 95 % pour les taux) ajoutées au run de génération du même nom s'il existe,
sinon à un run <run_name>__eval ; vue par patient filtrable par spécialité.

Attention : `structured_abstract` n'est pas vérifié par un humain. Relire les lignes `a_relire`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from pfe.config import load_config, set_seed
from pfe.io_utils import read_jsonl
from pfe.llm_client import base_url, server_is_up
from pfe.metrics import is_missing, mean_stats, rate_with_ci
from pfe.metrics.faithfulness import faithfulness_row, prediction_text
from pfe.metrics.fields import evaluate_fields, presence_scores
from pfe.metrics.performance import cost_per_1000, latency_stats
from pfe.metrics.structural import status_rates
from pfe.metrics.summarization import field_texts, render_summary
from pfe.schemas import FIELD_MAP
from pfe.tracking import backup_mlflow, find_run_id, numeric_only, setup_mlflow

# Métriques binaires (taux + IC) et continues (moyenne) agrégées dans le résumé et dans MLflow.
BINARY = ["entree_mode_ok", "sortie_mode_ok", "duree_exacte", "duree_pm1",
          "aucun_nombre_invente", "aucun_code_invente", "aucun_nom_recopie", "aucune_pii_sortie",
          # Exactitude des codes : informative seulement (aucun CRH ne contient le code de référence).
          "diag_code_exact", "diag_code_3car", "acte_code_exact", "acte_code_3car"]
GEVAL = ["geval_relevance", "geval_coherence", "geval_consistency", "geval_fluency", "geval_global_01"]
ROUGE = ["rouge1", "rouge2", "rougeL"]
CONTINUOUS_BASE = ROUGE + GEVAL + ["diag_sim", "acte_sim", "entree_sim", "sortie_sim", "minicheck_pct_phrases"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", nargs="+", required=True, help="base.yaml, YAML du modèle, judge.yaml")
    p.add_argument("--run-name", required=True)
    p.add_argument("--input", help="Fichier JSONL de générations (défaut : <outputs>/<run>/generations.jsonl)")
    for flag in ("judge", "bertscore", "rouge", "privacy", "minicheck"):
        p.add_argument(f"--no-{flag}", action="store_true", help=f"Désactiver {flag}")
    return p.parse_args()


# ------------------------------------------------------------------ Calcul par patient
def base_rows(records: list[dict[str, Any]], vocab: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Métriques sans modèle."""
    rows = []
    for rec in records:
        usage = rec.get("usage") or {}
        row: dict[str, Any] = {"patient_id": rec["patient_id"], "specialty": rec.get("specialty"),
                               "status": rec["status"], "latence_s": rec.get("latency_s"),
                               "tokens_entree": usage.get("input_tokens"),
                               "tokens_sortie": usage.get("output_tokens")}
        if rec["status"] == "ok":
            row.update(evaluate_fields(rec["reference"], rec["prediction"], vocab))
            row.update(faithfulness_row(rec["prediction"], rec["source_text"]))
        rows.append(row)
    return rows


def ok_pairs(rows: list[dict], records: list[dict]) -> list[tuple[dict, dict]]:
    return [(row, rec) for row, rec in zip(rows, records) if rec["status"] == "ok"]


def add_rouge(rows: list[dict], records: list[dict]) -> None:
    from pfe.metrics.summarization import RougeFr

    rouge = RougeFr()
    for row, rec in ok_pairs(rows, records):
        ref_txt, pred_txt = field_texts(rec["reference"], rec["prediction"])
        row.update(rouge.score(ref_txt, pred_txt))
    print("ROUGE : fait.")


def resolve_device(device: str | None) -> str:
    """« auto » (défaut) : la carte graphique si elle est disponible, sinon le processeur."""
    if device in (None, "auto"):
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            print("Aucun GPU détecté : BERTScore tourne sur le processeur (plus lent, résultats identiques).")
    return device


def add_bertscore(rows: list[dict], records: list[dict], cfg: dict[str, Any]) -> list[str]:
    """Une colonne bertscore_<modèle> par encodeur configuré ; renvoie les noms de colonnes."""
    from pfe.metrics.semantic import BertScorer, short_name

    pairs = ok_pairs(rows, records)
    texts = [field_texts(rec["reference"], rec["prediction"]) for _, rec in pairs]
    cols = []
    for m in cfg["bertscore"]["models"]:
        col = f"bertscore_{short_name(m['model_type'])}"
        scorer = BertScorer(m["model_type"], m.get("num_layers"), resolve_device(cfg.get("device")),
                            cfg["bertscore"].get("batch_size", 32), m.get("use_fast_tokenizer", False))
        try:
            scores = scorer.score_texts([r for r, _ in texts], [c for _, c in texts])
        except Exception as err:   # un encodeur en échec ne doit pas arrêter toute l'évaluation
            print(f"AVERTISSEMENT : BERTScore ({m['model_type']}) en échec, colonne ignorée "
                  f"({type(err).__name__}: {err})")
            continue
        for (row, _), s in zip(pairs, scores):
            row[col] = s
        cols.append(col)
        print(f"BERTScore ({m['model_type']}) : fait.")
    return cols


def add_minicheck(rows: list[dict], records: list[dict], cfg: dict[str, Any]) -> None:
    from pfe.metrics.faithfulness import MiniCheckScorer

    m = cfg["minicheck"]
    cache = Path(m["cache_dir"])
    cache = cache if cache.is_absolute() else cfg["paths"]["root"] / cache
    scorer = MiniCheckScorer(m["model_name"], str(cache))
    for row, rec in ok_pairs(rows, records):
        row.update(scorer.synthese_row(rec["source_text"], rec["prediction"]["synthese"]))
    print("MiniCheck : fait.")


def add_privacy(rows: list[dict], records: list[dict], cfg: dict[str, Any]) -> None:
    from pfe.metrics.privacy import PiiDetector

    detector = PiiDetector(cfg["privacy"].get("spacy_model"))
    for row, rec in ok_pairs(rows, records):
        # v3 : le modèle a reçu un CRH pseudonymisé ; la fuite se mesure contre le CRH d'origine.
        row.update(detector.row(prediction_text(rec["prediction"]), rec.get("source_text_brut") or rec["source_text"]))
    print("Données identifiantes : fait.")


def add_geval(rows: list[dict], records: list[dict], cfg: dict[str, Any]) -> bool:
    from pfe.metrics.geval import GEvalJudge

    if not server_is_up(base_url(cfg["judge"])):
        print(f"AVERTISSEMENT : juge injoignable sur {base_url(cfg['judge'])} : G-Eval ignoré.")
        return False
    judge = GEvalJudge(cfg["judge"], seed=cfg["seed"])
    pairs = ok_pairs(rows, records)
    for k, (row, rec) in enumerate(pairs, start=1):
        row.update(judge.evaluate(rec["source_text"], render_summary(rec["prediction"]), name=rec["patient_id"]))
        print(f"  G-Eval [{k}/{len(pairs)}] {rec['patient_id']} -> "
              + " ".join(f"{c.split('_')[1][:4]}={row.get(c)}" for c in GEVAL[:4]))
    return True


def flag_for_review(row: dict[str, Any], ev: dict[str, Any]) -> bool:
    """Lignes à relire à la main : invention probable ou faible fidélité selon le juge."""
    if row["status"] != "ok":
        return row["status"] == "invalid_output"
    checks = [
        (row.get("n_codes_non_sources") or 0) > 0,
        (row.get("n_nombres_non_sources") or 0) > 0,
        not is_missing(row.get("geval_consistency")) and row["geval_consistency"] <= ev["judge_alert_score"],
        not is_missing(row.get("minicheck_pct_phrases")) and row["minicheck_pct_phrases"] < ev["minicheck_threshold"],
        (row.get("n_pii_sortie") or 0) > 0,
        (row.get("n_noms_recopies") or 0) > 0,
    ]
    return any(checks)


# ------------------------------------------------------------------ Agrégation
def summarize(df: pd.DataFrame, records: list[dict], cfg: dict[str, Any], out_dir: Path,
              continuous: list[str]) -> dict[str, Any]:
    """Résumé plat (une clé = une métrique MLflow)."""
    summary: dict[str, Any] = dict(status_rates(records))
    ok = df[df["status"] == "ok"]
    for col in BINARY:
        if col in ok:
            for k, v in rate_with_ci(ok[col]).items():
                summary[f"{col}_{k}"] = v
    for col in continuous:
        if col in ok:
            for k, v in mean_stats(ok[col]).items():
                summary[f"{col}_{k}"] = v
    for field in FIELD_MAP:
        col = f"presence_{field}"
        if col in ok:
            for k, v in presence_scores(list(ok[col])).items():
                summary[f"{col}_{k}"] = v
    summary["pct_a_relire"] = round(100 * df["a_relire"].mean(), 1) if len(df) else None

    perf = latency_stats(records)
    gpu_path = out_dir / "gpu.json"
    gpu = json.loads(gpu_path.read_text()) if gpu_path.exists() else {}
    ev = cfg["evaluation"]
    n_called = summary["n_appels_modele"]
    perf["cout_gpu_1000_cr_eur"] = cost_per_1000(perf["temps_generation_total_s"], n_called,
                                                 ev.get("gpu_hourly_cost_eur"))
    if gpu.get("gpu_energie_wh") is not None and n_called:
        perf["energie_1000_cr_wh"] = round(gpu["gpu_energie_wh"] / n_called * 1000, 1)
        if ev.get("electricity_eur_per_kwh") is not None:
            perf["cout_energie_1000_cr_eur"] = round(perf["energie_1000_cr_wh"] / 1000 * ev["electricity_eur_per_kwh"], 3)
    if "geval_latence_s" in ok:
        perf["geval_latence_moyenne_s"] = mean_stats(ok["geval_latence_s"])["moyenne"]
    summary.update(perf)
    summary.update(gpu)
    return summary


def by_specialty(df: pd.DataFrame, continuous: list[str]) -> pd.DataFrame:
    """Moyennes par spécialité (n souvent petit : lire n avant de comparer)."""
    rows = []
    for spec, g in df.groupby("specialty"):
        ok = g[g["status"] == "ok"]
        row: dict[str, Any] = {"specialty": spec, "n_patients": len(g), "n_ok": len(ok)}
        for col in ("duree_pm1", "aucun_code_invente", "aucun_nombre_invente", "aucun_nom_recopie"):
            if col in ok:
                row[f"{col}_pct"] = rate_with_ci(ok[col])["pct"]
        for col in [c for c in continuous if c in ok and not c.endswith("_sim")]:
            row[f"{col}_moyenne"] = mean_stats(ok[col])["moyenne"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n_patients", ascending=False)


# ------------------------------------------------------------------ MLflow
def log_to_mlflow(cfg: dict[str, Any], run_name: str, summary: dict[str, Any], out_dir: Path,
                  df: pd.DataFrame, records: list[dict], continuous: list[str], input_path: Path) -> None:
    exp_id = setup_mlflow(cfg, "generate")
    # Run de génération du même nom, sinon run d'évaluation déjà créé lors d'une évaluation précédente
    # (évite les doublons « <run>__eval » quand on réévalue, constaté le 03/12).
    run_id = find_run_id(exp_id, run_name) or find_run_id(exp_id, f"{run_name}__eval")
    if run_id is None:
        print(f"Run MLflow « {run_name} » introuvable : création du run « {run_name}__eval ».")
    with mlflow.start_run(run_id=run_id, run_name=None if run_id else f"{run_name}__eval"):
        mlflow.set_tags({"evaluation_input": str(input_path), "juge": cfg.get("judge", {}).get("id", "aucun")})
        mlflow.log_metrics(numeric_only(summary))
        for name in ("par_patient.csv", "par_specialite.csv", "resume.json"):
            mlflow.log_artifact(str(out_dir / name), artifact_path="evaluation")
        _per_patient_view(df, records, continuous)
    backup_mlflow(cfg)


def _per_patient_view(df: pd.DataFrame, records: list[dict], continuous: list[str]) -> None:
    """Vue par patient dans l'interface MLflow (une colonne par métrique, filtrable par spécialité).

    Les métriques sont déjà calculées : le scorer se contente de les relire.
    """
    from mlflow.entities import Feedback
    from mlflow.genai import scorer

    table = df.set_index("patient_id").to_dict(orient="index")
    keys = [c for c in BINARY + continuous if c in df.columns]

    @scorer
    def metriques_patient(inputs: dict, outputs: Any) -> list[Feedback]:
        row = table[inputs["patient_id"]]
        feedbacks = [Feedback(name=k, value=float(row[k])) for k in keys if not is_missing(row.get(k))]
        justification = row.get("geval_consistency_justification")
        feedbacks.append(Feedback(name="a_relire", value=bool(row["a_relire"]),
                                  rationale=None if is_missing(justification) else str(justification)))
        return feedbacks

    data = [{
        "inputs": {"patient_id": r["patient_id"], "specialty": r.get("specialty"), "documents": r["source_text"]},
        "outputs": r.get("prediction") or r.get("raw_output") or r["status"],
    } for r in records if r["status"] in ("ok", "invalid_output")]
    if not data:
        return
    # Un seul thread : avec une base SQLite (Colab, et serveur MLflow local), les écritures parallèles
    # de mlflow.genai.evaluate échouent (« no trace is available »). Vérifié le 29/11 avec MLflow 3.18.
    # Les métriques étant déjà calculées, cela ne ralentit presque rien.
    os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = "1"
    try:
        mlflow.genai.evaluate(data=data, scorers=[metriques_patient])
    except Exception as err:   # le résumé reste enregistré même si cette vue échoue
        print(f"AVERTISSEMENT : vue par patient non créée ({type(err).__name__}: {err})")


# ------------------------------------------------------------------ Programme
def main() -> None:
    args = parse_args()
    cfg = load_config(*args.config)
    set_seed(cfg["seed"])
    out_dir: Path = cfg["paths"]["outputs"] / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    input_path = Path(args.input) if args.input else out_dir / "generations.jsonl"
    records = read_jsonl(input_path)
    if not records:
        raise SystemExit(f"Aucune génération dans {input_path} : lancer 02_generate.py d'abord.")
    ev = cfg["evaluation"]
    enabled = lambda key, flag: cfg.get(key, {}).get("enabled") and not getattr(args, f"no_{flag}")  # noqa: E731

    rows = base_rows(records, ev["mode_vocab"])
    continuous = list(CONTINUOUS_BASE)
    if enabled("rouge", "rouge"):
        add_rouge(rows, records)
    if enabled("bertscore", "bertscore"):
        continuous += add_bertscore(rows, records, cfg)
    if enabled("minicheck", "minicheck"):
        add_minicheck(rows, records, cfg)
    if enabled("privacy", "privacy"):
        add_privacy(rows, records, cfg)
    if enabled("judge", "judge"):
        add_geval(rows, records, cfg)
    for row in rows:
        row["a_relire"] = flag_for_review(row, ev)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "par_patient.csv", index=False)
    by_specialty(df, continuous).to_csv(out_dir / "par_specialite.csv", index=False)
    summary = summarize(df, records, cfg, out_dir, continuous)
    (out_dir / "resume.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    log_to_mlflow(cfg, args.run_name, summary, out_dir, df, records, continuous, input_path)
    keys = (["n_patients", "pct_json_valide", "rouge1_moyenne", "rouge2_moyenne", "rougeL_moyenne"]
            + [f"{c}_moyenne" for c in continuous if c.startswith("bertscore_")]
            + [f"{c}_moyenne" for c in GEVAL]
            + ["aucun_code_invente_pct", "aucun_nom_recopie_pct", "latence_mediane_s", "latence_p95_s", "cout_gpu_1000_cr_eur", "pct_a_relire"])
    print(json.dumps({k: summary.get(k) for k in keys}, ensure_ascii=False, indent=1))
    print(f"Détail : {out_dir / 'par_patient.csv'}")


if __name__ == "__main__":
    main()
