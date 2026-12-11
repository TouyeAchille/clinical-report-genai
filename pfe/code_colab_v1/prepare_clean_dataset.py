"""Préparation d'un dataset PARHAF nettoyé et optimisé pour l'évaluation (étape 2b / MLflow).

Sorties dans <output_dir>/clean_dataset/ :
  - parhaf_clean_eval.jsonl : lignes filtrées avec uniquement les champs utiles à l'évaluation
  - parhaf_clean_eval_stats.json : bilan du filtrage et couverture des champs
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from typing import Any

from common import (
    TokenCounter,
    iter_documents,
    load_config,
    load_parhaf,
    normalize_abstract,
    output_dir,
    serialize_documents,
    set_seed,
)

CIM10_RE = re.compile(r"\b[A-Z]\d{2}(?:\.?\d{1,2})?\b")
CCAM_RE = re.compile(r"\b[A-Z]{4}\d{3}\b")


def clean_text(text: str) -> str:
    """Supprime les espaces multiples et lignes vides parasites sans altérer le sens médical."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def norm_code(code: str | None) -> str:
    return re.sub(r"[^A-Z0-9]", "", (code or "").upper())


def extract_codes(text: str) -> set[str]:
    upper = text.upper()
    return {norm_code(c) for c in CIM10_RE.findall(upper) + CCAM_RE.findall(upper)}


def clean_reference(raw_abstract: dict[str, Any] | None) -> dict[str, Any]:
    """Normalise `structured_abstract` et retire les entrées vides."""
    abs_norm = normalize_abstract(raw_abstract)

    diags = [
        {
            "code": (d.get("code") or "").strip() or None,
            "description": clean_text(d.get("description") or ""),
        }
        for d in abs_norm["primary_diagnosis"]
        if (d.get("description") or "").strip() or (d.get("code") or "").strip()
    ]
    actes = [
        {
            "code": (a.get("code") or "").strip() or None,
            "description": clean_text(a.get("description") or ""),
        }
        for a in abs_norm["primary_procedure"]
        if (a.get("description") or "").strip() or (a.get("code") or "").strip()
    ]

    admission = clean_text(abs_norm["admission_mode"] or "") or None
    discharge = clean_text(abs_norm["discharge_mode"] or "") or None

    los = abs_norm["length_of_stay"] or {}
    los_clean = (
        {"value": los["value"], "unit": (los.get("unit") or "jours").strip()}
        if los.get("value") is not None
        else None
    )

    return {
        "primary_diagnosis": diags,
        "primary_procedure": actes,
        "admission_mode": admission,
        "discharge_mode": discharge,
        "length_of_stay": los_clean,
    }


def count_filled_fields(ref: dict[str, Any]) -> int:
    """Compte combien des cinq rubriques de `structured_abstract` sont renseignées."""
    return sum([
        bool(ref["primary_diagnosis"]),
        bool(ref["primary_procedure"]),
        ref["admission_mode"] is not None,
        ref["discharge_mode"] is not None,
        ref["length_of_stay"] is not None,
    ])


# ==============================================================================
# [ZONE ÉVALUATION 1] – Règles d'éligibilité d'un dossier pour l'évaluation
# Ajuste ces critères selon le niveau d'exigence voulu avant de relancer evaluate.
# ==============================================================================
def is_evaluable_record(
    ref: dict[str, Any],
    source_text: str,
    prompt_tokens: int,
    input_budget: int,
    min_filled_fields: int = 3,
    require_code_in_source: bool = False,
) -> tuple[bool, str]:
    """Vérifie si une ligne possède un `structured_abstract` exploitable et évaluables."""
    if not source_text:
        return False, "document_vide"
    if prompt_tokens > input_budget:
        return False, "depassement_contexte"
    if not ref["primary_diagnosis"]:
        return False, "sans_diagnostic_principal"
    if count_filled_fields(ref) < min_filled_fields:
        return False, f"moins_de_{min_filled_fields}_champs"

    # Optionnel : n'évaluer que les dossiers où le code CIM-10/CCAM figure dans le CRH
    if require_code_in_source:
        src_codes = extract_codes(source_text)
        ref_codes = {
            norm_code(item["code"])
            for item in ref["primary_diagnosis"] + ref["primary_procedure"]
            if item.get("code")
        }
        if not (ref_codes & src_codes):
            return False, "code_absent_du_texte"

    return True, "ok"


# ==============================================================================
# [ZONE ÉVALUATION 2] – Construction de l'enregistrement minimal pour evaluate()
# Ne conserve que les endroits nécessaires à la génération et à l'évaluation.
# ==============================================================================
def build_eval_record(
    patient: dict[str, Any],
    source_text: str,
    ref: dict[str, Any],
    prompt_tokens: int,
) -> dict[str, Any]:
    src_codes = extract_codes(source_text)
    diag_codes = {norm_code(d["code"]) for d in ref["primary_diagnosis"] if d.get("code")}
    acte_codes = {norm_code(a["code"]) for a in ref["primary_procedure"] if a.get("code")}

    return {
        "patient_id": patient["id"],
        "specialty": patient["specialty"],
        # 1. Entrées strictes du modèle et de mlflow.genai.evaluate()
        "inputs": {
            "patient_id": patient["id"],
            "specialty": patient["specialty"],
            "documents": source_text,
        },
        # 2. Vérité terrain nettoyée (ground truth)
        "expectations": {
            k: v for k, v in ref.items() if v not in (None, [])
        },
        # 3. Métadonnées utiles pour filtrer ou pondérer les métriques après coup
        "eval_meta": {
            "prompt_tokens": prompt_tokens,
            "n_champs_reference": count_filled_fields(ref),
            "diag_code_dans_source": bool(diag_codes & src_codes),
            "acte_code_dans_source": bool(acte_codes & src_codes),
            # Emplacements réservés pour tes futures annotations ou sous-groupes :
            "split_eval": "test",          # ex. "val" / "test" / "gold_review"
            "poids_eval": 1.0,             # ex. surpondérer les cas complexes
            "notes_evaluation": None,      # ex. remarque après relecture manuelle
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--min-fields", type=int, default=3,
                        help="Nombre minimal de champs renseignés dans structured_abstract (1 à 5)")
    parser.add_argument("--require-code-in-source", action="store_true",
                        help="Ne garder que les lignes dont le code CIM-10/CCAM est écrit dans le texte")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    s2 = cfg["step2"]

    out_dir = output_dir(cfg, "clean_dataset")
    out_jsonl = out_dir / "parhaf_clean_eval.jsonl"
    out_stats = out_dir / "parhaf_clean_eval_stats.json"

    counter = TokenCounter(cfg["model"]["tokenizer"])
    input_budget = cfg["model"]["max_model_len"] - s2["max_tokens"]
    ds = load_parhaf(cfg)

    reasons: Counter[str] = Counter()
    field_presence: Counter[str] = Counter()
    kept_records: list[dict[str, Any]] = []

    for patient in ds:
        docs = [d for d in iter_documents(patient) if d["type"] in s2["doc_types"]]
        if not docs:
            reasons["aucun_doc_type_attendu"] += 1
            continue

        source_text = clean_text(serialize_documents(patient, s2["doc_types"]))
        prompt = s2["prompt"].format(documents=source_text)
        prompt_tokens = counter.count_prompt(prompt)
        ref = clean_reference(patient.get("structured_abstract"))

        ok, reason = is_evaluable_record(
            ref=ref,
            source_text=source_text,
            prompt_tokens=prompt_tokens,
            input_budget=input_budget,
            min_filled_fields=args.min_fields,
            require_code_in_source=args.require_code_in_source,
        )
        reasons[reason] += 1
        if not ok:
            continue

        for k in ("primary_diagnosis", "primary_procedure", "admission_mode", "discharge_mode", "length_of_stay"):
            if ref[k] not in (None, []):
                field_presence[k] += 1

        kept_records.append(build_eval_record(patient, source_text, ref, prompt_tokens))

    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in kept_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n_kept = len(kept_records)
    stats = {
        "total_patients_bruts": len(ds),
        "patients_retenus": n_kept,
        "taux_conservation_pct": round(100 * n_kept / max(len(ds), 1), 1),
        "repartition_filtrage": dict(reasons),
        "couverture_champs_retenus_pct": {
            k: round(100 * v / max(n_kept, 1), 1) for k, v in field_presence.items()
        },
        "avec_diag_code_dans_source": sum(
            1 for r in kept_records if r["eval_meta"]["diag_code_dans_source"]
        ),
    }
    out_stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"Dataset nettoyé écrit dans : {out_jsonl}")


if __name__ == "__main__":
    main()