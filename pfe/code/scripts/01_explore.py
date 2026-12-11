"""Étape 1 – Exploration des jeux figés face au modèle testé (aucun GPU nécessaire).

    python scripts/01_explore.py --config configs/base.yaml configs/models/biomistral_awq.yaml

Mesure, sur train + val par défaut (le jeu de test n'est pas regardé) :
- longueur des documents en tokens du modèle, et part qui tient dans la fenêtre ;
- part des patients dont le prompt complet (types de documents retenus) tient dans la fenêtre ;
- remplissage de chaque champ de structured_abstract (n évaluable par métrique) ;
- valeurs réelles des modes d'entrée / sortie et des unités de durée : servent à compléter
  evaluation.mode_vocab dans base.yaml.
Sorties : <paths.outputs>/explore/<model_id>/ (summary.md, documents.csv, patients.csv, modes.csv)
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import mlflow
import pandas as pd

from pfe.config import load_config, set_seed
from pfe.data import load_split, serialize_documents
from pfe.llm_client import TokenCounter
from pfe.tracking import numeric_only, setup_mlflow


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", nargs="+", required=True, help="base.yaml puis le YAML du modèle")
    p.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(*args.config)
    set_seed(cfg["seed"])
    model, gen = cfg["model"], cfg["generation"]
    out: Path = cfg["paths"]["outputs"] / "explore" / model["id"]
    out.mkdir(parents=True, exist_ok=True)

    records = [r for s in args.splits for r in load_split(cfg, s)]
    counter = TokenCounter(model["tokenizer"])
    prompt_tpl = Path(gen["prompt_file"]).read_text(encoding="utf-8")
    overhead = counter.count_prompt(prompt_tpl.format(documents=""))
    budget = model["max_model_len"] - gen["max_tokens"]
    doc_types = cfg["data"].get("doc_types")

    doc_rows, pat_rows = [], []
    modes: Counter = Counter()
    for r in records:
        for d in r.documents:
            doc_rows.append({"patient_id": r.patient_id, "specialty": r.specialty, "type": d["type"],
                             "mots": len(d["text"].split()), "tokens": counter.count_text(d["text"])})
        source = serialize_documents(r, doc_types)
        n_prompt = counter.count_prompt(prompt_tpl.format(documents=source)) if source else None
        los = r.reference.get("length_of_stay") or {}
        pat_rows.append({"patient_id": r.patient_id, "specialty": r.specialty,
                         "a_document_retenu": bool(source), "tokens_prompt": n_prompt,
                         "tient_fenetre": n_prompt is not None and n_prompt <= budget,
                         **{f"ref_{f}": f in r.reference_fields for f in cfg["data"]["reference_fields"]}})
        modes[("entree", r.reference.get("admission_mode"))] += 1
        modes[("sortie", r.reference.get("discharge_mode"))] += 1
        modes[("unite_duree", los.get("unit") if isinstance(los, dict) else None)] += 1

    docs = pd.DataFrame(doc_rows)
    pats = pd.DataFrame(pat_rows)
    mode_df = pd.DataFrame([{"champ": k[0], "valeur": k[1], "n": v} for k, v in modes.most_common()])
    docs["tient_seul"] = docs["tokens"] + overhead <= budget
    by_type = docs.groupby("type").agg(
        n=("tokens", "size"), mots_median=("mots", "median"), tokens_median=("tokens", "median"),
        tokens_p90=("tokens", lambda s: s.quantile(0.9)), tokens_max=("tokens", "max"),
        pct_tient=("tient_seul", lambda s: 100 * s.mean())).round(1).sort_values("n", ascending=False)
    fill = (100 * pats.filter(like="ref_").mean()).round(1)
    metrics = {
        "n_patients": len(pats),
        "cout_fixe_prompt_tokens": overhead,
        "budget_entree_tokens": budget,
        "tokens_par_mot": round(docs["tokens"].sum() / max(docs["mots"].sum(), 1), 2),
        "pct_patients_avec_document_retenu": round(100 * pats["a_document_retenu"].mean(), 1),
        "pct_patients_tient_fenetre": round(100 * pats["tient_fenetre"].mean(), 1),
        **{f"pct_{k}": v for k, v in fill.items()},
    }

    docs.to_csv(out / "documents.csv", index=False)
    pats.to_csv(out / "patients.csv", index=False)
    mode_df.to_csv(out / "modes.csv", index=False)
    summary = "\n\n".join([
        f"# Exploration – {model['id']} ({' + '.join(args.splits)})",
        "\n".join(f"- {k} : {v}" for k, v in metrics.items()),
        f"## Par type de document (fenêtre {model['max_model_len']}, sortie {gen['max_tokens']})\n"
        + by_type.to_markdown(),
        "## Valeurs des modes et unités de durée (pour compléter evaluation.mode_vocab)\n"
        + mode_df.head(60).to_markdown(index=False),
    ])
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)

    setup_mlflow(cfg, "explore")
    with mlflow.start_run(run_name=f"explore__{model['id']}"):
        mlflow.log_metrics(numeric_only(metrics))
        mlflow.log_artifacts(str(out))


if __name__ == "__main__":
    main()
