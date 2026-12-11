"""Étape 4 – Validation du LLM-juge et de la référence par annotation humaine.

1) Préparer ~50 lignes à annoter (réparties par spécialité) à partir d'un run évalué :
    python scripts/04_validate_judge.py --config configs/base.yaml configs/judge.yaml \
        --run-name <run> --make-template --n 50
   -> data/annotations/<run>__annotations.csv  (à remplir)
   -> data/annotations/<run>__a_lire.md        (documents, référence et sortie de chaque patient)

2) Remplir le CSV sans regarder les notes du juge : relevance, coherence, consistency de 1 à 5,
   fluency de 1 à 3 (mêmes consignes que le juge : prompts/geval_*.txt) ; oui/non pour la référence. Puis :
    python scripts/04_validate_judge.py --config configs/base.yaml configs/judge.yaml --run-name <run>

Mesures :
- accord juge / humain par critère : kappa de Cohen pondéré (quadratique), accord exact et à ±1 ;
- taux d'erreur de structured_abstract par champ (plafond des scores atteignables).
Le juge n'est utilisable sur tout le jeu que si kappa >= judge.kappa_min pour chaque critère.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import mlflow
import pandas as pd

from pfe.config import load_config, set_seed
from pfe.io_utils import read_jsonl
from pfe.metrics import rate_with_ci
from pfe.metrics.geval import CRITERIA, SCALES
from pfe.metrics.summarization import render_summary
from pfe.tracking import backup_mlflow, numeric_only, setup_mlflow

REF_CHECKS = ["ref_diag_correcte", "ref_acte_correcte", "ref_modes_corrects", "ref_duree_correcte"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", nargs="+", required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--make-template", action="store_true")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--input", help="JSONL des générations si différent de <outputs>/<run>/generations.jsonl")
    return p.parse_args()


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Tourniquet entre spécialités : chaque spécialité est représentée avant d'en doubler une."""
    rng = random.Random(seed)
    queues = []
    for _, g in sorted(df.groupby("specialty"), key=lambda kv: kv[0]):
        ids = sorted(g["patient_id"])
        rng.shuffle(ids)
        queues.append(ids)
    picked: list[str] = []
    while len(picked) < n and any(queues):
        for q in queues:
            if q and len(picked) < n:
                picked.append(q.pop())
    return df[df["patient_id"].isin(picked)].sort_values(["specialty", "patient_id"])


def make_template(cfg: dict, run: str, n: int, input_path: str | None = None) -> None:
    out_dir: Path = cfg["paths"]["outputs"] / run
    df = pd.read_csv(out_dir / "par_patient.csv")
    sample = stratified_sample(df[df["status"] == "ok"], n, cfg["seed"])
    ann_dir: Path = cfg["paths"]["annotations"]
    ann_dir.mkdir(parents=True, exist_ok=True)
    csv_path = ann_dir / f"{run}__annotations.csv"
    if csv_path.exists():
        raise SystemExit(f"{csv_path} existe déjà : il n'est jamais écrasé (protège les annotations).")

    template = sample[["patient_id", "specialty"]].copy()
    for c in CRITERIA:
        template[f"{c}_humain"] = ""
    for c in REF_CHECKS:
        template[c] = ""           # oui / non / na
    template["annotateur"] = ""
    template["commentaire"] = ""
    template.to_csv(csv_path, index=False)

    gen_path = Path(input_path) if input_path else out_dir / "generations.jsonl"
    by_id = {r["patient_id"]: r for r in read_jsonl(gen_path)}
    parts = [f"# Annotation – {run}\n\nNoter SANS regarder les notes du juge (par_patient.csv). "
             "Consignes : prompts/geval_*.txt (relevance, coherence, consistency 1-5 ; fluency 1-3).\n"]
    for pid in template["patient_id"]:
        r = by_id[pid]
        parts.append("\n".join([
            f"---\n## {pid} ({r['specialty']})",
            "### Documents\n```\n" + r["source_text"] + "\n```",
            "### Référence (structured_abstract)\n```json\n"
            + json.dumps(r["reference"], ensure_ascii=False, indent=1) + "\n```",
            "### Résumé à noter (tel que vu par le juge)\n```\n" + render_summary(r["prediction"]) + "\n```",
        ]))
    (ann_dir / f"{run}__a_lire.md").write_text("\n\n".join(parts), encoding="utf-8")
    print(f"À remplir : {csv_path}\nÀ lire     : {ann_dir / f'{run}__a_lire.md'}")


def agreement(human: list[int], judge: list[int], scale: int = 5) -> dict[str, float | int | None]:
    from sklearn.metrics import cohen_kappa_score

    n = len(human)
    if n < 2:
        return {"n": n, "kappa_quadratique": None, "accord_exact_pct": None, "accord_pm1_pct": None}
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kappa = float(cohen_kappa_score(human, judge, weights="quadratic", labels=list(range(1, scale + 1))))
    # Kappa indéfini (NaN) quand toutes les notes sont identiques d'un côté : pas de variance à expliquer.
    # Dans ce cas, élargir l'échantillon ou se fier à l'accord exact.
    return {
        "n": n,
        "kappa_quadratique": None if kappa != kappa else round(kappa, 3),
        "accord_exact_pct": round(100 * sum(h == j for h, j in zip(human, judge)) / n, 1),
        "accord_pm1_pct": round(100 * sum(abs(h - j) <= 1 for h, j in zip(human, judge)) / n, 1),
    }


def validate(cfg: dict, run: str) -> None:
    # sep=None : accepte les virgules et les points-virgules (Excel en français enregistre avec « ; »).
    ann = pd.read_csv(cfg["paths"]["annotations"] / f"{run}__annotations.csv", sep=None, engine="python")
    print(f"{len(ann)} lignes d'annotation lues.")
    pred = pd.read_csv(cfg["paths"]["outputs"] / run / "par_patient.csv")
    df = ann.merge(pred, on=["patient_id", "specialty"], how="left")

    results: dict[str, float | int | None] = {}
    verdict_ok = True
    for c in CRITERIA:
        pair = df[[f"{c}_humain", f"geval_{c}"]].apply(pd.to_numeric, errors="coerce").dropna()
        a = agreement(pair[f"{c}_humain"].astype(int).tolist(), pair[f"geval_{c}"].astype(int).tolist(), SCALES[c])
        for k, v in a.items():
            results[f"{c}_{k}"] = v
        kappa = a["kappa_quadratique"]
        verdict_ok &= kappa is not None and kappa >= cfg["judge"]["kappa_min"]
        print(f"{c:11s} n={a['n']:3d}  kappa={kappa}  exact={a['accord_exact_pct']} %  ±1={a['accord_pm1_pct']} %")

    print("\nTaux d'erreur de la référence (structured_abstract) :")
    for c in REF_CHECKS:
        vals = df[c].astype(str).str.strip().str.lower()
        errors = [v == "non" for v in vals if v in ("oui", "non")]
        r = rate_with_ci(errors)
        for k, v in r.items():
            results[f"{c}_erreur_{k}"] = v
        print(f"  {c:20s} erreur {r['pct']} % [IC {r['ic_bas']}-{r['ic_haut']}] (n={r['n']})")

    results["juge_valide"] = verdict_ok
    print(f"\nJuge utilisable sur tout le jeu : {'OUI' if verdict_ok else 'NON'} "
          f"(seuil kappa {cfg['judge']['kappa_min']})")

    setup_mlflow(cfg, "judge")
    with mlflow.start_run(run_name=f"validation__{run}"):
        mlflow.set_tags({"run_evalue": run, "juge": cfg["judge"]["id"]})
        mlflow.log_metrics(numeric_only(results))
        mlflow.log_artifact(str(cfg["paths"]["annotations"] / f"{run}__annotations.csv"))
    backup_mlflow(cfg)


def main() -> None:
    args = parse_args()
    cfg = load_config(*args.config)
    set_seed(cfg["seed"])
    if args.make_template:
        make_template(cfg, args.run_name, args.n, args.input)
    else:
        validate(cfg, args.run_name)


if __name__ == "__main__":
    main()
