"""Étape 0 – Séparation figée de PARHAF en train / val / test (aucun GPU nécessaire).

À lancer UNE fois, avant toute génération :
    python scripts/00_prepare_data.py --config configs/base.yaml

Sorties dans paths.splits :
    train.jsonl, val.jsonl, test.jsonl   un patient par ligne (documents + référence + spécialité)
    manifest.json                        seed, version du jeu, effectifs, empreintes SHA-256
Les fichiers existants ne sont jamais écrasés sans --force : le jeu de test doit rester le même
pendant tout le projet.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pfe.config import load_config, set_seed
from pfe.data import SPLIT_NAMES, build_records, load_parhaf, stratified_split, write_split


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", nargs="+", default=["configs/base.yaml"], help="Fichier(s) YAML")
    p.add_argument("--force", action="store_true", help="Écraser une séparation existante")
    return p.parse_args()


def field_coverage(records: list, fields: list[str]) -> dict[str, float]:
    """% de patients dont chaque champ de référence est rempli (n évaluable par métrique)."""
    if not records:
        return {f: 0.0 for f in fields}
    counts = Counter(f for r in records for f in r.reference_fields)
    return {f: round(100 * counts[f] / len(records), 1) for f in fields}


def main() -> None:
    args = parse_args()
    cfg = load_config(*args.config)
    set_seed(cfg["seed"])
    split_dir: Path = cfg["paths"]["splits"]

    manifest_path = split_dir / "manifest.json"
    if manifest_path.exists() and not args.force:
        sys.exit(f"Séparation déjà présente dans {split_dir}. Utiliser --force pour la refaire "
                 "(déconseillé une fois les expériences commencées).")

    print(f"Chargement de {cfg['data']['dataset']} ...")
    ds, commit = load_parhaf(cfg)
    if cfg["data"].get("revision") is None:
        print(f"ATTENTION : data.revision est null. Pour figer la version, mettre dans base.yaml :\n"
              f"  revision: {commit}")

    records, excluded = build_records(ds, cfg)
    print(f"Patients : {len(ds)} | retenus : {len(records)} | exclus : {dict(excluded)}")

    s = cfg["splits"]
    splits = stratified_split(records, s["ratios"], cfg["seed"], s["min_group_size"])

    files: dict[str, dict] = {}
    fields: list[str] = cfg["data"]["reference_fields"]
    for name in SPLIT_NAMES:
        path = split_dir / f"{name}.jsonl"
        digest = write_split(splits[name], path)
        files[name] = {
            "path": path.name,
            "n_patients": len(splits[name]),
            "sha256": digest,
            "specialties": dict(sorted(Counter(r.specialty for r in splits[name]).items())),
            "reference_coverage_pct": field_coverage(splits[name], fields),
        }

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": cfg["seed"],
        "dataset": cfg["data"]["dataset"],
        "hf_split": cfg["data"]["split"],
        "revision_requested": cfg["data"].get("revision"),
        "revision_commit": commit,
        "require_reference": cfg["data"]["require_reference"],
        "reference_fields": fields,
        "splits_config": s,
        "n_source": len(ds),
        "n_kept": len(records),
        "excluded": dict(excluded),
        "files": files,
        "python": platform.python_version(),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    for name in SPLIT_NAMES:
        f = files[name]
        print(f"{name:5s} : {f['n_patients']:5d} patients | couverture (%) {f['reference_coverage_pct']}")
    print(f"Manifest : {manifest_path}")


if __name__ == "__main__":
    main()
