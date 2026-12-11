"""Robustesse : sortie JSON valide, dépassements de contexte, patients sans document."""
from __future__ import annotations

from collections import Counter
from typing import Any

# Statuts écrits par scripts/02_generate.py
STATUSES: tuple[str, ...] = (
    "ok",                        # JSON conforme à ResumeSejour
    "invalid_output",            # sortie non conforme au schéma (souvent coupée à max_tokens)
    "skipped_context_overflow",  # prompt trop long pour la fenêtre : pas de troncature silencieuse
    "skipped_no_document",       # aucun document des types demandés pour ce patient
)


def status_rates(records: list[dict[str, Any]]) -> dict[str, float | int]:
    """Répartition des statuts (%) sur tous les patients du run, et taux de JSON valide.

    `pct_json_valide` est calculé sur les patients réellement envoyés au modèle
    (ok + invalid_output) : c'est la robustesse du modèle, pas de la fenêtre.
    """
    counts = Counter(r.get("status") for r in records)
    n = len(records)
    out: dict[str, float | int] = {"n_patients": n}
    for s in STATUSES:
        out[f"pct_{s}"] = round(100 * counts[s] / n, 1) if n else 0.0
    called = counts["ok"] + counts["invalid_output"]
    out["n_appels_modele"] = called
    out["pct_json_valide"] = round(100 * counts["ok"] / called, 1) if called else 0.0
    return out
