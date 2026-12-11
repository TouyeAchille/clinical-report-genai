"""Métriques d'évaluation et agrégation avec intervalles de confiance.

Convention : une métrique par patient vaut True/False (ou un nombre), ou None quand elle
n'est pas applicable (ex. champ absent de la référence). Les None sont exclus des taux,
et le nombre de patients évaluables (n) est toujours reporté.
"""
from __future__ import annotations

import math
from typing import Any, Iterable


def is_missing(value: Any) -> bool:
    """None ou NaN (pandas remplace None par NaN dans les colonnes numériques)."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Intervalle de confiance de Wilson à 95 % d'une proportion (fiable même près de 0 ou 1)."""
    if n == 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def rate_with_ci(values: Iterable[Any]) -> dict[str, float | int | None]:
    """Taux (%) d'une métrique binaire, avec IC de Wilson à 95 % et effectif."""
    vals = [bool(v) for v in values if not is_missing(v)]
    n = len(vals)
    if n == 0:
        return {"pct": None, "ic_bas": None, "ic_haut": None, "n": 0}
    k = sum(vals)
    lo, hi = wilson_ci(k, n)  # type: ignore[misc]
    return {"pct": round(100 * k / n, 1), "ic_bas": round(100 * lo, 1), "ic_haut": round(100 * hi, 1), "n": n}


def mean_stats(values: Iterable[Any]) -> dict[str, float | int | None]:
    """Moyenne d'une métrique continue (similarité, note du juge...) et effectif."""
    vals = [float(v) for v in values if not is_missing(v)]
    if not vals:
        return {"moyenne": None, "n": 0}
    return {"moyenne": round(sum(vals) / len(vals), 3), "n": len(vals)}
