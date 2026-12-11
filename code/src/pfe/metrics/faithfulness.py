"""Fidélité au document source : nombres et codes non sourcés, vérification des faits (MiniCheck)."""
from __future__ import annotations

import re
from typing import Any

from pfe.metrics.fields import code_norm, codes_in_text

NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def extract_numbers(text: str) -> set[str]:
    """Nombres d'un texte, virgule décimale normalisée en point."""
    return {m.replace(",", ".") for m in NUMBER_RE.findall(text or "")}


def prediction_text(pred: dict[str, Any]) -> str:
    """Texte libre de la sortie. La durée est exclue : elle peut être calculée à partir des dates."""
    items = pred.get("diagnostic_principal", []) + pred.get("acte_principal", [])
    return " ".join(
        [i.get("description") or "" for i in items]
        + [pred.get("mode_entree") or "", pred.get("mode_sortie") or "", pred.get("synthese") or ""]
        + list(pred.get("antecedents", [])) + list(pred.get("traitements_sortie", []))
    )


def unsourced_numbers(pred: dict[str, Any], source: str) -> list[str]:
    """Nombres de la sortie absents du texte source : indicateur d'hallucination."""
    return sorted(extract_numbers(prediction_text(pred)) - extract_numbers(source))


def predicted_codes(pred: dict[str, Any]) -> set[str]:
    items = pred.get("diagnostic_principal", []) + pred.get("acte_principal", [])
    return {code_norm(i.get("code")) for i in items} - {""}


def unsourced_codes(pred: dict[str, Any], source: str) -> list[str]:
    """Codes CIM-10 / CCAM de la sortie absents du texte source : codes inventés."""
    return sorted(predicted_codes(pred) - codes_in_text(source))


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_RE.split(text or "") if len(s.strip()) > 3]


def faithfulness_row(pred: dict[str, Any], source: str) -> dict[str, Any]:
    """Métriques de fidélité calculables sans modèle."""
    numbers = extract_numbers(prediction_text(pred))
    bad_numbers = unsourced_numbers(pred, source)
    codes = predicted_codes(pred)
    bad_codes = unsourced_codes(pred, source)
    return {
        "n_nombres": len(numbers),
        "n_nombres_non_sources": len(bad_numbers),
        "nombres_non_sources": ", ".join(bad_numbers),
        "aucun_nombre_invente": len(bad_numbers) == 0,
        "n_codes": len(codes),
        "n_codes_non_sources": len(bad_codes),
        "codes_non_sources": ", ".join(bad_codes),
        # None si le modèle n'a donné aucun code : rien à vérifier.
        "aucun_code_invente": (len(bad_codes) == 0) if codes else None,
    }


class MiniCheckScorer:
    """Vérifie chaque phrase de la synthèse contre le document (Tang et al., EMNLP 2024).

    Modèle entraîné surtout en anglais : sa fiabilité en français doit être mesurée
    (comparaison avec les annotations humaines de 04_validate_judge.py).
    API du paquet `minicheck` écrite de mémoire : à vérifier dans son README.
    """

    def __init__(self, model_name: str, cache_dir: str) -> None:
        from minicheck.minicheck import MiniCheck

        self.scorer = MiniCheck(model_name=model_name, cache_dir=cache_dir)

    def score(self, document: str, claims: list[str]) -> list[float]:
        """Probabilité (0-1) que chaque affirmation soit confirmée par le document."""
        if not claims:
            return []
        _labels, probs, _, _ = self.scorer.score(docs=[document] * len(claims), claims=claims)
        return [float(p) for p in probs]

    def synthese_row(self, source: str, synthese: str, threshold: float = 0.5) -> dict[str, Any]:
        sentences = split_sentences(synthese)
        probs = self.score(source, sentences)
        if not probs:
            return {"minicheck_pct_phrases": None, "minicheck_min": None}
        supported = sum(p >= threshold for p in probs)
        return {"minicheck_pct_phrases": round(supported / len(probs), 3),
                "minicheck_min": round(min(probs), 3)}
