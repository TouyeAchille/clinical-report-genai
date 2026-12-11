"""Métriques traditionnelles de résumé : ROUGE (Lin, 2004) et BERTScore (Zhang et al., 2019).

Texte de référence (décision du 29/11, option a) : `structured_abstract` ne contient pas de résumé
rédigé. On compare donc les VALEURS des champs de la référence à celles des mêmes champs de la sortie,
mises bout à bout. Choix assumés, à rappeler dans le rapport :
- seuls les champs remplis dans la référence sont comparés (on ne pénalise pas un champ que l'expert
  n'a pas renseigné) ;
- les libellés de champ (« Diagnostic : ») ne sont PAS écrits : ils seraient communs aux deux textes
  et gonfleraient artificiellement ROUGE ;
- les codes CIM-10 / CCAM sont exclus : ils ne figurent jamais dans les CRH (décision du 29/11).
"""
from __future__ import annotations

import re
from typing import Any

WORD_RE = re.compile(r"\w+", re.UNICODE)


class FrenchTokenizer:
    """Découpage en mots qui garde les accents.

    Le découpage par défaut de `rouge-score` supprime tout caractère hors [a-z0-9] :
    « décès » devient « d c s ». Vérifié le 29/11 sur rouge-score installé.
    """

    def tokenize(self, text: str) -> list[str]:
        return WORD_RE.findall((text or "").lower())


def _labels(items: list[dict] | None) -> list[str]:
    return [i.get("description") or "" for i in items or [] if (i.get("description") or "").strip()]


def field_texts(reference: dict[str, Any], prediction: dict[str, Any]) -> tuple[str, str]:
    """(texte de référence, texte prédit) construits sur les champs remplis dans la référence."""
    ref_parts: list[str] = []
    pred_parts: list[str] = []

    for ref_key, pred_key in (("primary_diagnosis", "diagnostic_principal"),
                              ("primary_procedure", "acte_principal")):
        ref_labels = _labels(reference.get(ref_key))
        if ref_labels:
            ref_parts += ref_labels
            pred_parts += _labels(prediction.get(pred_key))
    for ref_key, pred_key in (("admission_mode", "mode_entree"), ("discharge_mode", "mode_sortie")):
        if reference.get(ref_key):
            ref_parts.append(str(reference[ref_key]))
            if prediction.get(pred_key):
                pred_parts.append(str(prediction[pred_key]))
    los = reference.get("length_of_stay")
    if isinstance(los, dict) and los.get("value") is not None and str(los.get("unit") or "j").lower().startswith("j"):
        ref_parts.append(f"{los['value']} jours")
        if prediction.get("duree_sejour_jours") is not None:
            pred_parts.append(f"{prediction['duree_sejour_jours']} jours")
    return " ; ".join(ref_parts), " ; ".join(pred_parts)


class RougeFr:
    """ROUGE-1, ROUGE-2, ROUGE-L (F-mesure), comme le cookbook OpenAI, avec découpage français."""

    VARIANTS = ("rouge1", "rouge2", "rougeL")

    def __init__(self) -> None:
        from rouge_score import rouge_scorer

        self.scorer = rouge_scorer.RougeScorer(list(self.VARIANTS), tokenizer=FrenchTokenizer())

    def score(self, reference: str, candidate: str) -> dict[str, float | None]:
        """None si la référence est vide ; 0 si la sortie est vide (rien de retrouvé)."""
        if not reference.strip():
            return {v: None for v in self.VARIANTS}
        if not candidate.strip():
            return {v: 0.0 for v in self.VARIANTS}
        s = self.scorer.score(reference, candidate)   # (cible, prédiction)
        return {v: round(s[v].fmeasure, 4) for v in self.VARIANTS}


def render_summary(prediction: dict[str, Any]) -> str:
    """Résumé lisible soumis au juge : champs + synthèse, sans les codes."""
    def join(items: list) -> str:
        return ", ".join(x for x in items if x) or "non renseigné"

    lines = [
        f"Diagnostic principal : {join(_labels(prediction.get('diagnostic_principal')))}",
        f"Acte principal : {join(_labels(prediction.get('acte_principal')))}",
        f"Mode d'entrée : {prediction.get('mode_entree') or 'non renseigné'}",
        f"Mode de sortie : {prediction.get('mode_sortie') or 'non renseigné'}",
        "Durée du séjour : " + (f"{prediction['duree_sejour_jours']} jours"
                                if prediction.get("duree_sejour_jours") is not None else "non renseignée"),
        f"Antécédents : {join(list(prediction.get('antecedents') or []))}",
        f"Traitements de sortie : {join(list(prediction.get('traitements_sortie') or []))}",
        f"Synthèse : {prediction.get('synthese') or ''}",
    ]
    return "\n".join(lines)
