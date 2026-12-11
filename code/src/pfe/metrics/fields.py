"""Exactitude par champ face à `structured_abstract` : codes, modes, durée, présence (F1)."""
from __future__ import annotations

import re
from typing import Any

from pfe.data import filled_fields
from pfe.schemas import FIELD_MAP

CIM10_RE = re.compile(r"\b[A-Z]\d{2}(?:\.?\d{1,2})?\b")
CCAM_RE = re.compile(r"\b[A-Z]{4}\d{3}\b")


# ------------------------------------------------------------------ Codes
def code_norm(code: str | None) -> str:
    """'i21.4 ' -> 'I214' : comparaison insensible au point, à la casse et aux espaces."""
    return re.sub(r"[^A-Z0-9]", "", (code or "").upper())


def codes_in_text(text: str) -> set[str]:
    """Codes CIM-10 et CCAM écrits dans un texte (normalisés)."""
    upper = (text or "").upper()
    return {code_norm(c) for c in CIM10_RE.findall(upper) + CCAM_RE.findall(upper)}


def code_match(refs: list[dict], preds: list[dict], n_chars: int | None = None) -> bool | None:
    """Vrai si un code prédit égale un code de référence (option : n premiers caractères).

    None si la référence n'a aucun code : la métrique n'est pas applicable.
    """
    cut = (lambda c: c[:n_chars]) if n_chars else (lambda c: c)
    ref_codes = {cut(code_norm(r.get("code"))) for r in refs} - {""}
    if not ref_codes:
        return None
    pred_codes = {cut(code_norm(p.get("code"))) for p in preds} - {""}
    return bool(ref_codes & pred_codes)


# ------------------------------------------------------------------ Libellés
def normalize_text(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def best_similarity(refs: list[str | None], preds: list[str | None]) -> float | None:
    """Similarité lexicale maximale (0-1) entre libellés de référence et prédits.

    `token_set_ratio` récompense les inclusions (« urgences » vs « entrée par les urgences » = 1,0) :
    indicateur, pas vérité. BERTScore (semantic.py) complète.
    """
    from rapidfuzz import fuzz

    refs_ = [r for r in refs if r]
    if not refs_:
        return None
    preds_ = [p for p in preds if p]
    if not preds_:
        return 0.0
    return max(fuzz.token_set_ratio(normalize_text(r), normalize_text(p)) for r in refs_ for p in preds_) / 100


# ------------------------------------------------------------------ Modes d'entrée / sortie
def normalize_mode(value: str | None, vocab: dict[str, list[str]]) -> str | None:
    """Ramène un mode libre à une catégorie fermée (première catégorie dont un mot-clé apparaît)."""
    if not value:
        return None
    text = normalize_text(value)
    for category, keywords in vocab.items():
        if any(k.lower() in text for k in keywords):
            return category
    return "autre"


def mode_match(ref: str | None, pred: str | None, vocab: dict[str, list[str]]) -> bool | None:
    """Accord des catégories ; None si la référence est vide."""
    ref_cat = normalize_mode(ref, vocab)
    if ref_cat is None:
        return None
    return ref_cat == normalize_mode(pred, vocab)


# ------------------------------------------------------------------ Durée
def duration_match(ref_los: Any, pred_days: int | None) -> tuple[bool | None, bool | None]:
    """(exacte, à ±1 jour). None si la référence n'a pas de durée exprimée en jours."""
    if not isinstance(ref_los, dict) or ref_los.get("value") is None:
        return None, None
    unit = str(ref_los.get("unit") or "j").lower()
    if not unit.startswith(("j", "d")):   # jours / days ; heures, mois... non comparables
        return None, None
    if pred_days is None:
        return False, False
    diff = abs(int(pred_days) - int(ref_los["value"]))
    return diff == 0, diff <= 1


# ------------------------------------------------------------------ Présence (oubli / invention)
def pred_filled(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (list, str)):
        return len(value) > 0
    return True


def presence_labels(reference: dict[str, Any], prediction: dict[str, Any]) -> dict[str, str]:
    """Pour chaque champ : VP (rempli des deux côtés), FN (oubli), FP (rempli sans référence), VN.

    FP n'est pas forcément une erreur : la référence peut être incomplète. À lire avec la fidélité.
    """
    ref_ok = set(filled_fields(reference, FIELD_MAP))
    labels: dict[str, str] = {}
    for ref_key, pred_key in FIELD_MAP.items():
        r, p = ref_key in ref_ok, pred_filled(prediction.get(pred_key))
        labels[ref_key] = "VP" if r and p else "FN" if r else "FP" if p else "VN"
    return labels


def presence_scores(labels: list[str]) -> dict[str, float | int | None]:
    """Précision, rappel, F1 (%) à partir d'une liste d'étiquettes VP/FN/FP/VN."""
    vp, fn, fp = labels.count("VP"), labels.count("FN"), labels.count("FP")
    precision = vp / (vp + fp) if vp + fp else None
    recall = vp / (vp + fn) if vp + fn else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall else None)
    pct = lambda x: None if x is None else round(100 * x, 1)  # noqa: E731
    return {"precision": pct(precision), "rappel": pct(recall), "f1": pct(f1), "n_ref": vp + fn}


# ------------------------------------------------------------------ Ligne complète
def evaluate_fields(reference: dict[str, Any], prediction: dict[str, Any],
                    vocab: dict[str, list[str]]) -> dict[str, Any]:
    """Toutes les métriques de champ d'un patient (une colonne par métrique)."""
    row: dict[str, Any] = {}
    for name, ref_key, pred_key in [("diag", "primary_diagnosis", "diagnostic_principal"),
                                    ("acte", "primary_procedure", "acte_principal")]:
        refs, preds = reference.get(ref_key) or [], prediction.get(pred_key) or []
        row[f"{name}_code_exact"] = code_match(refs, preds)
        row[f"{name}_code_3car"] = code_match(refs, preds, n_chars=3)
        row[f"{name}_sim"] = best_similarity([r.get("description") for r in refs],
                                             [p.get("description") for p in preds])
    row["entree_mode_ok"] = mode_match(reference.get("admission_mode"), prediction.get("mode_entree"), vocab)
    row["sortie_mode_ok"] = mode_match(reference.get("discharge_mode"), prediction.get("mode_sortie"), vocab)
    row["entree_sim"] = best_similarity([reference.get("admission_mode")], [prediction.get("mode_entree")])
    row["sortie_sim"] = best_similarity([reference.get("discharge_mode")], [prediction.get("mode_sortie")])
    row["duree_exacte"], row["duree_pm1"] = duration_match(reference.get("length_of_stay"),
                                                           prediction.get("duree_sejour_jours"))
    for field, label in presence_labels(reference, prediction).items():
        row[f"presence_{field}"] = label
    return row
