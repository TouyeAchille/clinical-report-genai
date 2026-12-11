"""Schéma Pydantic de la sortie attendue du modèle testé (le juge a ses schémas dans metrics/geval.py).

Les bornes de longueur sont traduites en maxItems / maxLength dans le schéma JSON, que le
décodage contraint de vLLM applique. Elles empêchent les boucles de répétition et les recopies
du texte source qui coupaient le JSON avant la fin.
"""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

SHORT = 120        # caractères pour un libellé
SYNTHESE = 700     # caractères pour la synthèse (~4 phrases)
Court = Annotated[str, Field(max_length=SHORT)]


class ItemCode(BaseModel):
    code: str | None = Field(..., max_length=10,
                             description="Code CIM-10 ou CCAM uniquement s'il est écrit dans le texte, sinon null")
    description: str = Field(..., max_length=SHORT)


class ResumeSejour(BaseModel):
    """Champs alignés sur `structured_abstract` de PARHAF, plus une synthèse libre."""

    diagnostic_principal: list[ItemCode] = Field(..., max_length=3)
    acte_principal: list[ItemCode] = Field(..., max_length=3)
    mode_entree: str | None = Field(..., max_length=SHORT)
    mode_sortie: str | None = Field(..., max_length=SHORT)
    duree_sejour_jours: int | None
    antecedents: list[Court] = Field(..., max_length=8)
    traitements_sortie: list[Court] = Field(..., max_length=10)
    synthese: str = Field(..., max_length=SYNTHESE,
                          description="3 à 5 phrases, uniquement des faits présents dans les documents")


# ------------------------------------------------------------------ v3 (décision du 02/12)
# L'essai v2 a montré que BioMistral ignore les consignes du prompt (noms recopiés, synthèse recopiée du CRH,
# modes inventés). La v3 impose ces contraintes par le schéma, que le décodage contraint de vLLM applique :
# le modèle ne peut produire que ces valeurs. Libellés repris des valeurs réelles de structured_abstract
# (voir evaluation.mode_vocab dans base.yaml), pour rester comparables à la référence.
ModeEntree = Literal[
    "domicile",
    "entrée par les urgences",
    "mutation",
    "transfert",
    "admission non programmée suite à un contact avec le médecin traitant",
]
ModeSortie = Literal["retour à domicile", "transfert", "mutation", "décès"]
SYNTHESE_V3 = 350   # caractères (~50-60 mots) : la synthèse ne peut plus recopier le CRH
Court80 = Annotated[str, Field(max_length=80)]


class ResumeSejourV3(BaseModel):
    """Même champs que ResumeSejour, avec modes en liste fermée et synthèse courte imposées."""

    diagnostic_principal: list[ItemCode] = Field(..., max_length=3)
    acte_principal: list[ItemCode] = Field(..., max_length=3)
    mode_entree: ModeEntree | None
    mode_sortie: ModeSortie | None
    duree_sejour_jours: int | None
    antecedents: list[Court80] = Field(..., max_length=6)
    traitements_sortie: list[Court80] = Field(..., max_length=8)
    synthese: str = Field(..., max_length=SYNTHESE_V3,
                          description="2 à 3 phrases courtes, uniquement des faits présents dans les documents")


SCHEMAS: dict[str, type[BaseModel]] = {"v1": ResumeSejour, "v3": ResumeSejourV3}


# Correspondance champ de référence PARHAF -> champ de la sortie du modèle.
FIELD_MAP: dict[str, str] = {
    "primary_diagnosis": "diagnostic_principal",
    "primary_procedure": "acte_principal",
    "admission_mode": "mode_entree",
    "discharge_mode": "mode_sortie",
    "length_of_stay": "duree_sejour_jours",
}
