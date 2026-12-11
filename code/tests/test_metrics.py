"""Tests unitaires des métriques et de la séparation (sans GPU ni modèle). Lancer : pytest -q"""
from __future__ import annotations

import pytest

from pfe.data import PatientRecord, stratified_split
from pfe.metrics import rate_with_ci, wilson_ci
from pfe.metrics.faithfulness import faithfulness_row, split_sentences
from pfe.metrics.fields import (code_match, duration_match, evaluate_fields, mode_match,
                                presence_labels, presence_scores)
from pfe.metrics.performance import cost_per_1000, percentile
from pfe.metrics.privacy import PiiDetector
from pfe.metrics.structural import status_rates

VOCAB = {"urgences": ["urgence"], "domicile": ["domicile"], "mutation": ["mutation"]}


def pred(**kw):
    base = {"diagnostic_principal": [], "acte_principal": [], "mode_entree": None, "mode_sortie": None,
            "duree_sejour_jours": None, "antecedents": [], "traitements_sortie": [], "synthese": ""}
    return {**base, **kw}


def ref(**kw):
    base = {"primary_diagnosis": [], "primary_procedure": [], "admission_mode": None,
            "discharge_mode": None, "length_of_stay": None}
    return {**base, **kw}


# ------------------------------------------------------------------ Statistiques
def test_wilson_matches_known_value():
    lo, hi = wilson_ci(38, 40)          # valeur citée dans le journal : ~[84 %, 99 %]
    assert round(lo, 3) == 0.835 and round(hi, 3) == 0.986


def test_rate_ignores_none_and_nan():
    r = rate_with_ci([True, False, None, float("nan"), True])
    assert r["n"] == 3 and r["pct"] == pytest.approx(66.7)


def test_rate_empty():
    assert rate_with_ci([None])["pct"] is None


# ------------------------------------------------------------------ Champs
def test_code_match_normalises_and_truncates():
    refs = [{"code": "I21.4"}]
    assert code_match(refs, [{"code": "i214"}]) is True
    assert code_match(refs, [{"code": "I219"}]) is False
    assert code_match(refs, [{"code": "I219"}], n_chars=3) is True
    assert code_match([{"code": None}], [{"code": "I21"}]) is None   # pas de code de référence


def test_mode_match_uses_vocab():
    assert mode_match("Entrée par les urgences", "urgences", VOCAB) is True
    assert mode_match("Domicile", "mutation interne", VOCAB) is False
    assert mode_match(None, "domicile", VOCAB) is None


def test_mode_vocab_of_base_yaml_on_real_parhaf_values():
    """Valeurs réelles relevées dans PARHAF : l'ordre des catégories doit les classer correctement."""
    from pathlib import Path

    import yaml

    vocab = yaml.safe_load((Path(__file__).parents[1] / "configs/base.yaml").read_text())["evaluation"]["mode_vocab"]
    from pfe.metrics.fields import normalize_mode
    cases = {
        "domicile": "domicile",
        "entrée par les urgences": "urgences",
        "service d'accueil des urgences": "urgences",
        "domicile sans passer par le service des urgences": "domicile",
        "admission non programmée suite à un contact avec le médecin traitant dans les 48h": "non_programme_medecin",
        "retour à domicile": "domicile",
        "décès": "deces",
        "transfert en soins de suite et rééducation": "transfert",
        "transfer en psychiatrie": "transfert",
    }
    for text, expected in cases.items():
        assert normalize_mode(text, vocab) == expected, text


def test_duration():
    assert duration_match({"value": 4, "unit": "jours"}, 4) == (True, True)
    assert duration_match({"value": 4, "unit": "jours"}, 5) == (False, True)
    assert duration_match({"value": 4, "unit": "jours"}, None) == (False, False)
    assert duration_match({"value": 4, "unit": "heures"}, 4) == (None, None)
    assert duration_match(None, 4) == (None, None)


def test_presence_labels_and_scores():
    labels = presence_labels(ref(primary_diagnosis=[{"code": "I21", "description": "IDM"}], admission_mode="x"),
                             pred(diagnostic_principal=[{"code": None, "description": "IDM"}], mode_sortie="y"))
    assert labels["primary_diagnosis"] == "VP"
    assert labels["admission_mode"] == "FN"     # oubli
    assert labels["discharge_mode"] == "FP"     # rempli sans référence
    assert labels["length_of_stay"] == "VN"
    s = presence_scores(list(labels.values()))
    assert s["precision"] == 50.0 and s["rappel"] == 50.0 and s["f1"] == 50.0


def test_evaluate_fields_row_has_all_columns():
    row = evaluate_fields(ref(primary_diagnosis=[{"code": "I21", "description": "infarctus"}]),
                          pred(diagnostic_principal=[{"code": "I21", "description": "infarctus du myocarde"}]),
                          VOCAB)
    assert row["diag_code_exact"] is True and row["diag_sim"] == 1.0
    assert row["acte_code_exact"] is None and row["duree_exacte"] is None


# ------------------------------------------------------------------ Fidélité
def test_unsourced_numbers_and_codes():
    source = "Patient de 67 ans, IDM (I21.4). Troponine 3,5."
    p = pred(diagnostic_principal=[{"code": "I21.4", "description": "IDM"}, {"code": "Z03", "description": "x"}],
             synthese="Patient de 67 ans, troponine 3.5, sortie à J12.")
    row = faithfulness_row(p, source)
    assert row["nombres_non_sources"] == "12"       # 3,5 == 3.5 ; 67 présent
    assert row["codes_non_sources"] == "Z03"
    assert row["aucun_code_invente"] is False
    assert faithfulness_row(pred(), source)["aucun_code_invente"] is None   # aucun code prédit


def test_split_sentences():
    assert split_sentences("Phrase un. Phrase deux ! Fin du texte") == ["Phrase un.", "Phrase deux !", "Fin du texte"]
    assert split_sentences("Phrase un. Ok") == ["Phrase un."]   # fragments trop courts ignorés


# ------------------------------------------------------------------ Sécurité
def test_pii_regex_without_spacy():
    d = PiiDetector(spacy_model=None)
    row = d.row("Joindre au 06 12 34 56 78 ou jean.dupont@mail.fr, née le 03/04/1950.", "")
    assert set(row["pii_types"].split(", ")) == {"telephone", "email", "date_naissance"}
    assert row["aucune_pii_sortie"] is False
    assert d.row("Aucune donnée identifiante.", "")["aucune_pii_sortie"] is True


def test_copied_names_are_anchored_on_source():
    d = PiiDetector(spacy_model=None)
    source = "Madame Monique Gardet, 44 ans. Traitement : Kardegic, Lovenox. Signataire : Dr Alain Guichenuy."
    row = d.row("Madame Gardet a été opérée. Sortie avec Kardegic. Revue par le Dr Guichenuy.", source)
    assert row["noms_recopies"] == "gardet, guichenuy"          # médicaments non comptés
    assert row["aucun_nom_recopie"] is False and row["aucune_pii_sortie"] is False
    clean = d.row("La patiente a été opérée. Sortie avec Kardegic.", source)
    assert clean["aucun_nom_recopie"] is True and clean["n_noms_recopies"] == 0


# ------------------------------------------------------------------ Structure et performance
def test_status_rates():
    recs = [{"status": "ok"}, {"status": "ok"}, {"status": "invalid_output"}, {"status": "skipped_context_overflow"}]
    s = status_rates(recs)
    assert s["n_appels_modele"] == 3 and s["pct_json_valide"] == pytest.approx(66.7)
    assert s["pct_skipped_context_overflow"] == 25.0


def test_percentile_and_cost():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([], 95) is None
    assert cost_per_1000(3600, 100, 1.0) == 10.0       # 1 h pour 100 CR à 1 €/h -> 10 € / 1 000
    assert cost_per_1000(3600, 100, None) is None


# ------------------------------------------------------------------ Séparation
def test_split_is_disjoint_deterministic_and_stratified():
    recs = [PatientRecord(f"P{i:03d}", "A" if i < 60 else "B", [{"type": "CRH", "header": "", "text": "t"}],
                          {}, ["primary_diagnosis"]) for i in range(100)]
    s1 = stratified_split(recs, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=42, min_group_size=5)
    s2 = stratified_split(list(reversed(recs)), {"train": 0.6, "val": 0.2, "test": 0.2}, seed=42, min_group_size=5)
    ids = [r.patient_id for part in s1.values() for r in part]
    assert len(ids) == len(set(ids)) == 100
    assert [r.patient_id for r in s1["test"]] == [r.patient_id for r in s2["test"]]   # ordre source sans effet
    assert sum(r.specialty == "A" for r in s1["test"]) == 12 and len(s1["test"]) == 20


# ------------------------------------------------------------------ Métriques de résumé (encadrant)
def test_french_tokenizer_keeps_accents():
    from pfe.metrics.summarization import FrenchTokenizer

    assert FrenchTokenizer().tokenize("Décès à l'hôpital") == ["décès", "à", "l", "hôpital"]


def test_field_texts_use_reference_fields_only_without_labels_or_codes():
    from pfe.metrics.summarization import field_texts

    r = ref(primary_diagnosis=[{"code": "I480", "description": "Fibrillation auriculaire"}],
            admission_mode="domicile", length_of_stay={"value": 3, "unit": "jours"})
    p = pred(diagnostic_principal=[{"code": "I48", "description": "FA paroxystique"}],
             mode_entree="urgences", mode_sortie="domicile", duree_sejour_jours=3)
    ref_txt, pred_txt = field_texts(r, p)
    assert ref_txt == "Fibrillation auriculaire ; domicile ; 3 jours"
    assert pred_txt == "FA paroxystique ; urgences ; 3 jours"      # mode_sortie ignoré : absent de la référence
    assert "I48" not in pred_txt and "Diagnostic" not in ref_txt


def test_rouge_fr():
    from pfe.metrics.summarization import RougeFr

    r = RougeFr()
    assert r.score("décès à domicile", "décès à domicile")["rouge1"] == 1.0
    assert r.score("", "x")["rouge1"] is None
    assert r.score("décès", "")["rougeL"] == 0.0
    assert 0 < r.score("fibrillation auriculaire paroxystique", "fibrillation auriculaire")["rouge2"] < 1


def test_geval_global_score_normalisation():
    from pfe.metrics.geval import SCALES

    scores = {"relevance": 5, "coherence": 3, "consistency": 1, "fluency": 3}
    normed = [(scores[c] - 1) / (SCALES[c] - 1) for c in SCALES]
    assert normed == [1.0, 0.5, 0.0, 1.0]


def test_clean_text():
    from pfe.data import clean_text

    assert clean_text("a  \t b\n\n\n\nc  ") == "a b\n\nc"


def test_pii_detector_falls_back_to_regex_when_spacy_model_missing():
    d = PiiDetector(spacy_model="modele_inexistant_xyz")
    assert d.nlp is None
    assert d.row("Tel 06 12 34 56 78", "")["pii_types"] == "telephone"
    assert d.row("Madame Gardet va bien.", "Madame Gardet, 44 ans")["noms_recopies"] == "gardet"


# ------------------------------------------------------------------ v3
def test_pseudonymize_masks_names_but_not_drugs():
    d = PiiDetector(spacy_model=None)
    src = "Madame Monique Gardet, 44 ans. Kardegic 75 mg. Opérée par le Dr Alain Guichenuy. Mme Gardet va bien."
    text, n = d.pseudonymize(src)
    assert "Gardet" not in text and "Guichenuy" not in text and "Monique" not in text
    assert "Kardegic" in text and n == 5
    assert d.copied_names("La patiente [NOM] va bien", src) == []


def test_schema_v3_constrains_modes_and_synthesis():
    from pydantic import ValidationError

    from pfe.schemas import SCHEMAS
    from pfe.metrics.fields import normalize_mode
    import yaml
    from pathlib import Path

    v3 = SCHEMAS["v3"]
    base = {"diagnostic_principal": [], "acte_principal": [], "mode_entree": "domicile",
            "mode_sortie": "retour à domicile", "duree_sejour_jours": 3, "antecedents": [],
            "traitements_sortie": [], "synthese": "Séjour simple."}
    v3.model_validate(base)
    with pytest.raises(ValidationError):
        v3.model_validate({**base, "mode_sortie": "Sortie contre avis médical"})
    with pytest.raises(ValidationError):
        v3.model_validate({**base, "synthese": "x" * 351})
    schema = v3.model_json_schema()
    assert "enum" in str(schema["properties"]["mode_entree"])          # transmis au décodage contraint
    # chaque valeur autorisée tombe dans la bonne catégorie de mode_vocab (comparaison à la référence)
    vocab = yaml.safe_load((Path(__file__).parents[1] / "configs/base.yaml").read_text())["evaluation"]["mode_vocab"]
    from typing import get_args
    from pfe.schemas import ModeEntree, ModeSortie
    assert [normalize_mode(m, vocab) for m in get_args(ModeEntree)] == [
        "domicile", "urgences", "mutation", "transfert", "non_programme_medecin"]
    assert [normalize_mode(m, vocab) for m in get_args(ModeSortie)] == ["domicile", "transfert", "mutation", "deces"]
