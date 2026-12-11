"""Données PARHAF : chargement, filtrage, séparation train/val/test figée.

Structure d'une ligne PARHAF (une ligne = un patient), telle qu'utilisée dans l'ancien code :
    id                   identifiant patient
    specialty            spécialité
    documents            liste de {type, header, text}  (la « colonne Document »)
    structured_abstract  {primary_diagnosis: [{code, ...}], primary_procedure: [...],
                          admission_mode, discharge_mode, length_of_stay: {value, ...}}
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

if TYPE_CHECKING:  # import lourd seulement pour le typage
    from datasets import Dataset

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
OTHER_GROUP = "_autres"


# ------------------------------------------------------------------ Structures
@dataclass(frozen=True)
class PatientRecord:
    """Un patient prêt à l'emploi : entrée (documents), référence, spécialité."""

    patient_id: str
    specialty: str
    documents: list[dict[str, str]]          # [{type, header, text}]
    reference: dict[str, Any]                # structured_abstract normalisé
    reference_fields: list[str] = field(default_factory=list)  # champs remplis

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PatientRecord":
        return cls(**d)


# ------------------------------------------------------------------ Normalisation
def to_records(value: Any) -> list[dict[str, Any]]:
    """Séquence Hugging Face (dict de listes) ou liste de dicts -> liste de dicts."""
    if value is None:
        return []
    if isinstance(value, dict):
        keys = list(value)
        if not keys:
            return []
        return [dict(zip(keys, row)) for row in zip(*(value[k] or [] for k in keys))]
    return list(value)


def normalize_abstract(abstract: dict[str, Any] | None) -> dict[str, Any]:
    """`structured_abstract` au format stable, quel que soit le stockage Hugging Face."""
    abstract = abstract or {}
    los = abstract.get("length_of_stay")
    return {
        "primary_diagnosis": to_records(abstract.get("primary_diagnosis")),
        "primary_procedure": to_records(abstract.get("primary_procedure")),
        "admission_mode": abstract.get("admission_mode"),
        "discharge_mode": abstract.get("discharge_mode"),
        "length_of_stay": dict(los) if isinstance(los, dict) else los,
    }


def _is_filled(value: Any) -> bool:
    """Vrai si un champ de référence contient une information exploitable."""
    if value is None:
        return False
    if isinstance(value, dict):  # length_of_stay = {value: ..., unit: ...}
        return value.get("value") is not None
    if isinstance(value, (list, str)):
        return len(value) > 0
    return True


def filled_fields(reference: dict[str, Any], fields: Iterable[str]) -> list[str]:
    """Liste des champs de référence remplis (sert au filtrage et au calcul des métriques)."""
    return [f for f in fields if _is_filled(reference.get(f))]


def has_reference(filled: list[str], rule: str) -> bool:
    """Applique la règle `data.require_reference` de la configuration."""
    if rule == "any":
        return bool(filled)
    if rule == "primary_diagnosis":
        return "primary_diagnosis" in filled
    raise ValueError(f"require_reference inconnu : {rule!r} (attendu : any | primary_diagnosis)")


# ------------------------------------------------------------------ Chargement
def load_parhaf(cfg: dict[str, Any]) -> tuple["Dataset", str | None]:
    """Charge PARHAF depuis le Hub (cache dans paths.raw) et renvoie (jeu, commit).

    Le jeu est soumis à conditions d'accès : le token est lu dans la variable HF_TOKEN.
    """
    from datasets import load_dataset

    d = cfg["data"]
    ds = load_dataset(
        d["dataset"],
        split=d["split"],
        revision=d.get("revision"),
        cache_dir=str(cfg["paths"]["raw"]),
    )
    commit = _dataset_commit(d["dataset"], d.get("revision"))
    return ds, commit


def _dataset_commit(repo_id: str, revision: str | None) -> str | None:
    """Commit exact du jeu sur le Hub (à recopier dans data.revision pour figer la version)."""
    try:
        from huggingface_hub import HfApi

        return HfApi().dataset_info(repo_id, revision=revision).sha
    except Exception:  # hors ligne ou accès refusé : on continue, le manifest le signalera
        return None


def build_records(rows: Iterable[dict[str, Any]], cfg: dict[str, Any]) -> tuple[list[PatientRecord], Counter]:
    """Transforme les lignes PARHAF en PatientRecord et applique le filtre de référence.

    Renvoie aussi un compteur des exclusions, à reporter dans le manifest.
    """
    d = cfg["data"]
    fields: list[str] = d["reference_fields"]
    kept: list[PatientRecord] = []
    excluded: Counter = Counter()
    for row in rows:
        documents = [
            {"type": doc.get("type") or "", "header": doc.get("header") or "", "text": doc.get("text") or ""}
            for doc in to_records(row.get("documents"))
        ]
        if not any(doc["text"].strip() for doc in documents):
            excluded["sans_document"] += 1
            continue
        reference = normalize_abstract(row.get("structured_abstract"))
        filled = filled_fields(reference, fields)
        if not has_reference(filled, d["require_reference"]):
            excluded["sans_reference"] += 1
            continue
        kept.append(PatientRecord(
            patient_id=str(row["id"]),
            specialty=str(row.get("specialty") or "INCONNUE"),
            documents=documents,
            reference=reference,
            reference_fields=filled,
        ))
    # Deux lignes avec le même identifiant fausseraient la séparation par patient.
    ids = Counter(r.patient_id for r in kept)
    duplicates = [pid for pid, n in ids.items() if n > 1]
    if duplicates:
        raise ValueError(f"Identifiants patients en double : {duplicates[:5]} ...")
    return kept, excluded


# ------------------------------------------------------------------ Séparation
def stratified_split(
    records: list[PatientRecord],
    ratios: dict[str, float],
    seed: int,
    min_group_size: int,
) -> dict[str, list[PatientRecord]]:
    """Séparation par patient, stratifiée par spécialité, déterministe.

    - Tri par identifiant avant mélange : le résultat ne dépend pas de l'ordre du jeu source.
    - Spécialités trop petites regroupées dans « _autres » pour la stratification.
    - Dans chaque groupe : test et val arrondis, le reste en train. Un groupe d'un seul
      patient va donc en train (cas rare grâce au regroupement).
    """
    if set(ratios) != set(SPLIT_NAMES):
        raise ValueError(f"ratios doit contenir exactement {SPLIT_NAMES}")
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"La somme des ratios doit valoir 1 (actuellement {sum(ratios.values())})")

    sizes = Counter(r.specialty for r in records)
    groups: dict[str, list[PatientRecord]] = defaultdict(list)
    for r in records:
        key = r.specialty if sizes[r.specialty] >= min_group_size else OTHER_GROUP
        groups[key].append(r)

    rng = random.Random(seed)
    out: dict[str, list[PatientRecord]] = {name: [] for name in SPLIT_NAMES}
    for key in sorted(groups):                       # ordre des groupes fixe
        members = sorted(groups[key], key=lambda r: r.patient_id)
        rng.shuffle(members)
        n = len(members)
        n_test = round(n * ratios["test"])
        n_val = round(n * ratios["val"])
        out["test"].extend(members[:n_test])
        out["val"].extend(members[n_test:n_test + n_val])
        out["train"].extend(members[n_test + n_val:])
    for name in SPLIT_NAMES:                         # fichiers triés : diff lisibles
        out[name].sort(key=lambda r: r.patient_id)
    return out


# ------------------------------------------------------------------ Lecture / écriture
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_split(records: list[PatientRecord], path: Path) -> str:
    """Écrit un jeu en JSONL (une ligne par patient) et renvoie son empreinte SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(r.to_json() + "\n")
    return sha256_file(path)


def load_split(cfg: dict[str, Any], name: str, verify: bool = True) -> list[PatientRecord]:
    """Relit un jeu figé. Avec verify=True, refuse un fichier modifié depuis sa création."""
    if name not in SPLIT_NAMES:
        raise ValueError(f"Jeu inconnu : {name!r} (attendu : {SPLIT_NAMES})")
    split_dir: Path = cfg["paths"]["splits"]
    path = split_dir / f"{name}.jsonl"
    if verify:
        manifest = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
        expected = manifest["files"][name]["sha256"]
        if sha256_file(path) != expected:
            raise RuntimeError(f"{path} a été modifié depuis sa création (empreinte différente).")
    with open(path, encoding="utf-8") as f:
        return [PatientRecord.from_dict(json.loads(line)) for line in f if line.strip()]


def clean_text(text: str) -> str:
    """Réduit les espaces et sauts de ligne en trop, sans toucher au contenu (repris de la version Colab).

    Économise des tokens dans la fenêtre de 2 048 de BioMistral.
    """
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def serialize_documents(record: PatientRecord, doc_types: list[str] | None, clean: bool = True) -> str:
    """Texte d'entrée du modèle : documents des types demandés, avec leur en-tête.

    doc_types=None : tous les documents. Chaîne vide si le patient n'a aucun document de ces types.
    clean=True : espaces normalisés (même entrée que le run Colab baseline_clean_v1).
    """
    parts = [
        f"### {d['type']} – {d['header']}\n{d['text'].strip()}"
        for d in record.documents
        if doc_types is None or d["type"] in doc_types
    ]
    text = "\n\n".join(parts)
    return clean_text(text) if clean else text
