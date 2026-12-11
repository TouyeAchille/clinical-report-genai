"""Lecture / écriture JSONL avec reprise après interruption."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Ajoute une ligne et force l'écriture : un arrêt brutal ne perd que l'appel en cours."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def done_ids(path: Path) -> set[str]:
    """Patients déjà traités dans un fichier de sortie (pour reprendre là où on s'est arrêté)."""
    return {r["patient_id"] for r in read_jsonl(path)}


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
