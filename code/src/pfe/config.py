"""Chargement de la configuration YAML et reproductibilité."""
from __future__ import annotations

import copy
import os
import random
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Fusionne `override` dans une copie de `base` (les sous-dictionnaires sont fusionnés)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _resolve_paths(cfg: dict[str, Any]) -> None:
    """Remplace les chemins de `paths` par des chemins absolus (~ et $VAR développés)."""
    paths = cfg.get("paths", {})
    root = Path(os.path.expandvars(str(paths.get("root", ".")))).expanduser().resolve()
    paths["root"] = root
    for key, value in paths.items():
        if key == "root":
            continue
        p = Path(os.path.expandvars(str(value))).expanduser()
        paths[key] = p if p.is_absolute() else root / p


def load_config(*files: str | Path) -> dict[str, Any]:
    """Charge un ou plusieurs YAML ; les suivants surchargent les premiers.

    Exemple : load_config("configs/base.yaml", "configs/models/biomistral_awq.yaml")
    """
    if not files:
        raise ValueError("Au moins un fichier de configuration est requis.")
    cfg: dict[str, Any] = {}
    for f in files:
        with open(f, encoding="utf-8") as fh:
            cfg = _deep_merge(cfg, yaml.safe_load(fh) or {})
    _resolve_paths(cfg)
    return cfg


def set_seed(seed: int) -> None:
    """Fixe les graines aléatoires disponibles (random, numpy et torch s'ils sont installés)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
