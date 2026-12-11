"""MLflow : serveur local (serveur de l'école) ou base SQLite locale sauvegardée sur Drive (Colab)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import mlflow


def _local_store(cfg: dict[str, Any]) -> tuple[Path, Path] | None:
    """(dossier local, dossier de sauvegarde) si la config demande une base locale sauvegardée."""
    m = cfg["mlflow"]
    if not m.get("local_dir") or not m.get("backup_dir"):
        return None
    return Path(m["local_dir"]).expanduser(), Path(m["backup_dir"]).expanduser()


def setup_mlflow(cfg: dict[str, Any], experiment_key: str) -> str:
    """Pointe vers MLflow et sélectionne l'expérience ; renvoie son identifiant.

    Mode Colab (mlflow.local_dir + mlflow.backup_dir) : la base SQLite vit sur le disque local (SQLite
    est peu fiable sur Google Drive) et est restaurée depuis Drive au premier appel de la session.
    Les artefacts sont rangés dans <local_dir>/artifacts pour être sauvegardés avec la base.
    """
    store = _local_store(cfg)
    artifact_location = None
    if store:
        local, backup = store
        if not (local / "mlflow.db").exists() and (backup / "mlflow.db").exists():
            shutil.copytree(backup, local, dirs_exist_ok=True)
            print(f"MLflow restauré depuis {backup}")
        local.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{local / 'mlflow.db'}")
        artifact_location = (local / "artifacts").as_uri()
    else:
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    name = cfg["mlflow"]["experiments"][experiment_key]
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        exp_id = mlflow.create_experiment(name, artifact_location=artifact_location)
        exp = mlflow.get_experiment(exp_id)
    mlflow.set_experiment(experiment_id=exp.experiment_id)
    return exp.experiment_id


def backup_mlflow(cfg: dict[str, Any]) -> None:
    """Copie la base et les artefacts vers Drive (mode Colab) ; sans effet sur le serveur."""
    store = _local_store(cfg)
    if store and (store[0] / "mlflow.db").exists():
        shutil.copytree(store[0], store[1], dirs_exist_ok=True)
        print(f"MLflow sauvegardé dans {store[1]}")


def find_run_id(experiment_id: str, run_name: str) -> str | None:
    """Run existant portant ce nom (pour reprendre un run interrompu ou y ajouter l'évaluation)."""
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"attributes.run_name = '{run_name}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
        output_format="list",
    )
    return runs[0].info.run_id if runs else None


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """{'a': {'b': 1}} -> {'a.b': 1}, pour enregistrer une config comme paramètres MLflow."""
    out: dict[str, Any] = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, f"{name}."))
        else:
            out[name] = value
    return out


def log_params_safe(params: dict[str, Any]) -> None:
    """Enregistre des paramètres (valeurs tronquées à 500 caractères, limite MLflow)."""
    mlflow.log_params({k: str(v)[:500] for k, v in params.items()})


def git_commit(path: str | Path = ".") -> str | None:
    """Commit Git du code exécuté (traçabilité) ; None hors dépôt Git."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=path, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def numeric_only(metrics: dict[str, Any]) -> dict[str, float]:
    """Garde les valeurs numériques finies (MLflow refuse None et les chaînes)."""
    out: dict[str, float] = {}
    for k, v in metrics.items():
        if isinstance(v, bool):
            out[k] = float(v)
        elif isinstance(v, (int, float)) and v == v and v not in (float("inf"), float("-inf")):
            out[k] = float(v)
    return out
