"""Étape 2 – Génération : documents PARHAF -> résumé JSON par le modèle testé (vLLM + LangChain).

Prérequis : serveur MLflow et serveur vLLM du modèle lancés (serve/start_mlflow.sh,
serve/start_vllm_model.sh). À lancer depuis ~/pfe/code :
    python scripts/02_generate.py --config configs/base.yaml configs/models/biomistral_awq.yaml
    python scripts/02_generate.py ... --split val --n 40          # essai rapide
    python scripts/02_generate.py ... --patients-from baseline_clean_v1.jsonl   # mêmes patients qu'un autre run

Reprend là où il s'est arrêté : les patients déjà présents dans le JSONL sont ignorés.
Sortie : <paths.outputs>/<run_name>/generations.jsonl (+ gpu.json)
MLflow (expérience « generate ») : un run <run_name> avec paramètres, prompt, tags
(modèle, jeu, commit Git, version du jeu de données) et une trace par appel au modèle.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import mlflow
from pydantic import ValidationError

from pfe.config import load_config, set_seed
from pfe.data import load_split, serialize_documents
from pfe.io_utils import append_jsonl, done_ids, read_jsonl, sha256_text
from pfe.llm_client import TokenCounter, base_url, build_chat_llm, invoke_timed, wait_for_server
from pfe.metrics.performance import GpuMonitor, latency_stats
from pfe.schemas import SCHEMAS
from pfe.tracking import (backup_mlflow, find_run_id, flatten, git_commit, log_params_safe, numeric_only,
                          setup_mlflow)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", nargs="+", required=True, help="base.yaml puis le YAML du modèle")
    p.add_argument("--split", choices=["train", "val", "test"], help="Surcharge generation.split")
    p.add_argument("--n", type=int, help="Surcharge generation.n_patients (échantillon)")
    p.add_argument("--run-name", help="Nom du run (par défaut : <modèle>__<prompt>__<jeu>[__n<N>])")
    p.add_argument("--patients-from", help="Fichier (JSONL avec patient_id, ou un identifiant par ligne) : "
                   "génère pour exactement ces patients, pris dans les trois jeux (comparaison appariée)")
    return p.parse_args()


def read_patient_ids(path: str) -> list[str]:
    """Identifiants patients d'un JSONL de générations (clé patient_id) ou d'un fichier texte."""
    p = Path(path)
    if p.suffix == ".jsonl":
        return [r["patient_id"] for r in read_jsonl(p)]
    return [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def default_run_name(model_id: str, prompt_file: str, split: str, n: int | None) -> str:
    name = f"{model_id}__{Path(prompt_file).stem}__{split}"
    return f"{name}__n{n}" if n else name


def main() -> None:
    args = parse_args()
    cfg = load_config(*args.config)
    set_seed(cfg["seed"])
    model, gen = cfg["model"], cfg["generation"]
    split = args.split or gen["split"]
    n = args.n if args.n is not None else gen.get("n_patients")
    if args.patients_from:
        split, n = f"apparie_{Path(args.patients_from).stem}", None
    if split == "test":
        print("ATTENTION : jeu de TEST. À réserver à l'évaluation finale (ne pas régler le prompt dessus).")

    prompt_path = Path(gen["prompt_file"])
    if not prompt_path.exists():
        raise SystemExit(f"Prompt introuvable : {prompt_path} (lancer le script depuis ~/pfe/code)")
    prompt_tpl = prompt_path.read_text(encoding="utf-8")
    run_name = args.run_name or default_run_name(model["id"], gen["prompt_file"], split, n)

    out_dir: Path = cfg["paths"]["outputs"] / run_name
    out_path = out_dir / "generations.jsonl"
    already = done_ids(out_path)

    if args.patients_from:
        # Comparaison appariée avec un autre run : mêmes patients, cherchés dans les trois jeux figés.
        wanted = set(read_patient_ids(args.patients_from))
        records = sorted((r for s in ("train", "val", "test") for r in load_split(cfg, s) if r.patient_id in wanted),
                         key=lambda r: r.patient_id)
        missing = wanted - {r.patient_id for r in records}
        if missing:
            print(f"ATTENTION : {len(missing)} patients absents des jeux figés (ex. {sorted(missing)[:3]}).")
    else:
        records = load_split(cfg, split)             # vérifie l'empreinte du jeu figé
    if n:
        records = sorted(random.Random(cfg["seed"]).sample(records, k=min(n, len(records))),
                         key=lambda r: r.patient_id)
    print(f"Run {run_name} : {len(records)} patients ({split}), {len(already)} déjà traités.")

    url = base_url(model)
    wait_for_server(url)
    counter = TokenCounter(model["tokenizer"])
    schema = SCHEMAS[gen.get("schema", "v1")]   # v3 : modes en liste fermée, synthèse courte imposées
    llm = build_chat_llm(model, seed=cfg["seed"], temperature=gen["temperature"],
                         max_tokens=gen["max_tokens"], json_schema=schema.model_json_schema(),
                         repetition_penalty=gen.get("repetition_penalty", 1.0))
    # Limite de sortie : fixe (max_tokens) ou adaptative = place restante dans la fenêtre,
    # plafonnée à max_tokens. Évite les JSON coupés quand le prompt est court (17 % sur baseline_clean_v1).
    adaptive = gen.get("adaptive_max_tokens", False)
    min_out = gen.get("min_output_tokens", gen["max_tokens"]) if adaptive else gen["max_tokens"]
    doc_types: list[str] | None = cfg["data"].get("doc_types")
    clean = cfg["data"].get("clean_whitespace", True)
    # v3 : noms de personnes masqués dans le CRH avant l'envoi au modèle (pseudonymisation de l'entrée).
    pseudo = None
    if gen.get("pseudonymize_names"):
        from pfe.metrics.privacy import PiiDetector

        pseudo = PiiDetector(gen.get("spacy_model"))
    manifest = json.loads((cfg["paths"]["splits"] / "manifest.json").read_text(encoding="utf-8"))

    exp_id = setup_mlflow(cfg, "generate")
    if gen.get("traces", True):
        mlflow.langchain.autolog()   # une trace par appel : prompt, sortie, latence, tokens
    run_id = find_run_id(exp_id, run_name) if already else None

    with mlflow.start_run(run_id=run_id, run_name=None if run_id else run_name), \
            GpuMonitor(model["serve"]["gpu"]) as gpu:
        if run_id is None:
            log_params_safe({**flatten({"model": model, "generation": gen}),
                             "split": split, "n_patients": n, "doc_types": doc_types, "seed": cfg["seed"],
                             "patients_from": args.patients_from, "clean_whitespace": clean,
                             "schema": gen.get("schema", "v1"),
                             "pseudonymize_names": bool(gen.get("pseudonymize_names"))})
            mlflow.set_tags({
                "model_id": model["id"], "split": split, "prompt_file": gen["prompt_file"],
                "prompt_sha256": sha256_text(prompt_tpl)[:12], "git_commit": git_commit() or "inconnu",
                "dataset_commit": manifest.get("revision_commit") or "inconnu",
            })
            mlflow.log_artifact(str(prompt_path), artifact_path="prompt")

        for rank, rec in enumerate(records, start=1):
            if rec.patient_id in already:
                continue
            source = serialize_documents(rec, doc_types, clean=clean)
            source_brut = source
            n_masques = 0
            if pseudo is not None and source:
                source, n_masques = pseudo.pseudonymize(source)
            row: dict[str, Any] = {
                "patient_id": rec.patient_id, "specialty": rec.specialty, "run_name": run_name,
                "model": model["name"], "split": split, "source_text": source,
                "reference": rec.reference, "reference_fields": rec.reference_fields,
            }
            if pseudo is not None:
                # La fuite de noms est mesurée contre le CRH d'origine (03_evaluate.py lit ce champ).
                row["source_text_brut"] = source_brut
                row["n_noms_masques"] = n_masques
            if not source:
                row["status"] = "skipped_no_document"
            else:
                prompt = prompt_tpl.format(documents=source)
                row["prompt_tokens"] = counter.count_prompt(prompt)
                available = model["max_model_len"] - row["prompt_tokens"]
                if available < min_out:
                    row["status"] = "skipped_context_overflow"   # pas de troncature silencieuse
                else:
                    row["max_tokens"] = min(gen["max_tokens"], available)
                    row.update(invoke_timed(llm, prompt, name=rec.patient_id, max_tokens=row["max_tokens"]))
                    try:
                        row["prediction"] = schema.model_validate_json(row["raw_output"]).model_dump()
                        row["status"] = "ok"
                    except ValidationError as err:
                        row["status"] = "invalid_output"
                        row["error"] = str(err)[:1000]
                        row["coupe_max_tokens"] = row["usage"].get("output_tokens", 0) >= row["max_tokens"]
                    mlflow.log_metrics({
                        "latence_s": row["latency_s"],
                        "tokens_entree": row["usage"].get("input_tokens", 0),
                        "tokens_sortie": row["usage"].get("output_tokens", 0),
                    }, step=rank)
            append_jsonl(out_path, row)
            if rank % 25 == 0:
                backup_mlflow(cfg)   # Colab : limite la perte en cas de déconnexion
            print(f"[{rank}/{len(records)}] {rec.patient_id} -> {row['status']} ({row.get('latency_s', '-')} s)")

        # Performance de la session (la mémoire et l'énergie ne couvrent que cette session).
        gpu_summary = gpu.summary() if gpu.available else {}
        (out_dir / "gpu.json").write_text(json.dumps(gpu_summary, indent=2), encoding="utf-8")
        mlflow.log_metrics(numeric_only({**latency_stats(read_jsonl(out_path)), **gpu_summary}))
        mlflow.log_artifact(str(out_path))
        mlflow.log_artifact(str(out_dir / "gpu.json"))
        mlflow.log_artifact(str(cfg["paths"]["splits"] / "manifest.json"))
    backup_mlflow(cfg)

    # judge.yaml juste après le YAML du modèle : une surcharge (colab.yaml) doit rester en dernier.
    eval_cfg = args.config[:2] + ["configs/judge.yaml"] + args.config[2:]
    print(f"Terminé : {out_path}\nÉvaluer avec : python scripts/03_evaluate.py --config "
          f"{' '.join(eval_cfg)} --run-name {run_name}")


if __name__ == "__main__":
    main()
