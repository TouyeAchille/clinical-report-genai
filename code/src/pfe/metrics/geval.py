"""LLM-juge façon G-Eval (cookbook OpenAI « How to evaluate abstractive summarization »).

Comme dans le cookbook : un appel par métrique, prompt = critère + étapes + document source + résumé,
réponse = la note uniquement ; relevance, coherence, consistency sur 1-5, fluency sur 1-3.
Différences assumées :
- juge local (Qwen2.5-7B-Instruct servi par vLLM) au lieu de gpt-4 : aucune donnée ne sort ;
- note imposée par un schéma JSON (décodage contraint) au lieu d'un texte libre à parser ;
- pour consistency seulement, une justification courte, utile à l'analyse des erreurs.
Le juge n'est utilisé pour conclure qu'après validation sur des annotations humaines (04_validate_judge.py).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from pfe.llm_client import build_chat_llm, invoke_timed

# Échelles du cookbook
SCALES: dict[str, int] = {"relevance": 5, "coherence": 5, "consistency": 5, "fluency": 3}
CRITERIA: tuple[str, ...] = tuple(SCALES)


class Score5(BaseModel):
    score: Literal[1, 2, 3, 4, 5]


class Score3(BaseModel):
    score: Literal[1, 2, 3]


class Score5Justified(BaseModel):
    score: Literal[1, 2, 3, 4, 5]
    justification: str = Field(..., max_length=400)


def schema_for(criterion: str) -> type[BaseModel]:
    if criterion == "consistency":
        return Score5Justified
    return Score3 if SCALES[criterion] == 3 else Score5


class GEvalJudge:
    """Note un résumé sur les 4 critères (4 appels au juge par patient)."""

    def __init__(self, judge_cfg: dict[str, Any], seed: int) -> None:
        self.prompts = {c: Path(judge_cfg["prompt_files"][c]).read_text(encoding="utf-8") for c in CRITERIA}
        self.models = {c: schema_for(c) for c in CRITERIA}
        self.llms = {
            c: build_chat_llm(judge_cfg, seed=seed, temperature=judge_cfg["temperature"],
                              max_tokens=judge_cfg["max_tokens_justification"] if c == "consistency"
                              else judge_cfg["max_tokens_score"],
                              json_schema=self.models[c].model_json_schema())
            for c in CRITERIA
        }

    def evaluate(self, document: str, summary: str, name: str | None = None) -> dict[str, Any]:
        """{'geval_relevance': int|None, ..., 'geval_consistency_justification': str|None, 'geval_latence_s': float}"""
        row: dict[str, Any] = {}
        latency = 0.0
        for c in CRITERIA:
            prompt = self.prompts[c].format(document=document, summary=summary)
            try:
                res = invoke_timed(self.llms[c], prompt, name=f"{name}:{c}" if name else c)
                latency += res["latency_s"]
                parsed = self.models[c].model_validate_json(res["raw_output"])
                row[f"geval_{c}"] = parsed.score
                if c == "consistency":
                    row["geval_consistency_justification"] = parsed.justification
            except (ValidationError, Exception) as err:  # un échec du juge ne doit pas arrêter l'évaluation
                row[f"geval_{c}"] = None
                if c == "consistency":
                    row["geval_consistency_justification"] = f"ÉCHEC DU JUGE : {type(err).__name__}: {err}"[:300]
        row["geval_latence_s"] = round(latency, 3)
        # Note globale normalisée 0-1 (moyenne des critères ramenés sur [0, 1]), suggestion du cookbook.
        normed = [(row[f"geval_{c}"] - 1) / (SCALES[c] - 1) for c in CRITERIA if row.get(f"geval_{c}") is not None]
        row["geval_global_01"] = round(sum(normed) / len(normed), 3) if len(normed) == len(CRITERIA) else None
        return row
