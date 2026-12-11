"""Client LangChain vers les serveurs vLLM locaux (modèle testé et juge)."""
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # imports lourds seulement pour le typage
    from langchain_openai import ChatOpenAI


def base_url(section: dict[str, Any]) -> str:
    """URL du serveur vLLM d'une section `model` ou `judge` (toujours en local)."""
    return f"http://127.0.0.1:{section['serve']['port']}/v1"


def wait_for_server(url: str, timeout_s: int = 900) -> None:
    """Attend que le serveur vLLM réponde (le chargement d'un modèle prend quelques minutes)."""
    import requests

    health_url = url.removesuffix("/v1") + "/health"
    start = time.time()
    while time.time() - start < timeout_s:
        try:
            if requests.get(health_url, timeout=5).status_code == 200:
                return
        except requests.ConnectionError:
            pass
        time.sleep(5)
    raise TimeoutError(f"Serveur vLLM injoignable : {health_url} (voir ~/pfe/logs/)")


def server_is_up(url: str) -> bool:
    try:
        import requests

        return requests.get(url.removesuffix("/v1") + "/health", timeout=3).status_code == 200
    except Exception:
        return False


class TokenCounter:
    """Compte les tokens comme le modèle les verra (gabarit de chat inclus)."""

    def __init__(self, name: str) -> None:
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)

    def count_text(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def count_prompt(self, prompt: str) -> int:
        if getattr(self.tok, "chat_template", None):
            rendered = self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        else:  # repli : format Mistral Instruct
            rendered = f"<s>[INST] {prompt} [/INST]"
        return self.count_text(rendered)


def build_chat_llm(
    section: dict[str, Any],
    seed: int,
    temperature: float,
    max_tokens: int,
    json_schema: dict[str, Any] | None = None,
    repetition_penalty: float = 1.0,
) -> "ChatOpenAI":
    """Client vers vLLM, avec décodage contraint par un schéma JSON si fourni.

    `structured_outputs` et `repetition_penalty` sont propres à vLLM (transmis via extra_body ;
    `structured_outputs` remplace `guided_json` depuis vLLM 0.12 environ, à vérifier selon la version).
    """
    from langchain_openai import ChatOpenAI

    extra: dict[str, Any] = {"repetition_penalty": repetition_penalty}
    if json_schema is not None:
        extra["structured_outputs"] = {"json": json_schema}
    return ChatOpenAI(
        model=section["name"],
        base_url=base_url(section),
        api_key="EMPTY",            # serveur local sans authentification
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
        timeout=600,
        max_retries=1,
        extra_body=extra,
    )


def invoke_timed(llm: "ChatOpenAI", prompt: str, name: str | None = None,
                 max_tokens: int | None = None) -> dict[str, Any]:
    """Appel unique sans message system (le gabarit Mistral v0.1 ne l'accepte pas).

    `name` (ex. l'identifiant patient) nomme l'appel dans les traces MLflow.
    `max_tokens` remplace, pour cet appel seulement, la limite de sortie du client.
    """
    from langchain_core.messages import HumanMessage

    runnable = llm.bind(max_tokens=max_tokens) if max_tokens else llm
    t0 = time.perf_counter()
    msg = runnable.invoke([HumanMessage(content=prompt)], config={"run_name": name} if name else None)
    return {
        "latency_s": round(time.perf_counter() - t0, 3),
        "usage": dict(msg.usage_metadata or {}),
        "raw_output": msg.content,
    }
