"""BERTScore (Zhang et al., 2019) : similarité de sens entre texte prédit et texte de référence.

Ne détecte pas un chiffre faux : à lire avec les métriques de fidélité (consistency, nombres et codes
non sourcés). Plusieurs encodeurs peuvent être calculés (configs/judge.yaml, bertscore.models) :
- bert-base-multilingual-cased : modèle par défaut de bert_score pour le français, point de comparaison ;
- Dr-BERT/DrBERT-7GB : encodeur médical français.
"""
from __future__ import annotations

from typing import Any


class BertScorer:
    """Calcule BERTScore F1 par lots (un seul chargement du modèle)."""

    def __init__(self, model_type: str, num_layers: int | None, device: str, batch_size: int = 32,
                 use_fast_tokenizer: bool = False) -> None:
        self.model_type = model_type
        self.num_layers = num_layers   # None : couche par défaut de bert_score (modèles connus seulement)
        self.device = device
        self.batch_size = batch_size
        # DrBERT (tokenizer CamemBERT) : la version « lente » plante avec les transformers récents
        # (ValueError dans tokenization_camembert, constaté sur Colab le 02/12) ; la version rapide fonctionne.
        self.use_fast_tokenizer = use_fast_tokenizer

    def score(self, cands: list[str], refs: list[str]) -> list[float]:
        from bert_score import score

        if not cands:
            return []
        _p, _r, f1 = score(cands, refs, model_type=self.model_type, num_layers=self.num_layers,
                           device=self.device, batch_size=self.batch_size, verbose=False,
                           use_fast_tokenizer=self.use_fast_tokenizer)
        return [round(float(x), 4) for x in f1]

    def score_texts(self, refs: list[str], cands: list[str]) -> list[float | None]:
        """Un score par paire. None si la référence est vide ; 0.0 si la sortie est vide."""
        out: list[float | None] = []
        todo: list[int] = []
        for i, (r, c) in enumerate(zip(refs, cands)):
            if not r.strip():
                out.append(None)
            elif not c.strip():
                out.append(0.0)
            else:
                out.append(None)
                todo.append(i)
        scores = self.score([cands[i] for i in todo], [refs[i] for i in todo])
        for i, s in zip(todo, scores):
            out[i] = s
        return out


def short_name(model_type: str) -> str:
    """Nom de colonne court : 'Dr-BERT/DrBERT-7GB' -> 'drbert', 'bert-base-multilingual-cased' -> 'mbert'."""
    name = model_type.lower()
    if "drbert" in name:
        return "drbert"
    if "multilingual" in name:
        return "mbert"
    return name.split("/")[-1].replace("-", "_")


def models_from_config(cfg_bertscore: dict[str, Any]) -> list[dict[str, Any]]:
    return list(cfg_bertscore.get("models") or [])
