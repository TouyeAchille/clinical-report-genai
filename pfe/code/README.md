# PFE – Résumés de séjour PARHAF : génération et évaluation (serveur local)

Entrée : documents PARHAF (`documents`, types `data.doc_types`). Référence : `structured_abstract`
(patients qui en ont un). Spécialité conservée pour filtrer les résultats. Suivi dans MLflow.

Serveur : 2 × RTX 2000 Ada (16 Go chacune). **Carte 0 = modèle testé, carte 1 = évaluation**
(LLM-juge, MiniCheck, BERTScore). Serveur partagé : vérifier `nvidia-smi` avant de lancer,
arrêter ses serveurs après usage (`serve/stop_all.sh`).

## Arborescence

| Chemin | Rôle |
| --- | --- |
| `configs/base.yaml` | Seed, chemins, MLflow, données, séparation, génération et évaluation par défaut |
| `configs/models/*.yaml` | Un fichier par modèle testé (nom, quantisation, carte, port, prompt) |
| `configs/judge.yaml` | LLM-juge G-Eval, ROUGE, BERTScore, détection de données identifiantes |
| `configs/colab.yaml` | Surcharge pour Google Colab (à mettre en dernier) |
| `prompts/` | Prompts versionnés (enregistrés dans chaque run MLflow) |
| `src/pfe/` | Bibliothèque : config, données, client vLLM, MLflow, schémas |
| `src/pfe/metrics/` | Une famille de métriques par fichier |
| `scripts/00…04` | Points d'entrée, à lancer dans l'ordre |
| `serve/` | Lancement / arrêt de vLLM et MLflow |
| `tests/` | Tests unitaires des métriques (`pytest -q`) |

Données, sorties, modèles et base MLflow sont hors de `code/` (dans `~/pfe/`) et jamais dans Git.

## Installation (une fois)

```bash
cd ~/pfe
# 1. Environnement du code
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip && pip install -r code/requirements.txt && pip install -e code
python -m spacy download fr_core_news_lg
pip freeze > code/requirements.lock.txt
deactivate
# 2. Environnement séparé pour vLLM (il impose sa version de torch)
python3 -m venv .venv-vllm && .venv-vllm/bin/pip install -U pip "vllm>=0.12"
# 3. Token Hugging Face et environnement
echo "hf_xxx" > .hf_token && chmod 600 .hf_token
source ~/pfe/env.sh          # à refaire à chaque connexion
cd ~/pfe/code && pytest -q    # les tests doivent passer
```

## Ordre d'exécution (toujours depuis `~/pfe/code`)

```bash
source ~/pfe/env.sh
serve/start_mlflow.sh                                   # suivi : tunnel SSH vers le port 15000

# 0. Séparation figée train/val/test (une seule fois), puis recopier le commit affiché
#    dans data.revision de configs/base.yaml
python scripts/00_prepare_data.py --config configs/base.yaml

# 1. Exploration (CPU) : fenêtre de tokens, remplissage de la référence, valeurs des modes
#    -> compléter evaluation.mode_vocab dans base.yaml avec outputs/explore/<modèle>/summary.md
python scripts/01_explore.py --config configs/base.yaml configs/models/biomistral_awq.yaml

# 2. Génération (carte 0). Essai rapide avec --n 40, puis jeu de validation complet
serve/start_vllm_model.sh
python scripts/02_generate.py --config configs/base.yaml configs/models/biomistral_awq.yaml --n 40

# 3. Évaluation (carte 1)
serve/start_vllm_judge.sh
CUDA_VISIBLE_DEVICES=1 python scripts/03_evaluate.py \
  --config configs/base.yaml configs/models/biomistral_awq.yaml configs/judge.yaml \
  --run-name biomistral-7b-awq__resume_sejour_v2__val__n40

# 4. Validation du juge et de la référence (~50 lignes annotées à la main)
python scripts/04_validate_judge.py --config configs/base.yaml configs/judge.yaml \
  --run-name <run> --make-template --n 50
#    ... remplir data/annotations/<run>__annotations.csv ...
python scripts/04_validate_judge.py --config configs/base.yaml configs/judge.yaml --run-name <run>

serve/stop_all.sh                                        # libérer les GPU
```

Les scripts 02 et 03 reprennent là où ils se sont arrêtés (lancer dans `tmux` pour les longs runs).

## Règles méthodologiques

- **Jeu de validation** pour régler prompts et paramètres ; **jeu de test** une seule fois par
  configuration finale. `load_split` refuse un fichier de jeu modifié depuis sa création.
- **Une variable à la fois** : changer le prompt, le modèle ou un paramètre, et donc le nom du run.
- **Un taux = un pourcentage + IC de Wilson à 95 % + n** (métriques `*_pct`, `*_ic_bas`, `*_ic_haut`, `*_n`).
- **Le juge n'est utilisé pour conclure** qu'après validation (kappa ≥ `judge.kappa_min`, étape 4).
- `structured_abstract` n'est pas vérifié par un humain : relire les lignes `a_relire` et mesurer son
  taux d'erreur (étape 4) avant de comparer un score à un seuil.

## Métriques

Demandées par l'encadrant (issue GitHub, d'après le cookbook OpenAI « How to evaluate abstractive summarization ») :

| Famille | Métriques | Fichier |
| --- | --- | --- |
| Traditionnelles | ROUGE-1/2/L (F-mesure, découpage français), BERTScore (mBERT et DrBERT) | `summarization.py`, `semantic.py` |
| LLM-juge (G-Eval) | relevance, coherence, consistency (1-5), fluency (1-3), note globale 0-1 ; justification pour consistency | `geval.py`, `prompts/geval_*.txt` |
| Latence | médiane, p95, débit | `performance.py` |
| Coût | coût pour 1 000 comptes rendus (heures GPU × coût horaire), énergie si mesurée | `performance.py` |

Complémentaires (fidélité et sécurité) :

| Famille | Métriques | Fichier |
| --- | --- | --- |
| Robustesse | `pct_json_valide`, `pct_skipped_context_overflow`, `pct_skipped_no_document` | `structural.py` |
| Exactitude | modes (liste fermée), durée exacte / ±1, F1 de présence ; codes (informatif seulement) | `fields.py` |
| Fidélité | nombres et codes non sourcés ; MiniCheck (désactivé par défaut) | `faithfulness.py` |
| Sécurité | données identifiantes dans les sorties (regex + spaCy) | `privacy.py` |

**Texte de référence pour ROUGE et BERTScore** : `structured_abstract` n'a pas de résumé rédigé. On compare les
valeurs des champs remplis dans la référence (libellés de diagnostic et d'acte, modes, durée) à celles des
mêmes champs de la sortie, sans les noms de champ ni les codes (voir `summarization.py`).
**Le juge G-Eval** note le résumé complet (champs + synthèse) face au document source, sans référence.

## Sur Google Colab (analyse du 04/12)

Notebook `notebooks/colab_analyse_metriques.ipynb`. Copier `code/` dans `MyDrive/pfe/code`, puis ajouter
`configs/colab.yaml` EN DERNIER à chaque `--config` (chemins Drive, MLflow local sauvegardé sur Drive,
une seule carte). Installation : `pip install -r requirements-colab.txt && pip install -e .`

## Points à vérifier (écrits de mémoire)

- Paramètre `structured_outputs` de vLLM (selon la version installée).
- API du paquet `minicheck` (désactivé par défaut).
- Modèle juge `Qwen/Qwen2.5-7B-Instruct-AWQ` : nom exact du dépôt, qualité en français, licence.
- `num_layers: 10` pour BERTScore avec DrBERT ; couche par défaut de bert_score pour mBERT.
- PARHAF : un seul split `train` ; documents fictifs.
