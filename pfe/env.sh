# Environnement du projet. À charger à chaque connexion :  source ~/pfe/env.sh
# Ne contient aucun secret : le token est lu dans ~/pfe/.hf_token (chmod 600).

export PFE_ROOT="$HOME/pfe"

# Caches des modèles dans le dossier du projet (pas dans ~/.cache, partagé et limité)
export HF_HOME="$PFE_ROOT/models/hf"
export VLLM_CACHE_ROOT="$PFE_ROOT/models/vllm"
export TOKENIZERS_PARALLELISM=false

# Token Hugging Face (accès à PARHAF et aux modèles soumis à conditions)
if [ -f "$PFE_ROOT/.hf_token" ]; then
  HF_TOKEN="$(cat "$PFE_ROOT/.hf_token")"
  export HF_TOKEN
fi

# Environnement Python du code
# shellcheck disable=SC1091
source "$PFE_ROOT/.venv/bin/activate"
cd "$PFE_ROOT/code" || return
