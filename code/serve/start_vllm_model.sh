#!/usr/bin/env bash
# Lance un serveur vLLM en arrière-plan, épinglé sur une carte, accessible en local uniquement.
# Les paramètres (modèle, carte, port, mémoire) sont lus dans le YAML : rien n'est en dur ici.
#
# Usage (depuis ~/pfe/code) :
#   serve/start_vllm_model.sh                                   # modèle testé par défaut
#   serve/start_vllm_model.sh configs/models/autre_modele.yaml  # autre modèle
#   serve/start_vllm_model.sh configs/judge.yaml judge          # (utilisé par start_vllm_judge.sh)
set -euo pipefail

CONFIG="${1:-configs/models/biomistral_awq.yaml}"
SECTION="${2:-model}"
ROOT="${PFE_ROOT:-$HOME/pfe}"
VLLM_BIN="$ROOT/.venv-vllm/bin/vllm"       # environnement séparé pour vLLM (évite les conflits de torch)
PY="$ROOT/.venv/bin/python"

[ -x "$VLLM_BIN" ] || { echo "vLLM introuvable : $VLLM_BIN (voir README, installation)"; exit 1; }

# Lecture du YAML -> variables shell (NAME, GPU, PORT, ...)
eval "$("$PY" - "$CONFIG" "$SECTION" <<'EOF'
import shlex, sys, yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
base = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
s = cfg[sys.argv[2]]
v = {"NAME": s["name"], "ID": s["id"], "QUANT": s.get("quantization") or "",
     "MAXLEN": s["max_model_len"], "GPU": s["serve"]["gpu"], "PORT": s["serve"]["port"],
     "MEM": s["serve"]["gpu_memory_utilization"], "EXTRA": " ".join(s["serve"].get("extra_args", [])),
     "SEED": base["seed"]}
print("\n".join(f"{k}={shlex.quote(str(x))}" for k, x in v.items()))
EOF
)"

LOG="$ROOT/logs/vllm_${ID}.log"
PIDFILE="$ROOT/logs/vllm_${ID}.pid"
mkdir -p "$ROOT/logs"

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "Déjà lancé (PID $(cat "$PIDFILE")) : $NAME sur le port $PORT"; exit 0
fi
if ss -ltn | grep -q ":$PORT "; then
  echo "Port $PORT déjà utilisé (autre utilisateur ?). Changer serve.port dans $CONFIG."; exit 1
fi

echo "Occupation actuelle de la carte $GPU :"
nvidia-smi --id="$GPU" --query-gpu=name,memory.used,memory.total --format=csv,noheader \
  || echo "  (nvidia-smi indisponible : redémarrage du serveur nécessaire ?)"

QUANT_ARG=()
[ -n "$QUANT" ] && QUANT_ARG=(--quantization "$QUANT")

# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES="$GPU" nohup "$VLLM_BIN" serve "$NAME" \
  "${QUANT_ARG[@]}" --max-model-len "$MAXLEN" --gpu-memory-utilization "$MEM" \
  --seed "$SEED" --host 127.0.0.1 --port "$PORT" $EXTRA \
  > "$LOG" 2>&1 &
echo $! > "$PIDFILE"
echo "Lancé : $NAME | carte $GPU | http://127.0.0.1:$PORT | PID $(cat "$PIDFILE")"
echo "Chargement 2-5 min. Suivre : tail -f $LOG"
