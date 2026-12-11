#!/usr/bin/env bash
# Arrête VOS serveurs (vLLM et MLflow) lancés par les scripts serve/ : libère les GPU pour les autres.
#   serve/stop_all.sh          # tout arrêter
#   serve/stop_all.sh vllm     # seulement les serveurs vLLM (MLflow reste consultable)
set -uo pipefail

ROOT="${PFE_ROOT:-$HOME/pfe}"
FILTER="${1:-}"

shopt -s nullglob
for pidfile in "$ROOT"/logs/*.pid; do
  name="$(basename "$pidfile" .pid)"
  [[ -n "$FILTER" && "$name" != "$FILTER"* ]] && continue
  pid="$(cat "$pidfile")"
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid" && echo "Arrêté : $name (PID $pid)"
    # vLLM lance des processus enfants : on attend leur fin pour que la mémoire GPU soit libérée.
    for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid" && echo "  (forcé)"
  fi
  rm -f "$pidfile"
done
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv 2>/dev/null || true
