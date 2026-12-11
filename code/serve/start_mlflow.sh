#!/usr/bin/env bash
# Lance le serveur MLflow local (base SQLite + artefacts dans ~/pfe/mlflow), écoute en local seulement.
# Depuis votre PC : ssh -L 15000:127.0.0.1:15000 <user>@<serveur>, puis http://localhost:15000
set -euo pipefail

ROOT="${PFE_ROOT:-$HOME/pfe}"
PY="$ROOT/.venv/bin/python"
# Port lu dans configs/base.yaml (mlflow.tracking_uri) pour rester cohérent avec les scripts.
PORT="$("$PY" -c "import yaml; from urllib.parse import urlparse; \
print(urlparse(yaml.safe_load(open('configs/base.yaml'))['mlflow']['tracking_uri']).port)")"
LOG="$ROOT/logs/mlflow.log"
PIDFILE="$ROOT/logs/mlflow.pid"
mkdir -p "$ROOT/logs" "$ROOT/mlflow/artifacts"

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "MLflow déjà lancé (PID $(cat "$PIDFILE")) sur le port $PORT"; exit 0
fi
if ss -ltn | grep -q ":$PORT "; then
  echo "Port $PORT déjà utilisé. Changer mlflow.tracking_uri dans configs/base.yaml."; exit 1
fi

nohup "$ROOT/.venv/bin/mlflow" server \
  --backend-store-uri "sqlite:///$ROOT/mlflow/mlflow.db" \
  --artifacts-destination "$ROOT/mlflow/artifacts" \
  --host 127.0.0.1 --port "$PORT" \
  > "$LOG" 2>&1 &
echo $! > "$PIDFILE"
echo "MLflow : http://127.0.0.1:$PORT (PID $(cat "$PIDFILE")) | logs : $LOG"
