#!/usr/bin/env bash
# Lance le LLM-juge (section `judge` de configs/judge.yaml) sur sa carte. Depuis ~/pfe/code :
#   serve/start_vllm_judge.sh
set -euo pipefail
exec "$(dirname "$0")/start_vllm_model.sh" "${1:-configs/judge.yaml}" judge
