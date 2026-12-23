#!/bin/bash
# The benchmark with a free local language model in place of GPT-4o. The model writes and runs code,
# so the container needs no network: download the model first.
#
#   mkdir -p models out && curl -fL -C - -o models/qwen2.5-coder-7b-instruct-q4_k_m.gguf \
#     https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_k_m.gguf
#   docker run --rm --network none --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all --user "$(id -u):$(id -g)" \
#     -v "$PWD/models:/models:ro" -v "$PWD/out:/out" -e DEMO_OUT=/out \
#     osrr/yongchao98__code-as-symbolic-planner:demo docker/run_llm.sh --iterations 1
#
# Arguments go to docker/run_benchmark.py. Each task is run twice: "Code Answer" (0 guidance
# rounds), then the full method, which reuses its first answers. A stopped run continues from the answers
# stored in DEMO_OUT/requests. Without a GPU, llama.cpp uses the CPU.
set -euo pipefail
MODEL="/models/${MODEL_FILE:-qwen2.5-coder-7b-instruct-q4_k_m.gguf}"
[ -f "$MODEL" ] || { echo "Model not found: $MODEL (see the header of docker/run_llm.sh)"; exit 1; }
DEMO_OUT="${DEMO_OUT:-$(mktemp -d)}"
export DEMO_OUT
LOG="$DEMO_OUT/llama_server.log"
/opt/llama/llama-server -m "$MODEL" --host 127.0.0.1 --port 8081 -c "${CONTEXT:-24576}" -np 2 --kv-unified \
  -fa on -ctk q8_0 -ctv q8_0 -ngl "${GPU_LAYERS:-99}" --cache-ram 1024 >> "$LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER' EXIT
for _ in $(seq 300); do
  curl -fs http://127.0.0.1:8081/health > /dev/null && break
  kill -0 "$SERVER" || { tail -20 "$LOG"; exit 1; }
  sleep 1
done
echo "[demo] Stand-in model $(basename "$MODEL"), not GPT-4o: these are not the paper's results."
for mode in ${MODES:-code_answer method}; do
  rounds=()
  [ "$mode" = method ] || rounds=(--rounds 0)
  python docker/run_benchmark.py --llm http://127.0.0.1:8081/v1 --label "$mode" "$@" "${rounds[@]}"
done
