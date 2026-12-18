#!/usr/bin/env bash
# Use a dedicated server. The exit handler stops only its own child.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
out=results/v2/s10/units
mkdir -p "$out"
if [[ -e "$out/responses.jsonl" ]]; then
    echo 'Preserve recorded inference. Run in a clean copy without responses.jsonl.' >&2
    exit 1
fi
if curl -s --max-time 2 http://127.0.0.1:18630/health >/dev/null; then
    echo 'Port 18630 is already in use.' >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES=0
export CUDA_CACHE_PATH="$PWD/$out/cuda-cache"
upstream/llama.cpp/build-cu/bin/llama-server -m models/instruct.gguf \
    --alias instruct -ngl 99 -c 24576 -np 4 -t 6 --host 127.0.0.1 \
    --port 18630 --no-webui --no-slots --no-context-shift \
    >"$out/server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for _ in {1..120}; do
    if ! kill -0 "$pid" 2>/dev/null; then tail -20 "$out/server.log"; exit 1; fi
    if curl -fs --max-time 2 http://127.0.0.1:18630/health >/dev/null; then
        .venv/bin/python -B experiments/v2/s10/units/followup.py infer
        exit 0
    fi
    sleep 1
done
echo 'Server startup timed out.' >&2
exit 1
