#!/usr/bin/env bash
# Run one verified local model. Only the server started here is stopped.
set -euo pipefail
cd "$(dirname "$0")/.."
tag="${1:?supply instruct or think}"
[[ "$tag" == instruct || "$tag" == think ]]
d=results/s10
if [[ "${2:-}" == --equation ]]; then d=results/s10/equation; fi
mkdir -p "$d"
server=upstream/llama.cpp/build-cu/bin/llama-server
model="models/$tag.gguf"
[[ "$(stat -c %s "$model")" == 4471999712 ]]
expected=$(.venv/bin/python -c "import json;print(json.load(open('models/$tag.json'))['layers'][0]['digest'].split(':')[1])")
printf '%s  %s\n' "$expected" "$model" | sha256sum -c -
if curl -s --max-time 2 http://127.0.0.1:18630/health >/dev/null; then
    echo 'Port 18630 is already in use.' >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES=0
"$server" -m "$model" --alias "$tag" -ngl 99 -c 24576 -np 4 -t 6 \
    --host 127.0.0.1 --port 18630 --no-webui --no-slots --no-context-shift \
    >"$d/$tag-server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for _ in {1..120}; do
    if ! kill -0 "$pid" 2>/dev/null; then tail -20 "$d/$tag-server.log"; exit 1; fi
    if curl -fs --max-time 2 http://127.0.0.1:18630/health >/dev/null; then
        .venv/bin/python experiments/s10.py "$@"
        exit 0
    fi
    sleep 1
done
echo 'Local server startup timed out.' >&2
exit 1
