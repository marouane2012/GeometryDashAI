#!/usr/bin/env bash
# Launch the harness brain: Qwen3.5-9B (9.65B, general-purpose, multimodal)
# served by llama.cpp with vision (mmproj) on a separate port from the
# 35B session model. Free, local, no API keys.
set -euo pipefail

MODEL=${MODEL:-/home/marouane/models/Qwen3.5-9B-Q4_K_M.gguf}
MMPROJ=${MMPROJ:-/home/marouane/models/mmproj-F16.gguf}
PORT=${PORT:-9932}
NGL=${NGL:-4}          # layers on the 3060; the rest run on CPU because
                       # most VRAM is held by the session model
CTX=${CTX:-4096}

exec llama serve \
  -m "$MODEL" \
  --mmproj "$MMPROJ" \
  --alias qwen35-9b \
  --host 127.0.0.1 --port "$PORT" \
  -c "$CTX" -ngl "$NGL" -fa on \
  --jinja \
  --no-mmproj-offload \
  -t 8 \
  --no-webui