#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TURBO="$ROOT/llama-cpp-turboquant"
MODEL="$TURBO/models/gemma-4-26B-A4B-it-qat-GGUF/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"
CUDA_MERGED="/nix/store/p49i1vrhcaw5nf2r3bwgmwfz5x8zgb14-cuda-merged-12.9/lib"

export LD_LIBRARY_PATH="/run/opengl-driver/lib:${CUDA_MERGED}:${TURBO}/build/bin:${LD_LIBRARY_PATH:-}"

exec "$TURBO/build/bin/llama-server" \
  -m "$MODEL" \
  -c "${CONTEXT:-98304}" \
  -ngl 999 \
  --cache-type-k q8_0 \
  --cache-type-v turbo3 \
  --flash-attn on \
  --host "${HOST:-127.0.0.1}" \
  --port "${PORT:-8080}" \
  "$@"
