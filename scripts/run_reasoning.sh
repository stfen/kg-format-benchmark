#!/usr/bin/env bash
# Qwen3.5-2B with thinking (budget forcing) on a Linux machine with an NVIDIA GPU, in one command:
#
#   bash scripts/run_reasoning.sh          # every question (100 per benchmark)
#   bash scripts/run_reasoning.sh 13       # the first 13 questions per benchmark
#
# Over SSH, keep it running after logout: nohup bash scripts/run_reasoning.sh > reasoning.log 2>&1 &
# Running the script again continues an unfinished run instead of starting a new one.
# Result: one archive runs/<run>.tar.gz (predictions, summary.md, manifest, log); the summary is printed at the end.
set -euo pipefail
cd "$(dirname "$0")/.."

LIMIT="${1:-}"
CONFIG=configs/reasoning_qwen2b.yaml
PATTERN="reasoning_qwen2b"

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv sync --frozen
# Fast kernels for Qwen3.5's linear-attention layers; without them the run works, only slower.
uv pip install flash-linear-attention || echo "flash-linear-attention not installed, continuing without it"
uv pip install --only-binary :all: causal-conv1d || echo "causal-conv1d not installed, continuing without it"
uv run --no-sync python -c 'import torch; assert torch.cuda.is_available(), "no CUDA GPU visible"; print("GPU:", torch.cuda.get_device_name(0))'

UNFINISHED=$(uv run --no-sync python - "$PATTERN" <<'EOF'
import json, sys
from pathlib import Path
runs = sorted(Path("runs").glob(f"*{sys.argv[1]}*/manifest.json"), key=lambda path: path.stat().st_mtime)
if runs and json.loads(runs[-1].read_text()).get("status") != "finished":
    print(runs[-1].parent)
EOF
)
if [[ -n "$UNFINISHED" ]]; then
    echo "resuming $UNFINISHED"
    uv run --no-sync kgfb run --resume "$UNFINISHED"
    RUN_DIR="$UNFINISHED"
else
    uv run --no-sync kgfb run "$CONFIG" ${LIMIT:+--limit "$LIMIT"}
    RUN_DIR=$(ls -td runs/*"$PATTERN"* | grep -v '\.tar\.gz$' | head -1)
fi

tar -czf "$RUN_DIR.tar.gz" -C runs "$(basename "$RUN_DIR")"
echo
cat "$RUN_DIR/summary.md"
echo
echo "results: $RUN_DIR.tar.gz"
