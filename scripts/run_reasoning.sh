#!/usr/bin/env bash
# One model with thinking (budget forcing) on one Linux machine with an NVIDIA GPU, in one command:
#
#   bash scripts/run_reasoning.sh MODEL [--dry-run] [--limit N]
#
#   MODEL       qwen0.8b | qwen2b | gemma2b   (config: configs/reasoning_<MODEL>.yaml)
#   --dry-run   answer 1 question per benchmark (15 generations), then print the estimated time of the real run
#   --limit N   at most N questions per benchmark (default: all 100)
#
# Over SSH, keep it running after logout:
#   nohup bash scripts/run_reasoning.sh qwen2b > reasoning_qwen2b.log 2>&1 &
# Running the same command again continues an unfinished run instead of starting a new one.
# Result: one archive runs/<run>.tar.gz (predictions, summary.md, manifest, log); the summary is printed at the end.
set -euo pipefail
cd "$(dirname "$0")/.."

usage() { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }

MODEL="${1:-}"
[[ -z "$MODEL" || "$MODEL" == -* ]] && usage
shift
DRY_RUN=0
LIMIT=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --limit) LIMIT="${2:?--limit needs a number}"; shift 2 ;;
        *) usage ;;
    esac
done
CONFIG="configs/reasoning_${MODEL}.yaml"
[[ -f "$CONFIG" ]] || { echo "unknown model '$MODEL': $CONFIG does not exist"; usage; }
NAME="reasoning_${MODEL}"
RUN_LIMIT=$([[ $DRY_RUN == 1 ]] && echo 1 || echo "$LIMIT")

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv sync --frozen
# Fast kernels for Qwen3.5's linear-attention layers; without them the run works, only slower.
uv pip install flash-linear-attention || echo "flash-linear-attention not installed, continuing without it"
uv pip install --only-binary :all: causal-conv1d || echo "causal-conv1d not installed, continuing without it"
uv run --no-sync python -c 'import torch; assert torch.cuda.is_available(), "no CUDA GPU visible"; print("GPU:", torch.cuda.get_device_name(0))'

# The newest run folder of this config with the same --limit, if it did not finish.
UNFINISHED=$(uv run --no-sync python - "$NAME" "$RUN_LIMIT" <<'EOF'
import json, re, sys
from pathlib import Path
name, limit = sys.argv[1], sys.argv[2]
def same_limit(path):
    found = re.search(r"_limit(\d+)(?:_\d+)?$", path.name)
    return (found.group(1) if found else "") == limit
runs = [path for path in Path("runs").glob(f"*_{name}_*") if path.is_dir() and same_limit(path)]
runs.sort(key=lambda path: path.stat().st_mtime)
if runs and json.loads((runs[-1] / "manifest.json").read_text()).get("status") != "finished":
    print(runs[-1])
EOF
)
if [[ -n "$UNFINISHED" ]]; then
    echo "resuming $UNFINISHED"
    uv run --no-sync kgfb run --resume "$UNFINISHED"
    RUN_DIR="$UNFINISHED"
else
    uv run --no-sync kgfb run "$CONFIG" ${RUN_LIMIT:+--limit "$RUN_LIMIT"}
    RUN_DIR=$(ls -td runs/*_"$NAME"_* | grep -v '\.tar\.gz$' | head -1)
fi

if [[ $DRY_RUN == 1 ]]; then
    uv run --no-sync python - "$RUN_DIR" "$CONFIG" "$LIMIT" <<'EOF'
import json, sys
from pathlib import Path
from kg_format_benchmark.pipeline import load_config, select_questions
run_dir, config_path, limit = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
rows = [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text().splitlines()]
rows = [row for row in rows if row["error"] is None]
seconds = sum(row["seconds"] for row in rows) / len(rows)
forced = sum(bool(row.get("thinking_forced")) for row in rows)
load = sum(model["load_seconds"] for model in json.loads((run_dir / "manifest.json").read_text())["models"].values())
config = load_config(config_path)
config = config.with_limit(int(limit)) if limit else config
total = sum(len(questions) for questions in select_questions(config).values()) * len(config.conditions)
print(f"\ndry run: {len(rows)} generations, {seconds:.1f} s per generation, "
      f"thinking cut at the budget in {forced}/{len(rows)}, model load {load:.0f} s")
print(f"estimated real run: {total} generations x {seconds:.1f} s = {total * seconds / 3600:.1f} h")
print(f"dry run folder: {run_dir}")
EOF
    exit 0
fi

tar -czf "$RUN_DIR.tar.gz" -C runs "$(basename "$RUN_DIR")"
echo
cat "$RUN_DIR/summary.md"
echo
echo "results: $RUN_DIR.tar.gz"
