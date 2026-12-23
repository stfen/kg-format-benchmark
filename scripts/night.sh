#!/usr/bin/env bash
# One night on one Linux station (D11, D12). Every station runs it with the same RUN_DIR and CONFIG and its own
# models; the first one creates the run folder, every later session resumes it.
#
#   [SHARD=K/N] scripts/night.sh RUN_DIR CONFIG MODEL_KEY...
#
#   RUN_DIR    the run folder on the shared file system
#   CONFIG     experiment config, e.g. configs/phase3/main.yaml (a run folder refuses any other config)
#   MODEL_KEY  the models of this station, one after another, by key or alias, e.g. qwen2b-think
#
# SHARD=K/N answers only part K of N of the questions, so N stations can share one slow model. Keep a model's N the
# same until it is finished: parts of different N overlap.
# UNTIL (default 07:30) is the local time before which the session pauses. KGFB_LOCAL (default /var/tmp/$USER/kgfb)
# is a folder on a local disk for this station's Python environment and, unless HF_HOME is set, its Hugging Face cache.
# Output goes to RUN_DIR/logs/night-<host>-<time>.log, next to the session's own log.
set -euo pipefail

if [[ $# -lt 3 ]]; then
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
RUN_DIR=$1
CONFIG=$2
shift 2  # the models are left in "$@"
SHARD=${SHARD:-}
UNTIL=${UNTIL:-07:30}
LOCAL_DIR=${KGFB_LOCAL:-/var/tmp/$USER/kgfb}
cd "$(dirname "$0")/.."

# The repository is shared, so its .venv would be synced by every station at once: keep the environment local.
export UV_PROJECT_ENVIRONMENT="$LOCAL_DIR/venv"
export HF_HOME="${HF_HOME:-$LOCAL_DIR/huggingface}"
export PATH="$HOME/.local/bin:$PATH"  # uv, under cron

mkdir -p "$LOCAL_DIR" "$RUN_DIR/logs"
exec >>"$RUN_DIR/logs/night-$(hostname -s)-$(date +%Y%m%dT%H%M%S).log" 2>&1
echo "$(date +%Y-%m-%dT%H:%M:%S%z) $(hostname): $CONFIG, models $*${SHARD:+ (part $SHARD)}, until $UNTIL, HF_HOME $HF_HOME"

uv sync --frozen
"$UV_PROJECT_ENVIRONMENT/bin/python" -c 'import torch; assert torch.cuda.is_available(), "no CUDA GPU visible"'
# Without `uv run` in between, a stop signal (e.g. from cron) reaches kgfb exactly once: it finishes the unit and pauses.
exec "$UV_PROJECT_ENVIRONMENT/bin/kgfb" run "$CONFIG" --run-dir "$RUN_DIR" --models "$@" ${SHARD:+--shard "$SHARD"} --until "$UNTIL"
