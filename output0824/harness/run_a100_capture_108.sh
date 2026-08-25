#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/home/c00947812/ops-nn
TTK_ROOT=/home/c00947812/ops-test-kit
CANN_ROOT=/home/c00947812/Ascend_9.1.0/cann-9.1.0
VENDOR_ROOT="$REPO_ROOT/output0824/vendor_iso/vendors/custom_nn"
CASES="$REPO_ROOT/output0824/harness/ttk_apply_came_part3_precision_108.csv"
PLUGIN="$REPO_ROOT/output0824/harness/apply_came_part3_xpu_plugin.py"
CONFIG="$REPO_ROOT/output0824/harness/ttk_a100_gpu20102.yaml"
CAPTURE_HOOK="$REPO_ROOT/output0824/harness/a100_capture"
ARCHIVE="$REPO_ROOT/output0824/a100_reuse"
RESULT="$ARCHIVE/a100_capture_result.csv"
PROGRESS="$ARCHIVE/a100_capture_progress.log"

mkdir -p "$ARCHIVE"
cd "$REPO_ROOT"
set +u
source "$CANN_ROOT/set_env.sh"
set -u
export ASCEND_CUSTOM_OPP_PATH="$VENDOR_ROOT"
export A100_CAPTURE_ROOT="$ARCHIVE"

# The capture hook suppresses NPU device execution after release matching. TTK
# still regenerates the seeded inputs and dispatches the strict implementation.
PYTHONPATH="$CAPTURE_HOOK:$TTK_ROOT${PYTHONPATH:+:$PYTHONPATH}" python3 -m ttk kernel \
  -i "$CASES" -o "$RESULT" --plugin "$PLUGIN" --config "$CONFIG" \
  --provider torch --compare=cross_check -b=release -d=false --pc=1 \
  --seed=20260821 --run=1 --warmup=false --task-prof=false --xpu-perf \
  --po="$PROGRESS"

python3 "$REPO_ROOT/output0824/harness/generate_frozen_a100_cases.py" \
  --source "$CASES" --archive "$ARCHIVE" \
  --output "$ARCHIVE/frozen_108.csv" --expected 108

python3 "$REPO_ROOT/output0824/harness/audit_a100_archive.py" \
  --archive "$ARCHIVE" --cases "$CASES" --plugin "$PLUGIN" --expected 108 \
  --json-output "$ARCHIVE/archive_manifest.json" --index-output "$ARCHIVE/index.csv" \
  --frozen-cases "$ARCHIVE/frozen_108.csv" \
  --replay-hook "$REPO_ROOT/output0824/harness/a100_replay/sitecustomize.py"
