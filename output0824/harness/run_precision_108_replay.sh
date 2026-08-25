#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/home/c00947812/ops-nn
TTK_ROOT=/home/c00947812/ops-test-kit
CANN_ROOT=/home/c00947812/Ascend_9.1.0/cann-9.1.0
VENDOR_ROOT="${VENDOR_ROOT:-$REPO_ROOT/output0824/vendor_iso/vendors/custom_nn}"
CASES="$REPO_ROOT/output0824/a100_reuse/frozen_108.csv"
PLUGIN="$REPO_ROOT/output0824/harness/apply_came_part3_xpu_plugin.py"
REPLAY_HOOK="$REPO_ROOT/output0824/harness/a100_replay"
ARCHIVE="$REPO_ROOT/output0824/a100_reuse"
RESULT="${1:-$REPO_ROOT/output0824/a100_replay_result.csv}"

cd "$REPO_ROOT"
set +u
source "$CANN_ROOT/set_env.sh"
set -u
export ASCEND_CUSTOM_OPP_PATH="$VENDOR_ROOT"
export A100_REPLAY_ROOT="$ARCHIVE"

PYTHONPATH="$REPLAY_HOOK:$TTK_ROOT${PYTHONPATH:+:$PYTHONPATH}" python3 -m ttk kernel \
  -i "$CASES" -o "$RESULT" --plugin "$PLUGIN" \
  --provider torch --compare=cross_check -b=release -d=false --pc=1 \
  --seed=20260821 --run=1 --warmup=false --task-prof=false
