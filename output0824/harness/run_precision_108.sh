#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/home/c00947812/ops-nn
TTK_ROOT=/home/c00947812/ops-test-kit
CANN_ROOT=/home/c00947812/Ascend_9.1.0/cann-9.1.0
VENDOR_ROOT="$REPO_ROOT/output0824/vendor_iso/vendors/custom_nn"
CASES="$REPO_ROOT/output0824/harness/ttk_apply_came_part3_precision_108.csv"
PLUGIN="$REPO_ROOT/output0824/harness/apply_came_part3_xpu_plugin.py"
CONFIG="$REPO_ROOT/output0824/harness/ttk_a100_gpu20102.yaml"
RESULT_DIR="$REPO_ROOT/output0824/02_precision"
RESULT="$RESULT_DIR/precision_108_result.csv"
AUDIT="$RESULT_DIR/precision_108_audit.json"
PROGRESS="$RESULT_DIR/precision_108_progress.log"
RESULT_TMP="$RESULT_DIR/precision_108_result.running.$$.csv"
FRESHNESS=/home/c00947812/myOpen/changwei-op-dev/scripts/check_freshness.sh

mkdir -p "$RESULT_DIR/freshness_pre"
trap 'rm -f "$RESULT_TMP"' EXIT
cd "$REPO_ROOT"

set +u
source "$CANN_ROOT/set_env.sh"
set -u
export ASCEND_CUSTOM_OPP_PATH="$VENDOR_ROOT"

bash "$FRESHNESS" "$RESULT_DIR/freshness_pre" "$VENDOR_ROOT"

PYTHONPATH="$TTK_ROOT${PYTHONPATH:+:$PYTHONPATH}" python3 -m ttk kernel \
  -i "$CASES" -o "$RESULT_TMP" --plugin "$PLUGIN" --config "$CONFIG" \
  --provider torch --compare=cross_check -b=release -d=false --pc=1 \
  --seed=20260821 --run=1 --warmup=false --task-prof=false --po="$PROGRESS"
mv "$RESULT_TMP" "$RESULT"

set +e
python3 "$REPO_ROOT/output0824/harness/audit_results.py" \
  precision "$RESULT" --cases "$CASES" --expected 108 --json-output "$AUDIT"
audit_rc=$?
set -e

ln -f "$RESULT" "$REPO_ROOT/output0824/precision_108_result.csv"
ln -f "$AUDIT" "$REPO_ROOT/output0824/precision_108_audit.json"
bash "$FRESHNESS" "$RESULT_DIR" "$VENDOR_ROOT"
exit "$audit_rc"
