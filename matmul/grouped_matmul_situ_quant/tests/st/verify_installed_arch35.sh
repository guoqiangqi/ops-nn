#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Validate an already installed/sourced package on an Ascend950 server.
set -euo pipefail

test_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${test_dir}/../../../.." && pwd)"
install_root="${1:-/home/custom}"
log_dir="${2:-${repo_root}/build_out/gmsq_validation_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${log_dir}"
vendor_env="${install_root}/vendors/custom_nn/bin/set_env.bash"
if [[ ! -f "${vendor_env}" ]]; then
    echo "ERROR: missing installed vendor environment: ${vendor_env}" >&2
    exit 1
fi
# Use the installation selected by this command, not a previously sourced one.
# Vendor environment scripts may read optional unset variables.
set +u
source "${vendor_env}"
set -u

python3 - "${test_dir}/.." <<'PY' 2>&1 | tee "${log_dir}/environment.log"
import os
import sys
import torch
import torch_npu
sys.path.insert(0, sys.argv[1])
from device_health import preflight_device
preflight_device(torch)
if not torch.npu.is_available():
    sys.exit('ERROR: an Ascend950 device is required; validation was not run.')
device = torch.npu.get_device_name()
if not device.startswith('Ascend950'):
    sys.exit(f'ERROR: requires Ascend950, found {device}')
print('device:', device)
print('torch:', torch.__version__)
print('torch_npu:', torch_npu.__version__)
print('ASCEND_HOME_PATH:', os.environ.get('ASCEND_HOME_PATH', ''))
print('ASCEND_CUSTOM_OPP_PATH:', os.environ.get('ASCEND_CUSTOM_OPP_PATH', ''))
PY

cd "${repo_root}"
# A successful example launch alone does not verify numerical correctness.
GMSQ_TILE_POLICY=aligned bash build.sh -u --ophost --ops=grouped_matmul_situ_quant \
    --vendor_name="${install_root}" --soc=ascend950 2>&1 | tee "${log_dir}/ophost.log"
# Reproduce the first kernel fault from 2026-10-16 before larger workloads.
python3 "${test_dir}/test_grouped_matmul_situ_quant_precision.py" \
    --diagnose-pipeline --only mx_odd_final_expert 2>&1 | tee "${log_dir}/pipeline_odd_final.log"
python3 "${test_dir}/test_grouped_matmul_situ_quant_precision.py" \
    --only mx_shared_ub_reuse 2>&1 | tee "${log_dir}/precision_shared_ub.log"
bash build.sh --run_example grouped_matmul_situ_quant eager cust \
    --vendor_name="${install_root}" --soc=ascend950 2>&1 | tee "${log_dir}/example.log"
# build.sh can print usage and exit zero when positional arguments are missing.
# Require the marker emitted only AFTER the example's real stream sync.
if ! grep -Fq '[EXAMPLE] fused stream synchronized successfully' "${log_dir}/example.log"; then
    echo "ERROR: no successful example stream synchronization; validation STOPPED." >&2
    exit 1
fi
python3 "${test_dir}/test_grouped_matmul_situ_quant_precision.py" \
    --check-guard 2>&1 | tee "${log_dir}/precision_guard.log"
python3 "${test_dir}/test_grouped_matmul_situ_quant_precision.py" \
    --suite all --case-logs "${log_dir}/cases" 2>&1 | tee "${log_dir}/precision_all.log"
GMSQ_TILE_POLICY=legacy python3 "${test_dir}/test_grouped_matmul_situ_quant_precision.py" \
    --only mx_n96_scale_overlap 2>&1 | tee "${log_dir}/precision_legacy_n96.log"
GMSQ_TILE_POLICY=wide python3 "${test_dir}/test_grouped_matmul_situ_quant_precision.py" \
    --only mx_compact_k_tail4160 2>&1 | tee "${log_dir}/precision_wide_k_tail.log"
python3 "${test_dir}/../perf/benchmark_cann92_single_vs_fused.py" \
    2>&1 | tee "${log_dir}/perf_a5_m1539.log"
python3 "${test_dir}/../perf/benchmark_cann92_single_vs_fused.py" \
    --experts 14 --m 1024 2>&1 | tee "${log_dir}/perf_m1024.log"
echo "PASS: host UT, example, accuracy guard, all precision cases, A5/M1024 accuracy-preflight and timing."
echo "Validation logs: ${log_dir}"
