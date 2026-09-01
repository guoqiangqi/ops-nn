#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# One-click 950 test: build op -> install -> gen golden -> run boundary driver.
# Run on the 950 (yellow-zone) host: bash scripts/run_950_test.sh
# Expects CANN env sourced (ASCEND_HOME_PATH set). Exit code = #failed cases.
# ----------------------------------------------------------------------------
set -e

: "${ASCEND_HOME_PATH:?Need CANN env. Run: source <cann>/set_env.sh}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

echo "==== [1/4] build 950 op package ===="
bash build.sh --pkg --soc=ascend950 --vendor_name=custom --ops=foreach_add_list -j8

echo "==== [2/4] install custom op ===="
bash build_out/cann-ops-nn-custom_linux-aarch64.run --quiet
export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib:${LD_LIBRARY_PATH}"

echo "==== [3/4] generate golden (numpy int64) ===="
GOLDEN_DIR="foreach/foreach_add_list/tests/st/aclnnForeachAddListV2/golden"
( cd "$(dirname "$GOLDEN_DIR")" && python3 gen_golden.py )

echo "==== [4/4] run boundary driver (int8/int16/uint8 wraparound) ===="
export GOLDEN_DIR="${REPO}/${GOLDEN_DIR}"
bash build.sh --run_example foreach_add_list eager cust --vendor_name=custom \
    --example_name=foreach_add_list_v2_int8 --soc=ascend950

echo "==== done ===="
