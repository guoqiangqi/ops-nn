#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# One-click 950 test: build op -> install -> ophost UT.
# Run on the 950 (yellow-zone) host: bash scripts/run_950_test.sh
# Expects CANN env sourced (ASCEND_HOME_PATH set).
# ----------------------------------------------------------------------------
set -e

: "${ASCEND_HOME_PATH:?Need CANN env. Run: source <cann>/set_env.sh}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

echo "==== [1/3] build 950 op package ===="
bash build.sh --pkg --soc=ascend950 --vendor_name=custom --ops=foreach_add_list -j8

echo "==== [2/3] install custom op ===="
bash build_out/cann-ops-nn-custom_linux-aarch64.run --quiet
export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib:${LD_LIBRARY_PATH}"

echo "==== [3/3] ophost UT (incl. int16/int8/uint8 tiling) ===="
bash build.sh -u --ophost --ops=foreach_add_list --soc=ascend950

echo "==== done ===="
