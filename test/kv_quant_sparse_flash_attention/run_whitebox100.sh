#!/usr/bin/env bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# Run inside the 40021 zwh_dsl container. The final base case includes ACLGraph.
set -eo pipefail
source /home/z00957671/cann_dev/1029/cann/set_env.sh >/dev/null
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
record=/home/z00957671/qsfa_dsl_perf/smla_record/0001_mqsmla_buffer_analysis/46_whitebox100_aclgraph
export TMPDIR="$(mktemp -d "$record/tmp/pytest_replay.XXXXXX")"
export QSFA_BUILD_ROOT="$TMPDIR" CANNBOTDSL_BUILD_ROOT="$TMPDIR"
export CANNBOTDSL_CACHE_DIR="$record/tmp/jit_cache"
export CANNBOTDSL_CACHE_DISK_DISABLE=0 CANNBOTDSL_CACHE_MEM_DISABLE=0
export CANNBOTDSL_NPU_ARCH=dav-3510 QSFA_KERNEL_TIMEOUT_SECONDS=30
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd "$repo"
exec flock -x "$record/../.qsfa_npu_device0.lock" \
    /root/miniconda3/envs/zwh/bin/python -m pytest test/kv_quant_sparse_flash_attention -q "$@"
