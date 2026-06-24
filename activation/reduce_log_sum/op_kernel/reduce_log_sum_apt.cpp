/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file reduce_log_sum_apt.cpp
 * \brief ReduceLogSum kernel entry on Ascend950 (arch35).
 *
 * 入口签名遵循 framework 协议：
 *   (input0=x, input1=axes, output0=y, workspace, tiling)
 *
 * axes 是 host 值依赖输入；kernel 不读 axes 的 GM 内容。
 * workspace = 0（normal 模板核间无依赖）。
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

#include "arch35/reduce_log_sum_tiling_data.h"
#include "arch35/reduce_log_sum_tiling_key.h"
#include "arch35/reduce_log_sum.h"
#include "arch35/reduce_log_sum_empty.h"

using namespace AscendC;

template <bool isTailR>
__global__ __aicore__ void reduce_log_sum(GM_ADDR x, GM_ADDR axes, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // ── 注册 tiling 并获取 tilingdata ──
    REGISTER_TILING_DEFAULT(ReduceLogSumTilingData);
    GET_TILING_DATA_WITH_STRUCT(ReduceLogSumTilingData, tilingData, tiling);

    (void)axes;      // host 已消费，kernel 不读
    (void)workspace; // normal 模板核间无依赖，workspace=0

    // EMPTY_A: usedCoreNum=0 → 所有核早退（零计算、零 IO）
    if (tilingData.usedCoreNum == 0) {
        // EMPTY_A has usedCoreNum=0 and SetBlockDim(1).
        // Only blockIdx=0 arrives; all cores return immediately.
        return;
    }

    if (GetBlockIdx() >= static_cast<int64_t>(tilingData.usedCoreNum)) {
        return;
    }

    // ── Normal 模板 ──
    ReduceLogSumKernel<DTYPE_X, isTailR> op;
    op.Init(x, y, &tilingData);
    op.Process();
}
