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
 * \file rms_norm_s_dynamic_mx_quant_apt.cpp
 * \brief RmsNormSDynamicMxQuant kernel entry (regbase mode)
 *
 * TilingKey 编码规则（百位 + 十位 + 个位）：
 *   百位: 模板策略   1=full_load, 2=split_d(预留)
 *   十位: 优化模式   0=normal, 1=high_perf(预留)
 *   个位: 预留       0=default
 *
 *   100 = full_load + normal（当前唯一实现）
 *   110 = full_load + high_perf（预留）
 *   200 = split_d + normal（预留）
 *
 * 数据类型不编码进 TilingKey，由 binary 选择在编译期确定：
 *   DTYPE_X / DTYPE_GAMMA / DTYPE_Y 宏由编译系统根据 binary.json 自动设定
 * scale_alg 通过 tiling data 运行时读取
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/rms_norm_s_dynamic_mx_quant_full_load.h"

using namespace AscendC;

// TilingKey 编码: 百位(模板策略) + 十位(优化模式) + 个位(预留)
// 百位: 1=full_load, 2=split_d(预留)
// 十位: 0=normal, 1=high_perf(预留)
// 个位: 0=default
// 100 = full_load + normal（当前唯一实现）

extern "C" __global__ __aicore__ void rms_norm_s_dynamic_mx_quant(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR smooth_scale,
    GM_ADDR y, GM_ADDR mxscale, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if (TILING_KEY_IS(100)) {
        GET_TILING_DATA_WITH_STRUCT(RmsNormSDmqFullLoadTilingData, tilingData, tiling);
        KernelRmsNormSDynamicMxQuant<DTYPE_X, DTYPE_GAMMA, DTYPE_Y> op;
        op.Init(x, gamma, smooth_scale, y, mxscale, workspace, &tilingData);
        op.Process();
    }
}
