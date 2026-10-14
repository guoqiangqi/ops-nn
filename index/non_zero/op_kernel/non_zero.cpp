/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file non_zero.cpp
 * \brief
 */

#include "arch22/non_zero.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void non_zero(GM_ADDR x, GM_ADDR y, GM_ADDR outShape, GM_ADDR workspace,
                                               GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    // 声明任务类型：MIX_AIV_1_0（1 AIC + N AIV），保证 SyncAll 硬件同步域正确；
    // AIC 核不参与本算子计算，直接返回（与直调工程 non_zero 实现一致）
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    if (g_coreType == AIC) {
        return;
    }
    // GetUserWorkspace 返回 workspace参数 + 16MB(2201 RESERVED_WORKSPACE)。
    // vendor 自定义 aclnn 路径下框架为 custom dynamic kernel 预留 sys 区，kernel 收到的
    // workspace 即 分配基址+16MB，tiling 必须上报 GetLibApiWorkSpaceSize()+user，否则 SMMU
    // fault(507035)。对比：built-in TBE(aclnnNonzero) 走 legacy 静态 kernel 路径，workspace
    // 即基址、无 16MB（见 tools/check_tbe_nonzero_ws.sh 实测）。
    GM_ADDR userWS = AscendC::GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }
    GET_TILING_DATA(tilingData, tiling);

    NonZero::NonZeroArch22 op;
    op.Init(x, y, outShape, userWS, &tilingData);
    op.Process();
}
