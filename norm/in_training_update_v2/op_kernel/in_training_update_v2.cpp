/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file in_training_update_v2.cpp
 * \brief in_training_update_v2 kernel entry (Ascend950 / arch35 only)
 */

#include "kernel_operator.h"
#include "arch35/in_training_update_v2_tiling_data.h"
#include "arch35/in_training_update_v2_tiling_key.h"
#include "arch35/in_training_update_v2.h"

using namespace AscendC;

// Kernel 入口为函数模板（uint32_t OPTIONAL_MODE），与 ASCENDC_TPL_UINT 调用约定一致；
// 不加 extern "C"（模板无法持 C linkage，框架经自动生成 wrapper 解析符号）。
// TilingKey 恰好 4 个（OPTIONAL_MODE=0..3，DC-02）；dtype 由 DTYPE_X 承接（fp32/fp16）。
// 迭代二：四模板全量实例化——模式 0/2 非仿射完整链、模式 1/3 两遍仿射、
// 模式 2/3 momentum 历史统计更新；FP16 双向完整 CastTrait（DC-17）。
template <uint32_t OPTIONAL_MODE>
__global__ __aicore__ void in_training_update_v2(GM_ADDR x, GM_ADDR sum, GM_ADDR square_sum, GM_ADDR gamma,
                                                 GM_ADDR beta, GM_ADDR mean, GM_ADDR variance, GM_ADDR y,
                                                 GM_ADDR batch_mean, GM_ADDR batch_variance, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(INTrainingUpdateV2TilingData);
    (void)workspace; // workspace 恒为 0（DC-18），不使用
    GET_TILING_DATA_WITH_STRUCT(INTrainingUpdateV2TilingData, tilingData, tiling);
    INTrainingUpdateV2Ops::INTrainingUpdateV2Kernel<DTYPE_X, OPTIONAL_MODE> op(&tilingData);
    op.Init(x, sum, square_sum, gamma, beta, mean, variance, y, batch_mean, batch_variance);
    op.Process();
}
