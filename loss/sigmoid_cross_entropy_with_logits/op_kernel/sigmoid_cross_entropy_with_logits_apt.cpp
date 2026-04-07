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
 * \file sigmoid_cross_entropy_with_logits_apt.cpp
 * \brief sigmoid_cross_entropy_with_logits_apt source file
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/sigmoid_cross_entropy_with_logits_dag.h"
#include "arch35/sigmoid_cross_entropy_with_logits_tiling_key.h"
#include "arch35/sigmoid_cross_entropy_with_logits_tiling_data.h"
#include "atvoss/elewise/elewise_sch.h"

using namespace AscendC;
using namespace SigmoidCrossEntropyWithLogitsOp;

template <uint64_t schMode>
__global__ __aicore__ void sigmoid_cross_entropy_with_logits(
    GM_ADDR predict, GM_ADDR target, GM_ADDR loss,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SigmoidCrossEntropyWithLogitsTilingData);
    GET_TILING_DATA_WITH_STRUCT(SigmoidCrossEntropyWithLogitsTilingData, tilingData, tiling);
    TPipe pipe;
    if constexpr (schMode == TILING_KEY_SEL_FP32_NO_CAST) {
        ElementwiseSch<schMode, SigmoidCrossEntropyWithLogitsDagNoCast<float>::OpDag> sch(&tilingData.elewiseTiling, &pipe);
        sch.Init(predict, target, loss);
        sch.Process();
    } else if constexpr (schMode == TILING_KEY_SEL_FP16_WITH_CAST) {
        ElementwiseSch<schMode, SigmoidCrossEntropyWithLogitsDagWithCast<half, float>::OpDag> sch(&tilingData.elewiseTiling, &pipe);
        sch.Init(predict, target, loss);
        sch.Process();
    } else {
        ElementwiseSch<schMode, SigmoidCrossEntropyWithLogitsDagWithCast<bfloat16_t, float>::OpDag> sch(&tilingData.elewiseTiling, &pipe);
        sch.Init(predict, target, loss);
        sch.Process();
    }
}
