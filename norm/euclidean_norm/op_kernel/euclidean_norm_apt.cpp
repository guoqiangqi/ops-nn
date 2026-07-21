/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not, use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file euclidean_norm_apt.cpp
 * \brief EuclideanNorm 算子 kernel 入口分发（APT entry）。
 *
 * 模板参数 templateType / isEmptyTensor / isTailR / isFastRARA / isFast（由 TilingKey TPL_BOOL_DECL 编译期展开）
 *   + 输入 dtype（由 DTYPE_X 编译期实例化，框架按 fp16/bf16/fp32/int32 自动生成 4 份实例）
 *   normal    模板：templateType=0, isEmptyTensor=0, isTailR ∈ {0,1}, isFastRARA=0, isFast=0 → 4 × 2 = 8 份
 *   empty     模板：templateType=0, isEmptyTensor=1, isTailR 固定 0,      isFastRARA=0, isFast=0 → 4 × 1 = 4 份
 *   group     模板：templateType=1, isEmptyTensor=0, isTailR ∈ {0,1}, isFastRARA=0, isFast=0 → 4 × 2 = 8 份
 *   fast-RARA 模板：templateType=0, isEmptyTensor=0, isTailR 固定 0, isFastRARA=1, isFast=0 → 4 × 1 = 4 份
 *   fast      模板：templateType=0, isEmptyTensor=0, isTailR 固定 0, isFastRARA=0, isFast=1 → 4 × 1 = 4 份
 *   合计 28 份 binary。
 */
#include "arch35/euclidean_norm.h"
#include "arch35/euclidean_norm_empty.h"
#include "arch35/euclidean_norm_fast_rara.h"
#include "arch35/euclidean_norm_fast.h"

template <bool templateType, bool isEmptyTensor, bool isTailR, bool isFastRARA, bool isFast>
__global__ __aicore__ void euclidean_norm(GM_ADDR x, GM_ADDR axes, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(EuclideanNormTilingData);
    GET_TILING_DATA_WITH_STRUCT(EuclideanNormTilingData, tilingData, tiling);

    if constexpr (isFast) {
        // fast 模板（路径 A）：偶数轴 tail-R，fp32/fp16/bf16，连续大 burst + UB 内 ARAR 规约，两段式+workspace
        NsEuclideanNorm::EuclideanNormFastKernel<DTYPE_X> op;
        op.Init(x, y, workspace, &tilingData);
        op.Process();
        (void)axes;
    } else if constexpr (isFastRARA) {
        // fast-RARA 模板（路径 B）：7 轴 tail-A，fp32/fp16/bf16，连续大 burst 载入 + UB 内 RARA 规约，无 workspace
        NsEuclideanNorm::EuclideanNormFastRARAKernel<DTYPE_X> op;
        op.Init(x, y, &tilingData);
        op.Process();
        (void)axes;
        (void)workspace;
    } else if constexpr (isEmptyTensor) {
        NsEuclideanNorm::EuclideanNormEmptyKernel<DTYPE_X> op;
        op.Init(y, &tilingData);
        op.Process();
        (void)x;
        (void)axes;
        (void)workspace;
    } else if constexpr (templateType) {
        // Group 模板：A×R 2D 分核 Phase 1 → SyncAll → Phase 2 RA mini-kernel
        NsEuclideanNorm::EuclideanNormKernel<DTYPE_X, isTailR> op;
        op.InitGroup(x, y, workspace, &tilingData);
        op.ProcessGroup();
        (void)axes;
    } else {
        NsEuclideanNorm::EuclideanNormKernel<DTYPE_X, isTailR> op;
        op.Init(x, y, &tilingData);
        op.Process();
        (void)axes;
        (void)workspace;
    }
}
