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
 * \file max_pool3d_grad_ksize_one_tiling.cpp
 * \brief MaxPool3DGrad ksize=1 专用 tiling 实现 (NCDHW)。
 */

#include "max_pool3d_grad_ksize_one_tiling.h"

#include <algorithm>

#include "op_host/tiling_templates_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "util/math_util.h"

namespace optiling {
static constexpr int64_t UB_RESVERVED_SIZE = 1024;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t FLOAT16_SIZE = 2;

bool MaxPool3DGradKsizeOneTiling::IsCapable()
{
    if (inputData.dKernel != 1 || inputData.hKernel != 1 || inputData.wKernel != 1) {
        return false;
    }
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        return false;
    }

    // stride>1 时 y 行缓冲 + grad 行缓冲(均双缓冲)需放入 UB, 放不下则回退通用 NCDHW 路径
    bool isIdentity = (inputData.dStride == 1 && inputData.hStride == 1 && inputData.wStride == 1);
    if (!isIdentity) {
        int64_t dtypeSize = (inputData.inputDtype == ge::DT_FLOAT) ? FLOAT32_SIZE : FLOAT16_SIZE;
        int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context_);
        int64_t ubBlockElems = ubBlockSize / dtypeSize;
        int64_t vlT1 = Ops::Base::GetVRegSize(context_) / dtypeSize;
        int64_t gradRowBufElems = vlT1; // grad 缓冲最小为一个向量宽, 放不下时回退
        int64_t minW = std::min(inputData.wX, inputData.wStride); // 最小 W 切片 = 一个 stride
        int64_t outRowBufElems = Ops::Base::CeilAlign(minW, ubBlockElems);
        int64_t availableUb = ubSize_ - UB_RESVERVED_SIZE;
        if ((outRowBufElems + gradRowBufElems) * dtypeSize * DOUBLE_BUFFER > availableUb) {
            OP_LOGI("MaxPool3DGradKsizeOne", "row buffer exceeds UB, fallback");
            return false;
        }
    }
    return true;
}

ge::graphStatus MaxPool3DGradKsizeOneTiling::DoOpTiling() { return common_->DoOpTiling(context_, ubSize_, coreNum_); }

ge::graphStatus MaxPool3DGradKsizeOneTiling::PostTiling() { return common_->PostTiling(context_); }

uint64_t MaxPool3DGradKsizeOneTiling::GetTilingKey() const { return common_->GetTilingKey(); }

REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradKsizeOneTiling, 0);

} // namespace optiling
