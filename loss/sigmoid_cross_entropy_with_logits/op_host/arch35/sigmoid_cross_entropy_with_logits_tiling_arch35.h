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
 * \file sigmoid_cross_entropy_with_logits_tiling_arch35.h
 * \brief Host-side tiling declarations for SigmoidCrossEntropyWithLogits (Ascend950)
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_ARCH35_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_ARCH35_H

#include <cstdint>
#include <vector>
#include <string>
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_util.h"
#include "register/op_impl_registry.h"
#include "../../op_kernel/arch35/sigmoid_cross_entropy_with_logits_tilingdata.h"

namespace optiling {

struct SigmoidCrossEntropyWithLogitsCompileInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
};

struct SigmoidCrossEntropyWithLogitsTilingParam {
    int64_t totalCoreNum{0};    // 平台总核数
    int64_t usedCoreNum{0};     // 实际使用核数
    int64_t ubSize{0};
    int64_t totalElements{0};   // 总元素数（reshape为1维）
    int64_t blockFormer{0};     // 每个核处理的元素数
    int64_t ubFormer{0};        // UB 每轮元素数
    int64_t ubLoopNumT{0};        // 尾核UB 每轮元素数
    int64_t ubLoopNum{0};       // UB 循环次数
    int64_t ubTail{0};          // 尾块元素数
    int64_t ubTailT{0};          // 尾核尾块元素数
    int64_t blockTailCore{0};   // 最后一个核处理的元素数
    int64_t dtypeSize{2};       // 默认 FP16
    int64_t workspaceSize{0};
};

ge::graphStatus TilingForSigmoidCrossEntropyWithLogits(gert::TilingContext* context);
ge::graphStatus TilingPrepareForSigmoidCrossEntropyWithLogits(gert::TilingParseContext* context);

class SigmoidCrossEntropyWithLogitsTiling {
public:
    explicit SigmoidCrossEntropyWithLogitsTiling(gert::TilingContext* context) : context_(context) {}
    ~SigmoidCrossEntropyWithLogitsTiling() {}
    
    ge::graphStatus DoTiling();

private:
    ge::graphStatus GetShape();
    ge::graphStatus GetPlatformInfo();
    ge::graphStatus ComputeTilingParams();
    ge::graphStatus SetTilingData();
    
    void PrintTilingData();

private:
    gert::TilingContext* context_ = nullptr;
    SigmoidCrossEntropyWithLogitsTilingData* tilingData_ = nullptr;
    SigmoidCrossEntropyWithLogitsTilingParam tilingParams_;
};

} // namespace optiling

#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_SIGMOID_CROSS_ENTROPY_WITH_LOGITS_ARCH35_H