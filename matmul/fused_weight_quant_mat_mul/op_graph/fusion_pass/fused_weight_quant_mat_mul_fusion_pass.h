/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * You should obtain a copy of the License at
 *
 * http://www.hiascend.com/hiascend/cann_open_source
 */

#ifndef NN_FUSED_WEIGHT_QUANT_MAT_MUL_FUSION_PASS_H
#define NN_FUSED_WEIGHT_QUANT_MAT_MUL_FUSION_PASS_H

#include "ge/fusion/pass/fusion_base_pass.h"

namespace ops {

// WQBMMV2 + Relu → FusedWeightQuantMatMul（子模式 a：两算子融合，仅 1952/NpuArch 5102）
// 参考 anti_quant_matmul_fusion_pass 的 FusionBasePass 手动遍历模式。
class __attribute__((visibility("default"))) FusedWeightQuantMatMulFusionPass : public ge::fusion::FusionBasePass {
public:
    ge::Status Run(ge::GraphPtr& graph, ge::CustomPassContext& passContext) override;
};

} // namespace ops

#endif // NN_FUSED_WEIGHT_QUANT_MAT_MUL_FUSION_PASS_H
