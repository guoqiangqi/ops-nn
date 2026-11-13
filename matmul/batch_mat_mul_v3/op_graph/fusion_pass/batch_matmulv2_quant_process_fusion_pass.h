/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef BATCH_MATMULV2_QUANT_PROCESS_FUSION_PASS_H_
#define BATCH_MATMULV2_QUANT_PROCESS_FUSION_PASS_H_

#include <cstdint>
#include <vector>

#include "fusion_pass/bias_optimize_quant_rollback_base.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"

namespace ops {
/*
 *  fusion pattern
 *           input
 *               \
 *             AscendQuant
 *                \
 *                 v
 *     weights--->BatchMatmulV2--->AscendDequant--->output
 *                ^          ^
 *               /          /
 *              /          /
 *           bias      deq_scale
 *
 * 说明: CheckOpSupported 使用基类默认实现(GeUtils::CheckNodeSupportOnAicore 查算子信息库,
 * 与 canndev 旧 fe CheckOpSupported 语义等价)。不同于 dwconv2d 因 950 包缺 depthwise TBE
 * 实现需 intrinsic 特判兜底, 本算子实现齐全(ops-info 可查), 无需覆写。
 */
class __attribute__((visibility("default"))) BatchMatmulV2QuantProcessFusionPass
    : public ge::fusion::FusionBasePass,
      public BiasOptimizeQuantRollbackBase {
public:
    ge::Status Run(ge::GraphPtr& graph, ge::CustomPassContext& passContext) override;

protected:
    ge::Status GetQuantProcessMode(const ge::GNodePtr& quantNode, const ge::GNodePtr& cubeNode,
                                   QuantProcessMode& quantProcessMode) override;

    ge::Status ProcessBiasInput(ge::Graph& graph, const ge::GNodePtr& cubeNode) override;

private:
    std::vector<int64_t> GetBiasShape(const ge::GNodePtr& cubeNode) const;
};
} // namespace ops

#endif // BATCH_MATMULV2_QUANT_PROCESS_FUSION_PASS_H_
