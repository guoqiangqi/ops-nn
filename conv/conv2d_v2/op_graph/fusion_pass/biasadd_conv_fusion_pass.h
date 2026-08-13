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
 * \file biasadd_conv_fusion_pass.h
 * \brief conv-biasadd fusion pass (conv + biasadd/add --> conv with bias)
 */
#ifndef BIASADD_CONV_FUSION_PASS_H
#define BIASADD_CONV_FUSION_PASS_H

#include "ge/fusion/pass/pattern_fusion_pass.h"

namespace ops {
using namespace ge;
using namespace fusion;

/**
 * @brief 将 Conv 与 Add/BiasAdd 融合为带 bias 输入的 Conv。
 * @details 该类按照 PatternFusionPass 的 Patterns、MeetRequirements 和 Replacement 三个阶段完成匹配、检查和替换。
 */
class __attribute__((visibility("default"))) BiasaddConvFusionPass : public PatternFusionPass {
protected:
    /**
     * @brief 构造普通 Conv+Add/BiasAdd 模式和 R 模式的匹配模板。
     * @return 返回可供 PatternFusionPass 逐一匹配的 Pattern 列表。
     */
    std::vector<PatternUniqPtr> Patterns() override;

    /**
     * @brief 只读检查匹配结果是否满足 BiasAdd-Conv 融合条件。
     * @param[in] matchResult PatternFusionPass 提供的匹配结果。
     * @return 满足融合条件返回 true，返回 false 时保留原图并跳过替换。
     */
    bool MeetRequirements(const std::unique_ptr<MatchResult>& matchResult) override;

    /**
     * @brief 根据匹配结果构造 BiasAdd-Conv 的替换图。
     * @param[in] matchResult PatternFusionPass 提供的匹配结果。
     * @return 成功返回替换图，构图或描述恢复失败时返回空图指针。
     */
    std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult>& matchResult) override;
};
} // namespace ops

#endif // BIASADD_CONV_FUSION_PASS_H
