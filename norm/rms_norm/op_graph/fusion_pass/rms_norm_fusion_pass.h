/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NORM_RMS_NORM_FUSION_PASS_H_
#define OPS_NORM_RMS_NORM_FUSION_PASS_H_

#include "version/ge-compiler_version.h"

// PatternFusionPassV2 is unavailable in the CANN 9.0 compatibility build.
#if defined(GE_COMPILER_VERSION_NUM) && (GE_COMPILER_VERSION_NUM >= 90100000U)
#include <string>
#include "ge/fusion/pass/pattern_fusion_pass.h"

namespace ops {
class __attribute__((visibility("default"))) RmsNormFusionPass : public ge::fusion::PatternFusionPassV2 {
protected:
    std::vector<ge::fusion::PatternUniqPtr> Patterns() override;
    bool MeetRequirements(const std::unique_ptr<ge::fusion::MatchResult>& match,
                          ge::CustomPassContext& context) override;
    ge::fusion::GraphUniqPtr Replacement(const std::unique_ptr<ge::fusion::MatchResult>& match,
                                         ge::CustomPassContext& context) override;

private:
    ge::fusion::GraphUniqPtr replacement_;
    std::string outputName_;
};
} // namespace ops
#endif // GE_COMPILER_VERSION_NUM >= 90100000U
#endif
