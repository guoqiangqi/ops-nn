/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef NN_BATCHMATMUL_TO_BATCHMATMULV3_FUSION_PASS_H
#define NN_BATCHMATMUL_TO_BATCHMATMULV3_FUSION_PASS_H

#include "ge/fusion/pass/pattern_fusion_pass.h"

namespace ops {

struct BatchMatmulShapeInfo {
    std::string shapeStr = "";
    uint64_t l1Size = 512UL * 1024UL;
    uint64_t l2Size = 192UL * 1024UL * 1024UL;
    int32_t dtypeFlag = 0;
    bool haveBias = false;
    bool transX1 = false;
    bool transX2 = false;
    bool notFp16 = false;
    bool notBf16 = false;
    bool isDynamic = false;
    bool notNdFormat = false;
    bool notFp32 = false;
    bool nd2nzA = false;
    bool nd2nzB = false;
};

struct BatchMatmulShapeDtypeInfo {
    int64_t mDim = 1;
    int64_t kDim = 1;
    int64_t nDim = 1;
    int64_t dtypeASize = 2;
    int64_t dtypeBSize = 2;
    int64_t dtypeCSize = 2;
    int64_t innerA = 1;
    int64_t innerB = 1;
};

class __attribute__((visibility("default"))) BatchMatMulToBatchMatmulV3FusionPass
    : public ge::fusion::PatternFusionPass {
protected:
    std::vector<ge::fusion::PatternUniqPtr> Patterns() override;

    bool MeetRequirements(const std::unique_ptr<ge::fusion::MatchResult>& matchResult) override;

    std::unique_ptr<ge::Graph> Replacement(const std::unique_ptr<ge::fusion::MatchResult>& matchResult) override;

private:
    static bool ValidateNodeInputs(const ge::GNode& matchedNode);
};

} // namespace ops

#endif // NN_BATCHMATMUL_TO_BATCHMATMULV3_FUSION_PASS_H