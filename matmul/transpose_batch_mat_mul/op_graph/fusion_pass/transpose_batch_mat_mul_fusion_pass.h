/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "platform/platform_info.h"

#ifndef NN_TRANSPOSE_BATCH_MAT_MUL_FUSION_PASS_H
#define NN_TRANSPOSE_BATCH_MAT_MUL_FUSION_PASS_H

namespace ops {
using namespace ge;
using namespace fusion;

struct TbmmPerms {
    std::vector<int64_t> permX1;
    std::vector<int64_t> permX2;
    std::vector<int64_t> permY;
};

class __attribute__((visibility("default"))) TransposeBatchMatMulFusionPass : public PatternFusionPass {
protected:
    std::vector<PatternUniqPtr> Patterns() override;

    bool MeetRequirements(const std::unique_ptr<MatchResult>& matchResult) override;

    std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult>& matchResult) override;

private:
    bool CheckPattern1Condition(const std::unique_ptr<MatchResult>& matchResult);
    bool CheckPattern2Condition(const std::unique_ptr<MatchResult>& matchResult);
    bool IsTargetPlatform();
    std::string GetPlatform();
    
    bool CheckBatchMatMulNodePattern1(const GNode& bmmNode, bool& hasTransNode1);
    bool CheckBatchMatMulNodePattern2(const GNode& bmmNode);
    bool CheckTransposeNode(const GNode& transNode, const std::vector<int64_t>& expectedPerm);
    bool CheckTransposeNodeFor950(const GNode& transNode, const std::vector<int64_t>& expectedPerm);
    bool GetTransposePermFor950(const GNode& transNode, std::vector<int64_t>& perm);
    
    bool CheckOptimizedBatch(const GNode& bmmNode);
    bool CheckShapeEqualToMul(const fe::PlatformInfo& platformInfo, uint64_t dtypeSize,
                              const std::vector<int64_t>& inputShapeX1, const std::vector<int64_t>& inputShapeX2);
    bool CheckIterBatchMatmul(const fe::PlatformInfo& platformInfo, uint64_t dtypeSize,
                              const std::vector<int64_t>& inputShapeX1, const std::vector<int64_t>& inputShapeX2);
    
    bool CheckReshapeNode(const GNode& reshapeNode);
    void GetBatchSplitFactor(const GNode& bmmNode, const GNode& transNode3);
    bool ProcessBatchSplit(const std::unique_ptr<MatchResult>& matchResult, const GNode& transNode3,
                           std::vector<int64_t>& outputShape);
    
    GraphUniqPtr BuildPattern1Replacement(const std::unique_ptr<MatchResult>& matchResult);
    GraphUniqPtr BuildPattern2Replacement(const std::unique_ptr<MatchResult>& matchResult);
    
    bool SetTbmmAttrs(GNode& tbmmNode, const TbmmPerms& perms, int64_t batchSplitFactor);

    std::string nodeName_;
    std::string currentPlatform_;
    int64_t batchSplitFactor_ = 1;
    int64_t batch_ = 1;
    bool x1TransFlag_ = false;
    bool x2TransFlag_ = false;
    std::vector<int64_t> tbmmShapeX1_;
    std::vector<int64_t> tbmmShapeX2_;
    std::vector<int64_t> tbmmShapeY_;
    Shape x1Shape_;
    Shape x2Shape_;
    Shape yShape_;
    
    GNode transNode1_;
    GNode transNode2_;
    GNode transNode3_;
    bool hasTransNode1_ = false;
    bool hasTransNode2_ = false;

    static const std::vector<int64_t> kPerm012;
    static const std::vector<int64_t> kPerm102;
    static const std::vector<int64_t> kPerm021;
    static const int32_t kPattern1InputDim = 3;
    static const int32_t kPattern2InputDim = 4;
};

}  // namespace ops
#endif  // NN_TRANSPOSE_BATCH_MAT_MUL_FUSION_PASS_H