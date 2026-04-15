/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "platform/platform_info.h"

#ifndef NN_BATCH_MATMUL_TO_TRANSPOSE_BATCH_MATMUL_FUSION_PASS_H
#define NN_BATCH_MATMUL_TO_TRANSPOSE_BATCH_MATMUL_FUSION_PASS_H

namespace ops {
using namespace ge;
using namespace fusion;
using namespace fe;
using NodePtr = std::shared_ptr<GNode>;

class __attribute__((visibility("default"))) BatchMatMul2TransposeBatchMatMulFusionPass : public PatternFusionPass {
protected:
    std::vector<PatternUniqPtr> Patterns() override;

    bool MeetRequirements(const std::unique_ptr<MatchResult>& match_result) override;

    std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult>& match_result) override;

private:
    bool IsPattern2(const std::unique_ptr<MatchResult>& match_result) const;
    bool CheckPattern1Conditions(const std::unique_ptr<MatchResult>& match_result, const std::string& soc_version) const;
    bool CheckPattern2Conditions(const std::unique_ptr<MatchResult>& match_result, const std::string& soc_version) const;
    bool CheckTransposeNode(const NodePtr& node, const std::vector<int64_t>& expected_perm) const;
    bool GetTransposePerm(const NodePtr& transpose_node, std::vector<int64_t>& perm_value) const;
    bool CheckOptimizedBatch(const std::vector<int64_t>& shape_x1,
                             const std::vector<int64_t>& shape_x2, DataType dtype) const;
    bool CheckShapeEqualToMul(const PlatformInfo& platform_info, uint64_t dtype_size,
                              const std::vector<int64_t>& shape_x1, const std::vector<int64_t>& shape_x2) const;
    bool CheckIterBatchMatmul(const PlatformInfo& platform_info, uint64_t dtype_size,
                              const std::vector<int64_t>& shape_x1, const std::vector<int64_t>& shape_x2) const;
};

static void GetInputsInfo(const std::vector<SubgraphInput>& subGraphInputs, std::vector<Shape>& inputShapes,
    std::vector<DataType>& inputDtypes, std::vector<Format>& inputFormats);
static Status InferShape(const GraphUniqPtr& replaceGraph, const std::vector<SubgraphInput>& subGraphInputs);

} //namespace ops
#endif // NN_BATCH_MATMUL_TO_TRANSPOSE_BATCH_MATMUL_FUSION_PASS_H
