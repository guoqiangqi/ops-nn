/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "gtest/gtest.h"
#include "../../../op_host/op_api/aclnn_tf_scatter_add.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

namespace {
struct EmptyTensorCase {
    const char* name;
    std::vector<int64_t> varShape;
    std::vector<int64_t> indicesShape;
    std::vector<int64_t> updatesShape;
    aclnnStatus expected;
};

class TfScatterAddEmptyTest : public testing::TestWithParam<EmptyTensorCase> {};

TEST_P(TfScatterAddEmptyTest, CheckWorkspaceSize)
{
    const auto& testCase = GetParam();
    for (const auto indexType : {ACL_INT32, ACL_INT64}) {
        SCOPED_TRACE(indexType);
        auto varRef = TensorDesc(testCase.varShape, ACL_FLOAT, ACL_FORMAT_ND);
        auto indices = TensorDesc(testCase.indicesShape, indexType, ACL_FORMAT_ND);
        auto updates = TensorDesc(testCase.updatesShape, ACL_FLOAT, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnTfScatterAdd, INPUT(varRef, indices, updates), OUTPUT());
        uint64_t workspaceSize = 1;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), testCase.expected);
        if (testCase.expected == ACLNN_SUCCESS) {
            EXPECT_EQ(workspaceSize, 0U);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    EmptyInputs, TfScatterAddEmptyTest,
    testing::Values(EmptyTensorCase{"ScatterAddFirstDim", {0, 3}, {1}, {1, 3}, ACLNN_ERR_PARAM_INVALID},
                    EmptyTensorCase{"ScatterNdFirstDim", {0, 3}, {1, 1}, {1, 3}, ACLNN_ERR_PARAM_INVALID},
                    EmptyTensorCase{"ScatterAddFirstAndLastDim", {0, 0}, {1}, {1, 0}, ACLNN_ERR_PARAM_INVALID},
                    EmptyTensorCase{"ScatterNdFirstAndLastDim", {0, 0}, {1, 1}, {1, 0}, ACLNN_ERR_PARAM_INVALID},
                    EmptyTensorCase{"ScatterAddLastDim", {3, 0}, {1}, {1, 0}, ACLNN_SUCCESS},
                    EmptyTensorCase{"ScatterNdLastDim", {3, 0}, {1, 1}, {1, 0}, ACLNN_SUCCESS},
                    EmptyTensorCase{"ScatterAddMiddleDim", {2, 0, 3}, {1}, {1, 0, 3}, ACLNN_SUCCESS},
                    EmptyTensorCase{"ScatterNdMiddleDim", {2, 0, 3}, {1, 1}, {1, 0, 3}, ACLNN_SUCCESS},
                    EmptyTensorCase{"ScatterAddLastDimInvalidUpdates", {3, 0}, {1}, {1, 1}, ACLNN_ERR_PARAM_INVALID},
                    EmptyTensorCase{"ScatterNdLastDimInvalidUpdates", {3, 0}, {1, 1}, {1, 1}, ACLNN_ERR_PARAM_INVALID},
                    EmptyTensorCase{"ScalarVar", {}, {1}, {1}, ACLNN_ERR_PARAM_INVALID},
                    EmptyTensorCase{"ScatterAddEmptyIndices", {0, 3}, {0}, {0, 3}, ACLNN_SUCCESS},
                    EmptyTensorCase{"ScatterNdEmptyIndices", {0, 3}, {0, 1}, {0, 3}, ACLNN_SUCCESS},
                    EmptyTensorCase{"ScatterAddEmptyIndicesLastDim", {3, 0}, {0}, {0, 0}, ACLNN_SUCCESS},
                    EmptyTensorCase{"ScatterNdEmptyIndicesLastDim", {3, 0}, {0, 1}, {0, 0}, ACLNN_SUCCESS},
                    EmptyTensorCase{"ScatterAddNonemptyVar", {3, 3}, {0}, {0, 3}, ACLNN_SUCCESS},
                    EmptyTensorCase{"ScatterNdNonemptyVar", {3, 3}, {0, 1}, {0, 3}, ACLNN_SUCCESS}),
    [](const testing::TestParamInfo<EmptyTensorCase>& info) { return info.param.name; });
} // namespace
