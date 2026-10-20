/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h> // NOLINT
#include <iostream>
#include "infershape_test_util.h" // NOLINT
#include "ut_op_common.h"
#include "../../../op_graph/advance_step_proto.h"

namespace {
constexpr int64_t NUM_SEQS = 8;
constexpr int64_t NUM_QUERIES = 4;
constexpr int64_t BLOCK_SIZE = 2;

// 按原型声明的真实输入名逐个设置输入描述，可选输入一并给出，
// 确保推导回调拿到的是 AdvanceStep 注册输入而非空描述
void SetAdvanceStepInputs(ge::op::AdvanceStep& op, std::initializer_list<int64_t> stateShape,
                          std::initializer_list<int64_t> sampledShape, std::initializer_list<int64_t> blockTablesShape)
{
    op.UpdateInputDesc("input_tokens", create_desc(stateShape, ge::DT_INT64));
    op.UpdateInputDesc("sampled_token_ids", create_desc(sampledShape, ge::DT_INT64));
    op.UpdateInputDesc("input_positions", create_desc(stateShape, ge::DT_INT64));
    op.UpdateInputDesc("seq_lens", create_desc(stateShape, ge::DT_INT64));
    op.UpdateInputDesc("slot_mapping", create_desc(stateShape, ge::DT_INT64));
    op.UpdateInputDesc("block_tables", create_desc(blockTablesShape, ge::DT_INT64));
    op.UpdateInputDesc("spec_token", create_desc({NUM_SEQS, 2}, ge::DT_INT64));
    op.UpdateInputDesc("accepted_num", create_desc({NUM_SEQS}, ge::DT_INT64));
}

void ExpectOutputsShapeEquals(const ge::op::AdvanceStep& op, const std::vector<int64_t>& expected)
{
    for (size_t i = 0; i < 4; i++) {
        const auto dims = op.GetOutputDesc(i).GetShape().GetDims();
        EXPECT_EQ(dims.size(), expected.size());
        for (size_t d = 0; d < expected.size(); d++) {
            EXPECT_EQ(dims[d], expected[d]);
        }
    }
}
} // namespace

class AdvanceStep : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AdvanceStep SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AdvanceStep TearDown" << std::endl; }
};

// 4 个 inplace 状态张量输出与 input_tokens 同 shape：1-D 用例
// （InferDataType 已拆分至 op_graph，dtype 推导见 test_advance_step_infer_pass.cpp）
TEST_F(AdvanceStep, AdvanceStep_infershape_case_0)
{
    ge::op::AdvanceStep op;
    SetAdvanceStepInputs(op, {NUM_SEQS}, {NUM_QUERIES, 1}, {NUM_SEQS, 4});
    op.SetAttr("num_seqs", NUM_SEQS);
    op.SetAttr("num_queries", NUM_QUERIES);
    op.SetAttr("block_size", BLOCK_SIZE);

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    ExpectOutputsShapeEquals(op, {NUM_SEQS});
}

// 4 个 inplace 状态张量输出与 input_tokens 同 shape：2-D 用例
TEST_F(AdvanceStep, AdvanceStep_infershape_case_1)
{
    ge::op::AdvanceStep op;
    SetAdvanceStepInputs(op, {NUM_SEQS, 9}, {NUM_QUERIES, 1}, {NUM_SEQS, 4});
    op.SetAttr("num_seqs", NUM_SEQS);
    op.SetAttr("num_queries", NUM_QUERIES);
    op.SetAttr("block_size", BLOCK_SIZE);

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    ExpectOutputsShapeEquals(op, {NUM_SEQS, 9});
}
