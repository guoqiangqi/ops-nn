/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h> // NOLINT
#include <iostream>
#include <vector>
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "../../../op_graph/group_norm_grad_proto.h"

namespace {
ge::graphStatus RunInferDtype(std::vector<ge::DataType> inDtypes, std::vector<ge::DataType>& outDtypes)
{
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GroupNormGrad")->infer_datatype;
    if (data_type_func == nullptr) {
        return ge::GRAPH_FAILED;
    }
    std::vector<void*> inputRefs;
    std::vector<void*> outputRefs;
    for (auto& dtype : inDtypes) {
        inputRefs.push_back(&dtype);
    }
    for (auto& dtype : outDtypes) {
        outputRefs.push_back(&dtype);
    }
    auto faker = gert::InferDataTypeContextFaker();
    faker.NodeIoNum(inDtypes.size(), outDtypes.size()).InputDataTypes(inputRefs).OutputDataTypes(outputRefs);
    for (size_t i = 0; i < inDtypes.size(); ++i) {
        faker.NodeInputTd(static_cast<int32_t>(i), inDtypes[i], ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto contextHolder = faker.Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ret = data_type_func(context);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    for (size_t i = 0; i < outDtypes.size(); ++i) {
        outDtypes[i] = context->GetOutputDataType(i);
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

class GroupNormGradProto : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GroupNormGrad Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GroupNormGrad Proto Test TearDown" << std::endl; }
};

TEST_F(GroupNormGradProto, group_norm_grad_infershape_test)
{
    ge::op::GroupNormGrad op;
    op.UpdateInputDesc("dy", create_desc({24, 1152, 64, 64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("mean", create_desc({24, 32}, ge::DT_FLOAT16));
    op.UpdateInputDesc("rstd", create_desc({24, 32}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({24, 1152, 64, 64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({1152}, ge::DT_FLOAT16));
    op.SetAttr("num_groups", 32);
    Runtime2TestParam param{{"num_groups"}};

    auto ret = InferShapeTest(op, param);
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

    auto output_desc1 = op.GetOutputDescByName("dx");
    auto output_desc2 = op.GetOutputDescByName("dgamma");
    auto output_desc3 = op.GetOutputDescByName("dbeta");
    std::vector<int64_t> expected_output_shape1 = {24, 1152, 64, 64};
    std::vector<int64_t> expected_output_shape2 = {1152};
    std::vector<int64_t> expected_output_shape3 = {1152};
    EXPECT_EQ(output_desc1.GetShape().GetDims(), expected_output_shape1);
    EXPECT_EQ(output_desc2.GetShape().GetDims(), expected_output_shape2);
    EXPECT_EQ(output_desc3.GetShape().GetDims(), expected_output_shape3);
}

// 全同 dtype：dx/dgamma/dbeta 均跟随输入
TEST_F(GroupNormGradProto, group_norm_grad_inferdtype_same_dtype_test)
{
    std::vector<ge::DataType> inDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                          ge::DT_FLOAT16};
    std::vector<ge::DataType> outDtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    ASSERT_EQ(RunInferDtype(inDtypes, outDtypes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(outDtypes[0], ge::DT_FLOAT16);
    EXPECT_EQ(outDtypes[1], ge::DT_FLOAT16);
    EXPECT_EQ(outDtypes[2], ge::DT_FLOAT16);
}

// 混合精度 fp16+f32：dx 跟随 dy，dgamma/dbeta 跟随 gamma
TEST_F(GroupNormGradProto, group_norm_grad_inferdtype_mixed_f16f32_test)
{
    std::vector<ge::DataType> inDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT};
    std::vector<ge::DataType> outDtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    ASSERT_EQ(RunInferDtype(inDtypes, outDtypes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(outDtypes[0], ge::DT_FLOAT16);
    EXPECT_EQ(outDtypes[1], ge::DT_FLOAT);
    EXPECT_EQ(outDtypes[2], ge::DT_FLOAT);
}

// 混合精度 bf16+f32：dx 跟随 dy，dgamma/dbeta 跟随 gamma
TEST_F(GroupNormGradProto, group_norm_grad_inferdtype_mixed_bf16f32_test)
{
    std::vector<ge::DataType> inDtypes = {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT};
    std::vector<ge::DataType> outDtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    ASSERT_EQ(RunInferDtype(inDtypes, outDtypes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(outDtypes[0], ge::DT_BF16);
    EXPECT_EQ(outDtypes[1], ge::DT_FLOAT);
    EXPECT_EQ(outDtypes[2], ge::DT_FLOAT);
}

// 判别用例：mean 与 gamma dtype 不一致时，dgamma/dbeta 跟随 gamma（而非 mean）
// （该输入组合不满足 tiling 的参数同 dtype 校验，会被 tiling 拒绝；此处仅锁定 inferdtype 锚点）
TEST_F(GroupNormGradProto, group_norm_grad_inferdtype_gamma_ne_mean_test)
{
    std::vector<ge::DataType> inDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT16};
    std::vector<ge::DataType> outDtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    ASSERT_EQ(RunInferDtype(inDtypes, outDtypes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(outDtypes[0], ge::DT_FLOAT16);
    EXPECT_EQ(outDtypes[1], ge::DT_FLOAT16);
    EXPECT_EQ(outDtypes[2], ge::DT_FLOAT16);
}
