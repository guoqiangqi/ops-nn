/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <gtest/gtest.h>

#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"

namespace {
class ChamferDistanceInferTest : public testing::Test {};

void RunShapeCase(gert::Shape xyz1, gert::Shape xyz2, ge::graphStatus expectedStatus,
                  const gert::Shape& expectedShape = {}, ge::DataType dtype1 = ge::DT_FLOAT,
                  ge::DataType dtype2 = ge::DT_FLOAT, bool missingXyz2 = false)
{
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("ChamferDistance");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);
    gert::Shape dist1 = {99}, dist2 = {99}, idx1 = {99}, idx2 = {99};
    std::vector<gert::Shape*> inputs = {&xyz1};
    if (!missingXyz2) {
        inputs.push_back(&xyz2);
    }
    auto faker = gert::InferShapeContextFaker();
    faker.SetOpType("ChamferDistance").NodeIoNum(inputs.size(), 4)
        .InputShapes(inputs).OutputShapes({&dist1, &dist2, &idx1, &idx2})
        .NodeInputTd(0, dtype1, ge::FORMAT_ND, ge::FORMAT_ND);
    if (!missingXyz2) {
        faker.NodeInputTd(1, dtype2, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    std::array<gert::Shape, 4> original;
    for (size_t i = 0; i < original.size(); ++i) {
        ASSERT_NE(context->GetOutputShape(i), nullptr);
        original[i] = *context->GetOutputShape(i);
    }
    ASSERT_EQ(opImpl->infer_shape(context), expectedStatus);
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_NE(context->GetOutputShape(i), nullptr);
        EXPECT_EQ(*context->GetOutputShape(i), expectedStatus == ge::GRAPH_SUCCESS ? expectedShape : original[i]);
    }
}

void RunDtypeCase(ge::DataType dtype1, ge::DataType dtype2, ge::graphStatus expectedStatus,
                  bool missingXyz2 = false)
{
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("ChamferDistance");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);
    std::array<ge::DataType, 4> outputs = {ge::DT_UNDEFINED, ge::DT_UNDEFINED,
                                         ge::DT_UNDEFINED, ge::DT_UNDEFINED};
    std::vector<void*> inputs = {&dtype1};
    if (!missingXyz2) {
        inputs.push_back(&dtype2);
    }
    auto holder = gert::InferDataTypeContextFaker()
        .SetOpType("ChamferDistance").NodeIoNum(inputs.size(), outputs.size())
        .InputDataTypes(inputs).OutputDataTypes({&outputs[0], &outputs[1], &outputs[2], &outputs[3]}).Build();
    auto* context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    std::array<ge::DataType, 4> original;
    for (size_t i = 0; i < outputs.size(); ++i) {
        original[i] = context->GetOutputDataType(i);
    }
    ASSERT_EQ(opImpl->infer_datatype(context), expectedStatus);
    const std::array<ge::DataType, 4> expected = {dtype1, dtype1, ge::DT_INT32, ge::DT_INT32};
    for (size_t i = 0; i < outputs.size(); ++i) {
        EXPECT_EQ(context->GetOutputDataType(i), expectedStatus == ge::GRAPH_SUCCESS ? expected[i] : original[i]);
    }
}

TEST_F(ChamferDistanceInferTest, SupportedDtypes)
{
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        RunShapeCase({2, 4, 8}, {2, 4, 8}, ge::GRAPH_SUCCESS, {4, 8}, dtype, dtype);
        RunDtypeCase(dtype, dtype, ge::GRAPH_SUCCESS);
    }
}

TEST_F(ChamferDistanceInferTest, EmptyTensors)
{
    RunShapeCase({2, 0, 8}, {2, 0, 8}, ge::GRAPH_SUCCESS, {0, 8});
    RunShapeCase({2, 4, 0}, {2, 4, 0}, ge::GRAPH_SUCCESS, {4, 0});
}

TEST_F(ChamferDistanceInferTest, RejectsInvalidCoordinateDimension)
{
    for (int64_t coordinate : {0, 1, 3}) {
        RunShapeCase({coordinate, 4, 8}, {coordinate, 4, 8}, ge::GRAPH_FAILED);
    }
}

TEST_F(ChamferDistanceInferTest, RejectsInvalidRank)
{
    RunShapeCase({4, 8}, {2, 4, 8}, ge::GRAPH_FAILED);
    RunShapeCase({2, 4, 8}, {4, 8}, ge::GRAPH_FAILED);
    RunShapeCase({}, {2, 4, 8}, ge::GRAPH_FAILED);
    RunShapeCase({2, 4, 8}, {}, ge::GRAPH_FAILED);
}

TEST_F(ChamferDistanceInferTest, RejectsShapeMismatch)
{
    RunShapeCase({2, 4, 8}, {2, 5, 8}, ge::GRAPH_FAILED);
    RunShapeCase({2, 4, 8}, {2, 4, 16}, ge::GRAPH_FAILED);
    RunShapeCase({2, 4, 8}, {3, 4, 8}, ge::GRAPH_FAILED);
}

TEST_F(ChamferDistanceInferTest, RejectsMissingXyz2)
{
    RunShapeCase({2, 4, 8}, {}, ge::GRAPH_FAILED, {}, ge::DT_FLOAT, ge::DT_FLOAT, true);
    RunDtypeCase(ge::DT_FLOAT, ge::DT_FLOAT, ge::GRAPH_FAILED, true);
}

TEST_F(ChamferDistanceInferTest, RejectsUnsupportedDtypes)
{
    for (auto dtype : {ge::DT_INT32, ge::DT_INT64, ge::DT_DOUBLE, ge::DT_BOOL, ge::DT_UNDEFINED}) {
        RunShapeCase({2, 4, 8}, {2, 4, 8}, ge::GRAPH_FAILED, {}, dtype, dtype);
        RunDtypeCase(dtype, dtype, ge::GRAPH_FAILED);
    }
}

TEST_F(ChamferDistanceInferTest, RejectsDtypeMismatch)
{
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT32}) {
        RunShapeCase({2, 4, 8}, {2, 4, 8}, ge::GRAPH_FAILED, {}, ge::DT_FLOAT, dtype);
        RunDtypeCase(ge::DT_FLOAT, dtype, ge::GRAPH_FAILED);
    }
}

TEST_F(ChamferDistanceInferTest, UnknownDimensions)
{
    RunShapeCase({-1, 4, 8}, {2, 4, 8}, ge::GRAPH_SUCCESS, {4, 8});
    RunShapeCase({2, -1, 8}, {2, 4, 8}, ge::GRAPH_SUCCESS, {-1, 8});
    RunShapeCase({2, 4, -1}, {2, 4, 8}, ge::GRAPH_SUCCESS, {4, -1});
    RunShapeCase({2, 4, 8}, {-1, -1, -1}, ge::GRAPH_SUCCESS, {4, 8});
    RunShapeCase({2, -1, 8}, {2, 4, 16}, ge::GRAPH_FAILED);
}

TEST_F(ChamferDistanceInferTest, UnknownRank)
{
    RunShapeCase({-2}, {-2}, ge::GRAPH_SUCCESS, {-2});
    RunShapeCase({-2}, {2, 4, 8}, ge::GRAPH_SUCCESS, {-2});
    RunShapeCase({2, 4, 8}, {-2}, ge::GRAPH_SUCCESS, {4, 8});
}

TEST_F(ChamferDistanceInferTest, UnknownRankDoesNotBypassKnownInputValidation)
{
    RunShapeCase({-2}, {3, 4, 8}, ge::GRAPH_FAILED);
    RunShapeCase({3, 4, 8}, {-2}, ge::GRAPH_FAILED);
    RunShapeCase({-2}, {4, 8}, ge::GRAPH_FAILED);
    RunShapeCase({4, 8}, {-2}, ge::GRAPH_FAILED);
}

TEST_F(ChamferDistanceInferTest, RejectsNullContext)
{
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("ChamferDistance");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);
    EXPECT_EQ(opImpl->infer_shape(nullptr), ge::GRAPH_FAILED);
    EXPECT_EQ(opImpl->infer_datatype(nullptr), ge::GRAPH_FAILED);
}
} // namespace
