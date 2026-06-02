/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>

#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "log/log.h"
#include "ut_op_util.h"
#include "../../../op_graph/rms_norm_dynamic_quant_proto.h"

using namespace std;
using namespace ge;

namespace {
const std::string OP_TYPE = "RmsNormDynamicQuant";
constexpr int kInputNum = 5;
constexpr int kOutputNum = 4;
}  // namespace

class RmsNormDynamicQuantInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "RmsNormDynamicQuantInfershapeTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "RmsNormDynamicQuantInfershapeTest TearDown" << std::endl;
    }
};

// ---------------------------------------------------------------------------
// RunInferShape — build context, call infer_shape, return status.
//                 Copies checkOutputIdx's shape into outShape for the caller to verify.
// ---------------------------------------------------------------------------
static ge::graphStatus RunInferShape(
    gert::StorageShape& xShape,
    gert::StorageShape& gammaShape,
    gert::StorageShape& y1Shape,
    gert::StorageShape& y2Shape,
    gert::StorageShape& scaleShape,
    const vector<pair<string, Ops::NN::AnyValue>>& attrs,
    ge::DataType xDtype,
    ge::DataType yDtype,
    int checkOutputIdx,
    vector<int64_t>& outShape)
{
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE.c_str());
    EXPECT_NE(opImpl, nullptr);
    auto inferShapeFunc = opImpl->infer_shape;
    EXPECT_NE(inferShapeFunc, nullptr);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(kInputNum, kOutputNum)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &gammaShape, &gammaShape, &gammaShape, &gammaShape})
                      .OutputShapes({&y1Shape, &y2Shape, &scaleShape, &scaleShape})
                      .NodeAttrs(attrs)
                      .NodeInputTd(0, xDtype, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(1, xDtype, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(2, xDtype, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(3, xDtype, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(4, xDtype, FORMAT_ND, FORMAT_ND)
                      .NodeOutputTd(0, yDtype, FORMAT_ND, FORMAT_ND)
                      .NodeOutputTd(1, yDtype, FORMAT_ND, FORMAT_ND)
                      .NodeOutputTd(2, DT_FLOAT, FORMAT_ND, FORMAT_ND)
                      .NodeOutputTd(3, DT_FLOAT, FORMAT_ND, FORMAT_ND)
                      .Build();

    auto* ctx = holder.GetContext<gert::InferShapeContext>();
    EXPECT_NE(ctx, nullptr);
    ge::graphStatus status = inferShapeFunc(ctx);
    auto* shape = ctx->GetOutputShape(checkOutputIdx);
    outShape.clear();
    for (size_t i = 0; i < shape->GetDimNum(); ++i) {
        outShape.push_back(shape->GetDim(i));
    }
    return status;
}

// ---------------------------------------------------------------------------
// RunInferDtype — build context, call infer_datatype, return status.
//                  Copies output dtypes into outTypes for the caller to verify.
// ---------------------------------------------------------------------------
static ge::graphStatus RunInferDtype(
    ge::DataType inDtype,
    ge::DataType outDtype,
    const vector<pair<string, Ops::NN::AnyValue>>& attrs,
    vector<ge::DataType>& outTypes)
{
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE.c_str());
    EXPECT_NE(opImpl, nullptr);
    auto inferDtypeFunc = opImpl->infer_datatype;
    EXPECT_NE(inferDtypeFunc, nullptr);

    ge::DataType inRef = inDtype;
    ge::DataType outRef = outDtype;
    ge::DataType scaleRef = DT_FLOAT;

    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(kInputNum)
                      .NodeIoNum(kInputNum, kOutputNum)
                      .NodeInputTd(0, inDtype, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(1, inDtype, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(2, inDtype, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(3, inDtype, FORMAT_ND, FORMAT_ND)
                      .NodeInputTd(4, inDtype, FORMAT_ND, FORMAT_ND)
                      .NodeOutputTd(0, outDtype, FORMAT_ND, FORMAT_ND)
                      .NodeOutputTd(1, outDtype, FORMAT_ND, FORMAT_ND)
                      .NodeOutputTd(2, scaleRef, FORMAT_ND, FORMAT_ND)
                      .NodeOutputTd(3, scaleRef, FORMAT_ND, FORMAT_ND)
                      .NodeAttrs(attrs)
                      .InputDataTypes({&inRef, &inRef, &inRef, &inRef, &inRef})
                      .OutputDataTypes({&outRef, &outRef, &scaleRef, &scaleRef})
                      .Build();

    auto* ctx = holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_NE(ctx, nullptr);
    ge::graphStatus status = inferDtypeFunc(ctx);
    outTypes = {ctx->GetOutputDataType(0), ctx->GetOutputDataType(1),
                ctx->GetOutputDataType(2), ctx->GetOutputDataType(3)};
    return status;
}

// ============================================================================
// InferShape cases — verify output y1 against expected shape
// ============================================================================

TEST_F(RmsNormDynamicQuantInfershapeTest, basic)
{
    gert::StorageShape xShape = {{1, 1, 16}, {1, 1, 16}};
    gert::StorageShape gammaShape = {{16}, {16}};
    gert::StorageShape y1Shape = {{1, 1, 16}, {1, 1, 16}};
    gert::StorageShape y2Shape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 1, 1}, {1, 1, 1}};

    vector<int64_t> expectedOutputShape = {1, 1, 16};
    vector<int64_t> outputShape;
    EXPECT_EQ(RunInferShape(xShape, gammaShape, y1Shape, y2Shape, scaleShape,
                            {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}},
                            DT_FLOAT16, DT_INT8, 0, outputShape),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(outputShape, expectedOutputShape);
}

TEST_F(RmsNormDynamicQuantInfershapeTest, int8_output)
{
    gert::StorageShape xShape = {{1, 1, 16}, {1, 1, 16}};
    gert::StorageShape gammaShape = {{16}, {16}};
    gert::StorageShape y1Shape = {{1, 1, 16}, {1, 1, 16}};
    gert::StorageShape y2Shape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 1, 1}, {1, 1, 1}};

    vector<int64_t> expectedOutputShape = {1, 1, 16};
    vector<int64_t> outputShape;
    EXPECT_EQ(RunInferShape(xShape, gammaShape, y1Shape, y2Shape, scaleShape,
                            {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)},
                             {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}},
                            DT_FLOAT16, DT_INT8, 0, outputShape),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(outputShape, expectedOutputShape);
}

TEST_F(RmsNormDynamicQuantInfershapeTest, int4_output)
{
    gert::StorageShape xShape = {{1, 1, 16}, {1, 1, 16}};
    gert::StorageShape gammaShape = {{16}, {16}};
    gert::StorageShape y1Shape = {{1, 1, 16}, {1, 1, 16}};
    gert::StorageShape y2Shape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 1, 1}, {1, 1, 1}};

    vector<int64_t> expectedOutputShape = {1, 1, 16};
    vector<int64_t> outputShape;
    EXPECT_EQ(RunInferShape(xShape, gammaShape, y1Shape, y2Shape, scaleShape,
                            {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)},
                             {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(29)}},
                            DT_FLOAT16, DT_INT4, 0, outputShape),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(outputShape, expectedOutputShape);
}

TEST_F(RmsNormDynamicQuantInfershapeTest, unknown_rank)
{
    gert::StorageShape xShape = {{-2}, {-2}};
    gert::StorageShape gammaShape = {{-2}, {-2}};
    gert::StorageShape y1Shape = {{-2}, {-2}};
    gert::StorageShape y2Shape = {{-2}, {-2}};
    gert::StorageShape scaleShape = {{-2}, {-2}};

    vector<int64_t> expectedOutputShape = {-2};
    vector<int64_t> outputShape;
    EXPECT_EQ(RunInferShape(xShape, gammaShape, y1Shape, y2Shape, scaleShape,
                            {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}},
                            DT_FLOAT16, DT_INT8, 0, outputShape),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(outputShape, expectedOutputShape);
}

// ============================================================================
// InferDtype cases — verify all 4 output dtypes
// ============================================================================

TEST_F(RmsNormDynamicQuantInfershapeTest, dtype_fp16)
{
    vector<ge::DataType> expectedOutputTypes = {DT_INT8, DT_INT8, DT_FLOAT, DT_FLOAT};
    vector<ge::DataType> outputTypes;
    EXPECT_EQ(RunInferDtype(DT_FLOAT16, DT_INT8,
                            {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                             {"output_mask", Ops::NN::AnyValue::CreateFrom<vector<bool>>({})},
                             {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}},
                            outputTypes),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(outputTypes, expectedOutputTypes);
}

TEST_F(RmsNormDynamicQuantInfershapeTest, dtype_bf16)
{
    // InferDtype currently hardcodes DT_INT8 for y1/y2 regardless of dst_type.
    vector<ge::DataType> expectedOutputTypes = {DT_INT8, DT_INT8, DT_FLOAT, DT_FLOAT};
    vector<ge::DataType> outputTypes;
    EXPECT_EQ(RunInferDtype(DT_BF16, DT_INT8,
                            {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                             {"output_mask", Ops::NN::AnyValue::CreateFrom<vector<bool>>({})},
                             {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(29)}},
                            outputTypes),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(outputTypes, expectedOutputTypes);
}
