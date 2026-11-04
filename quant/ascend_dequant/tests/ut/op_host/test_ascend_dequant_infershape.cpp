/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "log/log.h"

#include "../../../op_graph/ascend_dequant_proto.h"

using namespace ge;

namespace {

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape s;
    for (const int64_t d : dims) {
        s.MutableOriginShape().AppendDim(d);
        s.MutableStorageShape().AppendDim(d);
    }
    return s;
}

const auto* GetImpl() { return gert::OpImplRegistry::GetInstance().GetOpImpl("AscendDequant"); }

class AscendDequantInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AscendDequantInfershapeTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "AscendDequantInfershapeTest TearDown" << std::endl; }
};

struct InferCase {
    std::vector<int64_t> xShape;
    std::vector<int64_t> scaleShape;
    ge::DataType xDtype = ge::DT_INT32;
    ge::DataType scaleDtype = ge::DT_UINT64;
    int64_t dtypeAttr = 1;
    bool sqrtMode = false;
    bool reluFlag = false;
};

ge::graphStatus RunInferShape(const InferCase& c, std::vector<int64_t>& outShape)
{
    const auto* impl = GetImpl();
    if (impl == nullptr || impl->infer_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::StorageShape xShape = MakeStorageShape(c.xShape);
    gert::StorageShape sShape = MakeStorageShape(c.scaleShape);
    gert::StorageShape yShape = MakeStorageShape({});
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, c.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, c.scaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"sqrt_mode", Ops::NN::AnyValue::CreateFrom<bool>(c.sqrtMode)},
                                  {"relu_flag", Ops::NN::AnyValue::CreateFrom<bool>(c.reluFlag)},
                                  {"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(c.dtypeAttr)}})
                      .InputShapes({&xShape, &sShape})
                      .OutputShapes({&yShape})
                      .Build();
    const ge::graphStatus ret = impl->infer_shape(holder.GetContext<gert::InferShapeContext>());
    outShape.clear();
    if (ret == ge::GRAPH_SUCCESS) {
        const gert::Shape* y = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
        if (y != nullptr) {
            for (size_t i = 0; i < y->GetDimNum(); ++i) {
                outShape.push_back(y->GetDim(i));
            }
        }
    }
    return ret;
}

ge::graphStatus RunInferDataType(int64_t dtypeAttr, ge::DataType& outDtype)
{
    const auto* impl = GetImpl();
    if (impl == nullptr || impl->infer_datatype == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType xDtype = ge::DT_INT32;
    ge::DataType scaleDtype = ge::DT_UINT64;
    ge::DataType yDtype = ge::DT_FLOAT16;
    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(2)
                      .NodeIoNum(2, 1)
                      .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, scaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&xDtype, &scaleDtype})
                      .OutputDataTypes({&yDtype})
                      .NodeAttrs({{"sqrt_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"relu_flag", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(dtypeAttr)}})
                      .Build();
    auto* ctx = holder.GetContext<gert::InferDataTypeContext>();
    const ge::graphStatus ret = impl->infer_datatype(ctx);
    if (ret == ge::GRAPH_SUCCESS) {
        outDtype = ctx->GetOutputDataType(0);
    }
    return ret;
}

} // namespace

// ---------------------------------------------------------------------------
// Graph prototype registration (existing tests, adapted to dtype default 1).
// ---------------------------------------------------------------------------
TEST(AscendDequantProtoTest, RegistersInputsOutputsAndDefaultAttrs)
{
    ge::op::AscendDequant op;

    EXPECT_EQ(op.GetInputsSize(), 2U);
    EXPECT_EQ(op.GetOutputsSize(), 1U);
    EXPECT_FALSE(op.get_attr_sqrt_mode());
    EXPECT_FALSE(op.get_attr_relu_flag());
    EXPECT_EQ(op.get_attr_dtype(), 1);
}

TEST(AscendDequantProtoTest, UpdatesAttrValues)
{
    ge::op::AscendDequant op;

    op.set_attr_sqrt_mode(true);
    op.set_attr_relu_flag(true);
    op.set_attr_dtype(1);

    EXPECT_TRUE(op.get_attr_sqrt_mode());
    EXPECT_TRUE(op.get_attr_relu_flag());
    EXPECT_EQ(op.get_attr_dtype(), 1);
}

TEST(AscendDequantProtoTest, UpdatesInputAndOutputDesc)
{
    ge::op::AscendDequant op;

    ge::TensorDesc input_desc(ge::Shape({2, 3}), ge::FORMAT_ND, ge::DT_INT32);
    EXPECT_EQ(op.update_input_desc_x(input_desc), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.get_input_desc_x().GetDataType(), ge::DT_INT32);

    ge::TensorDesc scale_desc(ge::Shape({3}), ge::FORMAT_ND, ge::DT_UINT64);
    EXPECT_EQ(op.update_input_desc_deq_scale(scale_desc), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.get_input_desc_deq_scale().GetDataType(), ge::DT_UINT64);

    ge::TensorDesc output_desc(ge::Shape({2, 3}), ge::FORMAT_ND, ge::DT_FLOAT16);
    EXPECT_EQ(op.update_output_desc_y(output_desc), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.get_output_desc_y().GetDataType(), ge::DT_FLOAT16);
}

// ---------------------------------------------------------------------------
// Real InferShape / InferDataType.
// ---------------------------------------------------------------------------
TEST_F(AscendDequantInfershapeTest, InfershapeRank2PerChannel)
{
    InferCase c;
    c.xShape = {2, 3};
    c.scaleShape = {3};
    std::vector<int64_t> out;
    ASSERT_EQ(RunInferShape(c, out), ge::GRAPH_SUCCESS);
    EXPECT_EQ(out, (std::vector<int64_t>{2, 3}));

    ge::DataType dt = ge::DT_UNDEFINED;
    ASSERT_EQ(RunInferDataType(1, dt), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dt, ge::DT_FLOAT16);
}

TEST_F(AscendDequantInfershapeTest, InfershapeRank1PerTensor)
{
    InferCase c;
    c.xShape = {16};
    c.scaleShape = {1};
    std::vector<int64_t> out;
    ASSERT_EQ(RunInferShape(c, out), ge::GRAPH_SUCCESS);
    EXPECT_EQ(out, (std::vector<int64_t>{16}));
}

TEST_F(AscendDequantInfershapeTest, InfershapeRank4AlignedScale)
{
    InferCase c;
    c.xShape = {2, 32, 4, 4};
    c.scaleShape = {1, 32, 1, 1};
    std::vector<int64_t> out;
    ASSERT_EQ(RunInferShape(c, out), ge::GRAPH_SUCCESS);
    EXPECT_EQ(out, (std::vector<int64_t>{2, 32, 4, 4}));
}

TEST_F(AscendDequantInfershapeTest, InferdatatypeFloat32Attr)
{
    ge::DataType dt = ge::DT_UNDEFINED;
    ASSERT_EQ(RunInferDataType(0, dt), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dt, ge::DT_FLOAT);
}

TEST_F(AscendDequantInfershapeTest, InfershapeRejectsFloat32Attr)
{
    InferCase c;
    c.xShape = {2, 3};
    c.scaleShape = {3};
    c.dtypeAttr = 0; // A5 has no float32 kernel; must be rejected explicitly
    std::vector<int64_t> out;
    EXPECT_EQ(RunInferShape(c, out), ge::GRAPH_FAILED);
}

TEST_F(AscendDequantInfershapeTest, InfershapeRejectsScaleLengthMismatch)
{
    InferCase c;
    c.xShape = {2, 3};
    c.scaleShape = {4};
    std::vector<int64_t> out;
    EXPECT_EQ(RunInferShape(c, out), ge::GRAPH_FAILED);
}

TEST_F(AscendDequantInfershapeTest, InfershapeRejectsInvalidInputDtype)
{
    InferCase c;
    c.xShape = {2, 3};
    c.scaleShape = {3};
    c.xDtype = ge::DT_FLOAT;
    std::vector<int64_t> out;
    EXPECT_EQ(RunInferShape(c, out), ge::GRAPH_FAILED);
}

TEST_F(AscendDequantInfershapeTest, InfershapeRejectsInvalidScaleDtype)
{
    InferCase c;
    c.xShape = {2, 3};
    c.scaleShape = {3};
    c.scaleDtype = ge::DT_FLOAT16;
    std::vector<int64_t> out;
    EXPECT_EQ(RunInferShape(c, out), ge::GRAPH_FAILED);
}

TEST_F(AscendDequantInfershapeTest, InfershapeRejectsEmptyTensor)
{
    InferCase c;
    c.xShape = {0, 3};
    c.scaleShape = {3};
    std::vector<int64_t> out;
    EXPECT_EQ(RunInferShape(c, out), ge::GRAPH_FAILED);
}

TEST_F(AscendDequantInfershapeTest, InfershapeRejectsRank9)
{
    InferCase c;
    c.xShape = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    c.scaleShape = {1};
    std::vector<int64_t> out;
    EXPECT_EQ(RunInferShape(c, out), ge::GRAPH_FAILED);
}
