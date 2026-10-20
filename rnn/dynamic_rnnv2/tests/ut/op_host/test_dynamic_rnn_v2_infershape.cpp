/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <vector>
#include "../../../op_graph/dynamic_rnnv2_proto.h"
#include "ut_op_common.h"

class DynamicRnnV2Test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "dynamic_rnn_v2 test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "dynamic_rnn_v2 test TearDown" << std::endl; }
};

TEST_F(DynamicRnnV2Test, dynamic_rnn_test_case_1)
{
    int t = 3;
    int batch = 16;
    int inputSize = 32;
    int outputSize = 48;
    ge::op::DynamicRNNV2 rnn_op;
    ge::TensorDesc XDesc;
    ge::Shape xShape({t, batch, inputSize});
    XDesc.SetDataType(ge::DT_FLOAT16);
    XDesc.SetShape(xShape);
    XDesc.SetOriginShape(xShape);

    ge::TensorDesc WiDesc;
    ge::TensorDesc WhDesc;
    ge::Shape wiShape({inputSize, 4 * outputSize});
    ge::Shape whShape({outputSize, 4 * outputSize});
    WiDesc.SetDataType(ge::DT_FLOAT16);
    WhDesc.SetDataType(ge::DT_FLOAT16);
    WiDesc.SetShape(wiShape);
    WhDesc.SetShape(whShape);
    WiDesc.SetOriginShape(wiShape);
    WhDesc.SetOriginShape(whShape);

    ge::TensorDesc BDesc;
    ge::Shape bShape({4 * outputSize});
    BDesc.SetDataType(ge::DT_FLOAT16);
    BDesc.SetShape(bShape);
    BDesc.SetOriginShape(bShape);

    rnn_op.UpdateInputDesc("x", XDesc);
    rnn_op.UpdateInputDesc("weight_input", WiDesc);
    rnn_op.UpdateInputDesc("weight_hidden", WhDesc);
    rnn_op.UpdateInputDesc("b", BDesc);

    // auto status = rnn_op.VerifyAllAttr(true);
    // EXPECT_EQ(status, ge::GRAPH_SUCCESS);
    // auto ret = rnn_op.InferShapeAndType();
    // EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

    // auto output_desc = rnn_op.GetOutputDesc("y");
    // EXPECT_EQ(output_desc.GetDataType(), ge::DT_FLOAT16);
    std::vector<int64_t> expected_output_shape = {t, batch, outputSize};
    // EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);

    EXPECT_EQ(InferShapeTest(rnn_op), ge::GRAPH_SUCCESS);
    auto output0_desc = rnn_op.GetOutputDesc(0);
    EXPECT_EQ(output0_desc.GetShape().GetDims(), expected_output_shape);

    std::vector<int64_t> expected_output1_shape = {1, batch, outputSize};
    auto output1_desc = rnn_op.GetOutputDesc(1);
    EXPECT_EQ(output1_desc.GetShape().GetDims(), expected_output1_shape);
}

TEST_F(DynamicRnnV2Test, dynamic_rnn_test_case_2)
{
    int t = 3;
    int batch = 16;
    int inputSize = 32;
    int outputSize = 48;
    ge::op::DynamicRNNV2 rnn_op;
    ge::TensorDesc XDesc;
    ge::Shape xShape({t, batch, inputSize, 1});
    XDesc.SetDataType(ge::DT_FLOAT16);
    XDesc.SetShape(xShape);
    XDesc.SetOriginShape(xShape);

    ge::TensorDesc WiDesc;
    ge::TensorDesc WhDesc;
    ge::Shape wiShape({inputSize, 4 * outputSize});
    ge::Shape whShape({outputSize, 4 * outputSize});
    WiDesc.SetDataType(ge::DT_FLOAT16);
    WhDesc.SetDataType(ge::DT_FLOAT16);
    WiDesc.SetShape(wiShape);
    WhDesc.SetShape(whShape);
    WiDesc.SetOriginShape(wiShape);
    WhDesc.SetOriginShape(whShape);

    ge::TensorDesc BDesc;
    ge::Shape bShape({4 * outputSize});
    BDesc.SetDataType(ge::DT_FLOAT16);
    BDesc.SetShape(bShape);
    BDesc.SetOriginShape(bShape);

    rnn_op.UpdateInputDesc("x", XDesc);
    rnn_op.UpdateInputDesc("weight_input", WiDesc);
    rnn_op.UpdateInputDesc("weight_hidden", WhDesc);
    rnn_op.UpdateInputDesc("b", BDesc);

    // auto ret = rnn_op.InferShapeAndType();
    // EXPECT_EQ(ret, ge::GRAPH_FAILED);

    EXPECT_EQ(InferShapeTest(rnn_op), ge::GRAPH_FAILED);
}

TEST_F(DynamicRnnV2Test, dynamic_rnn_v2_test_inferdtype_0)
{
    ge::op::DynamicRNNV2 op;

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicRNNV2"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicRNNV2")->infer_datatype;
    ASSERT_NE(data_type_func, nullptr);

    ge::DataType x_datatype1 = ge::DT_FLOAT16;
    ge::DataType wi_datatype1 = ge::DT_FLOAT16;
    ge::DataType wh_datatype1 = ge::DT_FLOAT16;
    ge::DataType b_datatype1 = ge::DT_FLOAT16;
    ge::DataType out_datatype = ge::DT_FLOAT16;
    auto context_holder = gert::InferDataTypeContextFaker()
                              .IrInputNum(4)
                              .NodeIoNum(4, 8)
                              .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .InputDataTypes({&x_datatype1, &wi_datatype1, &wh_datatype1, &b_datatype1})
                              .OutputDataTypes({&out_datatype})
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
    ASSERT_NE(context, nullptr);
}

// ===========================================================================
// 错误码整改负向用例（op_host infershape 层）
//
// 整改点：dynamic_rnnv2_infershape.cpp
//   * InferShape4DynamicRNNV2 中 x 秩 != 3 / weight_hidden 秩 != 2 由泛化内部码
//     改为 OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(EZ0012)；
//   * InferDataType4DynamicRNNV2 的 8 处 SetOutputDataType 失败分支改由自建
//     ReportInferShapeError(EZ1014) 上报。
//
// 断言语义：本仓算子 UT 未提供 ErrorManager 取码接口，故仅断言 InferShapeTest
//   的公开返回值 ge::GRAPH_FAILED；期望的正式码由用例名/注释承载。
// ===========================================================================

// 负向用例（infershape）：输入 x 秩 != 3（此处秩=4）
// 源码：dynamic_rnnv2_infershape.cpp:81（EZ0012，参数名 "x"）
// 期望：InferShape 失败 GRAPH_FAILED
TEST_F(DynamicRnnV2Test, TestDynamicRnnV2InferShapeXRankInvalid)
{
    int t = 3;
    int batch = 16;
    int inputSize = 32;
    int outputSize = 48;
    ge::op::DynamicRNNV2 rnn_op;
    ge::TensorDesc XDesc;
    ge::Shape xShape({t, batch, inputSize, 1}); // 非法：秩 4（应为 3）
    XDesc.SetDataType(ge::DT_FLOAT16);
    XDesc.SetShape(xShape);
    XDesc.SetOriginShape(xShape);

    ge::TensorDesc WiDesc;
    ge::TensorDesc WhDesc;
    ge::Shape wiShape({inputSize, 4 * outputSize});
    ge::Shape whShape({outputSize, 4 * outputSize});
    WiDesc.SetDataType(ge::DT_FLOAT16);
    WhDesc.SetDataType(ge::DT_FLOAT16);
    WiDesc.SetShape(wiShape);
    WhDesc.SetShape(whShape);
    WiDesc.SetOriginShape(wiShape);
    WhDesc.SetOriginShape(whShape);

    ge::TensorDesc BDesc;
    ge::Shape bShape({4 * outputSize});
    BDesc.SetDataType(ge::DT_FLOAT16);
    BDesc.SetShape(bShape);
    BDesc.SetOriginShape(bShape);

    rnn_op.UpdateInputDesc("x", XDesc);
    rnn_op.UpdateInputDesc("weight_input", WiDesc);
    rnn_op.UpdateInputDesc("weight_hidden", WhDesc);
    rnn_op.UpdateInputDesc("b", BDesc);

    EXPECT_EQ(InferShapeTest(rnn_op), ge::GRAPH_FAILED);
}

// 负向用例（infershape）：weight_hidden 秩 != 2（此处秩=3），x 保持合法（秩=3）
// 源码：dynamic_rnnv2_infershape.cpp:90（EZ0012，参数名 "weight_hidden"）
// 期望：InferShape 失败 GRAPH_FAILED
TEST_F(DynamicRnnV2Test, TestDynamicRnnV2InferShapeWeightHiddenRankInvalid)
{
    int t = 3;
    int batch = 16;
    int inputSize = 32;
    int outputSize = 48;
    ge::op::DynamicRNNV2 rnn_op;
    ge::TensorDesc XDesc;
    ge::Shape xShape({t, batch, inputSize}); // 合法：秩 3
    XDesc.SetDataType(ge::DT_FLOAT16);
    XDesc.SetShape(xShape);
    XDesc.SetOriginShape(xShape);

    ge::TensorDesc WiDesc;
    ge::TensorDesc WhDesc;
    ge::Shape wiShape({inputSize, 4 * outputSize});
    ge::Shape whShape({outputSize, 4 * outputSize, 1}); // 非法：秩 3（应为 2）
    WiDesc.SetDataType(ge::DT_FLOAT16);
    WhDesc.SetDataType(ge::DT_FLOAT16);
    WiDesc.SetShape(wiShape);
    WhDesc.SetShape(whShape);
    WiDesc.SetOriginShape(wiShape);
    WhDesc.SetOriginShape(whShape);

    ge::TensorDesc BDesc;
    ge::Shape bShape({4 * outputSize});
    BDesc.SetDataType(ge::DT_FLOAT16);
    BDesc.SetShape(bShape);
    BDesc.SetOriginShape(bShape);

    rnn_op.UpdateInputDesc("x", XDesc);
    rnn_op.UpdateInputDesc("weight_input", WiDesc);
    rnn_op.UpdateInputDesc("weight_hidden", WhDesc);
    rnn_op.UpdateInputDesc("b", BDesc);

    EXPECT_EQ(InferShapeTest(rnn_op), ge::GRAPH_FAILED);
}

// ---------------------------------------------------------------------------
// 未覆盖靶点说明（EZ1014，ReportInferShapeError）
//
// InferDataType4DynamicRNNV2 的 8 处 SetOutputDataType 失败分支需要
// context->SetOutputDataType(idx, dtype) 返回非 GRAPH_SUCCESS 才会命中。
//
// 现有 fixture（InferDataTypeContextFaker / InferDataTypeTest）无法稳定触发：
//   1) 该分支仅在输出槽越界或空槽时失败。本仓 faker 依据 NodeIoNum 的 outputNum
//      为每个输出分配 datatype 槽，而 DynamicRNNV2 注册的输出固定为 8 个，算子只写
//      索引 0..7，全部在范围内；现有正向用例 dynamic_rnn_v2_test_inferdtype_0 传入
//      OutputDataTypes 仅 1 个元素仍能对 0..7 全部 SetOutputDataType 成功，即印证了
//      槽位由 outputNum 统一分配。
//   2) 若要人为把 slots 数改小于 8（例如 NodeIoNum(4, k), k<8），需构造与算子注册
//      不符的伪 context；且封闭 gert 运行时对越界下标是“返回 GRAPH_FAILED”还是
//      “越界写”属实现细节，无法在无编译/运行环境下证明为稳定失败。
//
// 依任务要求“无法稳定触发则说明原因并跳过，不要伪造”，此处不新增 EZ1014 用例。
// ---------------------------------------------------------------------------
