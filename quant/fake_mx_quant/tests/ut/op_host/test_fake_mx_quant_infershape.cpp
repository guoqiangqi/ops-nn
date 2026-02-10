/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */
#include "gtest/gtest.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "log/log.h"
#include "../../../op_graph/fake_mx_quant_proto.h"

using namespace ge;
using namespace op;

class FakeMxQuantProto : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "FakeMxQuantProto SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "FakeMxQuantProto TearDown" << std::endl;
    }
};

TEST_F(FakeMxQuantProto, inferDtype_case_1)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("FakeMxQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("FakeMxQuant")->infer_datatype;
    if (data_type_func != nullptr) {
        ge::DataType input_x_ref = ge::DT_FLOAT16;
        ge::DataType output_y_ref = ge::DT_FLOAT16;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(1)
                                  .NodeIoNum(1, 1)
                                  .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeAttrs({
                                      {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")},
                                      {"quant_data_type", Ops::NN::AnyValue::CreateFrom<int64_t>(40)},
                                      {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                      {"dst_max_value", Ops::NN::AnyValue::CreateFrom<float>(0.0)},
                                  })
                                  .InputDataTypes({&input_x_ref})
                                  .OutputDataTypes({&output_y_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetOutputDataType(0), output_y_ref);
    }
}

TEST_F(FakeMxQuantProto, inferDtype_case_2)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("FakeMxQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("FakeMxQuant")->infer_datatype;
    if (data_type_func != nullptr) {
        ge::DataType input_x_ref = ge::DT_BF16;
        ge::DataType output_y_ref = ge::DT_BF16;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(1)
                                  .NodeIoNum(1, 1)
                                  .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeAttrs({
                                      {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")},
                                      {"quant_data_type", Ops::NN::AnyValue::CreateFrom<int64_t>(40)},
                                      {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                      {"dst_max_value", Ops::NN::AnyValue::CreateFrom<float>(0.0)},
                                  })
                                  .InputDataTypes({&input_x_ref})
                                  .OutputDataTypes({&output_y_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetOutputDataType(0), output_y_ref);
    }
}

TEST_F(FakeMxQuantProto, infershape_case_1)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("FakeMxQuant")->infer_shape;

    int64_t B = 6;
    int64_t H = 2560;
    int64_t W = 2560;
    gert::StorageShape xShape = {{B, H, W}, {B, H, W}};
    gert::StorageShape yShape = {{B, H, W}, {B, H, W}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({
                          {"round_mode", Ops::NN::AnyValue::CreateFrom<string>("rint")},
                          {"quant_data_type", Ops::NN::AnyValue::CreateFrom<int64_t>(40)},
                          {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"dst_max_value", Ops::NN::AnyValue::CreateFrom<float>(0.0)},
                      })
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape* YShape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*YShape), "[6, 2560, 2560]");
}