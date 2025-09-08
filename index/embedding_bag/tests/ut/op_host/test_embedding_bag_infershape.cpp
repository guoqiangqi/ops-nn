/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "op_proto_test_util.h"
#include "rnn.h"
#include "common/utils/ut_op_common.h"
#include "experiment_ops.h"
using namespace ge;
using namespace op;

class EmbeddingBagProtoTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "EmbeddingBagProtoTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "EmbeddingBagProtoTest TearDown" << std::endl;
    }
};

TEST_F(EmbeddingBagProtoTest, infer_shape_test)
{
    ge::op::EmbeddingBag op;
    op.UpdateInputDesc("weight", create_desc({1024, 4096}, ge::DT_FLOAT));
    op.UpdateInputDesc("indices", create_desc({1024}, ge::DT_INT32));
    op.UpdateInputDesc("offsets", create_desc({1024}, ge::DT_INT32));
    op.SetAttr("mode", 1);
    op.SetAttr("scale_grad_by_freq", false);
    op.SetAttr("sparse", false);
    op.SetAttr("include_last_offset", false);
    op.SetAttr("padding_idx", -1);

    std::vector<int64_t> expectedValueShape = {1024, 4096};
    Runtime2TestParam param{{"mode", "scale_grad_by_freq", "sparse", "include_last_offset", "padding_idx"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputValue = op.GetOutputDescByName("y");
    EXPECT_EQ(outputValue.GetShape().GetDims(), expectedValueShape);
}

TEST_F(EmbeddingBagProtoTest, infer_dtype_test)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingBag"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EmbeddingBag")->infer_datatype;

    if (dataTypeFunc != nullptr) {
        ge::DataType inputRef1 = ge::DT_FLOAT;
        ge::DataType inputRef2 = ge::DT_INT32;
        ge::DataType inputRef3 = ge::DT_INT32;
        ge::DataType outputRef1 = ge::DT_FLOAT;
        ge::DataType outputRef2 = ge::DT_INT32;
        ge::DataType outputRef3 = ge::DT_INT32;
        ge::DataType outputRef4 = ge::DT_INT32;

        auto contextHolder = gert::InferDataTypeContextFaker()
                                 .NodeIoNum(3, 4)
                                 .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .NodeOutputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                 .InputDataTypes({&inputRef1, &inputRef2, &inputRef3})
                                 .OutputDataTypes({&outputRef1, &outputRef2, &outputRef3, &outputRef4})
                                 .Build();
        auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetOutputDataType(0), outputRef1);
    }
}
