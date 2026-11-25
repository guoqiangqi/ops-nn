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
#include "infershape_test_util.h" // NOLINT
#include "ut_op_common.h"
#include "../../../op_graph/apply_adam_w_v2_proto.h"

class ApplyAdamWV2 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ApplyAdamWV2 SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ApplyAdamWV2 TearDown" << std::endl; }
};

TEST_F(ApplyAdamWV2, ApplyAdamWV2_infershape_case_0)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamWV2"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamWV2")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape varShape = {{96, 256}, {96, 256}};
    gert::StorageShape mShape = {{96, 256}, {96, 256}};
    gert::StorageShape vShape = {{96, 256}, {96, 256}};
    gert::StorageShape gradShape = {{96, 256}, {96, 256}};
    gert::StorageShape stepShape = {{1}, {1}};
    gert::StorageShape max_grad_normShape = {{96, 256}, {96, 256}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(6, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&varShape, &mShape, &vShape, &gradShape, &stepShape, &max_grad_normShape})
                      .OutputShapes({&varShape, &mShape, &vShape, &max_grad_normShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// SEQ24: InferShape 应将 var 的 shape 写入 4 个原地输出; 输出预置哨兵避免 faker 预置造成假绿
TEST_F(ApplyAdamWV2, infershape_writes_outputs)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamWV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);
    gert::StorageShape varShape = {{96, 256}, {96, 256}};
    gert::StorageShape mShape = {{96, 256}, {96, 256}};
    gert::StorageShape vShape = {{96, 256}, {96, 256}};
    gert::StorageShape gradShape = {{96, 256}, {96, 256}};
    gert::StorageShape stepShape = {{1}, {1}};
    gert::StorageShape mgnShape = {{96, 256}, {96, 256}};
    gert::StorageShape sentinelShape = {{-1}, {-1}};
    gert::StorageShape outSentinels[4] = {sentinelShape, sentinelShape, sentinelShape, sentinelShape};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(6, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&varShape, &mShape, &vShape, &gradShape, &stepShape, &mgnShape})
                      .OutputShapes({&outSentinels[0], &outSentinels[1], &outSentinels[2], &outSentinels[3]})
                      .Build();
    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(opImpl->infer_shape(context), ge::GRAPH_SUCCESS);
    for (size_t i = 0; i < 4; ++i) {
        const gert::Shape* outShape = context->GetOutputShape(static_cast<int32_t>(i));
        ASSERT_NE(outShape, nullptr);
        EXPECT_EQ(outShape->GetDimNum(), 2U);
        EXPECT_EQ(outShape->GetDim(0), 96);
        EXPECT_EQ(outShape->GetDim(1), 256);
    }
}

// SEQ25: InferDataType 应按输入设置输出 dtype(var/m/v 跟随 var, max_grad_norm 跟随 grad);
// 输出预置哨兵 dtype 避免空实现假绿
TEST_F(ApplyAdamWV2, inferdatatype_sets_output_dtype)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamWV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    std::vector<ge::DataType> inputDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                             ge::DT_BF16,    ge::DT_INT64,   ge::DT_BF16};
    std::vector<void*> inputRefs;
    for (ge::DataType& dtype : inputDtypes) {
        inputRefs.push_back(&dtype);
    }
    std::vector<ge::DataType> outputDtypes(4, ge::DT_INT32);
    std::vector<void*> outputRefs;
    for (ge::DataType& dtype : outputDtypes) {
        outputRefs.push_back(&dtype);
    }

    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(6, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1}, {1, 1, 1, 1})
                      .InputDataTypes(inputRefs)
                      .OutputDataTypes(outputRefs)
                      .Build();
    gert::InferDataTypeContext* context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(opImpl->infer_datatype(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT16);
    EXPECT_EQ(context->GetOutputDataType(2), ge::DT_FLOAT16);
    EXPECT_EQ(context->GetOutputDataType(3), ge::DT_BF16);
}

// SEQ23: grad shape 与 var 不一致时应返回 GRAPH_FAILED
TEST_F(ApplyAdamWV2, infershape_reject_grad_shape_mismatch)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamWV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);
    gert::StorageShape varShape = {{96, 256}, {96, 256}};
    gert::StorageShape mShape = {{96, 256}, {96, 256}};
    gert::StorageShape vShape = {{96, 256}, {96, 256}};
    gert::StorageShape gradShape = {{97, 256}, {97, 256}};
    gert::StorageShape stepShape = {{1}, {1}};
    gert::StorageShape mgnShape = {{96, 256}, {96, 256}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(6, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&varShape, &mShape, &vShape, &gradShape, &stepShape, &mgnShape})
                      .OutputShapes({&varShape, &mShape, &vShape, &mgnShape})
                      .Build();
    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(opImpl->infer_shape(context), ge::GRAPH_FAILED);
}

// SEQ23: step 非单元素时应返回 GRAPH_FAILED
TEST_F(ApplyAdamWV2, infershape_reject_step_not_scalar)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamWV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);
    gert::StorageShape varShape = {{96, 256}, {96, 256}};
    gert::StorageShape mShape = {{96, 256}, {96, 256}};
    gert::StorageShape vShape = {{96, 256}, {96, 256}};
    gert::StorageShape gradShape = {{96, 256}, {96, 256}};
    gert::StorageShape stepShape = {{2}, {2}};
    gert::StorageShape mgnShape = {{96, 256}, {96, 256}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(6, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&varShape, &mShape, &vShape, &gradShape, &stepShape, &mgnShape})
                      .OutputShapes({&varShape, &mShape, &vShape, &mgnShape})
                      .Build();
    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(opImpl->infer_shape(context), ge::GRAPH_FAILED);
}

// SEQ23: max_grad_norm(实例化时) shape 与 var 不一致时应返回 GRAPH_FAILED
TEST_F(ApplyAdamWV2, infershape_reject_mgn_shape_mismatch)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamWV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);
    gert::StorageShape varShape = {{96, 256}, {96, 256}};
    gert::StorageShape mShape = {{96, 256}, {96, 256}};
    gert::StorageShape vShape = {{96, 256}, {96, 256}};
    gert::StorageShape gradShape = {{96, 256}, {96, 256}};
    gert::StorageShape stepShape = {{1}, {1}};
    gert::StorageShape mgnShape = {{97, 256}, {97, 256}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(6, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&varShape, &mShape, &vShape, &gradShape, &stepShape, &mgnShape})
                      .OutputShapes({&varShape, &mShape, &vShape, &mgnShape})
                      .Build();
    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(opImpl->infer_shape(context), ge::GRAPH_FAILED);
}
