/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/storage_shape.h"

class NPUAllocFloatStatusInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "NPUAllocFloatStatusInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "NPUAllocFloatStatusInfershape TearDown" << std::endl; }
};

TEST_F(NPUAllocFloatStatusInfershape, npu_alloc_float_status_infershape_test1)
{
    std::string opType("NPUAllocFloatStatus");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    // 算子无输入，输出 shape 由推导决定
    std::vector<gert::StorageShape> outputs(1);
    std::vector<void*> outputsRef = {&outputs[0]};
    auto holder = gert::InferShapeContextFaker().NodeIoNum(0, 1).OutputShapes(outputsRef).Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    // SE §6.4: 输出 shape 固定为 (8,)
    EXPECT_EQ(outputs[0].GetStorageShape().GetDimNum(), 1U);
    EXPECT_EQ(outputs[0].GetStorageShape().GetDim(0), 8);
}

TEST_F(NPUAllocFloatStatusInfershape, npu_alloc_float_status_infer_datatype_test1)
{
    std::string opType("NPUAllocFloatStatus");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    auto holder = gert::InferDataTypeContextFaker().NodeIoNum(0, 1).Build();

    EXPECT_EQ(inferDataTypeFunc(holder.GetContext<gert::InferDataTypeContext>()), ge::GRAPH_SUCCESS);
}
