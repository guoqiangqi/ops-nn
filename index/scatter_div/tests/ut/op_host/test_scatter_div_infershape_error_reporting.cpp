/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_scatter_div_infershape_error_reporting.cpp
 * \brief ScatterDiv InferShape 在输入 var 的 shape 存储缺失时的错误上报用例
 */

#include <gtest/gtest.h>
#include <iostream>

#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "infershape_test_util.h"
#include "platform/platform_info.h"
#include "ut_op_common.h"

using namespace ge;

class ScatterDivInferShapeErrorReporting : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterDivInferShapeErrorReporting SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ScatterDivInferShapeErrorReporting TearDown" << std::endl; }
};

// 负向场景：推断上下文取不到输入 var 的 shape 存储（GetInputShape(0) 为空）。
// InferShape4ScatterDiv 须上报正式首报码 EZ1014 并返回失败，而不是解引用空指针。
TEST_F(ScatterDivInferShapeErrorReporting, MissingInputVarShapeReportsFailure)
{
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterDiv");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);

    gert::StorageShape varShape = {{16, 8}, {16, 8}};
    gert::StorageShape outputShape = {{16, 8}, {16, 8}};
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("ScatterDiv")
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&varShape})
                      .OutputShapes({&outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    auto* kernel = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(kernel, nullptr);
    ASSERT_NE(context->GetInputShape(0), nullptr);
    ASSERT_NE(kernel->MutableInput(0), nullptr);
    // faker 会为入参物化默认 shape，这里清空实际输入槽位以模拟 var 的 shape 存储缺失
    kernel->MutableInput(0)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetInputShape(0), nullptr);

    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    manager.GetRawErrorMessages();
    EXPECT_EQ(opImpl->infer_shape(context), ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1014");
}
