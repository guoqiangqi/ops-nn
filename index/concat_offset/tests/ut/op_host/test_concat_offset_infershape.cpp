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
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"

TEST(ConcatOffsetInferShape, reports_attribute_mismatch_with_dynamic_input_count)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ConcatOffset");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::StorageShape shape = {{2}, {2}};
    gert::StorageShape out0, out1;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("ConcatOffset")
                      .NodeIoNum(3, 2)
                      .IrInstanceNum({1, 2}, {2})
                      .InputShapes({&shape, &shape, &shape})
                      .OutputShapes({&out0, &out1})
                      .NodeAttrs({{"N", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}})
                      .Build();
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    EXPECT_EQ(impl->infer_shape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0026");
    EXPECT_NE(errors[0].error_message.find("N"), std::string::npos) << errors[0].error_message;
    EXPECT_NE(errors[0].error_message.find("3"), std::string::npos) << errors[0].error_message;
    EXPECT_NE(errors[0].error_message.find("(2)"), std::string::npos) << errors[0].error_message;
}

TEST(ConcatOffsetInferShape, reports_missing_first_dynamic_input_shape)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ConcatOffset");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::StorageShape concatDim = {{}, {}};
    gert::StorageShape out0, out1;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("ConcatOffset")
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1, 0}, {2})
                      .InputShapes({&concatDim})
                      .OutputShapes({&out0, &out1})
                      .NodeAttrs({{"N", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}})
                      .Build();
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    EXPECT_EQ(impl->infer_shape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0037");
    EXPECT_NE(errors[0].error_message.find("first tensor in x"), std::string::npos);
}
