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
#include <string>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"

TEST(ScatterNdUpdateInferShapeError, MissingContextShapes)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdate");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    for (bool missingInput : {true, false}) {
        SCOPED_TRACE(missingInput);
        gert::Shape input{4, 2};
        gert::Shape output;
        auto holder = gert::InferShapeContextFaker()
                          .NodeIoNum(1, 1)
                          .IrInputNum(1)
                          .InputShapes({&input})
                          .OutputShapes({&output})
                          .Build();
        auto* context = holder.GetContext<gert::InferShapeContext>();
        auto* kernel = reinterpret_cast<gert::KernelContext*>(context);
        if (missingInput) {
            const_cast<gert::Chain*>(kernel->GetInput(0))->Set(nullptr, nullptr);
        } else {
            kernel->GetOutput(0)->Set(nullptr, nullptr);
        }
        (void)ErrorManager::GetInstance().GetRawErrorMessages();
        EXPECT_EQ(impl->infer_shape(context), ge::GRAPH_FAILED);
        const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
        ASSERT_EQ(errors.size(), 1U);
        EXPECT_EQ(errors[0].error_id, "EZ1014");
        EXPECT_NE(errors[0].error_message.find("shape inference execution failed"), std::string::npos);
        EXPECT_NE(errors[0].error_message.find("Preserve the execution logs"), std::string::npos);
        EXPECT_EQ(errors[0].error_message.find("GetInputShape"), std::string::npos);
        EXPECT_EQ(errors[0].error_message.find("GetOutputShape"), std::string::npos);
    }
}

TEST(ScatterNdUpdateInferShapeError, ValidShapeProducesNoError)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdate");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    for (const auto& shape : {gert::Shape{4, 2}, gert::Shape{-2}}) {
        auto input = shape;
        gert::Shape output;
        auto holder = gert::InferShapeContextFaker()
                          .NodeIoNum(1, 1)
                          .IrInputNum(1)
                          .InputShapes({&input})
                          .OutputShapes({&output})
                          .Build();
        (void)ErrorManager::GetInstance().GetRawErrorMessages();
        EXPECT_EQ(impl->infer_shape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
        EXPECT_EQ(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0), input);
        EXPECT_TRUE(ErrorManager::GetInstance().GetRawErrorMessages().empty());
    }
}
