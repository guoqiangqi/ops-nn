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

#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "../../../op_graph/max_pool3_d_proto.h"

namespace {
class MaxPool3DGraphPassTest : public testing::Test {};

static void ExpectInferDataType(ge::DataType dtype)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D"), nullptr);
    auto inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    ge::DataType xDtype = dtype;
    ge::DataType yDtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputDataTypes({&xDtype})
                      .OutputDataTypes({&yDtype})
                      .Build();

    ASSERT_EQ(inferDataTypeFunc(holder.GetContext<gert::InferDataTypeContext>()), ge::GRAPH_SUCCESS);
    ASSERT_EQ(holder.GetContext<gert::InferDataTypeContext>()->GetOutputDataType(0), dtype);
}

TEST_F(MaxPool3DGraphPassTest, InferDataTypeFloat16)
{
    ExpectInferDataType(ge::DT_FLOAT16);
}

TEST_F(MaxPool3DGraphPassTest, InferDataTypeFloat32)
{
    ExpectInferDataType(ge::DT_FLOAT);
}

TEST_F(MaxPool3DGraphPassTest, InferDataTypeBf16)
{
    ExpectInferDataType(ge::DT_BF16);
}
} // namespace
