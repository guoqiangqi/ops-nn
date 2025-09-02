/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h> // NOLINT
#include <iostream>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "register/op_impl_registry_base.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"
#include "../../../graph_plugin/apply_adam_w_v2_proto.h"

#include <gtest/gtest.h>  // NOLINT
#include <iostream>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "register/op_impl_registry_base.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"
#include "../../../graph_plugin/apply_adam_w_v2_proto.h"

class ApplyAdamWV2 : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ApplyAdamWV2 SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ApplyAdamWV2 TearDown" << std::endl;
    }
};

TEST_F(ApplyAdamWV2, ApplyAdamWV2_infershape_case_0)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamWV2"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamWV2")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape varShape = {{96, 256}, {96, 256}};
    gert::StorageShape mShape = {{96, 256}, {96, 256}};
    gert::StorageShape vShape = {{96, 256}, {96, 256}};
    gert::StorageShape gradShape = {{256}, {256}};
    gert::StorageShape stepShape = {{1}, {1}};
    gert::StorageShape max_grad_normShape = {{256}, {256}};

    auto holder = gert::InferShapeContextFaker()
        .NodeIoNum(6, 0)
        .IrInstanceNum({1, 1, 1, 1, 1, 1})
        .InputShapes({&varShape, &mShape, &vShape, &gradShape,
                        &stepShape, &max_grad_normShape})
        .OutputShapes({})
        .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}