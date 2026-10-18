/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * Role: Host UT for InplaceApplyAdaMax InferShape (T17 看护, Issue #6816).
 * Coverage (legal path):
 *   - 9 inputs / 3 inplace-alias outputs; var shape propagates to var/m/v
 *     outputs for fp32 / fp16 / multi-dim shapes.
 * Null-path note: GetOutputShape(i) for i < declared output num is a framework
 * guarantee; the InferShapeContextFaker always allocates out-param shapes, so
 * the OP_CHECK_NULL_WITH_CONTEXT branches are defensive-only and not
 * constructible through the faker (execution-face evidence: board probe 13
 * scenarios all GRAPH_SUCCESS).
 */

#include <gtest/gtest.h>
#include <iostream>
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "infershape_test_util.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/inplace_apply_ada_max_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"

using namespace ge;

class InplaceApplyAdaMaxInferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InplaceApplyAdaMaxInferShapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "InplaceApplyAdaMaxInferShapeTest TearDown" << std::endl; }
};

static void RunInferShape(gert::Shape& varShape, ge::DataType dtype)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyAdaMax")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape output_shape_0 = {};
    gert::Shape output_shape_1 = {};
    gert::Shape output_shape_2 = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(9, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&varShape, &varShape, &varShape, &varShape, &varShape, &varShape, &varShape,
                                    &varShape, &varShape})
                      .OutputShapes({&output_shape_0, &output_shape_1, &output_shape_2})
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto* outVar = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    auto* outM = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
    auto* outV = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(2);
    ASSERT_NE(outVar, nullptr);
    ASSERT_NE(outM, nullptr);
    ASSERT_NE(outV, nullptr);
    EXPECT_EQ(Ops::Base::ToString(*outVar), Ops::Base::ToString(varShape));
    EXPECT_EQ(Ops::Base::ToString(*outM), Ops::Base::ToString(varShape));
    EXPECT_EQ(Ops::Base::ToString(*outV), Ops::Base::ToString(varShape));
}

TEST_F(InplaceApplyAdaMaxInferShapeTest, inplace_apply_ada_max_fp32_4d)
{
    gert::Shape varShape = {4, 2, 1631469, 2};
    RunInferShape(varShape, ge::DT_FLOAT);
}

TEST_F(InplaceApplyAdaMaxInferShapeTest, inplace_apply_ada_max_fp16_1d)
{
    gert::Shape varShape = {8};
    RunInferShape(varShape, ge::DT_FLOAT16);
}

TEST_F(InplaceApplyAdaMaxInferShapeTest, inplace_apply_ada_max_fp32_rank8)
{
    gert::Shape varShape = {2, 2, 2, 2, 2, 243182, 3, 2};
    RunInferShape(varShape, ge::DT_FLOAT);
}
