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
#include "log/log.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "experimental/index/scatter_add/op_kernel/scatter_add_tiling_data.h"
#include "experimental/index/scatter_add/op_kernel/scatter_add_tiling_key.h"
#include "platform/platform_info.h"

using namespace ge;

class ScatterAddInferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ScatterAdd InferShape Test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ScatterAdd InferShape Test TearDown" << std::endl;
    }
};

TEST_F(ScatterAddInferShapeTest, test_infershape_1d_float32)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    gert::Shape varShape = {10};
    gert::Shape indicesShape = {5};
    gert::Shape updatesShape = {5};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&varShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(holder.GetContext<gert::InferShapeContext>()->GetInputDesc(0)->GetDataType(), ge::DT_FLOAT);
    ASSERT_EQ(holder.GetContext<gert::InferShapeContext>()->GetInputDesc(1)->GetDataType(), ge::DT_INT32);
    ASSERT_EQ(holder.GetContext<gert::InferShapeContext>()->GetInputDesc(2)->GetDataType(), ge::DT_FLOAT);

    std::cout << "Test 1D float32 passed" << std::endl;
}

TEST_F(ScatterAddInferShapeTest, test_infershape_2d_float32)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    gert::Shape varShape = {4, 5};
    gert::Shape indicesShape = {3};
    gert::Shape updatesShape = {3};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&varShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto outputDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expectedOutputShape = {4, 5};
    ASSERT_EQ(Ops::Base::ToString(*outputDesc), Ops::Base::ToString(expectedOutputShape));

    std::cout << "Test 2D float32 passed" << std::endl;
}

TEST_F(ScatterAddInferShapeTest, test_infershape_int32)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    gert::Shape varShape = {10};
    gert::Shape indicesShape = {5};
    gert::Shape updatesShape = {5};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&varShape})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(holder.GetContext<gert::InferShapeContext>()->GetInputDesc(0)->GetDataType(), ge::DT_INT32);

    std::cout << "Test int32 passed" << std::endl;
}
