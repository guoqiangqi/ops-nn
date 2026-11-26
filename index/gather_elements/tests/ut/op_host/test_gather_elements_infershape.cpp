/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include "log/log.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "platform/platform_info.h"

using namespace ge;

class gather_elements : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "gather_elements SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "gather_elements TearDown" << std::endl; }
};

TEST_F(gather_elements, gather_elements_test_1)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherElements")->infer_shape;
    gert::Shape xShape = {2, 3, 4};
    gert::Shape indexShape = {2, 1, 4};
    gert::Shape outputShape = {2, 1, 4};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputShapes({&xShape, &indexShape})
                      .OutputShapes({&outputShape})
                      .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto outputDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expectedOutputShape = {2, 1, 4};
    ASSERT_EQ(Ops::Base::ToString(*outputDesc), Ops::Base::ToString(expectedOutputShape));
}

TEST_F(gather_elements, gather_elements_test_4)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherElements")->infer_shape;
    gert::Shape xShape = {-1, -1};
    gert::Shape indexShape = {-1, -1};
    gert::Shape outputShape = {-1, -1};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputShapes({&xShape, &indexShape})
                      .OutputShapes({&outputShape})
                      .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto outputDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expectedOutputShape = {-1, -1};
    ASSERT_EQ(Ops::Base::ToString(*outputDesc), Ops::Base::ToString(expectedOutputShape));
}

TEST_F(gather_elements, bool_infershape)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherElements");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);
    const std::vector<ge::DataType> indexDtypes = {ge::DT_INT32, ge::DT_INT64};
    const std::vector<gert::Shape> indexShapes = {{2, 1, 4}, {-1, 1, -1}, {-2}};
    for (const auto indexDtype : indexDtypes) {
        for (auto indexShape : indexShapes) {
            gert::Shape xShape = {2, 3, 4};
            gert::Shape outputShape;
            auto holder = gert::InferShapeContextFaker()
                              .NodeIoNum(2, 1)
                              .IrInstanceNum({1, 1}, {1})
                              .InputShapes({&xShape, &indexShape})
                              .OutputShapes({&outputShape})
                              .NodeInputTd(0, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
                              .Build();
            auto context = holder.GetContext<gert::InferShapeContext>();
            ASSERT_NE(context, nullptr);
            ASSERT_NE(context->GetInputShape(1), nullptr);
            ASSERT_EQ(opImpl->infer_shape(context), ge::GRAPH_SUCCESS);
            auto inferredShape = context->GetOutputShape(0);
            ASSERT_NE(inferredShape, nullptr);
            EXPECT_EQ(Ops::Base::ToString(*inferredShape), Ops::Base::ToString(indexShape));
        }
    }
}
