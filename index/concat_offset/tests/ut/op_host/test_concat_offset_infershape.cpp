/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "log/log.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "platform/platform_info.h"

using namespace ge;
using namespace ut_util;

class ConcatOffsetInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ConcatOffsetInfershapeTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ConcatOffsetInfershapeTest TearDown" << std::endl;
    }
};

TEST_F(ConcatOffsetInfershapeTest, concat_offset_infershape_basic_3inputs)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ConcatOffset"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ConcatOffset")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape concat_dim_shape = {{1}, {1}};
    gert::StorageShape x0_shape = {{4}, {4}};
    gert::StorageShape x1_shape = {{4}, {4}};
    gert::StorageShape x2_shape = {{4}, {4}};
    gert::StorageShape y0_shape = {{}, {}};
    gert::StorageShape y1_shape = {{}, {}};
    gert::StorageShape y2_shape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(4, 3)
                      .IrInstanceNum({1, 3}, {3})
                      .InputShapes({&concat_dim_shape, &x0_shape, &x1_shape, &x2_shape})
                      .OutputShapes({&y0_shape, &y1_shape, &y2_shape})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"N", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto *y0Shape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    auto *y1Shape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
    auto *y2Shape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(2);

    gert::Shape expected_shape = {4};
    ASSERT_EQ(Ops::Base::ToString(*y0Shape), Ops::Base::ToString(expected_shape));
    ASSERT_EQ(Ops::Base::ToString(*y1Shape), Ops::Base::ToString(expected_shape));
    ASSERT_EQ(Ops::Base::ToString(*y2Shape), Ops::Base::ToString(expected_shape));
}

TEST_F(ConcatOffsetInfershapeTest, concat_offset_infershape_basic_2inputs)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ConcatOffset"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ConcatOffset")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape concat_dim_shape = {{1}, {1}};
    gert::StorageShape x0_shape = {{8}, {8}};
    gert::StorageShape x1_shape = {{8}, {8}};
    gert::StorageShape y0_shape = {{}, {}};
    gert::StorageShape y1_shape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 2)
                      .IrInstanceNum({1, 2}, {2})
                      .InputShapes({&concat_dim_shape, &x0_shape, &x1_shape})
                      .OutputShapes({&y0_shape, &y1_shape})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"N", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto *y0Shape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    auto *y1Shape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);

    gert::Shape expected_shape = {8};
    ASSERT_EQ(Ops::Base::ToString(*y0Shape), Ops::Base::ToString(expected_shape));
    ASSERT_EQ(Ops::Base::ToString(*y1Shape), Ops::Base::ToString(expected_shape));
}

TEST_F(ConcatOffsetInfershapeTest, concat_offset_infershape_N_mismatch)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ConcatOffset"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ConcatOffset")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape concat_dim_shape = {{1}, {1}};
    gert::StorageShape x0_shape = {{4}, {4}};
    gert::StorageShape x1_shape = {{4}, {4}};
    gert::StorageShape x2_shape = {{4}, {4}};
    gert::StorageShape y0_shape = {{}, {}};
    gert::StorageShape y1_shape = {{}, {}};
    gert::StorageShape y2_shape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(4, 3)
                      .IrInstanceNum({1, 3}, {3})
                      .InputShapes({&concat_dim_shape, &x0_shape, &x1_shape, &x2_shape})
                      .OutputShapes({&y0_shape, &y1_shape, &y2_shape})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"N", Ops::NN::AnyValue::CreateFrom<int64_t>(5)}})
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(ConcatOffsetInfershapeTest, concat_offset_infershape_shape_size_1)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ConcatOffset"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ConcatOffset")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape concat_dim_shape = {{1}, {1}};
    gert::StorageShape x0_shape = {{1}, {1}};
    gert::StorageShape x1_shape = {{1}, {1}};
    gert::StorageShape y0_shape = {{}, {}};
    gert::StorageShape y1_shape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 2)
                      .IrInstanceNum({1, 2}, {2})
                      .InputShapes({&concat_dim_shape, &x0_shape, &x1_shape})
                      .OutputShapes({&y0_shape, &y1_shape})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"N", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto *y0Shape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    auto *y1Shape = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);

    gert::Shape expected_shape = {1};
    ASSERT_EQ(Ops::Base::ToString(*y0Shape), Ops::Base::ToString(expected_shape));
    ASSERT_EQ(Ops::Base::ToString(*y1Shape), Ops::Base::ToString(expected_shape));
}

TEST_F(ConcatOffsetInfershapeTest, concat_offset_infershape_dtype)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ConcatOffset"), nullptr);
    auto inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ConcatOffset")->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    ge::DataType input_ref = ge::DT_INT32;
    ge::DataType output_ref = ge::DT_INT32;

    auto context_holder = gert::InferDataTypeContextFaker()
                              .NodeIoNum(4, 3)
                              .IrInstanceNum({1, 3}, {3})
                              .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .InputDataTypes({&input_ref, &input_ref, &input_ref, &input_ref})
                              .OutputDataTypes({&output_ref, &output_ref, &output_ref})
                              .Build();

    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(inferDataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT32);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_INT32);
    EXPECT_EQ(context->GetOutputDataType(2), ge::DT_INT32);
}
