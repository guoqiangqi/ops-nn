/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "platform/platform_info.h"
#include "platform/soc_spec.h"

class ReluV2ProtoTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ReluV2ProtoTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ReluV2ProtoTest TearDown" << std::endl; }
};

// 平台桩: 按 soc_info.arch_type 注入(与 group_norm_silu UT 样板一致)
static void SetPlatform(const int32_t npuArch, const std::string& soc)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.soc_info.arch_type = npuArch;
    platformInfo.str_info.short_soc_version = soc;
    optiCompilationInfo.soc_version = soc;
    fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
}

TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_rt1_1982)
{
    SetPlatform(static_cast<int32_t>(NpuArch::DAV_3510), "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {2, 10, 11, 16};
    gert::Shape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output_desc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expected_output_shape = {2, 10, 11, 16};
    ASSERT_EQ(Ops::Base::ToString(*output_desc), Ops::Base::ToString(expected_output_shape));
}

// 960pr(9202) 同属 arch35 家族: mask 随 x, 输出即 x 形状
TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_960pr)
{
    SetPlatform(static_cast<int32_t>(NpuArch::DAV_9202), "Ascend960PR");
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {2, 10, 11, 16};
    gert::Shape outputShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output_desc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expected_output_shape = {2, 10, 11, 16};
    ASSERT_EQ(Ops::Base::ToString(*output_desc), Ops::Base::ToString(expected_output_shape));
}

TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_02)
{
    SetPlatform(static_cast<int32_t>(NpuArch::DAV_3510), "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {2, 10};
    gert::Shape outputShape = {-1, -1, -1, -1, 16};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(ReluV2ProtoTest, infer_axis_type_with_input_dim_num_great_than_1)
{
    SetPlatform(static_cast<int32_t>(NpuArch::DAV_3510), "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {-1, -1, -1, -1};
    gert::Shape outputShape = {-1, -1, -1, -1};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(ReluV2ProtoTest, infer_axis_type_with_input_dim_num_great_than_2)
{
    SetPlatform(static_cast<int32_t>(NpuArch::DAV_3510), "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {-1, -1, -1, -1, -1};
    gert::Shape outputShape = {-1, -1, -1, -1, -1};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(ReluV2ProtoTest, infer_axis_type_with_input_dim_num_great_than_3)
{
    SetPlatform(static_cast<int32_t>(NpuArch::DAV_3510), "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {-1, -1, -1, -1, -1};
    gert::Shape outputShape = {-1, -1, -1, -1, -1};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_HWCN, ge::FORMAT_HWCN)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_HWCN, ge::FORMAT_HWCN)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_HWCN, ge::FORMAT_HWCN)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_1982_01)
{
    SetPlatform(static_cast<int32_t>(NpuArch::DAV_3510), "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {2, 10, 11, 16};
    gert::Shape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output_desc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expected_output_shape = {2, 10, 11, 16};
    ASSERT_EQ(Ops::Base::ToString(*output_desc), Ops::Base::ToString(expected_output_shape));
}

TEST_F(ReluV2ProtoTest, relu_v2_infer_dtype_1982)
{
    SetPlatform(static_cast<int32_t>(NpuArch::DAV_3510), "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {2, 10, 11, 16};
    gert::Shape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto output_desc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expected_output_shape = {2, 10, 11, 16};
    ASSERT_EQ(Ops::Base::ToString(*output_desc), Ops::Base::ToString(expected_output_shape));
}

TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_fp32_nd)
{
    SetPlatform(static_cast<int32_t>(NpuArch::DAV_3510), "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {32, 64, 128};
    gert::Shape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_empty)
{
    SetPlatform(static_cast<int32_t>(NpuArch::DAV_3510), "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {0, 0};
    gert::Shape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(ReluV2ProtoTest, relu_v2_infer_shape_large)
{
    SetPlatform(static_cast<int32_t>(NpuArch::DAV_3510), "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {1024, 1024};
    gert::Shape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&outputShape, &outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// 分支看护: arch=3510/9201 时 mask 随 x(shape一致), 不走 NC1HWC0 mask 计算
TEST_F(ReluV2ProtoTest, relu_v2_3510_mask_follows_x_test)
{
    SetPlatform(static_cast<int32_t>(NpuArch::DAV_3510), "Ascend950");
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {2, 10, 11, 16};
    gert::Shape yShape = {};
    gert::Shape maskShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_UINT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto yDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    auto maskDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
    ASSERT_EQ(Ops::Base::ToString(*yDesc), Ops::Base::ToString(xShape));
    ASSERT_EQ(Ops::Base::ToString(*maskDesc), Ops::Base::ToString(xShape));
}

// 非arch35家族: mask 走 NC1HWC0 计算路径, 不随 x
TEST_F(ReluV2ProtoTest, relu_v2_non3510_mask_nc1hwc0_test)
{
    SetPlatform(static_cast<int32_t>(NpuArch::DAV_2201), "Ascend910B");
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_shape;
    gert::Shape xShape = {2, 10, 11, 16};
    gert::Shape yShape = {};
    gert::Shape maskShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeOutputTd(1, ge::DT_UINT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto yDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*yDesc), Ops::Base::ToString(xShape));
    // 2201 不在 kSupportedNpuArchs, mask 不随 x, 走 NC1HWC0 格式计算
    auto maskDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);
    ASSERT_NE(Ops::Base::ToString(*maskDesc), Ops::Base::ToString(xShape));
}

// AS31XM1 soc 名兜底: mask dtype 应为 uint1(kUint1MaskSocFallback)
TEST_F(ReluV2ProtoTest, relu_v2_as31xm1_uint1_fallback_test)
{
    SetPlatform(static_cast<int32_t>(NpuArch::DAV_3102), "AS31XM1");
    auto inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV2")->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(inferDataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_UINT1);
}
