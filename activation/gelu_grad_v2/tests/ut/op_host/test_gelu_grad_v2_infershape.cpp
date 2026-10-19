/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/gelu_grad_v2_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"

class GeluGradV2Test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GeluGradV2Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GeluGradV2Test TearDown" << std::endl; }
};

// 平台桩: CheckNpuArch 走 PlatFormInfos 的 NpuArch 资源(与 ASoftmax 样板一致)
static void SetPlatform(const std::string& npuArch, const std::string& soc)
{
    fe::PlatFormInfos platform_infos;
    (void)platform_infos.Init();
    std::map<std::string, std::string> version_res{{"NpuArch", npuArch}, {"Short_SoC_version", soc}};
    platform_infos.SetPlatformRes("version", version_res);
    fe::OptionalInfos optional_infos;
    (void)optional_infos.Init();
    optional_infos.SetSocVersion(soc);
    fe::PlatformInfoManager::Instance().platform_infos_map_[soc] = platform_infos;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optional_infos);
}

TEST_F(GeluGradV2Test, gelu_grad_v2_infershape_950_test)
{
    SetPlatform("3510", "Ascend950");
    ge::op::GeluGradV2 op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 16}, {1, 16}};
    auto tensor_desc = create_desc_shape_range({-1, -1}, ge::DT_FLOAT, ge::FORMAT_ND, {16, 16}, ge::FORMAT_ND,
                                               shape_range);

    op.UpdateInputDesc("dy", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    auto ret = op.InferShapeAndType();
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("z");
    EXPECT_EQ(output_desc.GetDataType(), ge::DT_FLOAT);

    std::vector<int64_t> expected_output_shape = {-1, -1};
    EXPECT_EQ(output_desc.GetShape().GetDimNum(), 2);
}

TEST_F(GeluGradV2Test, gelu_grad_v2_infershape_950_test2)
{
    SetPlatform("3510", "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluGradV2")->infer_shape;

    gert::Shape input_shape_dy = {1, 16};
    gert::Shape input_shape_x = {16, 16};
    gert::Shape output_shape_z = {16, 16};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape_dy, &input_shape_x})
                      .OutputShapes({&output_shape_z})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(GeluGradV2Test, gelu_grad_v2_infershape_910_93)
{
    SetPlatform("2201", "Ascend910_93");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluGradV2")->infer_shape;

    gert::Shape input_shape_dy = {1, 16};
    gert::Shape input_shape_x = {16, 16};
    gert::Shape output_shape_z = {16, 16};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape_dy, &input_shape_x})
                      .OutputShapes({&output_shape_z})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(GeluGradV2Test, gelu_grad_v2_infershape_950_float16_test)
{
    SetPlatform("3510", "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluGradV2")->infer_shape;

    gert::Shape input_shape_dy = {32, 64, 128};
    gert::Shape input_shape_x = {32, 64, 128};
    gert::Shape output_shape_z = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape_dy, &input_shape_x})
                      .OutputShapes({&output_shape_z})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(GeluGradV2Test, gelu_grad_v2_infershape_950_bf16_test)
{
    SetPlatform("3510", "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluGradV2")->infer_shape;

    gert::Shape input_shape_dy = {64, 64};
    gert::Shape input_shape_x = {64, 64};
    gert::Shape output_shape_z = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape_dy, &input_shape_x})
                      .OutputShapes({&output_shape_z})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(GeluGradV2Test, gelu_grad_v2_infershape_950_4d_nchw_test)
{
    SetPlatform("3510", "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluGradV2")->infer_shape;

    gert::Shape input_shape_dy = {2, 64, 112, 112};
    gert::Shape input_shape_x = {2, 64, 112, 112};
    gert::Shape output_shape_z = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape_dy, &input_shape_x})
                      .OutputShapes({&output_shape_z})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(GeluGradV2Test, gelu_grad_v2_infershape_950_5d_test)
{
    SetPlatform("3510", "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluGradV2")->infer_shape;

    gert::Shape input_shape_dy = {2, 4, 8, 16, 32};
    gert::Shape input_shape_x = {2, 4, 8, 16, 32};
    gert::Shape output_shape_z = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape_dy, &input_shape_x})
                      .OutputShapes({&output_shape_z})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(GeluGradV2Test, gelu_grad_v2_infershape_950_empty_test)
{
    SetPlatform("3510", "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluGradV2")->infer_shape;

    gert::Shape input_shape_dy = {0, 0};
    gert::Shape input_shape_x = {0, 0};
    gert::Shape output_shape_z = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape_dy, &input_shape_x})
                      .OutputShapes({&output_shape_z})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(GeluGradV2Test, gelu_grad_v2_infershape_950_scalar_test)
{
    SetPlatform("3510", "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluGradV2")->infer_shape;

    gert::Shape input_shape_dy = {};
    gert::Shape input_shape_x = {};
    gert::Shape output_shape_z = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape_dy, &input_shape_x})
                      .OutputShapes({&output_shape_z})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(GeluGradV2Test, gelu_grad_v2_infershape_950_large_test)
{
    SetPlatform("3510", "Ascend950");

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("GeluGradV2")->infer_shape;

    gert::Shape input_shape_dy = {1024, 1024};
    gert::Shape input_shape_x = {1024, 1024};
    gert::Shape output_shape_z = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape_dy, &input_shape_x})
                      .OutputShapes({&output_shape_z})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}
// 分支看护: arch=3510 时 z 为 (dy,x) 的 broadcast 结果
TEST_F(GeluGradV2Test, gelu_grad_v2_infershape_3510_broadcast_diff_shape_test)
{
    SetPlatform("3510", "Ascend950");
    ge::op::GeluGradV2 op;
    auto dyDesc = create_desc_shape_range({16, 16}, ge::DT_FLOAT, ge::FORMAT_ND, {16, 16}, ge::FORMAT_ND,
                                          {{16, 16}, {16, 16}});
    auto xDesc = create_desc_shape_range({1, 16}, ge::DT_FLOAT, ge::FORMAT_ND, {1, 16}, ge::FORMAT_ND,
                                         {{1, 1}, {16, 16}});
    op.UpdateInputDesc("dy", dyDesc);
    op.UpdateInputDesc("x", xDesc);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    auto outputDesc = op.GetOutputDesc("z");
    std::vector<int64_t> expectedShape = {16, 16};
    EXPECT_EQ(outputDesc.GetShape().GetDims(), expectedShape);
}

// 分支看护: 非3510 arch 时 z 拷贝自输入 x
TEST_F(GeluGradV2Test, gelu_grad_v2_infershape_non3510_copy_from_x_test)
{
    SetPlatform("2201", "Ascend910_93");
    ge::op::GeluGradV2 op;
    auto dyDesc = create_desc_shape_range({16, 16}, ge::DT_FLOAT, ge::FORMAT_ND, {16, 16}, ge::FORMAT_ND,
                                          {{16, 16}, {16, 16}});
    auto xDesc = create_desc_shape_range({1, 16}, ge::DT_FLOAT, ge::FORMAT_ND, {1, 16}, ge::FORMAT_ND,
                                         {{1, 1}, {16, 16}});
    op.UpdateInputDesc("dy", dyDesc);
    op.UpdateInputDesc("x", xDesc);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    auto outputDesc = op.GetOutputDesc("z");
    std::vector<int64_t> expectedShape = {1, 16};
    EXPECT_EQ(outputDesc.GetShape().GetDims(), expectedShape);
}
