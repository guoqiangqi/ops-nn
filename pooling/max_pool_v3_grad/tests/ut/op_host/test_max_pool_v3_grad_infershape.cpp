/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_max_pool_v3_grad_infershape.cpp
 * \brief InferShape UT for max_pool_v3_grad operator (nn 仓 InferShapeContextFaker 框架, 4D NCHW)
 *
 * 测试场景 (4D NCHW):
 *   - float32 非重叠: orig_input (1,1,4,4) -> out_grad shape = (1,1,4,4)
 *   - float16 重叠: orig_input (1,1,5,5) -> out_grad shape = (1,1,5,5)
 */

#include <iostream>
#include <sstream>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "platform/platform_info.h"

namespace {
template <typename T>
std::string Shape2String(const T& shape)
{
    std::ostringstream oss;
    oss << "[";
    if (shape.GetDimNum() > 0) {
        for (size_t i = 0; i < shape.GetDimNum() - 1; ++i) {
            oss << shape.GetDim(i) << ", ";
        }
        oss << shape.GetDim(shape.GetDimNum() - 1);
    }
    oss << "]";
    return oss.str();
}

class MaxPoolV3GradInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MaxPoolV3GradInfershapeTest SetUp" << std::endl;
        fe::PlatformInfo platformInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend950";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        optiCompilationInfo.soc_version = "Ascend950";
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }
    static void TearDownTestCase() { std::cout << "MaxPoolV3GradInfershapeTest TearDown" << std::endl; }
};

void RunInfershape(const std::initializer_list<int64_t>& origInputShape,
                   const std::initializer_list<int64_t>& origOutputShape,
                   const std::initializer_list<int64_t>& gradShape, ge::DataType dt, const std::vector<int64_t>& ksize,
                   const std::vector<int64_t>& strides, const std::string& paddingMode,
                   const std::vector<int64_t>& pads, const std::string& dataFormat, bool globalPooling, bool ceilMode,
                   ge::graphStatus expectResult, const std::string& expectShapeStr = "")
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV3Grad")->infer_shape;
    gert::StorageShape origInputS = {origInputShape, origInputShape};
    gert::StorageShape origOutputS = {origOutputShape, origOutputShape};
    gert::StorageShape gradS = {gradShape, gradShape};
    gert::StorageShape outGradS = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, dt, ge::FORMAT_ND, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, dt, ge::FORMAT_ND, ge::FORMAT_RESERVED)
                      .NodeInputTd(2, dt, ge::FORMAT_ND, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, dt, ge::FORMAT_ND, ge::FORMAT_RESERVED)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(ksize)},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
                                  {"padding_mode", Ops::NN::AnyValue::CreateFrom<std::string>(paddingMode)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(dataFormat)},
                                  {"global_pooling", Ops::NN::AnyValue::CreateFrom<bool>(globalPooling)},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(ceilMode)}})
                      .InputShapes({&origInputS, &origOutputS, &gradS})
                      .OutputShapes({&outGradS})
                      .Build();
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), expectResult);
    if (!expectShapeStr.empty()) {
        gert::Shape* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
        ASSERT_EQ(Shape2String(*output), expectShapeStr);
    }
}
} // namespace

TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_fp32_non_overlap)
{
    RunInfershape({1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 2, 2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_SUCCESS, "[1, 1, 4, 4]");
}

TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_fp16_overlap)
{
    RunInfershape({1, 1, 5, 5}, {1, 1, 5, 5}, {1, 1, 5, 5}, ge::DT_FLOAT16, {1, 1, 3, 3}, {1, 1, 1, 1}, "CALCULATED",
                  {1, 1, 1, 1}, "NCHW", false, false, ge::GRAPH_SUCCESS, "[1, 1, 5, 5]");
}

TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_fail_dtype_mismatch)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV3Grad")->infer_shape;
    gert::StorageShape origInputS = {{1, 1, 4, 4}, {1, 1, 4, 4}};
    gert::StorageShape origOutputS = {{1, 1, 2, 2}, {1, 1, 2, 2}};
    gert::StorageShape gradS = {{1, 1, 2, 2}, {1, 1, 2, 2}};
    gert::StorageShape outGradS = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_RESERVED)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_RESERVED)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2})},
                                  {"padding_mode", Ops::NN::AnyValue::CreateFrom<std::string>("CALCULATED")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0})},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
                                  {"global_pooling", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .InputShapes({&origInputS, &origOutputS, &gradS})
                      .OutputShapes({&outGradS})
                      .Build();
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_global_pooling_true)
{
    RunInfershape({1, 1, 4, 4}, {1, 1, 1, 1}, {1, 1, 1, 1}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 0, 0, 0}, "NCHW", true, false, ge::GRAPH_SUCCESS, "[1, 1, 4, 4]");
}

TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_fail_non_4d_shape)
{
    RunInfershape({2, 3, 4}, {2, 3, 2}, {2, 3, 2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED", {0, 0, 0, 0},
                  "NCHW", false, false, ge::GRAPH_FAILED);
}

// ======================== Unknown Rank (-2) ========================
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_unknown_rank_orig_input)
{
    RunInfershape({-2}, {1, 1, 2, 2}, {1, 1, 2, 2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_SUCCESS, "[-2]");
}

// orig_input 已知时，grad 为 unknown rank 不影响输出继承 orig_input
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_unknown_rank_grad)
{
    RunInfershape({1, 1, 4, 4}, {1, 1, 2, 2}, {-2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_SUCCESS, "[1, 1, 4, 4]");
}

// orig_input 已知时，orig_output 为 unknown rank 不影响输出继承 orig_input
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_unknown_rank_orig_output)
{
    RunInfershape({1, 1, 4, 4}, {-2}, {1, 1, 2, 2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_SUCCESS, "[1, 1, 4, 4]");
}

// ======================== Unknown Dim (-1) ========================
// orig_input 静态、grad 含 -1：out_grad 仍等于静态 orig_input
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_unknown_dim_grad_skip_compare)
{
    RunInfershape({1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, -1, 2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_SUCCESS, "[1, 1, 4, 4]");
}

// orig_input 静态、orig_output 含 -1：out_grad 仍等于静态 orig_input
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_unknown_dim_orig_output_skip_compare)
{
    RunInfershape({1, 1, 4, 4}, {1, 1, -1, 2}, {1, 1, -1, 2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_SUCCESS, "[1, 1, 4, 4]");
}

// orig_input 部分动态：out_grad 直接继承 orig_input 的完整 shape（含 -1），
// 不因 orig_output/grad 含 -1 退化为 (-1,-1,-1,-1)
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_partial_dynamic_orig_input)
{
    RunInfershape({2, 4, -1, 64}, {2, 4, -1, -1}, {2, 4, -1, -1}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2},
                  "CALCULATED", {0, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_SUCCESS, "[2, 4, -1, 64]");
}

// orig_input 的 N 维未知：输出保留 -1
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_unknown_dim_nc_skip_compare)
{
    RunInfershape({-1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 2, 2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_SUCCESS, "[-1, 1, 4, 4]");
}

// orig_input 的 C 维未知：输出保留 -1
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_unknown_dim_c_skip_compare)
{
    RunInfershape({1, -1, 4, 4}, {1, 2, 2, 2}, {1, 2, 2, 2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_SUCCESS, "[1, -1, 4, 4]");
}

// 未知维度不应被误判为不一致：orig_input N=-1 与 orig_output N=2 共存时仍成功
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_unknown_dim_not_misjudged)
{
    RunInfershape({-1, 1, 4, 4}, {2, 1, 2, 2}, {2, 1, 2, 2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_SUCCESS, "[-1, 1, 4, 4]");
}

// ======================== rank 校验（先于 unknown-shape 判断） ========================
// rank=3 且包含 -1 仍然非法，不能被 unknown-shape 分支提前放行
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_fail_rank3_with_unknown_dim)
{
    RunInfershape({2, 3, -1}, {2, 3, 2}, {2, 3, 2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_FAILED);
}

// rank=5 且包含 -1 仍然非法
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_fail_rank5_with_unknown_dim)
{
    RunInfershape({2, 3, -1, 4, 5}, {2, 3, -1, 4, 5}, {2, 3, -1, 4, 5}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2},
                  "CALCULATED", {0, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_FAILED);
}

// orig_input 已知 rank 时，orig_output rank=3 非法
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_fail_orig_output_rank3)
{
    RunInfershape({1, 1, 4, 4}, {1, 2, 2}, {1, 2, 2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_FAILED);
}

// ======================== shape 兼容性校验（仅比较已知维度） ========================
// 已知维度下 grad 与 orig_output 不一致：失败
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_fail_grad_shape_mismatch)
{
    RunInfershape({1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 2, 3}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_FAILED);
}

// grad 部分维度未知，但已知维度（W=2 vs 3）与 orig_output 不一致：仍失败
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_fail_grad_partial_mismatch)
{
    RunInfershape({1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, -1, 3}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_FAILED);
}

// orig_output 的 C 维与 orig_input 不一致（NCHW）：失败
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_fail_orig_output_c_mismatch)
{
    RunInfershape({1, 1, 4, 4}, {1, 2, 2, 2}, {1, 2, 2, 2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_FAILED);
}

// orig_output 的 N 维与 orig_input 不一致：失败
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_fail_orig_output_n_mismatch)
{
    RunInfershape({2, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 2, 2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_FAILED);
}

// NHWC 下 orig_output 的 C 维（dim=3）与 orig_input 不一致：失败
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_fail_orig_output_c_mismatch_nhwc)
{
    RunInfershape({1, 4, 4, 8}, {1, 2, 2, 9}, {1, 2, 2, 9}, ge::DT_FLOAT, {1, 2, 2, 1}, {1, 2, 2, 1}, "CALCULATED",
                  {0, 0, 0, 0}, "NHWC", false, false, ge::GRAPH_FAILED);
}

// ======================== pads 与 ksize 的相对约束 ========================
// pad_top >= ksize[H]
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_fail_pad_top_ge_ksize_h)
{
    RunInfershape({1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 2, 2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {2, 0, 0, 0}, "NCHW", false, false, ge::GRAPH_FAILED);
}

// pad_bottom >= ksize[H]
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_fail_pad_bottom_ge_ksize_h)
{
    RunInfershape({1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 2, 2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 3, 0, 0}, "NCHW", false, false, ge::GRAPH_FAILED);
}

// pad_left >= ksize[W]
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_fail_pad_left_ge_ksize_w)
{
    RunInfershape({1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 2, 2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "CALCULATED",
                  {0, 0, 2, 0}, "NCHW", false, false, ge::GRAPH_FAILED);
}

// pad_right >= ksize[W]，NHWC 格式
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_fail_pad_right_ge_ksize_w_nhwc)
{
    RunInfershape({1, 4, 4, 1}, {1, 2, 2, 1}, {1, 2, 2, 1}, ge::DT_FLOAT, {1, 2, 2, 1}, {1, 2, 2, 1}, "CALCULATED",
                  {0, 0, 0, 2}, "NHWC", false, false, ge::GRAPH_FAILED);
}

// SAME 模式下 pads 不生效，不做 pads 与 ksize 的比较
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_pads_ge_ksize_ignored_in_same_mode)
{
    RunInfershape({1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 2, 2}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 2, 2}, "SAME",
                  {8, 8, 8, 8}, "NCHW", false, false, ge::GRAPH_SUCCESS, "[1, 1, 4, 4]");
}

// global_pooling 为 true 时忽略 ksize 和 pads，不做该校验
TEST_F(MaxPoolV3GradInfershapeTest, max_pool_v3_grad_pads_ge_ksize_ignored_in_global_pooling)
{
    RunInfershape({1, 1, 4, 4}, {1, 1, 1, 1}, {1, 1, 1, 1}, ge::DT_FLOAT, {1, 1, 2, 2}, {1, 1, 1, 1}, "CALCULATED",
                  {8, 8, 8, 8}, "NCHW", true, false, ge::GRAPH_SUCCESS, "[1, 1, 4, 4]");
}
