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
 * \file test_max_pool_v3_grad_tiling.cpp
 * \brief Tiling UT for max_pool_v3_grad operator (nn TilingContextFaker pattern).
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class MaxPoolV3GradTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaxPoolV3GradTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MaxPoolV3GradTilingTest TearDown" << std::endl; }
};

// Tiling 测试参数：输入输出 shape、属性、期望返回值和期望 tiling key
struct TilingTestCase {
    std::vector<int64_t> origInput{1, 1, 4, 4};
    std::vector<int64_t> origOutput{1, 1, 2, 2};
    std::vector<int64_t> grad{1, 1, 2, 2};
    std::vector<int64_t> outGrad{1, 1, 4, 4};
    std::vector<int64_t> ksize{1, 1, 2, 2};
    std::vector<int64_t> strides{1, 1, 2, 2};
    std::string paddingMode = "CALCULATED";
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::string dataFormat = "NCHW";
    bool globalPooling = false;
    bool ceilMode = false;
    ge::graphStatus expectResult = ge::GRAPH_SUCCESS;
    uint64_t expectTilingKey = 258;
};

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    shape.MutableShape().SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.MutableShape().SetDim(i, dims[i]);
    }
    shape.MutableStorageShape().SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.MutableStorageShape().SetDim(i, dims[i]);
    }
    return shape;
}

static void DoTilingTest(ge::DataType dt, const TilingTestCase& tc)
{
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 262144,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64
                                        }
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    struct MaxPoolV3GradCompileInfo {
    } compile_info;

    std::string op_type("MaxPoolV3Grad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(4, 2)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    gert::StorageShape origInputShape = MakeStorageShape(tc.origInput);
    gert::StorageShape origOutputShape = MakeStorageShape(tc.origOutput);
    gert::StorageShape gradShape = MakeStorageShape(tc.grad);
    gert::StorageShape outGradShape = MakeStorageShape(tc.outGrad);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&origInputShape, &origOutputShape, &gradShape})
                      .OutputShapes({&outGradShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dt, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, dt, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, dt, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dt, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(tc.ksize)},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(tc.strides)},
                                  {"padding_mode", Ops::NN::AnyValue::CreateFrom<std::string>(tc.paddingMode)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(tc.pads)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(tc.dataFormat)},
                                  {"global_pooling", Ops::NN::AnyValue::CreateFrom<bool>(tc.globalPooling)},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(tc.ceilMode)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();

    EXPECT_EQ(tiling_func(tiling_context), tc.expectResult);
    if (tc.expectResult != ge::GRAPH_SUCCESS) {
        return;
    }

    auto tiling_key = tiling_context->GetTilingKey();
    std::cout << "tiling_key: " << tiling_key << std::endl;
    ASSERT_EQ(tiling_key, tc.expectTilingKey);
}

TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_nchw_float32)
{
    TilingTestCase tc;
    DoTilingTest(ge::DT_FLOAT, tc);
}

TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_nchw_float16)
{
    TilingTestCase tc;
    DoTilingTest(ge::DT_FLOAT16, tc);
}

TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_nhwc_float32)
{
    TilingTestCase tc;
    tc.origInput = {1, 4, 4, 1};
    tc.origOutput = {1, 2, 2, 1};
    tc.grad = {1, 2, 2, 1};
    tc.outGrad = {1, 4, 4, 1};
    tc.ksize = {1, 2, 2, 1};
    tc.strides = {1, 2, 2, 1};
    tc.dataFormat = "NHWC";
    tc.expectTilingKey = 274;
    DoTilingTest(ge::DT_FLOAT, tc);
}

TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_global_pooling_true)
{
    TilingTestCase tc;
    tc.origOutput = {1, 1, 1, 1};
    tc.grad = {1, 1, 1, 1};
    tc.strides = {1, 1, 1, 1};
    tc.globalPooling = true;
    DoTilingTest(ge::DT_FLOAT, tc);
}

TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_ceil_mode_true)
{
    TilingTestCase tc;
    tc.ksize = {1, 1, 3, 3};
    tc.strides = {1, 1, 2, 2};
    tc.ceilMode = true;
    DoTilingTest(ge::DT_FLOAT, tc);
}

TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_fail_pads_length2)
{
    TilingTestCase tc;
    tc.pads = {0, 0};
    tc.expectResult = ge::GRAPH_FAILED;
    DoTilingTest(ge::DT_FLOAT, tc);
}

TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_fail_ksize_length2)
{
    TilingTestCase tc;
    tc.ksize = {2, 2};
    tc.expectResult = ge::GRAPH_FAILED;
    DoTilingTest(ge::DT_FLOAT, tc);
}

TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_fail_strides_length2)
{
    TilingTestCase tc;
    tc.strides = {2, 2};
    tc.expectResult = ge::GRAPH_FAILED;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// pads 小于对应轴 ksize 时正常出图：H/W 各补 1，输出 (4 - 2 + 1 + 1) / 2 + 1 = 3
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_pads_less_than_ksize)
{
    TilingTestCase tc;
    tc.origOutput = {1, 1, 3, 3};
    tc.grad = {1, 1, 3, 3};
    tc.pads = {1, 1, 1, 1};
    DoTilingTest(ge::DT_FLOAT, tc);
}

// pad_top >= ksize[H]：滑窗可能完全落在填充区，非法输入需在 host 侧拦截
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_fail_pad_top_ge_ksize_h)
{
    TilingTestCase tc;
    tc.pads = {2, 0, 0, 0};
    tc.expectResult = ge::GRAPH_FAILED;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// pad_bottom >= ksize[H]
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_fail_pad_bottom_ge_ksize_h)
{
    TilingTestCase tc;
    tc.pads = {0, 3, 0, 0};
    tc.expectResult = ge::GRAPH_FAILED;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// pad_left >= ksize[W]
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_fail_pad_left_ge_ksize_w)
{
    TilingTestCase tc;
    tc.pads = {0, 0, 2, 0};
    tc.expectResult = ge::GRAPH_FAILED;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// pad_right >= ksize[W]，NHWC 格式下 ksize[W] 取 ksize[2]
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_fail_pad_right_ge_ksize_w_nhwc)
{
    TilingTestCase tc;
    tc.origInput = {1, 4, 4, 1};
    tc.origOutput = {1, 2, 2, 1};
    tc.grad = {1, 2, 2, 1};
    tc.outGrad = {1, 4, 4, 1};
    tc.ksize = {1, 2, 2, 1};
    tc.strides = {1, 2, 2, 1};
    tc.dataFormat = "NHWC";
    tc.pads = {0, 0, 0, 2};
    tc.expectResult = ge::GRAPH_FAILED;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// SAME 模式下 pads 不生效，不做 pads 与 ksize 的比较
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_pads_ge_ksize_ignored_in_same_mode)
{
    TilingTestCase tc;
    tc.paddingMode = "SAME";
    tc.pads = {8, 8, 8, 8};
    DoTilingTest(ge::DT_FLOAT, tc);
}

// global_pooling 为 true 时忽略 ksize 和 pads，不做该校验
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_pads_ge_ksize_ignored_in_global_pooling)
{
    TilingTestCase tc;
    tc.origOutput = {1, 1, 1, 1};
    tc.grad = {1, 1, 1, 1};
    tc.strides = {1, 1, 1, 1};
    tc.pads = {8, 8, 8, 8};
    tc.globalPooling = true;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// ======================== CALCULATED ceil 末窗口回退（与正向 MaxPoolV3 一致） ========================
// H 轴：input=4、kernel=3、stride=2、pad_before=0、pad_after=2（pad_after < ksize 合法）：
// 原始 ceil 结果为 3，末窗口规则 (3-1)*2=6 >= 4+0=4 成立，回退为 2
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_ceil_last_window_fallback_h)
{
    TilingTestCase tc;
    tc.origInput = {1, 1, 4, 4};
    tc.origOutput = {1, 1, 2, 2};
    tc.grad = {1, 1, 2, 2};
    tc.outGrad = {1, 1, 4, 4};
    tc.ksize = {1, 1, 3, 2};
    tc.strides = {1, 1, 2, 2};
    tc.pads = {0, 2, 0, 0};
    tc.ceilMode = true;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// W 轴：input=4、kernel=3、stride=2、pad_left=0、pad_right=2，末窗口回退为 2
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_ceil_last_window_fallback_w)
{
    TilingTestCase tc;
    tc.origInput = {1, 1, 4, 4};
    tc.origOutput = {1, 1, 2, 2};
    tc.grad = {1, 1, 2, 2};
    tc.outGrad = {1, 1, 4, 4};
    tc.ksize = {1, 1, 2, 3};
    tc.strides = {1, 1, 2, 2};
    tc.pads = {0, 0, 0, 2};
    tc.ceilMode = true;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// 末窗口回退后计算尺寸为 2，orig_output H=3 与之不一致：失败
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_fail_ceil_fallback_output_mismatch)
{
    TilingTestCase tc;
    tc.origInput = {1, 1, 4, 4};
    tc.origOutput = {1, 1, 3, 2};
    tc.grad = {1, 1, 3, 2};
    tc.outGrad = {1, 1, 4, 4};
    tc.ksize = {1, 1, 3, 2};
    tc.strides = {1, 1, 2, 2};
    tc.pads = {0, 2, 0, 0};
    tc.ceilMode = true;
    tc.expectResult = ge::GRAPH_FAILED;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// ======================== ceil_mode 仅对 CALCULATED 生效 ========================
// VALID + ceil_mode=true：按 floor 计算，(4-2)/2+1=2，与 ceil_mode=false 结果一致
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_valid_ceil_mode_true)
{
    TilingTestCase tc;
    tc.paddingMode = "VALID";
    tc.ceilMode = true;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// VALID + ceil_mode=false：结果与 ceil_mode=true 完全一致
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_valid_ceil_mode_false)
{
    TilingTestCase tc;
    tc.paddingMode = "VALID";
    tc.ceilMode = false;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// SAME + ceil_mode=true：输出尺寸为 ceil(input/stride)=2，不执行末窗口回退
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_same_ceil_mode_true)
{
    TilingTestCase tc;
    tc.paddingMode = "SAME";
    tc.ceilMode = true;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// ======================== pads 与 ksize 边界（NHWC） ========================
// NHWC 下 pad=ksize-1 成功：ksize H/W=2，pads 全 1，输出 (4-2+1+1)/2+1=3
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_pads_ksize_minus_one_nhwc)
{
    TilingTestCase tc;
    tc.origInput = {1, 4, 4, 1};
    tc.origOutput = {1, 3, 3, 1};
    tc.grad = {1, 3, 3, 1};
    tc.outGrad = {1, 4, 4, 1};
    tc.ksize = {1, 2, 2, 1};
    tc.strides = {1, 2, 2, 1};
    tc.dataFormat = "NHWC";
    tc.pads = {1, 1, 1, 1};
    tc.expectTilingKey = 274;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// NHWC 下 pad_top=ksize[H] 失败
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_fail_pad_top_ge_ksize_h_nhwc)
{
    TilingTestCase tc;
    tc.origInput = {1, 4, 4, 1};
    tc.origOutput = {1, 2, 2, 1};
    tc.grad = {1, 2, 2, 1};
    tc.outGrad = {1, 4, 4, 1};
    tc.ksize = {1, 2, 2, 1};
    tc.strides = {1, 2, 2, 1};
    tc.dataFormat = "NHWC";
    tc.pads = {2, 0, 0, 0};
    tc.expectResult = ge::GRAPH_FAILED;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// ======================== 空张量 ========================
// 输入 H=0：orig_output 必须为空，tiling 正常出图
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_empty_input_h)
{
    TilingTestCase tc;
    tc.origInput = {1, 1, 0, 4};
    tc.origOutput = {1, 1, 0, 4};
    tc.grad = {1, 1, 0, 4};
    tc.outGrad = {1, 1, 0, 4};
    DoTilingTest(ge::DT_FLOAT, tc);
}

// ======================== indices 类型选择的临界值 ========================
// 平面内索引超 INT32_MAX（h*w=46341*46341>INT32_MAX），全局计数均在 uint32 内：int64 模板
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_int64_indices_plane_over_int32)
{
    TilingTestCase tc;
    tc.origInput = {1, 1, 46341, 46341};
    tc.origOutput = {1, 1, 23170, 23170};
    tc.grad = {1, 1, 23170, 23170};
    tc.outGrad = {1, 1, 46341, 46341};
    tc.ksize = {1, 1, 2, 2};
    tc.strides = {1, 1, 2, 2};
    tc.expectTilingKey = 2;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// 全局输入元素总数超 UINT32_MAX（平面 h*w=46340*46340<=INT32_MAX）：int64 模板
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_int64_indices_total_input_over_uint32)
{
    TilingTestCase tc;
    tc.origInput = {2, 2, 46340, 46340};
    tc.origOutput = {2, 2, 23170, 23170};
    tc.grad = {2, 2, 23170, 23170};
    tc.outGrad = {2, 2, 46340, 46340};
    tc.ksize = {1, 1, 2, 2};
    tc.strides = {1, 1, 2, 2};
    tc.expectTilingKey = 2;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// 全局输出元素总数超 UINT32_MAX（输入总数与平面均在范围内）：int64 模板
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_int64_indices_total_output_over_uint32)
{
    TilingTestCase tc;
    tc.origInput = {2, 1, 46340, 46340};
    tc.origOutput = {2, 1, 46594, 46594};
    tc.grad = {2, 1, 46594, 46594};
    tc.outGrad = {2, 1, 46340, 46340};
    tc.ksize = {1, 1, 255, 255};
    tc.strides = {1, 1, 1, 1};
    tc.pads = {254, 254, 254, 254};
    tc.expectTilingKey = 2;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// 平面与全局输入总数均在 uint32 边界内：int32 模板
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_int32_indices_boundary)
{
    TilingTestCase tc;
    tc.origInput = {1, 1, 46340, 46340};
    tc.origOutput = {1, 1, 23170, 23170};
    tc.grad = {1, 1, 23170, 23170};
    tc.outGrad = {1, 1, 46340, 46340};
    tc.ksize = {1, 1, 2, 2};
    tc.strides = {1, 1, 2, 2};
    tc.expectTilingKey = 258;
    DoTilingTest(ge::DT_FLOAT, tc);
}

// ======================== workspace 溢出（纯 host 计算，不真实分配） ========================
// n=2^30、h=w=65536：totalOutput=2^62，int64 indices 下 2^62*8 溢出 size_t：失败
TEST_F(MaxPoolV3GradTilingTest, max_pool_v3_grad_tiling_fail_workspace_overflow)
{
    TilingTestCase tc;
    tc.origInput = {1073741824, 1, 65536, 65536};
    tc.origOutput = {1073741824, 1, 65536, 65536};
    tc.grad = {1073741824, 1, 65536, 65536};
    tc.outGrad = {1073741824, 1, 65536, 65536};
    tc.ksize = {1, 1, 1, 1};
    tc.strides = {1, 1, 1, 1};
    tc.expectResult = ge::GRAPH_FAILED;
    DoTilingTest(ge::DT_FLOAT, tc);
}
