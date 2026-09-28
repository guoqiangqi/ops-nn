/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_max_pool_grad_extra_tiling.cpp
 * \brief MaxPoolGrad tiling 覆盖增强: simt 模板(NHWC/int64 大 shape)、
 *        base 的 NHWC/退化 attr 分支与 NHWC 错误分支
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"

using namespace std;
using namespace ge;

namespace {
struct MaxPoolGradExtraCompileInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
};
} // namespace

class MaxPoolGradExtraTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaxPoolGradExtraTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MaxPoolGradExtraTiling TearDown" << std::endl; }
};

/*
 * 通用执行器: ksizeDimNum==1 表示 ksize 传单元素(退化分支);
 * withDataFormat=false 时不传 data_format attr(覆盖 GetDataFormat 的 nullptr 分支)
 */
static void ExecuteMaxPoolGradExtraCase(gert::StorageShape& x1Shape, gert::StorageShape& x2Shape,
                                        gert::StorageShape& gradShape, gert::StorageShape& yShape,
                                        std::vector<int64_t> ksize, std::vector<int64_t> strides, std::string padding,
                                        std::string dataFormat, ge::DataType dtype, ge::graphStatus expectStatus,
                                        bool withDataFormat = true)
{
    string compile_info_string = R"({
         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                           "Intrinsic_fix_pipe_l0c2out": false,
                           "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l0c2ub": true,
                           "Intrinsic_data_move_out2l1_nd2nz": false,
                           "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                           "CORE_NUM": 64}
                           })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    MaxPoolGradExtraCompileInfo compile_info;

    std::string op_type("MaxPoolGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    ge::Format format = (dataFormat == "NHWC") ? ge::FORMAT_NHWC : ge::FORMAT_NCHW;

    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(ksize)},
        {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
        {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(padding)}};
    if (withDataFormat) {
        attrs.push_back({"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(dataFormat)});
    }

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x1Shape, &x2Shape, &gradShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dtype, format, format)
                      .NodeInputTd(1, dtype, format, format)
                      .NodeInputTd(2, dtype, format, format)
                      .NodeOutputTd(0, dtype, format, format)
                      .NodeAttrs(attrs)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    ASSERT_EQ(tiling_func(tiling_context), expectStatus);
    if (expectStatus == ge::GRAPH_SUCCESS) {
        ASSERT_GE(tiling_context->GetBlockDim(), 1U);
    }
}

// ===================== Simt 模板(优先级 100, NCHW(0) 拒绝后兜底) =====================

// NHWC: MaxPoolGradNCHWTiling::GetShapeAttrsInfo 对非 NCHW 返回 PARAM_INVALID(137-138 行)
// -> fallthrough 到 simt; 覆盖 base SetInputParams 的 NHWC 维度映射(283 行)、
// SetAttrParams 的 NHWC 索引分支(313/321 行)与 simt DoOpTiling/GetTilingKey(NHWC)/PostTiling 全链路
TEST_F(MaxPoolGradExtraTiling, max_pool_grad_simt_nhwc_fp16_valid)
{
    gert::StorageShape x1Shape = {{1, 4, 4, 1}, {1, 4, 4, 1}};
    gert::StorageShape x2Shape = {{1, 2, 2, 1}, {1, 2, 2, 1}};
    gert::StorageShape gradShape = {{1, 2, 2, 1}, {1, 2, 2, 1}};
    gert::StorageShape yShape = {{1, 4, 4, 1}, {1, 4, 4, 1}};
    ExecuteMaxPoolGradExtraCase(x1Shape, x2Shape, gradShape, yShape, {1, 2, 2, 1}, {1, 2, 2, 1}, "VALID", "NHWC",
                                ge::DT_FLOAT16, ge::GRAPH_SUCCESS);
}

// NHWC fp32 + SAME padding: simt 的 NHWC + int32 tiling key 与 pad 推导分支
TEST_F(MaxPoolGradExtraTiling, max_pool_grad_simt_nhwc_fp32_same)
{
    gert::StorageShape x1Shape = {{2, 8, 8, 3}, {2, 8, 8, 3}};
    gert::StorageShape x2Shape = {{2, 4, 4, 3}, {2, 4, 4, 3}};
    gert::StorageShape gradShape = {{2, 4, 4, 3}, {2, 4, 4, 3}};
    gert::StorageShape yShape = {{2, 8, 8, 3}, {2, 8, 8, 3}};
    ExecuteMaxPoolGradExtraCase(x1Shape, x2Shape, gradShape, yShape, {1, 2, 2, 1}, {1, 2, 2, 1}, "SAME", "NHWC",
                                ge::DT_FLOAT, ge::GRAPH_SUCCESS);
}

// NCHW 超大 shape: hX*wX > INT32_MAX -> SetOtherInputParams isInt32Meet=1(392-396 行),
// NCHW IsCapable 因 isInt32Meet != 0 拒绝 -> simt; simt GetTilingKey 的 planeSize>INT32_MAX
// 走 TPL_INT64 档
TEST_F(MaxPoolGradExtraTiling, max_pool_grad_simt_nchw_int64_big_shape)
{
    gert::StorageShape x1Shape = {{1, 1, 65536, 32768}, {1, 1, 65536, 32768}};
    gert::StorageShape x2Shape = {{1, 1, 32768, 16384}, {1, 1, 32768, 16384}};
    gert::StorageShape gradShape = {{1, 1, 32768, 16384}, {1, 1, 32768, 16384}};
    gert::StorageShape yShape = {{1, 1, 65536, 32768}, {1, 1, 65536, 32768}};
    ExecuteMaxPoolGradExtraCase(x1Shape, x2Shape, gradShape, yShape, {1, 1, 2, 2}, {1, 1, 2, 2}, "SAME", "NCHW",
                                ge::DT_FLOAT, ge::GRAPH_SUCCESS);
}

// ===================== base 退化 attr 分支 =====================
// 注: SetAttrParams 的 kSizeDimNum==1(313-314 行)与 stridesDimNum==0(317-319 行)分支为死代码:
// CheckAttrShape(256-261 行)强制 ksize/strides 长度为 4, 单元素/空列表在进入 SetAttrParams 前即被拒绝

// 不传 data_format attr: GetDataFormat 的 data_format==nullptr 分支(57 行)返回空串,
// CheckInputShape(112 行)校验 format 必须为 NHWC/NCHW -> 空串被拒, 覆盖两条分支
TEST_F(MaxPoolGradExtraTiling, max_pool_grad_no_data_format_attr_failed)
{
    gert::StorageShape x1Shape = {{1, 1, 4, 4}, {1, 1, 4, 4}};
    gert::StorageShape x2Shape = {{1, 1, 2, 2}, {1, 1, 2, 2}};
    gert::StorageShape gradShape = {{1, 1, 2, 2}, {1, 1, 2, 2}};
    gert::StorageShape yShape = {{1, 1, 4, 4}, {1, 1, 4, 4}};
    ExecuteMaxPoolGradExtraCase(x1Shape, x2Shape, gradShape, yShape, {1, 1, 2, 2}, {1, 1, 2, 2}, "VALID", "NCHW",
                                ge::DT_FLOAT, ge::GRAPH_FAILED, false);
}

// ===================== base NHWC 错误分支 =====================

// NHWC 下 ksize[0]!=1: CheckKSizeStridesForNhwc 失败(168-171 行)
TEST_F(MaxPoolGradExtraTiling, max_pool_grad_nhwc_invalid_ksize_n_dim)
{
    gert::StorageShape x1Shape = {{1, 4, 4, 1}, {1, 4, 4, 1}};
    gert::StorageShape x2Shape = {{1, 2, 2, 1}, {1, 2, 2, 1}};
    gert::StorageShape gradShape = {{1, 2, 2, 1}, {1, 2, 2, 1}};
    gert::StorageShape yShape = {{1, 4, 4, 1}, {1, 4, 4, 1}};
    ExecuteMaxPoolGradExtraCase(x1Shape, x2Shape, gradShape, yShape, {2, 2, 2, 1}, {1, 2, 2, 1}, "VALID", "NHWC",
                                ge::DT_FLOAT16, ge::GRAPH_FAILED);
}

// NHWC 下 strides[C]!=1: CheckKSizeStridesForNhwc 的 strides 校验失败(171-177 行)
TEST_F(MaxPoolGradExtraTiling, max_pool_grad_nhwc_invalid_strides_c_dim)
{
    gert::StorageShape x1Shape = {{1, 4, 4, 1}, {1, 4, 4, 1}};
    gert::StorageShape x2Shape = {{1, 2, 2, 1}, {1, 2, 2, 1}};
    gert::StorageShape gradShape = {{1, 2, 2, 1}, {1, 2, 2, 1}};
    gert::StorageShape yShape = {{1, 4, 4, 1}, {1, 4, 4, 1}};
    ExecuteMaxPoolGradExtraCase(x1Shape, x2Shape, gradShape, yShape, {1, 2, 2, 1}, {1, 2, 2, 2}, "VALID", "NHWC",
                                ge::DT_FLOAT16, ge::GRAPH_FAILED);
}
