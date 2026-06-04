/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "pooling/adaptive_pool3d_common/op_host/arch35/adaptive_pool3d_tiling.h"

using namespace std;
using namespace ge;

namespace optiling {
struct AdaptiveMaxPool3dCompileInfoLoge {
    uint64_t coreNum = 0;
    uint64_t ubSizePlatForm = 0;
};
} // namespace optiling

static void ExecuteAdaptiveMaxPool3dTilingFailure(
    const gert::StorageShape& x_shape, const gert::StorageShape& y_shape, const std::vector<int64_t>& output_size,
    ge::DataType data_type, ge::Format format, ge::DataType indices_dtype, ge::graphStatus expect_result)
{
    string op_type("AdaptiveMaxPool3d");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 64, "socVersion": "Ascend950"}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version_infos);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::AdaptiveMaxPool3dCompileInfoLoge compile_info;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "version", soc_version_infos);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto tiling_data = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(tiling_data, nullptr);

    gert::StorageShape indices_shape = {y_shape};

    auto holder =
        gert::TilingContextFaker()
            .SetOpType("AdaptiveMaxPool3d")
            .NodeIoNum(1, 2)
            .IrInstanceNum({1})
            .InputShapes({const_cast<gert::StorageShape*>(&x_shape)})
            .OutputShapes({const_cast<gert::StorageShape*>(&y_shape), &indices_shape})
            .CompileInfo(&compile_info)
            .PlatformInfo(reinterpret_cast<char*>(&platform_info))
            .NodeInputTd(0, data_type, format, format)
            .NodeOutputTd(0, data_type, format, format)
            .NodeOutputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeAttrs(
                {{"output_size", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(output_size)},
                 {"indices_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(indices_dtype == ge::DT_INT64 ? 9 : 3)}})
            .TilingData(tiling_data.get())
            .Workspace(ws_size)
            .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

    EXPECT_EQ(tiling_func(tiling_context), expect_result);
}

TEST(AdaptiveMaxPool3dTilingLoge, fail_int32_dtype_op_loge_invalid_dtype)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3, 3}, {1, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 1, 1, 1}, {1, 64, 1, 1, 1}};
    ExecuteAdaptiveMaxPool3dTilingFailure(
        x_shape, y_shape, {1, 1, 1}, ge::DT_INT32, ge::FORMAT_NCDHW, ge::DT_INT32, ge::GRAPH_FAILED);
}

TEST(AdaptiveMaxPool3dTilingLoge, fail_int8_dtype_op_loge_invalid_dtype)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3, 3}, {1, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 1, 1, 1}, {1, 64, 1, 1, 1}};
    ExecuteAdaptiveMaxPool3dTilingFailure(
        x_shape, y_shape, {1, 1, 1}, ge::DT_INT8, ge::FORMAT_NCDHW, ge::DT_INT32, ge::GRAPH_FAILED);
}

TEST(AdaptiveMaxPool3dTilingLoge, fail_x_dim_2d_op_loge_invalid_shapedim)
{
    gert::StorageShape x_shape = {{1, 2}, {1, 2}};
    gert::StorageShape y_shape = {{1, 1}, {1, 1}};
    ExecuteAdaptiveMaxPool3dTilingFailure(
        x_shape, y_shape, {1, 1, 1}, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::DT_INT32, ge::GRAPH_FAILED);
}

TEST(AdaptiveMaxPool3dTilingLoge, fail_x_dim_3d_op_loge_invalid_shapedim)
{
    gert::StorageShape x_shape = {{1, 64, 3}, {1, 64, 3}};
    gert::StorageShape y_shape = {{1, 64, 1}, {1, 64, 1}};
    ExecuteAdaptiveMaxPool3dTilingFailure(
        x_shape, y_shape, {1, 1, 1}, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::DT_INT32, ge::GRAPH_FAILED);
}

TEST(AdaptiveMaxPool3dTilingLoge, fail_x_empty_tensor_op_loge_invalid_shape)
{
    gert::StorageShape x_shape = {{0, 64, 3, 3, 3}, {0, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{0, 64, 1, 1, 1}, {0, 64, 1, 1, 1}};
    ExecuteAdaptiveMaxPool3dTilingFailure(
        x_shape, y_shape, {1, 1, 1}, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::DT_INT32, ge::GRAPH_FAILED);
}

TEST(AdaptiveMaxPool3dTilingLoge, fail_x_dim_zero_c_op_loge_invalid_shape)
{
    gert::StorageShape x_shape = {{1, 0, 3, 3, 3}, {1, 0, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 0, 1, 1, 1}, {1, 0, 1, 1, 1}};
    ExecuteAdaptiveMaxPool3dTilingFailure(
        x_shape, y_shape, {1, 1, 1}, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::DT_INT32, ge::GRAPH_FAILED);
}

TEST(AdaptiveMaxPool3dTilingLoge, fail_dhw_exceed_int32max_op_loge_invalid_value)
{
    gert::StorageShape x_shape = {{1, 1, 2048, 2048, 2048}, {1, 1, 2048, 2048, 2048}};
    gert::StorageShape y_shape = {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}};
    ExecuteAdaptiveMaxPool3dTilingFailure(
        x_shape, y_shape, {1, 1, 1}, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::DT_INT32, ge::GRAPH_FAILED);
}

TEST(AdaptiveMaxPool3dTilingLoge, fail_output_size_len_2_op_loge_invalid_listsize)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3, 3}, {1, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 1, 1, 1}, {1, 64, 1, 1, 1}};
    ExecuteAdaptiveMaxPool3dTilingFailure(
        x_shape, y_shape, {1, 1}, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::DT_INT32, ge::GRAPH_FAILED);
}

TEST(AdaptiveMaxPool3dTilingLoge, fail_output_size_len_4_op_loge_invalid_listsize)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3, 3}, {1, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 1, 1, 1}, {1, 64, 1, 1, 1}};
    ExecuteAdaptiveMaxPool3dTilingFailure(
        x_shape, y_shape, {1, 1, 1, 1}, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::DT_INT32, ge::GRAPH_FAILED);
}

TEST(AdaptiveMaxPool3dTilingLoge, fail_output_size_le_zero_op_loge_invalid_values)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3, 3}, {1, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 0, 1, 1}, {1, 64, 0, 1, 1}};
    ExecuteAdaptiveMaxPool3dTilingFailure(
        x_shape, y_shape, {0, 1, 1}, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::DT_INT32, ge::GRAPH_FAILED);
}

TEST(AdaptiveMaxPool3dTilingLoge, fail_output_size_negative_op_loge_invalid_values)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3, 3}, {1, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 1, 1, 1}, {1, 64, 1, 1, 1}};
    ExecuteAdaptiveMaxPool3dTilingFailure(
        x_shape, y_shape, {-1, 1, 1}, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::DT_INT32, ge::GRAPH_FAILED);
}

TEST(AdaptiveMaxPool3dTilingLoge, fail_indices_float_dtype_op_loge_invalid_dtype)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3, 3}, {1, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 1, 1, 1}, {1, 64, 1, 1, 1}};
    ExecuteAdaptiveMaxPool3dTilingFailure(
        x_shape, y_shape, {1, 1, 1}, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::DT_FLOAT, ge::GRAPH_FAILED);
}

TEST(AdaptiveMaxPool3dTilingLoge, fail_indices_double_dtype_op_loge_invalid_dtype)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3, 3}, {1, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 1, 1, 1}, {1, 64, 1, 1, 1}};
    ExecuteAdaptiveMaxPool3dTilingFailure(
        x_shape, y_shape, {1, 1, 1}, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::DT_DOUBLE, ge::GRAPH_FAILED);
}

TEST(AdaptiveMaxPool3dTilingLoge, fail_dhw_exceed_int32max_indices_int32_op_loge_invalid_dtype_with_reason)
{
    gert::StorageShape x_shape = {{1, 1, 2048, 2048, 2048}, {1, 1, 2048, 2048, 2048}};
    gert::StorageShape y_shape = {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}};
    ExecuteAdaptiveMaxPool3dTilingFailure(
        x_shape, y_shape, {1, 1, 1}, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::DT_INT32, ge::GRAPH_FAILED);
}
