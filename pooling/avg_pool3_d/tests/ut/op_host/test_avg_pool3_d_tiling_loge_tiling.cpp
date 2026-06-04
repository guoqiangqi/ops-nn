/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <fstream>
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
#include "../../../op_host/avg_pool_cube_tiling.h"

using namespace std;
using namespace ge;

static void ExecuteAvgPool3DTilingVecFailure(
    const gert::StorageShape& x_shape,
    const gert::StorageShape& y_shape,
    ge::DataType dtype,
    ge::Format x_format,
    ge::Format y_format,
    const std::vector<int64_t>& ksize,
    const std::vector<int64_t>& strides,
    const std::vector<int64_t>& pads,
    bool ceil_mode,
    bool count_include_pad,
    int64_t divisor_override,
    const std::string& data_format,
    ge::graphStatus expect_result)
{
    string op_type("AvgPool3D");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 40}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::avgPool3DTilingCompileInfo::AvgPool3DCubeCompileInfo compile_info;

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
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto tiling_data = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(tiling_data, nullptr);

    auto holder =
        gert::TilingContextFaker()
            .SetOpType("AvgPool3D")
            .NodeIoNum(1, 1)
            .IrInstanceNum({1})
            .InputShapes({const_cast<gert::StorageShape*>(&x_shape)})
            .OutputShapes({const_cast<gert::StorageShape*>(&y_shape)})
            .CompileInfo(&compile_info)
            .PlatformInfo(reinterpret_cast<char*>(&platform_info))
            .NodeInputTd(0, dtype, x_format, x_format)
            .NodeOutputTd(0, dtype, y_format, y_format)
            .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(ksize)},
                        {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
                        {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
                        {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(ceil_mode)},
                        {"count_include_pad", Ops::NN::AnyValue::CreateFrom<bool>(count_include_pad)},
                        {"divisor_override", Ops::NN::AnyValue::CreateFrom<int64_t>(divisor_override)},
                        {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(data_format)}})
            .TilingData(tiling_data.get())
            .Workspace(ws_size)
            .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), expect_result);
}

TEST(AvgPool3DTilingLoge, fail_x_dim_not_5_op_loge_invalid_shapedim)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3}, {1, 64, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 1, 1}, {1, 64, 1, 1}};
    ExecuteAvgPool3DTilingVecFailure(x_shape, y_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW,
        {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {0, 0, 0, 0, 0, 0}, false, true, 0, "NCDHW", ge::GRAPH_FAILED);
}

TEST(AvgPool3DTilingLoge, fail_x_dim_3d_op_loge_invalid_shapedim)
{
    gert::StorageShape x_shape = {{1, 64, 3}, {1, 64, 3}};
    gert::StorageShape y_shape = {{1, 64, 1}, {1, 64, 1}};
    ExecuteAvgPool3DTilingVecFailure(x_shape, y_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW,
        {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, false, true, 0, "NCDHW", ge::GRAPH_FAILED);
}

TEST(AvgPool3DTilingLoge, fail_int32_dtype_op_loge_invalid_dtype)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3, 3}, {1, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 2, 2, 2}, {1, 64, 2, 2, 2}};
    ExecuteAvgPool3DTilingVecFailure(x_shape, y_shape, ge::DT_INT32, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW,
        {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {0, 0, 0, 0, 0, 0}, false, true, 0, "NCDHW", ge::GRAPH_FAILED);
}

TEST(AvgPool3DTilingLoge, fail_y_dim_not_5_op_loge_invalid_shapedim)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3, 3}, {1, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 1, 1}, {1, 64, 1, 1}};
    ExecuteAvgPool3DTilingVecFailure(x_shape, y_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW,
        {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {0, 0, 0, 0, 0, 0}, false, true, 0, "NCDHW", ge::GRAPH_FAILED);
}

TEST(AvgPool3DTilingLoge, fail_ksize_len_2_op_loge_invalid_listsize)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3, 3}, {1, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 2, 2, 2}, {1, 64, 2, 2, 2}};
    ExecuteAvgPool3DTilingVecFailure(x_shape, y_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW,
        {2, 2}, {2, 2, 2, 2, 2}, {0, 0, 0, 0, 0, 0}, false, true, 0, "NCDHW", ge::GRAPH_FAILED);
}

TEST(AvgPool3DTilingLoge, fail_ksize_len_4_op_loge_invalid_listsize)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3, 3}, {1, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 2, 2, 2}, {1, 64, 2, 2, 2}};
    ExecuteAvgPool3DTilingVecFailure(x_shape, y_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW,
        {2, 2, 2, 2}, {2, 2, 2, 2, 2}, {0, 0, 0, 0, 0, 0}, false, true, 0, "NCDHW", ge::GRAPH_FAILED);
}

TEST(AvgPool3DTilingLoge, fail_strides_len_2_op_loge_invalid_listsize)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3, 3}, {1, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 2, 2, 2}, {1, 64, 2, 2, 2}};
    ExecuteAvgPool3DTilingVecFailure(x_shape, y_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW,
        {2, 2, 2, 2, 2}, {2, 2}, {0, 0, 0, 0, 0, 0}, false, true, 0, "NCDHW", ge::GRAPH_FAILED);
}

TEST(AvgPool3DTilingLoge, fail_strides_len_4_op_loge_invalid_listsize)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3, 3}, {1, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 2, 2, 2}, {1, 64, 2, 2, 2}};
    ExecuteAvgPool3DTilingVecFailure(x_shape, y_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW,
        {2, 2, 2, 2, 2}, {2, 2, 2, 2}, {0, 0, 0, 0, 0, 0}, false, true, 0, "NCDHW", ge::GRAPH_FAILED);
}

TEST(AvgPool3DTilingLoge, fail_pads_len_2_op_loge_invalid_listsize)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3, 3}, {1, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 2, 2, 2}, {1, 64, 2, 2, 2}};
    ExecuteAvgPool3DTilingVecFailure(x_shape, y_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW,
        {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {0, 0}, false, true, 0, "NCDHW", ge::GRAPH_FAILED);
}

TEST(AvgPool3DTilingLoge, fail_pads_len_4_op_loge_invalid_listsize)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3, 3}, {1, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 2, 2, 2}, {1, 64, 2, 2, 2}};
    ExecuteAvgPool3DTilingVecFailure(x_shape, y_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW,
        {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {0, 0, 0, 0}, false, true, 0, "NCDHW", ge::GRAPH_FAILED);
}

TEST(AvgPool3DTilingLoge, fail_data_format_invalid_op_loge_invalid_value)
{
    gert::StorageShape x_shape = {{1, 64, 3, 3, 3}, {1, 64, 3, 3, 3}};
    gert::StorageShape y_shape = {{1, 64, 2, 2, 2}, {1, 64, 2, 2, 2}};
    ExecuteAvgPool3DTilingVecFailure(x_shape, y_shape, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW,
        {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {0, 0, 0, 0, 0, 0}, false, true, 0, "INVALID_FORMAT", ge::GRAPH_FAILED);
}