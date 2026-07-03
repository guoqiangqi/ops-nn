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
 * \file test_avg_pool_v2_tiling.cpp
 * \brief
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "../../../op_host/arch35/avg_pool_v2_common_tiling.h"

using namespace std;
using namespace ge;
using namespace optiling;

class AvgPoolV2Tiling : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "AvgPoolV2Tiling SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "AvgPoolV2Tiling TearDown" << std::endl;
    }
};

struct AvgPoolV2TestParam {
    gert::StorageShape input_shape;
    gert::StorageShape output_shape;
    ge::DataType dtype;
    vector<int64_t> ksize;
    vector<int64_t> strides;
    string padding_mode;
    string data_format;
    ge::graphStatus expected_status;
};

static void ExecuteTestCase(const AvgPoolV2TestParam& param)
{
    string compile_info_str = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 48}
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_str.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::AvgPoolV2Common compile_info;

    string op_type("AvgPoolV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(compile_info_str.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param_data = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param_data, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::StorageShape in_shape = param.input_shape;
    gert::StorageShape out_shape = param.output_shape;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&in_shape})
                      .OutputShapes({&out_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, param.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, param.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(param.ksize)},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(param.strides)},
                                  {"padding_mode", Ops::NN::AnyValue::CreateFrom<string>(param.padding_mode)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<string>(param.data_format)}})
                      .TilingData(param_data.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), param.expected_status);
    if (param.expected_status == ge::GRAPH_SUCCESS) {
        auto tiling_key = tiling_context->GetTilingKey();
        ASSERT_GT(tiling_key, 0);
    }
}

TEST_F(AvgPoolV2Tiling, test_tiling_nchw_fp16_calculated)
{
    AvgPoolV2TestParam param;
    param.input_shape = {{1, 224, 224, 3}, {1, 224, 224, 3}};
    param.output_shape = {{1, 112, 112, 3}, {1, 112, 112, 3}};
    param.dtype = ge::DT_FLOAT16;
    param.ksize = {1, 2, 2, 1};
    param.strides = {1, 2, 2, 1};
    param.padding_mode = "VALID";
    param.data_format = "NHWC";
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

TEST_F(AvgPoolV2Tiling, test_tiling_nchw_fp32_valid)
{
    AvgPoolV2TestParam param;
    param.input_shape = {{1, 32, 32, 3}, {1, 32, 32, 3}};
    param.output_shape = {{1, 15, 15, 3}, {1, 15, 15, 3}};
    param.dtype = ge::DT_FLOAT;
    param.ksize = {1, 3, 3, 1};
    param.strides = {1, 2, 2, 1};
    param.padding_mode = "VALID";
    param.data_format = "NHWC";
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

TEST_F(AvgPoolV2Tiling, test_tiling_nchw_bf16_same)
{
    AvgPoolV2TestParam param;
    param.input_shape = {{1, 56, 56, 64}, {1, 56, 56, 64}};
    param.output_shape = {{1, 28, 28, 64}, {1, 28, 28, 64}};
    param.dtype = ge::DT_BF16;
    param.ksize = {1, 2, 2, 1};
    param.strides = {1, 2, 2, 1};
    param.padding_mode = "SAME";
    param.data_format = "NHWC";
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

TEST_F(AvgPoolV2Tiling, test_tiling_nhwc_fp16_valid)
{
    AvgPoolV2TestParam param;
    param.input_shape = {{1, 16, 16, 3}, {1, 16, 16, 3}};
    param.output_shape = {{1, 7, 7, 3}, {1, 7, 7, 3}};
    param.dtype = ge::DT_FLOAT16;
    param.ksize = {1, 3, 3, 1};
    param.strides = {1, 2, 2, 1};
    param.padding_mode = "VALID";
    param.data_format = "NHWC";
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

TEST_F(AvgPoolV2Tiling, test_tiling_small_shape)
{
    AvgPoolV2TestParam param;
    param.input_shape = {{1, 4, 4, 3}, {1, 4, 4, 3}};
    param.output_shape = {{1, 2, 2, 3}, {1, 2, 2, 3}};
    param.dtype = ge::DT_FLOAT16;
    param.ksize = {1, 2, 2, 1};
    param.strides = {1, 2, 2, 1};
    param.padding_mode = "VALID";
    param.data_format = "NHWC";
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

TEST_F(AvgPoolV2Tiling, test_tiling_large_batch)
{
    AvgPoolV2TestParam param;
    param.input_shape = {{32, 28, 28, 64}, {32, 28, 28, 64}};
    param.output_shape = {{32, 14, 14, 64}, {32, 14, 14, 64}};
    param.dtype = ge::DT_FLOAT;
    param.ksize = {1, 2, 2, 1};
    param.strides = {1, 2, 2, 1};
    param.padding_mode = "SAME";
    param.data_format = "NHWC";
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

TEST_F(AvgPoolV2Tiling, test_tiling_stride_1_dim)
{
    AvgPoolV2TestParam param;
    param.input_shape = {{1, 8, 8, 3}, {1, 8, 8, 3}};
    param.output_shape = {{1, 4, 4, 3}, {1, 4, 4, 3}};
    param.dtype = ge::DT_FLOAT16;
    param.ksize = {1, 2, 2, 1};
    param.strides = {1, 2, 2, 1};
    param.padding_mode = "VALID";
    param.data_format = "NHWC";
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

TEST_F(AvgPoolV2Tiling, test_tiling_uneven_kernel_stride)
{
    AvgPoolV2TestParam param;
    param.input_shape = {{1, 10, 10, 3}, {1, 10, 10, 3}};
    param.output_shape = {{1, 4, 4, 3}, {1, 4, 4, 3}};
    param.dtype = ge::DT_FLOAT;
    param.ksize = {1, 3, 3, 1};
    param.strides = {1, 2, 2, 1};
    param.padding_mode = "VALID";
    param.data_format = "NHWC";
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

TEST_F(AvgPoolV2Tiling, test_tiling_nhwc_same)
{
    AvgPoolV2TestParam param;
    param.input_shape = {{2, 32, 32, 8}, {2, 32, 32, 8}};
    param.output_shape = {{2, 16, 16, 8}, {2, 16, 16, 8}};
    param.dtype = ge::DT_BF16;
    param.ksize = {1, 2, 2, 1};
    param.strides = {1, 2, 2, 1};
    param.padding_mode = "SAME";
    param.data_format = "NHWC";
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

TEST_F(AvgPoolV2Tiling, test_tiling_error_invalid_dtype)
{
    AvgPoolV2TestParam param;
    param.input_shape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    param.output_shape = {{1, 3, 4, 4}, {1, 3, 4, 4}};
    param.dtype = ge::DT_INT32;
    param.ksize = {1, 2, 2, 1};
    param.strides = {1, 2, 2, 1};
    param.padding_mode = "CALCULATED";
    param.data_format = "NCHW";
    param.expected_status = ge::GRAPH_FAILED;
    ExecuteTestCase(param);
}

TEST_F(AvgPoolV2Tiling, test_tiling_error_shape_mismatch)
{
    AvgPoolV2TestParam param;
    param.input_shape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    param.output_shape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    param.dtype = ge::DT_FLOAT16;
    param.ksize = {1, 2, 2, 1};
    param.strides = {1, 2, 2, 1};
    param.padding_mode = "CALCULATED";
    param.data_format = "NCHW";
    param.expected_status = ge::GRAPH_FAILED;
    ExecuteTestCase(param);
}
