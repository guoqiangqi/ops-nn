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
 * \file test_reverse_v2_tiling.cpp
 * \brief
 */

#include <iostream>
#include <vector>
#include <cstring>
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
#include "../../../op_host/arch35/reverse_v2_tiling_arch35.h"

using namespace std;
using namespace ge;
using namespace optiling;

template <typename T>
static string to_string(void* buf, size_t size) {
    std::string result;
    const T* data = reinterpret_cast<const T*>(buf);
    size_t len = size / sizeof(T);
    for (size_t i = 0; i < len; i++) {
        result += std::to_string(data[i]);
        result += " ";
    }
    return result;
}

template <typename T>
static void SetConstInput(
    size_t const_index, ge::DataType dtype, T* const_data, int64_t data_size,
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>>& const_tensors)
{
    std::unique_ptr<uint8_t[]> input_tensor_holder =
        std::make_unique<uint8_t[]>(sizeof(gert::Tensor) + sizeof(T) * data_size);
    auto input_tensor = reinterpret_cast<gert::Tensor*>(input_tensor_holder.get());
    gert::Tensor tensor(
        {{data_size}, {data_size}},
        {ge::FORMAT_ND, ge::FORMAT_ND, {}},
        gert::kFollowing,
        dtype,
        nullptr);
    memcpy_s(input_tensor, sizeof(gert::Tensor), &tensor, sizeof(gert::Tensor));
    auto tensor_data = reinterpret_cast<T*>(input_tensor + 1);
    for (int64_t i = 0; i < data_size; i++) {
        tensor_data[i] = const_data[i];
    }
    input_tensor->SetData(gert::TensorData{tensor_data});
    auto pair = std::make_pair(const_index, std::move(input_tensor_holder));
    const_tensors.push_back(std::move(pair));
}

class ReverseV2TilingUT : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ReverseV2Tiling SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "ReverseV2Tiling TearDown" << std::endl;
    }
};

struct ReverseV2Params {
    gert::StorageShape x_shape;
    gert::StorageShape axis_shape;
    gert::StorageShape out_shape;
    ge::DataType x_dtype;
    ge::DataType axis_dtype;
    std::vector<int64_t> axis_values;
};

static void ExecuteTestCase(const ReverseV2Params& params, uint64_t except_tiling_key,
    const std::string& expect_data, ge::graphStatus expected_status = ge::GRAPH_SUCCESS)
{
    dlog_setlevel(0, 0, 0);

    string compile_info_string = R"({
        "vars": {"max_elements": 122880, "max_elements_last_large_size": 512, "dtype_rate": 1, "topk_threshold": 128, "is_vconcat": 0},
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ReverseV2CompileInfo compile_info;

    std::string op_type("ReverseV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    if (params.axis_dtype == ge::DT_INT64) {
        SetConstInput<int64_t>(1, params.axis_dtype, const_cast<int64_t*>(params.axis_values.data()),
            params.axis_values.size(), const_tensors);
    } else {
        std::vector<int32_t> axis_values_i32(params.axis_values.begin(), params.axis_values.end());
        SetConstInput<int32_t>(1, params.axis_dtype, const_cast<int32_t*>(axis_values_i32.data()),
            axis_values_i32.size(), const_tensors);
    }

    gert::StorageShape x_shape = params.x_shape;
    gert::StorageShape axis_shape = params.axis_shape;
    gert::StorageShape out_shape = params.out_shape;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x_shape, &axis_shape})
                      .OutputShapes({&out_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params.x_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, params.axis_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params.x_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .ConstInput(const_tensors)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), expected_status);
    if (expected_status != ge::GRAPH_SUCCESS) {
        return;
    }
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_GT(tiling_key, 0);
    auto raw_tiling_data = tiling_context->GetRawTilingData();
    ASSERT_NE(raw_tiling_data, nullptr);
    ASSERT_GT(raw_tiling_data->GetDataSize(), 0);
}

// Test 1: reverse dim0, 3D shape, FLOAT, SIMD path -> tilingKey = 10001
TEST_F(ReverseV2TilingUT, float_3d_reverse_dim0_simd) {
    ReverseV2Params params;
    params.x_shape = {{3, 4, 128}, {3, 4, 128}};
    params.axis_shape = {{1}, {1}};
    params.out_shape = {{3, 4, 128}, {3, 4, 128}};
    params.x_dtype = ge::DT_FLOAT;
    params.axis_dtype = ge::DT_INT32;
    params.axis_values = {0};
    uint64_t except_tiling_key = 10001;
    std::string expect_data = "1 0 0 0 0 0 0 4 128 0 0 0 0 0 0 1536 4 0 0 4 0 0 768 0 0 0 0 1 1 1 0 0 ";
    ExecuteTestCase(params, except_tiling_key, expect_data);
}

// Test 2: reverse dim1, 4D shape, FLOAT16, SIMD path -> tilingKey = 10001
TEST_F(ReverseV2TilingUT, float16_4d_reverse_dim1_simd) {
    ReverseV2Params params;
    params.x_shape = {{2, 16, 32, 64}, {2, 16, 32, 64}};
    params.axis_shape = {{1}, {1}};
    params.out_shape = {{2, 16, 32, 64}, {2, 16, 32, 64}};
    params.x_dtype = ge::DT_FLOAT16;
    params.axis_dtype = ge::DT_INT32;
    params.axis_values = {1};
    uint64_t except_tiling_key = 10001;
    std::string expect_data = "1 0 64 0 0 0 0 2 16 32 64 0 0 0 0 65536 4 64 2 2 0 0 0 544 16 0 0 1 1 2 0 0 ";
    ExecuteTestCase(params, except_tiling_key, expect_data);
}

// Test 3: reverse multiple dims, 3D shape, INT32, SIMD path
TEST_F(ReverseV2TilingUT, int32_3d_reverse_dim0_dim1_simd) {
    ReverseV2Params params;
    params.x_shape = {{4, 8, 256}, {4, 8, 256}};
    params.axis_shape = {{2}, {2}};
    params.out_shape = {{4, 8, 256}, {4, 8, 256}};
    params.x_dtype = ge::DT_INT32;
    params.axis_dtype = ge::DT_INT32;
    params.axis_values = {0, 1};
    uint64_t except_tiling_key = 10001;
    std::string expect_data = "1 0 0 0 0 0 0 32 256 0 0 0 0 0 0 8192 2 256 1 32 0 0 0 68 16 0 2 1 1 1 0 0 ";
    ExecuteTestCase(params, except_tiling_key, expect_data);
}

// Test 4: TensorMove path (all reversed dims have size 1), FLOAT, single dim
TEST_F(ReverseV2TilingUT, tensor_move_path_float) {
    ReverseV2Params params;
    params.x_shape = {{3, 4, 5}, {3, 4, 5}};
    params.axis_shape = {{1}, {1}};
    params.out_shape = {{3, 4, 5}, {3, 4, 5}};
    params.x_dtype = ge::DT_FLOAT;
    params.axis_dtype = ge::DT_INT32;
    params.axis_values = {0};
    uint64_t except_tiling_key = 10001;
    std::string expect_data = "1 0 0 0 0 0 0 3 20 0 0 0 0 0 0 60 1 20 1 3 0 0 0 60 0 0 1 1 1 1 0 0 ";
    ExecuteTestCase(params, except_tiling_key, expect_data);
}

// Test 5: large 4D shape, FLOAT16, reverse dim3 (last dim), non-SIMD
TEST_F(ReverseV2TilingUT, float16_4d_reverse_last_dim_nonsimd) {
    ReverseV2Params params;
    params.x_shape = {{2, 16, 32, 127}, {2, 16, 32, 127}};
    params.axis_shape = {{1}, {1}};
    params.out_shape = {{2, 16, 32, 127}, {2, 16, 32, 127}};
    params.x_dtype = ge::DT_FLOAT16;
    params.axis_dtype = ge::DT_INT32;
    params.axis_values = {3};
    uint64_t except_tiling_key = 4000;
    std::string expect_data = "64 15 0 0 0 0 0 0 0 0 0 0 0 0 0 1030 0 16 0 0 16 0 0 31 16 0 0 0 0 1 1 0 ";
    ExecuteTestCase(params, except_tiling_key, expect_data);
}

// Test 6: BF16, 2D shape, reverse dim0
TEST_F(ReverseV2TilingUT, bf16_2d_reverse_dim0_simd) {
    ReverseV2Params params;
    params.x_shape = {{8, 256}, {8, 256}};
    params.axis_shape = {{1}, {1}};
    params.out_shape = {{8, 256}, {8, 256}};
    params.x_dtype = ge::DT_BF16;
    params.axis_dtype = ge::DT_INT32;
    params.axis_values = {0};
    uint64_t except_tiling_key = 10001;
    std::string expect_data = "1 0 0 0 0 0 0 8 256 0 0 0 0 0 0 2048 2 256 1 8 0 0 0 544 16 0 1 1 1 1 0 0 ";
    ExecuteTestCase(params, except_tiling_key, expect_data);
}

// Test 7: 1D shape, BF16, reverse dim0
TEST_F(ReverseV2TilingUT, bf16_1d_reverse_dim0) {
    ReverseV2Params params;
    params.x_shape = {{1024}, {1024}};
    params.axis_shape = {{1}, {1}};
    params.out_shape = {{1024}, {1024}};
    params.x_dtype = ge::DT_BF16;
    params.axis_dtype = ge::DT_INT32;
    params.axis_values = {0};
    uint64_t except_tiling_key = 2000;
    std::string expect_data = "1024 1024 29 0 0 0 0 0 0 0 0 0 0 0 0 2048 29 2 0 0 2 0 0 36 17 0 0 0 0 1 1 0 ";
    ExecuteTestCase(params, except_tiling_key, expect_data);
}

// Test 8: duplicated axis
TEST_F(ReverseV2TilingUT, failed_duplicated_axis) {
    ReverseV2Params params;
    params.x_shape = {{3, 4, 5}, {3, 4, 5}};
    params.axis_shape = {{2}, {2}};
    params.out_shape = {{3, 4, 5}, {3, 4, 5}};
    params.x_dtype = ge::DT_FLOAT;
    params.axis_dtype = ge::DT_INT32;
    params.axis_values = {0, 0};
    uint64_t except_tiling_key = 0;
    std::string expect_data = "";
    ExecuteTestCase(params, except_tiling_key, expect_data, ge::GRAPH_FAILED);
}
