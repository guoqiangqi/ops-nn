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
 * \file test_sorted_sparse_segment_mean_grad_tiling.cpp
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
#include "../../../op_host/arch35/sorted_sparse_segment_mean_grad_tiling_base.h"

using namespace std;
using namespace ge;

class SortedSparseSegmentMeanGradTiling : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "SortedSparseSegmentMeanGradTiling SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "SortedSparseSegmentMeanGradTiling TearDown" << std::endl;
    }
};

template <typename T>
void SetConstInput(size_t const_index, ge::DataType dtype, T* const_data, int64_t data_size,
                   std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>>& const_tensors)
{
    std::unique_ptr<uint8_t[]> input_tensor_holder =
        std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(T) * data_size]);
    auto input_tensor = reinterpret_cast<gert::Tensor*>(input_tensor_holder.get());
    gert::Tensor tensor(
        {{data_size}, {data_size}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kFollowing, dtype, nullptr);
    std::memcpy(input_tensor, &tensor, sizeof(gert::Tensor));
    auto tensor_data = reinterpret_cast<T*>(input_tensor + 1);
    for (int64_t i = 0; i < data_size; i++) {
        tensor_data[i] = const_data[i];
    }
    input_tensor->SetData(gert::TensorData{tensor_data});
    auto pair = std::make_pair(const_index, std::move(input_tensor_holder));
    const_tensors.push_back(std::move(pair));
}

struct SortedSparseSegmentMeanGradParam {
    ge::DataType x_dtype;
    ge::DataType sorted_indices_dtype;
    ge::DataType pre_location_indices_dtype;
    ge::DataType segment_ids_dtype;
    ge::DataType y_dtype;
    gert::StorageShape x_shape;
    gert::StorageShape sorted_indices_shape;
    gert::StorageShape pre_location_indices_shape;
    gert::StorageShape segment_ids_shape;
    gert::StorageShape y_shape;
    int32_t output_dim0_value;
};

static void ExecuteTestCase(const SortedSparseSegmentMeanGradParam& param, ge::graphStatus status = ge::GRAPH_SUCCESS)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::SortedSparseSegmentMeanGradCompileInfo compile_info;
    compile_info.coreNum = 64;
    compile_info.ubSize = 253952;

    std::string op_type("SortedSparseSegmentMeanGrad");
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "version", soc_version_infos);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param_data = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param_data, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::StorageShape x_shape = param.x_shape;
    gert::StorageShape sorted_indices_shape = param.sorted_indices_shape;
    gert::StorageShape pre_location_indices_shape = param.pre_location_indices_shape;
    gert::StorageShape segment_ids_shape = param.segment_ids_shape;
    gert::StorageShape y_shape = param.y_shape;

    gert::StorageShape output_dim0_shape = {{1}, {1}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    int32_t output_dim0_data[1] = {param.output_dim0_value};
    SetConstInput(4, ge::DT_INT32, output_dim0_data, 1, const_tensors);

    auto holder =
        gert::TilingContextFaker()
            .SetOpType(op_type)
            .NodeIoNum(5, 1)
            .IrInstanceNum({1, 1, 1, 1, 1})
            .InputShapes({&x_shape, &sorted_indices_shape, &pre_location_indices_shape,
                          &segment_ids_shape, &output_dim0_shape})
            .OutputShapes({&y_shape})
            .CompileInfo(&compile_info)
            .PlatformInfo(reinterpret_cast<char*>(&platform_info))
            .NodeInputTd(0, param.x_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(1, param.sorted_indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(2, param.pre_location_indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(3, param.segment_ids_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(4, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(0, param.y_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .ConstInput(const_tensors)
            .TilingData(param_data.get())
            .Workspace(ws_size)
            .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), status);
    if (status == ge::GRAPH_FAILED) {
        return;
    }
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_GT(tiling_key, 0u);
}

// FLOAT x, INT32 indices/ids
TEST_F(SortedSparseSegmentMeanGradTiling, tiling_float_int32_small)
{
    SortedSparseSegmentMeanGradParam param;
    param.x_dtype = ge::DT_FLOAT;
    param.y_dtype = ge::DT_FLOAT;
    param.sorted_indices_dtype = ge::DT_INT32;
    param.pre_location_indices_dtype = ge::DT_INT32;
    param.segment_ids_dtype = ge::DT_INT32;
    param.x_shape = {{8, 64}, {8, 64}};
    param.sorted_indices_shape = {{8}, {8}};
    param.pre_location_indices_shape = {{8}, {8}};
    param.segment_ids_shape = {{8}, {8}};
    param.y_shape = {{4, 64}, {4, 64}};
    param.output_dim0_value = 4;
    ExecuteTestCase(param);
}

// FLOAT16 x, INT32 indices/ids
TEST_F(SortedSparseSegmentMeanGradTiling, tiling_float16_int32)
{
    SortedSparseSegmentMeanGradParam param;
    param.x_dtype = ge::DT_FLOAT16;
    param.y_dtype = ge::DT_FLOAT16;
    param.sorted_indices_dtype = ge::DT_INT32;
    param.pre_location_indices_dtype = ge::DT_INT32;
    param.segment_ids_dtype = ge::DT_INT32;
    param.x_shape = {{8, 64}, {8, 64}};
    param.sorted_indices_shape = {{8}, {8}};
    param.pre_location_indices_shape = {{8}, {8}};
    param.segment_ids_shape = {{8}, {8}};
    param.y_shape = {{4, 64}, {4, 64}};
    param.output_dim0_value = 4;
    ExecuteTestCase(param);
}

// Large inner size
TEST_F(SortedSparseSegmentMeanGradTiling, tiling_float_large_inner)
{
    SortedSparseSegmentMeanGradParam param;
    param.x_dtype = ge::DT_FLOAT;
    param.y_dtype = ge::DT_FLOAT;
    param.sorted_indices_dtype = ge::DT_INT32;
    param.pre_location_indices_dtype = ge::DT_INT32;
    param.segment_ids_dtype = ge::DT_INT32;
    param.x_shape = {{16, 512}, {16, 512}};
    param.sorted_indices_shape = {{16}, {16}};
    param.pre_location_indices_shape = {{16}, {16}};
    param.segment_ids_shape = {{16}, {16}};
    param.y_shape = {{8, 512}, {8, 512}};
    param.output_dim0_value = 8;
    ExecuteTestCase(param);
}

// Error case: unsupported x dtype (DT_DOUBLE)
TEST_F(SortedSparseSegmentMeanGradTiling, tiling_invalid_x_dtype)
{
    SortedSparseSegmentMeanGradParam param;
    param.x_dtype = ge::DT_DOUBLE;
    param.y_dtype = ge::DT_DOUBLE;
    param.sorted_indices_dtype = ge::DT_INT32;
    param.pre_location_indices_dtype = ge::DT_INT32;
    param.segment_ids_dtype = ge::DT_INT32;
    param.x_shape = {{8, 64}, {8, 64}};
    param.sorted_indices_shape = {{8}, {8}};
    param.pre_location_indices_shape = {{8}, {8}};
    param.segment_ids_shape = {{8}, {8}};
    param.y_shape = {{4, 64}, {4, 64}};
    param.output_dim0_value = 4;
    ExecuteTestCase(param, ge::GRAPH_FAILED);
}
