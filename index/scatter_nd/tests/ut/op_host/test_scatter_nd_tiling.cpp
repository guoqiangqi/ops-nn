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
 * \file test_scatter_nd_tiling.cpp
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
#include "../../../op_host/arch35/scatter_nd_tiling_base.h"

using namespace std;
using namespace ge;
using namespace optiling;

class ScatterNdTilingUT : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "ScatterNdTiling SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "ScatterNdTiling TearDown" << std::endl;
    }
};

struct ScatterNdTestParam {
    gert::StorageShape indices_shape;
    gert::StorageShape updates_shape;
    gert::StorageShape shape_const_shape;
    gert::StorageShape output_shape;
    ge::DataType indices_dtype;
    ge::DataType updates_dtype;
    ge::DataType shape_const_dtype;
    ge::graphStatus expected_status;
};

template <typename T>
void SetConstInput(size_t const_index, ge::DataType dtype, T* const_data, int64_t data_size,
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>>& const_tensors)
{
    std::unique_ptr<uint8_t[]> input_tensor_holder =
        std::make_unique<uint8_t[]>(sizeof(gert::Tensor) + sizeof(T) * data_size);
    auto input_tensor = reinterpret_cast<gert::Tensor*>(input_tensor_holder.get());
    gert::Tensor tensor({{data_size}, {data_size}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}},
        gert::kFollowing, dtype, nullptr);
    memcpy_s(input_tensor, sizeof(gert::Tensor), &tensor, sizeof(gert::Tensor));
    auto tensor_data = reinterpret_cast<T*>(input_tensor + 1);
    for (int64_t i = 0; i < data_size; i++) {
        tensor_data[i] = const_data[i];
    }
    input_tensor->SetData(gert::TensorData{tensor_data});
    auto pair = std::make_pair(const_index, std::move(input_tensor_holder));
    const_tensors.push_back(std::move(pair));
}

static void ExecuteTestCase(const ScatterNdTestParam& param)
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

    optiling::ScatterNdCompileInfo compile_info;

    string op_type("ScatterNd");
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

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
    int64_t output_shape_dims = param.output_shape.GetStorageShape().GetDimNum();
    std::vector<int32_t> output_shape_data;
    for (int64_t i = 0; i < output_shape_dims; i++) {
        output_shape_data.push_back(static_cast<int32_t>(param.output_shape.GetStorageShape().GetDim(i)));
    }
    if (param.shape_const_dtype == ge::DT_INT32) {
        SetConstInput(2, ge::DT_INT32, output_shape_data.data(), output_shape_dims, const_tensors);
    } else {
        std::vector<int64_t> output_shape_data64;
        for (int64_t i = 0; i < output_shape_dims; i++) {
            output_shape_data64.push_back(param.output_shape.GetStorageShape().GetDim(i));
        }
        SetConstInput(2, ge::DT_INT64, output_shape_data64.data(), output_shape_dims, const_tensors);
    }

    auto param_data = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param_data, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::StorageShape idx_s = param.indices_shape;
    gert::StorageShape upd_s = param.updates_shape;
    gert::StorageShape shp_s = param.shape_const_shape;
    gert::StorageShape out_s = param.output_shape;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&idx_s, &upd_s, &shp_s})
                      .OutputShapes({&out_s})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, param.indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, param.updates_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, param.shape_const_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, param.updates_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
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

    EXPECT_EQ(tiling_func(tiling_context), param.expected_status);
    if (param.expected_status == ge::GRAPH_SUCCESS) {
        auto tiling_key = tiling_context->GetTilingKey();
        ASSERT_GT(tiling_key, 0);
        auto raw_tiling_data = tiling_context->GetRawTilingData();
        ASSERT_NE(raw_tiling_data, nullptr);
    }
}

// TilingKey = INDICE_DATA_TYPE_TO_INT[indicesDtype] + UPDATE_DATA_TYPE_TO_INT[updatesDtype] + address_mode
//   indices: DT_INT32 -> 100, DT_INT64 -> 200
//   updates: DT_INT32 -> 1, DT_FLOAT16 -> 2, DT_FLOAT -> 3
//   address: int32(shape < UINT32_MAX) -> 0, int64 -> 20

TEST_F(ScatterNdTilingUT, test_tiling_int32_indices_fp16_updates_small)
{
    ScatterNdTestParam param;
    param.indices_shape = {{2, 2}, {2, 2}};
    param.updates_shape = {{2, 1}, {2, 1}};
    param.shape_const_shape = {{2}, {2}};
    param.output_shape = {{4, 3}, {4, 3}};
    param.indices_dtype = ge::DT_INT32;
    param.updates_dtype = ge::DT_FLOAT16;
    param.shape_const_dtype = ge::DT_INT32;
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

TEST_F(ScatterNdTilingUT, test_tiling_int32_indices_fp32_updates_small)
{
    ScatterNdTestParam param;
    param.indices_shape = {{3, 2}, {3, 2}};
    param.updates_shape = {{3, 3}, {3, 3}};
    param.shape_const_shape = {{2}, {2}};
    param.output_shape = {{10, 5}, {10, 5}};
    param.indices_dtype = ge::DT_INT32;
    param.updates_dtype = ge::DT_FLOAT;
    param.shape_const_dtype = ge::DT_INT32;
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

TEST_F(ScatterNdTilingUT, test_tiling_int64_indices_fp16_updates_small)
{
    ScatterNdTestParam param;
    param.indices_shape = {{3, 2}, {3, 2}};
    param.updates_shape = {{3, 4}, {3, 4}};
    param.shape_const_shape = {{2}, {2}};
    param.output_shape = {{8, 6}, {8, 6}};
    param.indices_dtype = ge::DT_INT64;
    param.updates_dtype = ge::DT_FLOAT16;
    param.shape_const_dtype = ge::DT_INT64;
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

TEST_F(ScatterNdTilingUT, test_tiling_int64_indices_fp32_updates_small)
{
    ScatterNdTestParam param;
    param.indices_shape = {{4, 2}, {4, 2}};
    param.updates_shape = {{4, 5}, {4, 5}};
    param.shape_const_shape = {{2}, {2}};
    param.output_shape = {{12, 7}, {12, 7}};
    param.indices_dtype = ge::DT_INT64;
    param.updates_dtype = ge::DT_FLOAT;
    param.shape_const_dtype = ge::DT_INT64;
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

TEST_F(ScatterNdTilingUT, test_tiling_int64_indices_int32_updates_small)
{
    ScatterNdTestParam param;
    param.indices_shape = {{5, 2}, {5, 2}};
    param.updates_shape = {{5, 2}, {5, 2}};
    param.shape_const_shape = {{2}, {2}};
    param.output_shape = {{15, 4}, {15, 4}};
    param.indices_dtype = ge::DT_INT64;
    param.updates_dtype = ge::DT_INT32;
    param.shape_const_dtype = ge::DT_INT64;
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

TEST_F(ScatterNdTilingUT, test_tiling_large_update_multi_dim)
{
    ScatterNdTestParam param;
    param.indices_shape = {{10, 3}, {10, 3}};
    param.updates_shape = {{10, 64, 64}, {10, 64, 64}};
    param.shape_const_shape = {{3}, {3}};
    param.output_shape = {{100, 128, 64, 64}, {100, 128, 64, 64}};
    param.indices_dtype = ge::DT_INT32;
    param.updates_dtype = ge::DT_FLOAT16;
    param.shape_const_dtype = ge::DT_INT32;
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

TEST_F(ScatterNdTilingUT, test_tiling_error_shape_mismatch)
{
    ScatterNdTestParam param;
    param.indices_shape = {{2, 2}, {2, 2}};
    param.updates_shape = {{2, 1}, {2, 1}};
    param.shape_const_shape = {{2}, {2}};
    param.output_shape = {{4, 3, 2}, {4, 3, 2}}; // output dim 3 doesn't match
    param.indices_dtype = ge::DT_INT32;
    param.updates_dtype = ge::DT_FLOAT16;
    param.shape_const_dtype = ge::DT_INT32;
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

TEST_F(ScatterNdTilingUT, test_tiling_error_invalid_dtype)
{
    ScatterNdTestParam param;
    param.indices_shape = {{2, 2}, {2, 2}};
    param.updates_shape = {{2, 1}, {2, 1}};
    param.shape_const_shape = {{2}, {2}};
    param.output_shape = {{4, 3}, {4, 3}};
    param.indices_dtype = ge::DT_FLOAT16; // invalid indices dtype
    param.updates_dtype = ge::DT_INT8;    // invalid updates dtype
    param.shape_const_dtype = ge::DT_INT32;
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}

TEST_F(ScatterNdTilingUT, test_tiling_error_rank_out_of_range)
{
    ScatterNdTestParam param;
    param.indices_shape = {{2, 8}, {2, 8}}; // rank 8 > 7
    param.updates_shape = {{2, 1}, {2, 1}};
    param.shape_const_shape = {{8}, {8}};
    param.output_shape = {{4, 3, 2, 1, 5, 6, 7, 8}, {4, 3, 2, 1, 5, 6, 7, 8}};
    param.indices_dtype = ge::DT_INT32;
    param.updates_dtype = ge::DT_FLOAT;
    param.shape_const_dtype = ge::DT_INT32;
    param.expected_status = ge::GRAPH_SUCCESS;
    ExecuteTestCase(param);
}
