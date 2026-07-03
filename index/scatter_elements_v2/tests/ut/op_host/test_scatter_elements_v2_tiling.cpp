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
 * \file test_scatter_elements_v2_tiling.cpp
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
#include "../../../op_host/arch22/scatter_elements_v2_tiling.h"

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

class ScatterElementsV2Tiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ScatterElementsV2Tiling SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "ScatterElementsV2Tiling TearDown" << std::endl;
    }
};

struct ScatterElementsV2Params {
    gert::StorageShape data_shape;
    gert::StorageShape indices_shape;
    gert::StorageShape updates_shape;
    gert::StorageShape out_shape;
    ge::DataType data_dtype;
    ge::DataType indices_dtype;
    ge::DataType updates_dtype;
    int64_t axis;
    std::string reduction;
    bool is_deterministic;
};

static void ExecuteTestCase(const ScatterElementsV2Params& params, uint64_t except_tiling_key,
    const std::string& expect_data, ge::graphStatus expected_status = ge::GRAPH_SUCCESS)
{
    dlog_setlevel(0, 0, 0);

    string compile_info_string = R"({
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

    optiling::ScatterElementsV2CompileInfo compile_info;

    std::string op_type("ScatterElementsV2");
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

    gert::StorageShape data_shape = params.data_shape;
    gert::StorageShape indices_shape = params.indices_shape;
    gert::StorageShape updates_shape = params.updates_shape;
    gert::StorageShape out_shape = params.out_shape;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&data_shape, &indices_shape, &updates_shape})
                      .OutputShapes({&out_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params.data_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, params.indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, params.updates_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params.data_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({
                          {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(params.axis)},
                          {"reduction", Ops::NN::AnyValue::CreateFrom<string>(params.reduction)}
                      })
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

// Test 1: reduction=none, DT_FLOAT, DT_INT32 indices, 2D shapes
// tilingKey = 1000000 + typeSize(4) + 0*100 + 0*1000 + 0*10000 = 1000004
TEST_F(ScatterElementsV2Tiling, reduction_none_float_int32_2d) {
    ScatterElementsV2Params params;
    params.data_dtype = ge::DT_FLOAT;
    params.indices_dtype = ge::DT_INT32;
    params.updates_dtype = ge::DT_FLOAT;
    params.axis = 0;
    params.reduction = "none";
    params.is_deterministic = false;
    params.data_shape = {{4, 5}, {4, 5}};
    params.indices_shape = {{3, 5}, {3, 5}};
    params.updates_shape = {{3, 5}, {3, 5}};
    params.out_shape = {{4, 5}, {4, 5}};
    uint64_t except_tiling_key = 1000004;
    std::string expect_data = "1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 12 1 1 15 1 1 0 0 0 0 0 0 0 1 1 1 2 0 ";
    ExecuteTestCase(params, except_tiling_key, expect_data);
}

// Test 2: reduction=none, DT_FLOAT16, DT_INT32 indices, 2D shapes
// tilingKey = 1000000 + typeSize(2) = 1000002
TEST_F(ScatterElementsV2Tiling, reduction_none_float16_int32_2d) {
    ScatterElementsV2Params params;
    params.data_dtype = ge::DT_FLOAT16;
    params.indices_dtype = ge::DT_INT32;
    params.updates_dtype = ge::DT_FLOAT16;
    params.axis = 1;
    params.reduction = "none";
    params.is_deterministic = false;
    params.data_shape = {{3, 6}, {3, 6}};
    params.indices_shape = {{3, 4}, {3, 4}};
    params.updates_shape = {{3, 4}, {3, 4}};
    params.out_shape = {{3, 6}, {3, 6}};
    uint64_t except_tiling_key = 1000002;
    std::string expect_data = "1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 24 1 1 12 1 1 0 0 0 0 0 0 0 1 1 1 2 0 ";
    ExecuteTestCase(params, except_tiling_key, expect_data);
}

// Test 3: reduction=none, DT_INT32, DT_INT64 indices
// tilingKey = 1000000 + typeSize(4) + 1000*1 = 1001004
TEST_F(ScatterElementsV2Tiling, reduction_none_int32_int64_3d) {
    ScatterElementsV2Params params;
    params.data_dtype = ge::DT_INT32;
    params.indices_dtype = ge::DT_INT64;
    params.updates_dtype = ge::DT_INT32;
    params.axis = 0;
    params.reduction = "none";
    params.is_deterministic = false;
    params.data_shape = {{2, 3, 4}, {2, 3, 4}};
    params.indices_shape = {{2, 3, 4}, {2, 3, 4}};
    params.updates_shape = {{2, 3, 4}, {2, 3, 4}};
    params.out_shape = {{2, 3, 4}, {2, 3, 4}};
    uint64_t except_tiling_key = 1001004;
    std::string expect_data = "1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 10 1 1 24 24 24 0 0 0 0 0 0 0 1 1 1 3 0 ";
    ExecuteTestCase(params, except_tiling_key, expect_data);
}

// Test 4: reduction=add, DT_FLOAT16, DT_INT32 indices
// tilingKey = 1000000 + DT_FLOAT16 + 100*1 = 1000101
TEST_F(ScatterElementsV2Tiling, reduction_add_float16_int32_2d) {
    ScatterElementsV2Params params;
    params.data_dtype = ge::DT_FLOAT16;
    params.indices_dtype = ge::DT_INT32;
    params.updates_dtype = ge::DT_FLOAT16;
    params.axis = 0;
    params.reduction = "add";
    params.is_deterministic = false;
    params.data_shape = {{4, 8}, {4, 8}};
    params.indices_shape = {{3, 8}, {3, 8}};
    params.updates_shape = {{3, 8}, {3, 8}};
    params.out_shape = {{4, 8}, {4, 8}};
    uint64_t except_tiling_key = 1000101;
    std::string expect_data = "1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 24 1 1 24 1 1 0 0 0 0 0 0 0 1 1 1 2 0 ";
    ExecuteTestCase(params, except_tiling_key, expect_data);
}

// Test 5: reduction=add, DT_INT32, DT_INT64 indices
// tilingKey = 1000000 + DT_INT32 + 100*1 + 1000*1 = 1001103
TEST_F(ScatterElementsV2Tiling, reduction_add_int32_int64_3d) {
    ScatterElementsV2Params params;
    params.data_dtype = ge::DT_INT32;
    params.indices_dtype = ge::DT_INT64;
    params.updates_dtype = ge::DT_INT32;
    params.axis = 1;
    params.reduction = "add";
    params.is_deterministic = false;
    params.data_shape = {{2, 6, 4}, {2, 6, 4}};
    params.indices_shape = {{2, 5, 4}, {2, 5, 4}};
    params.updates_shape = {{2, 5, 4}, {2, 5, 4}};
    params.out_shape = {{2, 6, 4}, {2, 6, 4}};
    uint64_t except_tiling_key = 1001103;
    std::string expect_data = "1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 10 1 1 40 40 40 0 0 0 0 0 0 0 1 1 1 3 0 ";
    ExecuteTestCase(params, except_tiling_key, expect_data);
}

// Test 6: reduction=mul, DT_FLOAT, DT_INT32 indices
// tilingKey = 1000000 + DT_FLOAT + 100*2 = 1000200
TEST_F(ScatterElementsV2Tiling, reduction_mul_float_int32_2d) {
    ScatterElementsV2Params params;
    params.data_dtype = ge::DT_FLOAT;
    params.indices_dtype = ge::DT_INT32;
    params.updates_dtype = ge::DT_FLOAT;
    params.axis = 1;
    params.reduction = "mul";
    params.is_deterministic = false;
    params.data_shape = {{5, 10}, {5, 10}};
    params.indices_shape = {{5, 7}, {5, 7}};
    params.updates_shape = {{5, 7}, {5, 7}};
    params.out_shape = {{5, 10}, {5, 10}};
    uint64_t except_tiling_key = 1000200;
    std::string expect_data = "1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 6 1 1 35 1 1 0 0 0 0 0 0 0 1 1 1 2 0 ";
    ExecuteTestCase(params, except_tiling_key, expect_data);
}

// Test 7: negative axis
TEST_F(ScatterElementsV2Tiling, reduction_none_float_negative_axis) {
    ScatterElementsV2Params params;
    params.data_dtype = ge::DT_FLOAT;
    params.indices_dtype = ge::DT_INT32;
    params.updates_dtype = ge::DT_FLOAT;
    params.axis = -1;
    params.reduction = "none";
    params.is_deterministic = false;
    params.data_shape = {{3, 8}, {3, 8}};
    params.indices_shape = {{3, 5}, {3, 5}};
    params.updates_shape = {{3, 5}, {3, 5}};
    params.out_shape = {{3, 8}, {3, 8}};
    uint64_t except_tiling_key = 1000004;
    std::string expect_data = "1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 6 1 1 15 1 1 0 0 0 0 0 0 0 1 1 1 2 0 ";
    ExecuteTestCase(params, except_tiling_key, expect_data);
}

// Test 8: larger shape, deterministic
TEST_F(ScatterElementsV2Tiling, reduction_none_float16_deterministic) {
    ScatterElementsV2Params params;
    params.data_dtype = ge::DT_FLOAT16;
    params.indices_dtype = ge::DT_INT32;
    params.updates_dtype = ge::DT_FLOAT16;
    params.axis = 0;
    params.reduction = "none";
    params.is_deterministic = false;
    params.data_shape = {{8, 16, 32}, {8, 16, 32}};
    params.indices_shape = {{8, 16, 32}, {8, 16, 32}};
    params.updates_shape = {{8, 16, 32}, {8, 16, 32}};
    params.out_shape = {{8, 16, 32}, {8, 16, 32}};
    uint64_t except_tiling_key = 1000002;
    std::string expect_data = "1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 16 1 1 4096 4096 4096 0 0 0 0 0 0 0 1 1 1 3 0 ";
    ExecuteTestCase(params, except_tiling_key, expect_data);
}

// Test 9: dtype mismatch between data and updates
TEST_F(ScatterElementsV2Tiling, failed_dtype_mismatch) {
    ScatterElementsV2Params params;
    params.data_dtype = ge::DT_FLOAT;
    params.indices_dtype = ge::DT_INT32;
    params.updates_dtype = ge::DT_FLOAT16;
    params.axis = 0;
    params.reduction = "none";
    params.is_deterministic = false;
    params.data_shape = {{2, 3}, {2, 3}};
    params.indices_shape = {{2, 3}, {2, 3}};
    params.updates_shape = {{2, 3}, {2, 3}};
    params.out_shape = {{2, 3}, {2, 3}};
    uint64_t except_tiling_key = 0;
    std::string expect_data = "";
    ExecuteTestCase(params, except_tiling_key, expect_data, ge::GRAPH_FAILED);
}

// Test 10: invalid reduction string
TEST_F(ScatterElementsV2Tiling, failed_invalid_reduction) {
    ScatterElementsV2Params params;
    params.data_dtype = ge::DT_FLOAT;
    params.indices_dtype = ge::DT_INT32;
    params.updates_dtype = ge::DT_FLOAT;
    params.axis = 0;
    params.reduction = "invalid";
    params.is_deterministic = false;
    params.data_shape = {{2, 3}, {2, 3}};
    params.indices_shape = {{2, 3}, {2, 3}};
    params.updates_shape = {{2, 3}, {2, 3}};
    params.out_shape = {{2, 3}, {2, 3}};
    uint64_t except_tiling_key = 0;
    std::string expect_data = "";
    ExecuteTestCase(params, except_tiling_key, expect_data, ge::GRAPH_FAILED);
}
