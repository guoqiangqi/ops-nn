/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_rms_norm_s_dynamic_mx_quant_tiling_arch35.cpp
 * \brief Tiling UT for RmsNormSDynamicMxQuant (ascend950 regbase, arch35).
 *
 * TilingKey encoding:
 *   100 = full_load + normal (currently the only strategy)
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "ut_op_util.h"
#include "platform/platform_infos_def.h"
#include "kernel_run_context_faker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_host/arch35/rms_norm_s_dynamic_mx_quant_tiling_arch35.h"

using namespace ut_util;
using namespace std;
using namespace ge;

// Ascend950: 32 AIV cores, UB=245760B (240KB)
static constexpr int64_t ASCEND950_CORE_NUM = 32;
static constexpr int64_t ASCEND950_UB_SIZE = 245760;

// CompileInfo matching op_host tiling implementation
struct RmsNormSDynamicMxQuantCompileInfo {
    uint32_t coreNum = ASCEND950_CORE_NUM;
    uint64_t ubSize = ASCEND950_UB_SIZE;
};

static const std::string kCompileInfoStr = R"({
   "hardware_info": {
       "BT_SIZE": 0, "load3d_constraints": "1",
       "Intrinsic_fix_pipe_l0c2out": false,
       "Intrinsic_data_move_l12ub": true,
       "Intrinsic_data_move_l0c2ub": true,
       "Intrinsic_data_move_out2l1_nd2nz": false,
       "UB_SIZE": 245760,
       "L2_SIZE": 33554432,
       "L1_SIZE": 524288,
       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
       "CORE_NUM": 32
   }
})";

static const std::string kOpType = "RmsNormSDynamicMxQuant";

// Helper to build a tiling context and run tiling.
// Extra optional parameters cover new tiling-layer constraints:
//   scaleAlgAttr : must be 0 (OCP) for success
//   dstTypeAttr  : must be 36 (E4M3FN) for success
//   yDtype       : must be DT_FLOAT8_E4M3FN for success (kept consistent with dstTypeAttr by caller)
static void RunTilingTest(
    gert::StorageShape& x_shape,
    gert::StorageShape& gamma_shape,
    gert::StorageShape& y_shape,
    gert::StorageShape& mxscale_shape,
    ge::DataType xDtype,
    ge::DataType gammaDtype,
    int64_t expectedTilingKey,
    ge::graphStatus expectedStatus = ge::GRAPH_SUCCESS,
    int64_t scaleAlgAttr = 0,
    int64_t dstTypeAttr = 36,
    ge::DataType yDtype = ge::DT_FLOAT8_E4M3FN)
{
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(kCompileInfoStr.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    RmsNormSDynamicMxQuantCompileInfo compile_info;

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType.c_str())->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(kCompileInfoStr.c_str()),
                     reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(kOpType)
                      .NodeIoNum(3, 2)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x_shape, &gamma_shape, nullptr})
                      .OutputShapes({&y_shape, &mxscale_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, gammaDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs(
                          {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
                           {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(scaleAlgAttr)},
                           {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(dstTypeAttr)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);

    auto status = tiling_func(holder.GetContext<gert::TilingContext>());
    EXPECT_EQ(status, expectedStatus);

    if (expectedStatus == ge::GRAPH_SUCCESS) {
        auto tiling_key = holder.GetContext<gert::TilingContext>()->GetTilingKey();
        ASSERT_EQ(tiling_key, static_cast<uint64_t>(expectedTilingKey));
    }
}

class RmsNormSDynamicMxQuantTilingArch35 : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "RmsNormSDynamicMxQuantTilingArch35 SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "RmsNormSDynamicMxQuantTilingArch35 TearDown" << std::endl;
    }
};

// Test 001: Small shape, fp16 x, fp32 gamma
// x=[1,2,64] fp16, gamma=[64] fp32 → TilingKey=100 (full_load)
TEST_F(RmsNormSDynamicMxQuantTilingArch35, tiling_001_small_fp16_fp32)
{
    gert::StorageShape x_shape = {{1, 2, 64}, {1, 2, 64}};
    gert::StorageShape gamma_shape = {{64}, {64}};
    gert::StorageShape y_shape = {{1, 2, 64}, {1, 2, 64}};
    // mxscale: ceil(2*64/32)=4
    gert::StorageShape mxscale_shape = {{1, 4}, {1, 4}};

    RunTilingTest(x_shape, gamma_shape, y_shape, mxscale_shape,
                  ge::DT_FLOAT16, ge::DT_FLOAT,
                  100);  // full_load
}

// Test 002: Medium shape, bf16 x, fp32 gamma
// x=[4,8,128] bf16, gamma=[128] fp32 → TilingKey=100 (full_load)
TEST_F(RmsNormSDynamicMxQuantTilingArch35, tiling_002_medium_bf16_fp32)
{
    gert::StorageShape x_shape = {{4, 8, 128}, {4, 8, 128}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape y_shape = {{4, 8, 128}, {4, 8, 128}};
    // mxscale: ceil(8*128/32)=32
    gert::StorageShape mxscale_shape = {{4, 32}, {4, 32}};

    RunTilingTest(x_shape, gamma_shape, y_shape, mxscale_shape,
                  ge::DT_BF16, ge::DT_FLOAT,
                  100);  // full_load
}

// Test 003: Large batch shape - multi-core split check
// x=[32,2,128] fp16, gamma=[128] fp32 → TilingKey=100, usedCoreNum <= ASCEND950_CORE_NUM
TEST_F(RmsNormSDynamicMxQuantTilingArch35, tiling_003_large_batch_multicore_fp16_fp32)
{
    gert::StorageShape x_shape = {{32, 2, 128}, {32, 2, 128}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape y_shape = {{32, 2, 128}, {32, 2, 128}};
    gert::StorageShape mxscale_shape = {{32, 8}, {32, 8}};

    RunTilingTest(x_shape, gamma_shape, y_shape, mxscale_shape,
                  ge::DT_FLOAT16, ge::DT_FLOAT,
                  100);
}

// Test 004: 2D input (headNum, headDim) - min rank
// x=[4,64] fp16, gamma=[64] fp32 → TilingKey=100
TEST_F(RmsNormSDynamicMxQuantTilingArch35, tiling_004_2d_input_fp16_fp32)
{
    gert::StorageShape x_shape = {{4, 64}, {4, 64}};
    gert::StorageShape gamma_shape = {{64}, {64}};
    gert::StorageShape y_shape = {{4, 64}, {4, 64}};
    // mxscale: ceil(4*64/32)=8
    gert::StorageShape mxscale_shape = {{8}, {8}};

    RunTilingTest(x_shape, gamma_shape, y_shape, mxscale_shape,
                  ge::DT_FLOAT16, ge::DT_FLOAT,
                  100);
}

// Test 005: bf16 x, fp32 gamma - verify TilingKey is still 100
TEST_F(RmsNormSDynamicMxQuantTilingArch35, tiling_005_bf16_fp32)
{
    gert::StorageShape x_shape = {{2, 8, 128}, {2, 8, 128}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape y_shape = {{2, 8, 128}, {2, 8, 128}};
    gert::StorageShape mxscale_shape = {{2, 32}, {2, 32}};

    RunTilingTest(x_shape, gamma_shape, y_shape, mxscale_shape,
                  ge::DT_BF16, ge::DT_FLOAT,
                  100);
}

// Test 006: Unaligned headDim (33 elements, not multiple of 16 for fp16)
// x=[1,4,33] fp16, gamma=[33] fp32 → headDimAligned = ceil(33*2/32)*16 = 48
// TilingKey=100
TEST_F(RmsNormSDynamicMxQuantTilingArch35, tiling_006_unaligned_headDim_fp16_fp32)
{
    gert::StorageShape x_shape = {{1, 4, 33}, {1, 4, 33}};
    gert::StorageShape gamma_shape = {{33}, {33}};
    gert::StorageShape y_shape = {{1, 4, 33}, {1, 4, 33}};
    // mxscale: ceil(4*33/32) = ceil(132/32) = 5
    gert::StorageShape mxscale_shape = {{1, 5}, {1, 5}};

    RunTilingTest(x_shape, gamma_shape, y_shape, mxscale_shape,
                  ge::DT_FLOAT16, ge::DT_FLOAT,
                  100);
}

// Test 007 (negative): scale_alg=1 (cuBLAS) violates new constraint → GRAPH_FAILED
TEST_F(RmsNormSDynamicMxQuantTilingArch35, tiling_007_invalid_scale_alg)
{
    gert::StorageShape x_shape = {{4, 8, 128}, {4, 8, 128}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape y_shape = {{4, 8, 128}, {4, 8, 128}};
    gert::StorageShape mxscale_shape = {{4, 32}, {4, 32}};

    RunTilingTest(x_shape, gamma_shape, y_shape, mxscale_shape,
                  ge::DT_BF16, ge::DT_FLOAT,
                  100, ge::GRAPH_FAILED,
                  /*scaleAlgAttr=*/1);  // cuBLAS path — not allowed
}

// Test 008 (negative): dst_type=35 (E5M2) violates new constraint → GRAPH_FAILED
// y dtype must be kept consistent with dst_type so CheckInputDtype reaches dst_type branch.
TEST_F(RmsNormSDynamicMxQuantTilingArch35, tiling_008_invalid_dst_type)
{
    gert::StorageShape x_shape = {{4, 8, 128}, {4, 8, 128}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape y_shape = {{4, 8, 128}, {4, 8, 128}};
    gert::StorageShape mxscale_shape = {{4, 32}, {4, 32}};

    RunTilingTest(x_shape, gamma_shape, y_shape, mxscale_shape,
                  ge::DT_BF16, ge::DT_FLOAT,
                  100, ge::GRAPH_FAILED,
                  /*scaleAlgAttr=*/0,
                  /*dstTypeAttr=*/35,                  // E5M2 — not allowed
                  /*yDtype=*/ge::DT_FLOAT8_E5M2);
}

// Test 009 (negative): gamma=fp16 violates new constraint (gamma must be fp32) → GRAPH_FAILED
TEST_F(RmsNormSDynamicMxQuantTilingArch35, tiling_009_invalid_gamma_dtype)
{
    gert::StorageShape x_shape = {{4, 8, 128}, {4, 8, 128}};
    gert::StorageShape gamma_shape = {{128}, {128}};
    gert::StorageShape y_shape = {{4, 8, 128}, {4, 8, 128}};
    gert::StorageShape mxscale_shape = {{4, 32}, {4, 32}};

    RunTilingTest(x_shape, gamma_shape, y_shape, mxscale_shape,
                  ge::DT_FLOAT16, ge::DT_FLOAT16,   // gamma fp16 — not allowed
                  100, ge::GRAPH_FAILED);
}
