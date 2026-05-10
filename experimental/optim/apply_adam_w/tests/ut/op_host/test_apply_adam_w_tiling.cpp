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
 * \file test_apply_adam_w_tiling.cpp
 * \brief Host (tiling) UT for ApplyAdamW.
 *
 * Exercises ApplyAdamWTilingFunc via gert::TilingContextFaker for all three
 * supported dtypes (float32, float16, bfloat16) and for edge-case shapes
 * (empty tensor, large shape, prime shape).
 *
 * Hardware config matches the reference tests in swish_grad:
 *   CORE_NUM=48, UB_SIZE=196608 (192KB)
 */

#include <iostream>
#include <vector>
#include <map>
#include <string>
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

using namespace ut_util;
using namespace std;
using namespace ge;

// ---------------------------------------------------------------------------
// Compile-info string (same hardware profile for all tests)
// ---------------------------------------------------------------------------
static const char* kCompileInfoStr = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                    "Intrinsic_fix_pipe_l0c2out": false,
                    "Intrinsic_data_move_l12ub": true,
                    "Intrinsic_data_move_l0c2ub": true,
                    "Intrinsic_data_move_out2l1_nd2nz": false,
                    "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                    "CORE_NUM": 48}
                    })";

// ---------------------------------------------------------------------------
// Helper: build a platform_info and populate soc_infos/aicore_spec/intrinsics
// ---------------------------------------------------------------------------
static void SetupPlatform(fe::PlatFormInfos& platform_info,
                          map<string,string>& soc_infos,
                          map<string,string>& aicore_spec,
                          map<string,string>& intrinsics)
{
    GetPlatFormInfos(kCompileInfoStr, soc_infos, aicore_spec, intrinsics);
    platform_info.Init();
}

// ---------------------------------------------------------------------------
// Helper: build a KernelRunContextFaker (tiling-parse phase) and configure it
// ---------------------------------------------------------------------------
struct ApplyAdamWCompileInfo {};

static void ConfigureParseContext(gert::KernelRunContextFaker& faker,
                                  fe::PlatFormInfos& platform_info,
                                  ApplyAdamWCompileInfo& compile_info,
                                  map<string,string>& soc_infos,
                                  map<string,string>& aicore_spec,
                                  map<string,string>& intrinsics)
{
    // 12 inputs (11 required + 1 optional) + 3 outputs
    faker.KernelIONum(12, 3)
         .Inputs({const_cast<char*>(kCompileInfoStr), reinterpret_cast<void*>(&platform_info)})
         .Outputs({&compile_info})
         .Build();
    auto* ctx = faker.GetContext<gert::TilingParseContext>();
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo",    soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
}

// ---------------------------------------------------------------------------
// Test fixture
// ---------------------------------------------------------------------------
class ApplyAdamWTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ApplyAdamWTilingTest SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "ApplyAdamWTilingTest TearDown" << std::endl;
    }
};

// ---------------------------------------------------------------------------
// Helper macro: scalar shape [1]
// ---------------------------------------------------------------------------
#define SCALAR_SHAPE gert::StorageShape({{1}, {1}})

// ---------------------------------------------------------------------------
// Helper: run tiling for a given dtype and var shape, return graphStatus
// ---------------------------------------------------------------------------
static ge::graphStatus RunTiling(ge::DataType dtype,
                                 gert::StorageShape varShape)
{
    map<string,string> soc_infos, aicore_spec, intrinsics;
    fe::PlatFormInfos  platform_info;
    SetupPlatform(platform_info, soc_infos, aicore_spec, intrinsics);

    ApplyAdamWCompileInfo compile_info;
    string op_type("ApplyAdamW");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto kernel_holder = gert::KernelRunContextFaker()
        .KernelIONum(12, 3)
        .Inputs({const_cast<char*>(kCompileInfoStr), reinterpret_cast<void*>(&platform_info)})
        .Outputs({&compile_info})
        .Build();
    auto* ctx = kernel_holder.GetContext<gert::TilingParseContext>();
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo",    soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());

    gert::StorageShape scalarShape = SCALAR_SHAPE;

    auto holder = gert::TilingContextFaker()
        .SetOpType("ApplyAdamW")
        .NodeIoNum(12, 3)
        .IrInstanceNum({1, 1})
        // 11 required inputs + 1 optional (max_grad_norm same shape as var)
        .InputShapes({&varShape,    // var
                      &varShape,    // m
                      &varShape,    // v
                      &scalarShape, // beta1_power
                      &scalarShape, // beta2_power
                      &scalarShape, // lr
                      &scalarShape, // weight_decay
                      &scalarShape, // beta1
                      &scalarShape, // beta2
                      &scalarShape, // epsilon
                      &varShape,    // grad
                      &varShape})   // max_grad_norm (optional)
        .OutputShapes({&varShape, &varShape, &varShape})
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        // All inputs same dtype
        .NodeInputTd(0,  dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1,  dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2,  dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3,  dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4,  dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5,  dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(6,  dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(7,  dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(8,  dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(9,  dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(10, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(11, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .TilingData(param.get())
        .Workspace(ws_size)
        .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    if (tiling_context == nullptr) return ge::GRAPH_FAILED;
    return tiling_func(tiling_context);
}

// ---------------------------------------------------------------------------
// TC 001: float32, standard 2D shape
// ---------------------------------------------------------------------------
TEST_F(ApplyAdamWTilingTest, apply_adam_w_float32_2d_success)
{
    gert::StorageShape varShape = {{1, 2, 8, 16}, {1, 2, 8, 16}};
    EXPECT_EQ(RunTiling(ge::DT_FLOAT, varShape), ge::GRAPH_SUCCESS);
}

// ---------------------------------------------------------------------------
// TC 002: float16, standard 2D shape
// ---------------------------------------------------------------------------
TEST_F(ApplyAdamWTilingTest, apply_adam_w_float16_2d_success)
{
    gert::StorageShape varShape = {{1, 2, 8, 16}, {1, 2, 8, 16}};
    EXPECT_EQ(RunTiling(ge::DT_FLOAT16, varShape), ge::GRAPH_SUCCESS);
}

// ---------------------------------------------------------------------------
// TC 003: bfloat16, standard 2D shape
// ---------------------------------------------------------------------------
TEST_F(ApplyAdamWTilingTest, apply_adam_w_bfloat16_2d_success)
{
    gert::StorageShape varShape = {{1, 2, 8, 16}, {1, 2, 8, 16}};
    EXPECT_EQ(RunTiling(ge::DT_BF16, varShape), ge::GRAPH_SUCCESS);
}

// ---------------------------------------------------------------------------
// TC 004: float32, prime 1D shape (edge: non-aligned blocks)
// ---------------------------------------------------------------------------
TEST_F(ApplyAdamWTilingTest, apply_adam_w_float32_1d_prime_success)
{
    gert::StorageShape varShape = {{97}, {97}};
    EXPECT_EQ(RunTiling(ge::DT_FLOAT, varShape), ge::GRAPH_SUCCESS);
}

// ---------------------------------------------------------------------------
// TC 005: float32, shape=[1] (minimum shape, clamp path)
// ---------------------------------------------------------------------------
TEST_F(ApplyAdamWTilingTest, apply_adam_w_float32_shape_1_success)
{
    gert::StorageShape varShape = {{1}, {1}};
    EXPECT_EQ(RunTiling(ge::DT_FLOAT, varShape), ge::GRAPH_SUCCESS);
}

// ---------------------------------------------------------------------------
// TC 006: float32, large 1D shape (multi-core path)
// ---------------------------------------------------------------------------
TEST_F(ApplyAdamWTilingTest, apply_adam_w_float32_large_1d_success)
{
    gert::StorageShape varShape = {{100003}, {100003}};
    EXPECT_EQ(RunTiling(ge::DT_FLOAT, varShape), ge::GRAPH_SUCCESS);
}

// ---------------------------------------------------------------------------
// TC 007: float16, 2D high-slim matrix (stress small column count)
// ---------------------------------------------------------------------------
TEST_F(ApplyAdamWTilingTest, apply_adam_w_float16_highslim_2d_success)
{
    gert::StorageShape varShape = {{511, 3}, {511, 3}};
    EXPECT_EQ(RunTiling(ge::DT_FLOAT16, varShape), ge::GRAPH_SUCCESS);
}

// ---------------------------------------------------------------------------
// TC 008: bfloat16, shape crosses 2^11-1 row boundary
// ---------------------------------------------------------------------------
TEST_F(ApplyAdamWTilingTest, apply_adam_w_bfloat16_2047x33_success)
{
    gert::StorageShape varShape = {{2047, 33}, {2047, 33}};
    EXPECT_EQ(RunTiling(ge::DT_BF16, varShape), ge::GRAPH_SUCCESS);
}

// ---------------------------------------------------------------------------
// TC 009: float32, shape=[37, 41] (both prime dims, small 2D)
// ---------------------------------------------------------------------------
TEST_F(ApplyAdamWTilingTest, apply_adam_w_float32_37x41_success)
{
    gert::StorageShape varShape = {{37, 41}, {37, 41}};
    EXPECT_EQ(RunTiling(ge::DT_FLOAT, varShape), ge::GRAPH_SUCCESS);
}

// ---------------------------------------------------------------------------
// TC 010: unsupported dtype (int32) → GRAPH_FAILED expected
// ---------------------------------------------------------------------------
TEST_F(ApplyAdamWTilingTest, apply_adam_w_int32_dtype_fail)
{
    gert::StorageShape varShape = {{16, 16}, {16, 16}};
    EXPECT_EQ(RunTiling(ge::DT_INT32, varShape), ge::GRAPH_FAILED);
}

// ---------------------------------------------------------------------------
// TC 011: float32, empty shape (totalElems == 0, tiling should return success)
// ---------------------------------------------------------------------------
TEST_F(ApplyAdamWTilingTest, apply_adam_w_float32_empty_shape_success)
{
    gert::StorageShape varShape = {{0}, {0}};
    EXPECT_EQ(RunTiling(ge::DT_FLOAT, varShape), ge::GRAPH_SUCCESS);
}
