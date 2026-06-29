/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_fake_quant_with_min_max_vars_tiling.cpp
 * \brief Tiling UT for FakeQuantWithMinMaxVars operator (arch35 / DAV_3510).
 *
 * Tiling implementation: op_host/arch35/fake_quant_with_min_max_vars_tiling.cpp
 *
 * Test coverage:
 *   tiling_case_00  normal 1D multi-core    [4096]   num_bits=8
 *   tiling_case_01  small shape single-core [32]     num_bits=8
 *   tiling_case_02  empty tensor            [0]      num_bits=8
 *   tiling_case_03  large shape multi-core  [65536]  num_bits=8
 *   tiling_case_04  num_bits=2 boundary     [1024]   num_bits=2
 *   tiling_case_05  num_bits=16 boundary    [1024]   num_bits=16
 *   tiling_case_06  narrow_range=true       [1024]   num_bits=8
 *   tiling_case_07  2D shape                [4,256]  num_bits=8
 *   tiling_case_08  3D shape                [2,3,4]  num_bits=8
 *   tiling_case_09  rank-0 scalar           []       num_bits=8
 *   tiling_case_10  single element          [1]      num_bits=8
 *   tiling_fail_0   num_bits=1 out of range [2,16] → GRAPH_FAILED
 *   tiling_fail_1   num_bits=17 out of range [2,16] → GRAPH_FAILED
 */

#include <iostream>
#include <vector>
#include <cstring>
#include <gtest/gtest.h>

#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "../../../op_kernel/arch35/fake_quant_with_min_max_vars_tiling_data.h"

using namespace std;
using namespace ge;
using namespace ut_util;

class FakeQuantWithMinMaxVarsTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "FakeQuantWithMinMaxVarsTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "FakeQuantWithMinMaxVarsTilingTest TearDown" << std::endl;
    }
};

struct FakeQuantWithMinMaxVarsCompileInfo {};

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

static void DoTilingCase(
    int64_t numBits, bool narrowRange,
    const gert::StorageShape& xShape,
    const gert::StorageShape& minShape,
    const gert::StorageShape& maxShape,
    ge::graphStatus expected,
    bool checkTilingData = false,
    ge::DataType ioDtype = ge::DT_FLOAT)
{
    fe::PlatFormInfos platform_info;
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(kCompileInfoStr, soc_infos, aicore_spec, intrinsics);
    platform_info.Init();
    map<string, string> socversions = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};

    gert::StorageShape yShape = xShape;

    FakeQuantWithMinMaxVarsCompileInfo compile_info;
    std::string op_type("FakeQuantWithMinMaxVars");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(kCompileInfoStr), reinterpret_cast<void*>(&platform_info)})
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
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(16 * 1024 * 1024);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({const_cast<gert::StorageShape*>(&xShape),
                                    const_cast<gert::StorageShape*>(&minShape),
                                    const_cast<gert::StorageShape*>(&maxShape)})
                      .OutputShapes({const_cast<gert::StorageShape*>(&yShape)})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ioDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ioDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ioDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ioDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(numBits)},
                                  {"narrow_range", Ops::NN::AnyValue::CreateFrom<bool>(narrowRange)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socversions);

    EXPECT_EQ(tiling_func(tiling_context), expected);

    if (checkTilingData && expected == ge::GRAPH_SUCCESS) {
        int64_t totalLen = 1;
        auto xDims = xShape.GetStorageShape();
        if (xDims.GetDimNum() > 0) {
            totalLen = 1;
            for (size_t i = 0; i < xDims.GetDimNum(); ++i) {
                totalLen *= xDims.GetDim(i);
            }
        }

        auto* rawTd = reinterpret_cast<gert::TilingData*>(param.get());
        ASSERT_GE(rawTd->GetDataSize(), sizeof(FakeQuantWithMinMaxVarsTilingData));
        FakeQuantWithMinMaxVarsTilingData td;
        std::memcpy(&td, rawTd->GetData(), sizeof(td));

        EXPECT_EQ(td.totalLength, static_cast<uint64_t>(totalLen));
        EXPECT_EQ(td.numBits, static_cast<uint32_t>(numBits));
        EXPECT_EQ(td.narrowRange, narrowRange);

        if (totalLen == 0) {
            EXPECT_EQ(td.numCore, 1);
            EXPECT_EQ(td.baseLen, 0);
            EXPECT_EQ(td.blockFactor, 0);
            EXPECT_EQ(td.blockTailFactor, 0);
        } else {
            EXPECT_GE(td.numCore, 1);
            EXPECT_GT(td.baseLen, 0);
            EXPECT_EQ(td.blockAxis, 1);
            EXPECT_EQ(td.ubAxis, 1);
            EXPECT_EQ(td.baseN, 1);
            EXPECT_EQ(td.blockUnion, 1);
            int64_t consumed = static_cast<int64_t>(td.blockFactor) * (td.numCore - 1) + td.blockTailFactor;
            EXPECT_EQ(consumed, totalLen);
            EXPECT_EQ(static_cast<uint32_t>(td.numCore), tiling_context->GetBlockDim());
        }
    }
}

// case_00: 1D normal, multi-core, [4096], num_bits=8
TEST_F(FakeQuantWithMinMaxVarsTilingTest, tiling_case_00_normal_1d_multicore)
{
    gert::StorageShape xShape = {{4096}, {4096}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    DoTilingCase(8, false, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_01: small shape, single core, [32], num_bits=8
TEST_F(FakeQuantWithMinMaxVarsTilingTest, tiling_case_01_small_shape)
{
    gert::StorageShape xShape = {{32}, {32}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    DoTilingCase(8, false, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_02: empty tensor, [0], num_bits=8
TEST_F(FakeQuantWithMinMaxVarsTilingTest, tiling_case_02_empty_tensor)
{
    gert::StorageShape xShape = {{0}, {0}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    DoTilingCase(8, false, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_03: large shape, multi-core, [65536], num_bits=8
TEST_F(FakeQuantWithMinMaxVarsTilingTest, tiling_case_03_large_shape)
{
    gert::StorageShape xShape = {{65536}, {65536}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    DoTilingCase(8, false, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_04: num_bits=2 (lower boundary), [1024]
TEST_F(FakeQuantWithMinMaxVarsTilingTest, tiling_case_04_num_bits_2)
{
    gert::StorageShape xShape = {{1024}, {1024}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    DoTilingCase(2, false, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_05: num_bits=16 (upper boundary), [1024]
TEST_F(FakeQuantWithMinMaxVarsTilingTest, tiling_case_05_num_bits_16)
{
    gert::StorageShape xShape = {{1024}, {1024}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    DoTilingCase(16, false, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_06: narrow_range=true, [1024]
TEST_F(FakeQuantWithMinMaxVarsTilingTest, tiling_case_06_narrow_range)
{
    gert::StorageShape xShape = {{1024}, {1024}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    DoTilingCase(8, true, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_07: 2D shape, [4,256], num_bits=8
TEST_F(FakeQuantWithMinMaxVarsTilingTest, tiling_case_07_2d_shape)
{
    gert::StorageShape xShape = {{4, 256}, {4, 256}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    DoTilingCase(8, false, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_08: 3D shape, [2,3,4], num_bits=8
TEST_F(FakeQuantWithMinMaxVarsTilingTest, tiling_case_08_3d_shape)
{
    gert::StorageShape xShape = {{2, 3, 4}, {2, 3, 4}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    DoTilingCase(8, false, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_09: rank-0 scalar, []
TEST_F(FakeQuantWithMinMaxVarsTilingTest, tiling_case_09_rank0_scalar)
{
    gert::StorageShape xShape = {{}, {}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    DoTilingCase(8, false, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_10: single element, [1]
TEST_F(FakeQuantWithMinMaxVarsTilingTest, tiling_case_10_single_element)
{
    gert::StorageShape xShape = {{1}, {1}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    DoTilingCase(8, false, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// fail_0: num_bits=1 out of range [2,16] — tiling rejects invalid num_bits
TEST_F(FakeQuantWithMinMaxVarsTilingTest, tiling_fail_0_num_bits_1)
{
    gert::StorageShape xShape = {{1024}, {1024}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    DoTilingCase(1, false, xShape, minShape, maxShape, ge::GRAPH_FAILED);
}

// fail_1: num_bits=17 out of range [2,16] — tiling rejects invalid num_bits
TEST_F(FakeQuantWithMinMaxVarsTilingTest, tiling_fail_1_num_bits_17)
{
    gert::StorageShape xShape = {{1024}, {1024}};
    gert::StorageShape minShape = {{1}, {1}};
    gert::StorageShape maxShape = {{1}, {1}};
    DoTilingCase(17, false, xShape, minShape, maxShape, ge::GRAPH_FAILED);
}
