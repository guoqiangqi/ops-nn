/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_fake_quant_with_min_max_vars_per_channel_gradient_tiling.cpp
 * \brief Tiling UT for FakeQuantWithMinMaxVarsPerChannelGradient operator.
 *
 * Tiling implementation: op_host/fake_quant_with_min_max_vars_per_channel_gradient_tiling.cpp
 *
 * Test coverage:
 *   tiling_case_00  normal 2D multi-core      [4,16]    num_bits=8
 *   tiling_case_01  small shape single-core   [1,8]     num_bits=8
 *   tiling_case_02  large shape multi-core    [64,128]  num_bits=8
 *   tiling_case_03  num_bits=2 boundary       [4,16]    num_bits=2
 *   tiling_case_04  num_bits=16 boundary      [4,16]    num_bits=16
 *   tiling_case_05  narrow_range=true         [4,16]    num_bits=8
 *   tiling_case_06  3D shape                  [2,3,16]  num_bits=8
 *   tiling_case_07  single row d-chunk split  [1,256]   num_bits=8
 *   tiling_case_08  4D shape                  [2,3,4,8] num_bits=8
 *   tiling_fail_0   num_bits=1 out of range
 *   tiling_fail_1   num_bits=17 out of range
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
#include "../../../op_host/fake_quant_with_min_max_vars_per_channel_gradient_tiling.h"

using namespace std;
using namespace ge;
using namespace ut_util;

class FakeQuantWithMinMaxVarsPerChannelGradientTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "FakeQuantWithMinMaxVarsPerChannelGradientTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "FakeQuantWithMinMaxVarsPerChannelGradientTilingTest TearDown" << std::endl;
    }
};

struct TilingDataMirror {
    uint32_t usedCoreNum;
    uint32_t rowsPerCore;
    uint32_t tailRows;
    uint32_t totalRows;
    uint32_t channelNum;
    uint32_t tileLen;
    int32_t  quantMin;
    int32_t  quantMax;
    uint32_t dTileLen;
    uint32_t numDChunks;
    uint32_t splitMode;
    uint32_t chunksPerCore;
    uint32_t tailChunks;
};

static const char* kCompileInfoStr = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                      "Intrinsic_fix_pipe_l0c2out": false,
                      "Intrinsic_data_move_l12ub": true,
                      "Intrinsic_data_move_l0c2ub": true,
                      "Intrinsic_data_move_out2l1_nd2nz": false,
                      "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                      "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                      "CORE_NUM": 48}
                      })";

static void DoTilingCase(
    int64_t numBits, bool narrowRange,
    const gert::StorageShape& gradShape,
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

    gert::StorageShape outBpxShape = xShape;
    gert::StorageShape outBpMinShape = minShape;
    gert::StorageShape outBpMaxShape = maxShape;

    optiling::FakeQuantWithMinMaxVarsPerChannelGradientCompileInfo compile_info;
    std::string op_type("FakeQuantWithMinMaxVarsPerChannelGradient");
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
                      .NodeIoNum(4, 3)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({const_cast<gert::StorageShape*>(&gradShape),
                                    const_cast<gert::StorageShape*>(&xShape),
                                    const_cast<gert::StorageShape*>(&minShape),
                                    const_cast<gert::StorageShape*>(&maxShape)})
                      .OutputShapes({const_cast<gert::StorageShape*>(&outBpxShape),
                                     const_cast<gert::StorageShape*>(&outBpMinShape),
                                     const_cast<gert::StorageShape*>(&outBpMaxShape)})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ioDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ioDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ioDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ioDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ioDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ioDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ioDtype, ge::FORMAT_ND, ge::FORMAT_ND)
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
        auto xDims = xShape.GetStorageShape();
        int64_t numel = xDims.GetShapeSize();
        int64_t channelNum = xDims.GetDim(xDims.GetDimNum() - 1);
        int64_t totalRows = numel / channelNum;

        int32_t expectedQuantMin = narrowRange ? 1 : 0;
        int32_t expectedQuantMax = (1 << numBits) - 1;

        auto* rawTd = reinterpret_cast<gert::TilingData*>(param.get());
        ASSERT_GE(rawTd->GetDataSize(), sizeof(TilingDataMirror));
        TilingDataMirror td;
        std::memcpy(&td, rawTd->GetData(), sizeof(td));

        EXPECT_EQ(td.totalRows, static_cast<uint32_t>(totalRows));
        EXPECT_EQ(td.channelNum, static_cast<uint32_t>(channelNum));
        EXPECT_EQ(td.quantMin, expectedQuantMin);
        EXPECT_EQ(td.quantMax, expectedQuantMax);

        EXPECT_GE(td.usedCoreNum, 1u);
        EXPECT_GT(td.dTileLen, 0u);
        EXPECT_GE(td.numDChunks, 1u);
        EXPECT_EQ(td.tileLen, td.dTileLen);

        if (totalRows > 1) {
            EXPECT_EQ(td.splitMode, 0u);
            uint32_t consumed = td.rowsPerCore * td.usedCoreNum + td.tailRows;
            EXPECT_EQ(consumed, static_cast<uint32_t>(totalRows));
        } else {
            EXPECT_EQ(td.splitMode, 1u);
            EXPECT_EQ(td.rowsPerCore, static_cast<uint32_t>(totalRows));
            EXPECT_EQ(td.tailRows, 0u);
        }

        EXPECT_EQ(td.usedCoreNum, tiling_context->GetBlockDim());
    }
}

// case_00: 2D normal, multi-core, [4,16], num_bits=8
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientTilingTest, tiling_case_00_normal_2d)
{
    gert::StorageShape gradShape = {{4, 16}, {4, 16}};
    gert::StorageShape xShape = {{4, 16}, {4, 16}};
    gert::StorageShape minShape = {{16}, {16}};
    gert::StorageShape maxShape = {{16}, {16}};
    DoTilingCase(8, false, gradShape, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_01: small shape, single core, [1,8], num_bits=8
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientTilingTest, tiling_case_01_small_shape)
{
    gert::StorageShape gradShape = {{1, 8}, {1, 8}};
    gert::StorageShape xShape = {{1, 8}, {1, 8}};
    gert::StorageShape minShape = {{8}, {8}};
    gert::StorageShape maxShape = {{8}, {8}};
    DoTilingCase(8, false, gradShape, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_02: large shape, multi-core, [64,128], num_bits=8
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientTilingTest, tiling_case_02_large_shape)
{
    gert::StorageShape gradShape = {{64, 128}, {64, 128}};
    gert::StorageShape xShape = {{64, 128}, {64, 128}};
    gert::StorageShape minShape = {{128}, {128}};
    gert::StorageShape maxShape = {{128}, {128}};
    DoTilingCase(8, false, gradShape, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_03: num_bits=2 (lower boundary), [4,16]
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientTilingTest, tiling_case_03_num_bits_2)
{
    gert::StorageShape gradShape = {{4, 16}, {4, 16}};
    gert::StorageShape xShape = {{4, 16}, {4, 16}};
    gert::StorageShape minShape = {{16}, {16}};
    gert::StorageShape maxShape = {{16}, {16}};
    DoTilingCase(2, false, gradShape, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_04: num_bits=16 (upper boundary), [4,16]
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientTilingTest, tiling_case_04_num_bits_16)
{
    gert::StorageShape gradShape = {{4, 16}, {4, 16}};
    gert::StorageShape xShape = {{4, 16}, {4, 16}};
    gert::StorageShape minShape = {{16}, {16}};
    gert::StorageShape maxShape = {{16}, {16}};
    DoTilingCase(16, false, gradShape, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_05: narrow_range=true, [4,16]
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientTilingTest, tiling_case_05_narrow_range)
{
    gert::StorageShape gradShape = {{4, 16}, {4, 16}};
    gert::StorageShape xShape = {{4, 16}, {4, 16}};
    gert::StorageShape minShape = {{16}, {16}};
    gert::StorageShape maxShape = {{16}, {16}};
    DoTilingCase(8, true, gradShape, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_06: 3D shape, [2,3,16], num_bits=8
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientTilingTest, tiling_case_06_3d_shape)
{
    gert::StorageShape gradShape = {{2, 3, 16}, {2, 3, 16}};
    gert::StorageShape xShape = {{2, 3, 16}, {2, 3, 16}};
    gert::StorageShape minShape = {{16}, {16}};
    gert::StorageShape maxShape = {{16}, {16}};
    DoTilingCase(8, false, gradShape, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_07: single row, d-chunk split, [1,256], num_bits=8
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientTilingTest, tiling_case_07_single_row_dchunk)
{
    gert::StorageShape gradShape = {{1, 256}, {1, 256}};
    gert::StorageShape xShape = {{1, 256}, {1, 256}};
    gert::StorageShape minShape = {{256}, {256}};
    gert::StorageShape maxShape = {{256}, {256}};
    DoTilingCase(8, false, gradShape, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// case_08: 4D shape, [2,3,4,8], num_bits=8
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientTilingTest, tiling_case_08_4d_shape)
{
    gert::StorageShape gradShape = {{2, 3, 4, 8}, {2, 3, 4, 8}};
    gert::StorageShape xShape = {{2, 3, 4, 8}, {2, 3, 4, 8}};
    gert::StorageShape minShape = {{8}, {8}};
    gert::StorageShape maxShape = {{8}, {8}};
    DoTilingCase(8, false, gradShape, xShape, minShape, maxShape, ge::GRAPH_SUCCESS, true);
}

// fail_0: num_bits=1 out of range [2,16]
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientTilingTest, tiling_fail_0_num_bits_1)
{
    gert::StorageShape gradShape = {{4, 16}, {4, 16}};
    gert::StorageShape xShape = {{4, 16}, {4, 16}};
    gert::StorageShape minShape = {{16}, {16}};
    gert::StorageShape maxShape = {{16}, {16}};
    DoTilingCase(1, false, gradShape, xShape, minShape, maxShape, ge::GRAPH_FAILED);
}

// fail_1: num_bits=17 out of range [2,16]
TEST_F(FakeQuantWithMinMaxVarsPerChannelGradientTilingTest, tiling_fail_1_num_bits_17)
{
    gert::StorageShape gradShape = {{4, 16}, {4, 16}};
    gert::StorageShape xShape = {{4, 16}, {4, 16}};
    gert::StorageShape minShape = {{16}, {16}};
    gert::StorageShape maxShape = {{16}, {16}};
    DoTilingCase(17, false, gradShape, xShape, minShape, maxShape, ge::GRAPH_FAILED);
}
