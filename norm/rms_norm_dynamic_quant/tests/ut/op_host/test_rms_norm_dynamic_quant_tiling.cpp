/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <fstream>
#include <gtest/gtest.h>

#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "../../../op_host/rms_norm_dynamic_quant_tiling.h"

using namespace ut_util;
using namespace std;
using namespace ge;

namespace {
const std::string OP_TYPE = "RmsNormDynamicQuant";
constexpr int kInputNum = 5;
constexpr int kOutputNum = 4;

const std::string COMPILE_INFO_910B = R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 40
      }
    })";

const std::string COMPILE_INFO_910_93 = R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
      }
    })";
}  // namespace

class RmsNormDynamicQuantTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "RmsNormDynamicQuantTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "RmsNormDynamicQuantTilingTest TearDown" << std::endl;
    }
};

// ---------------------------------------------------------------------------
// RunTiling — single helper that encapsulates all the boilerplate:
//   parse compile-info JSON → set up platform → tiling-parse → tiling
// ---------------------------------------------------------------------------
static ge::graphStatus RunTiling(
    const std::string& compileInfoJson,
    const map<string, string>& versionInfos,
    const vector<ge::DataType>& inputDtypes,
    const vector<ge::DataType>& outputDtypes,
    gert::StorageShape& xShape,
    gert::StorageShape& gammaShape,
    gert::StorageShape& y1Shape,
    gert::StorageShape& y2Shape,
    gert::StorageShape& scaleShape,
    const vector<pair<string, Ops::NN::AnyValue>>& attrs,
    uint32_t* outTilingKey = {})
{
    // 1. Parse hardware info from JSON
    map<string, string> socInfos, aicoreSpec, intrinsics;
    GetPlatFormInfos(compileInfoJson.c_str(), socInfos, aicoreSpec, intrinsics);

    // 2. Platform info
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    // 3. Compile info
    optiling::RmsNormDynamicQuantCompileInfo compileInfo;
    compileInfo.totalCoreNum = (compileInfoJson == COMPILE_INFO_910B) ? 40 : 64;
    compileInfo.maxUbSize = (compileInfoJson == COMPILE_INFO_910B) ? 196608 : 245760;

    // 4. Get op impl
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE.c_str());
    EXPECT_NE(opImpl, nullptr);
    if (opImpl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto tilingFunc = opImpl->tiling;
    auto tilingParseFunc = opImpl->tiling_parse;

    // 5. Tiling parse phase
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compileInfoJson.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    auto* parseCtx = kernelHolder.GetContext<gert::TilingParseContext>();
    EXPECT_TRUE(parseCtx->GetPlatformInfo()->Init());
    parseCtx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseCtx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseCtx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseCtx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    if (!versionInfos.empty()) {
        parseCtx->GetPlatformInfo()->SetPlatformRes("version",
            const_cast<map<string, string>&>(versionInfos));
    }
    EXPECT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // 6. Tiling phase
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    EXPECT_NE(tilingData, nullptr);

    gert::StorageShape smoothShape = gammaShape;  // optional inputs share gamma's shape
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(kInputNum, kOutputNum)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &gammaShape, &smoothShape, &smoothShape, &smoothShape})
                      .OutputShapes({&y1Shape, &y2Shape, &scaleShape, &scaleShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, inputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, inputDtypes[1], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, inputDtypes[2], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, inputDtypes[3], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, inputDtypes[4], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, outputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, outputDtypes[1], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, outputDtypes[2], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, outputDtypes[3], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs(attrs)
                      .TilingData(tilingData.get())
                      .Workspace(wsSize)
                      .Build();

    auto* tilingCtx = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(tilingCtx->GetPlatformInfo(), nullptr);

    ge::graphStatus status = tilingFunc(tilingCtx);
    if (outTilingKey != nullptr) {
        *outTilingKey = tilingCtx->GetTilingKey();
    }
    return status;
}

// ---------------------------------------------------------------------------
// Overload — no version info, no tiling key output
// ---------------------------------------------------------------------------
static ge::graphStatus RunTiling(
    const std::string& compileInfoJson,
    const vector<ge::DataType>& inputDtypes,
    const vector<ge::DataType>& outputDtypes,
    gert::StorageShape& xShape,
    gert::StorageShape& gammaShape,
    gert::StorageShape& y1Shape,
    gert::StorageShape& y2Shape,
    gert::StorageShape& scaleShape,
    const vector<pair<string, Ops::NN::AnyValue>>& attrs = {})
{
    return RunTiling(compileInfoJson, {}, inputDtypes, outputDtypes,
                     xShape, gammaShape, y1Shape, y2Shape, scaleShape, attrs, nullptr);
}

// ============================================================================
// Normal tiling (small D)
// ============================================================================

TEST_F(RmsNormDynamicQuantTilingTest, normal_fp16_small_d)
{
    gert::StorageShape x = {{1, 1, 16}, {1, 1, 16}};
    gert::StorageShape gamma = {{16}, {16}};
    gert::StorageShape y1 = {{1, 1, 16}, {1, 1, 16}};
    gert::StorageShape y2 = {{1}, {1}};
    gert::StorageShape scale = {{1, 1}, {1, 1}};

    uint32_t expectTilingKey = 1;
    uint32_t outTilingKey = 0;
    EXPECT_EQ(RunTiling(COMPILE_INFO_910B, {},
                        {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16},
                        {DT_INT8, DT_INT8, DT_FLOAT, DT_FLOAT},
                        x, gamma, y1, y2, scale,
                        {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}},
                        &outTilingKey),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(outTilingKey, expectTilingKey);
}

TEST_F(RmsNormDynamicQuantTilingTest, normal_bf16_small_d)
{
    gert::StorageShape x = {{1, 1, 16}, {1, 1, 16}};
    gert::StorageShape gamma = {{16}, {16}};
    gert::StorageShape y1 = {{1, 1, 16}, {1, 1, 16}};
    gert::StorageShape y2 = {{1}, {1}};
    gert::StorageShape scale = {{1, 1}, {1, 1}};

    uint32_t expectTilingKey = 1;
    uint32_t outTilingKey = 0;
    EXPECT_EQ(RunTiling(COMPILE_INFO_910B, {},
                        {DT_BF16, DT_BF16, DT_BF16, DT_BF16, DT_BF16},
                        {DT_INT8, DT_INT8, DT_FLOAT, DT_FLOAT},
                        x, gamma, y1, y2, scale,
                        {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}},
                        &outTilingKey),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(outTilingKey, expectTilingKey);
}

// ============================================================================
// Slice-D tiling (large D)
// ============================================================================

TEST_F(RmsNormDynamicQuantTilingTest, slice_d_large_col)
{
    gert::StorageShape x = {{1, 1, 30000}, {1, 1, 30000}};
    gert::StorageShape gamma = {{30000}, {30000}};
    gert::StorageShape y1 = {{1, 1, 30000}, {1, 1, 30000}};
    gert::StorageShape y2 = {{1}, {1}};
    gert::StorageShape scale = {{1, 1}, {1, 1}};

    uint32_t expectTilingKey = 3;
    uint32_t outTilingKey = 0;
    EXPECT_EQ(RunTiling(COMPILE_INFO_910B, {},
                        {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16},
                        {DT_INT8, DT_INT8, DT_FLOAT, DT_FLOAT},
                        x, gamma, y1, y2, scale,
                        {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}},
                        &outTilingKey),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(outTilingKey, expectTilingKey);
}

// ============================================================================
// 910_93 (arch 35)
// ============================================================================

TEST_F(RmsNormDynamicQuantTilingTest, arch35_normal)
{
    gert::StorageShape x = {{3, 1, 640}, {3, 1, 640}};
    gert::StorageShape gamma = {{640}, {640}};
    gert::StorageShape y1 = {{3, 1, 640}, {3, 1, 640}};
    gert::StorageShape y2 = {{1}, {1}};
    gert::StorageShape scale = {{3, 1}, {3, 1}};

    map<string, string> ver = {{"NpuArch", "3510"}};
    EXPECT_EQ(RunTiling(COMPILE_INFO_910_93, ver,
                        {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16},
                        {DT_INT8, DT_INT8, DT_FLOAT, DT_FLOAT},
                        x, gamma, y1, y2, scale,
                        {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}}),
              ge::GRAPH_SUCCESS);
}

TEST_F(RmsNormDynamicQuantTilingTest, arch35_cut_n)
{
    gert::StorageShape x = {{4096, 1, 6144}, {4096, 1, 6144}};
    gert::StorageShape gamma = {{6144}, {6144}};
    gert::StorageShape y1 = {{4096, 1, 6144}, {4096, 1, 6144}};
    gert::StorageShape y2 = {{1}, {1}};
    gert::StorageShape scale = {{4096, 1}, {4096, 1}};

    uint32_t outTilingKey = 0;
    map<string, string> ver = {{"NpuArch", "3510"}};
    EXPECT_EQ(RunTiling(COMPILE_INFO_910_93, ver,
                        {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16},
                        {DT_INT8, DT_INT8, DT_FLOAT, DT_FLOAT},
                        x, gamma, y1, y2, scale,
                        {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}},
                        &outTilingKey),
              ge::GRAPH_SUCCESS);
    EXPECT_GE(outTilingKey, 1);
}

TEST_F(RmsNormDynamicQuantTilingTest, arch35_large_m_small_d)
{
    gert::StorageShape x = {{1000000, 1, 2}, {1000000, 1, 2}};
    gert::StorageShape gamma = {{2}, {2}};
    gert::StorageShape y1 = {{1000000, 1, 2}, {1000000, 1, 2}};
    gert::StorageShape y2 = {{1}, {1}};
    gert::StorageShape scale = {{1000000, 1}, {1000000, 1}};

    map<string, string> ver = {{"NpuArch", "3510"}};
    EXPECT_EQ(RunTiling(COMPILE_INFO_910_93, ver,
                        {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16},
                        {DT_INT8, DT_INT8, DT_FLOAT, DT_FLOAT},
                        x, gamma, y1, y2, scale,
                        {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}}),
              ge::GRAPH_SUCCESS);
}

// ============================================================================
// Zero-dim / empty tensor
// ============================================================================

TEST_F(RmsNormDynamicQuantTilingTest, empty_tensor_zero_row)
{
    gert::StorageShape x = {{100, 0, 1}, {100, 0, 1}};
    gert::StorageShape gamma = {{1}, {1}};
    gert::StorageShape y1 = {{100, 0, 1}, {100, 0, 1}};
    gert::StorageShape y2 = {{1}, {1}};
    gert::StorageShape scale = {{100, 0}, {100, 0}};

    uint32_t expectTilingKey = 1;
    uint32_t outTilingKey = 0;
    map<string, string> ver = {{"NpuArch", "3510"}};
    EXPECT_EQ(RunTiling(COMPILE_INFO_910_93, ver,
                        {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16},
                        {DT_INT8, DT_INT8, DT_FLOAT, DT_FLOAT},
                        x, gamma, y1, y2, scale,
                        {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}},
                        &outTilingKey),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(outTilingKey, expectTilingKey);
}

TEST_F(RmsNormDynamicQuantTilingTest, empty_tensor_zero_col)
{
    gert::StorageShape x = {{100, 1, 0}, {100, 1, 0}};
    gert::StorageShape gamma = {{0}, {0}};
    gert::StorageShape y1 = {{100, 1, 0}, {100, 1, 0}};
    gert::StorageShape y2 = {{1}, {1}};
    gert::StorageShape scale = {{100, 1}, {100, 1}};

    uint32_t expectTilingKey = 1;
    uint32_t outTilingKey = 0;
    map<string, string> ver = {{"NpuArch", "3510"}};
    EXPECT_EQ(RunTiling(COMPILE_INFO_910_93, ver,
                        {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16},
                        {DT_INT8, DT_INT8, DT_FLOAT, DT_FLOAT},
                        x, gamma, y1, y2, scale,
                        {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}},
                        &outTilingKey),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(outTilingKey, expectTilingKey);
}

// ============================================================================
// INT4 output
// ============================================================================

TEST_F(RmsNormDynamicQuantTilingTest, int4_output)
{
    gert::StorageShape x = {{2, 1, 128}, {2, 1, 128}};
    gert::StorageShape gamma = {{128}, {128}};
    gert::StorageShape y1 = {{2, 1, 128}, {2, 1, 128}};
    gert::StorageShape y2 = {{1}, {1}};
    gert::StorageShape scale = {{2, 1}, {2, 1}};

    EXPECT_EQ(RunTiling(COMPILE_INFO_910B, {},
                        {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16},
                        {DT_INT4, DT_INT4, DT_FLOAT, DT_FLOAT},
                        x, gamma, y1, y2, scale,
                        {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)},
                         {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(29)}}),
              ge::GRAPH_SUCCESS);
}

// ============================================================================
// With output_mask
// ============================================================================

TEST_F(RmsNormDynamicQuantTilingTest, with_output_mask)
{
    gert::StorageShape x = {{1, 2, 64}, {1, 2, 64}};
    gert::StorageShape gamma = {{64}, {64}};
    gert::StorageShape y1 = {{1, 2, 64}, {1, 2, 64}};
    gert::StorageShape y2 = {{1}, {1}};
    gert::StorageShape scale = {{1, 2}, {1, 2}};

    vector<bool> mask = {true, true};
    EXPECT_EQ(RunTiling(COMPILE_INFO_910B, {},
                        {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16},
                        {DT_INT8, DT_INT8, DT_FLOAT, DT_FLOAT},
                        x, gamma, y1, y2, scale,
                        {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)},
                         {"output_mask", Ops::NN::AnyValue::CreateFrom<vector<bool>>(mask)}}),
              ge::GRAPH_SUCCESS);
}

// ============================================================================
// Error cases — shape mismatch
// ============================================================================

TEST_F(RmsNormDynamicQuantTilingTest, error_gamma_lastdim_mismatch)
{
    gert::StorageShape x = {{24, 1, 2560}, {24, 1, 2560}};
    gert::StorageShape gamma = {{2000}, {2000}};  // should be 2560
    gert::StorageShape y1 = {{24, 1, 2560}, {24, 1, 2560}};
    gert::StorageShape y2 = {{1}, {1}};
    gert::StorageShape scale = {{24, 1}, {24, 1}};

    EXPECT_EQ(RunTiling(COMPILE_INFO_910B, {},
                        {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16},
                        {DT_INT8, DT_INT8, DT_FLOAT, DT_FLOAT},
                        x, gamma, y1, y2, scale,
                        {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}}),
              ge::GRAPH_FAILED);
}

TEST_F(RmsNormDynamicQuantTilingTest, error_gamma_zero_dim)
{
    gert::StorageShape x = {{24, 1, 256}, {24, 1, 256}};
    gert::StorageShape gamma = {{0}, {0}};
    gert::StorageShape y1 = {{24, 1, 256}, {24, 1, 256}};
    gert::StorageShape y2 = {{1}, {1}};
    gert::StorageShape scale = {{24, 1}, {24, 1}};

    EXPECT_EQ(RunTiling(COMPILE_INFO_910B, {},
                        {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16},
                        {DT_INT8, DT_INT8, DT_FLOAT, DT_FLOAT},
                        x, gamma, y1, y2, scale,
                        {{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}}),
              ge::GRAPH_FAILED);
}
