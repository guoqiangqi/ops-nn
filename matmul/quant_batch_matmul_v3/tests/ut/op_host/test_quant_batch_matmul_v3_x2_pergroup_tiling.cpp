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
 * \file test_quant_batch_matmul_v3_x2_pergroup_tiling.cpp
 * \brief A8W8/A8W4 X2 Per-Group tiling UT for 1952 (MC62CM12AA). Standalone on purpose: the shared
 *        CSV-driven test must not carry this mode's columns or shape rules.
 */

#include <gtest/gtest.h>

#include <fstream>
#include <string>
#include <vector>

#include "matmul/common/cmct/block/x2_pergroup_l1_layout.h"

#include "nlohmann/json.hpp"

#define protected public
#define private public
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "op_host/tiling_templates_registry.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "ut_string_utils.h"

#include "../../../op_host/op_tiling/quant_batch_matmul_v3_tiling.h"
#include "../../../op_host/op_tiling/arch35/x2_pergroup_tiling.h"
#include "../../../op_host/op_tiling/arch35/quant_batch_matmul_v3_checker_for_mmads8s4.h"
#include "../../../op_kernel/arch35/quant_batch_matmul_v3_tiling_data.h"

using namespace std;
using namespace ut_str;
using namespace ge;
using namespace ut_util;
using namespace optiling;

namespace {
// 1952 only. AIC:AIV = 1:1 with 16 each, UB 248KB, L1 1MB, L0A/L0B 64KB, L0C 256KB.
constexpr const char* SOC_VERSION = "MC62CM12AA";
constexpr uint64_t UB_SIZE = 253952UL;   // must match UB_SIZE in the platform stub below

// group_size packs [groupSizeM, groupSizeN, groupSizeK] as (M << 32) | (N << 16) | K, and this mode
// requires [1, 1, G] (design doc 6.2).
constexpr int64_t GROUP_SIZE_MN_PREFIX = (1L << 32) | (1L << 16);


// FRACTAL_NZ storage is [..., ceil(N/C0), ceil(K/16), 16, C0]; C0 is 32 for INT8 and 64 for INT4,
// because INT4 packs two elements per byte (design doc 6.5).
gert::Shape TransNd2Nz(const gert::Shape& inShape, int64_t c0)
{
    size_t dimNum = inShape.GetDimNum();
    int64_t k = inShape.GetDim(dimNum - 2UL);
    int64_t n = inShape.GetDim(dimNum - 1UL);
    gert::Shape outShape;
    for (size_t i = 0UL; i + 2UL < dimNum; ++i) {
        outShape.AppendDim(inShape.GetDim(i));
    }
    outShape.AppendDim((n + c0 - 1) / c0);
    outShape.AppendDim((k + 15) / 16);
    outShape.AppendDim(16);
    outShape.AppendDim(c0);
    return outShape;
}

void InitPlatformInfo(fe::PlatFormInfos* platformInfo, string& compileInfoStr)
{
    // NpuArch 5102 is what the framework maps to NpuArch::DAV_RESV, which this strategy registers for.
    map<string, string> socVersionInfos = {{"SoC_version", SOC_VERSION},
                                           {"Short_SoC_version", SOC_VERSION},
                                           {"NpuArch", "5102"}};
    compileInfoStr = R"({
        "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
                        "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                        "intrinsic_fix_pipe_l0c2out_f322bf16": true,
                        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                        "Intrinsic_fix_pipe_pre_conv_cast": true,
                        "Intrinsic_data_move_l12bt": true,
                        "Intrinsic_mmad": true,
                        "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 1048576,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 16,
                        "cube_core_cnt": 16, "vector_core_cnt": 16, "core_type_list": "CubeCore,VectorCore",
                        "lut_type": "MTE2_QTABLE"}
                        })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
    aicoreSpec["cube_freq"] = "1800";

    platformInfo->SetPlatformRes("SoCInfo", socInfos);
    platformInfo->SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo->SetCoreNumByCoreType("AICore");
    platformInfo->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    platformInfo->SetPlatformRes("version", socVersionInfos);
}

struct X2PerGroupCase {
    std::string name;
    int64_t m = 0;
    int64_t k = 0;
    int64_t n = 0;
    int64_t g = 0;
    ge::DataType x2Dtype = ge::DT_INT8;
    int64_t rank = 2;    // 2 for [M,K], 3 for [B,M,K]
    int64_t batch = 0;   // only read when rank == 3
    bool transA = false;
    bool transB = false;
    bool hasBias = false;
    bool expectSuccess = true;
};

struct X2PerGroupCsvLoadResult {
    std::vector<X2PerGroupCase> cases;
    std::vector<std::string> errors;
};

// Own case table on purpose: the shared CSV describes all quant modes and must not grow columns
// that only this one needs.
const X2PerGroupCsvLoadResult& GetCases()
{
    static const X2PerGroupCsvLoadResult result = []() {
        X2PerGroupCsvLoadResult res;
        const std::string casePath(ut_str::GetExeDirPath() + "../../../../" +
                                   "matmul/quant_batch_matmul_v3/tests/ut/op_host/"
                                   "test_quant_batch_matmul_v3_x2_pergroup.csv");
        std::ifstream csvData(casePath, std::ios::in);
        if (!csvData.is_open()) {
            res.errors.push_back("cannot open case file: " + casePath);
            return res;
        }
        constexpr size_t kExpectedCols = 13UL;
        std::string line;
        bool skipHeader = true;
        size_t lineNo = 0UL;
        while (std::getline(csvData, line)) {
            ++lineNo;
            const std::string trimLine = Trim(line);
            if (trimLine.empty() || trimLine[0] == '#') {
                continue;
            }
            if (skipHeader) {
                skipHeader = false;
                continue;
            }
            std::vector<std::string> col;
            SplitStr2Vec(line, ",", col);
            if (col.size() < kExpectedCols) {
                res.errors.push_back("invalid csv line " + std::to_string(lineNo) + ": expected " +
                                     std::to_string(kExpectedCols) + " columns, got " + std::to_string(col.size()));
                continue;
            }
            size_t idx = 0UL;
            X2PerGroupCase c;
            c.name = Trim(col[idx++]);
            c.m = stol(Trim(col[idx++]));
            c.k = stol(Trim(col[idx++]));
            c.n = stol(Trim(col[idx++]));
            c.g = stol(Trim(col[idx++]));
            c.x2Dtype = Trim(col[idx++]) == "INT4" ? ge::DT_INT4 : ge::DT_INT8;
            c.rank = stol(Trim(col[idx++]));
            c.batch = stol(Trim(col[idx++]));
            c.transA = stol(Trim(col[idx++])) != 0;
            c.transB = stol(Trim(col[idx++])) != 0;
            c.hasBias = stol(Trim(col[idx++])) != 0;
            c.expectSuccess = Trim(col[idx++]) == "TRUE";
            res.cases.push_back(c);
        }
        if (res.cases.empty()) {
            res.errors.push_back("no valid case loaded from: " + casePath);
        }
        return res;
    }();
    return result;
}

class X2PerGroupTilingTest : public testing::TestWithParam<X2PerGroupCase> {};

TEST_P(X2PerGroupTilingTest, RunTiling)
{
    const X2PerGroupCase& c = GetParam();
    const int64_t groupCnt = c.g > 0 ? (c.k + c.g - 1) / c.g : 1;
    const int64_t c0 = c.x2Dtype == ge::DT_INT4 ? 64 : 32;

    gert::StorageShape x1Shape;
    gert::StorageShape x2Shape;
    gert::StorageShape scaleShape;
    gert::StorageShape biasShape;
    gert::StorageShape outShape;

    // x1 stays ND; x2 is FRACTAL_NZ, which is the only weight layout this mode supports.
    if (c.rank == 3) {
        x1Shape.MutableOriginShape() = c.transA ? gert::Shape({c.batch, c.k, c.m}) :
                                                  gert::Shape({c.batch, c.m, c.k});
        x2Shape.MutableOriginShape() = c.transB ? gert::Shape({c.batch, c.n, c.k}) :
                                                  gert::Shape({c.batch, c.k, c.n});
        scaleShape.MutableStorageShape() = gert::Shape({c.batch, groupCnt, c.n});
        outShape.MutableOriginShape() = gert::Shape({c.batch, c.m, c.n});
    } else {
        x1Shape.MutableOriginShape() = c.transA ? gert::Shape({c.k, c.m}) : gert::Shape({c.m, c.k});
        x2Shape.MutableOriginShape() = c.transB ? gert::Shape({c.n, c.k}) : gert::Shape({c.k, c.n});
        scaleShape.MutableStorageShape() = gert::Shape({groupCnt, c.n});
        outShape.MutableOriginShape() = gert::Shape({c.m, c.n});
    }
    x1Shape.MutableStorageShape() = x1Shape.MutableOriginShape();
    x2Shape.MutableStorageShape() = TransNd2Nz(x2Shape.MutableOriginShape(), c0);
    scaleShape.MutableOriginShape() = scaleShape.MutableStorageShape();
    biasShape.MutableStorageShape() = gert::Shape({c.n});
    biasShape.MutableOriginShape() = biasShape.MutableStorageShape();
    outShape.MutableStorageShape() = outShape.MutableOriginShape();

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    string compileInfoStr;
    InitPlatformInfo(&platformInfo, compileInfoStr);

    string opType("QuantBatchMatmulV3");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);

    // tiling_parse fills compileInfo from the platform description; tiling reads it afterwards.
    QuantBatchMatmulV3CompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compileInfoStr.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
    ASSERT_NE(tilingParseFunc, nullptr);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto rawTilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(rawTilingData, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(6, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&x1Shape, &x2Shape, &scaleShape, nullptr,
                                    c.hasBias ? &biasShape : nullptr, nullptr})
                      .OutputShapes({&outShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, c.x2Dtype, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ)
                      .NodeInputTd(2, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_FLOAT16)},
                                  {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(c.transA)},
                                  {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(c.transB)},
                                  {"group_size",
                                   Ops::NN::AnyValue::CreateFrom<int64_t>(GROUP_SIZE_MN_PREFIX + c.g)}})
                      .DeterministicLevelInfo(0)
                      .TilingData(rawTilingData.get())
                      .Workspace(workspace)
                      .SetOpType(opType)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    // The faker keeps its own platform info object, so fill that one too before calling tiling.
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    string ctxCompileInfoStr;
    InitPlatformInfo(reinterpret_cast<fe::PlatFormInfos*>(tilingContext->GetPlatformInfo()), ctxCompileInfoStr);

    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    if (c.expectSuccess) {
        ASSERT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS) << "case: " << c.name;
        // Prove X2PerGroupTiling took the case and not another strategy. The quant mode is checked
        // rather than the tiling key, whose KERNELTYPE field carries a list index, not the macro value.
        const auto* tilingData = reinterpret_cast<const DequantBmm::QuantBatchMatmulV3BasicAPITilingData*>(
            tilingContext->GetRawTilingData()->GetData());
        ASSERT_NE(tilingData, nullptr);
        EXPECT_EQ(tilingData->params.x2QuantMode, static_cast<uint32_t>(optiling::BasicQuantMode::PERGROUP_MODE))
            << "case: " << c.name << " was taken by another strategy";
        EXPECT_EQ(tilingData->params.x1QuantMode, static_cast<uint32_t>(optiling::BasicQuantMode::DEFAULT));
        EXPECT_EQ(tilingData->matmulTiling.scaleKL1, 0U);
        EXPECT_EQ(tilingData->matmulTiling.nBufferNum, 0U);
        EXPECT_EQ(tilingData->matmulTiling.weightMustHitL2, 0U);
        // UB must hold both live blocks at once (design doc 5.4 "搬入一份 + 累加一份", itemized in 6.9):
        // the CV-shared block, half as tall, plus the AIV accumulator kept across all groups.
        const uint64_t baseM = tilingData->matmulTiling.baseM;
        const uint64_t baseN = tilingData->matmulTiling.baseN;
        EXPECT_LE(baseM / 2UL * baseN * 4UL + baseM * baseN * 4UL, UB_SIZE)
            << "case: " << c.name << " baseM " << baseM << " baseN " << baseN << " overflows UB";
    } else {
        ASSERT_NE(tilingFunc(tilingContext), ge::GRAPH_SUCCESS) << "case: " << c.name;
    }
}

TEST(X2PerGroupCsvTest, CaseTableLoads)
{
    const X2PerGroupCsvLoadResult& loaded = GetCases();
    EXPECT_TRUE(loaded.errors.empty()) << loaded.errors.front();
    EXPECT_FALSE(loaded.cases.empty());
}

TEST(X2PerGroupBoundaryTest, ChecksShapeProductBeforeMultiplication)
{
    X2PerGroupTiling tiling(nullptr);
    tiling.inputParams_.Reset();
    tiling.inputParams_.opName = "X2PerGroupBoundaryTest";
    QuantBatchMatmulV3Checker4MmadS8S4 checker(nullptr, tiling.inputParams_);
    EXPECT_TRUE(checker.CheckShapeInBoundary(gert::Shape({INT32_MAX, INT32_MAX, 2}), 0U));
    EXPECT_FALSE(checker.CheckShapeInBoundary(gert::Shape({INT32_MAX, INT32_MAX, 3}), 0U));
    EXPECT_FALSE(checker.CheckShapeInBoundary(gert::Shape({0, 64}), 0U));
    EXPECT_FALSE(checker.CheckShapeInBoundary(gert::Shape({-1, 64}), 0U));
}

TEST(X2PerGroupBoundaryTest, ChecksBatchProductsAndBroadcastBeforeMultiplication)
{
    X2PerGroupTiling tiling(nullptr);
    tiling.inputParams_.Reset();
    tiling.inputParams_.opName = "X2PerGroupBoundaryTest";
    EXPECT_EQ(tiling.GetBatchSize(gert::Shape({2, 3, 64, 128})), 6UL);
    EXPECT_EQ(tiling.GetBatchSize(gert::Shape({INT32_MAX, INT32_MAX, 5, 1, 1})), 0UL);
    EXPECT_EQ(tiling.GetBatchSize(gert::Shape({0, 64, 128})), 0UL);
    EXPECT_FALSE(tiling.InferOutBatchDim(gert::Shape({INT32_MAX, INT32_MAX, 1, 1, 1}),
                                        gert::Shape({1, 1, 5, 1, 1})));
    EXPECT_TRUE(tiling.InferOutBatchDim(gert::Shape({2, 1, 64, 128}), gert::Shape({1, 3, 128, 64})));
    EXPECT_EQ(tiling.inputParams_.batchC, 6UL);
}

TEST(X2PerGroupBoundaryTest, ChecksOutputProductWithoutSignedOverflowOrZeroDivision)
{
    X2PerGroupTiling tiling(nullptr);
    tiling.inputParams_.Reset();
    auto& input = tiling.inputParams_;
    input.mSize = static_cast<uint64_t>(INT64_MAX);
    input.nSize = 1UL;
    input.batchC = 1UL;
    EXPECT_TRUE(tiling.CheckOutputShapeAvailable());
    input.nSize = 2UL;
    EXPECT_FALSE(tiling.CheckOutputShapeAvailable());
    input.mSize = 1UL;
    input.nSize = 1UL;
    input.batchC = UINT64_MAX;
    EXPECT_FALSE(tiling.CheckOutputShapeAvailable());
    input.batchC = 0UL;
    EXPECT_FALSE(tiling.CheckOutputShapeAvailable());
    input.batchC = 1UL;
    input.nSize = 0UL;
    EXPECT_FALSE(tiling.CheckOutputShapeAvailable());
    input.nSize = 1UL;
    input.mSize = 0UL;
    EXPECT_FALSE(tiling.CheckOutputShapeAvailable());
}

TEST(X2PerGroupBoundaryTest, FusionLimitUsesUnsignedDimension)
{
    X2PerGroupTiling tiling(nullptr);
    tiling.inputParams_.Reset();
    tiling.inputParams_.opName = "X2PerGroupBoundaryTest";
    tiling.inputParams_.aDtype = ge::DT_INT8;
    const gert::Shape a({2, 64, 128});
    const gert::Shape b({128, 64});
    EXPECT_EQ(tiling.CheckFusionBatchA(a, b, nullptr, UINT64_MAX), 0);
    EXPECT_EQ(tiling.CheckFusionBatchA(a, b, nullptr, 128UL), 1);
}

struct X2PerGroupLoadCase {
    const char* name;
    uint64_t m, n, k, baseM, baseN, kAL1, kBL1;
    uint64_t batchA, batchB, batchC, l1Size, expectedLoadMode;
};

void CheckLoadMode(const X2PerGroupLoadCase& c, ge::DataType weightType, bool transB)
{
    SCOPED_TRACE(c.name);
    SCOPED_TRACE(static_cast<int>(weightType));
    SCOPED_TRACE(transB);
    X2PerGroupTiling tiling(nullptr);
    auto& input = tiling.inputParams_;
    input.Reset();
    input.aDtype = ge::DT_INT8;
    input.bDtype = weightType;
    input.transB = transB;
    input.mSize = c.m;
    input.nSize = c.n;
    input.kSize = c.k;
    input.groupSizeK = 128UL;
    input.batchA = c.batchA;
    input.batchB = c.batchB;
    input.batchC = c.batchC;
    tiling.aicoreParams_.aicNum = 16UL;
    tiling.aicoreParams_.l1Size = c.l1Size;
    tiling.basicTiling_.baseM = static_cast<uint32_t>(c.baseM);
    tiling.basicTiling_.baseN = static_cast<uint32_t>(c.baseN);
    tiling.basicTiling_.baseK = 64U;
    tiling.mCnt_ = (c.m + c.baseM - 1UL) / c.baseM;
    tiling.nCnt_ = (c.n + c.baseN - 1UL) / c.baseN;
    auto& mm = tiling.tilingData_.matmulTiling;
    mm.baseK = 64U;
    mm.kAL1 = static_cast<uint32_t>(c.kAL1);
    mm.kBL1 = static_cast<uint32_t>(c.kBL1);
    tiling.SelectKernelType();
    EXPECT_EQ(tiling.GetKernelType(), TPL_VEC_EPILOGUE_X2_PERGROUP);
    EXPECT_EQ(static_cast<uint64_t>(tiling.loadMode_), c.expectedLoadMode);
    EXPECT_EQ(tiling.tilingData_.adaptiveSlidingWin.reserved, c.expectedLoadMode);
    using namespace QuantBatchMatmulV3Arch35TilingKey;
    EXPECT_EQ(tiling.GetTilingKey(),
              GET_TPL_TILING_KEY(0UL, static_cast<uint64_t>(transB), TPL_WITH_BATCH,
                                 TPL_VEC_EPILOGUE_X2_PERGROUP, TPL_API_LEVEL_BASIC));
}

TEST(X2PerGroupLoadModeTest, PreservesModesWithPrimaryAAndWindowedB)
{
    // Keep A gates and non-B modes; B uses two A windows instead of complete A.
    const X2PerGroupLoadCase cases[] = {
        {"full_k", 64, 64, 512, 64, 64, 512, 512, 1, 1, 1, 1048576,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::FULL_K)},
        {"a_resident_before_full_k", 64, 2048, 512, 64, 64, 512, 512, 1, 1, 1, 1048576,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::A_FULL_LOAD)},
        {"a_resident_before_b_resident", 128, 4096, 512, 64, 256, 512, 512, 1, 1, 1, 1048576,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::A_FULL_LOAD)},
        {"a_resident_four_m_tiles", 128, 4096, 512, 32, 256, 512, 512, 1, 1, 1, 1048576,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::A_FULL_LOAD)},
        {"three_m_tiles_reuse_b", 192, 4096, 512, 64, 256, 128, 512, 1, 1, 1, 1048576,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::B_FULL_LOAD)},
        {"large_m_short_a_window", 1024, 512, 2048, 64, 256, 128, 2048, 1, 1, 1, 1048576,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::B_FULL_LOAD)},
        {"no_cross_m_reuse", 128, 256, 512, 64, 256, 128, 512, 1, 1, 1, 1048576,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::STREAMING)},
        {"invalid_a_window", 192, 4096, 512, 64, 256, 96, 512, 1, 1, 1, 1048576,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::STREAMING)},
        {"shared_b", 64, 64, 512, 64, 64, 512, 512, 32, 1, 32, 1048576,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::BROADCAST_REUSE)},
        {"shared_a", 64, 18, 512, 64, 64, 512, 512, 1, 32, 32, 1048576,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::BROADCAST_REUSE)},
        {"one_batch_per_core", 64, 64, 512, 64, 64, 512, 512, 16, 1, 16, 1048576,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::FULL_K)},
        {"k_tail", 64, 18, 513, 64, 64, 576, 576, 1, 1, 1, 1048576,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::FULL_K)},
        {"short_a_span", 64, 64, 512, 64, 64, 256, 512, 1, 1, 1, 1048576,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::STREAMING)},
        {"short_b_span_disables_b_resident", 128, 4096, 512, 64, 256, 512, 256, 1, 1, 1, 1048576,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::STREAMING)},
        {"short_span_disables_broadcast", 64, 64, 512, 64, 64, 256, 512, 32, 1, 32, 1048576,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::STREAMING)},
    };
    for (const auto& c : cases) {
        for (const auto weightType : {ge::DT_INT8, ge::DT_INT4}) {
            for (bool transB : {false, true}) {
                CheckLoadMode(c, weightType, transB);
            }
        }
    }
}

TEST(X2PerGroupLoadModeTest, PreservesL1CapacityBoundaries)
{
    const X2PerGroupLoadCase cases[] = {
        {"full_k_exact_fit", 64, 64, 512, 64, 64, 512, 512, 1, 1, 1, 135168,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::FULL_K)},
        {"full_k_one_byte_short", 64, 64, 512, 64, 64, 512, 512, 1, 1, 1, 135167,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::STREAMING)},
        {"a_resident_exact_fit", 64, 2048, 512, 64, 64, 512, 512, 1, 1, 1, 102400,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::A_FULL_LOAD)},
        {"a_resident_one_byte_short", 64, 2048, 512, 64, 64, 512, 512, 1, 1, 1, 102399,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::STREAMING)},
        {"b_resident_exact_fit", 128, 4096, 512, 64, 256, 64, 512, 1, 1, 1, 147456,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::B_FULL_LOAD)},
        {"b_resident_one_byte_short", 128, 4096, 512, 64, 256, 64, 512, 1, 1, 1, 147455,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::STREAMING)},
        {"broadcast_exact_fit", 64, 18, 512, 64, 64, 512, 512, 32, 1, 32, 67584,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::BROADCAST_REUSE)},
        {"broadcast_one_byte_short", 64, 18, 512, 64, 64, 512, 512, 32, 1, 32, 67583,
         static_cast<uint64_t>(Cmct::Gemm::X2PerGroupLoadMode::STREAMING)},
    };
    for (const auto& c : cases) {
        CheckLoadMode(c, ge::DT_INT8, false);
    }
}

TEST(X2PerGroupL1LayoutTest, PreservesAllLoadingModeOffsets)
{
    using Cmct::Gemm::X2PerGroupLoadMode;
    using Cmct::Gemm::Block::X2PerGroupL1Layout;
    using Cmct::Gemm::Block::X2PerGroupL1LayoutParams;
    struct Case {
        X2PerGroupLoadMode mode;
        uint64_t alignedM, aElements, bElements, bOffset, scaleOffset, bufferStride;
    };
    // INT4, N padding and a partial final K group. kAL1/kBL1 deliberately differ.
    const Case cases[] = {
        {X2PerGroupLoadMode::STREAMING, 64, 16384, 49152, 16384, 40960, 41600},
        {X2PerGroupLoadMode::FULL_K, 64, 34816, 73728, 34816, 71680, 74880},
        {X2PerGroupLoadMode::A_FULL_LOAD, 64, 34816, 73728, 34816, 71680, 40064},
        {X2PerGroupLoadMode::B_FULL_LOAD, 64, 16384, 73728, 32768, 69632, 16384},
        {X2PerGroupLoadMode::BROADCAST_REUSE, 64, 34816, 73728, 34816, 71680, 74880},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(static_cast<int>(c.mode));
        const X2PerGroupL1LayoutParams params{128, 513, 64, 80, 256, 384, 5, 32, 64, 2, false, c.mode};
        const auto layout = X2PerGroupL1Layout::Calculate(params);
        EXPECT_EQ(layout.alignedM, c.alignedM);
        EXPECT_EQ(layout.alignedN, 80UL);
        EXPECT_EQ(layout.aElements, c.aElements);
        EXPECT_EQ(layout.bElements, c.bElements);
        EXPECT_EQ(layout.bOffset, c.bOffset);
        EXPECT_EQ(layout.scaleOffset, c.scaleOffset);
        EXPECT_EQ(layout.bufferStride, c.bufferStride);
    }
}

TEST(X2PerGroupL1LayoutTest, PreservesWeightPackingAndTransposePitch)
{
    using Cmct::Gemm::X2PerGroupLoadMode;
    using Cmct::Gemm::Block::X2PerGroupL1Layout;
    using Cmct::Gemm::Block::X2PerGroupL1LayoutParams;
    X2PerGroupL1LayoutParams params{128, 513, 64, 80, 256, 384, 5, 32, 64, 2, true,
                                  X2PerGroupLoadMode::FULL_K};
    auto layout = X2PerGroupL1Layout::Calculate(params);
    EXPECT_EQ(layout.bElements, 46080UL);
    EXPECT_EQ(layout.scaleOffset, 57856UL);
    EXPECT_EQ(layout.bufferStride, 61056UL);
    params.loadMode = X2PerGroupLoadMode::STREAMING;
    layout = X2PerGroupL1Layout::Calculate(params);
    EXPECT_EQ(layout.bElements, 30720UL);
    EXPECT_EQ(layout.scaleOffset, 31744UL);
    EXPECT_EQ(layout.bufferStride, 32384UL);
    params.transB = false;
    params.bC0 = 32UL;
    params.elementsPerByte = 1UL;
    params.loadMode = X2PerGroupLoadMode::FULL_K;
    layout = X2PerGroupL1Layout::Calculate(params);
    EXPECT_EQ(layout.bElements, 52224UL);
    EXPECT_EQ(layout.scaleOffset, 87040UL);
    EXPECT_EQ(layout.bufferStride, 90240UL);
}

INSTANTIATE_TEST_SUITE_P(QBMMV3X2PerGroup, X2PerGroupTilingTest, testing::ValuesIn(GetCases().cases),
                         [](const testing::TestParamInfo<X2PerGroupCase>& info) {
                             return info.param.name;
                         });
}   // namespace
