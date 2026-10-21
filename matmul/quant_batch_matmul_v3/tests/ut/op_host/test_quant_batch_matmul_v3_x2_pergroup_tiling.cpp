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
#include "../../../op_kernel/arch35/quant_batch_matmul_v3_tiling_data.h"
#include "matmul/common/cmct/utils/qbmm_x2_pergroup_config.h"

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
        // Cover reuse/fallback and the capacity boundary where two A copies
        // do not fit but one resident A plus two B/scale windows still fits.
        for (bool transB : {false, true}) {
            const std::string suffix = transB ? "_t1" : "_t0";
            res.cases.push_back({"a_full_reuse" + suffix, 35, 2048, 13056, 128,
                                 ge::DT_INT4, 2, 0, false, transB, false, true});
            res.cases.push_back({"a_full_single_a_budget" + suffix, 35, 3072, 13056, 128,
                                 ge::DT_INT4, 2, 0, false, transB, false, true});
            res.cases.push_back({"a_full_over_budget_fallback" + suffix, 35, 3200, 13056, 128,
                                 ge::DT_INT4, 2, 0, false, transB, false, true});
            res.cases.push_back({"a_full_no_n_reuse" + suffix, 35, 2048, 2048, 128,
                                 ge::DT_INT4, 2, 0, false, transB, false, true});
            res.cases.push_back({"a_full_two_m_tiles" + suffix, 128, 2048, 13056, 128,
                                 ge::DT_INT4, 2, 0, false, transB, false, true});
            res.cases.push_back({"a_full_four_m_tiles" + suffix, 256, 2048, 13056, 128,
                                 ge::DT_INT4, 2, 0, false, transB, false, true});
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
                      .NodeInputTd(4, c.x2Dtype == ge::DT_INT4 ? ge::DT_FLOAT16 : ge::DT_FLOAT,
                                   ge::FORMAT_ND, ge::FORMAT_ND)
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
        const uint64_t baseM = tilingData->matmulTiling.baseM;
        const uint64_t baseN = tilingData->matmulTiling.baseN;
        const uint64_t baseK = tilingData->matmulTiling.baseK;
        const uint64_t mCnt = (c.m + baseM - 1UL) / baseM;
        const uint64_t nCnt = (c.n + baseN - 1UL) / baseN;
        const uint64_t batchCnt = c.rank == 3 ? static_cast<uint64_t>(c.batch) : 1UL;
        const uint64_t tailBlockCnt = (batchCnt * mCnt * nCnt) % 16UL;
        const uint64_t mTailTile = tilingData->adaptiveSlidingWin.mTailTile;
        const uint64_t nTailTile = tilingData->adaptiveSlidingWin.nTailTile;
        EXPECT_GE(mTailTile, 1UL);
        EXPECT_GE(nTailTile, 1UL);
        if (tailBlockCnt == 0UL) {
            EXPECT_EQ(mTailTile * nTailTile, 1UL);
        } else {
            EXPECT_LE(tailBlockCnt * mTailTile * nTailTile, 16UL);
        }
        if (nTailTile > 1UL) {
            EXPECT_EQ((baseN / nTailTile) % static_cast<uint64_t>(c0), 0UL);
        }
        const bool fullM = c.x2Dtype == ge::DT_INT4;
        const uint64_t computeM = fullM ? baseM : baseM / 2UL;
        const uint64_t asyncOutputFactor =
            fullM && QBMM_X2_PERGROUP_ASYNC_STORE ? 2UL : 0UL;
        const uint64_t ubFactor = fullM ? 12UL + asyncOutputFactor : 14UL;
        const uint64_t biasBytes = c.hasBias ? baseN * sizeof(float) : 0UL;
        EXPECT_LE(ubFactor * computeM * baseN + biasBytes, UB_SIZE)
            << "case: " << c.name << " overflows UB";
        EXPECT_EQ(baseM % (fullM ? 16UL : 32UL), 0UL);
        EXPECT_LE(baseM, 256UL);
        ASSERT_GT(baseK, 0UL);
        EXPECT_EQ(baseK % 64UL, 0UL);
        EXPECT_EQ(static_cast<uint64_t>(c.g) % baseK, 0UL);
        // Each L0A/L0B input occupies one half of its 64 KiB allocation.
        EXPECT_LE(computeM * baseK, 65536UL / 2UL)
            << "case: " << c.name << " overflows L0A ping/pong";
        const uint64_t weightElementsPerByte = fullM ? 2UL : 1UL;
        EXPECT_LE(baseN * baseK / weightElementsPerByte, 65536UL / 2UL)
            << "case: " << c.name << " overflows L0B ping/pong";
        const uint64_t cBytes = computeM * baseN * sizeof(int32_t);
        const uint64_t cBuffers = tilingData->matmulTiling.dbL0C == 2U ? 2UL : 1UL;
        EXPECT_LE(cBytes * cBuffers, 262144UL)
            << "case: " << c.name << " overflows L0C";
        if (cBuffers == 2UL) {
            EXPECT_LT(cBytes * cBuffers, 262144UL);
        }
        if (fullM) {
            const auto align = [](uint64_t value, uint64_t unit) { return (value + unit - 1UL) / unit * unit; };
            const uint64_t aBytes = align(baseM, 16UL) * align(c.k, 32UL);
            const uint64_t bBytes = align(baseN, c.transB ? 16UL : 64UL) * align(c.k, 64UL) / 2UL;
            const uint64_t scaleOffset = align(align(aBytes, 32UL) + bBytes, 32UL);
            const uint64_t fullSlotBytes = align(scaleOffset + groupCnt * align(baseN, 16UL) * 8UL, 32UL);
            const bool aFullLoad = QBMM_X2_PERGROUP_A_FULL_LOAD && (c.rank == 2 || c.batch == 1) &&
                                   (mCnt == 1UL || mCnt == 2UL || mCnt == 4UL) &&
                                   16UL >= mCnt && 16UL % mCnt == 0UL && nCnt > 16UL / mCnt &&
                                   aBytes <= 256UL * 1024UL && aBytes <= 1048576UL / 2UL &&
                                   aBytes + (fullSlotBytes - aBytes) * 2UL <= 1048576UL;
            if (aFullLoad) {
                EXPECT_EQ(mTailTile, 1UL) << "A-full-load must keep one resident M tile per core";
            }
            const auto& mm = tilingData->matmulTiling;
            if ((aFullLoad || fullSlotBytes * 2UL <= 1048576UL) &&
                static_cast<uint64_t>(c.n) <= 0xFFFFFFFFUL / 8UL) {
                EXPECT_EQ(mm.kAL1, align(c.k, baseK)) << "case: " << c.name << " must select full K";
                EXPECT_EQ(mm.kBL1, mm.kAL1);
                EXPECT_EQ(mm.scaleKL1, groupCnt);
            } else {
                // The streaming fallback retains only one scale row per slot.
                const uint64_t streamSlotBytes = align(
                    align(baseM * align(mm.kAL1, 32UL), 32UL) +
                    align(baseN, 16UL) * align(mm.kBL1, 64UL) / 2UL, 32UL) + align(baseN, 16UL) * 8UL;
                EXPECT_LE(streamSlotBytes * 2UL, 1048576UL) << "case: " << c.name << " overflows streaming L1";
            }
        }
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

INSTANTIATE_TEST_SUITE_P(QBMMV3X2PerGroup, X2PerGroupTilingTest, testing::ValuesIn(GetCases().cases),
                         [](const testing::TestParamInfo<X2PerGroupCase>& info) {
                             return info.param.name;
                         });
}   // namespace
