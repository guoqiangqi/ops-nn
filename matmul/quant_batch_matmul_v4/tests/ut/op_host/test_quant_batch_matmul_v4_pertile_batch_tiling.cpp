/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "ut_op_util.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"
#include "../../../op_host/op_tiling/quant_batch_matmul_v4_compile_info.h"
#include "ut_string_utils.h"

using namespace ut_str;
using namespace ge;
using namespace ut_util;

namespace {

struct PertileBatchCase {
    std::string caseName;
    std::vector<int64_t> x1Dims;
    std::vector<int64_t> x2Dims;
    std::vector<int64_t> pertokenDims;
    std::vector<int64_t> scaleDims;
    ge::graphStatus expectedResult;
    uint64_t expectedTilingKey;
    uint32_t expectedBlockDim;
    bool checkTilingMeta;
};

struct PertileBatchCaseResult {
    ge::graphStatus result = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint32_t numBlocks = 0;
};

class TestQuantBatchMatmulV4PertileBatchTiling : public testing::TestWithParam<PertileBatchCase> {};

static std::vector<PertileBatchCase> GetParams()
{
    std::vector<PertileBatchCase> params;
    const std::string rootPath(ut_str::GetExeDirPath() + "../../../../");
    const std::string casePath(rootPath + "matmul/quant_batch_matmul_v4/tests/ut/op_host/"
                                          "test_quant_batch_matmul_v4_pertile_batch_tiling.csv");
    std::ifstream csvData(casePath, std::ios::in);
    if (!csvData.is_open()) {
        std::cout << "cannot open case file " << casePath << ", maybe not exist" << std::endl;
        return params;
    }

    std::string line;
    bool skipHeader = true;
    while (std::getline(csvData, line)) {
        line = Trim(line);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        if (skipHeader) {
            skipHeader = false;
            continue;
        }

        std::vector<std::string> cols;
        SplitStr2Vec(line, ",", cols);
        if (cols.size() < 9UL) {
            continue;
        }
        PertileBatchCase param;
        size_t idx = 0;
        param.caseName = Trim(cols[idx++]);
        param.x1Dims = ParseInt64Vec(cols[idx++]);
        param.x2Dims = ParseInt64Vec(cols[idx++]);
        param.pertokenDims = ParseInt64Vec(cols[idx++]);
        param.scaleDims = ParseInt64Vec(cols[idx++]);
        param.expectedResult = ParseGraphStatus(cols[idx++]);
        param.expectedTilingKey = std::stoull(Trim(cols[idx++]));
        param.expectedBlockDim = static_cast<uint32_t>(std::stoul(Trim(cols[idx++])));
        param.checkTilingMeta = ParseBool(cols[idx++]);
        params.push_back(param);
    }
    return params;
}

static PertileBatchCaseResult RunPertileBatchCase(const PertileBatchCase& param)
{
    PertileBatchCaseResult caseResult;
    const int64_t groupSize = 4303356032LL; // groupSizeM=1, groupSizeK=128, groupSizeN=128

    auto x1Shape = MakeStorageShape(param.x1Dims);
    auto x2Shape = MakeStorageShape(param.x2Dims);
    auto pertokenShape = MakeStorageShape(param.pertokenDims);
    auto scaleShape = MakeStorageShape(param.scaleDims);

    const int64_t batch = param.x1Dims[0];
    const int64_t m = param.x1Dims[param.x1Dims.size() - 2UL];
    const int64_t n = param.x2Dims[param.x2Dims.size() - 2UL];
    gert::StorageShape outputShape({batch, m, n}, {batch, m, n});

    const std::string compileInfoStr = R"({
        "hardware_info" : {
            "BT_SIZE" : 4096,
            "load3d_constraints" : "unknown",
            "Intrinsic_fix_pipe_l0c2out" : true,
            "Intrinsic_data_move_l12ub" : false,
            "Intrinsic_data_move_l0c2ub" : false,
            "Intrinsic_data_move_l12bt" : true,
            "Intrinsic_data_move_out2l1_nd2nz" : true,
            "UB_SIZE" : 253952,
            "L2_SIZE" : 134217728,
            "L1_SIZE" : 524288,
            "L0A_SIZE" : 65536,
            "L0B_SIZE" : 65536,
            "L0C_SIZE" : 262144,
            "CORE_NUM" : 32,
            "cube_core_cnt": 32,
            "vector_core_cnt": 64,
            "core_type_list": "CubeCore,VectorCore",
            "socVersion" : "Ascend950",
            "NpuArch" : "3510"
        }})";

    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> version;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics, version);
    aicoreSpec["cube_freq"] = "1650";

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::QuantBatchMatmulV4CompileInfo compileInfo;

    auto kernelHold = gert::KernelRunContextFaker()
                          .KernelIONum(2, 1)
                          .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
                          .Outputs({&compileInfo})
                          .Build();

    const std::string opType("QuantBatchMatmulV4");
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    if (opImpl == nullptr) {
        return caseResult;
    }

    auto rawTilingData = gert::TilingData::CreateCap(4096);
    if (rawTilingData == nullptr) {
        return caseResult;
    }
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(10, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&x1Shape, &x2Shape, nullptr, &pertokenShape, &scaleShape, nullptr, nullptr, nullptr,
                                    nullptr, nullptr})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(groupSize)},
                                  {"compute_type", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(groupSize)}})
                      .TilingData(rawTilingData.get())
                      .Workspace(workspace)
                      .SetOpType(opType)
                      .Build();

    auto* tilingContext = holder.GetContext<gert::TilingContext>();
    if (tilingContext == nullptr || tilingContext->GetPlatformInfo() == nullptr) {
        return caseResult;
    }
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", version);

    if (opImpl->tiling_parse == nullptr || opImpl->tiling == nullptr) {
        return caseResult;
    }
    if (opImpl->tiling_parse(kernelHold.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        return caseResult;
    }
    caseResult.result = opImpl->tiling(tilingContext);
    if (caseResult.result == ge::GRAPH_SUCCESS) {
        caseResult.tilingKey = tilingContext->GetTilingKey();
        caseResult.numBlocks = tilingContext->GetBlockDim();
    }
    return caseResult;
}

TEST_P(TestQuantBatchMatmulV4PertileBatchTiling, CheckBatchValidInPertileMode)
{
    const auto& param = GetParam();
    const auto result = RunPertileBatchCase(param);
    ASSERT_EQ(result.result, param.expectedResult) << "case=" << param.caseName;
    if (param.checkTilingMeta) {
        ASSERT_EQ(result.tilingKey, param.expectedTilingKey) << "case=" << param.caseName;
        ASSERT_EQ(result.numBlocks, param.expectedBlockDim) << "case=" << param.caseName;
    }
}

INSTANTIATE_TEST_CASE_P(MM, TestQuantBatchMatmulV4PertileBatchTiling, testing::ValuesIn(GetParams()));
} // namespace
