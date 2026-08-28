/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_quant_batch_matmul_v4_regbase_coverage_tiling.cpp
 * \brief Coverage-focused UT for quant_batch_matmul_v4_reg_base_tiling.cpp (arch35)
 *
 * Targets uncovered branches in:
 *   - GetBubTilingA8W4: transB && weightNz branch, nBl1Size <= alignSize branch
 *   - GetBubTilingA8W4BySize: default path (large BL1 exceeding MTE2_MIN_LOAD_SIZE_V100)
 *   - GetBubSize: isWeightNz branch (VF_MASK_SIZE)
 *   - GetGroupNumBub: EXTRA_GROUP_NUM branch
 */

#include <gtest/gtest.h>
#include <stdlib.h>

#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

#include "log/log.h"

#include "op_host/tiling_templates_registry.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "kernel_run_context_faker.h"
#include "../../../op_host/op_tiling/arch35/quant_batch_matmul_v4_tiling.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"
#include "../../../../common/op_host/math_util.h"
#include "ut_string_utils.h"

using namespace ut_str;
using namespace std;
using namespace ge;
using namespace ut_util;
using namespace optiling;

namespace {

struct RegbaseCovCase {
    std::string caseName;
    std::string socVersion;
    int64_t m;
    int64_t k;
    int64_t n;
    int64_t transA;
    int64_t transB;
    int64_t groupSize;
    ge::Format x1Format;
    ge::Format x2Format;
    ge::DataType x1Dtype;
    ge::DataType x2Dtype;
    bool hasBias;
    ge::DataType biasDtype;
    bool hasX1Scale;
    ge::DataType x1ScaleDtype;
    bool hasX2Scale;
    ge::DataType x2ScaleDtype;
    bool hasYScale;
    ge::DataType yScaleDtype;
    bool hasYOffset;
    ge::DataType yOffsetDtype;
    ge::DataType yDtype;
    uint32_t aicNum;
    uint32_t aivNum;
    int64_t overrideWeightK;
    std::string targetPath;
};

struct RegbaseCovResult {
    ge::graphStatus result = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
};

constexpr int64_t PACKED_FP4_PER_FLOAT32 = 8;

RegbaseCovResult RunRegbaseCovCase(const RegbaseCovCase& tc)
{
    RegbaseCovResult ret;
    std::cout << "  [run] " << tc.caseName << "  target: " << tc.targetPath << std::endl;

    int64_t weightK = tc.k;
    int64_t weightN = tc.n;
    if (tc.x2Dtype == ge::DT_FLOAT) {
        if (tc.transB) {
            weightK /= PACKED_FP4_PER_FLOAT32;
        } else {
            weightN /= PACKED_FP4_PER_FLOAT32;
        }
    }
    if (tc.overrideWeightK > 0) {
        weightK = tc.overrideWeightK;
    }

    int64_t k0 = tc.transB ? (tc.x2Dtype == ge::DT_FLOAT ? 4 : 32) : 16;
    int64_t n0 = tc.transB ? 16 : (tc.x2Dtype == ge::DT_FLOAT ? 4 : 32);
    int64_t k1 = ops::CeilDiv(weightK, k0);
    int64_t n1 = ops::CeilDiv(weightN, n0);

    std::string compileInfoStr = R"({
         "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "0",
                           "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l12bt": true,
                           "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                           "UB_SIZE": 196352, "L2_SIZE": 33554432, "L1_SIZE": 524032,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": aicNum,
                           "cube_core_cnt": aicNum, "vector_core_cnt": aivNum, "core_type_list": "CubeCore,VectorCore"}
                            })";

    gert::StorageShape x1Shape;
    gert::StorageShape x2Shape;
    gert::StorageShape biasShape;
    gert::StorageShape x1ScaleShape;
    gert::StorageShape x2ScaleShape;
    gert::StorageShape yScaleShape;
    gert::StorageShape outputShape({tc.m, tc.n}, {tc.m, tc.n});

    if (tc.transA) {
        x1Shape.MutableStorageShape() = gert::Shape({tc.k, tc.m});
    } else {
        x1Shape.MutableStorageShape() = gert::Shape({tc.m, tc.k});
    }
    x1Shape.MutableOriginShape() = x1Shape.MutableStorageShape();

    if (tc.x2Format == ge::FORMAT_ND) {
        if (tc.transB) {
            x2Shape.MutableStorageShape() = gert::Shape({weightN, weightK});
        } else {
            x2Shape.MutableStorageShape() = gert::Shape({weightK, weightN});
        }
        x2Shape.MutableOriginShape() = x2Shape.MutableStorageShape();
    } else {
        if (tc.transB) {
            x2Shape.MutableOriginShape() = gert::Shape({weightN, weightK});
            x2Shape.MutableStorageShape() = gert::Shape({k1, n1, n0, k0});
        } else {
            x2Shape.MutableOriginShape() = gert::Shape({weightK, weightN});
            x2Shape.MutableStorageShape() = gert::Shape({n1, k1, k0, n0});
        }
    }

    biasShape.MutableOriginShape() = gert::Shape({1, tc.n});
    biasShape.MutableStorageShape() = gert::Shape({1, tc.n});

    int64_t groupSize = tc.groupSize;
    if (groupSize > 0) {
        int64_t groupNum = (tc.k + groupSize - 1) / groupSize;
        bool isMx = (tc.x1ScaleDtype == ge::DT_FLOAT8_E8M0 || tc.x2ScaleDtype == ge::DT_FLOAT8_E8M0);
        int64_t mxScaleGroupNum = (tc.k + 63) / 64;
        if (tc.hasX1Scale) {
            x1ScaleShape.MutableStorageShape() = isMx ? gert::Shape({tc.m, mxScaleGroupNum, 2}) :
                                                        gert::Shape({tc.m, groupNum});
        }
        if (tc.hasX2Scale) {
            if (isMx) {
                x2ScaleShape.MutableStorageShape() = tc.transB ? gert::Shape({tc.n, mxScaleGroupNum, 2}) :
                                                                 gert::Shape({tc.n, mxScaleGroupNum, 2});
            } else {
                if (tc.transB) {
                    x2ScaleShape.MutableStorageShape() = gert::Shape({tc.n, groupNum});
                } else {
                    x2ScaleShape.MutableStorageShape() = gert::Shape({groupNum, tc.n});
                }
            }
        }
    } else if (groupSize < 0) {
        x2ScaleShape.MutableStorageShape() = gert::Shape({tc.n});
    } else {
        x2ScaleShape.MutableStorageShape() = gert::Shape({1});
    }
    yScaleShape.MutableStorageShape() = gert::Shape({1, tc.n});

    x2ScaleShape.MutableOriginShape() = x2ScaleShape.MutableStorageShape();

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> version;
    compileInfoStr = compileInfoStr.replace(compileInfoStr.find("aicNum"), 6, to_string(tc.aicNum));
    compileInfoStr = compileInfoStr.replace(compileInfoStr.find("aicNum"), 6, to_string(tc.aicNum));
    compileInfoStr = compileInfoStr.replace(compileInfoStr.find("aivNum"), 6, to_string(tc.aivNum));
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics, version);
    aicoreSpec["cube_freq"] = "1800";

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    QuantBatchMatmulV4CompileInfo compileInfo;

    auto kernelHold = gert::KernelRunContextFaker()
                          .KernelIONum(2, 1)
                          .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
                          .Outputs({&compileInfo})
                          .Build();

    const std::string opType("QuantBatchMatmulV4");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    if (opImpl == nullptr) {
        return ret;
    }
    auto rawTilingData = gert::TilingData::CreateCap(4096);
    if (rawTilingData == nullptr) {
        return ret;
    }
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(10, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&x1Shape, &x2Shape, tc.hasBias ? &biasShape : nullptr,
                                    tc.hasX1Scale ? &x1ScaleShape : nullptr, tc.hasX2Scale ? &x2ScaleShape : nullptr,
                                    tc.hasYScale ? &yScaleShape : nullptr, nullptr, nullptr, nullptr, nullptr})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, tc.x1Dtype, tc.x1Format, tc.x1Format)
                      .NodeInputTd(1, tc.x2Dtype, tc.x2Format, tc.x2Format)
                      .NodeInputTd(2, tc.biasDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, tc.x1ScaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, tc.x2ScaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, tc.yScaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, tc.yOffsetDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, tc.yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(groupSize)},
                                  {"compute_type", Ops::NN::AnyValue::CreateFrom<bool>(groupSize)},
                                  {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(tc.transA)},
                                  {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(tc.transB)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(groupSize)}})
                      .TilingData(rawTilingData.get())
                      .Workspace(workspace)
                      .SetOpType(opType)
                      .Build();

    auto tilingContext = holder.GetContext<gert::TilingContext>();
    if (tilingContext == nullptr || tilingContext->GetPlatformInfo() == nullptr) {
        return ret;
    }
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", version);

    if (opImpl->tiling_parse == nullptr || opImpl->tiling == nullptr) {
        return ret;
    }
    if (opImpl->tiling_parse(kernelHold.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ret.result = opImpl->tiling(tilingContext);
    if (ret.result == ge::GRAPH_SUCCESS) {
        ret.tilingKey = tilingContext->GetTilingKey();
        ret.blockDim = tilingContext->GetBlockDim();
    }
    return ret;
}

std::vector<RegbaseCovCase> BuildCoverageCases()
{
    std::vector<RegbaseCovCase> cases;

    // === Group 1: MX NZ with large K (target: B1BufferNum==4, transB && weightNz branch in GetBubTilingA8W4) ===
    // stepKMax = CeilDiv(K, baseK) >= 4 => B1BufferNum = 4, triggering the transB && weightNz path
    cases.push_back({"cov-mx-nz-largeK-1",
                     "Ascend950",
                     128,
                     1024,
                     128,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_FRACTAL_NZ,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4: transB && weightNz, B1BufferNum==4"});

    cases.push_back({"cov-mx-nz-largeK-2",
                     "Ascend950",
                     128,
                     2048,
                     128,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_FRACTAL_NZ,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     true,
                     ge::DT_BF16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4: transB && weightNz, B1BufferNum==4, kBl1 > alignSize"});

    cases.push_back({"cov-mx-nz-largeK-3",
                     "Ascend950",
                     128,
                     4096,
                     128,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_FRACTAL_NZ,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     false,
                     ge::DT_FLOAT,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4: transB && weightNz, B1BufferNum==4, no yScale"});

    cases.push_back({"cov-mx-nz-largeK-smallN",
                     "Ascend950",
                     128,
                     1024,
                     64,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_FRACTAL_NZ,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4: transB && weightNz, small N => kBl1 <= alignSize path"});

    // === Group 2: MX ND with various shapes (target: B1BufferNum==4, nBl1Size <= alignSize) ===
    cases.push_back({"cov-mx-nd-smallN-1",
                     "Ascend950",
                     16,
                     1024,
                     32,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_ND,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4: B1BufferNum==4, nBl1Size <= alignSize (BLOCK_CUBE=16)"});

    cases.push_back({"cov-mx-nd-smallN-2",
                     "Ascend950",
                     16,
                     2048,
                     32,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_ND,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4: B1BufferNum==4, nBl1Size <= alignSize, larger K"});

    cases.push_back({"cov-mx-nd-medium-1",
                     "Ascend950",
                     128,
                     512,
                     256,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_ND,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4: B1BufferNum==4, nBl1Size > alignSize"});

    // === Group 3: PerGroup ND with large shapes (target: GetBubTilingA8W4BySize default path) ===
    // B1BufferNum != 4 AND nBl1Size * kBl1Size > MTE2_MIN_LOAD_SIZE_V100 (32768)
    cases.push_back({"cov-pg-nd-largeN-1",
                     "Ascend950",
                     16,
                     768,
                     8192,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_ND,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     false,
                     ge::DT_FLOAT,
                     true,
                     ge::DT_BF16,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4BySize: default path, large N for BL1 > MTE2_MIN_LOAD_SIZE"});

    cases.push_back({"cov-pg-nd-largeN-2",
                     "Ascend950",
                     128,
                     768,
                     8192,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_ND,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     false,
                     ge::DT_FLOAT,
                     true,
                     ge::DT_BF16,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4BySize: default path, large M and N"});

    cases.push_back({"cov-pg-nd-largeN-3",
                     "Ascend950",
                     128,
                     768,
                     16384,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_ND,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     false,
                     ge::DT_FLOAT,
                     true,
                     ge::DT_BF16,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4BySize: default path, very large N"});

    cases.push_back({"cov-pg-nd-largeN-4",
                     "Ascend950",
                     16,
                     768,
                     16384,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_ND,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     false,
                     ge::DT_FLOAT,
                     true,
                     ge::DT_FLOAT16,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4BySize: default path, FP16 x2Scale"});

    // === Group 4: MX ND with medium shapes (target: various B1BufferNum paths) ===
    cases.push_back({"cov-mx-nd-medium-2",
                     "Ascend950",
                     128,
                     256,
                     128,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_ND,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4BySize: B1BufferNum != 4, small BL1 (early return)"});

    cases.push_back({"cov-mx-nd-medium-3",
                     "Ascend950",
                     128,
                     512,
                     512,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_ND,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_FLOAT16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4: B1BufferNum==4 or !=4, FP16 output"});

    // === Group 5: MX NZ with various shapes (target: different GetBubTilingA8W4 branches) ===
    cases.push_back({"cov-mx-nz-smallK",
                     "Ascend950",
                     128,
                     256,
                     128,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_FRACTAL_NZ,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4BySize: MX NZ, small K, B1BufferNum != 4"});

    cases.push_back({"cov-mx-nz-mediumK",
                     "Ascend950",
                     128,
                     512,
                     128,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_FRACTAL_NZ,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4: MX NZ, medium K, B1BufferNum==4"});

    // === Group 6: PerGroup NZ (target: GetBubSize with isWeightNz=true, B1BufferNum paths) ===
    cases.push_back({"cov-pg-nz-large-1",
                     "Ascend950",
                     848,
                     640,
                     896,
                     0,
                     0,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_FRACTAL_NZ,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     false,
                     ge::DT_FLOAT,
                     true,
                     ge::DT_BF16,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubSize: isWeightNz=true (PerGroup NZ)"});

    cases.push_back({"cov-pg-nz-large-2",
                     "Ascend950",
                     96,
                     8960,
                     8384,
                     0,
                     0,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_FRACTAL_NZ,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     false,
                     ge::DT_FLOAT,
                     true,
                     ge::DT_BF16,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubSize: isWeightNz=true, large K and N"});

    cases.push_back({"cov-pg-nz-large-3",
                     "Ascend950",
                     176,
                     64,
                     128,
                     0,
                     0,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_FRACTAL_NZ,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     false,
                     ge::DT_FLOAT,
                     true,
                     ge::DT_BF16,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4: PerGroup NZ, B1BufferNum==4, nBl1Size <= alignSize"});

    // === Group 7: MX ND with FP32 packed weight (target: additional code path coverage) ===
    cases.push_back({"cov-mx-nd-packedfp32-1",
                     "Ascend950",
                     128,
                     1024,
                     128,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_ND,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT,
                     false,
                     ge::DT_FLOAT16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4: MX ND, packed FP32 weight, B1BufferNum==4"});

    cases.push_back({"cov-mx-nz-packedfp32-1",
                     "Ascend950",
                     128,
                     1024,
                     128,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_FRACTAL_NZ,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT,
                     false,
                     ge::DT_FLOAT16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4: MX NZ, packed FP32 weight, B1BufferNum==4"});

    // === Group 8: MX NZ with large M and K (target: transB && weightNz with kBl1 > alignSize) ===
    cases.push_back({"cov-mx-nz-largeMK-1",
                     "Ascend950",
                     944,
                     7680,
                     256,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_FRACTAL_NZ,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     true,
                     ge::DT_BF16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4: transB && weightNz, large MK, kBl1 > alignSize"});

    cases.push_back({"cov-mx-nz-largeMK-2",
                     "Ascend950",
                     736,
                     1536,
                     2800,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_FRACTAL_NZ,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     true,
                     ge::DT_BF16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4: transB && weightNz, large MK, kBl1 > alignSize variant"});

    // === Group 9: MX ND with very large shapes (target: GetBubTilingA8W4BySize default path via UB overflow) ===
    cases.push_back({"cov-mx-nd-verylarge-1",
                     "Ascend950",
                     128,
                     768,
                     8192,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_ND,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4BySize: MX ND, large N, default path"});

    // === Group 9b: PerGroup ND with K=544 (stepKMax=3, B1BufferNum=2, stepKb=2 possible) ===
    cases.push_back({"cov-pg-nd-K544-1",
                     "Ascend950",
                     16,
                     544,
                     8192,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_ND,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     false,
                     ge::DT_FLOAT,
                     true,
                     ge::DT_BF16,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4BySize: K=544, B1BufferNum=2, stepKb=2 => BL1 > MTE2_MIN"});

    cases.push_back({"cov-pg-nd-K544-2",
                     "Ascend950",
                     128,
                     544,
                     8192,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_ND,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     false,
                     ge::DT_FLOAT,
                     true,
                     ge::DT_BF16,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4BySize: K=544, large M, B1BufferNum=2"});

    // === Group 9c: PerGroup ND with K=416 (stepKMax=2, B1BufferNum=2, stepKb=1) ===
    cases.push_back({"cov-pg-nd-K416-1",
                     "Ascend950",
                     16,
                     416,
                     16384,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_ND,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     false,
                     ge::DT_FLOAT,
                     true,
                     ge::DT_BF16,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4BySize: K=416, B1BufferNum=2, early return or default"});

    // === Group 9d: MX ND with very large N (target: UB overflow in GetBubSize) ===
    cases.push_back({"cov-mx-nd-verylargeN-1",
                     "Ascend950",
                     128,
                     768,
                     32768,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_ND,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4BySize: MX ND, very large N, UB overflow"});

    // === Group 10: Single core (target: edge cases with small shapes) ===
    cases.push_back({"cov-mx-nd-singlecore",
                     "Ascend950",
                     128,
                     1024,
                     128,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_ND,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     1,
                     2,
                     0,
                     "GetBubTilingA8W4: single core, B1BufferNum==4"});

    cases.push_back({"cov-mx-nz-singlecore",
                     "Ascend950",
                     128,
                     1024,
                     128,
                     0,
                     1,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_FRACTAL_NZ,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_FLOAT8_E8M0,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     1,
                     2,
                     0,
                     "GetBubTilingA8W4: single core NZ, transB && weightNz"});

    // === Group 11: MX NZ with different N alignment (target: nBl1Size <= alignSize in non-transB path) ===
    // PerGroup NZ with transB=0: alignSize = NZ_C0_SIZE = 32
    cases.push_back({"cov-pg-nz-smallN-1",
                     "Ascend950",
                     8,
                     640,
                     64,
                     0,
                     0,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_FRACTAL_NZ,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     false,
                     ge::DT_FLOAT,
                     true,
                     ge::DT_BF16,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4: PerGroup NZ, small N, nBl1Size <= NZ_C0_SIZE"});

    cases.push_back({"cov-pg-nz-smallN-2",
                     "Ascend950",
                     8,
                     1024,
                     64,
                     0,
                     0,
                     32,
                     ge::FORMAT_ND,
                     ge::FORMAT_FRACTAL_NZ,
                     ge::DT_FLOAT8_E4M3FN,
                     ge::DT_FLOAT4_E2M1,
                     false,
                     ge::DT_FLOAT16,
                     false,
                     ge::DT_FLOAT,
                     true,
                     ge::DT_BF16,
                     true,
                     ge::DT_UINT64,
                     false,
                     ge::DT_FLOAT,
                     ge::DT_BF16,
                     32,
                     64,
                     0,
                     "GetBubTilingA8W4: PerGroup NZ, small N, large K, nBl1Size <= NZ_C0_SIZE"});

    return cases;
}

} // namespace

class TestQuantBatchMatmulV4RegbaseCov : public testing::TestWithParam<RegbaseCovCase> {};

TEST_P(TestQuantBatchMatmulV4RegbaseCov, TilingSuccess)
{
    const auto& tc = GetParam();
    auto result = RunRegbaseCovCase(tc);
    std::cout << "  [result] " << tc.caseName
              << " => status=" << (result.result == ge::GRAPH_SUCCESS ? "SUCCESS" : "FAILED")
              << " tilingKey=" << result.tilingKey << " blockDim=" << result.blockDim << "  target: " << tc.targetPath
              << std::endl;
    EXPECT_EQ(result.result, ge::GRAPH_SUCCESS) << "case=" << tc.caseName << " failed, target: " << tc.targetPath;
}

INSTANTIATE_TEST_CASE_P(RegbaseCov, TestQuantBatchMatmulV4RegbaseCov, testing::ValuesIn(BuildCoverageCases()));
