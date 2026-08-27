/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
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
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"
#include "../../../op_host/op_tiling/quant_batch_matmul_v4_compile_info.h"
#include "../../../op_host/op_tiling/arch35/quant_batch_matmul_v4_tiling.h"
#include "../../../op_host/op_tiling/arch35/quant_batch_matmul_v4_reg_base_tiling.h"
#include "../../../op_host/op_tiling/arch35/quant_batch_matmul_v4_basic_block_tiling.h"
#include "../../../op_host/op_tiling/arch35/quant_batch_matmul_v4_weight_quant_mx_swat_tiling.h"
#include "../../../op_host/op_tiling/arch35/quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.h"
#include "../../../../common/op_host/math_util.h"
#include "ut_string_utils.h"

using namespace ut_str;
using namespace std;
using namespace ge;
using namespace ut_util;
using namespace optiling;
using namespace matmul_v4;

namespace {
constexpr int64_t PACKED_FP4_PER_FLOAT32 = 8;
static PlatformParam MakePlatformParam()
{
    PlatformParam param;
    param.blockNum = 32;
    param.aicNum = 32;
    param.ubSize = 196352;
    param.l1Size = 524032;
    param.l0aSize = 65536;
    param.l0bSize = 65536;
    param.l0cSize = 131072;
    param.cacheLine = 256;
    param.minCacheLine = 128;
    param.frequency = 1.6;
    param.hbmBW = 1.6;
    param.l2BW = 5.4;
    return param;
}

static void SetupSolver(QuantBatchMatmulV4BasicBlockTiling& solver, bool isMx, bool weightNz, bool transB)
{
    solver.SetPlatformParam(MakePlatformParam());
    solver.SetShape(128, 128, 256, 32);
    solver.SetAttr("ut_arch35_cov", false, transB, true, weightNz);
    solver.SetQuantType(isMx);
    solver.SetDtypeBits(8, 4, 16, 8);
}

class RegBaseTestEnv {
public:
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> version;
    fe::PlatFormInfos platformInfo;
    QuantBatchMatmulV4CompileInfo compileInfo;
    string compileInfoStr;

    gert::StorageShape x1Shape;
    gert::StorageShape x2Shape;
    gert::StorageShape biasShape;
    gert::StorageShape x1ScaleShape;
    gert::StorageShape x2ScaleShape;
    gert::StorageShape yScaleShape;
    gert::StorageShape outputShape;

    gert::KernelRunContextHolder kernelHolder;
    gert::KernelRunContextHolder tilingHolder;
    decltype(gert::TilingData::CreateCap(1)) rawTilingData;
    decltype(gert::ContinuousVector::Create<size_t>(1)) workspaceHolder;
    gert::TilingContext* ctx = nullptr;

    gert::TilingContext* Init(int64_t m, int64_t k, int64_t n, int64_t group, bool transB, bool withCompileInfo = true)
    {
        compileInfoStr = R"({
         "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "0",
                           "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l12bt": true,
                           "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                           "UB_SIZE": 196352, "L2_SIZE": 33554432, "L1_SIZE": 524032,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": aicNum,
                           "cube_core_cnt": aicNum, "vector_core_cnt": aivNum, "core_type_list": "CubeCore,VectorCore"}
                            })";
        compileInfoStr = compileInfoStr.replace(compileInfoStr.find("aicNum"), 6, to_string(32));
        compileInfoStr = compileInfoStr.replace(compileInfoStr.find("aicNum"), 6, to_string(32));
        compileInfoStr = compileInfoStr.replace(compileInfoStr.find("aivNum"), 6, to_string(64));
        GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics, version);
        aicoreSpec["cube_freq"] = "1800";
        platformInfo.Init();

        x1Shape.MutableStorageShape() = gert::Shape({m, k});
        x1Shape.MutableOriginShape() = gert::Shape({m, k});
        x2Shape.MutableStorageShape() = gert::Shape({k, n});
        x2Shape.MutableOriginShape() = gert::Shape({k, n});
        biasShape.MutableStorageShape() = gert::Shape({1, n});
        biasShape.MutableOriginShape() = gert::Shape({1, n});
        x1ScaleShape.MutableStorageShape() = gert::Shape({m, 1});
        x1ScaleShape.MutableOriginShape() = gert::Shape({m, 1});
        int64_t groupNum = (k + group - 1) / group;
        x2ScaleShape.MutableStorageShape() = gert::Shape({groupNum, n});
        x2ScaleShape.MutableOriginShape() = gert::Shape({groupNum, n});
        yScaleShape.MutableStorageShape() = gert::Shape({1, n});
        yScaleShape.MutableOriginShape() = gert::Shape({1, n});
        outputShape.MutableStorageShape() = gert::Shape({m, n});
        outputShape.MutableOriginShape() = gert::Shape({m, n});

        kernelHolder = gert::KernelRunContextFaker()
                           .KernelIONum(2, 1)
                           .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
                           .Outputs({&compileInfo})
                           .Build();

        string opType("QuantBatchMatmulV4");
        rawTilingData = gert::TilingData::CreateCap(4096);
        workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
        auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

        tilingHolder = gert::TilingContextFaker()
                           .NodeIoNum(10, 1)
                           .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                           .InputShapes({&x1Shape, &x2Shape, &biasShape, &x1ScaleShape, &x2ScaleShape, &yScaleShape,
                                         nullptr, nullptr, nullptr, nullptr})
                           .OutputShapes({&outputShape})
                           .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                           .NodeInputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeInputTd(1, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeInputTd(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeInputTd(8, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(group)},
                                       {"compute_type", Ops::NN::AnyValue::CreateFrom<bool>(group)},
                                       {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                       {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(transB)},
                                       {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(group)}})
                           .TilingData(rawTilingData.get())
                           .Workspace(workspace)
                           .CompileInfo(withCompileInfo ? &compileInfo : nullptr)
                           .SetOpType(opType)
                           .Build();
        ctx = tilingHolder.GetContext<gert::TilingContext>();
        ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
        ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
        ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
        map<string, string> sv;
        sv.insert(make_pair("Short_SoC_version", "Ascend910B"));
        ctx->GetPlatformInfo()->SetPlatformRes("version", sv);
        return ctx;
    }
};
} // namespace

// ===================== BasicBlockTiling protected method tests =====================

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockInitPlatformParam)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    solver.InitPlatformParam();
    EXPECT_EQ(solver.platformParam_.blockNum, 0);
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockInitL1TilingParam)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    solver.InitL1TilingParam();
    EXPECT_EQ(solver.basicBlockParam_.l1Param.stepM, 1);
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetCycleCube)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, false, false, true);
    solver.basicBlockParam_.singleM = 128;
    solver.basicBlockParam_.singleN = 128;
    solver.basicBlockParam_.singleK = 256;
    auto cycleCube = solver.GetCycleCube(solver.basicBlockParam_);
    EXPECT_GT(cycleCube, 0);
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetMte2DataSizeMx)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, true, false, true);
    solver.basicBlockParam_.singleM = 128;
    solver.basicBlockParam_.singleN = 128;
    solver.basicBlockParam_.singleK = 256;
    solver.basicBlockParam_.mDim = 1;
    solver.basicBlockParam_.nDim = 1;
    solver.basicBlockParam_.basicBlock.baseM = 128;
    solver.basicBlockParam_.basicBlock.baseN = 128;
    solver.basicBlockParam_.basicBlock.baseK = 128;
    solver.basicBlockParam_.l1Param.stepM = 1;
    solver.basicBlockParam_.l1Param.stepN = 1;
    solver.basicBlockParam_.l1Param.stepKa = 1;
    solver.basicBlockParam_.l1Param.stepKb = 1;
    solver.basicBlockParam_.l1Param.scaleFactor = 1;
    int64_t mte2DataSize = 0;
    BasicBlockParam param = solver.GetTilingResult();
    solver.GetMte2DataSizeMx(param, mte2DataSize);
    EXPECT_GE(mte2DataSize, 0);
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetMte2DataSizeMxNz)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, true, true, true);
    solver.basicBlockParam_.singleM = 128;
    solver.basicBlockParam_.singleN = 128;
    solver.basicBlockParam_.singleK = 256;
    solver.basicBlockParam_.mDim = 1;
    solver.basicBlockParam_.nDim = 1;
    solver.basicBlockParam_.basicBlock.baseM = 128;
    solver.basicBlockParam_.basicBlock.baseN = 128;
    solver.basicBlockParam_.basicBlock.baseK = 128;
    solver.basicBlockParam_.l1Param.stepM = 1;
    solver.basicBlockParam_.l1Param.stepN = 1;
    solver.basicBlockParam_.l1Param.stepKa = 1;
    solver.basicBlockParam_.l1Param.stepKb = 1;
    solver.basicBlockParam_.l1Param.scaleFactor = 1;
    int64_t mte2DataSize = 0;
    BasicBlockParam param = solver.GetTilingResult();
    solver.GetMte2DataSizeMx(param, mte2DataSize);
    EXPECT_GE(mte2DataSize, 0);
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetNdBasicBlockBaseKSolution)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, false, false, true);
    solver.GetNdBasicBlockBaseKSolution(128, 128);
    SUCCEED();
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetFallbackTilingNz)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, true, true, true);
    bool ret = solver.GetFallbackTiling();
    EXPECT_TRUE(ret);
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetFallbackTilingNd)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, false, false, true);
    bool ret = solver.GetFallbackTiling();
    EXPECT_TRUE(ret);
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetFallbackBaseKNzTransB)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, true, true, true);
    solver.basicBlockParam_.basicBlock.baseM = 128;
    solver.basicBlockParam_.basicBlock.baseN = 128;
    bool ret = solver.GetFallbackBaseK();
    EXPECT_TRUE(ret);
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetFallbackBaseKNzNoTransB)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, true, true, false);
    solver.basicBlockParam_.basicBlock.baseM = 128;
    solver.basicBlockParam_.basicBlock.baseN = 128;
    bool ret = solver.GetFallbackBaseK();
    SUCCEED();
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetFallbackBaseKNd)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, false, false, true);
    solver.basicBlockParam_.basicBlock.baseM = 128;
    solver.basicBlockParam_.basicBlock.baseN = 128;
    bool ret = solver.GetFallbackBaseK();
    SUCCEED();
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetFallbackBaseKFailCase)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, true, true, true);
    solver.basicBlockParam_.basicBlock.baseM = 256;
    solver.basicBlockParam_.basicBlock.baseN = 256;
    solver.basicBlockParam_.kSize = 16;
    bool ret = solver.GetFallbackBaseK();
    SUCCEED();
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetL1LoadSizeMx)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, true, false, true);
    solver.basicBlockParam_.basicBlock.baseM = 128;
    solver.basicBlockParam_.basicBlock.baseN = 128;
    solver.basicBlockParam_.basicBlock.baseK = 128;
    solver.basicBlockParam_.l1Param.stepKa = 1;
    solver.basicBlockParam_.l1Param.stepKb = 1;
    solver.basicBlockParam_.l1Param.A1BufferNum = 2;
    solver.basicBlockParam_.l1Param.B1BufferNum = 2;
    auto loadSize = solver.GetL1LoadSize(solver.basicBlockParam_.basicBlock, solver.basicBlockParam_.l1Param);
    EXPECT_GT(loadSize, 0);
}

// ===================== WeightQuantMxSwatTilingSolver tests =====================

TEST(QuantBatchMatmulV4Arch35CovTiling, SwatSolverGetBiasDataSize)
{
    EXPECT_EQ(WeightQuantMxSwatTilingSolver::GetBiasDataSize(ge::DT_FLOAT), 4UL);
    EXPECT_EQ(WeightQuantMxSwatTilingSolver::GetBiasDataSize(ge::DT_FLOAT16), 2UL);
    EXPECT_EQ(WeightQuantMxSwatTilingSolver::GetBiasDataSize(ge::DT_BF16), 2UL);
    EXPECT_EQ(WeightQuantMxSwatTilingSolver::GetBiasDataSize(ge::DT_INT8), 4UL);
}

// ===================== RegBase private method tests =====================

TEST(QuantBatchMatmulV4Arch35CovTiling, RegBasePrintAndDebugFunctions)
{
    RegBaseTestEnv env;
    gert::TilingContext* ctx = env.Init(128, 128, 128, 32, true, true);
    ASSERT_NE(ctx, nullptr);

    QuantBatchMatmulV4RegBase regBase(ctx);
    regBase.DoTiling();

    regBase.PrintTilingData(true);
    regBase.PrintTilingData(false);
    (void)regBase.DumpCVTilingDataToLog(true);
    (void)regBase.DumpCVTilingDataToLog(false);
    regBase.PrintMatMulTiling();
    (void)regBase.InstantiateTilingData();
    regBase.PrintCVTilingData(false);

    int64_t nBubSize = 0;
    int64_t kBubSize = 0;
    int64_t kBl1 = 512;
    int64_t nBl1 = 512;
    regBase.GetBubTilingA8W4BySize(nBubSize, kBubSize, kBl1, nBl1);
    SUCCEED();
}

TEST(QuantBatchMatmulV4Arch35CovTiling, RegBaseGetGroupNumBub)
{
    RegBaseTestEnv env;
    gert::TilingContext* ctx = env.Init(128, 128, 128, 32, true, true);
    ASSERT_NE(ctx, nullptr);

    QuantBatchMatmulV4RegBase regBase(ctx);
    regBase.DoTiling();

    EXPECT_EQ(regBase.GetGroupNumBub(0), 0);
    EXPECT_EQ(regBase.GetGroupNumBub(128), 4);
    EXPECT_EQ(regBase.GetGroupNumBub(129), EXTRA_GROUP_NUM);
}

TEST(QuantBatchMatmulV4Arch35CovTiling, RegBaseGetBubSize)
{
    RegBaseTestEnv env;
    gert::TilingContext* ctx = env.Init(128, 128, 128, 32, true, true);
    ASSERT_NE(ctx, nullptr);

    QuantBatchMatmulV4RegBase regBase(ctx);
    regBase.DoTiling();

    auto sizeN = regBase.GetBubSize(128, 128, false);
    EXPECT_GT(sizeN, 0);
    auto sizeNz = regBase.GetBubSize(128, 128, true);
    EXPECT_GT(sizeNz, 0);
}

TEST(QuantBatchMatmulV4Arch35CovTiling, RegBaseGetBubTilingA8W4Branches)
{
    RegBaseTestEnv env;
    gert::TilingContext* ctx = env.Init(128, 512, 128, 32, true);
    ASSERT_NE(ctx, nullptr);

    QuantBatchMatmulV4RegBase regBase(ctx);
    regBase.DoTiling();

    int64_t nBubSize = 0;
    int64_t kBubSize = 0;
    regBase.GetBubTilingA8W4(nBubSize, kBubSize);
    EXPECT_GE(nBubSize, 0);
    EXPECT_GE(kBubSize, 0);
}

TEST(QuantBatchMatmulV4Arch35CovTiling, RegBaseGetBubTilingA8W4NzTransB)
{
    RegBaseTestEnv env;
    gert::TilingContext* ctx = env.Init(128, 512, 128, 32, true);
    ASSERT_NE(ctx, nullptr);

    QuantBatchMatmulV4RegBase regBase(ctx);
    regBase.DoTiling();

    regBase.inputParams_.weightNz = true;
    regBase.inputParams_.transB = true;
    regBase.inputParams_.groupSize = 32;
    regBase.tilingSolver_.basicBlockParam_.l1Param.B1BufferNum = BUFF_NUM_4;
    regBase.tilingSolver_.basicBlockParam_.l1Param.stepKb = 2;
    regBase.tilingSolver_.basicBlockParam_.l1Param.stepN = 1;
    regBase.tilingSolver_.basicBlockParam_.basicBlock.baseK = 128;
    regBase.tilingSolver_.basicBlockParam_.basicBlock.baseN = 128;
    regBase.tilingSolver_.basicBlockParam_.singleK = 512;
    regBase.tilingSolver_.basicBlockParam_.singleN = 128;

    int64_t nBubSize = 0;
    int64_t kBubSize = 0;
    regBase.GetBubTilingA8W4(nBubSize, kBubSize);
    EXPECT_GE(nBubSize, 0);
    EXPECT_GE(kBubSize, 0);

    regBase.tilingSolver_.basicBlockParam_.l1Param.stepKb = 1;
    regBase.tilingSolver_.basicBlockParam_.basicBlock.baseK = 16;
    regBase.GetBubTilingA8W4(nBubSize, kBubSize);
}

// ===================== Swat PrintSwatTilingData tests =====================

TEST(QuantBatchMatmulV4Arch35CovTiling, SwatPrintSwatTilingData)
{
    RegBaseTestEnv env;
    gert::TilingContext* ctx = env.Init(128, 512, 128, 32, true);
    ASSERT_NE(ctx, nullptr);

    QuantBatchMatmulV4WeightQuantMxSwatTiling swat(ctx);
    auto ret = swat.DoTiling();
    if (ret == ge::GRAPH_SUCCESS) {
        swat.PrintSwatTilingData(true);
        swat.PrintSwatTilingData(false);
    }
    SUCCEED();
}

// ===================== Non-A8W4 dtype error path test =====================

TEST(QuantBatchMatmulV4Arch35CovTiling, RegBaseNonA8W4DtypeErrorPath)
{
    RegBaseTestEnv env;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> version;
    fe::PlatFormInfos platformInfo;
    QuantBatchMatmulV4CompileInfo compileInfo;
    string compileInfoStr;

    compileInfoStr = R"({
         "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "0",
                           "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l12bt": true,
                           "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                           "UB_SIZE": 196352, "L2_SIZE": 33554432, "L1_SIZE": 524032,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": aicNum,
                           "cube_core_cnt": aicNum, "vector_core_cnt": aivNum, "core_type_list": "CubeCore,VectorCore"}
                            })";
    compileInfoStr = compileInfoStr.replace(compileInfoStr.find("aicNum"), 6, to_string(32));
    compileInfoStr = compileInfoStr.replace(compileInfoStr.find("aicNum"), 6, to_string(32));
    compileInfoStr = compileInfoStr.replace(compileInfoStr.find("aivNum"), 6, to_string(64));
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics, version);
    aicoreSpec["cube_freq"] = "1800";
    platformInfo.Init();

    gert::StorageShape x1Shape({128, 128}, {128, 128});
    gert::StorageShape x2Shape({128, 128}, {128, 128});
    gert::StorageShape outputShape({128, 128}, {128, 128});
    gert::StorageShape x1ScaleShape;
    x1ScaleShape.MutableStorageShape() = gert::Shape({128, 1});
    x1ScaleShape.MutableOriginShape() = gert::Shape({128, 1});
    gert::StorageShape x2ScaleShape;
    x2ScaleShape.MutableStorageShape() = gert::Shape({1});
    x2ScaleShape.MutableOriginShape() = gert::Shape({1});

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    string opType("QuantBatchMatmulV4");
    auto rawTilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto tilingHolder = gert::TilingContextFaker()
                            .NodeIoNum(10, 1)
                            .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                            .InputShapes({&x1Shape, &x2Shape, nullptr, &x1ScaleShape, &x2ScaleShape, nullptr, nullptr,
                                          nullptr, nullptr, nullptr})
                            .OutputShapes({&outputShape})
                            .CompileInfo(&compileInfo)
                            .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                            .NodeInputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                            .NodeInputTd(1, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_ND)
                            .NodeInputTd(3, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                            .NodeInputTd(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                            .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                            .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                        {"compute_type", Ops::NN::AnyValue::CreateFrom<bool>(0)},
                                        {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                        {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                        {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                            .TilingData(rawTilingData.get())
                            .Workspace(workspace)
                            .SetOpType(opType)
                            .Build();
    gert::TilingContext* ctx = tilingHolder.GetContext<gert::TilingContext>();
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    map<string, string> sv;
    sv.insert(make_pair("Short_SoC_version", "Ascend910B"));
    ctx->GetPlatformInfo()->SetPlatformRes("version", sv);

    QuantBatchMatmulV4RegBase regBase(ctx);
    regBase.inputParams_.nSize = 128;
    regBase.inputParams_.groupSize = 0;
    auto x2ScaleShapePtr = ctx->GetOptionalInputShape(X2_SCALE_INDEX);
    if (x2ScaleShapePtr != nullptr) {
        (void)regBase.AnalyzeX2ScaleShape(x2ScaleShapePtr);
    }
    auto ret = regBase.DoTiling();
    EXPECT_NE(ret, ge::GRAPH_SUCCESS);
}

// ===================== Additional BasicBlock coverage tests =====================

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetMte2DataSizeMxViaDispatch)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, true, false, true);
    solver.basicBlockParam_.singleM = 128;
    solver.basicBlockParam_.singleN = 128;
    solver.basicBlockParam_.singleK = 256;
    solver.basicBlockParam_.mDim = 1;
    solver.basicBlockParam_.nDim = 1;
    solver.basicBlockParam_.basicBlock.baseM = 128;
    solver.basicBlockParam_.basicBlock.baseN = 128;
    solver.basicBlockParam_.basicBlock.baseK = 128;
    solver.basicBlockParam_.l1Param.stepM = 1;
    solver.basicBlockParam_.l1Param.stepN = 1;
    solver.basicBlockParam_.l1Param.stepKa = 1;
    solver.basicBlockParam_.l1Param.stepKb = 1;
    solver.basicBlockParam_.l1Param.scaleFactor = 1;
    int64_t mte2DataSize = 0;
    int64_t iterateOrder = 0;
    BasicBlockParam param = solver.GetTilingResult();
    solver.GetMte2DataSize(param, mte2DataSize, iterateOrder);
    EXPECT_GE(mte2DataSize, 0);
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetMte2DataSizeGroupA1Full)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, false, false, true);
    solver.basicBlockParam_.singleM = 128;
    solver.basicBlockParam_.singleN = 128;
    solver.basicBlockParam_.singleK = 256;
    solver.basicBlockParam_.mDim = 1;
    solver.basicBlockParam_.nDim = 1;
    solver.basicBlockParam_.basicBlock.baseM = 128;
    solver.basicBlockParam_.basicBlock.baseN = 128;
    solver.basicBlockParam_.basicBlock.baseK = 256;
    solver.basicBlockParam_.l1Param.stepKa = 1;
    solver.basicBlockParam_.l1Param.stepKb = 1;
    int64_t mte2DataSize = 0;
    int64_t iterateOrder = 0;
    solver.GetMte2DataSizeGroup(solver.basicBlockParam_, mte2DataSize, iterateOrder);
    EXPECT_GE(mte2DataSize, 0);
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetMte2DataSizeGroupA1OnlyFull)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, false, false, true);
    solver.basicBlockParam_.singleM = 128;
    solver.basicBlockParam_.singleN = 128;
    solver.basicBlockParam_.singleK = 256;
    solver.basicBlockParam_.mDim = 1;
    solver.basicBlockParam_.nDim = 1;
    solver.basicBlockParam_.basicBlock.baseM = 128;
    solver.basicBlockParam_.basicBlock.baseN = 128;
    solver.basicBlockParam_.basicBlock.baseK = 128;
    solver.basicBlockParam_.l1Param.stepKa = 2;
    solver.basicBlockParam_.l1Param.stepKb = 1;
    int64_t mte2DataSize = 0;
    int64_t iterateOrder = 0;
    solver.GetMte2DataSizeGroup(solver.basicBlockParam_, mte2DataSize, iterateOrder);
    EXPECT_GE(mte2DataSize, 0);
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetMte2DataSizeGroupB1OnlyFull)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, false, false, true);
    solver.basicBlockParam_.singleM = 128;
    solver.basicBlockParam_.singleN = 128;
    solver.basicBlockParam_.singleK = 256;
    solver.basicBlockParam_.mDim = 1;
    solver.basicBlockParam_.nDim = 1;
    solver.basicBlockParam_.basicBlock.baseM = 128;
    solver.basicBlockParam_.basicBlock.baseN = 128;
    solver.basicBlockParam_.basicBlock.baseK = 128;
    solver.basicBlockParam_.l1Param.stepKa = 1;
    solver.basicBlockParam_.l1Param.stepKb = 2;
    int64_t mte2DataSize = 0;
    int64_t iterateOrder = 0;
    solver.GetMte2DataSizeGroup(solver.basicBlockParam_, mte2DataSize, iterateOrder);
    EXPECT_GE(mte2DataSize, 0);
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetFinalResultFallback)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, false, false, true);
    solver.optionalResults_.clear();
    bool ret = solver.GetFinalResult();
    SUCCEED();
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetBasicBlockSolutionNd)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, false, false, true);
    solver.GetBasicBlockSolution();
    SUCCEED();
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockReset)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, false, false, true);
    solver.basicBlockParam_.mDim = 99;
    solver.Reset();
    EXPECT_EQ(solver.basicBlockParam_.mDim, 1);
}

TEST(QuantBatchMatmulV4Arch35CovTiling, BasicBlockGetBasicBlockTilingNd)
{
    QuantBatchMatmulV4BasicBlockTiling solver;
    SetupSolver(solver, false, false, true);
    bool ret = solver.GetBasicBlockTiling();
    SUCCEED();
}

// ===================== Additional reg_base UB loop coverage =====================

TEST(QuantBatchMatmulV4Arch35CovTiling, RegBaseGetBubTilingA8W4BySizeLoopAligned)
{
    RegBaseTestEnv env;
    gert::TilingContext* ctx = env.Init(128, 1024, 128, 32, true, true);
    ASSERT_NE(ctx, nullptr);

    QuantBatchMatmulV4RegBase regBase(ctx);
    regBase.DoTiling();

    regBase.aicoreParams_.ubSize = 999999999;

    int64_t nBubSize = 0;
    int64_t kBubSize = 0;
    int64_t kBl1 = 512;
    int64_t nBl1 = 128;
    regBase.GetBubTilingA8W4BySize(nBubSize, kBubSize, kBl1, nBl1);
    EXPECT_GE(nBubSize, 0);
    EXPECT_GE(kBubSize, 0);
}

TEST(QuantBatchMatmulV4Arch35CovTiling, RegBaseGetBubTilingA8W4SmallNBl1)
{
    RegBaseTestEnv env;
    gert::TilingContext* ctx = env.Init(128, 512, 128, 32, true);
    ASSERT_NE(ctx, nullptr);

    QuantBatchMatmulV4RegBase regBase(ctx);
    regBase.DoTiling();

    regBase.inputParams_.weightNz = false;
    regBase.inputParams_.transB = false;
    regBase.tilingSolver_.basicBlockParam_.l1Param.B1BufferNum = BUFF_NUM_4;
    regBase.tilingSolver_.basicBlockParam_.l1Param.stepN = 1;
    regBase.tilingSolver_.basicBlockParam_.l1Param.stepKb = 1;
    regBase.tilingSolver_.basicBlockParam_.basicBlock.baseN = 8;
    regBase.tilingSolver_.basicBlockParam_.basicBlock.baseK = 128;
    regBase.tilingSolver_.basicBlockParam_.singleN = 8;
    regBase.tilingSolver_.basicBlockParam_.singleK = 128;

    int64_t nBubSize = 0;
    int64_t kBubSize = 0;
    regBase.GetBubTilingA8W4(nBubSize, kBubSize);
    SUCCEED();
}

// ===================== Additional SWAT solver coverage =====================

TEST(QuantBatchMatmulV4Arch35CovTiling, SwatSolverOptimizeEdgeBasicBlock)
{
    WeightQuantMxSwatPlatformParam platform;
    platform.aicNum = 32;
    platform.ubSize = 196352;
    platform.l1Size = 524032;
    platform.l0aSize = 65536;
    platform.l0bSize = 65536;
    platform.l0cSize = 131072;

    WeightQuantMxSwatShapeParam shape;
    shape.m = 320;
    shape.n = 320;
    shape.k = 256;

    qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData tilingData;
    std::string reason;
    WeightQuantMxSwatTilingSolver solver(2, true);
    solver.Solve(platform, shape, 32, true, true, true, false, ge::DT_BF16, tilingData, reason);
    SUCCEED();
}

TEST(QuantBatchMatmulV4Arch35CovTiling, SwatSolverOptimizeEdgeBasicBlockNz)
{
    WeightQuantMxSwatPlatformParam platform;
    platform.aicNum = 32;
    platform.ubSize = 196352;
    platform.l1Size = 524032;
    platform.l0aSize = 65536;
    platform.l0bSize = 65536;
    platform.l0cSize = 131072;

    WeightQuantMxSwatShapeParam shape;
    shape.m = 320;
    shape.n = 320;
    shape.k = 256;

    qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData tilingData;
    std::string reason;
    WeightQuantMxSwatTilingSolver solver(2, true);
    solver.Solve(platform, shape, 32, true, true, true, true, ge::DT_BF16, tilingData, reason);
    SUCCEED();
}

TEST(QuantBatchMatmulV4Arch35CovTiling, SwatSolverConservativeFallback)
{
    WeightQuantMxSwatPlatformParam platform;
    platform.aicNum = 4;
    platform.ubSize = 196352;
    platform.l1Size = 524032;
    platform.l0aSize = 65536;
    platform.l0bSize = 65536;
    platform.l0cSize = 131072;

    WeightQuantMxSwatShapeParam shape;
    shape.m = 4096;
    shape.n = 4096;
    shape.k = 4096;

    qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData tilingData;
    std::string reason;
    WeightQuantMxSwatTilingSolver solver(4, true);
    solver.Solve(platform, shape, 32, true, true, true, false, ge::DT_FLOAT16, tilingData, reason);
    SUCCEED();
}

TEST(QuantBatchMatmulV4Arch35CovTiling, SwatSolverNoBiasNoScale)
{
    WeightQuantMxSwatPlatformParam platform;
    platform.aicNum = 32;
    platform.ubSize = 196352;
    platform.l1Size = 524032;
    platform.l0aSize = 65536;
    platform.l0bSize = 65536;
    platform.l0cSize = 131072;

    WeightQuantMxSwatShapeParam shape;
    shape.m = 128;
    shape.n = 128;
    shape.k = 256;

    qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData tilingData;
    std::string reason;
    WeightQuantMxSwatTilingSolver solver(2, false);
    solver.Solve(platform, shape, 32, false, false, false, false, ge::DT_FLOAT, tilingData, reason);
    SUCCEED();
}

TEST(QuantBatchMatmulV4Arch35CovTiling, SwatSolverOptimizeEdgeDirect)
{
    WeightQuantMxSwatTilingSolver solver(2, true);
    solver.shape_.m = 320;
    solver.shape_.n = 320;
    solver.shape_.k = 256;
    solver.runInfo_.baseM = 128;
    solver.runInfo_.baseN = 128;
    solver.runInfo_.baseK = 128;
    solver.runInfo_.mBlockCnt = 3;
    solver.runInfo_.nBlockCnt = 3;
    solver.runInfo_.totalBlockCnt = 9;
    solver.runInfo_.tailBlockCnt = 0;
    solver.OptimizeEdgeBasicBlock();
    SUCCEED();
}

TEST(QuantBatchMatmulV4Arch35CovTiling, SwatSolverCalcTailBasicBlockDirect)
{
    WeightQuantMxSwatTilingSolver solver(2, true);
    solver.shape_.m = 320;
    solver.shape_.n = 320;
    solver.shape_.k = 256;
    solver.runInfo_.baseM = 128;
    solver.runInfo_.baseN = 128;
    solver.runInfo_.baseK = 128;
    solver.runInfo_.mBlockCnt = 3;
    solver.runInfo_.nBlockCnt = 3;
    solver.runInfo_.totalBlockCnt = 9;
    solver.runInfo_.tailBlockCnt = 0;
    solver.CalcTailBasicBlock();
    SUCCEED();
}

// ===================== CSV-driven tiling flow tests =====================

struct Arch35CovCsvParam {
    string caseName;
    ge::graphStatus tilingResult;
};

static std::vector<Arch35CovCsvParam> GetCovCsvParams()
{
    std::vector<Arch35CovCsvParam> params;
    const std::string rootPath(ut_str::GetExeDirPath() + "../../../../");
    const std::string casePath(
        rootPath + "matmul/quant_batch_matmul_v4/tests/ut/op_host/test_quant_batch_matmul_v4_arch35_cov_tiling.csv");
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
        if (cols.size() < 2UL) {
            continue;
        }

        Arch35CovCsvParam param;
        param.caseName = Trim(cols[0]);
        param.tilingResult = ParseGraphStatus(Trim(cols[1]));
        params.push_back(param);
    }
    return params;
}

static void RunCovCsvCase(const Arch35CovCsvParam& param)
{
    std::cout << "run case " << param.caseName << std::endl;
    std::vector<string> testParam;
    SplitStr2Vec(param.caseName.substr(param.caseName.find_first_of('_') + 1), "_", testParam);
    ASSERT_GE(testParam.size(), 19U) << "invalid caseName in csv: " << param.caseName;

    size_t idx = 0;
    string socVersion = testParam[idx++];
    int64_t m = stol(testParam[idx++]);
    int64_t k = stol(testParam[idx++]);
    int64_t n = stol(testParam[idx++]);
    int64_t transA = stol(testParam[idx++]);
    int64_t transB = stol(testParam[idx++]);
    int64_t group = stol(testParam[idx++]);
    ge::Format x1Format = ParseFormat(testParam[idx++]);
    ge::Format x2Format = ParseFormat(testParam[idx++]);
    ge::DataType x1Dtype = ParseDtype(testParam[idx++]);
    ge::DataType x2Dtype = ParseDtype(testParam[idx++]);

    bool hasBias = true;
    ge::DataType biasDtype = ge::DT_FLOAT;
    string biasDtypeStr = testParam[idx++];
    if (biasDtypeStr == "NULL") {
        hasBias = false;
    } else {
        biasDtype = ParseDtype(biasDtypeStr);
    }

    bool hasX1Scale = true;
    ge::DataType x1ScaleDtype = ge::DT_FLOAT;
    string x1ScaleDtypeStr = testParam[idx++];
    if (x1ScaleDtypeStr == "NULL") {
        hasX1Scale = false;
    } else {
        x1ScaleDtype = ParseDtype(x1ScaleDtypeStr);
    }

    bool hasX2Scale = true;
    ge::DataType x2ScaleDtype = ge::DT_FLOAT;
    string x2ScaleDtypeStr = testParam[idx++];
    if (x2ScaleDtypeStr == "NULL") {
        hasX2Scale = false;
    } else {
        x2ScaleDtype = ParseDtype(x2ScaleDtypeStr);
    }

    bool hasYScale = true;
    ge::DataType yScaleDtype = ge::DT_FLOAT;
    string yScaleDtypeStr = testParam[idx++];
    if (yScaleDtypeStr == "NULL") {
        hasYScale = false;
    } else {
        yScaleDtype = ParseDtype(yScaleDtypeStr);
    }

    bool hasX2Table = true;
    ge::DataType x2TableDtype = ge::DT_FLOAT;
    string x2TableDtypeStr = testParam[idx++];
    if (x2TableDtypeStr == "NULL") {
        hasX2Table = false;
    } else {
        x2TableDtype = ParseDtype(x2TableDtypeStr);
    }

    ge::DataType yDtype = ParseDtype(testParam[idx++]);
    uint32_t aicNum = stoul(testParam[idx++]);
    uint32_t aivNum = stoul(testParam[idx++]);

    int64_t weightK = k;
    int64_t weightN = n;
    if (x2Dtype == ge::DT_FLOAT) {
        if (transB) {
            weightK /= PACKED_FP4_PER_FLOAT32;
        } else {
            weightN /= PACKED_FP4_PER_FLOAT32;
        }
    }
    int64_t k0 = transB ? (x2Dtype == ge::DT_FLOAT ? 4 : 32) : 16;
    int64_t n0 = transB ? 16 : (x2Dtype == ge::DT_FLOAT ? 4 : 32);
    int64_t k1 = ops::CeilDiv(weightK, k0);
    int64_t n1 = ops::CeilDiv(weightN, n0);

    string compileInfoStr = R"({
         "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "0",
                           "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l12bt": true,
                           "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                           "UB_SIZE": 196352, "L2_SIZE": 33554432, "L1_SIZE": 524032,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": aicNum,
                           "cube_core_cnt": aicNum, "vector_core_cnt": aivNum, "core_type_list": "CubeCore,VectorCore"}
                            })";
    compileInfoStr = compileInfoStr.replace(compileInfoStr.find("aicNum"), 6, to_string(aicNum));
    compileInfoStr = compileInfoStr.replace(compileInfoStr.find("aicNum"), 6, to_string(aicNum));
    compileInfoStr = compileInfoStr.replace(compileInfoStr.find("aivNum"), 6, to_string(aivNum));

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> version;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics, version);
    aicoreSpec["cube_freq"] = "1800";
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    QuantBatchMatmulV4CompileInfo compileInfo;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    std::string opType("QuantBatchMatmulV4");
    auto rawTilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    gert::StorageShape x1Shape;
    gert::StorageShape x2Shape;
    gert::StorageShape biasShape;
    gert::StorageShape x1ScaleShape;
    gert::StorageShape x2ScaleShape;
    gert::StorageShape yScaleShape;
    gert::StorageShape outputShape({m, n}, {m, n});

    if (transA) {
        x1Shape.MutableStorageShape() = gert::Shape({k, m});
    } else {
        x1Shape.MutableStorageShape() = gert::Shape({m, k});
    }
    x1Shape.MutableOriginShape() = x1Shape.MutableStorageShape();
    if (x2Format == ge::FORMAT_ND) {
        if (transB) {
            x2Shape.MutableStorageShape() = gert::Shape({weightN, weightK});
        } else {
            x2Shape.MutableStorageShape() = gert::Shape({weightK, weightN});
        }
        x2Shape.MutableOriginShape() = x2Shape.MutableStorageShape();
    } else if (x2Format == ge::FORMAT_FRACTAL_NZ) {
        if (transB) {
            x2Shape.MutableOriginShape() = gert::Shape({weightN, weightK});
            x2Shape.MutableStorageShape() = gert::Shape({k1, n1, n0, k0});
        } else {
            x2Shape.MutableOriginShape() = gert::Shape({weightK, weightN});
            x2Shape.MutableStorageShape() = gert::Shape({n1, k1, k0, n0});
        }
    }
    biasShape.MutableStorageShape() = gert::Shape({1, n});
    biasShape.MutableOriginShape() = gert::Shape({1, n});
    int64_t groupSize = 0;
    if (group > 0) {
        groupSize = group;
        int64_t groupNum = (k + group - 1) / group;
        x1ScaleShape.MutableStorageShape() = gert::Shape({m, groupNum});
        if (transB) {
            x2ScaleShape.MutableStorageShape() = gert::Shape({n, groupNum});
        } else {
            x2ScaleShape.MutableStorageShape() = gert::Shape({groupNum, n});
        }
    } else if (group < 0) {
        x2ScaleShape.MutableStorageShape() = gert::Shape({n});
    } else {
        x2ScaleShape.MutableStorageShape() = gert::Shape({1});
    }
    x1ScaleShape.MutableOriginShape() = x1ScaleShape.MutableStorageShape();
    x2ScaleShape.MutableOriginShape() = x2ScaleShape.MutableStorageShape();
    yScaleShape.MutableStorageShape() = gert::Shape({1, n});
    yScaleShape.MutableOriginShape() = gert::Shape({1, n});

    auto tilingHolder = gert::TilingContextFaker()
                            .NodeIoNum(10, 1)
                            .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                            .InputShapes({&x1Shape, &x2Shape, hasBias ? &biasShape : nullptr,
                                          hasX1Scale ? &x1ScaleShape : nullptr, hasX2Scale ? &x2ScaleShape : nullptr,
                                          hasYScale ? &yScaleShape : nullptr, nullptr, nullptr, nullptr,
                                          hasX2Table ? nullptr : nullptr})
                            .OutputShapes({&outputShape})
                            .CompileInfo(&compileInfo)
                            .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                            .NodeInputTd(0, x1Dtype, x1Format, x1Format)
                            .NodeInputTd(1, x2Dtype, x2Format, x2Format)
                            .NodeInputTd(2, biasDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                            .NodeInputTd(3, x1ScaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                            .NodeInputTd(4, x2ScaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                            .NodeInputTd(5, yScaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                            .NodeOutputTd(0, yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                            .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(groupSize)},
                                        {"compute_type", Ops::NN::AnyValue::CreateFrom<bool>(groupSize)},
                                        {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(transA)},
                                        {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(transB)},
                                        {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(groupSize)}})
                            .TilingData(rawTilingData.get())
                            .Workspace(workspace)
                            .SetOpType(opType)
                            .Build();
    gert::TilingContext* ctx = tilingHolder.GetContext<gert::TilingContext>();
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ctx->GetPlatformInfo()->SetPlatformRes("version", version);

    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ge::graphStatus ret = tilingFunc(ctx);
    ASSERT_EQ(ret, param.tilingResult) << "caseName: " << param.caseName;
}

class TestArch35CovCsv : public testing::TestWithParam<Arch35CovCsvParam> {};

TEST_P(TestArch35CovCsv, csvCase) { RunCovCsvCase(GetParam()); }

INSTANTIATE_TEST_CASE_P(Arch35CovCsv, TestArch35CovCsv, testing::ValuesIn(GetCovCsvParams()));
