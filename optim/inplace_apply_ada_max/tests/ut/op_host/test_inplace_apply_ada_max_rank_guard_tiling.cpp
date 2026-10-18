/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * Role: Host UT for InplaceApplyAdaMax TilingFunc rank-dimension guard paths
 *       (T19 治理改动点UT补齐, T18 COVERAGE.md §四 constructible-path backlog).
 * Coverage (all four paths sit on hardening-diff files):
 *   - m rank != var rank -> GRAPH_FAILED (tiling_arch35.cpp ValidateInputs
 *     rank-mismatch rejection; existing T17 case only pins dim-value mismatch)
 *   - var rank-0 (scalar var) -> GRAPH_FAILED (varRank < 1 rejection, README
 *     declares rank 1-8)
 *   - var rank-8 legal -> PadShapeToTilingRank rank>4 flatten branch pins
 *     maxBroShape == {1,1,1,N} (first TilingFunc-level UT touching rank>4)
 *   - var rank-2 inner-dominant {4,100000} -> MultiCoreSplit axis>0 path:
 *     outerProd = 4 > 1, totalTiles = 4*15 = 60; also pins perBufBytes = 28160
 *     (VEC_REG_BYTES=256 alignment, end-to-end through TilingFunc)
 *
 * Expected values are hand-derived from the DESIGN tiling formulas (oracle
 * independence): perBufElems = ((253952/9) & ~255)/4 = 7040; split/多核 fields
 * per §2 UB切分/MultiCoreSplit formulas — NOT read back from the impl.
 * Platform: faker compile_info vector_core_cnt=64 -> coreNumAiv=64;
 * numCores = min(totalTiles, 64).
 */

#include <gtest/gtest.h>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/tiling_context.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "../../../op_kernel/arch35/inplace_apply_ada_max_tiling_data.h"

using namespace ut_util;
using namespace std;
using namespace ge;

namespace {
constexpr int64_t TILING_RANK = 4; // DESIGN: tiling rank (padded to 4 dims)
} // namespace

class InplaceApplyAdaMaxTilingRankGuardTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InplaceApplyAdaMaxTilingRankGuardTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "InplaceApplyAdaMaxTilingRankGuardTest TearDown" << std::endl; }
};

struct RankGuardRunResult {
    ge::graphStatus status;
    InplaceApplyAdaMaxTilingData<TILING_RANK> td;
};

static RankGuardRunResult RunTilingFuncWithTd(const std::vector<gert::StorageShape>& inputShapes,
                                              const std::vector<ge::DataType>& inputDtypes)
{
    RankGuardRunResult res{};
    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false,
                        "Intrinsic_data_move_l12ub": true,
                        "Intrinsic_data_move_l0c2ub": true,
                        "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64, "vector_core_cnt": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    string op_type("InplaceApplyAdaMax");
    EXPECT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    EXPECT_NE(tiling_func, nullptr);

    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(8192);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    EXPECT_NE(param, nullptr);

    // InplaceApplyAdaMaxCompileInfo is an empty struct; a zero buffer stands in
    // for the compile-info slot required by the context slot layout.
    uint8_t compileInfoBuf[16] = {0};

    std::vector<gert::StorageShape*> shapePtrs;
    for (const auto& s : inputShapes) {
        shapePtrs.push_back(const_cast<gert::StorageShape*>(&s));
    }
    gert::StorageShape output0_shape = {{4, 2}, {4, 2}};
    gert::StorageShape output1_shape = {{4, 2}, {4, 2}};
    gert::StorageShape output2_shape = {{4, 2}, {4, 2}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(9, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(shapePtrs)
                      .OutputShapes({&output0_shape, &output1_shape, &output2_shape})
                      .CompileInfo(compileInfoBuf)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, inputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, inputDtypes[1], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, inputDtypes[2], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, inputDtypes[3], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, inputDtypes[4], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, inputDtypes[5], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, inputDtypes[6], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, inputDtypes[7], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, inputDtypes[8], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, inputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, inputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, inputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(tiling_context->GetPlatformInfo(), nullptr);
    // The context-returned PlatFormInfos is a distinct object whose impl may be
    // uninitialized; Init() here is required or SetPlatformRes silently no-ops.
    EXPECT_TRUE(tiling_context->GetPlatformInfo()->Init());
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    res.status = tiling_func(tiling_context);
    if (res.status == ge::GRAPH_SUCCESS) {
        const auto* td = tiling_context->GetTilingData<InplaceApplyAdaMaxTilingData<TILING_RANK>>();
        EXPECT_NE(td, nullptr);
        if (td != nullptr) {
            res.td = *td;
        }
    }
    return res;
}

static std::vector<gert::StorageShape> MakeShapes(const gert::Shape& varShape)
{
    // input order: var(0), m(1), v(2), beta1_power(3), lr(4), beta1(5), beta2(6), epsilon(7), grad(8)
    std::vector<gert::StorageShape> shapes;
    gert::StorageShape varS;
    varS.MutableOriginShape() = varShape;
    varS.MutableStorageShape() = varShape;
    shapes.push_back(varS);       // var
    shapes.push_back(varS);       // m
    shapes.push_back(varS);       // v
    for (int i = 0; i < 5; ++i) { // beta1_power / lr / beta1 / beta2 / epsilon: scalar [1]
        gert::Shape scalar = {1};
        gert::StorageShape s;
        s.MutableOriginShape() = scalar;
        s.MutableStorageShape() = scalar;
        shapes.push_back(s);
    }
    shapes.push_back(varS); // grad
    return shapes;
}

static std::vector<ge::DataType> MakeDtypes(ge::DataType dtype)
{
    return {dtype, dtype, dtype, dtype, dtype, dtype, dtype, dtype, dtype};
}

TEST_F(InplaceApplyAdaMaxTilingRankGuardTest, tiling_m_rank_mismatch_rejected)
{
    // var rank 4 vs m rank 2 -> ValidateInputs rank-mismatch rejection
    // (T18 gap: only dim-value mismatch was pinned by T17).
    gert::Shape varShape = {4, 2, 1024, 2};
    auto shapes = MakeShapes(varShape);
    gert::Shape mRank2 = {8, 16};
    shapes[1].MutableOriginShape() = mRank2;
    shapes[1].MutableStorageShape() = mRank2;
    EXPECT_EQ(RunTilingFuncWithTd(shapes, MakeDtypes(ge::DT_FLOAT)).status, ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdaMaxTilingRankGuardTest, tiling_var_rank0_rejected)
{
    // var rank-0 (scalar var) -> varRank < 1 rejection (README declares rank 1-8).
    gert::Shape varShape; // 0-dim scalar shape
    EXPECT_EQ(RunTilingFuncWithTd(MakeShapes(varShape), MakeDtypes(ge::DT_FLOAT)).status, ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdaMaxTilingRankGuardTest, tiling_fp32_rank8_flatten_pad_legal)
{
    // var rank 8 (> TILING_RANK 4) legal -> PadShapeToTilingRank flatten branch
    // pins maxBroShape == {1,1,1,N}; split on flattened innermost dim (axis=3>0).
    gert::Shape varShape = {2, 2, 2, 2, 2, 2, 2, 300}; // N = 38400
    auto res = RunTilingFuncWithTd(MakeShapes(varShape), MakeDtypes(ge::DT_FLOAT));
    EXPECT_EQ(res.status, ge::GRAPH_SUCCESS);
    const auto& td = res.td;
    EXPECT_EQ(td.rank, TILING_RANK);
    EXPECT_EQ(td.tilingKey, 0); // 38400 % 8 == 0 -> align branch
    EXPECT_EQ(td.numInputs, 9);
    EXPECT_EQ(td.maxBroShape[0], 1);
    EXPECT_EQ(td.maxBroShape[1], 1);
    EXPECT_EQ(td.maxBroShape[2], 1);
    EXPECT_EQ(td.maxBroShape[3], 38400);
    // perBufElems = ((253952/9) & ~255)/4 = 7040; aO = ceil(38400/7040) = 6
    EXPECT_EQ(td.split.axis, 3);
    EXPECT_EQ(td.split.aI, 7040);
    EXPECT_EQ(td.split.aO, 6);
    EXPECT_EQ(td.split.aITail, 38400 - 7040 * 5); // 3200
    // MultiCoreSplit axis>0: outerProd = 1*1*1 = 1, totalTiles = 1*6 = 6
    EXPECT_EQ(td.multicore.totalTiles, 6);
    EXPECT_EQ(td.multicore.numCores, 6); // min(6, coreNumAiv=64)
}

TEST_F(InplaceApplyAdaMaxTilingRankGuardTest, tiling_fp32_rank2_inner_dominant_legal)
{
    // var rank 2 {4,100000} legal -> padded {1,1,4,100000}; inner-dim split at
    // axis=3 with outer product 4 > 1: MultiCoreSplit outerProd loop body runs
    // (T18 gap: all prior cases had split.axis == 0). Also pins the
    // VEC_REG_BYTES=256 alignment end-to-end: perBufBytes = (253952/9)&~255.
    gert::Shape varShape = {4, 100000}; // N = 400000
    auto res = RunTilingFuncWithTd(MakeShapes(varShape), MakeDtypes(ge::DT_FLOAT));
    EXPECT_EQ(res.status, ge::GRAPH_SUCCESS);
    const auto& td = res.td;
    EXPECT_EQ(td.tilingKey, 0);       // 400000 % 8 == 0 -> align branch
    EXPECT_EQ(td.perBufBytes, 28160); // (253952/9) & ~255, 256B vector-reg width
    EXPECT_EQ(td.maxBroShape[0], 1);
    EXPECT_EQ(td.maxBroShape[1], 1);
    EXPECT_EQ(td.maxBroShape[2], 4);
    EXPECT_EQ(td.maxBroShape[3], 100000);
    // aI = 7040 (aligned), aO = ceil(100000/7040) = 15, tail = 1440
    EXPECT_EQ(td.split.axis, 3);
    EXPECT_EQ(td.split.aI, 7040);
    EXPECT_EQ(td.split.aO, 15);
    EXPECT_EQ(td.split.aITail, 100000 - 7040 * 14); // 1440
    // outerProd = 1*1*4 = 4; totalTiles = 4 * 15 = 60; numCores = min(60, 64)
    EXPECT_EQ(td.multicore.totalTiles, 60);
    EXPECT_EQ(td.multicore.numCores, 60);
    EXPECT_EQ(td.multicore.tilesMain, 1);
    EXPECT_EQ(td.multicore.coresTail, 0);
}
