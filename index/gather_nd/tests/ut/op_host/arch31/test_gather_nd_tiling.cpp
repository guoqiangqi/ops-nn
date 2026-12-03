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
 * \file test_gather_nd_tiling.cpp
 * \brief the ut of gather_nd_tiling (KirinX90 / DAV_3003 / arch31)
 *
 * Ported from the source package's op/tests/tiling/test_tiling_gtest.cpp
 * (pattern B / OpTilingContextBuilder harness) onto the ops-nn repository
 * harness (gert::TilingContextFaker + fe::PlatFormInfos, same convention as
 * index/scatter_add/tests/ut/op_host/arch35/test_scatter_add_tiling.cpp).
 *
 * What is under test
 *   The host-side TilingFunc registered by op_host/arch31/gather_nd_tiling.cpp
 *   (IMPL_OP_OPTILING(GatherNd)), resolved through
 *   gert::OpImplRegistry::GetInstance().GetOpImpl("GatherNd")->tiling. Runs on
 *   the local x86 host — no Ascend NPU involved. For a kirinx90 UT build only
 *   the arch31 tiling TU is compiled into ${OPHOST_NAME}_tiling_obj, so the
 *   registered tiling is the arch31 implementation under test.
 *
 * Oracle independence
 *   The TilingData layout is hand-transcribed from the source design
 *   (design/TilingContract.md §3.1, 172 B, 11 fields) into the local struct
 *   GatherNdTilingDataOracle. The op's tiling_data header is deliberately NOT
 *   included so the oracle stays independent of the implementation.
 *
 * PLATFORM MOCK
 *   The tiling reads chip parameters through platform_ascendc::PlatformAscendC
 *   over fe::PlatFormInfos. Verified key mapping (tiling-ut-harness
 *   references/platform-mock.md): SoCInfo.ai_core_cnt -> GetCoreNumAiv();
 *   AICoreSpec.ub_size -> GetCoreMemSize(CoreMemType::UB, ...). Values are the
 *   KirinX90 (DAV_3003) model facts (kirin-env.json: soc_version=KirinX90,
 *   arch_code=3003; ai_core_cnt=1, ub_size=122880 user-usable). Each case
 *   builds its own PlatFormInfos from the compile-info JSON via
 *   GetPlatFormInfos (test_cube_util.h).
 *
 * Oracle rules (identical to the source UT's pinned expectations)
 *   - N = prod(indices.shape[:-1]); A = prod(x.shape[K:]) (1 if K==rank(x));
 *     rowBytes = A * elemSize; strides[k] = prod(x.shape[k+1:K]);
 *     xDims[k] = x.shape[k]; batchRows = min(N, 8192/K); chunkBytes = 32768;
 *     negIndexSupport = attr negative_index_support; blockDim = 1 (contract);
 *     tilingKey = x dtype's C_DT value (float32=0, float16=1, int16=6,
 *     int32=3, int8=2, uint8=4) — FastEncodeTilingKeyDirect encodes the
 *     DATATYPE raw value in the low 8 bits, BUFFER_MODE=1 contributes 0.
 *   - Empty output (N==0 || rowBytes==0): N retained, all other fields 0,
 *     blockDim=1, key still set, workspace slot still declared.
 *   - Workspace: 1 slot of 32768 bytes (zero-source slot).
 *   - Validation exits (each returns GRAPH_FAILED): x dtype whitelist,
 *     indices int32, ND-only format, ranks in [1,8], dims in [0, 2^63-1],
 *     K in [1, rank(x)], output rank in [1,8], y.shape consistency,
 *     coreNum > 0, ubSize > 0, context != nullptr.
 */

#include <iostream>
#include <vector>
#include <cstring>
#include <memory>
#include <string>
#include <gtest/gtest.h>

#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"

using namespace std;
using namespace ge;

namespace {

// ---------------------------------------------------------------------------
// Contract constants (TilingContract.md §3.3 / HostTiling.md §4/§5).
// ---------------------------------------------------------------------------
constexpr uint64_t kChunkBytes = 32768;
constexpr uint32_t kKirinCoreNum = 1u;     // KirinX90 ai_core_cnt
constexpr uint32_t kKirinUbSize = 122880u; // KirinX90 ub_size (user-usable)

// ---------------------------------------------------------------------------
// TilingData oracle struct — hand-transcribed from TilingContract.md §3.1
// (172 B, 11 fields). Deliberately NOT the op's gather_nd_tiling_data.h.
// ---------------------------------------------------------------------------
#pragma pack(push, 1)
struct GatherNdTilingDataOracle {
    uint64_t N;              // output rows = prod(indices.shape[:-1])
    uint64_t A;              // elems per row = prod(x.shape[K:]) (1 if K==rank(x))
    uint64_t rowBytes;       // A * elemSize
    uint64_t strides[8];     // strides[k] = prod(x.shape[k+1:K]), k<K; 0 after
    uint32_t K;              // indices.shape[-1], 1..rank(x)
    uint32_t elemSize;       // x dtype byte width {1,2,4}
    uint64_t xDims[8];       // x.shape[0..K-1]; 0 after
    uint32_t batchRows;      // B = min(N, 8192/K); 0 when N==0
    uint32_t chunkBytes;     // fixed 32768 (0 on the empty path)
    uint8_t negIndexSupport; // {0,1}
    uint8_t reserved[3];     // 0
};
#pragma pack(pop)
static_assert(sizeof(GatherNdTilingDataOracle) == 172, "TilingContract.md §3.1 pins GatherNdTilingData at 172 bytes");

// ---------------------------------------------------------------------------
// Case parameter
// ---------------------------------------------------------------------------
struct GatherNdCaseParam {
    ge::DataType xDtype = ge::DT_FLOAT;
    ge::DataType indicesDtype = ge::DT_INT32;
    gert::StorageShape xShape;
    gert::StorageShape indicesShape;
    gert::StorageShape yShape;
    bool negativeIndexSupport = false;
    ge::Format xFmt = ge::FORMAT_ND;
    ge::Format iFmt = ge::FORMAT_ND;
    ge::Format yFmt = ge::FORMAT_ND;
    uint32_t coreNum = kKirinCoreNum;
    uint32_t ubSize = kKirinUbSize;
};

// Dummy compile info: GatherNdCompileInfo is an empty struct and the arch31
// tiling neither reads nor parses it (TilingParse is a no-op).
struct GatherNdDummyCompileInfo {};

// ---------------------------------------------------------------------------
// Execute one tiling call. Fills *outRet (GRAPH_SUCCESS / GRAPH_FAILED) and,
// on success, the tiling data oracle + blockDim + tilingKey + workspace[0].
// ---------------------------------------------------------------------------
static void RunGatherNdTiling(const GatherNdCaseParam& p, ge::graphStatus* outRet, GatherNdTilingDataOracle* td,
                              uint32_t* blockDim, uint64_t* tilingKey, size_t* wsSize)
{
    *outRet = ge::GRAPH_FAILED;
    if (td != nullptr) {
        memset(td, 0, sizeof(*td));
    }
    if (blockDim != nullptr) {
        *blockDim = 0u;
    }
    if (tilingKey != nullptr) {
        *tilingKey = 0u;
    }
    if (wsSize != nullptr) {
        *wsSize = 0u;
    }

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": )" +
                                 to_string(p.ubSize) +
                                 R"(, "L2_SIZE": 33554432, "L1_SIZE": 1048576,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": )" +
                                 to_string(p.coreNum) + R"(}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // compile info
    GatherNdDummyCompileInfo compile_info;

    std::string op_type("GatherNd");
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(impl, nullptr);
    auto tiling_func = impl->tiling;
    ASSERT_NE(tiling_func, nullptr);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    gert::StorageShape xShape = p.xShape;
    gert::StorageShape indicesShape = p.indicesShape;
    gert::StorageShape yShape = p.yShape;

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &indicesShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, p.xDtype, p.xFmt, p.xFmt)
                      .NodeInputTd(1, p.indicesDtype, p.iFmt, p.iFmt)
                      .NodeOutputTd(0, p.xDtype, p.yFmt, p.yFmt)
                      .NodeAttrs(
                          {{"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(p.negativeIndexSupport)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    *outRet = tiling_func(tiling_context);
    if (*outRet != ge::GRAPH_SUCCESS) {
        return;
    }
    if (blockDim != nullptr) {
        *blockDim = tiling_context->GetBlockDim();
    }
    if (tilingKey != nullptr) {
        *tilingKey = tiling_context->GetTilingKey();
    }
    if (td != nullptr) {
        auto raw = tiling_context->GetRawTilingData();
        ASSERT_NE(raw, nullptr);
        ASSERT_GE(raw->GetCapacity(), sizeof(GatherNdTilingDataOracle));
        memcpy(td, raw->GetData(), sizeof(GatherNdTilingDataOracle));
    }
    if (wsSize != nullptr) {
        size_t* ws = tiling_context->GetWorkspaceSizes(1);
        if (ws != nullptr) {
            *wsSize = ws[0];
        }
    }
}

static uint64_t Prod(const vector<int64_t>& dims, size_t from, size_t to)
{
    uint64_t p = 1u;
    for (size_t k = from; k < to; ++k) {
        p *= static_cast<uint64_t>(dims[k]);
    }
    return p;
}

static uint32_t ElemSizeOf(ge::DataType dt)
{
    switch (dt) {
        case ge::DT_FLOAT:
        case ge::DT_INT32:
            return 4u;
        case ge::DT_FLOAT16:
        case ge::DT_INT16:
            return 2u;
        case ge::DT_INT8:
        case ge::DT_UINT8:
            return 1u;
        default:
            return 0u;
    }
}

static uint32_t ExpectedBatchRows(uint64_t n, uint32_t k)
{
    return (n == 0) ? 0u : static_cast<uint32_t>(n < 8192u / k ? n : 8192u / k);
}

class GatherNdTilingUT : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GatherNdTilingUT SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GatherNdTilingUT TearDown" << std::endl; }
};

// ===========================================================================
// Feature cases — success path. Oracle rules from HostTiling.md §3.2/§7.1 and
// TilingContract.md §3.2/§4.1 (K0 route).
// ===========================================================================

// K = rank(x): each index tuple collects a scalar tail slice (A = 1).
// x=[4,5] f32, indices=[3,2] -> K=2, N=3, A=1, rowBytes=4, elemSize=4,
// strides=[5,1,0..], xDims=[4,5,0..], batchRows=min(3,8192/2)=3.
TEST_F(GatherNdTilingUT, ScalarSliceKEqualsRank)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{3, 2}, {3, 2}};
    p.yShape = {{3}, {3}};
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.N, 3u);
    EXPECT_EQ(td.A, 1u);
    EXPECT_EQ(td.rowBytes, 4u);
    EXPECT_EQ(td.K, 2u);
    EXPECT_EQ(td.elemSize, 4u);
    EXPECT_EQ(td.strides[0], 5u);
    EXPECT_EQ(td.strides[1], 1u);
    EXPECT_EQ(td.strides[2], 0u);
    EXPECT_EQ(td.xDims[0], 4u);
    EXPECT_EQ(td.xDims[1], 5u);
    EXPECT_EQ(td.xDims[2], 0u);
    EXPECT_EQ(td.batchRows, 3u);
    EXPECT_EQ(td.chunkBytes, static_cast<uint32_t>(kChunkBytes));
    EXPECT_EQ(td.negIndexSupport, 0u);
    EXPECT_EQ(td.reserved[0], 0u);
    // Single-core + dtype tiling key (float32 -> C_DT 0).
    EXPECT_EQ(blockDim, 1u);
    EXPECT_EQ(tilingKey, 0u);
    EXPECT_EQ(wsSize, static_cast<size_t>(kChunkBytes));
}

// K < rank(x): each tuple collects a tail slice with A > 1.
// x=[2,3,4] f32, indices=[2,2] -> K=2, N=2, A=4, rowBytes=16,
// strides=[3,1], xDims=[2,3], batchRows=2.
TEST_F(GatherNdTilingUT, TailSliceKLtRank)
{
    GatherNdCaseParam p;
    p.xShape = {{2, 3, 4}, {2, 3, 4}};
    p.indicesShape = {{2, 2}, {2, 2}};
    p.yShape = {{2, 4}, {2, 4}};
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.N, 2u);
    EXPECT_EQ(td.A, 4u);
    EXPECT_EQ(td.rowBytes, 16u);
    EXPECT_EQ(td.K, 2u);
    EXPECT_EQ(td.elemSize, 4u);
    EXPECT_EQ(td.strides[0], 3u);
    EXPECT_EQ(td.strides[1], 1u);
    EXPECT_EQ(td.xDims[0], 2u);
    EXPECT_EQ(td.xDims[1], 3u);
    EXPECT_EQ(td.batchRows, 2u);
    EXPECT_EQ(td.chunkBytes, static_cast<uint32_t>(kChunkBytes));
    EXPECT_EQ(blockDim, 1u);
    EXPECT_EQ(tilingKey, 0u);
}

// K = 1: whole-slice along the first dim (A = prod(x.shape[1:])).
// x=[10,20] f32, indices=[5,1] -> K=1, N=5, A=20, rowBytes=80,
// strides=[1,0..], xDims=[10,0..], batchRows=5.
TEST_F(GatherNdTilingUT, WholeSliceKOne)
{
    GatherNdCaseParam p;
    p.xShape = {{10, 20}, {10, 20}};
    p.indicesShape = {{5, 1}, {5, 1}};
    p.yShape = {{5, 20}, {5, 20}};
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.N, 5u);
    EXPECT_EQ(td.A, 20u);
    EXPECT_EQ(td.rowBytes, 80u);
    EXPECT_EQ(td.K, 1u);
    EXPECT_EQ(td.elemSize, 4u);
    EXPECT_EQ(td.strides[0], 1u);
    EXPECT_EQ(td.strides[1], 0u);
    EXPECT_EQ(td.xDims[0], 10u);
    EXPECT_EQ(td.xDims[1], 0u);
    EXPECT_EQ(td.batchRows, 5u);
    EXPECT_EQ(td.chunkBytes, static_cast<uint32_t>(kChunkBytes));
    EXPECT_EQ(blockDim, 1u);
    EXPECT_EQ(tilingKey, 0u);
}

// rowBytes > chunkBytes: intra-row chunk loop (chunkBytes stays 32768).
// x=[10000,10000] f32, K=1 -> A=10000, rowBytes=40000 > 32768.
TEST_F(GatherNdTilingUT, ChunkLoopRowBytesExceedsChunk)
{
    GatherNdCaseParam p;
    p.xShape = {{10000, 10000}, {10000, 10000}};
    p.indicesShape = {{2, 1}, {2, 1}};
    p.yShape = {{2, 10000}, {2, 10000}};
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.N, 2u);
    EXPECT_EQ(td.A, 10000u);
    EXPECT_EQ(td.rowBytes, 40000u); // > chunkBytes
    EXPECT_EQ(td.K, 1u);
    EXPECT_EQ(td.elemSize, 4u);
    EXPECT_EQ(td.strides[0], 1u);
    EXPECT_EQ(td.xDims[0], 10000u);
    EXPECT_EQ(td.batchRows, 2u); // min(2, 8192/1)
    EXPECT_EQ(td.chunkBytes, static_cast<uint32_t>(kChunkBytes));
    EXPECT_EQ(blockDim, 1u);
    EXPECT_EQ(tilingKey, 0u);
}

// batchRows cap: B = min(N, 8192/K) keeps idxBuf <= 32KB.
// x=[10000,2] f32, indices=[20000,2] -> K=2, N=20000, batchRows=min(20000,4096).
TEST_F(GatherNdTilingUT, BatchRowsCap)
{
    GatherNdCaseParam p;
    p.xShape = {{10000, 2}, {10000, 2}};
    p.indicesShape = {{20000, 2}, {20000, 2}};
    p.yShape = {{20000}, {20000}};
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.N, 20000u);
    EXPECT_EQ(td.K, 2u);
    EXPECT_EQ(td.A, 1u);
    EXPECT_EQ(td.rowBytes, 4u);
    EXPECT_EQ(td.strides[0], 2u);
    EXPECT_EQ(td.strides[1], 1u);
    EXPECT_EQ(td.xDims[0], 10000u);
    EXPECT_EQ(td.xDims[1], 2u);
    EXPECT_EQ(td.batchRows, 4096u); // 8192/2 = 4096
    EXPECT_EQ(td.chunkBytes, static_cast<uint32_t>(kChunkBytes));
    EXPECT_EQ(blockDim, 1u);
    EXPECT_EQ(tilingKey, 0u);
}

// Attr negative_index_support = true flows into negIndexSupport=1.
TEST_F(GatherNdTilingUT, NegativeIndexSupportAttrTrue)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{3, 2}, {3, 2}};
    p.yShape = {{3}, {3}};
    p.negativeIndexSupport = true;
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.negIndexSupport, 1u);
    EXPECT_EQ(td.N, 3u);
    EXPECT_EQ(td.K, 2u);
    EXPECT_EQ(td.A, 1u);
    EXPECT_EQ(td.rowBytes, 4u);
    EXPECT_EQ(td.elemSize, 4u);
    EXPECT_EQ(td.batchRows, 3u);
    EXPECT_EQ(td.chunkBytes, static_cast<uint32_t>(kChunkBytes));
    EXPECT_EQ(blockDim, 1u);
    EXPECT_EQ(tilingKey, 0u);
}

// blockDim is a contract constant 1 — NOT derived from the runtime core count.
// Mock a higher core count and prove blockDim stays 1.
TEST_F(GatherNdTilingUT, BlockDimFixedToSingleCore)
{
    GatherNdCaseParam p;
    p.xShape = {{20000, 4}, {20000, 4}};
    p.indicesShape = {{30000, 1}, {30000, 1}};
    p.yShape = {{30000, 4}, {30000, 4}};
    p.coreNum = 8u; // deliberately not the default KirinX90 1-core
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.N, 30000u);
    EXPECT_EQ(td.K, 1u);
    EXPECT_EQ(td.A, 4u);
    EXPECT_EQ(td.rowBytes, 16u);
    EXPECT_EQ(td.batchRows, 8192u); // min(30000, 8192/1)
    EXPECT_EQ(blockDim, 1u);        // fixed single core, not 8
    EXPECT_EQ(tilingKey, 0u);
}

// Workspace zero-source slot (D2 adapt): 1 slot of chunkBytes (32768).
TEST_F(GatherNdTilingUT, WorkspaceZeroSourceSlot)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{3, 2}, {3, 2}};
    p.yShape = {{3}, {3}};
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.N, 3u);
    EXPECT_EQ(td.A, 1u);
    EXPECT_EQ(td.rowBytes, 4u);
    EXPECT_EQ(td.batchRows, 3u);
    EXPECT_EQ(td.chunkBytes, static_cast<uint32_t>(kChunkBytes));
    // workspace slot contract
    EXPECT_EQ(wsSize, static_cast<size_t>(kChunkBytes));
    EXPECT_EQ(blockDim, 1u);
    EXPECT_EQ(tilingKey, 0u);
}

// N == 0 empty output: TilingData N=0/batchRows=0, rest 0, blockDim=1, key set,
// workspace slot still declared; kernel early-returns.
TEST_F(GatherNdTilingUT, EmptyOutputReturnsSuccess)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{0, 2}, {0, 2}};
    p.yShape = {{0}, {0}};
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.N, 0u);
    EXPECT_EQ(td.A, 0u);
    EXPECT_EQ(td.rowBytes, 0u);
    EXPECT_EQ(td.K, 0u);
    EXPECT_EQ(td.batchRows, 0u);
    EXPECT_EQ(td.chunkBytes, 0u); // empty path leaves fields 0
    EXPECT_EQ(wsSize, static_cast<size_t>(kChunkBytes));
    EXPECT_EQ(blockDim, 1u);
    EXPECT_EQ(tilingKey, 0u);
}

// rowBytes == 0 empty output: x tail dim 0 makes A=0 -> rowBytes=0.
// x=[4,0] f32, indices=[2,1] (K=1): A=prod(x.shape[1:])=0, rowBytes=0; N=2
// retained on the empty path.
TEST_F(GatherNdTilingUT, RowBytesZeroShortCircuit)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 0}, {4, 0}};
    p.indicesShape = {{2, 1}, {2, 1}};
    p.yShape = {{2, 0}, {2, 0}};
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.N, 2u);
    EXPECT_EQ(td.A, 0u);
    EXPECT_EQ(td.rowBytes, 0u); // empty trigger
    EXPECT_EQ(td.batchRows, 0u);
    EXPECT_EQ(wsSize, static_cast<size_t>(kChunkBytes));
    EXPECT_EQ(blockDim, 1u);
    EXPECT_EQ(tilingKey, 0u);
}

// ===========================================================================
// elemSize / tilingKey mapping for all 6 spec dtype combos.
// Row: x=[4,5], indices=[3,2] -> K=rank(x)=2 -> A=1, rowBytes=elemSize.
// tilingKey = x dtype's C_DT value (float32=0, float16=1, int16=6, int32=3,
// int8=2, uint8=4).
// ===========================================================================

TEST_F(GatherNdTilingUT, ElemSizeFloat32)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{3, 2}, {3, 2}};
    p.yShape = {{3}, {3}};
    p.xDtype = ge::DT_FLOAT;
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.elemSize, 4u);
    EXPECT_EQ(td.rowBytes, 4u);
    EXPECT_EQ(td.N, 3u);
    EXPECT_EQ(td.K, 2u);
    EXPECT_EQ(blockDim, 1u);
    EXPECT_EQ(tilingKey, 0u); // C_DT float32
}

TEST_F(GatherNdTilingUT, ElemSizeFloat16)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{3, 2}, {3, 2}};
    p.yShape = {{3}, {3}};
    p.xDtype = ge::DT_FLOAT16;
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.elemSize, 2u);
    EXPECT_EQ(td.rowBytes, 2u);
    EXPECT_EQ(td.N, 3u);
    EXPECT_EQ(td.K, 2u);
    EXPECT_EQ(blockDim, 1u);
    EXPECT_EQ(tilingKey, 1u); // C_DT float16
}

TEST_F(GatherNdTilingUT, ElemSizeInt16)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{3, 2}, {3, 2}};
    p.yShape = {{3}, {3}};
    p.xDtype = ge::DT_INT16;
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.elemSize, 2u);
    EXPECT_EQ(td.rowBytes, 2u);
    EXPECT_EQ(td.N, 3u);
    EXPECT_EQ(td.K, 2u);
    EXPECT_EQ(blockDim, 1u);
    EXPECT_EQ(tilingKey, 6u); // C_DT int16
}

TEST_F(GatherNdTilingUT, ElemSizeInt32)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{3, 2}, {3, 2}};
    p.yShape = {{3}, {3}};
    p.xDtype = ge::DT_INT32;
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.elemSize, 4u);
    EXPECT_EQ(td.rowBytes, 4u);
    EXPECT_EQ(td.N, 3u);
    EXPECT_EQ(td.K, 2u);
    EXPECT_EQ(blockDim, 1u);
    EXPECT_EQ(tilingKey, 3u); // C_DT int32
}

TEST_F(GatherNdTilingUT, ElemSizeInt8)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{3, 2}, {3, 2}};
    p.yShape = {{3}, {3}};
    p.xDtype = ge::DT_INT8;
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.elemSize, 1u);
    EXPECT_EQ(td.rowBytes, 1u);
    EXPECT_EQ(td.N, 3u);
    EXPECT_EQ(td.K, 2u);
    EXPECT_EQ(blockDim, 1u);
    EXPECT_EQ(tilingKey, 2u); // C_DT int8
}

TEST_F(GatherNdTilingUT, ElemSizeUint8)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{3, 2}, {3, 2}};
    p.yShape = {{3}, {3}};
    p.xDtype = ge::DT_UINT8;
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_EQ(td.elemSize, 1u);
    EXPECT_EQ(td.rowBytes, 1u);
    EXPECT_EQ(td.N, 3u);
    EXPECT_EQ(td.K, 2u);
    EXPECT_EQ(blockDim, 1u);
    EXPECT_EQ(tilingKey, 4u); // C_DT uint8
}

// ===========================================================================
// Validation / exception cases — every exit of the HostTiling.md §3.1 chain
// (dtype -> format -> rank/K -> shape) plus the §9 platform-info exit and the
// A10 null-context guard. Each returns GRAPH_FAILED.
// ===========================================================================

// x dtype outside the 6-dtype whitelist.
TEST_F(GatherNdTilingUT, InputDtypeOutsideWhitelist)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{3, 2}, {3, 2}};
    p.yShape = {{3}, {3}};
    p.xDtype = ge::DT_BOOL; // outside {float32,float16,int16,int32,int8,uint8}
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    EXPECT_NE(ret, ge::GRAPH_SUCCESS); // expect rejection at tiling
}

// indices dtype must be int32.
TEST_F(GatherNdTilingUT, IndicesDtypeNotInt32)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{3, 2}, {3, 2}};
    p.yShape = {{3}, {3}};
    p.indicesDtype = ge::DT_FLOAT; // inconsistent with the int32 index contract
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    EXPECT_NE(ret, ge::GRAPH_SUCCESS);
}

// Only ND format is supported; feed x as FRACTAL_Z.
TEST_F(GatherNdTilingUT, NonNDFormatRejected)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{3, 2}, {3, 2}};
    p.yShape = {{3}, {3}};
    p.xFmt = ge::FORMAT_FRACTAL_Z; // private layout, not ND
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    EXPECT_NE(ret, ge::GRAPH_SUCCESS);
}

// Output shape must equal indices.shape[:-1] + x.shape[K:] — y=[3,4] instead
// of [3,5].
TEST_F(GatherNdTilingUT, OutputShapeMismatch)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{3, 2}, {3, 2}};
    p.yShape = {{3, 4}, {3, 4}}; // derived [3,5]
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    EXPECT_NE(ret, ge::GRAPH_SUCCESS);
}

// K > rank(x) — spec boundary_conditions "K > rank(x) → 报错（shape_mismatch）".
TEST_F(GatherNdTilingUT, KExceedsRank)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{2, 3}, {2, 3}}; // K=3 > rank(x)=2
    p.yShape = {{2, 5}, {2, 5}};
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    EXPECT_NE(ret, ge::GRAPH_SUCCESS);
}

// K < 1 — the divisor/index depth K must be in [1, rank(x)].
TEST_F(GatherNdTilingUT, KZeroRejected)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{3, 0}, {3, 0}}; // K = 0
    p.yShape = {{3, 5}, {3, 5}};
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    EXPECT_NE(ret, ge::GRAPH_SUCCESS);
}

// A dim outside [0, 2^63-1] (dynamic-shape unknown -1) is rejected.
TEST_F(GatherNdTilingUT, NegativeDimRejected)
{
    GatherNdCaseParam p;
    p.xShape = {{-1, 5}, {-1, 5}}; // dim -1 outside [0, 2^63-1]
    p.indicesShape = {{3, 2}, {3, 2}};
    p.yShape = {{3, 5}, {3, 5}};
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    EXPECT_NE(ret, ge::GRAPH_SUCCESS);
}

// Output rank > 8 (rank(indices)-1 + rank(x)-K).
TEST_F(GatherNdTilingUT, OutputRankExceedsEight)
{
    GatherNdCaseParam p;
    p.xShape = {{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}};                                     // rank 8
    p.indicesShape = {{2, 2, 2, 2, 2, 2, 2, 1}, {2, 2, 2, 2, 2, 2, 2, 1}};                               // rank 8, K=1
    p.yShape = {{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}}; // rank 14
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    EXPECT_NE(ret, ge::GRAPH_SUCCESS);
}

// Rank out of range: rank(x)=9 (upper+1) and 0D scalar (lower-1).
TEST_F(GatherNdTilingUT, RankOutOfRange)
{
    // upper+1: x rank 9
    {
        GatherNdCaseParam p;
        p.xShape = {{2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2}}; // rank 9
        p.indicesShape = {{2, 2}, {2, 2}};
        p.yShape = {{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}};
        ge::graphStatus ret;
        GatherNdTilingDataOracle td;
        uint32_t blockDim;
        uint64_t tilingKey;
        size_t wsSize;
        RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);
        EXPECT_NE(ret, ge::GRAPH_SUCCESS);
    }
    // lower-1: 0D scalar x
    {
        GatherNdCaseParam p;
        p.xShape = {{}, {}}; // 0D scalar — rank 0
        p.indicesShape = {{1, 1}, {1, 1}};
        p.yShape = {{1, 1}, {1, 1}};
        ge::graphStatus ret;
        GatherNdTilingDataOracle td;
        uint32_t blockDim;
        uint64_t tilingKey;
        size_t wsSize;
        RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);
        EXPECT_NE(ret, ge::GRAPH_SUCCESS);
    }
}

// Platform config — coreNum == 0 (GetPlatformInfo fails -> GRAPH_FAILED).
TEST_F(GatherNdTilingUT, CoreNumZeroRejected)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{3, 2}, {3, 2}};
    p.yShape = {{3}, {3}};
    p.coreNum = 0u;
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    EXPECT_NE(ret, ge::GRAPH_SUCCESS);
}

// Platform config — ubSize == 0 (GetPlatformInfo fails -> GRAPH_FAILED).
TEST_F(GatherNdTilingUT, UbSizeZeroRejected)
{
    GatherNdCaseParam p;
    p.xShape = {{4, 5}, {4, 5}};
    p.indicesShape = {{3, 2}, {3, 2}};
    p.yShape = {{3}, {3}};
    p.ubSize = 0u;
    ge::graphStatus ret;
    GatherNdTilingDataOracle td;
    uint32_t blockDim;
    uint64_t tilingKey;
    size_t wsSize;
    RunGatherNdTiling(p, &ret, &td, &blockDim, &tilingKey, &wsSize);

    EXPECT_NE(ret, ge::GRAPH_SUCCESS);
}

// A10: tiling(nullptr) guard.
TEST_F(GatherNdTilingUT, NullContextGuard)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherNd");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    EXPECT_NE(impl->tiling(nullptr), ge::GRAPH_SUCCESS);
}

} // namespace
