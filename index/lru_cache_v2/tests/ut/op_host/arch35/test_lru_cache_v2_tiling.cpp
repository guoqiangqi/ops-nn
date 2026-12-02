/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <gtest/gtest.h>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../../../tests/ut/common/any_value.h"
#include "../../../../op_host/arch35/lru_cache_v2_tiling_arch35.h"

using namespace ge;
using namespace ut_util;

namespace {
class LRUCacheV2TilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "LRUCacheV2 Tiling Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "LRUCacheV2 Tiling Test TearDown" << std::endl; }
};

struct TilingResult {
    ge::graphStatus status;
    uint32_t tilingKey;
    uint32_t blockDim;
    size_t workspaceBytes;
};

// Builds a well-formed context (every shape constraint satisfied) for the
// given index dtype / tag_num / embedding_dim and runs the tiling.
// cacheSizeOverride < 0 means "consistent" (tag_num * embedding_dim); any
// other value is used verbatim as the cache tensor's element count.
TilingResult RunTiling(ge::DataType indexDtype, int64_t tagNum, int64_t embeddingDim, int64_t rows, int64_t indexLen,
                       int64_t cacheSizeOverride = -1)
{
    const int64_t cacheSize = cacheSizeOverride >= 0 ? cacheSizeOverride : tagNum * embeddingDim;
    std::string compileInfoString = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 40}
                         })";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    std::string opType("LRUCacheV2");
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    EXPECT_NE(opImpl, nullptr);
    if (opImpl == nullptr) {
        return TilingResult{};
    }
    auto tilingFunc = opImpl->tiling;

    // The tiling context builder requires a non-null compile info (without it
    // Build() silently yields a null context). The tiling itself never reads it.
    optiling::LRUCacheV2CompileInfo compileInfo{};
    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspaceSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    EXPECT_NE(param, nullptr);
    if (param == nullptr) {
        return TilingResult{};
    }

    gert::StorageShape indexListShape = {{indexLen}, {indexLen}};
    gert::StorageShape dataShape = {{rows, embeddingDim}, {rows, embeddingDim}};
    gert::StorageShape cacheShape = {{cacheSize}, {cacheSize}};
    gert::StorageShape tagShape = {{tagNum}, {tagNum}};
    gert::StorageShape lastCallShape = {{1}, {1}};
    // output shapes follow the inputs (in-place data/cache/tag, index-list
    // shaped lists, scalar count); explicit shapes keep the context build valid
    gert::StorageShape outDataShape = {{rows, embeddingDim}, {rows, embeddingDim}};
    gert::StorageShape outCacheShape = {{cacheSize}, {cacheSize}};
    gert::StorageShape outTagShape = {{tagNum}, {tagNum}};
    gert::StorageShape outOffsetShape = {{indexLen}, {indexLen}};
    gert::StorageShape outNotInCacheShape = {{indexLen}, {indexLen}};
    gert::StorageShape outNumShape = {{1}, {1}};

    // The faker object owns the context memory (Build() only hands out a
    // holder), so it must stay alive for as long as the context is used:
    // never chain Build() on a temporary.
    gert::TilingContextFaker faker;
    faker.SetOpType("LRUCacheV2")
        .NodeIoNum(5, 6)
        .IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&indexListShape, &dataShape, &cacheShape, &tagShape, &lastCallShape})
        .OutputShapes({&outDataShape, &outCacheShape, &outTagShape, &outOffsetShape, &outNotInCacheShape, &outNumShape})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(3, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(4, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(5, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"pre_route_count", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
        .TilingData(param.get())
        .Workspace(workspaceSize);
    auto holder = faker.Build();
    auto* tilingContext = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(tilingContext, nullptr);
    if (tilingContext == nullptr || tilingContext->GetPlatformInfo() == nullptr) {
        return TilingResult{};
    }
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    TilingResult result{};
    result.status = tilingFunc(tilingContext);
    result.tilingKey = tilingContext->GetTilingKey();
    result.blockDim = tilingContext->GetBlockDim();
    auto actualWorkspaceSizes = tilingContext->GetWorkspaceSizes(1);
    EXPECT_NE(actualWorkspaceSizes, nullptr);
    result.workspaceBytes = actualWorkspaceSizes != nullptr ? actualWorkspaceSizes[0] : 0;
    return result;
}
} // namespace

TEST_F(LRUCacheV2TilingTest, tiling_succeed)
{
    auto r = RunTiling(ge::DT_INT32, /*tagNum=*/512, /*embeddingDim=*/8, /*rows=*/128, /*indexLen=*/128);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, 0);
    EXPECT_EQ(r.blockDim, 1);
    constexpr size_t ASCENDC_TOOLS_WORKSPACE = 16 * 1024 * 1024;
    EXPECT_GE(r.workspaceBytes, ASCENDC_TOOLS_WORKSPACE);
}

// index_offset_list holds a flattened-cache element offset up to
// (tag_num - 1) * embedding_dim, written back as int32 on the int32 path.
TEST_F(LRUCacheV2TilingTest, int32_offset_beyond_int32_max_rejected)
{
    constexpr int64_t tagNum = 1 << 20; // the largest allowed tag_num
    // (2^20 - 1) * 2049 = 2148530175 > INT32_MAX
    auto r = RunTiling(ge::DT_INT32, tagNum, /*embeddingDim=*/2049, /*rows=*/tagNum, /*indexLen=*/128);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

TEST_F(LRUCacheV2TilingTest, int32_offset_at_boundary_accepted)
{
    constexpr int64_t tagNum = 1 << 20;
    // (2^20 - 1) * 2048 = INT32_MAX - 2047: the largest product that fits
    auto r = RunTiling(ge::DT_INT32, tagNum, /*embeddingDim=*/2048, /*rows=*/tagNum, /*indexLen=*/128);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
}

TEST_F(LRUCacheV2TilingTest, int64_path_has_no_offset_limit)
{
    constexpr int64_t tagNum = 1 << 20;
    // the same shape the int32 path rejects
    auto r = RunTiling(ge::DT_INT64, tagNum, /*embeddingDim=*/2049, /*rows=*/tagNum, /*indexLen=*/128);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
}

// Every check that involves a product is written in division form and the
// tag_num cap runs before any multiplication, so no input can overflow int64.
TEST_F(LRUCacheV2TilingTest, absurd_tag_size_rejected_before_any_product)
{
    // 2^40 * 2^30 = 2^70 would overflow int64 in a naive product
    auto r = RunTiling(ge::DT_INT32, int64_t(1) << 40, int64_t(1) << 30, /*rows=*/1, /*indexLen=*/1, /*cacheSize=*/0);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

TEST_F(LRUCacheV2TilingTest, absurd_embedding_dim_rejected)
{
    // 64 * 2^58 = 2^64 wraps to 0, so an empty cache would "match" a naive
    // consistency check; (tag_num - 1) * emb would wrap negative and slip past
    // a naive int32-offset check. Must be rejected outright.
    auto r = RunTiling(ge::DT_INT32, /*tagNum=*/64, int64_t(1) << 58, /*rows=*/1, /*indexLen=*/1, /*cacheSize=*/0);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

// The kernel turns slot / row indices into int64 GM byte offsets
// (index * embedding_dim * dtype size); the tiling must refuse shapes whose
// total cache or data byte size would wrap, in int64 form as well.
TEST_F(LRUCacheV2TilingTest, cache_bytes_overflow_rejected_int64_path)
{
    // reviewer witness: tag 64, embedding_dim 2^57-1, float data -> the
    // per-slot byte offset 63 * embedding_dim * 4 wraps int64
    auto r = RunTiling(ge::DT_INT64, /*tagNum=*/64, (int64_t(1) << 57) - 1, /*rows=*/1, /*indexLen=*/1,
                       /*cacheSize=*/0);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

TEST_F(LRUCacheV2TilingTest, cache_bytes_overflow_rejected_large_tag)
{
    // tag 2^20 * embedding_dim 2^43 elements -> 2^63 elements, wraps in bytes
    auto r = RunTiling(ge::DT_INT64, /*tagNum=*/1 << 20, int64_t(1) << 43, /*rows=*/1, /*indexLen=*/1,
                       /*cacheSize=*/0);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

TEST_F(LRUCacheV2TilingTest, data_bytes_overflow_rejected_int64_path)
{
    // rows 2^62 * embedding_dim 8 * 4 bytes wraps int64
    auto r = RunTiling(ge::DT_INT64, /*tagNum=*/512, /*embeddingDim=*/8, /*rows=*/int64_t(1) << 62,
                       /*indexLen=*/1, /*cacheSize=*/512 * 8);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

TEST_F(LRUCacheV2TilingTest, large_but_representable_sizes_accepted)
{
    // just under the data byte bound: rows 2^57 * 8 * 4 bytes = 2^62
    auto r = RunTiling(ge::DT_INT64, /*tagNum=*/512, /*embeddingDim=*/8, /*rows=*/int64_t(1) << 57,
                       /*indexLen=*/1, /*cacheSize=*/512 * 8);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
}

TEST_F(LRUCacheV2TilingTest, cache_size_off_by_one_rejected)
{
    constexpr int64_t tagNum = 512;
    constexpr int64_t emb = 8;
    auto r = RunTiling(ge::DT_INT32, tagNum, emb, /*rows=*/128, /*indexLen=*/128, tagNum * emb - 1);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

TEST_F(LRUCacheV2TilingTest, cache_size_multiple_of_tag_but_wrong_dim_rejected)
{
    // divisible by tag_num, yet the quotient is not embedding_dim
    constexpr int64_t tagNum = 512;
    constexpr int64_t emb = 8;
    auto r = RunTiling(ge::DT_INT32, tagNum, emb, /*rows=*/128, /*indexLen=*/128, tagNum * emb * 2);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}
