/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "base/context_builder/op_tiling_context_builder.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/index_put_v2_global_sort_tiling.h"
#include "../../../../op_kernel/arch35/index_put_v2_tiling_data.h"
#include <cstring>
#include <tuple>
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint64_t DEFAULT_UB_BYTES = 262144;
constexpr uint64_t PHASE3_TEST_UB_BYTES = 192 * 1024;
constexpr uint32_t PLATFORM_AIV_CORES = 56;
constexpr uint32_t MIN_COLUMN_BYTES = 512;
constexpr int64_t DEFAULT_COLUMNS = 4;
constexpr int64_t DEFAULT_INDEX_COUNT = 10;
constexpr int64_t SELF_INDEXED_EXTENT = 13;
constexpr size_t WORKSPACE_OUTPUT_CAPACITY = 16;
constexpr size_t TILING_OUTPUT_BYTES = 4096;
constexpr size_t SHORT_TILING_OUTPUT_BYTES = 8;
constexpr uint32_t GLOBAL_SORT_KEY_BIT = 21;
constexpr size_t MAX_LAYOUT_TEST_RANK = 5;
constexpr int64_t TEST_AXIS_EXTENT = 3;
constexpr int64_t WIDE_LAYOUT_COLUMNS = 257;
constexpr int64_t WIDE_EMPTY_COLUMNS = 4097;
using namespace IndexPutV2;
enum Fault {
    NO_FAULT = 0,
    SHORT_MASK = 1,
    WRONG_MASK_RANK = 2,
    NON_BINARY_MASK = 3,
    SELF_NCHW = 4,
    INDEX_NCHW = 5,
    SHORT_TILING_OUTPUT = 6,
    MISSING_LOCAL_MEMORY_OUTPUT = 7,
    MISSING_MASK_DATA = 8,
    MISSING_PLATFORM = 9,
    WRONG_MASK_DTYPE = 10,
    SELF_NCL = 11,
};
struct Result {
    bool routed = false;
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t key = 0;
    uint32_t blocks = 0;
    uint64_t workspaceBytes = 0;
    IndexPutV2::IndexPutV2GlobalSortTilingData data{};
};
Result RunGlobalSortHost(bool deterministic, bool accumulate, ge::DataType valueType, ge::DataType indexType,
                         int fault = 0, uint64_t ub = DEFAULT_UB_BYTES, int64_t columns = DEFAULT_COLUMNS,
                         int64_t indexCount = DEFAULT_INDEX_COUNT, const std::string& socName = "Ascend950")
{
    fe::PlatFormInfos platform;
    platform.Init();
    std::map<std::string, std::string> soc{
        {"ai_core_cnt", "56"}, {"vector_core_cnt", "56"}, {"core_type_list", "AICore"}};
    std::map<std::string, std::string> spec{{"ub_size", std::to_string(ub)}};
    std::map<std::string, std::string> version{{"Short_SoC_version", socName}};
    platform.SetPlatformRes("SoCInfo", soc);
    platform.SetPlatformRes("AICoreSpec", spec);
    platform.SetPlatformRes("version", version);
    platform.SetCoreNumByCoreType("AICore");
    const gert::StorageFormat nd{ge::FORMAT_ND, ge::FORMAT_ND, {}};
    gert::Tensor x({{SELF_INDEXED_EXTENT, columns}, {SELF_INDEXED_EXTENT, columns}}, nd, gert::kFollowing, valueType,
                   nullptr);
    gert::Tensor v({{indexCount, columns}, {indexCount, columns}}, nd, gert::kFollowing, valueType, nullptr);
    int64_t maskValues[2] = {1, 0};
    gert::Tensor mask({{2}, {2}}, nd, gert::kFollowing, ge::DT_INT64, nullptr);
    mask.SetData(gert::TensorData{maskValues});
    gert::Tensor idx({{indexCount}, {indexCount}}, nd, gert::kFollowing, indexType, nullptr);
    gert::Tensor out({{SELF_INDEXED_EXTENT, columns}, {SELF_INDEXED_EXTENT, columns}}, nd, gert::kFollowing, valueType,
                     nullptr);
    if (fault == 1) {
        mask.MutableStorageShape() = gert::Shape{1};
        mask.MutableOriginShape() = gert::Shape{1};
    }
    if (fault == 2) {
        mask.MutableStorageShape() = gert::Shape{1, 2};
        mask.MutableOriginShape() = gert::Shape{1, 2};
    }
    if (fault == NON_BINARY_MASK)
        maskValues[0] = 2;
    if (fault == SELF_NCHW)
        x.SetStorageFormat(ge::FORMAT_NCHW);
    if (fault == INDEX_NCHW)
        idx.SetStorageFormat(ge::FORMAT_NCHW);
    if (fault == SELF_NCL)
        x.SetStorageFormat(ge::FORMAT_NCL);
    if (fault == MISSING_MASK_DATA) {
        mask.SetData(gert::TensorData{});
    }
    if (fault == WRONG_MASK_DTYPE) {
        mask.SetDataType(ge::DT_INT32);
    }
    auto wsHolder = gert::ContinuousVector::Create<size_t>(WORKSPACE_OUTPUT_CAPACITY);
    auto* ws = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    int compileInfo = 0; // SDK builder requires a non-null slot; this tiler uses runtime platform resources.
    auto holder = gert::OpTilingContextBuilder()
                      .OpType("IndexPutV2")
                      .OpName("IndexPutV2FinalPlanUT")
                      .IOInstanceNum({1, 1, 1, 1, 1}, {1})
                      .InputTensors({&x, &v, &mask, &mask, &idx})
                      .OutputTensors({&out})
                      .AppendAttr(accumulate)
                      .Deterministic(deterministic ? 1 : 0)
                      .DeterministicLevel(0)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platform)
                      .TilingDataSize(fault == SHORT_TILING_OUTPUT ? SHORT_TILING_OUTPUT_BYTES : TILING_OUTPUT_BYTES)
                      .Workspace(ws)
                      .Build();
    auto* ctx = holder.GetContext();
    Result result;
    EXPECT_NE(ctx, nullptr);
    if (!ctx)
        return result;
    if (deterministic && fault != MISSING_PLATFORM && socName == "Ascend950") {
        EXPECT_EQ(ctx->GetDeterministic(), 1);
        EXPECT_EQ(platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo()).GetSocVersion(),
                  platform_ascendc::SocVersion::ASCEND950);
    }
    auto* runtime = reinterpret_cast<gert::KernelContext*>(ctx)->GetContext();
    const size_t platformSlot = ctx->GetComputeNodeInfo()->GetInputsNum() + ctx->GetComputeNodeInfo()->GetOutputsNum() +
                                1;
    auto* savedPlatform = runtime->values[platformSlot];
    if (fault == MISSING_PLATFORM) {
        runtime->values[platformSlot] = nullptr;
    }
    result.routed = optiling::IsIndexPutV2GlobalSort(ctx);
    if (!result.routed)
        return result;
    // Fault injection: remove only the local-memory output slot from the POD runtime context.
    auto* saved = runtime->values[runtime->input_size + gert::TilingContext::kOutputDynUBufSize];
    if (fault == MISSING_LOCAL_MEMORY_OUTPUT)
        runtime->values[runtime->input_size + gert::TilingContext::kOutputDynUBufSize] = nullptr;
    result.status = optiling::TilingIndexPutV2GlobalSort(ctx);
    if (fault == MISSING_PLATFORM) {
        runtime->values[platformSlot] = savedPlatform;
    }
    if (fault == MISSING_LOCAL_MEMORY_OUTPUT)
        runtime->values[runtime->input_size + gert::TilingContext::kOutputDynUBufSize] = saved;
    result.key = ctx->GetTilingKey();
    result.blocks = ctx->GetBlockDim();
    result.workspaceBytes = ctx->GetWorkspaceSizes(1)[0];
    if (result.status == ge::GRAPH_SUCCESS)
        std::memcpy(&result.data, ctx->GetRawTilingData()->GetData(), sizeof(result.data));
    return result;
}
using Route = std::tuple<bool, bool, ge::DataType, ge::DataType>;
class IndexPutV2GlobalSortRoute : public testing::TestWithParam<Route> {};
TEST_P(IndexPutV2GlobalSortRoute, ActualHostEntry)
{
    const auto [det, acc, dtype, indexType] = GetParam();
    const bool expected = det && (!acc || dtype == ge::DT_FLOAT || dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16);
    const auto result = RunGlobalSortHost(det, acc, dtype, indexType);
    ASSERT_EQ(result.routed, expected);
    if (expected) {
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        const auto expectedResultKey190 = acc ? 2621440 : 2097152;
        EXPECT_EQ(result.key, expectedResultKey190);
        const auto expectedResultDataRows189 = 10;
        EXPECT_EQ(result.data.rows, expectedResultDataRows189);
        EXPECT_EQ(result.data.cols, 1);
        const auto expectedResultDataColBlockFactor188 = 4;
        EXPECT_EQ(result.data.colBlockFactor, expectedResultDataColBlockFactor188);
        const auto expectedResultDataColTailBlockFactor187 = 4;
        EXPECT_EQ(result.data.colTailBlockFactor, expectedResultDataColTailBlockFactor187);
        EXPECT_EQ(result.data.rowBlockFactor, 1);
        EXPECT_EQ(result.data.indicesFactor, 1);
        EXPECT_EQ(result.data.ubFactor, 1);
        EXPECT_EQ(result.data.phase3Mode, IndexPutV2::GLOBAL_SORT_PHASE3_SIMT);
        EXPECT_GT(result.blocks, 0);
    }
}
INSTANTIATE_TEST_SUITE_P(FinalDesign64, IndexPutV2GlobalSortRoute,
                         testing::Combine(testing::Bool(), testing::Bool(),
                                          testing::Values(ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_INT64,
                                                          ge::DT_INT32, ge::DT_INT8, ge::DT_UINT8, ge::DT_BOOL),
                                          testing::Values(ge::DT_INT32, ge::DT_INT64)));
TEST(IndexPutV2GlobalSortHost, Phase3ModeKeepsGlobalSortKey)
{
    for (bool accumulate : {false, true}) {
        for (ge::DataType type : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
            const int64_t boundary = SIMD_SLICE_THRESHOLD_BYTES /
                                     (type == ge::DT_FLOAT ? INT32_BYTES : sizeof(uint16_t));
            const auto simt = RunGlobalSortHost(true, accumulate, type, ge::DT_INT64, 0, DEFAULT_UB_BYTES, boundary);
            const auto simd = RunGlobalSortHost(true, accumulate, type, ge::DT_INT64, 0, DEFAULT_UB_BYTES,
                                                boundary + 1);
            const auto single = RunGlobalSortHost(true, accumulate, type, ge::DT_INT64, 0, DEFAULT_UB_BYTES,
                                                  boundary + 1, 1);
            ASSERT_EQ(simt.status, ge::GRAPH_SUCCESS);
            ASSERT_EQ(simd.status, ge::GRAPH_SUCCESS);
            ASSERT_EQ(single.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(simt.data.phase3Mode, IndexPutV2::GLOBAL_SORT_PHASE3_SIMT);
            EXPECT_EQ(simd.data.phase3Mode, IndexPutV2::GLOBAL_SORT_PHASE3_SIMD);
            EXPECT_EQ(single.data.phase3Mode, IndexPutV2::GLOBAL_SORT_PHASE3_SIMT);
            EXPECT_EQ(simt.key, simd.key);
            EXPECT_EQ(simt.key, single.key);
            EXPECT_EQ(single.data.rows, 1);
            EXPECT_EQ(single.data.edgeSlotPitch, 0);
        }
    }
}
TEST(IndexPutV2GlobalSortHost, RejectsMalformedMaskAndMissingOutputs)
{
    for (int fault = 1; fault <= WRONG_MASK_DTYPE; ++fault) {
        if (fault == SELF_NCHW || fault == INDEX_NCHW)
            continue;
        SCOPED_TRACE(fault);
        EXPECT_EQ(RunGlobalSortHost(true, true, ge::DT_FLOAT, ge::DT_INT64, fault).status, ge::GRAPH_FAILED);
    }
}
TEST(IndexPutV2GlobalSortHost, IncludesGeneratedWrapperSystemWorkspace)
{
    const auto result = RunGlobalSortHost(true, false, ge::DT_FLOAT, ge::DT_INT64);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    fe::PlatFormInfos platform;
    platform.Init();
    const uint64_t reserved = platform_ascendc::PlatformAscendC(&platform).GetLibApiWorkSpaceSize();
    ASSERT_GT(reserved, 0);
    EXPECT_EQ(result.workspaceBytes, reserved + result.data.userWorkspaceBytes);
    // SortLib starts at user offset zero; the system prefix is not encoded into ws* offsets.
    EXPECT_EQ(result.data.wsLinear, 0);
}
TEST(IndexPutV2GlobalSortHost, RejectsInsufficientUb)
{
    const auto ubBudgetCase127 = 32768;
    EXPECT_EQ(RunGlobalSortHost(true, true, ge::DT_FLOAT, ge::DT_INT64, 0, ubBudgetCase127).status, ge::GRAPH_FAILED);
}
} // namespace

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "../../../../op_kernel/arch35/index_put_v2_tiling_key.h"
using namespace IndexPutV2;
TEST(IndexPutV2GlobalSortKeys, LegacyStructureSizesStayUnchanged)
{
    const auto expectedContinuousSimtAbiBytes = 104;
    EXPECT_EQ(sizeof(Index::IndexSimtTilingData), expectedContinuousSimtAbiBytes);
    const auto expectedNonContinuousSimtAbiBytes = 432;
    EXPECT_EQ(sizeof(Index::IndexNonContinuousTilingData), expectedNonContinuousSimtAbiBytes);
    const auto expectedSimdAbiBytes = 272;
    EXPECT_EQ(sizeof(IndexPutV2SimdTilingData), expectedSimdAbiBytes);
}
TEST(IndexPutV2GlobalSortKeys, LegacyEncodingsStayUnchanged)
{
    const auto expectedSimdAccumulateKey = UINT64_C(524290);
    EXPECT_EQ(GET_TPL_TILING_KEY(2, 0, 0, 0, 0, 1, 0, 0), expectedSimdAccumulateKey);
    const auto expectedNoneIndexKey = UINT64_C(262144);
    EXPECT_EQ(GET_TPL_TILING_KEY(0, 0, 0, 0, 1, 0, 0, 0), expectedNoneIndexKey);
    const auto expectedSimtContinuousKey = UINT64_C(131072);
    EXPECT_EQ(GET_TPL_TILING_KEY(0, 0, 0, 1, 0, 0, 0, 0), expectedSimtContinuousKey);
    const auto expectedFullLoadContinuousKey = UINT64_C(196608);
    EXPECT_EQ(GET_TPL_TILING_KEY(0, 0, 1, 1, 0, 0, 0, 0), expectedFullLoadContinuousKey);
    const auto expectedWideOffsetAccumulateKey = UINT64_C(1572868);
    EXPECT_EQ(GET_TPL_TILING_KEY(INDEX_PUT_V2_TPL_B32, 0, 0, 0, 0, 1, 1, 0), expectedWideOffsetAccumulateKey);
}
TEST(IndexPutV2GlobalSortKeys, NewKeysHaveDedicatedHighBit)
{
    const auto expectedGlobalSortFirstKey = UINT64_C(2097152);
    EXPECT_EQ(GET_TPL_TILING_KEY(0, 0, 0, 0, 0, 0, 0, 1), expectedGlobalSortFirstKey);
    const auto expectedGlobalSortAccumulateKey = UINT64_C(2621440);
    EXPECT_EQ(GET_TPL_TILING_KEY(0, 0, 0, 0, 0, 1, 0, 1), expectedGlobalSortAccumulateKey);
}

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "../../../../common/index_put_v2_global_sort_plan.h"
using IndexPutV2::IndexPutV2GlobalSortTilingData;
using namespace IndexPutV2::GlobalSortPlan;
namespace {
class TestGlobalSortPlanner : public optiling::IndexPutV2GlobalSortTiling {
public:
    TestGlobalSortPlanner(IndexPutV2GlobalSortTilingData& data, uint32_t cores, bool accumulate, uint32_t bytes)
        : IndexPutV2GlobalSortTiling(nullptr), result_(data)
    {
        tilingData_ = data;
        coreNum_ = cores;
        accumulate_ = accumulate;
        valueBytes_ = bytes;
    }
    ~TestGlobalSortPlanner() override { result_ = tilingData_; }
    using IndexPutV2GlobalSortTiling::Phase3UbBytes;
    Status Workspace(uint64_t sortBytes, uint64_t limit)
    {
        sortResult_.workspaceBytes = sortBytes;
        return PlanWorkspace(limit);
    }
    Status Select(uint64_t ub, uint64_t sortBytes, uint64_t limit)
    {
        sortResult_.workspaceBytes = sortBytes;
        auto status = CalcCoreTiling();
        if (status != Status::SUPPORTED)
            return status;
        status = CalcUbTiling(ub);
        return status == Status::SUPPORTED ? PlanWorkspace(limit) : status;
    }

private:
    IndexPutV2GlobalSortTilingData& result_;
};
Status Workspace(IndexPutV2GlobalSortTilingData& data, uint64_t sortBytes, bool accumulate, uint64_t limit)
{
    TestGlobalSortPlanner planner(data, 1, accumulate, INT32_BYTES);
    return planner.Workspace(sortBytes, limit);
}
Status SelectPlan(IndexPutV2GlobalSortTilingData& data, uint32_t cores, uint64_t ub, uint64_t sortBytes,
                  bool accumulate, uint32_t bytes, uint64_t limit)
{
    TestGlobalSortPlanner planner(data, cores, accumulate, bytes);
    return planner.Select(ub, sortBytes, limit);
}
uint64_t Phase3UbBytes(uint32_t indices, uint32_t columns, uint32_t keyBytes, uint32_t permBytes, uint32_t valueBytes)
{
    return TestGlobalSortPlanner::Phase3UbBytes(indices, columns, keyBytes, permBytes, valueBytes);
}
} // namespace

TEST(IndexPutV2GlobalSortPlan, MiddleAxisValuesLayout)
{
    IndexPutV2GlobalSortTilingData td{};
    const Shape selfShapeCase72 = {3, 43, 5};
    const Shape valueShapeCase73 = {3, 7, 11, 5};
    const std::vector<Shape> indexShapesCase74 = {{7, 11}};
    ASSERT_EQ(Metadata(selfShapeCase72, valueShapeCase73, {0, 1, 0}, indexShapesCase74, INT32_BYTES, td),
              Status::SUPPORTED);
    const auto expectedTdM176 = 77;
    EXPECT_EQ(td.m, expectedTdM176);
    const auto expectedTdA175 = 15;
    EXPECT_EQ(td.a, expectedTdA175);
    const auto expectedTdIndexedValueStride174 = 5;
    EXPECT_EQ(td.indexedValueStride, expectedTdIndexedValueStride174);
    const auto expectedTdSliceValueStride173 = 385;
    EXPECT_EQ(td.sliceValueStride[0], expectedTdSliceValueStride173);
    EXPECT_EQ(td.sliceValueStride[1], 1);
    const auto expectedTdSliceSelfStride172 = 215;
    EXPECT_EQ(td.sliceSelfStride[0], expectedTdSliceSelfStride172);
    const auto expectedTdIndexedSelfStride171 = 5;
    EXPECT_EQ(td.indexedSelfStride[0], expectedTdIndexedSelfStride171);
}
TEST(IndexPutV2GlobalSortPlan, SeparatedAxesValuesLayout)
{
    IndexPutV2GlobalSortTilingData td{};
    const Shape selfShapeCase69 = {2, 13, 3, 17, 2};
    const Shape valueShapeCase70 = {11, 13, 2, 3, 2};
    const std::vector<Shape> indexShapesCase71 = {{11, 13}, {11, 13}};
    ASSERT_EQ(Metadata(selfShapeCase69, valueShapeCase70, {0, 1, 0, 1, 0}, indexShapesCase71, 2, td),
              Status::SUPPORTED);
    const auto expectedTdM170 = 143;
    EXPECT_EQ(td.m, expectedTdM170);
    const auto expectedTdA169 = 12;
    EXPECT_EQ(td.a, expectedTdA169);
    const auto expectedTdIndexedValueStride168 = 12;
    EXPECT_EQ(td.indexedValueStride, expectedTdIndexedValueStride168);
    const auto expectedTdSliceValueStride167 = 6;
    EXPECT_EQ(td.sliceValueStride[0], expectedTdSliceValueStride167);
    EXPECT_EQ(td.sliceValueStride[1], 2);
}
TEST(IndexPutV2GlobalSortPlan, WidthsAreIndependentOfIndexDtype)
{
    IndexPutV2GlobalSortTilingData td{};
    const Shape selfShapeCase68 = {INT64_C(2147483649)};
    ASSERT_EQ(Metadata(selfShapeCase68, {1}, {1}, {{1}}, 1, td), Status::SUPPORTED);
    const auto expectedTdKeyBytes166 = 8;
    EXPECT_EQ(td.keyBytes, expectedTdKeyBytes166);
    const auto expectedTdPermBytes165 = 4;
    EXPECT_EQ(td.permBytes, expectedTdPermBytes165);
    const Shape valueShapeCase66 = {INT64_C(1073741824)};
    const std::vector<Shape> indexShapesCase67 = {{INT64_C(1073741824)}};
    ASSERT_EQ(Metadata({2}, valueShapeCase66, {1}, indexShapesCase67, 1, td), Status::SUPPORTED);
    const auto expectedTdKeyBytes164 = 4;
    EXPECT_EQ(td.keyBytes, expectedTdKeyBytes164);
    const auto expectedTdPermBytes163 = 4;
    EXPECT_EQ(td.permBytes, expectedTdPermBytes163);
    const Shape valueShapeCase64 = {INT64_C(1073741825)};
    const std::vector<Shape> indexShapesCase65 = {{INT64_C(1073741825)}};
    ASSERT_EQ(Metadata({2}, valueShapeCase64, {1}, indexShapesCase65, 1, td), Status::SUPPORTED);
    const auto expectedTdKeyBytes162 = 4;
    EXPECT_EQ(td.keyBytes, expectedTdKeyBytes162);
    const auto expectedTdPermBytes161 = 8;
    EXPECT_EQ(td.permBytes, expectedTdPermBytes161);
}
TEST(IndexPutV2GlobalSortPlan, InvalidContractsAndOverflow)
{
    IndexPutV2GlobalSortTilingData td{};
    EXPECT_EQ(Metadata({2}, {1}, {2}, {{1}}, INT32_BYTES, td), Status::INVALID);
    const Shape selfShapeCase61 = {2, 3};
    EXPECT_EQ(Metadata(selfShapeCase61, {2}, {1, 1}, {{2}, {1}}, INT32_BYTES, td), Status::UNSUPPORTED);
    const Shape selfShapeCase59 = {2, 3};
    EXPECT_EQ(Metadata(selfShapeCase59, {2}, {1}, {{2}}, INT32_BYTES, td), Status::INVALID);
    EXPECT_EQ(Metadata({0}, {1}, {1}, {{1}}, INT32_BYTES, td), Status::INVALID);
    EXPECT_EQ(Metadata({INT64_MAX, 2}, {1, 2}, {1, 0}, {{1}}, INT32_BYTES, td), Status::RESOURCE_ERROR);
    EXPECT_EQ(Metadata({INT64_MAX}, {1}, {1}, {{1}}, INT64_BYTES, td), Status::RESOURCE_ERROR);
}
TEST(IndexPutV2GlobalSortPlan, EmptyAndScalarIndices)
{
    IndexPutV2GlobalSortTilingData td{};
    const Shape selfShapeCase53 = {3, 5};
    const Shape valueShapeCase54 = {0, 5};
    ASSERT_EQ(Metadata(selfShapeCase53, valueShapeCase54, {1, 0}, {{0}}, INT32_BYTES, td), Status::SUPPORTED);
    EXPECT_EQ(td.m, 0);
    const auto expectedTdSelfNumel160 = 15;
    EXPECT_EQ(td.selfNumel, expectedTdSelfNumel160);
    const Shape selfShapeCase50 = {3, 5};
    const Shape valueShapeCase51 = {5};
    ASSERT_EQ(Metadata(selfShapeCase50, valueShapeCase51, {1, 0}, {{}}, INT32_BYTES, td), Status::SUPPORTED);
    EXPECT_EQ(td.m, 1);
    EXPECT_EQ(td.indexedValueStride, 0);
}
TEST(IndexPutV2GlobalSortPlan, AlignedWorkspaceAndResourceLimit)
{
    IndexPutV2GlobalSortTilingData td{};
    const Shape selfShapeCase47 = {37, 33};
    const Shape valueShapeCase48 = {127, 33};
    const std::vector<Shape> indexShapesCase49 = {{127}};
    ASSERT_EQ(Metadata(selfShapeCase47, valueShapeCase48, {1, 0}, indexShapesCase49, 2, td), Status::SUPPORTED);
    td.rows = 3;
    const auto sortBytesCase132 = 12345;
    const auto workspaceLimitCase133 = UINT64_C(1) << 30;
    ASSERT_EQ(Workspace(td, sortBytesCase132, true, workspaceLimitCase133), Status::SUPPORTED);
    const auto expectedTdEdgeSlotPitch159 = 256;
    EXPECT_EQ(td.edgeSlotPitch, expectedTdEdgeSlotPitch159);
    EXPECT_EQ(td.wsLinear % WORKSPACE_ALIGNMENT_BYTES, 0);
    EXPECT_EQ(td.wsSorted % WORKSPACE_ALIGNMENT_BYTES, 0);
    EXPECT_EQ(td.wsPerm % WORKSPACE_ALIGNMENT_BYTES, 0);
    EXPECT_EQ(td.wsEdgeMeta % WORKSPACE_ALIGNMENT_BYTES, 0);
    EXPECT_EQ(td.wsEdgeSum % WORKSPACE_ALIGNMENT_BYTES, 0);
    const auto sortBytesCase130 = 12345;
    const auto workspaceLimitCase131 = 1024;
    EXPECT_EQ(Workspace(td, sortBytesCase130, true, workspaceLimitCase131), Status::RESOURCE_ERROR);
    const auto workspaceLimitCase129 = UINT64_C(1) << 30;
    ASSERT_EQ(Workspace(td, 0, false, workspaceLimitCase129), Status::SUPPORTED);
    EXPECT_EQ(td.edgeSlotPitch, 0);
    EXPECT_EQ(td.wsEdgeMeta, td.wsEdgeSum);
}

TEST(IndexPutV2GlobalSortPlan, V2RowOnlyPartition)
{
    IndexPutV2GlobalSortTilingData td{};
    const Shape selfShapeCase43 = {13, 4};
    const Shape valueShapeCase44 = {10, 4};
    const std::vector<Shape> indexShapesCase45 = {{10}};
    ASSERT_EQ(Metadata(selfShapeCase43, valueShapeCase44, {1, 0}, indexShapesCase45, INT32_BYTES, td),
              Status::SUPPORTED);
    ASSERT_EQ(SelectPlan(td, PLATFORM_AIV_CORES, PHASE3_TEST_UB_BYTES, 0, true, INT32_BYTES, SIZE_MAX),
              Status::SUPPORTED);
    const auto expectedTdRows158 = 10;
    EXPECT_EQ(td.rows, expectedTdRows158);
    EXPECT_EQ(td.cols, 1);
    const auto coreCountCase118 = 4;
    ASSERT_EQ(SelectPlan(td, coreCountCase118, PHASE3_TEST_UB_BYTES, 0, true, INT32_BYTES, SIZE_MAX),
              Status::SUPPORTED);
    const auto expectedTdRowBlockFactor157 = 3;
    EXPECT_EQ(td.rowBlockFactor, expectedTdRowBlockFactor157);
    EXPECT_EQ(td.rowTailBlockFactor, 1);
    const Shape selfShapeCase39 = {13, 1};
    const Shape valueShapeCase40 = {97, 1};
    const std::vector<Shape> indexShapesCase41 = {{97}};
    ASSERT_EQ(Metadata(selfShapeCase39, valueShapeCase40, {1, 0}, indexShapesCase41, INT32_BYTES, td),
              Status::SUPPORTED);
    ASSERT_EQ(SelectPlan(td, PLATFORM_AIV_CORES, PHASE3_TEST_UB_BYTES, 0, true, INT32_BYTES, SIZE_MAX),
              Status::SUPPORTED);
    const auto expectedTdRows156 = 49;
    EXPECT_EQ(td.rows, expectedTdRows156);
    EXPECT_EQ(td.rowBlockFactor, 2);
    EXPECT_EQ(td.rowTailBlockFactor, 1);
    const Shape selfShapeCase37 = {13, 64};
    const Shape valueShapeCase38 = {2, 64};
    ASSERT_EQ(Metadata(selfShapeCase37, valueShapeCase38, {1, 0}, {{2}}, 2, td), Status::SUPPORTED);
    const auto coreCountCase113 = 8;
    ASSERT_EQ(SelectPlan(td, coreCountCase113, PHASE3_TEST_UB_BYTES, 0, true, 2, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(td.rows, 2);
    EXPECT_EQ(td.cols, 1);
    const auto expectedTdColBlockFactor155 = 64;
    EXPECT_EQ(td.colBlockFactor, expectedTdColBlockFactor155);
    const auto expectedTdColTailBlockFactor154 = 64;
    EXPECT_EQ(td.colTailBlockFactor, expectedTdColTailBlockFactor154);
}
TEST(IndexPutV2GlobalSortPlan, WideSlicesPartitionColumns)
{
    for (bool accumulate : {false, true}) {
        const auto inputCases200 = {1, 2, 8, 97};
        for (int64_t m : inputCases200) {
            IndexPutV2GlobalSortTilingData td{};
            const Shape selfShapeCase35 = {13, 4097};
            const Shape valueShapeCase36 = {m, 4097};
            ASSERT_EQ(Metadata(selfShapeCase35, valueShapeCase36, {1, 0}, {{m}}, 2, td), Status::SUPPORTED);
            ASSERT_EQ(SelectPlan(td, PLATFORM_AIV_CORES, PHASE3_TEST_UB_BYTES, 0, accumulate, 2, SIZE_MAX),
                      Status::SUPPORTED);
            EXPECT_EQ((td.cols - 1) * td.colBlockFactor + td.colTailBlockFactor, td.a);
            const auto expectedTdRowsTdCols197 = 56;
            EXPECT_LE(td.rows * td.cols, expectedTdRowsTdCols197);
            if (2 * td.rows < PLATFORM_AIV_CORES) {
                EXPECT_GT(td.cols, 1);
                const auto expectedTdColTailBlockFactor195 = 512;
                EXPECT_GE(td.colTailBlockFactor * 2, expectedTdColTailBlockFactor195);
                EXPECT_EQ(td.colBlockFactor * 2 % MIN_COLUMN_BYTES, 0);
            } else {
                EXPECT_EQ(td.cols, 1);
            }
            EXPECT_EQ(td.phase3Mode,
                      m == 1 ? IndexPutV2::GLOBAL_SORT_PHASE3_SIMT : IndexPutV2::GLOBAL_SORT_PHASE3_SIMD);
            EXPECT_EQ(td.ubFactor, m == 1 ? 1 : td.colBlockFactor);
            EXPECT_EQ((td.rows - 1) * td.rowBlockFactor + td.rowTailBlockFactor, m);
        }
    }
    IndexPutV2GlobalSortTilingData td{};
    const Shape selfShapeCase31 = {4, 5};
    const Shape valueShapeCase32 = {8, 5};
    const std::vector<Shape> indexShapesCase33 = {{8}};
    ASSERT_EQ(Metadata(selfShapeCase31, valueShapeCase32, {1, 0}, indexShapesCase33, INT32_BYTES, td),
              Status::SUPPORTED);
    const auto coreCountCase108 = 3;
    ASSERT_EQ(SelectPlan(td, coreCountCase108, PHASE3_TEST_UB_BYTES, 0, true, INT32_BYTES, SIZE_MAX),
              Status::SUPPORTED);
    const auto expectedTdRows153 = 3;
    EXPECT_EQ(td.rows, expectedTdRows153);
    const auto expectedTdRowBlockFactor152 = 3;
    EXPECT_EQ(td.rowBlockFactor, expectedTdRowBlockFactor152);
    EXPECT_EQ(td.rowTailBlockFactor, 2);
    const auto expectedTdEdgeSlotPitch151 = 128;
    EXPECT_EQ(td.edgeSlotPitch, expectedTdEdgeSlotPitch151);
}
TEST(IndexPutV2GlobalSortPlan, TileSearchAndResourceFailure)
{
    IndexPutV2GlobalSortTilingData td{};
    const Shape selfShapeCase27 = {13, 4097};
    const Shape valueShapeCase28 = {65537, 4097};
    const std::vector<Shape> indexShapesCase29 = {{65537}};
    ASSERT_EQ(Metadata(selfShapeCase27, valueShapeCase28, {1, 0}, indexShapesCase29, INT32_BYTES, td),
              Status::SUPPORTED);
    ASSERT_EQ(SelectPlan(td, PLATFORM_AIV_CORES, PHASE3_TEST_UB_BYTES, 0, true, INT32_BYTES, SIZE_MAX),
              Status::SUPPORTED);
    const auto expectedTdIndicesFactor193 = 256;
    EXPECT_GT(td.indicesFactor, expectedTdIndicesFactor193);
    EXPECT_EQ(td.ubFactor, td.colBlockFactor);
    const auto expectedAbiOrKey196 = 192 * 1024;
    EXPECT_LE(Phase3UbBytes(td.indicesFactor, td.ubFactor, td.keyBytes, td.permBytes, INT32_BYTES),
              expectedAbiOrKey196);
    const auto ubBudgetCase103 = 128;
    EXPECT_EQ(SelectPlan(td, PLATFORM_AIV_CORES, ubBudgetCase103, 0, true, INT32_BYTES, SIZE_MAX),
              Status::RESOURCE_ERROR);
    const auto ubBudgetCase100 = 8192;
    EXPECT_EQ(SelectPlan(td, PLATFORM_AIV_CORES, ubBudgetCase100, 0, true, INT32_BYTES, SIZE_MAX),
              Status::RESOURCE_ERROR);
    EXPECT_EQ(SelectPlan(td, PLATFORM_AIV_CORES, PHASE3_TEST_UB_BYTES, 0, true, INT32_BYTES, 1),
              Status::RESOURCE_ERROR);
}
TEST(IndexPutV2GlobalSortPlan, WorkspaceBudgetHasNoEightGiBLimit)
{
    IndexPutV2GlobalSortTilingData td{};
    const Shape selfShapeCase24 = {1, 2147483649LL};
    const Shape valueShapeCase25 = {1, 2147483649LL};
    ASSERT_EQ(Metadata(selfShapeCase24, valueShapeCase25, {1, 0}, {{1}}, INT32_BYTES, td), Status::SUPPORTED);
    ASSERT_EQ(Workspace(td, 0, false, SIZE_MAX), Status::SUPPORTED);
    const auto expectedTdUserWorkspaceBytes150 = 384;
    EXPECT_EQ(td.userWorkspaceBytes, expectedTdUserWorkspaceBytes150);
    const auto sortBytesCase128 = 9ULL << 30;
    ASSERT_EQ(Workspace(td, sortBytesCase128, false, SIZE_MAX), Status::SUPPORTED);
    const auto expectedTdUserWorkspaceBytes192 = 8ULL << 30;
    EXPECT_GT(td.userWorkspaceBytes, expectedTdUserWorkspaceBytes192);
}
TEST(IndexPutV2GlobalSortPlan, SharedValuesLayoutAndReasons)
{
    Shape expected;
    const char* reason = "";
    const Shape selfShapeCase81 = {5, 3, 7};
    const Shape indexShapeCase82 = {2, 3};
    ASSERT_EQ(BuildValueShape(selfShapeCase81, {1, 0, 1}, indexShapeCase82, expected, nullptr, nullptr, &reason),
              Status::SUPPORTED);
    const auto expectedExpected149 = (Shape{2, 3, 3});
    EXPECT_EQ(expected, expectedExpected149);
    IndexPutV2GlobalSortTilingData data{};
    const Shape selfShapeCase21 = {5, 3, 7};
    const std::vector<Shape> indexShapesCase22 = {{2, 3}, {2, 3}};
    ASSERT_EQ(Metadata(selfShapeCase21, expected, {1, 0, 1}, indexShapesCase22, INT32_BYTES, data, &reason),
              Status::SUPPORTED);
    const auto expectedDataValueNumel148 = 18;
    EXPECT_EQ(data.valueNumel, expectedDataValueNumel148);
    const Shape selfShapeCase17 = {5, 3, 7};
    const Shape valueShapeCase18 = {4};
    const std::vector<Shape> indexShapesCase19 = {{2, 3}, {2, 3}};
    EXPECT_EQ(Metadata(selfShapeCase17, valueShapeCase18, {1, 0, 1}, indexShapesCase19, INT32_BYTES, data, &reason),
              Status::UNSUPPORTED);
    EXPECT_NE(std::string(reason).find("values"), std::string::npos);
    const Shape selfShapeCase80 = {5, 3};
    EXPECT_EQ(BuildValueShape(selfShapeCase80, {0, 0}, {2}, expected, nullptr, nullptr, &reason), Status::INVALID);
}
TEST(IndexPutV2GlobalSortPlan, ConservativePhase3Layouts)
{
    struct Case {
        Shape self;
        Shape mask;
        uint32_t mode;
    };
    const std::vector<Case> cases{
        {{7, 11, 257}, {1, 1, 1}, IndexPutV2::GLOBAL_SORT_PHASE3_SIMT},
        {{7, 11, 257}, {1, 1, 0}, IndexPutV2::GLOBAL_SORT_PHASE3_SIMD},
        {{257, 7, 11}, {0, 1, 1}, IndexPutV2::GLOBAL_SORT_PHASE3_SIMT},
        {{2, 7, 257}, {0, 1, 0}, IndexPutV2::GLOBAL_SORT_PHASE3_SIMT},
        {{1, 7, 257}, {0, 1, 0}, IndexPutV2::GLOBAL_SORT_PHASE3_SIMD},
        {{7, 257, 11}, {1, 0, 1}, IndexPutV2::GLOBAL_SORT_PHASE3_SIMT},
        {{7, 2, 11, 257}, {1, 0, 1, 0}, IndexPutV2::GLOBAL_SORT_PHASE3_SIMT},
        {{1, 1, 7, 11, 257}, {0, 0, 1, 1, 0}, IndexPutV2::GLOBAL_SORT_PHASE3_SIMD},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(testing::PrintToString(test.mask));
        const size_t k = std::count(test.mask.begin(), test.mask.end(), 1);
        IndexPutV2GlobalSortTilingData td{};
        Shape expected;
        const Shape indexShapeCase79 = {10};
        ASSERT_EQ(BuildValueShape(test.self, test.mask, indexShapeCase79, expected), Status::SUPPORTED);
        const std::vector<Shape> indexShapesCase15 = std::vector<Shape>(k, Shape{10});
        ASSERT_EQ(Metadata(test.self, expected, test.mask, indexShapesCase15, INT32_BYTES, td), Status::SUPPORTED);
        EXPECT_EQ(td.phase3Mode, test.mode);
    }
}
TEST(IndexPutV2GlobalSortPlan, Phase3StrictByteThresholdAndSingleIndex)
{
    const auto inputCases199 = {1U, 2U, 4U, 8U};
    for (uint32_t bytes : inputCases199) {
        const auto inputCases198 = {int64_t(256 / bytes), int64_t(256 / bytes + 1)};
        for (int64_t a : inputCases198) {
            IndexPutV2GlobalSortTilingData td{}, broadcast{};
            const Shape selfShapeCase12 = {13, a};
            const Shape valueShapeCase13 = {10, a};
            const std::vector<Shape> indexShapesCase14 = {{10}};
            ASSERT_EQ(Metadata(selfShapeCase12, valueShapeCase13, {1, 0}, indexShapesCase14, bytes, td),
                      Status::SUPPORTED);
            const uint32_t mode = a * bytes > SIMD_SLICE_THRESHOLD_BYTES ? IndexPutV2::GLOBAL_SORT_PHASE3_SIMD :
                                                                           IndexPutV2::GLOBAL_SORT_PHASE3_SIMT;
            EXPECT_EQ(td.phase3Mode, mode);
            Shape expected;
            const Shape selfShapeCase77 = {13, a};
            const Shape indexShapeCase78 = {10};
            ASSERT_EQ(BuildValueShape(selfShapeCase77, {1, 0}, indexShapeCase78, expected), Status::SUPPORTED);
            const Shape selfShapeCase10 = {13, a};
            const std::vector<Shape> indexShapesCase11 = {{10}};
            ASSERT_EQ(Metadata(selfShapeCase10, expected, {1, 0}, indexShapesCase11, bytes, broadcast),
                      Status::SUPPORTED);
            EXPECT_EQ(broadcast.phase3Mode, td.phase3Mode);
            const Shape selfShapeCase9 = {13, a};
            ASSERT_EQ(Metadata(selfShapeCase9, {1, a}, {1, 0}, {{1}}, bytes, td), Status::SUPPORTED);
            EXPECT_EQ(td.phase3Mode, IndexPutV2::GLOBAL_SORT_PHASE3_SIMT);
        }
    }
}
TEST(IndexPutV2GlobalSortPlan, SimtUbBudgetAndSharedBoundaryWorkspace)
{
    IndexPutV2GlobalSortTilingData td{};
    const Shape selfShapeCase6 = {7, 257, 11};
    const Shape valueShapeCase7 = {10, 257};
    const std::vector<Shape> indexShapesCase8 = {{10}, {10}};
    ASSERT_EQ(Metadata(selfShapeCase6, valueShapeCase7, {1, 0, 1}, indexShapesCase8, 2, td), Status::SUPPORTED);
    ASSERT_EQ(td.phase3Mode, IndexPutV2::GLOBAL_SORT_PHASE3_SIMT);
    const auto coreCountCase94 = 4;
    const auto ubBudgetCase95 = 191;
    EXPECT_EQ(SelectPlan(td, coreCountCase94, ubBudgetCase95, 0, true, 2, SIZE_MAX), Status::RESOURCE_ERROR);
    const auto coreCountCase92 = 4;
    const auto ubBudgetCase93 = 192;
    ASSERT_EQ(SelectPlan(td, coreCountCase92, ubBudgetCase93, 0, true, 2, SIZE_MAX), Status::SUPPORTED);
    const auto expectedTdRows147 = 4;
    EXPECT_EQ(td.rows, expectedTdRows147);
    const auto expectedTdRowBlockFactor146 = 3;
    EXPECT_EQ(td.rowBlockFactor, expectedTdRowBlockFactor146);
    EXPECT_EQ(td.rowTailBlockFactor, 1);
    EXPECT_EQ(td.cols, 1);
    EXPECT_EQ(td.indicesFactor, 1);
    EXPECT_EQ(td.ubFactor, 1);
    const auto expectedTdEdgeSlotPitch145 = 1152;
    EXPECT_EQ(td.edgeSlotPitch, expectedTdEdgeSlotPitch145);
    const auto expectedTdWsEdgeSumTdWsEdgeMeta144 = 2 * td.rows * 128;
    EXPECT_EQ(td.wsEdgeSum - td.wsEdgeMeta, expectedTdWsEdgeSumTdWsEdgeMeta144);
    EXPECT_EQ(td.userWorkspaceBytes - td.wsEdgeSum, 2 * td.rows * td.edgeSlotPitch);
    auto simd = td;
    simd.phase3Mode = IndexPutV2::GLOBAL_SORT_PHASE3_SIMD;
    const auto coreCountCase90 = 4;
    ASSERT_EQ(SelectPlan(simd, coreCountCase90, PHASE3_TEST_UB_BYTES, 0, true, 2, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(simd.rows, td.rows);
    EXPECT_EQ(simd.edgeSlotPitch, td.edgeSlotPitch);
    EXPECT_EQ(simd.userWorkspaceBytes, td.userWorkspaceBytes);
    const auto coreCountCase88 = 4;
    const auto ubBudgetCase89 = 192;
    ASSERT_EQ(SelectPlan(td, coreCountCase88, ubBudgetCase89, 0, false, 2, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(td.edgeSlotPitch, 0);
    EXPECT_EQ(td.wsEdgeMeta, td.wsEdgeSum);
    EXPECT_EQ(td.wsEdgeSum, td.userWorkspaceBytes);
    const auto coreCountCase86 = 4;
    const auto ubBudgetCase87 = 192;
    EXPECT_EQ(SelectPlan(td, coreCountCase86, ubBudgetCase87, 0, true, 2, 1), Status::RESOURCE_ERROR);
}
TEST(IndexPutV2GlobalSortPlan, LargeSortAvoidsNarrowedSingleCoreBuffers)
{
    const auto indexCountCase138 = 1073741825LL;
    auto result = SortLib::SortTilingCompute(indexCountCase138, PLATFORM_AIV_CORES, PHASE3_TEST_UB_BYTES, INT32_BYTES,
                                             INT64_BYTES, false, ge::DT_INT32);
    ASSERT_EQ(result.errCode, 0);
    EXPECT_EQ(result.isSingleCore, 0);
    const auto expectedAbiOrKey194 = 1073741825ULL;
    EXPECT_GE(uint64_t(result.tileCount) * result.numTileData, expectedAbiOrKey194);
    const auto expectedResultWorkspaceBytes191 = 8LL << 30;
    EXPECT_GT(result.workspaceBytes, expectedResultWorkspaceBytes191);
    result = SortLib::SortTilingCompute(INT64_MAX, PLATFORM_AIV_CORES, PHASE3_TEST_UB_BYTES, INT64_BYTES, INT64_BYTES,
                                        false, ge::DT_INT64);
    EXPECT_NE(result.errCode, 0);
}

TEST(IndexPutV2GlobalSortPlan, RejectsInvalidModeAndAddressBounds)
{
    IndexPutV2GlobalSortTilingData data{};
    const Shape selfShapeCase2 = {13, 65};
    const Shape valueShapeCase3 = {10, 65};
    const std::vector<Shape> indexShapesCase4 = {{10}};
    ASSERT_EQ(Metadata(selfShapeCase2, valueShapeCase3, {1, 0}, indexShapesCase4, INT32_BYTES, data),
              Status::SUPPORTED);
    data.phase3Mode = 2;
    const auto coreCountCase83 = 4;
    EXPECT_EQ(SelectPlan(data, coreCountCase83, PHASE3_TEST_UB_BYTES, 0, true, INT32_BYTES, SIZE_MAX), Status::INVALID);
    data.sliceSelfStride[0] = INT64_MAX;
    uint64_t upper = 0;
    const char* reason = "";
    EXPECT_EQ(CheckAddressBounds(data, INT32_BYTES, upper, &reason), Status::RESOURCE_ERROR);
    EXPECT_NE(std::string(reason).find("overflow"), std::string::npos);
}
TEST(IndexPutV2GlobalSortPlan, SimdAdmissionProvesDenseColumns)
{
    for (size_t rank = 1; rank <= MAX_LAYOUT_TEST_RANK; ++rank) {
        for (uint32_t bits = 1; bits < (1U << rank); ++bits) {
            for (int64_t leading : {1, 2}) {
                Shape self(rank, TEST_AXIS_EXTENT), mask(rank);
                self[0] = leading;
                self.back() = WIDE_LAYOUT_COLUMNS;
                size_t indices = 0;
                for (size_t axis = 0; axis < rank; ++axis) {
                    mask[axis] = (bits >> axis) & 1;
                    indices += mask[axis];
                }
                Shape expected;
                const Shape indexShapeCase76 = {10};
                ASSERT_EQ(BuildValueShape(self, mask, indexShapeCase76, expected), Status::SUPPORTED);
                IndexPutV2GlobalSortTilingData data{};
                const std::vector<Shape> indexShapesCase1 = std::vector<Shape>(indices, Shape{10});
                ASSERT_EQ(Metadata(self, expected, mask, indexShapesCase1, 2, data), Status::SUPPORTED);
                if (data.phase3Mode != IndexPutV2::GLOBAL_SORT_PHASE3_SIMD) {
                    continue;
                }
                for (int64_t column : {int64_t(0), data.a / 2, data.a - 1}) {
                    int64_t remainder = column, selfOffset = 0, valueOffset = 0;
                    for (uint32_t axis = data.sliceDims; axis-- > 0;) {
                        const auto coordinate = remainder % data.sliceSize[axis];
                        remainder /= data.sliceSize[axis];
                        selfOffset += coordinate * data.sliceSelfStride[axis];
                        valueOffset += coordinate * data.sliceValueStride[axis];
                    }
                    EXPECT_EQ(selfOffset, column);
                    EXPECT_EQ(valueOffset, column);
                }
            }
        }
    }
}

#include "../../../../../index/op_kernel/arch35/index_tiling_key.h"
namespace Index {
uint64_t SharedSimtKeyForTest(bool nonContinuous, bool accumulate, bool overlength)
{
    return GET_TPL_TILING_KEY(nonContinuous ? UINT64_C(0) : UINT64_C(2), 0, 0, 0, nonContinuous, accumulate, overlength,
                              0);
}
} // namespace Index
TEST(IndexPutV2GlobalSortKeys, SharedIndexEncodingMatchesGlobalSortDisabled)
{
    for (bool nonContinuous : {false, true}) {
        for (bool accumulate : {false, true}) {
            for (bool overlength : {false, true}) {
                const uint64_t expected = GET_TPL_TILING_KEY(nonContinuous ? UINT64_C(0) : UINT64_C(2), 0, 0, 0,
                                                             nonContinuous, accumulate, overlength, 0);
                EXPECT_EQ(Index::SharedSimtKeyForTest(nonContinuous, accumulate, overlength), expected);
                EXPECT_EQ(expected & (UINT64_C(1) << GLOBAL_SORT_KEY_BIT), 0);
            }
        }
    }
}

TEST(IndexPutV2GlobalSortHost, FormatTagsDoNotRejectContiguousInputs)
{
    const int formatCases[] = {SELF_NCHW, INDEX_NCHW, SELF_NCL};
    for (int formatCase : formatCases) {
        EXPECT_EQ(RunGlobalSortHost(true, true, ge::DT_FLOAT, ge::DT_INT64, formatCase).status, ge::GRAPH_SUCCESS);
    }
}
TEST(IndexPutV2GlobalSortHost, PlatformRoutingIncludesBoth960Variants)
{
    const std::string platforms[] = {"Ascend950", "Ascend960DT", "Ascend960PR"};
    for (const auto& platform : platforms) {
        const auto result = RunGlobalSortHost(true, true, ge::DT_FLOAT, ge::DT_INT64, 0, DEFAULT_UB_BYTES,
                                              DEFAULT_COLUMNS, DEFAULT_INDEX_COUNT, platform);
        ASSERT_TRUE(result.routed) << platform;
        EXPECT_EQ(result.status, ge::GRAPH_SUCCESS) << platform;
    }
    const auto columnsCase125 = 4;
    const auto indexCountCase126 = 10;
    EXPECT_FALSE(RunGlobalSortHost(true, true, ge::DT_FLOAT, ge::DT_INT64, 0, DEFAULT_UB_BYTES, columnsCase125,
                                   indexCountCase126, "Ascend350")
                     .routed);
}
TEST(IndexPutV2GlobalSortHost, EmptyInPlaceUpdateNeedsNoCopyCores)
{
    const auto result = RunGlobalSortHost(true, true, ge::DT_FLOAT, ge::DT_INT64, 0, DEFAULT_UB_BYTES,
                                          WIDE_EMPTY_COLUMNS, 0);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.blocks, 1);
    EXPECT_EQ(result.data.userWorkspaceBytes, 0);
}
TEST(IndexPutV2GlobalSortPlan, ColumnAlignmentDoesNotLeaveATinyTail)
{
    const int64_t sizes[] = {127, 128, 129, 255, 256, 257, 4097};
    const uint32_t cores = 56;
    const uint64_t ub = 192 * 1024;
    const uint64_t minimumColumnBytes = 512;
    for (auto columns : sizes) {
        IndexPutV2GlobalSortTilingData data{};
        ASSERT_EQ(Metadata({2, columns}, {1, columns}, {1, 0}, {{1}}, INT32_BYTES, data), Status::SUPPORTED);
        ASSERT_EQ(SelectPlan(data, cores, ub, 0, true, INT32_BYTES, SIZE_MAX), Status::SUPPORTED);
        EXPECT_LE(data.rows * data.cols, cores);
        EXPECT_EQ((data.cols - 1) * data.colBlockFactor + data.colTailBlockFactor, columns);
        if (data.cols > 1) {
            EXPECT_GE(data.colTailBlockFactor * INT32_BYTES, minimumColumnBytes);
            EXPECT_EQ(data.colBlockFactor * INT32_BYTES % minimumColumnBytes, 0);
        }
    }
}
TEST(IndexPutV2GlobalSortPlan, LargeRowsUseUbBudgetAndNarrowDtypeFloatAccumulator)
{
    const int64_t columns = 65537;
    const uint32_t cores = 56;
    const uint64_t ub = 192 * 1024;
    const uint32_t oldColumnLimit = 1024;
    for (uint32_t valueBytes : {2U, INT32_BYTES}) {
        IndexPutV2GlobalSortTilingData data{};
        ASSERT_EQ(Metadata({2, columns}, {cores, columns}, {1, 0}, {{cores}}, valueBytes, data), Status::SUPPORTED);
        ASSERT_EQ(SelectPlan(data, cores, ub, 0, true, valueBytes, SIZE_MAX), Status::SUPPORTED);
        EXPECT_GT(data.ubFactor, oldColumnLimit);
        EXPECT_LT(data.ubFactor, columns);
        EXPECT_LE(Phase3UbBytes(data.indicesFactor, data.ubFactor, data.keyBytes, data.permBytes, valueBytes), ub);
        EXPECT_EQ(data.ubFactor * valueBytes % UB_ALIGNMENT_BYTES, 0);
    }
}
