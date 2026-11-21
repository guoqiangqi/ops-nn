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
enum class FormatTarget { NONE, SELF, VALUES, INDICES, OUTPUT };

void InitPlatform(fe::PlatFormInfos& platform, uint64_t ub = 262144, const char* socVersion = "Ascend950",
                  NpuArch arch = Ops::Base::DAV_3510)
{
    platform.Init();
    std::map<std::string, std::string> soc{
        {"ai_core_cnt", "56"}, {"vector_core_cnt", "56"}, {"core_type_list", "AICore"}};
    std::map<std::string, std::string> spec{{"ub_size", std::to_string(ub)}};
    std::map<std::string, std::string> version{{"Short_SoC_version", socVersion},
                                               {"NpuArch", std::to_string(static_cast<uint32_t>(arch))}};
    platform.SetPlatformRes("SoCInfo", soc);
    platform.SetPlatformRes("AICoreSpec", spec);
    platform.SetPlatformRes("version", version);
    platform.SetCoreNumByCoreType("AICore");
}

class TestGlobalSortHostTiling : public optiling::IndexPutV2GlobalSortTiling {
public:
    TestGlobalSortHostTiling(gert::TilingContext* context, int fault, bool& sortPlanCalled)
        : IndexPutV2GlobalSortTiling(context), fault_(fault), sortPlanCalled_(sortPlanCalled)
    {}

private:
    SortLib::SortTilingResult ComputeSortPlan() override
    {
        sortPlanCalled_ = true;
        SortLib::SortTilingResult result{};
        if (fault_ == 20) {
            result.errCode = 1;
        } else if (fault_ == 21) {
            result.numTileData = result.tileCount = 1; // Incomplete coverage whenever M > 1.
            result.coreNumNeed = 1;
        } else {
            ADD_FAILURE() << "empty/M=1 must bypass SortLib planning";
        }
        return result;
    }
    int fault_;
    bool& sortPlanCalled_;
};

struct Result {
    bool routed = false;
    bool sortPlanCalled = false;
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t key = 0;
    uint32_t blocks = 0;
    uint64_t workspaceBytes = 0;
    IndexPutV2::IndexPutV2GlobalSortTilingData data{};
};
Result RunGlobalSortHost(bool deterministic, bool accumulate, ge::DataType valueType, ge::DataType indexType,
                         int fault = 0, uint64_t ub = 262144, int64_t columns = 4, int64_t indexCount = 10,
                         ge::Format format = ge::FORMAT_ND, size_t formatRank = 0,
                         FormatTarget formatTarget = FormatTarget::NONE, const char* socVersion = "Ascend950",
                         NpuArch arch = Ops::Base::DAV_3510)
{
    fe::PlatFormInfos platform;
    InitPlatform(platform, ub, socVersion, arch);
    const gert::StorageFormat nd{ge::FORMAT_ND, ge::FORMAT_ND, {}};
    gert::Tensor x({{13, columns}, {13, columns}}, nd, gert::kFollowing, valueType, nullptr);
    gert::Tensor v({{indexCount, columns}, {indexCount, columns}}, nd, gert::kFollowing, valueType, nullptr);
    std::vector<int64_t> maskValues{1, 0};
    gert::Tensor mask({{2}, {2}}, nd, gert::kFollowing, ge::DT_INT64, nullptr);
    gert::Tensor idx({{indexCount}, {indexCount}}, nd, gert::kFollowing, indexType, nullptr);
    gert::Tensor out({{13, columns}, {13, columns}}, nd, gert::kFollowing, valueType, nullptr);
    // Pad shapes with singleton axes so the tensor carrying NCL/NCHW has the matching rank.
    if (formatRank != 0) {
        auto rankedShape = [](size_t rank, int64_t first, int64_t last) {
            gert::Shape shape;
            for (size_t axis = 0; axis < rank; ++axis) {
                shape.AppendDim(axis == 0 ? first : (axis + 1 == rank ? last : 1));
            }
            return shape;
        };
        x.MutableStorageShape() = x.MutableOriginShape() = rankedShape(formatRank, 13, columns);
        out.MutableStorageShape() = out.MutableOriginShape() = x.GetStorageShape();
        const size_t valueRank = formatTarget == FormatTarget::INDICES ? 2 * formatRank - 1 : formatRank;
        v.MutableStorageShape() = v.MutableOriginShape() = rankedShape(valueRank, indexCount, columns);
        if (formatTarget == FormatTarget::INDICES) {
            idx.MutableStorageShape() = idx.MutableOriginShape() = rankedShape(formatRank, indexCount, 1);
        }
        maskValues.assign(formatRank, 0);
        maskValues[0] = 1;
        mask.MutableStorageShape() = mask.MutableOriginShape() = gert::Shape{static_cast<int64_t>(formatRank)};
        gert::Tensor* formatted = nullptr;
        switch (formatTarget) {
            case FormatTarget::SELF:
                formatted = &x;
                break;
            case FormatTarget::VALUES:
                formatted = &v;
                break;
            case FormatTarget::INDICES:
                formatted = &idx;
                break;
            case FormatTarget::OUTPUT:
                formatted = &out;
                break;
            default:
                break;
        }
        if (formatted != nullptr) {
            formatted->SetStorageFormat(format);
            formatted->SetOriginFormat(format);
        }
    }
    mask.SetData(gert::TensorData{maskValues.data()});
    if (fault == 1) {
        mask.MutableStorageShape() = gert::Shape{1};
        mask.MutableOriginShape() = gert::Shape{1};
    }
    if (fault == 2) {
        mask.MutableStorageShape() = gert::Shape{1, 2};
        mask.MutableOriginShape() = gert::Shape{1, 2};
    }
    if (fault == 3)
        maskValues[0] = 2;
    if (fault == 8) {
        mask.SetData(gert::TensorData{});
    }
    if (fault == 10) {
        mask.SetDataType(ge::DT_INT32);
    }
    auto wsHolder = gert::ContinuousVector::Create<size_t>(16);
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
                      .TilingDataSize(fault == 6 ? 8 : 4096)
                      .Workspace(ws)
                      .Build();
    auto* ctx = holder.GetContext();
    Result result;
    EXPECT_NE(ctx, nullptr);
    if (!ctx)
        return result;
    if (deterministic && fault != 9) {
        EXPECT_EQ(ctx->GetDeterministic(), 1);
        EXPECT_EQ(platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo()).GetCurNpuArch(), arch);
    }
    auto* runtime = reinterpret_cast<gert::KernelContext*>(ctx)->GetContext();
    const size_t platformSlot = ctx->GetComputeNodeInfo()->GetInputsNum() + ctx->GetComputeNodeInfo()->GetOutputsNum() +
                                1;
    auto* savedPlatform = runtime->values[platformSlot];
    if (fault == 9) {
        runtime->values[platformSlot] = nullptr;
    }
    result.routed = optiling::IsIndexPutV2GlobalSort(ctx);
    if (!result.routed)
        return result;
    // Fault injection: remove only the local-memory output slot from the POD runtime context.
    auto* saved = runtime->values[runtime->input_size + gert::TilingContext::kOutputDynUBufSize];
    if (fault == 7)
        runtime->values[runtime->input_size + gert::TilingContext::kOutputDynUBufSize] = nullptr;
    if (fault >= 20) {
        TestGlobalSortHostTiling tiling(ctx, fault, result.sortPlanCalled);
        result.status = tiling.DoTiling();
    } else {
        result.status = optiling::TilingIndexPutV2GlobalSort(ctx);
    }
    if (fault == 9) {
        runtime->values[platformSlot] = savedPlatform;
    }
    if (fault == 7)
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
    const bool expected = det;
    const auto result = RunGlobalSortHost(det, acc, dtype, indexType);
    ASSERT_EQ(result.routed, expected);
    if (expected) {
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.key, acc ? 2621440 : 2097152);
        EXPECT_EQ(result.data.rows, 10);
        EXPECT_EQ(result.data.cols, 1);
        EXPECT_EQ(result.data.colBlockFactor, 4);
        EXPECT_EQ(result.data.colTailBlockFactor, 4);
        EXPECT_EQ(result.data.rowBlockFactor, 1);
        EXPECT_EQ(result.data.indicesFactor, 1);
        EXPECT_EQ(result.data.ubFactor, 1);
        EXPECT_EQ(result.data.phase3Mode, 1);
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
        for (ge::DataType type : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT8, ge::DT_UINT8, ge::DT_INT32,
                                  ge::DT_INT64, ge::DT_BOOL}) {
            const int64_t boundary = 256 / IndexPutV2::GlobalSortPlan::ValueBytes(type);
            const auto simt = RunGlobalSortHost(true, accumulate, type, ge::DT_INT64, 0, 262144, boundary);
            const auto simd = RunGlobalSortHost(true, accumulate, type, ge::DT_INT64, 0, 262144, boundary + 1);
            const auto single = RunGlobalSortHost(true, accumulate, type, ge::DT_INT64, 0, 262144, boundary + 1, 1);
            ASSERT_EQ(simt.status, ge::GRAPH_SUCCESS);
            ASSERT_EQ(simd.status, ge::GRAPH_SUCCESS);
            ASSERT_EQ(single.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(simt.data.phase3Mode, 1);
            EXPECT_EQ(simd.data.phase3Mode, 0);
            EXPECT_EQ(single.data.phase3Mode, 1);
            EXPECT_EQ(simt.key, simd.key);
            EXPECT_EQ(simt.key, single.key);
            EXPECT_EQ(single.data.rows, 1);
            EXPECT_EQ(single.data.edgeSlotPitch, 0);
        }
    }
}
TEST(IndexPutV2GlobalSortHost, RejectsMalformedMaskAndMissingOutputs)
{
    for (int fault : {1, 2, 3, 6, 7, 8, 9, 10}) {
        SCOPED_TRACE(fault);
        const auto result = RunGlobalSortHost(true, true, ge::DT_FLOAT, ge::DT_INT64, fault);
        ASSERT_TRUE(result.routed);
        EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    }
}
TEST(IndexPutV2GlobalSortHost, RoutesByNpuArch)
{
    const std::vector<std::tuple<const char*, NpuArch, bool>> platforms{
        {"Ascend950", Ops::Base::DAV_3510, true},   {"Ascend350", Ops::Base::DAV_3510, true},
        {"Ascend960DT", Ops::Base::DAV_9201, true}, {"Ascend960PR", Ops::Base::DAV_9202, true},
        {"Ascend910B", Ops::Base::DAV_2201, false}, {"Ascend310B", Ops::Base::DAV_3002, false},
        {"Ascend950", NpuArch::DAV_RESV, false},
    };
    for (const auto& [socVersion, arch, supported] : platforms) {
        for (bool deterministic : {false, true}) {
            SCOPED_TRACE(testing::Message() << socVersion << " arch=" << static_cast<uint32_t>(arch)
                                            << " deterministic=" << deterministic);
            const auto result = RunGlobalSortHost(deterministic, true, ge::DT_FLOAT, ge::DT_INT64, 0, 262144, 4, 10,
                                                  ge::FORMAT_ND, 0, FormatTarget::NONE, socVersion, arch);
            ASSERT_EQ(result.routed, deterministic && supported);
            if (result.routed) {
                EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
            }
        }
    }
}
TEST(IndexPutV2GlobalSortHost, ContiguousFormatVariantsKeepTheSamePlan)
{
    for (const auto& [format, rank] :
         {std::make_pair(ge::FORMAT_NCL, size_t(3)), std::make_pair(ge::FORMAT_NCHW, size_t(4))}) {
        for (auto target : {FormatTarget::SELF, FormatTarget::VALUES, FormatTarget::INDICES, FormatTarget::OUTPUT}) {
            for (bool accumulate : {false, true}) {
                for (int64_t columns : {int64_t(64), int64_t(64) + 1}) {
                    SCOPED_TRACE(testing::Message() << "format=" << format << " target=" << static_cast<int>(target)
                                                    << " accumulate=" << accumulate << " columns=" << columns);
                    const auto nd = RunGlobalSortHost(true, accumulate, ge::DT_FLOAT, ge::DT_INT64, 0, 262144, columns,
                                                      10, ge::FORMAT_ND, rank, target);
                    const auto variant = RunGlobalSortHost(true, accumulate, ge::DT_FLOAT, ge::DT_INT64, 0, 262144,
                                                           columns, 10, format, rank, target);
                    ASSERT_EQ(nd.status, ge::GRAPH_SUCCESS);
                    ASSERT_EQ(variant.status, ge::GRAPH_SUCCESS);
                    EXPECT_EQ(variant.key, nd.key);
                    EXPECT_EQ(variant.blocks, nd.blocks);
                    EXPECT_EQ(variant.workspaceBytes, nd.workspaceBytes);
                    // The complete serialized tiling POD must be invariant under the format label change.
                    EXPECT_EQ(std::memcmp(&variant.data, &nd.data, sizeof(nd.data)), 0);
                }
            }
        }
    }
}
TEST(IndexPutV2GlobalSortHost, IncludesGeneratedWrapperSystemWorkspace)
{
    const auto result = RunGlobalSortHost(true, false, ge::DT_FLOAT, ge::DT_INT64);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    fe::PlatFormInfos platform;
    InitPlatform(platform);
    const uint64_t reserved = platform_ascendc::PlatformAscendC(&platform).GetLibApiWorkSpaceSize();
    ASSERT_GT(reserved, 0);
    ASSERT_NE(reserved, UINT32_MAX);
    EXPECT_EQ(result.workspaceBytes, reserved + result.data.userWorkspaceBytes);
    // SortLib starts at user offset zero; the system prefix is not encoded into ws* offsets.
    EXPECT_EQ(result.data.wsLinear, 0);
}
TEST(IndexPutV2GlobalSortHost, RejectsInsufficientUb)
{
    const auto result = RunGlobalSortHost(true, true, ge::DT_FLOAT, ge::DT_INT64, 0, 32768);
    ASSERT_TRUE(result.routed);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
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
    EXPECT_EQ(sizeof(Index::IndexSimtTilingData), 104);
    EXPECT_EQ(sizeof(Index::IndexNonContinuousTilingData), 432);
    EXPECT_EQ(sizeof(IndexPutV2SimdTilingData), 272);
}
TEST(IndexPutV2GlobalSortKeys, LegacyEncodingsStayUnchanged)
{
    EXPECT_EQ(GET_TPL_TILING_KEY(2, 0, 0, 0, 0, 1, 0, 0), UINT64_C(524290));
    EXPECT_EQ(GET_TPL_TILING_KEY(0, 0, 0, 0, 1, 0, 0, 0), UINT64_C(262144));
    EXPECT_EQ(GET_TPL_TILING_KEY(0, 0, 0, 1, 0, 0, 0, 0), UINT64_C(131072));
    EXPECT_EQ(GET_TPL_TILING_KEY(0, 0, 1, 1, 0, 0, 0, 0), UINT64_C(196608));
    EXPECT_EQ(GET_TPL_TILING_KEY(4, 0, 0, 0, 0, 1, 1, 0), UINT64_C(1572868));
}
TEST(IndexPutV2GlobalSortKeys, NewKeysHaveDedicatedHighBit)
{
    EXPECT_EQ(GET_TPL_TILING_KEY(0, 0, 0, 0, 0, 0, 0, 1), UINT64_C(2097152));
    EXPECT_EQ(GET_TPL_TILING_KEY(0, 0, 0, 0, 0, 1, 0, 1), UINT64_C(2621440));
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
        const auto status = tilingData_.phase3Mode == 1 ? SelectSimtPlan(ub) : SelectSimdPlan(ub);
        return status == Status::SUPPORTED ? PlanWorkspace(limit) : status;
    }

private:
    IndexPutV2GlobalSortTilingData& result_;
};
Status Workspace(IndexPutV2GlobalSortTilingData& data, uint64_t sortBytes, bool accumulate, uint64_t limit)
{
    TestGlobalSortPlanner planner(data, 1, accumulate, 4);
    return planner.Workspace(sortBytes, limit);
}
Status SelectPlan(IndexPutV2GlobalSortTilingData& data, uint32_t cores, uint64_t ub, uint64_t sortBytes,
                  bool accumulate, uint32_t bytes, uint64_t limit)
{
    TestGlobalSortPlanner planner(data, cores, accumulate, bytes);
    return planner.Select(ub, sortBytes, limit);
}
uint64_t Phase3UbBytes(uint32_t indices, uint32_t columns, uint32_t keyBytes, uint32_t permBytes, uint32_t valueBytes,
                       bool accumulate = true)
{
    return TestGlobalSortPlanner::Phase3UbBytes(indices, columns, keyBytes, permBytes, valueBytes, accumulate);
}
} // namespace

TEST(IndexPutV2GlobalSortPlan, MiddleAxisValuesLayout)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({3, 43, 5}, {3, 7, 11, 5}, {0, 1, 0}, {{7, 11}}, 4, td), Status::SUPPORTED);
    EXPECT_EQ(td.m, 77);
    EXPECT_EQ(td.a, 15);
    EXPECT_EQ(td.indexedValueStride, 5);
    EXPECT_EQ(td.sliceValueStride[0], 385);
    EXPECT_EQ(td.sliceValueStride[1], 1);
    EXPECT_EQ(td.sliceSelfStride[0], 215);
    EXPECT_EQ(td.indexedSelfStride[0], 5);
}
TEST(IndexPutV2GlobalSortPlan, SeparatedAxesValuesLayout)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({2, 13, 3, 17, 2}, {11, 13, 2, 3, 2}, {0, 1, 0, 1, 0}, {{11, 13}, {11, 13}}, 2, td),
              Status::SUPPORTED);
    EXPECT_EQ(td.m, 143);
    EXPECT_EQ(td.a, 12);
    EXPECT_EQ(td.indexedValueStride, 12);
    EXPECT_EQ(td.sliceValueStride[0], 6);
    EXPECT_EQ(td.sliceValueStride[1], 2);
}
TEST(IndexPutV2GlobalSortPlan, WidthsAreIndependentOfIndexDtype)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({INT64_C(2147483649)}, {1}, {1}, {{1}}, 1, td), Status::SUPPORTED);
    EXPECT_EQ(td.keyBytes, 8);
    EXPECT_EQ(td.permBytes, 4);
    ASSERT_EQ(Metadata({2}, {INT64_C(1073741824)}, {1}, {{INT64_C(1073741824)}}, 1, td), Status::SUPPORTED);
    EXPECT_EQ(td.keyBytes, 4);
    EXPECT_EQ(td.permBytes, 4);
    ASSERT_EQ(Metadata({2}, {INT64_C(1073741825)}, {1}, {{INT64_C(1073741825)}}, 1, td), Status::SUPPORTED);
    EXPECT_EQ(td.keyBytes, 4);
    EXPECT_EQ(td.permBytes, 8);
}
TEST(IndexPutV2GlobalSortPlan, InvalidContractsAndOverflow)
{
    IndexPutV2GlobalSortTilingData td{};
    EXPECT_EQ(Metadata({2}, {1}, {2}, {{1}}, 4, td), Status::INVALID);
    EXPECT_EQ(Metadata({2, 3}, {2}, {1, 1}, {{2}, {1}}, 4, td), Status::UNSUPPORTED);
    EXPECT_EQ(Metadata({2, 3}, {2}, {1}, {{2}}, 4, td), Status::INVALID);
    EXPECT_EQ(Metadata({0}, {1}, {1}, {{1}}, 4, td), Status::INVALID);
    EXPECT_EQ(Metadata({INT64_MAX, 2}, {1, 2}, {1, 0}, {{1}}, 4, td), Status::RESOURCE_ERROR);
    EXPECT_EQ(Metadata({INT64_MAX}, {1}, {1}, {{1}}, 8, td), Status::RESOURCE_ERROR);
}
TEST(IndexPutV2GlobalSortPlan, EmptyAndScalarIndices)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({3, 5}, {0, 5}, {1, 0}, {{0}}, 4, td), Status::SUPPORTED);
    EXPECT_EQ(td.m, 0);
    EXPECT_EQ(td.selfNumel, 15);
    ASSERT_EQ(Metadata({3, 5}, {5}, {1, 0}, {{}}, 4, td), Status::SUPPORTED);
    EXPECT_EQ(td.m, 1);
    EXPECT_EQ(td.indexedValueStride, 0);
}
TEST(IndexPutV2GlobalSortPlan, AlignedWorkspaceAndResourceLimit)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({37, 33}, {127, 33}, {1, 0}, {{127}}, 2, td), Status::SUPPORTED);
    td.rows = 3;
    ASSERT_EQ(Workspace(td, 12345, true, UINT64_C(1) << 30), Status::SUPPORTED);
    EXPECT_EQ(td.edgeSlotPitch, 256);
    EXPECT_EQ(td.wsLinear % 128, 0);
    EXPECT_EQ(td.wsSorted % 128, 0);
    EXPECT_EQ(td.wsPerm % 128, 0);
    EXPECT_EQ(td.wsEdgeMeta % 128, 0);
    EXPECT_EQ(td.wsEdgeSum % 128, 0);
    EXPECT_EQ(Workspace(td, 12345, true, 1024), Status::RESOURCE_ERROR);
    ASSERT_EQ(Workspace(td, 0, false, UINT64_C(1) << 30), Status::SUPPORTED);
    EXPECT_EQ(td.edgeSlotPitch, 0);
    EXPECT_EQ(td.wsEdgeMeta, td.wsEdgeSum);
}

TEST(IndexPutV2GlobalSortPlan, V2RowOnlyPartition)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({13, 4}, {10, 4}, {1, 0}, {{10}}, 4, td), Status::SUPPORTED);
    ASSERT_EQ(SelectPlan(td, 56, 192 * 1024, 0, true, 4, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(td.rows, 10);
    EXPECT_EQ(td.cols, 1);
    ASSERT_EQ(SelectPlan(td, 4, 192 * 1024, 0, true, 4, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(td.rowBlockFactor, 3);
    EXPECT_EQ(td.rowTailBlockFactor, 1);
    ASSERT_EQ(Metadata({13, 1}, {97, 1}, {1, 0}, {{97}}, 4, td), Status::SUPPORTED);
    ASSERT_EQ(SelectPlan(td, 56, 192 * 1024, 0, true, 4, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(td.rows, 49);
    EXPECT_EQ(td.rowBlockFactor, 2);
    EXPECT_EQ(td.rowTailBlockFactor, 1);
    ASSERT_EQ(Metadata({13, 64}, {2, 64}, {1, 0}, {{2}}, 2, td), Status::SUPPORTED);
    ASSERT_EQ(SelectPlan(td, 8, 192 * 1024, 0, true, 2, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(td.rows, 2);
    EXPECT_EQ(td.cols, 1);
    EXPECT_EQ(td.colBlockFactor, 64);
    EXPECT_EQ(td.colTailBlockFactor, 64);
}
TEST(IndexPutV2GlobalSortPlan, SimdSplitsWideSlicesAndSimtKeepsRows)
{
    for (bool accumulate : {false, true}) {
        for (int64_t m : {1, 2, 8, 97}) {
            IndexPutV2GlobalSortTilingData td{};
            ASSERT_EQ(Metadata({13, 4097}, {m, 4097}, {1, 0}, {{m}}, 2, td), Status::SUPPORTED);
            ASSERT_EQ(SelectPlan(td, 56, 192 * 1024, 0, accumulate, 2, SIZE_MAX), Status::SUPPORTED);
            EXPECT_LE(td.rows * td.cols, 56);
            EXPECT_EQ((td.cols - 1) * td.colBlockFactor + td.colTailBlockFactor, td.a);
            if (m == 2 || m == 8) {
                EXPECT_GT(td.cols, 1);
                EXPECT_EQ(td.colBlockFactor * 2 % 512, 0);
                EXPECT_GE(td.colTailBlockFactor * 2, 512);
            } else {
                EXPECT_EQ(td.cols, 1);
            }
            EXPECT_EQ(td.phase3Mode, m == 1 ? 1 : 0);
            EXPECT_EQ(td.ubFactor, m == 1 ? 1 : td.colBlockFactor);
            EXPECT_EQ((td.rows - 1) * td.rowBlockFactor + td.rowTailBlockFactor, m);
        }
    }
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({4, 5}, {8, 5}, {1, 0}, {{8}}, 4, td), Status::SUPPORTED);
    ASSERT_EQ(SelectPlan(td, 3, 192 * 1024, 0, true, 4, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(td.rows, 3);
    EXPECT_EQ(td.rowBlockFactor, 3);
    EXPECT_EQ(td.rowTailBlockFactor, 2);
    EXPECT_EQ(td.edgeSlotPitch, 128);
}
TEST(IndexPutV2GlobalSortPlan, TileSearchAndResourceFailure)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({13, 4097}, {65537, 4097}, {1, 0}, {{65537}}, 4, td), Status::SUPPORTED);
    ASSERT_EQ(SelectPlan(td, 56, 192 * 1024, 0, true, 4, SIZE_MAX), Status::SUPPORTED);
    EXPECT_GT(td.indicesFactor, 256);
    EXPECT_EQ(td.ubFactor, 4097);
    EXPECT_LE(Phase3UbBytes(td.indicesFactor, td.ubFactor, td.keyBytes, td.permBytes, 4), 192 * 1024);
    ASSERT_EQ(SelectPlan(td, 56, 160, 0, true, 4, SIZE_MAX), Status::SUPPORTED);
    EXPECT_LE(Phase3UbBytes(td.indicesFactor, td.ubFactor, td.keyBytes, td.permBytes, 4), 160);
    EXPECT_EQ(SelectPlan(td, 56, 159, 0, true, 4, SIZE_MAX), Status::RESOURCE_ERROR);
    ASSERT_EQ(SelectPlan(td, 56, 96, 0, false, 4, SIZE_MAX), Status::SUPPORTED);
    EXPECT_LE(Phase3UbBytes(td.indicesFactor, td.ubFactor, td.keyBytes, td.permBytes, 4, false), 96);
    EXPECT_EQ(SelectPlan(td, 56, 192 * 1024, 0, true, 4, 1), Status::RESOURCE_ERROR);
}
TEST(IndexPutV2GlobalSortPlan, SimdColumnTailAndWorkspaceStayIndependent)
{
    for (uint32_t valueBytes : {1U, 2U, 4U, 8U}) {
        for (int64_t columns : {int64_t(512 / valueBytes + 1), int64_t(4097)}) {
            IndexPutV2GlobalSortTilingData td{};
            ASSERT_EQ(Metadata({13, columns}, {2, columns}, {1, 0}, {{2}}, valueBytes, td), Status::SUPPORTED);
            ASSERT_EQ(SelectPlan(td, 56, 192 * 1024, 0, false, valueBytes, SIZE_MAX), Status::SUPPORTED);
            EXPECT_LE(td.rows * td.cols, 56);
            EXPECT_EQ((td.cols - 1) * td.colBlockFactor + td.colTailBlockFactor, columns);
            if (columns == 512 / valueBytes + 1) {
                EXPECT_EQ(td.cols, 1); // A 512B block plus a tiny tail must not create a second column core.
            } else {
                EXPECT_GT(td.cols, 1);
                EXPECT_GE(td.colTailBlockFactor * valueBytes, 512);
            }
            const auto columnsWorkspace = td.userWorkspaceBytes;
            td.cols = 1;
            ASSERT_EQ(Workspace(td, 0, false, SIZE_MAX), Status::SUPPORTED);
            EXPECT_EQ(td.userWorkspaceBytes, columnsWorkspace);
        }
    }
    auto launch = RunGlobalSortHost(true, true, ge::DT_FLOAT, ge::DT_INT64, 0, 262144, 4097, 2);
    ASSERT_EQ(launch.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(launch.data.cols, 1);
    EXPECT_EQ(launch.blocks, launch.data.rows * launch.data.cols);
}
TEST(IndexPutV2GlobalSortPlan, SimdBudgetMatchesBuffersAndUsesColumnTiles)
{
    EXPECT_EQ(Phase3UbBytes(8, 64, 4, 8, 2, true), 32 + 64 + 2 * 128 + 256);
    EXPECT_EQ(Phase3UbBytes(8, 64, 4, 8, 2, false), 32 + 64 + 128);
    for (uint32_t keyBytes : {4U, 8U}) {
        for (uint32_t permBytes : {4U, 8U}) {
            IndexPutV2GlobalSortTilingData td{};
            ASSERT_EQ(Metadata({13, 1000003}, {257, 1000003}, {1, 0}, {{257}}, 2, td), Status::SUPPORTED);
            td.keyBytes = keyBytes;
            td.permBytes = permBytes;
            ASSERT_EQ(SelectPlan(td, 56, 192 * 1024, 0, true, 2, SIZE_MAX), Status::SUPPORTED);
            EXPECT_GT(td.ubFactor, 1024);
            EXPECT_LT(td.ubFactor, td.colBlockFactor);
            EXPECT_GT(td.indicesFactor, 0);
            EXPECT_LE(td.indicesFactor, td.rowBlockFactor);
            EXPECT_LE(Phase3UbBytes(td.indicesFactor, td.ubFactor, keyBytes, permBytes, 2), 192 * 1024);
        }
    }
}
TEST(IndexPutV2GlobalSortHost, AccumulatePartialWidthMatchesDtype)
{
    const std::vector<std::pair<ge::DataType, uint32_t>> types{
        {ge::DT_FLOAT16, 4}, {ge::DT_BF16, 4},  {ge::DT_FLOAT, 4}, {ge::DT_INT8, 1},
        {ge::DT_UINT8, 1},   {ge::DT_INT32, 4}, {ge::DT_INT64, 8}, {ge::DT_BOOL, 1}};
    for (const auto& [dtype, partialBytes] : types) {
        for (const int64_t columns : {int64_t(3), int64_t(4097)}) {
            SCOPED_TRACE(testing::Message() << "dtype=" << dtype << " columns=" << columns);
            const auto result = RunGlobalSortHost(true, true, dtype, ge::DT_INT64, 0, 262144, columns, 97);
            ASSERT_TRUE(result.routed);
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(result.data.phase3Mode, columns == 3 ? 1 : 0);
            ASSERT_GT(result.data.rows, 1);
            const uint64_t expectedPitch = (columns * partialBytes + 127) / 128 * 128;
            EXPECT_EQ(result.data.edgeSlotPitch, expectedPitch);
            EXPECT_EQ(result.data.userWorkspaceBytes - result.data.wsEdgeSum, 2ULL * result.data.rows * expectedPitch);
            const auto single = RunGlobalSortHost(true, true, dtype, ge::DT_INT64, 0, 262144, columns, 1);
            ASSERT_EQ(single.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(single.data.phase3Mode, 1);
            EXPECT_EQ(single.data.edgeSlotPitch, 0);
            EXPECT_EQ(single.data.userWorkspaceBytes, 128);
        }
    }
}
TEST(IndexPutV2GlobalSortPlan, AccumulateUbBudgetUsesNativeIntegerWidth)
{
    // Two input/output slots plus one sum: 1B integers/bool, 2B floats, 4B values, 8B integers.
    for (const auto& [valueBytes, sumBytes] :
         std::vector<std::pair<uint32_t, uint32_t>>{{1, 1}, {2, 4}, {4, 4}, {8, 8}}) {
        for (uint32_t columns : {1U, 31U, 32U, 33U, 4097U}) {
            const auto align = [](uint64_t bytes) { return (bytes + 31) / 32 * 32; };
            EXPECT_EQ(Phase3UbBytes(7, columns, 4, 8, valueBytes),
                      align(7 * 4) + align(7 * 8) + 2 * align(columns * valueBytes) + align(columns * sumBytes));
        }
        IndexPutV2GlobalSortTilingData td{};
        ASSERT_EQ(Metadata({13, 1000003}, {257, 1000003}, {1, 0}, {{257}}, valueBytes, td), Status::SUPPORTED);
        ASSERT_EQ(SelectPlan(td, 56, 192 * 1024, 0, true, valueBytes, SIZE_MAX), Status::SUPPORTED);
        EXPECT_EQ(td.phase3Mode, 0);
        EXPECT_GT(td.ubFactor, 0);
        EXPECT_LE(Phase3UbBytes(td.indicesFactor, td.ubFactor, td.keyBytes, td.permBytes, valueBytes), 192 * 1024);
        EXPECT_EQ(td.edgeSlotPitch, (uint64_t(td.a) * sumBytes + 127) / 128 * 128);
    }
}
TEST(IndexPutV2GlobalSortPlan, WorkspaceBudgetHasNoEightGiBLimit)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({1, 2147483649LL}, {1, 2147483649LL}, {1, 0}, {{1}}, 4, td), Status::SUPPORTED);
    ASSERT_EQ(Workspace(td, 0, false, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(td.userWorkspaceBytes, 128); // M=1 only retains its linear key.
    ASSERT_EQ(Metadata({1, 2147483649LL}, {2, 2147483649LL}, {1, 0}, {{2}}, 4, td), Status::SUPPORTED);
    ASSERT_EQ(Workspace(td, 9ULL << 30, false, SIZE_MAX), Status::SUPPORTED);
    EXPECT_GT(td.userWorkspaceBytes, 8ULL << 30);
}
TEST(IndexPutV2GlobalSortPlan, SharedValuesLayoutAndReasons)
{
    Shape expected;
    const char* reason = "";
    ASSERT_EQ(BuildValueShape({5, 3, 7}, {1, 0, 1}, {2, 3}, expected, nullptr, nullptr, &reason), Status::SUPPORTED);
    EXPECT_EQ(expected, (Shape{2, 3, 3}));
    IndexPutV2GlobalSortTilingData data{};
    ASSERT_EQ(Metadata({5, 3, 7}, expected, {1, 0, 1}, {{2, 3}, {2, 3}}, 4, data, &reason), Status::SUPPORTED);
    EXPECT_EQ(data.valueNumel, 18);
    EXPECT_EQ(Metadata({5, 3, 7}, {4}, {1, 0, 1}, {{2, 3}, {2, 3}}, 4, data, &reason), Status::UNSUPPORTED);
    EXPECT_NE(std::string(reason).find("values"), std::string::npos);
    EXPECT_EQ(BuildValueShape({5, 3}, {0, 0}, {2}, expected, nullptr, nullptr, &reason), Status::INVALID);
}
TEST(IndexPutV2GlobalSortPlan, SortFailureAndEmptyResources)
{
    for (int fault : {20, 21}) {
        const auto result = RunGlobalSortHost(true, true, ge::DT_FLOAT, ge::DT_INT64, fault);
        ASSERT_TRUE(result.routed);
        EXPECT_TRUE(result.sortPlanCalled);
        EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    }
    const auto empty = RunGlobalSortHost(true, true, ge::DT_FLOAT, ge::DT_INT64, 22, 192 * 1024, 4, 0);
    ASSERT_EQ(empty.status, ge::GRAPH_SUCCESS);
    EXPECT_FALSE(empty.sortPlanCalled);
    EXPECT_EQ(empty.blocks, 1);
    EXPECT_EQ(empty.data.userWorkspaceBytes, 0);
    const auto single = RunGlobalSortHost(true, true, ge::DT_FLOAT, ge::DT_INT64, 22, 192 * 1024, 4097, 1);
    ASSERT_EQ(single.status, ge::GRAPH_SUCCESS);
    EXPECT_FALSE(single.sortPlanCalled);
    EXPECT_EQ(single.blocks, 1);
    EXPECT_EQ(single.data.userWorkspaceBytes, 128);
    EXPECT_EQ(single.data.numTileData, 0);
}
TEST(IndexPutV2GlobalSortPlan, ConservativePhase3Layouts)
{
    struct Case {
        Shape self;
        Shape mask;
        uint32_t mode;
    };
    const std::vector<Case> cases{
        {{7, 11, 257}, {1, 1, 1}, 1},       {{7, 11, 257}, {1, 1, 0}, 0},
        {{257, 7, 11}, {0, 1, 1}, 1},       {{2, 7, 257}, {0, 1, 0}, 1},
        {{1, 7, 257}, {0, 1, 0}, 0},        {{7, 257, 11}, {1, 0, 1}, 1},
        {{7, 2, 11, 257}, {1, 0, 1, 0}, 1}, {{1, 1, 7, 11, 257}, {0, 0, 1, 1, 0}, 0},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(testing::PrintToString(test.mask));
        const size_t k = std::count(test.mask.begin(), test.mask.end(), 1);
        IndexPutV2GlobalSortTilingData td{};
        Shape expected;
        ASSERT_EQ(BuildValueShape(test.self, test.mask, {10}, expected), Status::SUPPORTED);
        ASSERT_EQ(Metadata(test.self, expected, test.mask, std::vector<Shape>(k, Shape{10}), 4, td), Status::SUPPORTED);
        EXPECT_EQ(td.phase3Mode, test.mode);
    }
}
TEST(IndexPutV2GlobalSortPlan, Phase3StrictByteThresholdAndSingleIndex)
{
    for (uint32_t bytes : {1U, 2U, 4U, 8U}) {
        for (int64_t a : {int64_t(256 / bytes), int64_t(256 / bytes + 1)}) {
            IndexPutV2GlobalSortTilingData td{}, broadcast{};
            ASSERT_EQ(Metadata({13, a}, {10, a}, {1, 0}, {{10}}, bytes, td), Status::SUPPORTED);
            const uint32_t mode = a * bytes > 256 ? 0 : 1;
            EXPECT_EQ(td.phase3Mode, mode);
            Shape expected;
            ASSERT_EQ(BuildValueShape({13, a}, {1, 0}, {10}, expected), Status::SUPPORTED);
            ASSERT_EQ(Metadata({13, a}, expected, {1, 0}, {{10}}, bytes, broadcast), Status::SUPPORTED);
            EXPECT_EQ(broadcast.phase3Mode, td.phase3Mode);
            ASSERT_EQ(Metadata({13, a}, {1, a}, {1, 0}, {{1}}, bytes, td), Status::SUPPORTED);
            EXPECT_EQ(td.phase3Mode, 1);
        }
    }
}
TEST(IndexPutV2GlobalSortPlan, SimtUbBudgetAndSharedBoundaryWorkspace)
{
    IndexPutV2GlobalSortTilingData td{};
    ASSERT_EQ(Metadata({7, 257, 11}, {10, 257}, {1, 0, 1}, {{10}, {10}}, 2, td), Status::SUPPORTED);
    ASSERT_EQ(td.phase3Mode, 1);
    EXPECT_EQ(SelectPlan(td, 4, 319, 0, true, 2, SIZE_MAX), Status::RESOURCE_ERROR);
    ASSERT_EQ(SelectPlan(td, 4, 320, 0, true, 2, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(td.rows, 4);
    EXPECT_EQ(td.rowBlockFactor, 3);
    EXPECT_EQ(td.rowTailBlockFactor, 1);
    EXPECT_EQ(td.cols, 1);
    EXPECT_EQ(td.indicesFactor, 1);
    EXPECT_EQ(td.ubFactor, 1);
    EXPECT_EQ(td.edgeSlotPitch, 1152);
    EXPECT_EQ(td.wsEdgeSum - td.wsEdgeMeta, 2 * td.rows * 128);
    EXPECT_EQ(td.userWorkspaceBytes - td.wsEdgeSum, 2 * td.rows * td.edgeSlotPitch);
    auto simd = td;
    simd.phase3Mode = 0;
    ASSERT_EQ(SelectPlan(simd, 4, 192 * 1024, 0, true, 2, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(simd.rows, td.rows);
    EXPECT_EQ(simd.edgeSlotPitch, td.edgeSlotPitch);
    EXPECT_EQ(simd.userWorkspaceBytes, td.userWorkspaceBytes);
    ASSERT_EQ(SelectPlan(td, 4, 320, 0, false, 2, SIZE_MAX), Status::SUPPORTED);
    EXPECT_EQ(td.edgeSlotPitch, 0);
    EXPECT_EQ(td.wsEdgeMeta, td.wsEdgeSum);
    EXPECT_EQ(td.wsEdgeSum, td.userWorkspaceBytes);
    EXPECT_EQ(SelectPlan(td, 4, 320, 0, true, 2, 1), Status::RESOURCE_ERROR);
}
TEST(IndexPutV2GlobalSortPlan, RejectsSortFailureAndIncompleteLargeCoverage)
{
    // SortLib's internal overflow guards were reverted and remain a separate public-component issue.
    // Exercise IndexPutV2's own error and coverage checks without requiring those unimplemented guards.
    for (int64_t indexCount : {INT64_C(1073741825), INT64_C(4294967296)}) {
        for (int fault : {20, 21}) {
            SCOPED_TRACE(testing::Message() << "M=" << indexCount << " fault=" << fault);
            const auto result = RunGlobalSortHost(true, true, ge::DT_FLOAT, ge::DT_INT64, fault, 262144, 1, indexCount);
            ASSERT_TRUE(result.routed);
            EXPECT_TRUE(result.sortPlanCalled);
            EXPECT_EQ(result.status, ge::GRAPH_FAILED);
        }
    }
}

TEST(IndexPutV2GlobalSortPlan, RejectsInvalidModeAndAddressBounds)
{
    IndexPutV2GlobalSortTilingData data{};
    ASSERT_EQ(Metadata({13, 65}, {10, 65}, {1, 0}, {{10}}, 4, data), Status::SUPPORTED);
    data.phase3Mode = 2;
    EXPECT_EQ(SelectPlan(data, 4, 192 * 1024, 0, true, 4, SIZE_MAX), Status::INVALID);
    data.sliceSelfStride[0] = INT64_MAX;
    uint64_t upper = 0;
    const char* reason = "";
    EXPECT_EQ(CheckAddressBounds(data, 4, upper, &reason), Status::RESOURCE_ERROR);
    EXPECT_NE(std::string(reason).find("overflow"), std::string::npos);
}
TEST(IndexPutV2GlobalSortPlan, SimdAdmissionProvesDenseColumns)
{
    for (size_t rank = 1; rank <= 5; ++rank) {
        for (uint32_t bits = 1; bits < (1U << rank); ++bits) {
            for (int64_t leading : {1, 2}) {
                Shape self(rank, 3), mask(rank);
                self[0] = leading;
                self.back() = 257;
                size_t indices = 0;
                for (size_t axis = 0; axis < rank; ++axis) {
                    mask[axis] = (bits >> axis) & 1;
                    indices += mask[axis];
                }
                Shape expected;
                ASSERT_EQ(BuildValueShape(self, mask, {10}, expected), Status::SUPPORTED);
                IndexPutV2GlobalSortTilingData data{};
                ASSERT_EQ(Metadata(self, expected, mask, std::vector<Shape>(indices, Shape{10}), 2, data),
                          Status::SUPPORTED);
                if (data.phase3Mode != 0) {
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
    return GET_TPL_TILING_KEY(nonContinuous ? 0 : 2, 0, 0, 0, nonContinuous, accumulate, overlength, 0);
}
} // namespace Index
TEST(IndexPutV2GlobalSortKeys, SharedIndexEncodingMatchesGlobalSortDisabled)
{
    for (bool nonContinuous : {false, true}) {
        for (bool accumulate : {false, true}) {
            for (bool overlength : {false, true}) {
                const uint64_t expected = GET_TPL_TILING_KEY(nonContinuous ? 0 : 2, 0, 0, 0, nonContinuous, accumulate,
                                                             overlength, 0);
                EXPECT_EQ(Index::SharedSimtKeyForTest(nonContinuous, accumulate, overlength), expected);
                EXPECT_EQ(expected & (UINT64_C(1) << 21), 0);
            }
        }
    }
}
