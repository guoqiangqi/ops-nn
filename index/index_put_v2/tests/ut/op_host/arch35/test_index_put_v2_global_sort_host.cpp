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
struct Result {
    bool routed = false;
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t key = 0;
    uint32_t blocks = 0;
    IndexPutV2::IndexPutV2GlobalSortTilingData data{};
};
Result RunGlobalSortHost(bool deterministic, bool accumulate, ge::DataType valueType, ge::DataType indexType,
                         int fault = 0, uint64_t ub = 262144)
{
    fe::PlatFormInfos platform;
    platform.Init();
    std::map<std::string, std::string> soc{
        {"ai_core_cnt", "56"}, {"vector_core_cnt", "56"}, {"core_type_list", "AICore"}};
    std::map<std::string, std::string> spec{{"ub_size", std::to_string(ub)}};
    std::map<std::string, std::string> version{{"Short_SoC_version", "Ascend950"}};
    platform.SetPlatformRes("SoCInfo", soc);
    platform.SetPlatformRes("AICoreSpec", spec);
    platform.SetPlatformRes("version", version);
    platform.SetCoreNumByCoreType("AICore");
    const gert::StorageFormat nd{ge::FORMAT_ND, ge::FORMAT_ND, {}};
    gert::Tensor x({{13, 4}, {13, 4}}, nd, gert::kFollowing, valueType, nullptr);
    gert::Tensor v({{10, 4}, {10, 4}}, nd, gert::kFollowing, valueType, nullptr);
    int64_t maskValues[2] = {1, 0};
    gert::Tensor mask({{2}, {2}}, nd, gert::kFollowing, ge::DT_INT64, nullptr);
    mask.SetData(gert::TensorData{maskValues});
    gert::Tensor idx({{10}, {10}}, nd, gert::kFollowing, indexType, nullptr);
    gert::Tensor out({{13, 4}, {13, 4}}, nd, gert::kFollowing, valueType, nullptr);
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
    if (fault == 4)
        x.SetStorageFormat(ge::FORMAT_NCHW);
    if (fault == 5)
        idx.SetStorageFormat(ge::FORMAT_NCHW);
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
    if (deterministic) {
        EXPECT_EQ(ctx->GetDeterministic(), 1);
        EXPECT_EQ(platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo()).GetSocVersion(),
                  platform_ascendc::SocVersion::ASCEND950);
    }
    result.routed = optiling::IsIndexPutV2GlobalSort(ctx);
    if (!result.routed)
        return result;
    // Fault injection: remove only the local-memory output slot from the POD runtime context.
    auto* runtime = reinterpret_cast<gert::KernelContext*>(ctx)->GetContext();
    auto* saved = runtime->values[runtime->input_size + gert::TilingContext::kOutputDynUBufSize];
    if (fault == 7)
        runtime->values[runtime->input_size + gert::TilingContext::kOutputDynUBufSize] = nullptr;
    result.status = optiling::TilingIndexPutV2GlobalSort(ctx);
    if (fault == 7)
        runtime->values[runtime->input_size + gert::TilingContext::kOutputDynUBufSize] = saved;
    result.key = ctx->GetTilingKey();
    result.blocks = ctx->GetBlockDim();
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
        EXPECT_EQ(result.key, acc ? 2621440 : 2097152);
        EXPECT_EQ(result.data.rows, 10);
        EXPECT_EQ(result.data.cols, 1);
        EXPECT_EQ(result.data.colBlockFactor, 4);
        EXPECT_EQ(result.data.colTailBlockFactor, 4);
        EXPECT_EQ(result.data.rowBlockFactor, 1);
        EXPECT_EQ(result.data.indicesFactor, 1);
        EXPECT_GT(result.blocks, 0);
    }
}
INSTANTIATE_TEST_SUITE_P(FinalDesign64, IndexPutV2GlobalSortRoute,
                         testing::Combine(testing::Bool(), testing::Bool(),
                                          testing::Values(ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_INT64,
                                                          ge::DT_INT32, ge::DT_INT8, ge::DT_UINT8, ge::DT_BOOL),
                                          testing::Values(ge::DT_INT32, ge::DT_INT64)));
TEST(IndexPutV2GlobalSortHost, RejectsMalformedMaskFormatAndMissingOutputs)
{
    for (int fault = 1; fault <= 7; ++fault) {
        SCOPED_TRACE(fault);
        EXPECT_EQ(RunGlobalSortHost(true, true, ge::DT_FLOAT, ge::DT_INT64, fault).status, ge::GRAPH_FAILED);
    }
}
TEST(IndexPutV2GlobalSortHost, RejectsInsufficientUb)
{
    EXPECT_EQ(RunGlobalSortHost(true, true, ge::DT_FLOAT, ge::DT_INT64, 0, 32768).status, ge::GRAPH_FAILED);
}
} // namespace
