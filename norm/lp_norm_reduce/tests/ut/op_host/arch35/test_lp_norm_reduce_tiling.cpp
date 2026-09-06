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
 * \file test_lp_norm_reduce_tiling.cpp
 * \brief
 */
#include <iostream>
#include <limits>
#include <vector>
#include <gtest/gtest.h>

#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "norm/lp_norm_reduce/op_host/arch35/lp_norm_reduce_tiling.h"

using namespace std;
using namespace ge;
using namespace ut_util;

class LpNormReduceTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "LpNormReduceTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "LpNormReduceTilingTest TearDown" << std::endl; }
};

namespace {
constexpr int64_t P_POS_INF = 2147483647LL;
constexpr int64_t P_NEG_INF = -2147483648LL;
constexpr uint32_t MOCK_VECTOR_CORE_NUM = 64U;
constexpr uint64_t MOCK_UB_SIZE_BYTES = 253952UL;
constexpr size_t TILING_DATA_CAPACITY_BYTES = 4096U;
constexpr size_t WORKSPACE_CAPACITY_BYTES = 16U * TILING_DATA_CAPACITY_BYTES;
constexpr float DEFAULT_EPSILON = 1e-12F;

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (const int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

// 跑一次 tiling, 返回 tiling 函数的状态码
ge::graphStatus DoLpNormReduceTiling(const gert::StorageShape& x, const gert::StorageShape& y, ge::DataType xDtype,
                                     ge::DataType yDtype, int64_t p, const std::vector<int64_t>& axes, bool keepdim,
                                     uint64_t* tilingKey = nullptr, uint32_t* scheduleMode = nullptr,
                                     optiling::LpNormReduceTilingData* tilingData = nullptr,
                                     ge::Format xFormat = ge::FORMAT_ND, ge::Format yFormat = ge::FORMAT_ND)
{
    std::string opType("LpNormReduce");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    if (opImpl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto tilingFunc = opImpl->tiling;
    if (tilingFunc == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const string compileInfoString = "{\"hardware_info\":{\"UB_SIZE\":" + std::to_string(MOCK_UB_SIZE_BYTES) +
                                     ",\"CORE_NUM\":" + std::to_string(MOCK_VECTOR_CORE_NUM) +
                                     ",\"socVersion\":\"Ascend950\"}}";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    if (!platformInfo.Init()) {
        return ge::GRAPH_FAILED;
    }

    Ops::Base::ReduceOpCompileInfo compileInfo;
    compileInfo.vectorCoreNum = MOCK_VECTOR_CORE_NUM;
    // 直接调用 tiling 回调时不会先执行 TilingParse，需显式模拟真实平台的 UB 容量。
    compileInfo.ubSize = MOCK_UB_SIZE_BYTES;

    auto param = gert::TilingData::CreateCap(TILING_DATA_CAPACITY_BYTES);
    if (param == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(WORKSPACE_CAPACITY_BYTES);
    if (workspaceSizeHolder == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto wsSize = static_cast<gert::ContinuousVector*>(static_cast<void*>(workspaceSizeHolder.get()));

    gert::StorageShape xShape = x;
    gert::StorageShape yShape = y;
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(static_cast<char*>(static_cast<void*>(&platformInfo)))
                      .NodeInputTd(0, xDtype, xFormat, xFormat)
                      .NodeOutputTd(0, yDtype, yFormat, yFormat)
                      .NodeAttrs({{"p", Ops::NN::AnyValue::CreateFrom<int64_t>(p)},
                                  {"axes", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(axes)},
                                  {"keepdim", Ops::NN::AnyValue::CreateFrom<bool>(keepdim)},
                                  {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(DEFAULT_EPSILON)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    if (tilingContext == nullptr || tilingContext->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto ret = tilingFunc(tilingContext);
    if (tilingKey != nullptr) {
        *tilingKey = tilingContext->GetTilingKey();
    }
    if (scheduleMode != nullptr) {
        *scheduleMode = tilingContext->GetScheduleMode();
    }
    if (ret == ge::GRAPH_SUCCESS && tilingData != nullptr) {
        auto rawTilingData = tilingContext->GetRawTilingData();
        if (rawTilingData == nullptr || rawTilingData->GetData() == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *tilingData = *reinterpret_cast<const optiling::LpNormReduceTilingData*>(rawTilingData->GetData());
    }
    return ret;
}

// 同 shape / 同 axes 下, tiling key 的差异只可能来自 TemplateNum,
// 因此用"key 是否相等"判定分支选择, 不依赖 key 的位域排布
uint64_t TilingKeyForP(int64_t p)
{
    uint64_t key = 0;
    gert::StorageShape x = {{32, 64}, {32, 64}};
    gert::StorageShape y = {{32}, {32}};
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, p, {1}, false, &key), ge::GRAPH_SUCCESS);
    return key;
}
} // namespace

TEST_F(LpNormReduceTilingTest, seven_p_branches_map_to_distinct_templates)
{
    const std::vector<int64_t> pList = {0, 1, 2, 3, P_NEG_INF, P_POS_INF, 4};
    std::vector<uint64_t> keys;
    for (int64_t p : pList) {
        keys.push_back(TilingKeyForP(p));
    }
    for (size_t i = 0; i < keys.size(); i++) {
        for (size_t j = i + 1; j < keys.size(); j++) {
            EXPECT_NE(keys[i], keys[j]) << "p=" << pList[i] << " and p=" << pList[j] << " share a tiling key";
        }
    }
}

// p >= 4 共用同一个通用幂模板
TEST_F(LpNormReduceTilingTest, p_ge_four_shares_generic_template)
{
    EXPECT_EQ(TilingKeyForP(4), TilingKeyForP(5));
    EXPECT_EQ(TilingKeyForP(4), TilingKeyForP(100));
    EXPECT_EQ(TilingKeyForP(4), TilingKeyForP(static_cast<int64_t>(P_POS_INF) + 1));
    EXPECT_EQ(TilingKeyForP(4), TilingKeyForP(1LL << 40));
    EXPECT_EQ(TilingKeyForP(4), TilingKeyForP(std::numeric_limits<int64_t>::max()));
}

TEST_F(LpNormReduceTilingTest, finite_negative_p_is_rejected)
{
    gert::StorageShape x = {{32, 64}, {32, 64}};
    gert::StorageShape y = {{32}, {32}};
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, -1, {1}, false), ge::GRAPH_FAILED);
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, -2, {1}, false), ge::GRAPH_FAILED);
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, P_NEG_INF + 1, {1}, false), ge::GRAPH_FAILED);
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, std::numeric_limits<int64_t>::min(), {1}, false),
              ge::GRAPH_FAILED);
}

TEST_F(LpNormReduceTilingTest, fp16_input)
{
    gert::StorageShape x = {{32, 64}, {32, 64}};
    gert::StorageShape y = {{32}, {32}};
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT16, ge::DT_FLOAT16, 2, {1}, false), ge::GRAPH_SUCCESS);
}

TEST_F(LpNormReduceTilingTest, bf16_input)
{
    gert::StorageShape x = {{32, 64}, {32, 64}};
    gert::StorageShape y = {{32}, {32}};
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_BF16, ge::DT_BF16, 2, {1}, false), ge::GRAPH_SUCCESS);
}

TEST_F(LpNormReduceTilingTest, empty_axes_reduces_all)
{
    gert::StorageShape x = {{8, 16, 32}, {8, 16, 32}};
    gert::StorageShape y = {{}, {}};
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, 2, {}, false), ge::GRAPH_SUCCESS);
}

// InferShape 的 canonical 输出是 rank-0；旧 GEIR/Kernel 直调也可能把标量整体物化为 [1]。
TEST_F(LpNormReduceTilingTest, materialized_scalar_output_is_supported)
{
    gert::StorageShape x = {{8, 16, 32}, {8, 16, 32}};
    gert::StorageShape materializedScalarY = {{1}, {1}};
    EXPECT_EQ(DoLpNormReduceTiling(x, materializedScalarY, ge::DT_FLOAT, ge::DT_FLOAT, 2, {}, false),
              ge::GRAPH_SUCCESS);
}

TEST_F(LpNormReduceTilingTest, negative_axis_normalized)
{
    gert::StorageShape x = {{8, 16, 32}, {8, 16, 32}};
    gert::StorageShape y = {{8, 16, 1}, {8, 16, 1}};
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, 2, {-1}, true), ge::GRAPH_SUCCESS);
}

TEST_F(LpNormReduceTilingTest, duplicated_axes_deduplicated)
{
    gert::StorageShape x = {{8, 16, 32}, {8, 16, 32}};
    gert::StorageShape y = {{8, 32}, {8, 32}};
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, 2, {1, 1, -2}, false), ge::GRAPH_SUCCESS);
}

TEST_F(LpNormReduceTilingTest, multi_non_contiguous_axes)
{
    gert::StorageShape x = {{4, 8, 16, 32}, {4, 8, 16, 32}};
    gert::StorageShape y = {{8, 32}, {8, 32}};
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, 2, {0, 2}, false), ge::GRAPH_SUCCESS);
}

TEST_F(LpNormReduceTilingTest, large_reduce_axis_triggers_group)
{
    gert::StorageShape x = {{2, 262144}, {2, 262144}};
    gert::StorageShape y = {{2}, {2}};
    uint32_t scheduleMode = 0U;
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, 2, {1}, false, nullptr, &scheduleMode),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(scheduleMode, 1U);
}

// 有限 p 的空归约域按单位元 0 填充；无穷范数的空归约域没有定义，必须拒绝。
TEST_F(LpNormReduceTilingTest, empty_reduce_axis)
{
    gert::StorageShape x = {{4, 0}, {4, 0}};
    gert::StorageShape y = {{4}, {4}};
    for (int64_t p :
         {static_cast<int64_t>(0), static_cast<int64_t>(1), static_cast<int64_t>(2), static_cast<int64_t>(4)}) {
        const auto status = DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, p, {1}, false);
        EXPECT_EQ(status, ge::GRAPH_SUCCESS) << "p=" << p;
    }
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, P_POS_INF, {1}, false), ge::GRAPH_FAILED);
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, P_NEG_INF, {1}, false), ge::GRAPH_FAILED);
}

// 非归约轴长度为 0：输出本身为空，outSize=0
TEST_F(LpNormReduceTilingTest, empty_non_reduce_axis)
{
    gert::StorageShape x = {{0, 4}, {0, 4}};
    gert::StorageShape y = {{0}, {0}};
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, 2, {1}, false), ge::GRAPH_SUCCESS);
}

// 多轴同时为 0
TEST_F(LpNormReduceTilingTest, all_axes_empty)
{
    gert::StorageShape x = {{0, 0}, {0, 0}};
    gert::StorageShape y = {{}, {1}};
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, 2, {}, false), ge::GRAPH_SUCCESS);
}

// 多个零轴分别落在归约轴和非归约轴，输出仍为空 Tensor。
TEST_F(LpNormReduceTilingTest, mixed_reduced_and_nonreduced_empty_axes)
{
    gert::StorageShape x = {{0, 0, 4}, {0, 0, 4}};
    gert::StorageShape y = {{0, 4}, {0, 4}};
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, 2, {1}, false), ge::GRAPH_SUCCESS);
}

// rank-8 的每个轴都单独置 0，验证轴位置不会改变有限空归约域语义。
TEST_F(LpNormReduceTilingTest, rank8_each_empty_axis_is_supported)
{
    for (int64_t axis = 0; axis < 8; ++axis) {
        std::vector<int64_t> inputDims(8, 2);
        inputDims[axis] = 0;
        std::vector<int64_t> outputDims(7, 2);
        gert::StorageShape x = MakeStorageShape(inputDims);
        gert::StorageShape y = MakeStorageShape(outputDims);
        const auto status = DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, 2, {axis}, false);
        EXPECT_EQ(status, ge::GRAPH_SUCCESS) << "axis=" << axis;
    }
}

// ±inf 仅在归约域为空时拒绝；若 0 只位于非归约轴，输出为空且应接受。
TEST_F(LpNormReduceTilingTest, infinite_p_with_nonreduced_empty_axis_is_supported)
{
    gert::StorageShape x = {{0, 4}, {0, 4}};
    gert::StorageShape y = {{0}, {0}};
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, P_POS_INF, {1}, false), ge::GRAPH_SUCCESS);
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, P_NEG_INF, {1}, false), ge::GRAPH_SUCCESS);
}

// 1D 空 Tensor
TEST_F(LpNormReduceTilingTest, rank1_empty)
{
    gert::StorageShape x = {{0}, {0}};
    gert::StorageShape y = {{}, {1}};
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, 1, {}, false), ge::GRAPH_SUCCESS);
}

// rank-0 标量输入：EnsureNotScalar 兜底成 1 维
TEST_F(LpNormReduceTilingTest, scalar_input)
{
    gert::StorageShape x = {{}, {}};
    gert::StorageShape scalarStorage = {{}, {}};
    gert::StorageShape materializedScalarStorage = {{}, {1}};
    EXPECT_EQ(DoLpNormReduceTiling(x, scalarStorage, ge::DT_FLOAT, ge::DT_FLOAT, 2, {}, false), ge::GRAPH_SUCCESS);
    EXPECT_EQ(DoLpNormReduceTiling(x, materializedScalarStorage, ge::DT_FLOAT, ge::DT_FLOAT, 2, {}, false),
              ge::GRAPH_SUCCESS);
}

TEST_F(LpNormReduceTilingTest, axes_out_of_range_rejected)
{
    gert::StorageShape x = {{8, 16}, {8, 16}};
    gert::StorageShape y = {{8}, {8}};
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, 2, {2}, false), ge::GRAPH_FAILED);
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, 2, {-3}, false), ge::GRAPH_FAILED);
}

TEST_F(LpNormReduceTilingTest, unsupported_dtype_rejected)
{
    gert::StorageShape x = {{8, 16}, {8, 16}};
    gert::StorageShape y = {{8}, {8}};
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_INT32, ge::DT_INT32, 2, {1}, false), ge::GRAPH_FAILED);
}

TEST_F(LpNormReduceTilingTest, mismatched_output_dtype_rejected)
{
    gert::StorageShape x = {{8, 16}, {8, 16}};
    gert::StorageShape y = {{8}, {8}};
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT16, ge::DT_FLOAT, 2, {1}, false), ge::GRAPH_FAILED);
}

TEST_F(LpNormReduceTilingTest, non_nd_input_and_output_formats_rejected)
{
    gert::StorageShape x = {{1, 2, 3, 4}, {1, 2, 3, 4}};
    gert::StorageShape y = {{1, 2, 3}, {1, 2, 3}};
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, 2, {3}, false, nullptr, nullptr, nullptr,
                                   ge::FORMAT_NCHW),
              ge::GRAPH_FAILED);
    EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, 2, {3}, false, nullptr, nullptr, nullptr,
                                   ge::FORMAT_ND, ge::FORMAT_NCHW),
              ge::GRAPH_FAILED);
}

TEST_F(LpNormReduceTilingTest, mismatched_output_shape_rejected)
{
    gert::StorageShape x = {{8, 16}, {8, 16}};
    gert::StorageShape wrongY = {{8, 1}, {8, 1}};
    EXPECT_EQ(DoLpNormReduceTiling(x, wrongY, ge::DT_FLOAT, ge::DT_FLOAT, 2, {1}, false), ge::GRAPH_FAILED);
}

TEST_F(LpNormReduceTilingTest, mismatched_output_logical_or_storage_shape_rejected)
{
    gert::StorageShape x = {{8, 16}, {8, 16}};
    gert::StorageShape wrongLogicalY = {{4, 2}, {8}};
    EXPECT_EQ(DoLpNormReduceTiling(x, wrongLogicalY, ge::DT_FLOAT, ge::DT_FLOAT, 2, {1}, false), ge::GRAPH_FAILED);

    gert::StorageShape wrongStorageRankY = {{8}, {1, 8}};
    EXPECT_EQ(DoLpNormReduceTiling(x, wrongStorageRankY, ge::DT_FLOAT, ge::DT_FLOAT, 2, {1}, false), ge::GRAPH_FAILED);

    gert::StorageShape wrongScalarElementCountY = {{2}, {2}};
    EXPECT_EQ(DoLpNormReduceTiling(x, wrongScalarElementCountY, ge::DT_FLOAT, ge::DT_FLOAT, 2, {}, false),
              ge::GRAPH_FAILED);
}

TEST_F(LpNormReduceTilingTest, invalid_concrete_shape_and_rank_rejected)
{
    gert::StorageShape rankNine = {{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    gert::StorageShape scalarY = {{}, {1}};
    EXPECT_EQ(DoLpNormReduceTiling(rankNine, scalarY, ge::DT_FLOAT, ge::DT_FLOAT, 2, {}, false), ge::GRAPH_FAILED);

    gert::StorageShape negative = {{2, -1}, {2, -1}};
    gert::StorageShape y = {{2}, {2}};
    EXPECT_EQ(DoLpNormReduceTiling(negative, y, ge::DT_FLOAT, ge::DT_FLOAT, 2, {1}, false), ge::GRAPH_FAILED);

    const int64_t huge = std::numeric_limits<int64_t>::max() / 2 + 1;
    gert::StorageShape overflow = {{huge, 3}, {huge, 3}};
    EXPECT_EQ(DoLpNormReduceTiling(overflow, y, ge::DT_FLOAT, ge::DT_FLOAT, 2, {1}, false), ge::GRAPH_FAILED);

    gert::StorageShape missingTensorStorage = {{128}, {}};
    EXPECT_EQ(DoLpNormReduceTiling(missingTensorStorage, scalarY, ge::DT_FLOAT, ge::DT_FLOAT, 2, {}, false),
              ge::GRAPH_FAILED);

    gert::StorageShape mismatchedInputDimensions = {{2, 3}, {6, 1}};
    gert::StorageShape reducedY = {{2}, {2}};
    EXPECT_EQ(DoLpNormReduceTiling(mismatchedInputDimensions, reducedY, ge::DT_FLOAT, ge::DT_FLOAT, 2, {1}, false),
              ge::GRAPH_FAILED);

    gert::StorageShape dynamicLogicalInput = {{2, -1}, {2, 3}};
    EXPECT_EQ(DoLpNormReduceTiling(dynamicLogicalInput, reducedY, ge::DT_FLOAT, ge::DT_FLOAT, 2, {1}, false),
              ge::GRAPH_FAILED);

    gert::StorageShape invalidScalarStorage = {{}, {2}};
    EXPECT_EQ(DoLpNormReduceTiling(invalidScalarStorage, scalarY, ge::DT_FLOAT, ge::DT_FLOAT, 2, {}, false),
              ge::GRAPH_FAILED);

    gert::StorageShape validMaterializedScalar = {{}, {1}};
    EXPECT_EQ(DoLpNormReduceTiling(validMaterializedScalar, scalarY, ge::DT_FLOAT, ge::DT_FLOAT, 2, {}, false),
              ge::GRAPH_SUCCESS);
}

// ReduceSch derives per-axis products even for empty tensors. Oversized
// nonzero dimensions are rejected consistently, regardless of the zero axis.
TEST_F(LpNormReduceTilingTest, empty_shape_validation_is_axis_order_independent)
{
    const int64_t huge = std::numeric_limits<int64_t>::max() / 2 + 1;
    gert::StorageShape zeroLast = {{huge, 2, 0}, {huge, 2, 0}};
    gert::StorageShape zeroFirst = {{0, huge, 2}, {0, huge, 2}};
    gert::StorageShape scalarY = {{}, {1}};

    EXPECT_EQ(DoLpNormReduceTiling(zeroLast, scalarY, ge::DT_FLOAT, ge::DT_FLOAT, 2, {}, false), ge::GRAPH_FAILED);
    EXPECT_EQ(DoLpNormReduceTiling(zeroFirst, scalarY, ge::DT_FLOAT, ge::DT_FLOAT, 2, {}, false), ge::GRAPH_FAILED);
}

// Host tiling does not allocate the tensor payload, so a nonempty metadata-only
// shape can prove that dimensions wider than 32 bits survive into tiling data.
TEST_F(LpNormReduceTilingTest, shape_dimensions_cross_32_bit_boundaries)
{
    constexpr int64_t beyondInt32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 2;
    constexpr int64_t beyondUint32 = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 2;
    gert::StorageShape y = {{1}, {1}};

    for (const int64_t largeDim : {beyondInt32, beyondUint32}) {
        gert::StorageShape x = {{1, largeDim}, {1, largeDim}};
        optiling::LpNormReduceTilingData tilingData;
        EXPECT_EQ(DoLpNormReduceTiling(x, y, ge::DT_FLOAT, ge::DT_FLOAT, 2, {1}, false, nullptr, nullptr, &tilingData),
                  ge::GRAPH_SUCCESS)
            << "largeDim=" << largeDim;
        EXPECT_EQ(tilingData.reduceTiling.shape[0], 1U) << "largeDim=" << largeDim;
        EXPECT_EQ(tilingData.reduceTiling.shape[1], static_cast<uint64_t>(largeDim)) << "largeDim=" << largeDim;
    }
}

TEST_F(LpNormReduceTilingTest, tiling_parse_fills_compile_info)
{
    std::string opType("LpNormReduce");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto tilingParseFunc = opImpl->tiling_parse;
    ASSERT_NE(tilingParseFunc, nullptr);

    string hardwareInfo = R"({"hardware_info": {"UB_SIZE": 253952, "CORE_NUM": 64}})";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(hardwareInfo.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platFormInfo;
    ASSERT_TRUE(platFormInfo.Init());

    Ops::Base::ReduceOpCompileInfo compileInfo;
    string compileInfoStr = R"({"device_id": null})";
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({compileInfoStr.data(), static_cast<void*>(&platFormInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    auto parseCtx = kernelHolder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parseCtx, nullptr);
    auto parsePlatformInfo = parseCtx->GetPlatformInfo();
    ASSERT_NE(parsePlatformInfo, nullptr);
    ASSERT_TRUE(parsePlatformInfo->Init());
    parsePlatformInfo->SetPlatformRes("SoCInfo", socInfos);
    parsePlatformInfo->SetPlatformRes("AICoreSpec", aicoreSpec);
    parsePlatformInfo->SetCoreNumByCoreType("AICore");
    parsePlatformInfo->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    EXPECT_GT(compileInfo.vectorCoreNum, 0UL);
    EXPECT_GT(compileInfo.ubSize, 0UL);
}

// 注册回调的空上下文保护属于框架防御分支，直接调用确认安全拒绝。
TEST_F(LpNormReduceTilingTest, registered_callbacks_reject_null_context)
{
    const auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("LpNormReduce");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
    EXPECT_EQ(opImpl->tiling(nullptr), ge::GRAPH_FAILED);
    EXPECT_EQ(opImpl->tiling_parse(nullptr), ge::GRAPH_FAILED);
}
