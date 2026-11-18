/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cstring>
#include <vector>
#include "gtest/gtest.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "norm/group_norm_silu_quant/op_host/arch22/group_norm_silu_quant_tiling.h"

namespace {
struct SmallShapeCase {
    std::vector<int64_t> shape;
    int64_t groups;
    ge::DataType dtype;
};

class GroupNormSiluQuantSmallShapes : public testing::TestWithParam<SmallShapeCase> {};

TEST_P(GroupNormSiluQuantSmallShapes, TilingAcceptsDocumentedShapesAndSizesAllGroups)
{
    const auto testCase = GetParam();
    const int64_t batch = testCase.shape[0];
    const int64_t channels = testCase.shape[1];
    gert::StorageShape inputShape;
    for (auto dim : testCase.shape) {
        inputShape.MutableStorageShape().AppendDim(dim);
        inputShape.MutableOriginShape().AppendDim(dim);
    }
    const gert::StorageShape channelShape = {{channels}, {channels}};
    const gert::StorageShape scalarShape = {{1}, {1}};
    const gert::StorageShape statisticsShape = {{batch, testCase.groups}, {batch, testCase.groups}};
    optiling::GroupNormSiluQuantCompileInfo compileInfo;
    compileInfo.totalCoreNum = 48;
    compileInfo.ubSizePlatForm = 196608;
    const gert::TilingContextPara context(
        "GroupNormSiluQuant",
        {{inputShape, testCase.dtype, ge::FORMAT_ND},
         {channelShape, testCase.dtype, ge::FORMAT_ND},
         {channelShape, testCase.dtype, ge::FORMAT_ND},
         {scalarShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{inputShape, ge::DT_INT8, ge::FORMAT_ND},
         {statisticsShape, testCase.dtype, ge::FORMAT_ND},
         {statisticsShape, testCase.dtype, ge::FORMAT_ND}},
        {{"num_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(testCase.groups)},
         {"eps", Ops::NN::AnyValue::CreateFrom<float>(1e-5f)},
         {"activate_silu", Ops::NN::AnyValue::CreateFrom<bool>(true)}},
        &compileInfo, 48, 196608, 4096);
    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(context, result));
    EXPECT_EQ(result.tilingKey, 1031);
    EXPECT_EQ(result.blockNum, 1);
    // The first ten fields of the serialized tiling schema are int64_t values.
    std::array<int64_t, 10> fields;
    ASSERT_GE(result.tilingDataSize, sizeof(fields));
    std::memcpy(fields.data(), result.tilingData.get(), sizeof(fields));
    EXPECT_EQ(fields[0], testCase.groups); // numGroups
    EXPECT_EQ(fields[6], 1); // realCoreNum
    EXPECT_EQ(fields[7], batch * testCase.groups); // numPerCore: allocation includes the last core
    EXPECT_EQ(fields[8], batch * testCase.groups); // numLastCore
    const int64_t alignedChannels = (channels + 15) / 16 * 16;
    const int64_t alignedGroups = (batch * testCase.groups + 15) / 16 * 16;
    // Three FP32 scratch buffers, two double-buffered FP16 queues, channel buffers,
    // mean/rstd queues and FP32 buffers, plus one 32-byte reduction scratch block.
    const int64_t allocatedUb = fields[9] * 20 + alignedChannels * 16 + alignedGroups * 12 + 32;
    EXPECT_GT(fields[9], 0);
    EXPECT_LE(allocatedUb, compileInfo.ubSizePlatForm);
}

INSTANTIATE_TEST_SUITE_P(
    A2A3, GroupNormSiluQuantSmallShapes,
    testing::Values(
        SmallShapeCase{{28, 74}, 37, ge::DT_FLOAT16},
        SmallShapeCase{{28, 74}, 37, ge::DT_BF16},
        SmallShapeCase{{2, 8}, 8, ge::DT_FLOAT16},
        SmallShapeCase{{2, 8}, 8, ge::DT_BF16},
        SmallShapeCase{{2, 8, 3}, 1, ge::DT_FLOAT16},
        SmallShapeCase{{2, 8, 3}, 1, ge::DT_BF16},
        SmallShapeCase{{2, 8, 1, 15}, 1, ge::DT_FLOAT16},
        SmallShapeCase{{2, 8, 1, 15}, 1, ge::DT_BF16},
        SmallShapeCase{{1, 1344}, 1344, ge::DT_FLOAT16},
        SmallShapeCase{{1, 1344}, 1344, ge::DT_BF16},
        SmallShapeCase{{1, 2048, 15}, 32, ge::DT_FLOAT16},
        SmallShapeCase{{1, 2048, 15}, 32, ge::DT_BF16}));
} // namespace
