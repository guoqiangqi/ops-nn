// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#ifndef NVFP4_WHITEBOX_TILING_CASES_H
#define NVFP4_WHITEBOX_TILING_CASES_H
#include <cstring>
#include <limits>
#include "tiling_case_executor.h"
#include "../../../op_kernel/arch35/dynamic_mx_quant_tilingdata.h"

namespace {
// Literal contract expectations exercise the real registered tiling function;
// no reimplementation of tiling selection is used as an oracle.
struct Nvfp4TilingCase {
    const char* id;
    int64_t rows, k, scalePairs, blockDim, tasksPerCore;
    float low = 0;
    float maximum = 0;
    ge::Format format = ge::FORMAT_ND;
};
class Nvfp4TilingBoundary : public testing::TestWithParam<Nvfp4TilingCase> {};
TEST_P(Nvfp4TilingBoundary, RegisteredHostContract)
{
    const auto& c = GetParam();
    gert::StorageShape x = {{c.rows, c.k}, {c.rows, c.k}};
    gert::StorageShape scale = {{c.rows, c.scalePairs, 2}, {c.rows, c.scalePairs, 2}};
    optiling::DynamicMxQuantCompileInfo compileInfo;
    gert::TilingContextPara para("DynamicMxQuant",
        {{x, ge::DT_BF16, c.format}},
        {{x, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND}, {scale, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND}},
        {{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
         {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
         {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(40)},
         {"blocksize", Ops::NN::AnyValue::CreateFrom<int64_t>(16)},
         {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(3)},
         {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(c.maximum)},
         {"max_low_bound", Ops::NN::AnyValue::CreateFrom<float>(c.low)}},
         &compileInfo, 64, 253952);
    if (c.blockDim == 0) {
        ExecuteTestCase(para, ge::GRAPH_FAILED);
        return;
    }
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, 166);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(c.blockDim));
    ASSERT_EQ(info.tilingDataSize, sizeof(DynamicMxQuantNvfp4TilingData));
    DynamicMxQuantNvfp4TilingData data;
    std::memcpy(&data, info.tilingData.get(), sizeof(data));
    EXPECT_EQ(data.rows, c.rows);
    EXPECT_EQ(data.k, c.k);
    EXPECT_EQ(data.scaleStride, c.scalePairs * 2);
    EXPECT_EQ(data.tasksPerCore, c.tasksPerCore);
    EXPECT_LE(data.ubBlockNum * 72 + 4096, 253952);
    EXPECT_EQ(data.ubBlockNum % 64, 0);
    EXPECT_EQ(data.roundMode, 4);
    EXPECT_FLOAT_EQ(data.maxLowBound, c.low);
}
INSTANTIATE_TEST_SUITE_P(Nvfp4Whitebox, Nvfp4TilingBoundary, testing::Values(
    Nvfp4TilingCase{"OneLongDenseRow", 1, 1048576, 32768, 64, 32},
    Nvfp4TilingCase{"OneLongPaddedRow", 1, 1048578, 32769, 64, 32},
    Nvfp4TilingCase{"OneRow", 1, 2, 1, 1, 1},
    Nvfp4TilingCase{"UnderCoreCountOddScale", 55, 240, 8, 55, 1},
    Nvfp4TilingCase{"ExactCoreAndTile", 64, 256, 8, 32, 1},
    Nvfp4TilingCase{"UnevenTaskSplit", 65, 258, 9, 64, 1},
    Nvfp4TilingCase{"ExactTwoRowsPerCore", 128, 272, 9, 64, 2},
    Nvfp4TilingCase{"ThirdRowAndEvenScale", 129, 274, 9, 64, 2},
    Nvfp4TilingCase{"RowSplitIntoTwoTasks", 6, 514, 17, 12, 1},
    Nvfp4TilingCase{"NegativeLow", 1, 16, 1, 0, 0, -1},
    Nvfp4TilingCase{"NanLow", 1, 16, 1, 0, 0, std::numeric_limits<float>::quiet_NaN()},
    Nvfp4TilingCase{"PositiveInfLow", 1, 16, 1, 0, 0, std::numeric_limits<float>::infinity()},
    Nvfp4TilingCase{"NegativeInfLow", 1, 16, 1, 0, 0, -std::numeric_limits<float>::infinity()},
    Nvfp4TilingCase{"NanMaximum", 1, 16, 1, 0, 0, 0, std::numeric_limits<float>::quiet_NaN()},
    Nvfp4TilingCase{"InfMaximum", 1, 16, 1, 0, 0, 0, std::numeric_limits<float>::infinity()},
    Nvfp4TilingCase{"NonNdInput", 1, 16, 1, 0, 0, 0, 0, ge::FORMAT_NCHW}),
    [](const testing::TestParamInfo<Nvfp4TilingCase>& info) { return info.param.id; });
} // namespace
#endif
