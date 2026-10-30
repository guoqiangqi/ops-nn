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
    // Literal expected data: blocks, total tasks, former cores, tasks per row, UB blocks, dense flag.
    std::vector<int64_t> expectedTaskData;
    float low = 0;
    float maximum = 0;
    ge::Format format = ge::FORMAT_ND;
    ge::Format yFormat = ge::FORMAT_ND;
    ge::Format scaleFormat = ge::FORMAT_ND;
};
class Nvfp4TilingBoundary : public testing::TestWithParam<Nvfp4TilingCase> {};
TEST_P(Nvfp4TilingBoundary, RegisteredHostContract)
{
    const auto& c = GetParam();
    gert::StorageShape x = {{c.rows, c.k}, {c.rows, c.k}};
    gert::StorageShape scale = {{c.rows, c.scalePairs, 2}, {c.rows, c.scalePairs, 2}};
    optiling::DynamicMxQuantCompileInfo compileInfo;
    gert::TilingContextPara para("DynamicMxQuant", {{x, ge::DT_BF16, c.format}},
                                 {{x, ge::DT_FLOAT4_E2M1, c.yFormat}, {scale, ge::DT_FLOAT8_E4M3FN, c.scaleFormat}},
                                 {{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                  {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_FLOAT4_E2M1)},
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
    EXPECT_EQ(info.tilingKey, 422);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(c.blockDim));
    ASSERT_EQ(info.tilingDataSize, sizeof(DynamicMxQuantNvfp4TilingData));
    DynamicMxQuantNvfp4TilingData data;
    std::memcpy(&data, info.tilingData.get(), sizeof(data));
    EXPECT_EQ(data.rows, c.rows);
    EXPECT_EQ(data.k, c.k);
    EXPECT_EQ(data.scaleStride, c.scalePairs * 2);
    EXPECT_EQ(data.tasksPerCore, c.tasksPerCore);
    ASSERT_EQ(c.expectedTaskData.size(), 6);
    EXPECT_EQ(data.blocks, c.expectedTaskData[0]);
    EXPECT_EQ(data.totalTasks, c.expectedTaskData[1]);
    EXPECT_EQ(data.formerCoreNum, c.expectedTaskData[2]);
    EXPECT_EQ(data.tasksPerRow, c.expectedTaskData[3]);
    EXPECT_EQ(data.ubBlockNum, c.expectedTaskData[4]);
    EXPECT_EQ(data.isDense, c.expectedTaskData[5]);
    EXPECT_EQ(data.totalTasks, data.tasksPerCore * c.blockDim + data.formerCoreNum);
    EXPECT_GE(data.formerCoreNum, 0);
    EXPECT_LT(data.formerCoreNum, c.blockDim);
    ASSERT_EQ(info.workspaceSizes.size(), 1);
    EXPECT_LE(data.ubBlockNum * 88 + 4096, 253952);
    EXPECT_EQ(data.ubBlockNum % 64, 0);
    EXPECT_EQ(data.roundMode, 4);
    EXPECT_FLOAT_EQ(data.maxLowBound, c.low);
}
INSTANTIATE_TEST_SUITE_P(
    Nvfp4Whitebox, Nvfp4TilingBoundary,
    testing::Values(
        Nvfp4TilingCase{"OneLongDenseRow", 1, 1048576, 32768, 64, 32, {65536, 2048, 0, 2048, 2816, 1}},
        Nvfp4TilingCase{"OneLongPaddedRow", 1, 1048578, 32769, 64, 32, {65537, 2049, 1, 2049, 2816, 0}},
        Nvfp4TilingCase{"OneRow", 1, 2, 1, 1, 1, {1, 1, 0, 1, 2816, 0}},
        Nvfp4TilingCase{"UnderCoreCountOddScale", 55, 240, 8, 55, 1, {15, 55, 0, 1, 2816, 0}},
        Nvfp4TilingCase{"ExactCoreAndTile", 64, 256, 8, 32, 1, {16, 32, 0, 1, 2816, 1}},
        Nvfp4TilingCase{"UnevenTaskSplit", 65, 258, 9, 64, 1, {17, 65, 1, 1, 2816, 0}},
        Nvfp4TilingCase{"ExactTwoRowsPerCore", 128, 272, 9, 64, 2, {17, 128, 0, 1, 2816, 0}},
        Nvfp4TilingCase{"ThirdRowAndEvenScale", 129, 274, 9, 64, 2, {18, 129, 1, 1, 2816, 0}},
        Nvfp4TilingCase{"RowSplitIntoTwoTasks", 6, 514, 17, 12, 1, {33, 12, 0, 2, 2816, 0}},
        Nvfp4TilingCase{"DenseUnevenTaskSplit", 65, 512, 16, 64, 1, {32, 65, 1, 1, 2816, 1}},
        Nvfp4TilingCase{"Block16RowsKeepSeparateTasks", 32, 16, 1, 32, 1, {1, 32, 0, 1, 2816, 0}},
        Nvfp4TilingCase{"DenseRowsMerged", 32, 32, 1, 2, 1, {2, 2, 0, 1, 2816, 1}},
        Nvfp4TilingCase{"ExactUbCapacity", 64, 45056, 1408, 64, 88, {2816, 5632, 0, 88, 2816, 1}},
        Nvfp4TilingCase{"AboveUbCapacity", 64, 45568, 1424, 64, 89, {2848, 5696, 0, 89, 2048, 1}},
        Nvfp4TilingCase{"ShortDenseStream", 64, 65536, 2048, 64, 128, {4096, 8192, 0, 128, 2048, 1}},
        Nvfp4TilingCase{"ShortStreamUpperBoundary", 64, 331776, 10368, 64, 648, {20736, 41472, 0, 648, 2048, 1}},
        Nvfp4TilingCase{"AboveShortStreamBoundary", 64, 332288, 10384, 64, 649, {20768, 41536, 0, 649, 2816, 1}},
        Nvfp4TilingCase{"PositiveLow", 2, 34, 2, 2, 1, {3, 2, 0, 1, 2816, 0}, 3.0F},
        Nvfp4TilingCase{"NegativeLow", 1, 16, 1, 0, 0, {}, -1},
        Nvfp4TilingCase{"NanLow", 1, 16, 1, 0, 0, {}, std::numeric_limits<float>::quiet_NaN()},
        Nvfp4TilingCase{"PositiveInfLow", 1, 16, 1, 0, 0, {}, std::numeric_limits<float>::infinity()},
        Nvfp4TilingCase{"NegativeInfLow", 1, 16, 1, 0, 0, {}, -std::numeric_limits<float>::infinity()},
        Nvfp4TilingCase{"NanMaximum", 1, 16, 1, 0, 0, {}, 0, std::numeric_limits<float>::quiet_NaN()},
        Nvfp4TilingCase{"InfMaximum", 1, 16, 1, 0, 0, {}, 0, std::numeric_limits<float>::infinity()},
        Nvfp4TilingCase{"NonNdInput", 1, 16, 1, 0, 0, {}, 0, 0, ge::FORMAT_NCHW},
        Nvfp4TilingCase{"NonNdOutputY", 1, 16, 1, 0, 0, {}, 0, 0, ge::FORMAT_ND, ge::FORMAT_NCHW},
        Nvfp4TilingCase{"NonNdOutputScale", 1, 16, 1, 0, 0, {}, 0, 0, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_NCHW}),
    [](const testing::TestParamInfo<Nvfp4TilingCase>& info) { return info.param.id; });

struct Nvfp4TilingContractCase {
    const char* id = "";
    std::vector<int64_t> xShape{2, 34};
    std::vector<int64_t> yShape{2, 34};
    std::vector<int64_t> scaleShape{2, 2, 2};
    ge::DataType inputType = ge::DT_BF16;
    ge::DataType outputType = ge::DT_FLOAT4_E2M1;
    ge::DataType scaleType = ge::DT_FLOAT8_E4M3FN;
    int64_t axis = -1;
    int64_t blockSize = 16;
    int64_t scaleAlg = 3;
    int64_t dstType = ge::DT_FLOAT4_E2M1;
    const char* roundMode = "rint";
    float maximum = 0;
    float low = 0;
    bool omitLow = false;
    uint64_t coreNum = 64;
    uint64_t ubSize = 253952;
    int originFormatIndex = -1;
    bool succeeds = false;
    // DECL indices encode NVFP4 rint/round/floor as 422/678/934.
    int64_t expectedKey = 422;
    int64_t expectedRoundMode = 4;
    int64_t expectedUbBlocks = 2816;
};

std::vector<Nvfp4TilingContractCase> Nvfp4TilingContractCases()
{
    std::vector<Nvfp4TilingContractCase> cases;
    auto add = [&](const char* id, auto configure) {
        Nvfp4TilingContractCase c;
        c.id = id;
        configure(c);
        cases.push_back(c);
    };
    add("Fp16Rint", [](auto& c) {
        c.inputType = ge::DT_FLOAT16;
        c.succeeds = true;
    });
    add("Bf16Round", [](auto& c) {
        c.roundMode = "round";
        c.succeeds = true;
        c.expectedKey = 678;
        c.expectedRoundMode = 0;
    });
    add("Fp16Floor", [](auto& c) {
        c.inputType = ge::DT_FLOAT16;
        c.roundMode = "floor";
        c.succeeds = true;
        c.expectedKey = 934;
        c.expectedRoundMode = 1;
    });
    add("PositiveTailAxis", [](auto& c) {
        c.axis = 1;
        c.succeeds = true;
    });
    add("NegativeZeroLow", [](auto& c) {
        c.low = -0.0F;
        c.succeeds = true;
    });
    add("LargestFiniteLow", [](auto& c) {
        c.low = std::numeric_limits<float>::max();
        c.succeeds = true;
    });
    add("SmallestPositiveLow", [](auto& c) {
        c.low = std::numeric_limits<float>::denorm_min();
        c.succeeds = true;
    });
    add("OmittedOptionalLow", [](auto& c) {
        c.omitLow = true;
        c.succeeds = true;
    });
    add("RankOne", [](auto& c) {
        c.xShape = {34};
        c.yShape = {34};
        c.scaleShape = {2, 2};
        c.axis = 0;
        c.succeeds = true;
    });
    add("RankSeven", [](auto& c) {
        c.xShape = {1, 1, 1, 1, 1, 2, 34};
        c.yShape = c.xShape;
        c.scaleShape = {1, 1, 1, 1, 1, 2, 2, 2};
        c.axis = 6;
        c.succeeds = true;
    });
    add("OneAvailableCore", [](auto& c) {
        c.coreNum = 1;
        c.succeeds = true;
    });
    add("MinimumAlignedUb", [](auto& c) {
        c.ubSize = 9728;
        c.succeeds = true;
        c.expectedUbBlocks = 64;
    });
    add("BelowMinimumAlignedUb", [](auto& c) { c.ubSize = 9727; });
    add("NoUb", [](auto& c) { c.ubSize = 0; });
    add("NoCores", [](auto& c) { c.coreNum = 0; });
    add("Fp32Input", [](auto& c) { c.inputType = ge::DT_FLOAT; });
    add("Int32Input", [](auto& c) { c.inputType = ge::DT_INT32; });
    add("E1m2Output", [](auto& c) {
        c.outputType = ge::DT_FLOAT4_E1M2;
        c.dstType = c.outputType;
    });
    add("E4m3Output", [](auto& c) {
        c.outputType = ge::DT_FLOAT8_E4M3FN;
        c.dstType = c.outputType;
    });
    add("E5m2Output", [](auto& c) {
        c.outputType = ge::DT_FLOAT8_E5M2;
        c.dstType = c.outputType;
    });
    add("UnsupportedOutput", [](auto& c) {
        c.outputType = ge::DT_INT8;
        c.dstType = c.outputType;
    });
    add("OldScaleDtype", [](auto& c) { c.scaleType = ge::DT_FLOAT8_E8M0; });
    add("WrongScaleDtype", [](auto& c) { c.scaleType = ge::DT_FLOAT16; });
    add("DstTypeMismatch", [](auto& c) { c.dstType = ge::DT_FLOAT4_E1M2; });
    add("BlockZero", [](auto& c) { c.blockSize = 0; });
    add("BlockNegative", [](auto& c) { c.blockSize = -16; });
    add("BlockEight", [](auto& c) { c.blockSize = 8; });
    add("BlockThirtyTwo", [](auto& c) { c.blockSize = 32; });
    add("BlockAboveLimit", [](auto& c) { c.blockSize = 1056; });
    // Use the legacy scale dtype/block size so these reach scale_alg validation.
    add("ScaleAlgNegative", [](auto& c) {
        c.scaleAlg = -1;
        c.scaleType = ge::DT_FLOAT8_E8M0;
        c.blockSize = 32;
    });
    add("ScaleAlgAboveLimit", [](auto& c) {
        c.scaleAlg = 4;
        c.scaleType = ge::DT_FLOAT8_E8M0;
        c.blockSize = 32;
    });
    add("LegacyWithNvfp4Scale", [](auto& c) {
        c.scaleAlg = 0;
        c.blockSize = 32;
    });
    add("LegacyWithNvfp4Block", [](auto& c) {
        c.scaleAlg = 0;
        c.scaleType = ge::DT_FLOAT8_E8M0;
    });
    add("MaximumSix", [](auto& c) { c.maximum = 6.0F; });
    add("MaximumTinyNonzero", [](auto& c) { c.maximum = std::numeric_limits<float>::denorm_min(); });
    add("MaximumNegative", [](auto& c) { c.maximum = -1.0F; });
    add("MaximumNegativeInf", [](auto& c) { c.maximum = -std::numeric_limits<float>::infinity(); });
    add("RoundCeil", [](auto& c) { c.roundMode = "ceil"; });
    add("RoundTrunc", [](auto& c) { c.roundMode = "trunc"; });
    add("RoundEmpty", [](auto& c) { c.roundMode = ""; });
    add("RoundUppercase", [](auto& c) { c.roundMode = "RINT"; });
    add("AxisHigh", [](auto& c) { c.axis = 2; });
    add("AxisLow", [](auto& c) { c.axis = -3; });
    add("NonTail", [](auto& c) { c.axis = 0; });
    add("NegativeNonTail", [](auto& c) { c.axis = -2; });
    add("OddTail", [](auto& c) {
        c.xShape = {2, 33};
        c.yShape = c.xShape;
    });
    add("RankZero", [](auto& c) {
        c.xShape = {};
        c.yShape = {};
        c.scaleShape = {2};
    });
    add("RankEight", [](auto& c) {
        c.xShape = {1, 1, 1, 1, 1, 1, 2, 34};
        c.yShape = c.xShape;
        c.scaleShape = {1, 1, 1, 1, 1, 1, 2, 2, 2};
    });
    add("WrongYShape", [](auto& c) { c.yShape = {2, 32}; });
    add("WrongScaleRank", [](auto& c) { c.scaleShape = {2, 4}; });
    add("WrongScalePrefix", [](auto& c) { c.scaleShape = {3, 2, 2}; });
    add("WrongScalePairCount", [](auto& c) { c.scaleShape = {2, 1, 2}; });
    add("WrongScalePack", [](auto& c) { c.scaleShape = {2, 2, 1}; });
    add("NonNdInputOrigin", [](auto& c) { c.originFormatIndex = 0; });
    add("NonNdYOrigin", [](auto& c) { c.originFormatIndex = 1; });
    add("NonNdScaleOrigin", [](auto& c) { c.originFormatIndex = 2; });
    return cases;
}

class Nvfp4TilingContract : public testing::TestWithParam<Nvfp4TilingContractCase> {};
TEST_P(Nvfp4TilingContract, ValidatesRegisteredContract)
{
    const auto& c = GetParam();
    SCOPED_TRACE(c.id);
    gert::StorageShape x, y, scale;
    for (auto dim : c.xShape) {
        x.MutableStorageShape().AppendDim(dim);
        x.MutableOriginShape().AppendDim(dim);
    }
    for (auto dim : c.yShape) {
        y.MutableStorageShape().AppendDim(dim);
        y.MutableOriginShape().AppendDim(dim);
    }
    for (auto dim : c.scaleShape) {
        scale.MutableStorageShape().AppendDim(dim);
        scale.MutableOriginShape().AppendDim(dim);
    }
    optiling::DynamicMxQuantCompileInfo compileInfo;
    gert::TilingContextPara para("DynamicMxQuant", {{x, c.inputType, ge::FORMAT_ND}},
                                 {{y, c.outputType, ge::FORMAT_ND}, {scale, c.scaleType, ge::FORMAT_ND}},
                                 {{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(c.axis)},
                                  {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>(c.roundMode)},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(c.dstType)},
                                  {"blocksize", Ops::NN::AnyValue::CreateFrom<int64_t>(c.blockSize)},
                                  {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(c.scaleAlg)},
                                  {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(c.maximum)}},
                                 &compileInfo, c.coreNum, c.ubSize);
    if (!c.omitLow) {
        para.attrs_.emplace_back("max_low_bound", Ops::NN::AnyValue::CreateFrom<float>(c.low));
    }
    if (c.originFormatIndex == 0) {
        para.inputTensorDesc_[0].originFormat_ = ge::FORMAT_NCHW;
    } else if (c.originFormatIndex > 0) {
        para.outputTensorDesc_[c.originFormatIndex - 1].originFormat_ = ge::FORMAT_NCHW;
    }
    if (!c.succeeds) {
        ExecuteTestCase(para, ge::GRAPH_FAILED);
        return;
    }
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, c.expectedKey);
    ASSERT_EQ(info.tilingDataSize, sizeof(DynamicMxQuantNvfp4TilingData));
    DynamicMxQuantNvfp4TilingData data;
    std::memcpy(&data, info.tilingData.get(), sizeof(data));
    EXPECT_EQ(data.k, 34);
    EXPECT_EQ(data.rows, c.xShape.size() == 1 ? 1 : 2);
    EXPECT_EQ(data.blocks, 3);
    EXPECT_EQ(data.scaleStride, 4);
    EXPECT_EQ(data.tasksPerRow, 1);
    EXPECT_EQ(data.roundMode, c.expectedRoundMode);
    EXPECT_EQ(data.ubBlockNum, c.expectedUbBlocks);
    // Exact equality matters for a finite lower bound, including subnormal FP32.
    EXPECT_EQ(data.maxLowBound, c.low);
    ASSERT_EQ(info.workspaceSizes.size(), 1);
}
INSTANTIATE_TEST_SUITE_P(Nvfp4Whitebox, Nvfp4TilingContract, testing::ValuesIn(Nvfp4TilingContractCases()),
                         [](const testing::TestParamInfo<Nvfp4TilingContractCase>& info) { return info.param.id; });

} // namespace
#endif
