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
 * \file test_in_training_update_grad_gamma_beta_tiling.cpp
 * \brief Ascend950 tiling UT for INTrainingUpdateGradGammaBeta.
 */

#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/in_training_update_grad_gamma_beta_tiling_arch35.h"
#include "../../../../op_kernel/arch35/in_training_update_grad_gamma_beta_tiling_data.h"

namespace {
constexpr const char* OP_TYPE = "INTrainingUpdateGradGammaBeta";
constexpr uint64_t EXPECTED_TILING_KEY = 0;
constexpr uint64_t TEST_AIV_CORE_NUM = 64;
constexpr uint64_t TEST_UB_SIZE_BYTES = 253952;
constexpr uint64_t TEST_VECTOR_LENGTH_BYTES = 256;
constexpr uint64_t TEST_UB_BLOCK_SIZE_BYTES = 32;
constexpr uint64_t TEST_SYSTEM_WORKSPACE_BYTES = 4096;
constexpr uint32_t EXPECTED_FP32_BLOCK_ELEMENTS = 8;
constexpr uint32_t EXPECTED_MAX_TILE_ELEMENTS = 12432;

gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (const int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

ge::graphStatus RunTiling(const std::vector<int64_t>& resGammaDims, const std::vector<int64_t>& resBetaDims,
                          const std::vector<int64_t>& pdGammaDims, const std::vector<int64_t>& pdBetaDims,
                          uint64_t& tilingKey, INTrainingUpdateGradGammaBetaTilingData* tilingData = nullptr,
                          ge::DataType inputType = ge::DT_FLOAT, ge::DataType outputType = ge::DT_FLOAT,
                          ge::Format resGammaFormat = ge::FORMAT_NDC1HWC0,
                          ge::Format resBetaFormat = ge::FORMAT_NDC1HWC0,
                          ge::Format pdGammaFormat = ge::FORMAT_NDC1HWC0, ge::Format pdBetaFormat = ge::FORMAT_NDC1HWC0)
{
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE);
    if (opImpl == nullptr || opImpl->tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    optiling::INTrainingUpdateGradGammaBetaCompileInfo compileInfo;
    compileInfo.coreNum = TEST_AIV_CORE_NUM;
    compileInfo.ubSize = TEST_UB_SIZE_BYTES;
    compileInfo.vectorLength = TEST_VECTOR_LENGTH_BYTES;
    compileInfo.ubBlockSize = TEST_UB_BLOCK_SIZE_BYTES;
    compileInfo.systemWorkspaceSize = TEST_SYSTEM_WORKSPACE_BYTES;

    fe::PlatFormInfos platformInfo;
    if (!platformInfo.Init()) {
        return ge::GRAPH_FAILED;
    }

    gert::StorageShape resGamma = MakeShape(resGammaDims);
    gert::StorageShape resBeta = MakeShape(resBetaDims);
    gert::StorageShape pdGamma = MakeShape(pdGammaDims);
    gert::StorageShape pdBeta = MakeShape(pdBetaDims);
    auto rawTilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    if (rawTilingData == nullptr || workspaceHolder == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* workspaceSizes = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto contextHolder = gert::TilingContextFaker()
                             .SetOpType(OP_TYPE)
                             .NodeIoNum(2, 2)
                             .IrInstanceNum({1, 1})
                             .InputShapes({&resGamma, &resBeta})
                             .OutputShapes({&pdGamma, &pdBeta})
                             .CompileInfo(&compileInfo)
                             .PlatformInfo(&platformInfo)
                             .NodeInputTd(0, inputType, resGammaFormat, resGammaFormat)
                             .NodeInputTd(1, inputType, resBetaFormat, resBetaFormat)
                             .NodeOutputTd(0, outputType, pdGammaFormat, pdGammaFormat)
                             .NodeOutputTd(1, outputType, pdBetaFormat, pdBetaFormat)
                             .TilingData(rawTilingData.get())
                             .Workspace(workspaceSizes)
                             .Build();
    auto* context = contextHolder.GetContext<gert::TilingContext>();
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const ge::graphStatus status = opImpl->tiling(context);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    tilingKey = context->GetTilingKey();
    if (tilingData != nullptr) {
        const auto* data = context->GetRawTilingData();
        if (data == nullptr || data->GetDataSize() != sizeof(*tilingData)) {
            return ge::GRAPH_FAILED;
        }
        std::memcpy(tilingData, data->GetData(), sizeof(*tilingData));
    }
    return ge::GRAPH_SUCCESS;
}

class INTrainingUpdateGradGammaBetaTilingTest : public testing::Test {};

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, tiling_and_parse_are_registered)
{
    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE);
    ASSERT_NE(opImpl, nullptr);
    EXPECT_NE(opImpl->tiling, nullptr);
    EXPECT_NE(opImpl->tiling_parse, nullptr);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, parse_reads_ascend950_platform_resources)
{
    const std::string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64}}
    )";
    std::map<std::string, std::string> socInfos = {{"Short_SoC_version", "Ascend950"}};
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    optiling::INTrainingUpdateGradGammaBetaCompileInfo compileInfo;
    auto parseHolder = gert::KernelRunContextFaker()
                           .KernelIONum(1, 1)
                           .Inputs({const_cast<char*>(compileInfoString.c_str()), &platformInfo})
                           .Outputs({&compileInfo})
                           .Build();
    auto* parseContext = parseHolder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parseContext, nullptr);
    ASSERT_TRUE(parseContext->GetPlatformInfo()->Init());
    parseContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
    ASSERT_EQ(opImpl->tiling_parse(parseContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(compileInfo.coreNum, TEST_AIV_CORE_NUM);
    EXPECT_EQ(compileInfo.ubSize, TEST_UB_SIZE_BYTES);
    EXPECT_EQ(compileInfo.vectorLength, TEST_VECTOR_LENGTH_BYTES);
    EXPECT_EQ(compileInfo.ubBlockSize, TEST_UB_BLOCK_SIZE_BYTES);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, tiling_callbacks_reject_null_context)
{
    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
    EXPECT_EQ(opImpl->tiling(nullptr), ge::GRAPH_FAILED);
    EXPECT_EQ(opImpl->tiling_parse(nullptr), ge::GRAPH_FAILED);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, typical_shape_uses_deterministic_key)
{
    uint64_t key = 0;
    INTrainingUpdateGradGammaBetaTilingData data{};
    ASSERT_EQ(RunTiling({4, 1, 2, 1, 1, 16}, {4, 1, 2, 1, 1, 16}, {1, 1, 2, 1, 1, 16}, {1, 1, 2, 1, 1, 16}, key, &data),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, EXPECTED_TILING_KEY);
    EXPECT_EQ(data.reduceCount, 4U);
    EXPECT_EQ(data.outputElements, 32U);
    EXPECT_GT(data.baseBlocksPerCore, 0U);
    EXPECT_GT(data.tileElements, 0U);
    EXPECT_GT(data.reduceRowsPerTile, 0U);
    EXPECT_EQ(data.blockElements, EXPECTED_FP32_BLOCK_ELEMENTS);
    EXPECT_GT(data.usedCoreNum, 0U);
    EXPECT_LE(data.usedCoreNum, TEST_AIV_CORE_NUM);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, public_nchw_shape_is_supported)
{
    uint64_t key = 1;
    INTrainingUpdateGradGammaBetaTilingData data{};
    ASSERT_EQ(RunTiling({17, 3, 5, 7}, {17, 3, 5, 7}, {1, 3, 5, 7}, {1, 3, 5, 7}, key, &data, ge::DT_FLOAT,
                        ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, EXPECTED_TILING_KEY);
    EXPECT_EQ(data.reduceCount, 17U);
    EXPECT_EQ(data.outputElements, 105U);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, public_nhwc_shape_is_supported)
{
    uint64_t key = 1;
    ASSERT_EQ(RunTiling({9, 5, 7, 3}, {9, 5, 7, 3}, {1, 5, 7, 3}, {1, 5, 7, 3}, key, nullptr, ge::DT_FLOAT,
                        ge::DT_FLOAT, ge::FORMAT_NHWC, ge::FORMAT_NHWC, ge::FORMAT_NHWC, ge::FORMAT_NHWC),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, EXPECTED_TILING_KEY);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, large_output_is_tiled_successfully)
{
    uint64_t key = 0;
    INTrainingUpdateGradGammaBetaTilingData data{};
    ASSERT_EQ(RunTiling({3, 8, 8, 8, 8, 16}, {3, 8, 8, 8, 8, 16}, {1, 8, 8, 8, 8, 16}, {1, 8, 8, 8, 8, 16}, key, &data),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, EXPECTED_TILING_KEY);
    EXPECT_GT(data.outputElements, data.tileElements);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, per_core_work_runs_multiple_tiles_and_a_tail)
{
    constexpr int64_t outputElements = static_cast<int64_t>(
        TEST_AIV_CORE_NUM * (2U * EXPECTED_MAX_TILE_ELEMENTS + EXPECTED_FP32_BLOCK_ELEMENTS));
    uint64_t key = 0;
    INTrainingUpdateGradGammaBetaTilingData data{};
    ASSERT_EQ(RunTiling({2, 1, 1, outputElements}, {2, 1, 1, outputElements}, {1, 1, 1, outputElements},
                        {1, 1, 1, outputElements}, key, &data, ge::DT_FLOAT, ge::DT_FLOAT, ge::FORMAT_NCHW,
                        ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(data.usedCoreNum, TEST_AIV_CORE_NUM);
    EXPECT_EQ(data.tileElements, EXPECTED_MAX_TILE_ELEMENTS);
    EXPECT_EQ(data.baseBlocksPerCore * data.blockElements,
              2U * EXPECTED_MAX_TILE_ELEMENTS + EXPECTED_FP32_BLOCK_ELEMENTS);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, data_copy_row_count_boundary_is_capped)
{
    uint64_t key = 0;
    INTrainingUpdateGradGammaBetaTilingData data{};
    ASSERT_EQ(RunTiling({4096, 1, 1, 1}, {4096, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, key, &data, ge::DT_FLOAT,
                        ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(data.reduceRowsPerTile, 4095U);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, oversized_source_stride_falls_back_to_single_row_copy)
{
    constexpr int64_t outputElementsBeyondStrideLimit = 1LL << 38;
    uint64_t key = 0;
    INTrainingUpdateGradGammaBetaTilingData data{};
    ASSERT_EQ(
        RunTiling({2, 1, 1, outputElementsBeyondStrideLimit}, {2, 1, 1, outputElementsBeyondStrideLimit},
                  {1, 1, 1, outputElementsBeyondStrideLimit}, {1, 1, 1, outputElementsBeyondStrideLimit}, key, &data,
                  ge::DT_FLOAT, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW),
        ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, EXPECTED_TILING_KEY);
    EXPECT_EQ(data.reduceRowsPerTile, 1U);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, core_ownership_is_ub_block_aligned)
{
    uint64_t key = 0;
    INTrainingUpdateGradGammaBetaTilingData data{};
    ASSERT_EQ(
        RunTiling({1024, 1, 1, 1, 1, 16}, {1024, 1, 1, 1, 1, 16}, {1, 1, 1, 1, 1, 16}, {1, 1, 1, 1, 1, 16}, key, &data),
        ge::GRAPH_SUCCESS);
    EXPECT_EQ(data.baseBlocksPerCore, 1U);
    EXPECT_EQ(data.extraBlockCoreCount, 0U);
    EXPECT_EQ(data.blockElements, EXPECTED_FP32_BLOCK_ELEMENTS);
    EXPECT_EQ(data.tileElements, EXPECTED_FP32_BLOCK_ELEMENTS);
    EXPECT_EQ(data.reduceRowsPerTile, 1024U);
    EXPECT_EQ(data.usedCoreNum, 2U);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, quotient_remainder_split_uses_all_available_cores)
{
    uint64_t key = 0;
    INTrainingUpdateGradGammaBetaTilingData data{};
    ASSERT_EQ(RunTiling({257, 1, 1, 520}, {257, 1, 1, 520}, {1, 1, 1, 520}, {1, 1, 1, 520}, key, &data, ge::DT_FLOAT,
                        ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(data.baseBlocksPerCore, 1U);
    EXPECT_EQ(data.extraBlockCoreCount, 1U);
    EXPECT_EQ(data.usedCoreNum, TEST_AIV_CORE_NUM);
    EXPECT_EQ(data.tileElements, 2U * EXPECTED_FP32_BLOCK_ELEMENTS);
    EXPECT_EQ(data.reduceRowsPerTile, 257U);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, reject_mismatched_input_shapes)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({4, 1, 2, 1, 1, 16}, {3, 1, 2, 1, 1, 16}, {1, 1, 2, 1, 1, 16}, {1, 1, 2, 1, 1, 16}, key),
              ge::GRAPH_FAILED);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, reject_wrong_output_shape)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({4, 1, 2, 1, 1, 16}, {4, 1, 2, 1, 1, 16}, {4, 1, 2, 1, 1, 16}, {1, 1, 2, 1, 1, 16}, key),
              ge::GRAPH_FAILED);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, reject_rank_mismatched_with_ndc1hwc0)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({4, 2, 1, 1, 16}, {4, 2, 1, 1, 16}, {1, 2, 1, 1, 16}, {1, 2, 1, 1, 16}, key), ge::GRAPH_FAILED);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, reject_internal_empty_tensor_each_axis)
{
    const std::vector<std::vector<int64_t>> emptyShapes = {
        {0, 2, 3, 4, 5, 16}, {2, 0, 3, 4, 5, 16}, {2, 2, 0, 4, 5, 16}, {2, 2, 3, 0, 5, 16},
        {2, 2, 3, 4, 0, 16}, {2, 2, 3, 4, 5, 0},  {0, 2, 0, 4, 5, 16},
    };
    for (const auto& inputShape : emptyShapes) {
        SCOPED_TRACE(testing::Message() << "input shape: " << testing::PrintToString(inputShape));
        std::vector<int64_t> outputShape = inputShape;
        outputShape[0] = 1;
        uint64_t key = 0;
        EXPECT_EQ(RunTiling(inputShape, inputShape, outputShape, outputShape, key), ge::GRAPH_FAILED);
    }
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, reject_public_empty_tensor_each_axis)
{
    const std::vector<std::vector<int64_t>> emptyShapes = {
        {0, 2, 3, 4}, {2, 0, 3, 4}, {2, 3, 0, 4}, {2, 3, 4, 0}, {0, 2, 0, 4},
    };
    const std::vector<ge::Format> publicFormats = {ge::FORMAT_NCHW, ge::FORMAT_NHWC};
    for (const ge::Format format : publicFormats) {
        for (const auto& inputShape : emptyShapes) {
            SCOPED_TRACE(testing::Message()
                         << "format: " << format << ", input shape: " << testing::PrintToString(inputShape));
            std::vector<int64_t> outputShape = inputShape;
            outputShape[0] = 1;
            uint64_t key = 0;
            EXPECT_EQ(RunTiling(inputShape, inputShape, outputShape, outputShape, key, nullptr, ge::DT_FLOAT,
                                ge::DT_FLOAT, format, format, format, format),
                      ge::GRAPH_FAILED);
        }
    }
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, reject_rank_one_empty_tensor)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({0}, {0}, {1}, {1}, key, nullptr, ge::DT_FLOAT, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW,
                        ge::FORMAT_NCHW, ge::FORMAT_NCHW),
              ge::GRAPH_FAILED);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, reject_non_float_dtype)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({4, 1, 2, 1, 1, 16}, {4, 1, 2, 1, 1, 16}, {1, 1, 2, 1, 1, 16}, {1, 1, 2, 1, 1, 16}, key,
                        nullptr, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, reject_non_float_output_dtype)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({4, 1, 2, 1, 1, 16}, {4, 1, 2, 1, 1, 16}, {1, 1, 2, 1, 1, 16}, {1, 1, 2, 1, 1, 16}, key,
                        nullptr, ge::DT_FLOAT, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, reject_unsupported_format)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({4, 1, 2, 1, 1, 16}, {4, 1, 2, 1, 1, 16}, {1, 1, 2, 1, 1, 16}, {1, 1, 2, 1, 1, 16}, key,
                        nullptr, ge::DT_FLOAT, ge::DT_FLOAT, ge::FORMAT_ND),
              ge::GRAPH_FAILED);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, reject_mixed_tensor_formats)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({4, 2, 3, 5}, {4, 2, 3, 5}, {1, 2, 3, 5}, {1, 2, 3, 5}, key, nullptr, ge::DT_FLOAT,
                        ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_NCHW, ge::FORMAT_NCHW),
              ge::GRAPH_FAILED);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, reject_output_element_count_overflow)
{
    const int64_t maxDimension = std::numeric_limits<int64_t>::max();
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({1, maxDimension, 3, 1, 1, 1}, {1, maxDimension, 3, 1, 1, 1}, {1, maxDimension, 3, 1, 1, 1},
                        {1, maxDimension, 3, 1, 1, 1}, key),
              ge::GRAPH_FAILED);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, reject_input_element_count_beyond_int64)
{
    const int64_t maxDimension = std::numeric_limits<int64_t>::max();
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({3, maxDimension, 1, 1, 1, 1}, {3, maxDimension, 1, 1, 1, 1}, {1, maxDimension, 1, 1, 1, 1},
                        {1, maxDimension, 1, 1, 1, 1}, key),
              ge::GRAPH_FAILED);
}

TEST_F(INTrainingUpdateGradGammaBetaTilingTest, reject_byte_count_beyond_int64)
{
    constexpr int64_t tooManyFp32Elements = std::numeric_limits<int64_t>::max() / sizeof(float) + 1;
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({1, tooManyFp32Elements, 1, 1, 1, 1}, {1, tooManyFp32Elements, 1, 1, 1, 1},
                        {1, tooManyFp32Elements, 1, 1, 1, 1}, {1, tooManyFp32Elements, 1, 1, 1, 1}, key),
              ge::GRAPH_FAILED);
}
} // namespace
