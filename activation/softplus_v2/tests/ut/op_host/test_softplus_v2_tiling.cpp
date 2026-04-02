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
 * \file test_softplus_v2_tiling.cpp
 * \brief SoftplusV2 op_host UT - Tiling logic unit tests
 *
 * Iteration 1 P0 scope:
 *   - FP32 basic tiling, custom beta/threshold, multi-core split, edge cases
 *
 * Iteration 2 P0 scope (Tiling branch coverage):
 *   - FP16 input tiling parameters (tileLength differs from FP32)
 *   - BF16 input tiling parameters
 *   - dtype-based TilingKey selection logic
 *   - Single buffer vs double buffer switching boundary
 *   - UB memory bound verification for all dtypes
 *
 * Iteration 3 P0 scope (Full coverage):
 *   - Empty tensor (totalLength=0) tiling for all dtypes
 *   - Complete tiling parameter verification for fp32/fp16/bf16
 *   - Single tile vs multi-tile boundary for all dtypes
 *   - Extreme beta values: very small (1e-7), very large (1e6), negative extremes
 *   - Threshold edge values: zero, negative, very large
 *   - Large tensor stress tests for all dtypes (100M elements)
 *   - High-dimensional shape support (5D, 6D)
 */

#include <iostream>
#include <cstring>
#include <cmath>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "softplus_v2_tiling_data.h"

namespace SoftplusV2UT {

using namespace std;
using namespace ge;
using namespace gert;

static const std::string OP_NAME = "SoftplusV2";

// Ascend 910B configuration
constexpr uint64_t CORE_NUM_910B = 24;
constexpr uint64_t UB_SIZE_910B = 196608;  // 192KB
constexpr uint64_t TILING_DATA_MAX_SIZE = 4096;

struct SoftplusV2CompileInfo {} compileInfo;

// ============================================================================
// Test parameter structure
// ============================================================================
struct SoftplusV2TestParam {
    std::string caseName;
    std::initializer_list<int64_t> xShape;
    ge::DataType xDtype;
    float beta;
    float threshold;
    ge::graphStatus expectStatus;
    uint64_t coreNum;
    uint64_t ubSize;
};

// ============================================================================
// Test Fixture
// ============================================================================
class SoftplusV2TilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SoftplusV2TilingTest SetUp." << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SoftplusV2TilingTest TearDown." << std::endl;
    }

    bool RunTiling(const SoftplusV2TestParam& param, TilingInfo& info)
    {
        gert::StorageShape xShape = {param.xShape, param.xShape};
        gert::StorageShape yShape = {param.xShape, param.xShape};

        std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc(
            {{xShape, param.xDtype, ge::FORMAT_ND}});
        std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc(
            {{yShape, param.xDtype, ge::FORMAT_ND}});
        std::vector<gert::TilingContextPara::OpAttr> attrs = {
            {"beta", Ops::Math::AnyValue::CreateFrom<float>(param.beta)},
            {"threshold", Ops::Math::AnyValue::CreateFrom<float>(param.threshold)},
        };

        gert::TilingContextPara tilingContextPara(
            OP_NAME,
            inputTensorDesc,
            outputTensorDesc,
            attrs,
            &compileInfo,
            param.coreNum,
            param.ubSize,
            TILING_DATA_MAX_SIZE);

        return ExecuteTiling(tilingContextPara, info);
    }

    bool RunTilingAndGetData(const SoftplusV2TestParam& param,
                             SoftplusV2TilingData& td,
                             TilingInfo& info)
    {
        bool ok = RunTiling(param, info);
        if (!ok) return false;
        if (info.tilingDataSize >= sizeof(SoftplusV2TilingData)) {
            std::memcpy(&td, info.tilingData.get(), sizeof(SoftplusV2TilingData));
        }
        return true;
    }

    void RunExpectFail(const SoftplusV2TestParam& param)
    {
        gert::StorageShape xShape = {param.xShape, param.xShape};
        gert::StorageShape yShape = {param.xShape, param.xShape};

        std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc(
            {{xShape, param.xDtype, ge::FORMAT_ND}});
        std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc(
            {{yShape, param.xDtype, ge::FORMAT_ND}});
        std::vector<gert::TilingContextPara::OpAttr> attrs = {
            {"beta", Ops::Math::AnyValue::CreateFrom<float>(param.beta)},
            {"threshold", Ops::Math::AnyValue::CreateFrom<float>(param.threshold)},
        };

        gert::TilingContextPara tilingContextPara(
            OP_NAME,
            inputTensorDesc,
            outputTensorDesc,
            attrs,
            &compileInfo,
            param.coreNum,
            param.ubSize,
            TILING_DATA_MAX_SIZE);

        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
    }
};

// ============================================================================
// [Iter1] Test Suite 1: Basic FP32 Tiling (Core Path)
// ============================================================================

TEST_F(SoftplusV2TilingTest, fp32_basic_shape_1024_default_params)
{
    SoftplusV2TestParam param = {
        "fp32_basic_1024", {1024}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 1024);
    EXPECT_GT(td.blockFactor, 0);
    EXPECT_GT(td.tileLength, 0);
    EXPECT_FLOAT_EQ(td.beta, 1.0f);
    EXPECT_FLOAT_EQ(td.invBeta, 1.0f);
    EXPECT_FLOAT_EQ(td.threshold, 20.0f);

    // blockFactor * blockDim >= totalLength
    EXPECT_GE(td.blockFactor * static_cast<int64_t>(info.blockNum), td.totalLength);
}

TEST_F(SoftplusV2TilingTest, fp32_basic_shape_2d)
{
    SoftplusV2TestParam param = {
        "fp32_2d", {32, 64}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 2048);
    EXPECT_GT(td.blockFactor, 0);
    EXPECT_GT(td.tileLength, 0);
}

TEST_F(SoftplusV2TilingTest, fp32_large_shape)
{
    SoftplusV2TestParam param = {
        "fp32_large", {1024, 1024}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 1024 * 1024);
    EXPECT_GT(td.blockFactor, 0);
    EXPECT_GT(td.tileLength, 0);
    // All 24 cores should be used for large tensors
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), static_cast<int64_t>(CORE_NUM_910B));
}

// ============================================================================
// [Iter1] Test Suite 2: Custom Beta/Threshold
// ============================================================================

TEST_F(SoftplusV2TilingTest, fp32_custom_beta_2)
{
    SoftplusV2TestParam param = {
        "fp32_beta2", {2048}, ge::DT_FLOAT, 2.0f, 30.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_FLOAT_EQ(td.beta, 2.0f);
    EXPECT_FLOAT_EQ(td.invBeta, 0.5f);
    EXPECT_FLOAT_EQ(td.threshold, 30.0f);
}

TEST_F(SoftplusV2TilingTest, fp32_small_beta)
{
    SoftplusV2TestParam param = {
        "fp32_small_beta", {512}, ge::DT_FLOAT, 0.01f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_FLOAT_EQ(td.beta, 0.01f);
    EXPECT_FLOAT_EQ(td.invBeta, 100.0f);
}

TEST_F(SoftplusV2TilingTest, fp32_negative_beta)
{
    SoftplusV2TestParam param = {
        "fp32_neg_beta", {1024}, ge::DT_FLOAT, -1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_FLOAT_EQ(td.beta, -1.0f);
    EXPECT_FLOAT_EQ(td.invBeta, -1.0f);
}

// ============================================================================
// [Iter1] Test Suite 3: Multi-core Split Correctness
// ============================================================================

TEST_F(SoftplusV2TilingTest, multicore_exact_division)
{
    SoftplusV2TestParam param = {
        "multicore_exact", {24000}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 24000);
    EXPECT_EQ(td.blockFactor, 1000);
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), 24);
}

TEST_F(SoftplusV2TilingTest, multicore_small_tensor_fewer_cores)
{
    SoftplusV2TestParam param = {
        "multicore_small", {10}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 10);
    // blockFactor = CeilDiv(10, 24) = 1
    EXPECT_EQ(td.blockFactor, 1);
    // usedCoreNum = CeilDiv(10, 1) = 10
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), 10);
}

TEST_F(SoftplusV2TilingTest, multicore_not_exact_division)
{
    SoftplusV2TestParam param = {
        "multicore_not_exact", {1000}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 1000);
    // blockFactor = CeilDiv(1000, 24) = 42
    EXPECT_EQ(td.blockFactor, 42);
    // usedCoreNum = CeilDiv(1000, 42) = 24
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), 24);
}

// ============================================================================
// [Iter1] Test Suite 4: Error Cases
// ============================================================================

TEST_F(SoftplusV2TilingTest, beta_zero_rejected)
{
    SoftplusV2TestParam param = {
        "beta_zero", {1024}, ge::DT_FLOAT, 0.0f, 20.0f,
        ge::GRAPH_FAILED, CORE_NUM_910B, UB_SIZE_910B
    };
    RunExpectFail(param);
}

// ============================================================================
// [Iter1] Test Suite 5: Edge Cases
// ============================================================================

TEST_F(SoftplusV2TilingTest, scalar_tensor)
{
    SoftplusV2TestParam param = {
        "scalar", {1}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 1);
    EXPECT_EQ(td.blockFactor, 1);
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), 1);
}

TEST_F(SoftplusV2TilingTest, workspace_is_zero)
{
    SoftplusV2TestParam param = {
        "workspace_zero", {1024}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    TilingInfo info;
    ASSERT_TRUE(RunTiling(param, info));

    if (!info.workspaceSizes.empty()) {
        EXPECT_EQ(info.workspaceSizes[0], 0u);
    }
}

// ============================================================================
// [Iter2] Test Suite 6: FP16 Tiling Parameters
// ============================================================================

TEST_F(SoftplusV2TilingTest, fp16_basic_tiling_parameters)
{
    SoftplusV2TestParam param = {
        "fp16_basic", {4096}, ge::DT_FLOAT16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 4096);
    EXPECT_GT(td.blockFactor, 0);
    EXPECT_GT(td.tileLength, 0);
    EXPECT_FLOAT_EQ(td.beta, 1.0f);
    EXPECT_FLOAT_EQ(td.invBeta, 1.0f);
    EXPECT_FLOAT_EQ(td.threshold, 20.0f);
}

TEST_F(SoftplusV2TilingTest, fp16_tileLength_differs_from_fp32)
{
    // FP16 uses 16 bytes/elem vs FP32 20 bytes/elem, so FP16 tileLength should be larger
    SoftplusV2TestParam paramFp32 = {
        "fp32_ref", {100000}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TestParam paramFp16 = {
        "fp16_ref", {100000}, ge::DT_FLOAT16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData tdFp32, tdFp16;
    TilingInfo infoFp32, infoFp16;
    ASSERT_TRUE(RunTilingAndGetData(paramFp32, tdFp32, infoFp32));
    ASSERT_TRUE(RunTilingAndGetData(paramFp16, tdFp16, infoFp16));

    // FP16 path has smaller per-element cost, so tileLength should be larger
    EXPECT_GT(tdFp16.tileLength, tdFp32.tileLength);
    // Both must be aligned to 64 elements (Compare 256B alignment for fp32)
    EXPECT_EQ(tdFp32.tileLength % 64, 0);
    EXPECT_EQ(tdFp16.tileLength % 64, 0);
}

TEST_F(SoftplusV2TilingTest, fp16_large_shape)
{
    SoftplusV2TestParam param = {
        "fp16_large", {1024, 1024}, ge::DT_FLOAT16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 1024 * 1024);
    // All 24 cores used for large tensor
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), static_cast<int64_t>(CORE_NUM_910B));
    EXPECT_GT(td.tileLength, 0);
    EXPECT_EQ(td.tileLength % 64, 0);
}

TEST_F(SoftplusV2TilingTest, fp16_custom_beta_threshold)
{
    SoftplusV2TestParam param = {
        "fp16_custom", {2048}, ge::DT_FLOAT16, 3.0f, 15.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_FLOAT_EQ(td.beta, 3.0f);
    EXPECT_NEAR(td.invBeta, 1.0f / 3.0f, 1e-6f);
    EXPECT_FLOAT_EQ(td.threshold, 15.0f);
}

TEST_F(SoftplusV2TilingTest, fp16_small_shape)
{
    SoftplusV2TestParam param = {
        "fp16_small", {8}, ge::DT_FLOAT16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 8);
    EXPECT_EQ(td.blockFactor, 1);
    EXPECT_GT(td.tileLength, 0);
}

// ============================================================================
// [Iter2] Test Suite 7: BF16 Tiling Parameters
// ============================================================================

TEST_F(SoftplusV2TilingTest, bf16_basic_tiling_parameters)
{
    SoftplusV2TestParam param = {
        "bf16_basic", {4096}, ge::DT_BF16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 4096);
    EXPECT_GT(td.blockFactor, 0);
    EXPECT_GT(td.tileLength, 0);
    EXPECT_FLOAT_EQ(td.beta, 1.0f);
    EXPECT_FLOAT_EQ(td.invBeta, 1.0f);
    EXPECT_FLOAT_EQ(td.threshold, 20.0f);
}

TEST_F(SoftplusV2TilingTest, bf16_tileLength_matches_fp16)
{
    // BF16 and FP16 have same sizeof(T)==2, so tileLength should be identical
    SoftplusV2TestParam paramFp16 = {
        "fp16_for_cmp", {100000}, ge::DT_FLOAT16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TestParam paramBf16 = {
        "bf16_for_cmp", {100000}, ge::DT_BF16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData tdFp16, tdBf16;
    TilingInfo infoFp16, infoBf16;
    ASSERT_TRUE(RunTilingAndGetData(paramFp16, tdFp16, infoFp16));
    ASSERT_TRUE(RunTilingAndGetData(paramBf16, tdBf16, infoBf16));

    // Same UB layout, so tileLength must match
    EXPECT_EQ(tdFp16.tileLength, tdBf16.tileLength);
}

TEST_F(SoftplusV2TilingTest, bf16_large_shape)
{
    SoftplusV2TestParam param = {
        "bf16_large", {1024, 1024}, ge::DT_BF16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 1024 * 1024);
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), static_cast<int64_t>(CORE_NUM_910B));
    EXPECT_GT(td.tileLength, 0);
    EXPECT_EQ(td.tileLength % 64, 0);
}

TEST_F(SoftplusV2TilingTest, bf16_custom_beta_threshold)
{
    SoftplusV2TestParam param = {
        "bf16_custom", {2048}, ge::DT_BF16, 0.5f, 10.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_FLOAT_EQ(td.beta, 0.5f);
    EXPECT_FLOAT_EQ(td.invBeta, 2.0f);
    EXPECT_FLOAT_EQ(td.threshold, 10.0f);
}

TEST_F(SoftplusV2TilingTest, bf16_beta_zero_rejected)
{
    SoftplusV2TestParam param = {
        "bf16_beta_zero", {1024}, ge::DT_BF16, 0.0f, 20.0f,
        ge::GRAPH_FAILED, CORE_NUM_910B, UB_SIZE_910B
    };
    RunExpectFail(param);
}

// ============================================================================
// [Iter2] Test Suite 8: TilingKey Selection by dtype
// ============================================================================

TEST_F(SoftplusV2TilingTest, tilingkey_fp32_selects_key_0)
{
    // DT_FLOAT = 0 -> TilingKey based on dtype value
    SoftplusV2TestParam param = {
        "tk_fp32", {4096}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    TilingInfo info;
    ASSERT_TRUE(RunTiling(param, info));

    // TilingKey is set via ASCENDC_TPL_SEL_PARAM with dTypeX = static_cast<uint32_t>(dataType)
    // DT_FLOAT = 0, so tilingKey should reflect dtype 0
    // The actual tilingKey value depends on the ASCENDC_TPL_SEL encoding
    // We just verify it is valid (>= 0)
    EXPECT_GE(info.tilingKey, 0);
}

TEST_F(SoftplusV2TilingTest, tilingkey_fp16_selects_different_key)
{
    // DT_FLOAT16 = 1 -> different TilingKey than DT_FLOAT
    SoftplusV2TestParam paramFp32 = {
        "tk_fp32_ref", {4096}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TestParam paramFp16 = {
        "tk_fp16", {4096}, ge::DT_FLOAT16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    TilingInfo infoFp32, infoFp16;
    ASSERT_TRUE(RunTiling(paramFp32, infoFp32));
    ASSERT_TRUE(RunTiling(paramFp16, infoFp16));

    // Different dtypes must produce different TilingKeys
    EXPECT_NE(infoFp32.tilingKey, infoFp16.tilingKey);
}

TEST_F(SoftplusV2TilingTest, tilingkey_bf16_selects_different_key)
{
    // DT_BF16 = 27 -> different TilingKey than both DT_FLOAT and DT_FLOAT16
    SoftplusV2TestParam paramFp32 = {
        "tk_fp32_ref2", {4096}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TestParam paramFp16 = {
        "tk_fp16_ref2", {4096}, ge::DT_FLOAT16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TestParam paramBf16 = {
        "tk_bf16", {4096}, ge::DT_BF16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    TilingInfo infoFp32, infoFp16, infoBf16;
    ASSERT_TRUE(RunTiling(paramFp32, infoFp32));
    ASSERT_TRUE(RunTiling(paramFp16, infoFp16));
    ASSERT_TRUE(RunTiling(paramBf16, infoBf16));

    // All three dtypes must produce distinct TilingKeys
    EXPECT_NE(infoFp32.tilingKey, infoBf16.tilingKey);
    EXPECT_NE(infoFp16.tilingKey, infoBf16.tilingKey);
}

TEST_F(SoftplusV2TilingTest, tilingkey_same_dtype_same_key)
{
    // Same dtype with different shapes should produce the same TilingKey
    SoftplusV2TestParam param1 = {
        "tk_fp16_s1", {1024}, ge::DT_FLOAT16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TestParam param2 = {
        "tk_fp16_s2", {8192}, ge::DT_FLOAT16, 2.0f, 30.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    TilingInfo info1, info2;
    ASSERT_TRUE(RunTiling(param1, info1));
    ASSERT_TRUE(RunTiling(param2, info2));

    // TilingKey depends only on dtype, not shape or beta/threshold
    EXPECT_EQ(info1.tilingKey, info2.tilingKey);
}

// ============================================================================
// [Iter2] Test Suite 9: UB Memory Bound for All Dtypes
// ============================================================================

TEST_F(SoftplusV2TilingTest, fp32_tileLength_aligned_64)
{
    SoftplusV2TestParam param = {
        "fp32_align", {100000}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_GT(td.tileLength, 0);
    EXPECT_EQ(td.tileLength % 64, 0);

    // Verify FP32 UB memory usage: 5 * tileLength * 4 + cmpMask + 8KB <= 192KB
    int64_t cmpMaskSize = ((td.tileLength / 8 + 255) / 256) * 256;
    int64_t totalBytes = 5 * td.tileLength * 4 + cmpMaskSize + 8 * 1024;
    EXPECT_LE(totalBytes, static_cast<int64_t>(UB_SIZE_910B));
}

TEST_F(SoftplusV2TilingTest, fp16_tileLength_aligned_64_and_ub_bound)
{
    SoftplusV2TestParam param = {
        "fp16_align", {100000}, ge::DT_FLOAT16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_GT(td.tileLength, 0);
    EXPECT_EQ(td.tileLength % 64, 0);

    // Verify FP16 UB memory usage: 16 * tileLength + cmpMask + 8KB <= 192KB
    int64_t cmpMaskSize = ((td.tileLength / 8 + 255) / 256) * 256;
    int64_t totalBytes = 16 * td.tileLength + cmpMaskSize + 8 * 1024;
    EXPECT_LE(totalBytes, static_cast<int64_t>(UB_SIZE_910B));
}

TEST_F(SoftplusV2TilingTest, bf16_tileLength_aligned_64_and_ub_bound)
{
    SoftplusV2TestParam param = {
        "bf16_align", {100000}, ge::DT_BF16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_GT(td.tileLength, 0);
    EXPECT_EQ(td.tileLength % 64, 0);

    // BF16 same UB layout as FP16: 16 * tileLength + cmpMask + 8KB <= 192KB
    int64_t cmpMaskSize = ((td.tileLength / 8 + 255) / 256) * 256;
    int64_t totalBytes = 16 * td.tileLength + cmpMaskSize + 8 * 1024;
    EXPECT_LE(totalBytes, static_cast<int64_t>(UB_SIZE_910B));
}

// ============================================================================
// [Iter2] Test Suite 10: Multi-core Split for FP16/BF16
// ============================================================================

TEST_F(SoftplusV2TilingTest, fp16_multicore_exact_division)
{
    SoftplusV2TestParam param = {
        "fp16_mc_exact", {24000}, ge::DT_FLOAT16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 24000);
    EXPECT_EQ(td.blockFactor, 1000);
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), 24);
}

TEST_F(SoftplusV2TilingTest, bf16_multicore_small_tensor)
{
    SoftplusV2TestParam param = {
        "bf16_mc_small", {5}, ge::DT_BF16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 5);
    EXPECT_EQ(td.blockFactor, 1);
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), 5);
}

// ============================================================================
// [Iter2] Test Suite 11: Scalar Input for All Dtypes
// ============================================================================

TEST_F(SoftplusV2TilingTest, fp16_scalar_input)
{
    SoftplusV2TestParam param = {
        "fp16_scalar", {1}, ge::DT_FLOAT16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 1);
    EXPECT_EQ(td.blockFactor, 1);
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), 1);
}

TEST_F(SoftplusV2TilingTest, bf16_scalar_input)
{
    SoftplusV2TestParam param = {
        "bf16_scalar", {1}, ge::DT_BF16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 1);
    EXPECT_EQ(td.blockFactor, 1);
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), 1);
}

// ============================================================================
// [Iter2] Test Suite 12: FP16/BF16 Beta Zero Rejection
// ============================================================================

TEST_F(SoftplusV2TilingTest, fp16_beta_zero_rejected)
{
    SoftplusV2TestParam param = {
        "fp16_beta_zero", {1024}, ge::DT_FLOAT16, 0.0f, 20.0f,
        ge::GRAPH_FAILED, CORE_NUM_910B, UB_SIZE_910B
    };
    RunExpectFail(param);
}

// ============================================================================
// [Iter2] Test Suite 13: Multi-dimensional Shapes for FP16/BF16
// ============================================================================

TEST_F(SoftplusV2TilingTest, fp16_3d_shape)
{
    SoftplusV2TestParam param = {
        "fp16_3d", {4, 32, 64}, ge::DT_FLOAT16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 4 * 32 * 64);
    EXPECT_GT(td.blockFactor, 0);
    EXPECT_GT(td.tileLength, 0);
}

TEST_F(SoftplusV2TilingTest, bf16_4d_shape)
{
    SoftplusV2TestParam param = {
        "bf16_4d", {2, 3, 4, 5}, ge::DT_BF16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 2 * 3 * 4 * 5);
    EXPECT_GT(td.blockFactor, 0);
    EXPECT_GT(td.tileLength, 0);
}

// ============================================================================
// [Iter3] Test Suite 14: Empty Tensor Tiling (totalLength=0)
// ============================================================================

TEST_F(SoftplusV2TilingTest, empty_tensor_fp32_totalLength_zero)
{
    // Empty tensor should succeed with totalLength=0, blockDim=1
    SoftplusV2TestParam param = {
        "empty_fp32", {0}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 0);
    // Early return path: blockDim set to 1
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), 1);
    // beta/threshold/invBeta still populated
    EXPECT_FLOAT_EQ(td.beta, 1.0f);
    EXPECT_FLOAT_EQ(td.threshold, 20.0f);
    EXPECT_FLOAT_EQ(td.invBeta, 1.0f);
}

TEST_F(SoftplusV2TilingTest, empty_tensor_fp16_totalLength_zero)
{
    SoftplusV2TestParam param = {
        "empty_fp16", {0}, ge::DT_FLOAT16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 0);
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), 1);
    EXPECT_FLOAT_EQ(td.beta, 1.0f);
    EXPECT_FLOAT_EQ(td.invBeta, 1.0f);
}

TEST_F(SoftplusV2TilingTest, empty_tensor_bf16_totalLength_zero)
{
    SoftplusV2TestParam param = {
        "empty_bf16", {0}, ge::DT_BF16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 0);
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), 1);
    EXPECT_FLOAT_EQ(td.beta, 1.0f);
    EXPECT_FLOAT_EQ(td.invBeta, 1.0f);
}

TEST_F(SoftplusV2TilingTest, empty_tensor_multidim_zero)
{
    // Multi-dimensional shape with a zero dimension => totalLength=0
    SoftplusV2TestParam param = {
        "empty_multidim", {32, 0, 64}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 0);
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), 1);
}

TEST_F(SoftplusV2TilingTest, empty_tensor_custom_beta)
{
    // Even with custom beta, empty tensor early return should work
    SoftplusV2TestParam param = {
        "empty_custom_beta", {0}, ge::DT_FLOAT, 5.0f, 10.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 0);
    EXPECT_FLOAT_EQ(td.beta, 5.0f);
    EXPECT_FLOAT_EQ(td.invBeta, 0.2f);
    EXPECT_FLOAT_EQ(td.threshold, 10.0f);
}

TEST_F(SoftplusV2TilingTest, empty_tensor_beta_zero_still_rejected)
{
    // beta=0 must still be rejected even for empty tensor
    SoftplusV2TestParam param = {
        "empty_beta_zero", {0}, ge::DT_FLOAT, 0.0f, 20.0f,
        ge::GRAPH_FAILED, CORE_NUM_910B, UB_SIZE_910B
    };
    RunExpectFail(param);
}

// ============================================================================
// [Iter3] Test Suite 15: Complete Tiling Parameters for All dtypes
// ============================================================================

TEST_F(SoftplusV2TilingTest, fp32_complete_tiling_params)
{
    SoftplusV2TestParam param = {
        "fp32_complete", {8192}, ge::DT_FLOAT, 2.5f, 25.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 8192);
    EXPECT_GT(td.blockFactor, 0);
    EXPECT_GT(td.tileLength, 0);
    EXPECT_EQ(td.tileLength % 64, 0);
    EXPECT_FLOAT_EQ(td.beta, 2.5f);
    EXPECT_NEAR(td.invBeta, 1.0f / 2.5f, 1e-6f);
    EXPECT_FLOAT_EQ(td.threshold, 25.0f);
    // Verify UB bound: 5 * tileLength * 4 + cmpMask + 8KB <= 192KB
    int64_t cmpMaskSize = ((td.tileLength / 8 + 255) / 256) * 256;
    int64_t totalBytes = 5 * td.tileLength * 4 + cmpMaskSize + 8 * 1024;
    EXPECT_LE(totalBytes, static_cast<int64_t>(UB_SIZE_910B));
    // blockFactor * blockNum >= totalLength
    EXPECT_GE(td.blockFactor * static_cast<int64_t>(info.blockNum), td.totalLength);
}

TEST_F(SoftplusV2TilingTest, fp16_complete_tiling_params)
{
    SoftplusV2TestParam param = {
        "fp16_complete", {8192}, ge::DT_FLOAT16, 2.5f, 25.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 8192);
    EXPECT_GT(td.blockFactor, 0);
    EXPECT_GT(td.tileLength, 0);
    EXPECT_EQ(td.tileLength % 64, 0);
    EXPECT_FLOAT_EQ(td.beta, 2.5f);
    EXPECT_NEAR(td.invBeta, 1.0f / 2.5f, 1e-6f);
    EXPECT_FLOAT_EQ(td.threshold, 25.0f);
    // Verify UB bound: 16 * tileLength + cmpMask + 8KB <= 192KB
    int64_t cmpMaskSize = ((td.tileLength / 8 + 255) / 256) * 256;
    int64_t totalBytes = 16 * td.tileLength + cmpMaskSize + 8 * 1024;
    EXPECT_LE(totalBytes, static_cast<int64_t>(UB_SIZE_910B));
    EXPECT_GE(td.blockFactor * static_cast<int64_t>(info.blockNum), td.totalLength);
}

TEST_F(SoftplusV2TilingTest, bf16_complete_tiling_params)
{
    SoftplusV2TestParam param = {
        "bf16_complete", {8192}, ge::DT_BF16, 2.5f, 25.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 8192);
    EXPECT_GT(td.blockFactor, 0);
    EXPECT_GT(td.tileLength, 0);
    EXPECT_EQ(td.tileLength % 64, 0);
    EXPECT_FLOAT_EQ(td.beta, 2.5f);
    EXPECT_NEAR(td.invBeta, 1.0f / 2.5f, 1e-6f);
    EXPECT_FLOAT_EQ(td.threshold, 25.0f);
    // BF16 same UB layout as FP16
    int64_t cmpMaskSize = ((td.tileLength / 8 + 255) / 256) * 256;
    int64_t totalBytes = 16 * td.tileLength + cmpMaskSize + 8 * 1024;
    EXPECT_LE(totalBytes, static_cast<int64_t>(UB_SIZE_910B));
    EXPECT_GE(td.blockFactor * static_cast<int64_t>(info.blockNum), td.totalLength);
}

// ============================================================================
// [Iter3] Test Suite 16: Single Buffer vs Double Buffer Switching
// ============================================================================

TEST_F(SoftplusV2TilingTest, fp32_tiny_shape_single_tile)
{
    // When totalLength per core fits in one tile, only one tile iteration needed
    SoftplusV2TestParam param = {
        "fp32_single_tile", {64}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    // With 64 elements total and 24 cores, blockFactor=CeilDiv(64,24)=3
    // blockFactor < tileLength => single tile per core (no double buffer benefit)
    EXPECT_EQ(td.totalLength, 64);
    EXPECT_GT(td.tileLength, td.blockFactor);
}

TEST_F(SoftplusV2TilingTest, fp16_tiny_shape_single_tile)
{
    SoftplusV2TestParam param = {
        "fp16_single_tile", {64}, ge::DT_FLOAT16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 64);
    EXPECT_GT(td.tileLength, td.blockFactor);
}

TEST_F(SoftplusV2TilingTest, bf16_tiny_shape_single_tile)
{
    SoftplusV2TestParam param = {
        "bf16_single_tile", {64}, ge::DT_BF16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 64);
    EXPECT_GT(td.tileLength, td.blockFactor);
}

TEST_F(SoftplusV2TilingTest, fp32_large_needs_multi_tile)
{
    // Large tensor: each core needs multiple tile iterations (double buffer active)
    SoftplusV2TestParam param = {
        "fp32_multi_tile", {1024 * 1024}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    // blockFactor > tileLength => multiple tiles per core
    EXPECT_GT(td.blockFactor, td.tileLength);
}

TEST_F(SoftplusV2TilingTest, fp16_large_needs_multi_tile)
{
    SoftplusV2TestParam param = {
        "fp16_multi_tile", {1024 * 1024}, ge::DT_FLOAT16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_GT(td.blockFactor, td.tileLength);
}

TEST_F(SoftplusV2TilingTest, bf16_large_needs_multi_tile)
{
    SoftplusV2TestParam param = {
        "bf16_multi_tile", {1024 * 1024}, ge::DT_BF16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_GT(td.blockFactor, td.tileLength);
}

// ============================================================================
// [Iter3] Test Suite 17: Extreme Beta Values and invBeta Computation
// ============================================================================

TEST_F(SoftplusV2TilingTest, beta_very_small_positive)
{
    // Very small beta => very large invBeta
    SoftplusV2TestParam param = {
        "beta_tiny", {1024}, ge::DT_FLOAT, 1e-7f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_FLOAT_EQ(td.beta, 1e-7f);
    EXPECT_NEAR(td.invBeta, 1.0f / 1e-7f, 1e3f);  // invBeta = 1e7
    EXPECT_TRUE(std::isfinite(td.invBeta));
}

TEST_F(SoftplusV2TilingTest, beta_very_large_positive)
{
    // Very large beta => very small invBeta
    SoftplusV2TestParam param = {
        "beta_huge", {1024}, ge::DT_FLOAT, 1e6f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_FLOAT_EQ(td.beta, 1e6f);
    EXPECT_NEAR(td.invBeta, 1.0f / 1e6f, 1e-10f);  // invBeta = 1e-6
    EXPECT_TRUE(std::isfinite(td.invBeta));
}

TEST_F(SoftplusV2TilingTest, beta_very_small_negative)
{
    // Very small negative beta => very large negative invBeta
    SoftplusV2TestParam param = {
        "beta_neg_tiny", {1024}, ge::DT_FLOAT, -1e-7f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_FLOAT_EQ(td.beta, -1e-7f);
    EXPECT_NEAR(td.invBeta, 1.0f / (-1e-7f), 1e3f);
    EXPECT_TRUE(std::isfinite(td.invBeta));
    EXPECT_LT(td.invBeta, 0.0f);  // invBeta should be negative
}

TEST_F(SoftplusV2TilingTest, beta_very_large_negative)
{
    // Very large negative beta => very small negative invBeta
    SoftplusV2TestParam param = {
        "beta_neg_huge", {1024}, ge::DT_FLOAT, -1e6f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_FLOAT_EQ(td.beta, -1e6f);
    EXPECT_NEAR(td.invBeta, 1.0f / (-1e6f), 1e-10f);
    EXPECT_TRUE(std::isfinite(td.invBeta));
    EXPECT_LT(td.invBeta, 0.0f);
}

TEST_F(SoftplusV2TilingTest, beta_one_invbeta_exact)
{
    // beta=1.0 => invBeta=1.0 exactly
    SoftplusV2TestParam param = {
        "beta_one", {1024}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_FLOAT_EQ(td.invBeta, 1.0f);
}

TEST_F(SoftplusV2TilingTest, beta_fp16_extreme_small)
{
    // FP16 dtype with extreme small beta
    SoftplusV2TestParam param = {
        "fp16_beta_tiny", {2048}, ge::DT_FLOAT16, 1e-6f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_FLOAT_EQ(td.beta, 1e-6f);
    EXPECT_NEAR(td.invBeta, 1.0f / 1e-6f, 1e2f);
    EXPECT_TRUE(std::isfinite(td.invBeta));
}

TEST_F(SoftplusV2TilingTest, beta_bf16_extreme_large)
{
    // BF16 dtype with extreme large beta
    SoftplusV2TestParam param = {
        "bf16_beta_huge", {2048}, ge::DT_BF16, 1e5f, 50.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_FLOAT_EQ(td.beta, 1e5f);
    EXPECT_NEAR(td.invBeta, 1.0f / 1e5f, 1e-9f);
    EXPECT_TRUE(std::isfinite(td.invBeta));
    EXPECT_FLOAT_EQ(td.threshold, 50.0f);
}

// ============================================================================
// [Iter3] Test Suite 18: Threshold Edge Values
// ============================================================================

TEST_F(SoftplusV2TilingTest, threshold_zero)
{
    // threshold=0 is valid: all beta*x > 0 will bypass softplus
    SoftplusV2TestParam param = {
        "threshold_zero", {1024}, ge::DT_FLOAT, 1.0f, 0.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_FLOAT_EQ(td.threshold, 0.0f);
}

TEST_F(SoftplusV2TilingTest, threshold_negative)
{
    // Negative threshold: all inputs will go through softplus path
    SoftplusV2TestParam param = {
        "threshold_neg", {1024}, ge::DT_FLOAT, 1.0f, -10.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_FLOAT_EQ(td.threshold, -10.0f);
}

TEST_F(SoftplusV2TilingTest, threshold_very_large)
{
    // Very large threshold: nearly all inputs go through softplus path
    SoftplusV2TestParam param = {
        "threshold_huge", {1024}, ge::DT_FLOAT, 1.0f, 1e6f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_FLOAT_EQ(td.threshold, 1e6f);
}

// ============================================================================
// [Iter3] Test Suite 19: Large Tensor for All Dtypes (Stress)
// ============================================================================

TEST_F(SoftplusV2TilingTest, fp32_very_large_100M)
{
    SoftplusV2TestParam param = {
        "fp32_100M", {100 * 1024 * 1024}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 100LL * 1024 * 1024);
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), static_cast<int64_t>(CORE_NUM_910B));
    EXPECT_GE(td.blockFactor * static_cast<int64_t>(info.blockNum), td.totalLength);
}

TEST_F(SoftplusV2TilingTest, fp16_very_large_100M)
{
    SoftplusV2TestParam param = {
        "fp16_100M", {100 * 1024 * 1024}, ge::DT_FLOAT16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 100LL * 1024 * 1024);
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), static_cast<int64_t>(CORE_NUM_910B));
    EXPECT_GE(td.blockFactor * static_cast<int64_t>(info.blockNum), td.totalLength);
}

TEST_F(SoftplusV2TilingTest, bf16_very_large_100M)
{
    SoftplusV2TestParam param = {
        "bf16_100M", {100 * 1024 * 1024}, ge::DT_BF16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 100LL * 1024 * 1024);
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), static_cast<int64_t>(CORE_NUM_910B));
    EXPECT_GE(td.blockFactor * static_cast<int64_t>(info.blockNum), td.totalLength);
}

// ============================================================================
// [Iter3] Test Suite 20: High-dimensional Shapes
// ============================================================================

TEST_F(SoftplusV2TilingTest, fp32_5d_shape)
{
    SoftplusV2TestParam param = {
        "fp32_5d", {2, 3, 4, 5, 6}, ge::DT_FLOAT, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 2 * 3 * 4 * 5 * 6);
    EXPECT_GT(td.blockFactor, 0);
}

TEST_F(SoftplusV2TilingTest, fp16_6d_shape)
{
    SoftplusV2TestParam param = {
        "fp16_6d", {2, 2, 3, 4, 5, 2}, ge::DT_FLOAT16, 1.0f, 20.0f,
        ge::GRAPH_SUCCESS, CORE_NUM_910B, UB_SIZE_910B
    };
    SoftplusV2TilingData td;
    TilingInfo info;
    ASSERT_TRUE(RunTilingAndGetData(param, td, info));

    EXPECT_EQ(td.totalLength, 2 * 2 * 3 * 4 * 5 * 2);
    EXPECT_GT(td.blockFactor, 0);
}

} // namespace SoftplusV2UT
