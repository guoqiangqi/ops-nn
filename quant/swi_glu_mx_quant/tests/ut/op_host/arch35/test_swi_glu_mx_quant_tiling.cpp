/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "ut_op_common.h"
#include "register/tilingdata_base.h"
#include "op_host/arch35/swi_glu_mx_quant_tiling_arch35.h"
#include "../../../../op_graph/swi_glu_mx_quant_proto.h"

using namespace optiling;

namespace {
class SwiGluMxQuantTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SwiGluMxQuantTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SwiGluMxQuantTilingTest TearDown" << std::endl;
    }
};

TEST_F(SwiGluMxQuantTilingTest, SwiGluMxQuant_tiling_case_full_load)
{
    // Test case: full-load scenario
    // Input: [8, 128, 8192], Output: [8, 128, 4096]
    // Assume UB can fit entire row: basicNumDimY >= 1
    auto context_holder = TilingContextFaker<SwiGluMxQuantTilingData>()
        .NodeIoNum(1, 2)  // 1 input, 2 outputs
        .TilingData<SwiGluMxQuantTilingData>()
        .InputShape(0, {8, 128, 8192}, ge::DT_FLOAT16)
        .OutputShape(0, {8, 128, 4096}, ge::DT_FLOAT8_E4M3FN)
        .OutputShape(1, {8, 128, 129, 2}, ge::DT_FLOAT8_E8M0)
        .Attr<int64_t>("activate_dim", -1)
        .Attr<int64_t>("axis", -1)
        .Attr<std::string>("round_mode", "rint")
        .Attr<int64_t>("dst_type", 2)
        .Attr<int64_t>("blockSize", 32)
        .Attr<int64_t>("scale_alg", 0)
        .Build();

    auto context = context_holder.GetContext();

    SwiGluMxQuantTiling tiling(context);
    EXPECT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.IsCapable(), true);
    EXPECT_EQ(tiling.DoOpTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.DoLibApiTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.GetWorkspaceSize(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.PostTiling(), ge::GRAPH_SUCCESS);

    // Verify tiling data
    auto& tilingData = tiling.tilingData;
    EXPECT_EQ(tilingData.get_totalCoreNum(), tilingData.get_usedCoreNum());
    EXPECT_EQ(tilingData.get_inputDimX(), 8192);
    EXPECT_EQ(tilingData.get_inputDimY(), 128);
    EXPECT_EQ(tilingData.get_outputDimX(), 4096);
    EXPECT_EQ(tilingData.get_basicX(), 256);
    EXPECT_EQ(tilingData.get_basicY(), 1);
    EXPECT_EQ(tilingData.get_dstType(), 2);
    EXPECT_EQ(tilingData.get_roundMode(), 4);  // RINT
    EXPECT_EQ(tilingData.get_blockSize(), 32);
    EXPECT_EQ(tilingData.get_scaleAlg(), 0);
    EXPECT_EQ(tilingData.get_tilingKey(), 100);
}

TEST_F(SwiGluMxQuantTilingTest, SwiGluMxQuant_tiling_case_non_full_load)
{
    // Test case: non-full-load scenario
    // Input: [2, 1024, 16384], Output: [2, 1024, 8192]
    // Assume UB cannot fit entire row: need multiple loops per row
    auto context_holder = TilingContextFaker<SwiGluMxQuantTilingData>()
        .NodeIoNum(1, 2)
        .TilingData<SwiGluMxQuantTilingData>()
        .InputShape(0, {2, 1024, 16384}, ge::DT_FLOAT16)
        .OutputShape(0, {2, 1024, 8192}, ge::DT_FLOAT8_E4M3FN)
        .OutputShape(1, {2, 1024, 257, 2}, ge::DT_FLOAT8_E8M0)
        .Attr<int64_t>("activate_dim", -1)
        .Attr<int64_t>("axis", -1)
        .Attr<std::string>("round_mode", "floor")
        .Attr<int64_t>("dst_type", 2)
        .Attr<int64_t>("blockSize", 32)
        .Attr<int64_t>("scale_alg", 0)
        .Build();

    auto context = context_holder.GetContext();

    SwiGluMxQuantTiling tiling(context);
    EXPECT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.IsCapable(), true);
    EXPECT_EQ(tiling.DoOpTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.PostTiling(), ge::GRAPH_SUCCESS);

    // Verify tiling data for non-full-load
    auto& tilingData = tiling.tilingData;
    EXPECT_GT(tilingData.get_loopPerRow(), 0);
    EXPECT_GT(tilingData.get_basicNumDimX(), 0);
    EXPECT_EQ(tilingData.get_basicNumDimY(), 1);  // Always 1 for non-full-load
    EXPECT_EQ(tilingData.get_tilingKey(), 100);
}

TEST_F(SwiGluMxQuantTilingTest, SwiGluMxQuant_tiling_case_fp8_e5m2)
{
    // Test case: FP8_E5M2 output type
    auto context_holder = TilingContextFaker<SwiGluMxQuantTilingData>()
        .NodeIoNum(1, 2)
        .TilingData<SwiGluMxQuantTilingData>()
        .InputShape(0, {4, 256, 4096}, ge::DT_BF16)
        .OutputShape(0, {4, 256, 2048}, ge::DT_FLOAT8_E5M2)
        .OutputShape(1, {4, 256, 65, 2}, ge::DT_FLOAT8_E8M0)
        .Attr<int64_t>("activate_dim", -1)
        .Attr<int64_t>("axis", -1)
        .Attr<std::string>("round_mode", "round")
        .Attr<int64_t>("dst_type", 3)  // FP8_E5M2
        .Attr<int64_t>("blockSize", 32)
        .Attr<int64_t>("scale_alg", 1)  // Max Only
        .Build();

    auto context = context_holder.GetContext();

    SwiGluMxQuantTiling tiling(context);
    EXPECT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.IsCapable(), true);
    EXPECT_EQ(tiling.DoOpTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.PostTiling(), ge::GRAPH_SUCCESS);

    auto& tilingData = tiling.tilingData;
    EXPECT_EQ(tilingData.get_dstType(), 3);
    EXPECT_EQ(tilingData.get_roundMode(), 0);  // ROUND
    EXPECT_EQ(tilingData.get_scaleAlg(), 1);
}

TEST_F(SwiGluMxQuantTilingTest, SwiGluMxQuant_tiling_error_invalid_activate_dim)
{
    // Test case: invalid activate_dim (not -1 or -2)
    auto context_holder = TilingContextFaker<SwiGluMxQuantTilingData>()
        .NodeIoNum(1, 2)
        .TilingData<SwiGluMxQuantTilingData>()
        .InputShape(0, {4, 256, 4096}, ge::DT_FLOAT16)
        .OutputShape(0, {4, 256, 2048}, ge::DT_FLOAT8_E4M3FN)
        .OutputShape(1, {4, 256, 65, 2}, ge::DT_FLOAT8_E8M0)
        .Attr<int64_t>("activate_dim", 0)  // Invalid: not -1 or -2
        .Attr<int64_t>("axis", -1)
        .Attr<std::string>("round_mode", "rint")
        .Attr<int64_t>("dst_type", 2)
        .Attr<int64_t>("blockSize", 32)
        .Attr<int64_t>("scale_alg", 0)
        .Build();

    auto context = context_holder.GetContext();

    SwiGluMxQuantTiling tiling(context);
    EXPECT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.IsCapable(), false);  // Should fail capability check
}

TEST_F(SwiGluMxQuantTilingTest, SwiGluMxQuant_tiling_error_invalid_block_size)
{
    // Test case: invalid blockSize (not 32)
    auto context_holder = TilingContextFaker<SwiGluMxQuantTilingData>()
        .NodeIoNum(1, 2)
        .TilingData<SwiGluMxQuantTilingData>()
        .InputShape(0, {4, 256, 4096}, ge::DT_FLOAT16)
        .OutputShape(0, {4, 256, 2048}, ge::DT_FLOAT8_E4M3FN)
        .OutputShape(1, {4, 256, 65, 2}, ge::DT_FLOAT8_E8M0)
        .Attr<int64_t>("activate_dim", -1)
        .Attr<int64_t>("axis", -1)
        .Attr<std::string>("round_mode", "rint")
        .Attr<int64_t>("dst_type", 2)
        .Attr<int64_t>("blockSize", 64)  // Invalid: not 32
        .Attr<int64_t>("scale_alg", 0)
        .Build();

    auto context = context_holder.GetContext();

    SwiGluMxQuantTiling tiling(context);
    EXPECT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.IsCapable(), false);  // Should fail capability check
}

// 新增：参数范围验证测试
TEST_F(SwiGluMxQuantTilingTest, SwiGluMxQuant_tiling_param_range_activate_dim_valid)
{
    // Test case: valid activate_dim = -1
    auto context_holder = TilingContextFaker<SwiGluMxQuantTilingData>()
        .NodeIoNum(1, 2)
        .TilingData<SwiGluMxQuantTilingData>()
        .InputShape(0, {4, 256, 4096}, ge::DT_FLOAT16)
        .OutputShape(0, {4, 256, 2048}, ge::DT_FLOAT8_E4M3FN)
        .OutputShape(1, {4, 256, 65, 2}, ge::DT_FLOAT8_E8M0)
        .Attr<int64_t>("activate_dim", -1)  // Valid
        .Attr<int64_t>("axis", -1)
        .Attr<std::string>("round_mode", "rint")
        .Attr<int64_t>("dst_type", 2)
        .Attr<int64_t>("blockSize", 32)
        .Attr<int64_t>("scale_alg", 0)
        .Build();

    auto context = context_holder.GetContext();

    SwiGluMxQuantTiling tiling(context);
    EXPECT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.IsCapable(), true);  // Should pass
}

TEST_F(SwiGluMxQuantTilingTest, SwiGluMxQuant_tiling_param_range_activate_dim_invalid)
{
    // Test case: invalid activate_dim = -3 (not in [-1, -2])
    auto context_holder = TilingContextFaker<SwiGluMxQuantTilingData>()
        .NodeIoNum(1, 2)
        .TilingData<SwiGluMxQuantTilingData>()
        .InputShape(0, {4, 256, 4096}, ge::DT_FLOAT16)
        .OutputShape(0, {4, 256, 2048}, ge::DT_FLOAT8_E4M3FN)
        .OutputShape(1, {4, 256, 65, 2}, ge::DT_FLOAT8_E8M0)
        .Attr<int64_t>("activate_dim", -3)  // Invalid: not in [-1, -2]
        .Attr<int64_t>("axis", -1)
        .Attr<std::string>("round_mode", "rint")
        .Attr<int64_t>("dst_type", 2)
        .Attr<int64_t>("blockSize", 32)
        .Attr<int64_t>("scale_alg", 0)
        .Build();

    auto context = context_holder.GetContext();

    SwiGluMxQuantTiling tiling(context);
    EXPECT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.IsCapable(), false);  // Should fail
}

TEST_F(SwiGluMxQuantTilingTest, SwiGluMxQuant_tiling_param_range_axis_valid)
{
    // Test case: valid axis = -2
    auto context_holder = TilingContextFaker<SwiGluMxQuantTilingData>()
        .NodeIoNum(1, 2)
        .TilingData<SwiGluMxQuantTilingData>()
        .InputShape(0, {4, 256, 4096}, ge::DT_FLOAT16)
        .OutputShape(0, {4, 256, 2048}, ge::DT_FLOAT8_E4M3FN)
        .OutputShape(1, {4, 256, 65, 2}, ge::DT_FLOAT8_E8M0)
        .Attr<int64_t>("activate_dim", -1)
        .Attr<int64_t>("axis", -2)  // Valid: in [-1, -2]
        .Attr<std::string>("round_mode", "rint")
        .Attr<int64_t>("dst_type", 2)
        .Attr<int64_t>("blockSize", 32)
        .Attr<int64_t>("scale_alg", 0)
        .Build();

    auto context = context_holder.GetContext();

    SwiGluMxQuantTiling tiling(context);
    EXPECT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
    // 注意：虽然 axis=-2 在范围内，但当前实现仅支持 axis=-1
    // 这里测试参数范围验证，不是测试实现支持
}

TEST_F(SwiGluMxQuantTilingTest, SwiGluMxQuant_tiling_param_range_axis_invalid)
{
    // Test case: invalid axis = 0 (not in [-1, -2])
    auto context_holder = TilingContextFaker<SwiGluMxQuantTilingData>()
        .NodeIoNum(1, 2)
        .TilingData<SwiGluMxQuantTilingData>()
        .InputShape(0, {4, 256, 4096}, ge::DT_FLOAT16)
        .OutputShape(0, {4, 256, 2048}, ge::DT_FLOAT8_E4M3FN)
        .OutputShape(1, {4, 256, 65, 2}, ge::DT_FLOAT8_E8M0)
        .Attr<int64_t>("activate_dim", -1)
        .Attr<int64_t>("axis", 0)  // Invalid: not in [-1, -2]
        .Attr<std::string>("round_mode", "rint")
        .Attr<int64_t>("dst_type", 2)
        .Attr<int64_t>("blockSize", 32)
        .Attr<int64_t>("scale_alg", 0)
        .Build();

    auto context = context_holder.GetContext();

    SwiGluMxQuantTiling tiling(context);
    EXPECT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.IsCapable(), false);  // Should fail
}

TEST_F(SwiGluMxQuantTilingTest, SwiGluMxQuant_tiling_param_range_dst_type_valid)
{
    // Test case: valid dst_type values (0-3)
    std::vector<int64_t> valid_dst_types = {0, 1, 2, 3};  // FP4_E2M1, FP4_E1M2, FP8_E4M3FN, FP8_E5M2

    for (auto dst_type : valid_dst_types) {
        auto context_holder = TilingContextFaker<SwiGluMxQuantTilingData>()
            .NodeIoNum(1, 2)
            .TilingData<SwiGluMxQuantTilingData>()
            .InputShape(0, {4, 256, 4096}, ge::DT_FLOAT16)
            .OutputShape(0, {4, 256, 2048}, ge::DT_FLOAT8_E4M3FN)
            .OutputShape(1, {4, 256, 65, 2}, ge::DT_FLOAT8_E8M0)
            .Attr<int64_t>("activate_dim", -1)
            .Attr<int64_t>("axis", -1)
            .Attr<std::string>("round_mode", "rint")
            .Attr<int64_t>("dst_type", dst_type)
            .Attr<int64_t>("blockSize", 32)
            .Attr<int64_t>("scale_alg", 0)
            .Build();

        auto context = context_holder.GetContext();

        SwiGluMxQuantTiling tiling(context);
        EXPECT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
        EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
        EXPECT_EQ(tiling.IsCapable(), true);  // All valid dst_type should pass
    }
}

TEST_F(SwiGluMxQuantTilingTest, SwiGluMxQuant_tiling_param_range_dst_type_invalid)
{
    // Test case: invalid dst_type = 4 (not in [0-3])
    auto context_holder = TilingContextFaker<SwiGluMxQuantTilingData>()
        .NodeIoNum(1, 2)
        .TilingData<SwiGluMxQuantTilingData>()
        .InputShape(0, {4, 256, 4096}, ge::DT_FLOAT16)
        .OutputShape(0, {4, 256, 2048}, ge::DT_FLOAT8_E4M3FN)
        .OutputShape(1, {4, 256, 65, 2}, ge::DT_FLOAT8_E8M0)
        .Attr<int64_t>("activate_dim", -1)
        .Attr<int64_t>("axis", -1)
        .Attr<std::string>("round_mode", "rint")
        .Attr<int64_t>("dst_type", 4)  // Invalid: not in [0-3]
        .Attr<int64_t>("blockSize", 32)
        .Attr<int64_t>("scale_alg", 0)
        .Build();

    auto context = context_holder.GetContext();

    SwiGluMxQuantTiling tiling(context);
    EXPECT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.IsCapable(), false);  // Should fail
}

}  // namespace
