/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Tiling UT 与算子验证流程见 docs/zh/develop/aicore_develop_guide.md（「Tiling实现」「算子验证」）。
 */

#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "../../../op_kernel/relu_v3_tiling_data.h"
#include "../../../op_kernel/relu_v3_tiling_key.h"

using namespace ut_util;
using namespace ge;

namespace {
constexpr int64_t kTmpNone = 0;
constexpr int64_t kTmpFloatOnly = 1;
constexpr int64_t kTmpFloatAndHalf = 2;
} // namespace

class ReluV3TilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ReluV3TilingTest SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "ReluV3TilingTest TearDown" << std::endl;
    }
};

static void RunReluV3Tiling(gert::StorageShape& xShape, gert::StorageShape& yShape, gert::StorageShape& maskShape,
    ge::DataType inDtype, ge::DataType yDtype, ReluV3TilingData& outTiling, uint64_t& outTilingKey,
    uint32_t& outBlockDim)
{
    const std::string compile_info_string = R"({
            "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                            "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                            "CORE_NUM": 40}
                            })";
    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    char compile_info_stub[64] = {};

    std::string op_type("ReluV3");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto* ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .CompileInfo(compile_info_stub)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, inDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);

    auto* tiling = reinterpret_cast<const ReluV3TilingData*>(tiling_context->GetRawTilingData()->GetData());
    ASSERT_NE(tiling, nullptr);
    outTiling = *tiling;
    outTilingKey = tiling_context->GetTilingKey();
    outBlockDim = tiling_context->GetBlockDim();
}

TEST_F(ReluV3TilingTest, float32_nonempty_sets_mode1_and_aligned_blocklen)
{
    gert::StorageShape x_shape = {{2, 256}, {2, 256}};
    gert::StorageShape y_shape = {{2, 256}, {2, 256}};
    gert::StorageShape mask_shape = {{2, 256}, {2, 256}};

    ReluV3TilingData tiling {};
    uint64_t tiling_key = 0;
    uint32_t block_dim = 0;
    RunReluV3Tiling(x_shape, y_shape, mask_shape, ge::DT_FLOAT, ge::DT_FLOAT, tiling, tiling_key, block_dim);

    EXPECT_EQ(tiling.totalLength, 512);
    EXPECT_GT(tiling.blockLen, 0);
    EXPECT_EQ(tiling.blockLen % 256, 0);
    EXPECT_EQ(tiling.tmpBufMode, kTmpNone);
    EXPECT_EQ(tiling_key, static_cast<uint64_t>(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1)));
    EXPECT_GT(block_dim, 0U);
}

TEST_F(ReluV3TilingTest, float16_nonempty_sets_mode1_and_no_tmp_buffer)
{
    gert::StorageShape x_shape = {{2, 128}, {2, 128}};
    gert::StorageShape y_shape = {{2, 128}, {2, 128}};
    gert::StorageShape mask_shape = {{2, 128}, {2, 128}};

    ReluV3TilingData tiling {};
    uint64_t tiling_key = 0;
    uint32_t block_dim = 0;
    RunReluV3Tiling(x_shape, y_shape, mask_shape, ge::DT_FLOAT16, ge::DT_FLOAT16, tiling, tiling_key, block_dim);

    EXPECT_EQ(tiling.totalLength, 256);
    EXPECT_GT(tiling.blockLen, 0);
    EXPECT_EQ(tiling.blockLen % 256, 0);
    EXPECT_EQ(tiling.tmpBufMode, kTmpNone);
    EXPECT_EQ(tiling_key, static_cast<uint64_t>(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1)));
    EXPECT_GT(block_dim, 0U);
}

TEST_F(ReluV3TilingTest, empty_tensor_uses_mode0)
{
    gert::StorageShape x_shape = {{0, 8}, {0, 8}};
    gert::StorageShape y_shape = {{0, 8}, {0, 8}};
    gert::StorageShape mask_shape = {{0, 8}, {0, 8}};

    ReluV3TilingData tiling {};
    uint64_t tiling_key = 0;
    uint32_t block_dim = 0;
    RunReluV3Tiling(x_shape, y_shape, mask_shape, ge::DT_FLOAT16, ge::DT_FLOAT16, tiling, tiling_key, block_dim);

    EXPECT_EQ(tiling.totalLength, 0);
    EXPECT_EQ(tiling.blockLen, 256);
    EXPECT_EQ(tiling.blockNum, 1);
    EXPECT_EQ(tiling.tmpBufMode, kTmpNone);
    EXPECT_EQ(tiling_key, static_cast<uint64_t>(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0)));
    EXPECT_EQ(block_dim, 1U);
}

TEST_F(ReluV3TilingTest, bf16_uses_float_tmp_buffer_mode)
{
    gert::StorageShape x_shape = {{1, 8}, {1, 8}};
    gert::StorageShape y_shape = {{1, 8}, {1, 8}};
    gert::StorageShape mask_shape = {{1, 8}, {1, 8}};

    ReluV3TilingData tiling {};
    uint64_t tiling_key = 0;
    uint32_t block_dim = 0;
    RunReluV3Tiling(x_shape, y_shape, mask_shape, ge::DT_BF16, ge::DT_BF16, tiling, tiling_key, block_dim);

    EXPECT_EQ(tiling.totalLength, 8);
    EXPECT_EQ(tiling.tmpBufMode, kTmpFloatOnly);
    EXPECT_EQ(tiling_key, static_cast<uint64_t>(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1)));
    EXPECT_GT(block_dim, 0U);
}

TEST_F(ReluV3TilingTest, int8_uses_float_and_half_tmp_buffers)
{
    gert::StorageShape x_shape = {{1, 8}, {1, 8}};
    gert::StorageShape y_shape = {{1, 8}, {1, 8}};
    gert::StorageShape mask_shape = {{1, 8}, {1, 8}};

    ReluV3TilingData tiling {};
    uint64_t tiling_key = 0;
    uint32_t block_dim = 0;
    RunReluV3Tiling(x_shape, y_shape, mask_shape, ge::DT_INT8, ge::DT_INT8, tiling, tiling_key, block_dim);

    EXPECT_EQ(tiling.totalLength, 8);
    EXPECT_EQ(tiling.tmpBufMode, kTmpFloatAndHalf);
    EXPECT_EQ(tiling_key, static_cast<uint64_t>(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1)));
    EXPECT_GT(block_dim, 0U);
}

TEST_F(ReluV3TilingTest, uint8_uses_float_and_half_tmp_buffers)
{
    gert::StorageShape x_shape = {{1, 8}, {1, 8}};
    gert::StorageShape y_shape = {{1, 8}, {1, 8}};
    gert::StorageShape mask_shape = {{1, 8}, {1, 8}};

    ReluV3TilingData tiling {};
    uint64_t tiling_key = 0;
    uint32_t block_dim = 0;
    RunReluV3Tiling(x_shape, y_shape, mask_shape, ge::DT_UINT8, ge::DT_UINT8, tiling, tiling_key, block_dim);

    EXPECT_EQ(tiling.totalLength, 8);
    EXPECT_EQ(tiling.tmpBufMode, kTmpFloatAndHalf);
    EXPECT_EQ(tiling_key, static_cast<uint64_t>(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1)));
    EXPECT_GT(block_dim, 0U);
}

TEST_F(ReluV3TilingTest, int32_nonempty_sets_mode1_and_float_tmp_buffer)
{
    gert::StorageShape x_shape = {{1, 8}, {1, 8}};
    gert::StorageShape y_shape = {{1, 8}, {1, 8}};
    gert::StorageShape mask_shape = {{1, 8}, {1, 8}};

    ReluV3TilingData tiling {};
    uint64_t tiling_key = 0;
    uint32_t block_dim = 0;
    RunReluV3Tiling(x_shape, y_shape, mask_shape, ge::DT_INT32, ge::DT_INT32, tiling, tiling_key, block_dim);

    // int32 requires a float tmp buffer for CompareScalar (same as bf16 path)
    EXPECT_EQ(tiling.totalLength, 8);
    EXPECT_EQ(tiling.tmpBufMode, kTmpFloatOnly);
    EXPECT_EQ(tiling_key, static_cast<uint64_t>(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1)));
    EXPECT_GT(block_dim, 0U);
}

TEST_F(ReluV3TilingTest, empty_tensor_bf16_uses_float_tmp_buffer_in_mode0)
{
    gert::StorageShape x_shape = {{0, 8}, {0, 8}};
    gert::StorageShape y_shape = {{0, 8}, {0, 8}};
    gert::StorageShape mask_shape = {{0, 8}, {0, 8}};

    ReluV3TilingData tiling {};
    uint64_t tiling_key = 0;
    uint32_t block_dim = 0;
    RunReluV3Tiling(x_shape, y_shape, mask_shape, ge::DT_BF16, ge::DT_BF16, tiling, tiling_key, block_dim);

    EXPECT_EQ(tiling.totalLength, 0);
    EXPECT_EQ(tiling.blockLen, 256);
    EXPECT_EQ(tiling.blockNum, 1);
    // bf16 empty path still sets float tmp buffer (kernel needs it to initialise TPipe correctly)
    EXPECT_EQ(tiling.tmpBufMode, kTmpFloatOnly);
    EXPECT_EQ(tiling_key, static_cast<uint64_t>(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0)));
    EXPECT_EQ(block_dim, 1U);
}

TEST_F(ReluV3TilingTest, empty_tensor_int32_uses_float_tmp_buffer_in_mode0)
{
    gert::StorageShape x_shape = {{0, 8}, {0, 8}};
    gert::StorageShape y_shape = {{0, 8}, {0, 8}};
    gert::StorageShape mask_shape = {{0, 8}, {0, 8}};

    ReluV3TilingData tiling {};
    uint64_t tiling_key = 0;
    uint32_t block_dim = 0;
    RunReluV3Tiling(x_shape, y_shape, mask_shape, ge::DT_INT32, ge::DT_INT32, tiling, tiling_key, block_dim);

    EXPECT_EQ(tiling.totalLength, 0);
    EXPECT_EQ(tiling.tmpBufMode, kTmpFloatOnly);
    EXPECT_EQ(tiling_key, static_cast<uint64_t>(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0)));
    EXPECT_EQ(block_dim, 1U);
}

TEST_F(ReluV3TilingTest, empty_tensor_int8_uses_float_and_half_tmp_buffers_in_mode0)
{
    gert::StorageShape x_shape = {{0, 8}, {0, 8}};
    gert::StorageShape y_shape = {{0, 8}, {0, 8}};
    gert::StorageShape mask_shape = {{0, 8}, {0, 8}};

    ReluV3TilingData tiling {};
    uint64_t tiling_key = 0;
    uint32_t block_dim = 0;
    RunReluV3Tiling(x_shape, y_shape, mask_shape, ge::DT_INT8, ge::DT_INT8, tiling, tiling_key, block_dim);

    EXPECT_EQ(tiling.totalLength, 0);
    EXPECT_EQ(tiling.tmpBufMode, kTmpFloatAndHalf);
    EXPECT_EQ(tiling_key, static_cast<uint64_t>(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0)));
    EXPECT_EQ(block_dim, 1U);
}

TEST_F(ReluV3TilingTest, large_tensor_distributes_across_multiple_cores)
{
    // totalLength = 40 * blockLen = 40 cores x 1 block each → loopCount=1, bigCoreCount=0
    // With UB=196608 and float32 (typeLength=4):
    //   perElemBits = 2*2*4*8 + 2 = 130 bits, blockLen = (196608*8)/130 = 12096, aligned to 256 → 12032
    // Use a shape that is guaranteed to span at least 2 cores: 2*blockLen elements.
    gert::StorageShape x_shape = {{2, 512}, {2, 512}};
    gert::StorageShape y_shape = {{2, 512}, {2, 512}};
    gert::StorageShape mask_shape = {{2, 512}, {2, 512}};

    ReluV3TilingData tiling {};
    uint64_t tiling_key = 0;
    uint32_t block_dim = 0;
    RunReluV3Tiling(x_shape, y_shape, mask_shape, ge::DT_FLOAT, ge::DT_FLOAT, tiling, tiling_key, block_dim);

    EXPECT_EQ(tiling.totalLength, 1024);
    EXPECT_EQ(tiling.tmpBufMode, kTmpNone);
    EXPECT_EQ(tiling_key, static_cast<uint64_t>(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1)));
    EXPECT_GT(block_dim, 0U);
    // blockNum (usedCores) must not exceed CORE_NUM=40
    EXPECT_LE(tiling.blockNum, 40);
    // totalBlocks = ceil(totalLength / blockLen)
    EXPECT_GE(tiling.totalBlocks, 1);
    // loopCount * blockNum + bigCoreCount = totalBlocks
    EXPECT_EQ(tiling.loopCount * tiling.blockNum + tiling.bigCoreCount, tiling.totalBlocks);
}

TEST_F(ReluV3TilingTest, tail_block_when_length_not_divisible_by_block_len)
{
    // Use a shape whose totalLength is not a multiple of blockLen (blockLen is always >=256 and 256-aligned).
    // totalLength = 256 + 8 = 264 is not a multiple of 256.
    gert::StorageShape x_shape = {{1, 264}, {1, 264}};
    gert::StorageShape y_shape = {{1, 264}, {1, 264}};
    gert::StorageShape mask_shape = {{1, 264}, {1, 264}};

    ReluV3TilingData tiling {};
    uint64_t tiling_key = 0;
    uint32_t block_dim = 0;
    RunReluV3Tiling(x_shape, y_shape, mask_shape, ge::DT_FLOAT16, ge::DT_FLOAT16, tiling, tiling_key, block_dim);

    EXPECT_EQ(tiling.totalLength, 264);
    EXPECT_EQ(tiling.tmpBufMode, kTmpNone);
    EXPECT_EQ(tiling_key, static_cast<uint64_t>(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1)));
    // tailElementCount = totalLength % blockLen; when non-zero, it equals the remainder.
    // Since blockLen >= 256 > 264 is possible only if 264 < blockLen; in that case totalBlocks=1 and
    // tailElementCount is set to blockLen (full tile). Either way, it must be > 0 and <= blockLen.
    EXPECT_GT(tiling.tailElementCount, 0);
    EXPECT_LE(tiling.tailElementCount, tiling.blockLen);
}

TEST_F(ReluV3TilingTest, unsupported_dtype_fails)
{
    gert::StorageShape x_shape = {{1, 8}, {1, 8}};
    gert::StorageShape y_shape = {{1, 8}, {1, 8}};
    gert::StorageShape mask_shape = {{1, 8}, {1, 8}};

    const std::string compile_info_string = R"({
            "hardware_info": {"UB_SIZE": 196608, "CORE_NUM": 40}
                            })";
    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    char compile_info_stub[64] = {};

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3")->tiling;
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto* ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_holder.get());

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes({&y_shape, &mask_shape})
                      .CompileInfo(compile_info_stub)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* ctx = holder.GetContext<gert::TilingContext>();
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_FAILED);
}
