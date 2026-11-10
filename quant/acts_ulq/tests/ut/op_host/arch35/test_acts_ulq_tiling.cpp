/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../../op_host/arch35/acts_ulq_tiling_arch35.h"
#include <gtest/gtest.h>
#include <map>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"

using namespace std;
using namespace ge;

class ActsUlqTilingTest : public testing::Test {};

// case1: FP32 1D [128], clamp scalar, fixed_min=true
TEST_F(ActsUlqTilingTest, case1_fp32_1d_fixedTrue)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{128}, {128}}, DT_FLOAT, FORMAT_ND}, {{{1}, {1}}, DT_FLOAT, FORMAT_ND}, {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{128}, {128}}, DT_FLOAT, FORMAT_ND},
          {{{128}, {128}}, DT_FLOAT, FORMAT_ND},
          {{{128}, {128}}, DT_FLOAT, FORMAT_ND},
          {{{128}, {128}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    string expect = "128 512 1 6848 1 512 1 128 1 8 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case2: FP16 2D [4,8], clamp scalar, fixed_min=false
TEST_F(ActsUlqTilingTest, case2_fp16_2d_fixedFalse)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND}}},
        {{{{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    string expect = "32 512 1 5440 1 512 1 32 0 8 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case3: FP32 3D [2,4,8] + scalar clamp (1,), fixed_min=true
TEST_F(ActsUlqTilingTest, case3_fp32_3d_scalar_clamp)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{2, 4, 8}, {2, 4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{2, 4, 8}, {2, 4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{2, 4, 8}, {2, 4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{2, 4, 8}, {2, 4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{2, 4, 8}, {2, 4, 8}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    string expect = "64 512 1 6848 1 512 1 64 1 8 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case4: FP16 4D [2,3,4,8] + scalar clamp (1,), fixed_min=false
TEST_F(ActsUlqTilingTest, case4_fp16_4d)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{2, 3, 4, 8}, {2, 3, 4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND}}},
        {{{{{2, 3, 4, 8}, {2, 3, 4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{2, 3, 4, 8}, {2, 3, 4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{2, 3, 4, 8}, {2, 3, 4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{2, 3, 4, 8}, {2, 3, 4, 8}}, DT_FLOAT16, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    string expect = "192 512 1 5440 1 512 1 192 0 8 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case5: FP32 scalar, fixed_min=true
TEST_F(ActsUlqTilingTest, case5_fp32_scalar)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{}, {}}, DT_FLOAT, FORMAT_ND}, {{{}, {}}, DT_FLOAT, FORMAT_ND}, {{{}, {}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{}, {}}, DT_FLOAT, FORMAT_ND},
          {{{}, {}}, DT_FLOAT, FORMAT_ND},
          {{{}, {}}, DT_FLOAT, FORMAT_ND},
          {{{}, {}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    string expect = "1 512 1 6848 1 512 1 1 1 8 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case6: FP32 large shape [64,1024,256], clamp scalar, fixed_min=false
TEST_F(ActsUlqTilingTest, case6_fp32_large_shape)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{64, 1024, 256}, {64, 1024, 256}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{64, 1024, 256}, {64, 1024, 256}}, DT_FLOAT, FORMAT_ND},
          {{{64, 1024, 256}, {64, 1024, 256}}, DT_FLOAT, FORMAT_ND},
          {{{64, 1024, 256}, {64, 1024, 256}}, DT_FLOAT, FORMAT_ND},
          {{{64, 1024, 256}, {64, 1024, 256}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    string expect = "16777216 262144 64 6848 39 1920 39 1920 0 8 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case7: FP16 5D [2,2,3,4,2] + scalar clamp (1,), fixed_min=true (rank>4 与 rank<=4 同形态,
// elewise 展平后 rank 不再参与切分计算)
TEST_F(ActsUlqTilingTest, case7_fp16_5d)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{2, 2, 3, 4, 2}, {2, 2, 3, 4, 2}}, DT_FLOAT16, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND}}},
        {{{{{2, 2, 3, 4, 2}, {2, 2, 3, 4, 2}}, DT_FLOAT16, FORMAT_ND},
          {{{2, 2, 3, 4, 2}, {2, 2, 3, 4, 2}}, DT_FLOAT16, FORMAT_ND},
          {{{2, 2, 3, 4, 2}, {2, 2, 3, 4, 2}}, DT_FLOAT16, FORMAT_ND},
          {{{2, 2, 3, 4, 2}, {2, 2, 3, 4, 2}}, DT_FLOAT16, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    string expect = "96 512 1 5440 1 512 1 96 1 8 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case8: FP32 8-D [2,2,2,2,2,2,2,2] + scalar clamp (1,), fixed_min=false (高维与低维
// elewise 同形态，展平后维度数不参与切分计算)
TEST_F(ActsUlqTilingTest, case8_fp32_8d)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND},
          {{{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND},
          {{{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND},
          {{{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    string expect = "256 512 1 6848 1 512 1 256 0 8 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case9: FP32 [2,4,8] + rank-varied scalar clamp ((1,1) rank-2 + () rank-0), fixed_min=true
TEST_F(ActsUlqTilingTest, case9_fp32_scalar_clamp_rank_var)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{2, 4, 8}, {2, 4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{1, 1}, {1, 1}}, DT_FLOAT, FORMAT_ND},
          {{{}, {}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{2, 4, 8}, {2, 4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{2, 4, 8}, {2, 4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{2, 4, 8}, {2, 4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{2, 4, 8}, {2, 4, 8}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    string expect = "64 512 1 6848 1 512 1 64 1 8 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case10: FP16 6D [2,2,2,3,2,2] + scalar clamp (1,), fixed_min=false (elewise 同形态)
TEST_F(ActsUlqTilingTest, case10_fp16_6d)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{2, 2, 2, 3, 2, 2}, {2, 2, 2, 3, 2, 2}}, DT_FLOAT16, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND}}},
        {{{{{2, 2, 2, 3, 2, 2}, {2, 2, 2, 3, 2, 2}}, DT_FLOAT16, FORMAT_ND},
          {{{2, 2, 2, 3, 2, 2}, {2, 2, 2, 3, 2, 2}}, DT_FLOAT16, FORMAT_ND},
          {{{2, 2, 2, 3, 2, 2}, {2, 2, 2, 3, 2, 2}}, DT_FLOAT16, FORMAT_ND},
          {{{2, 2, 2, 3, 2, 2}, {2, 2, 2, 3, 2, 2}}, DT_FLOAT16, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    string expect = "96 512 1 5440 1 512 1 96 0 8 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case11: FP32 empty tensor [0], clamp scalar, fixed_min=true → empty short-circuit (dim0=0, all-zero split)
TEST_F(ActsUlqTilingTest, case11_fp32_empty_tensor)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{0}, {0}}, DT_FLOAT, FORMAT_ND}, {{{1}, {1}}, DT_FLOAT, FORMAT_ND}, {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{0}, {0}}, DT_FLOAT, FORMAT_ND},
          {{{0}, {0}}, DT_FLOAT, FORMAT_ND},
          {{{0}, {0}}, DT_FLOAT, FORMAT_ND},
          {{{0}, {0}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    string expect = "0 0 0 0 0 0 0 0 1 8 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case12: rank-9 all-ones x — rank has no operator-level upper bound (kernel is flat
// and only sees numel), high-rank inputs must pass tiling with a correct flat split
TEST_F(ActsUlqTilingTest, case12_rank9_allones_success)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, DT_FLOAT16, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND}}},
        {{{{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, DT_FLOAT16, FORMAT_ND},
          {{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, DT_FLOAT16, FORMAT_ND},
          {{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, DT_FLOAT16, FORMAT_ND},
          {{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, DT_FLOAT16, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    string expect = "1 512 1 5440 1 512 1 1 1 8 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case13: clamp_min dtype (fp32) differs from x dtype (fp16) — kernel reads the clamp
// buffer with x's dtype, mismatched dtype must be rejected
TEST_F(ActsUlqTilingTest, case13_mixed_dtype_rejected)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND}}},
        {{{{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

// case14: clamp_min (10,) matches the last dim of x (5,4,8,4,13,5,10) — clamp only
// supports scalars, non-scalar clamp must be rejected
TEST_F(ActsUlqTilingTest, case14_clamp_eq_xdim_rejected)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{5, 4, 8, 4, 13, 5, 10}, {5, 4, 8, 4, 13, 5, 10}}, DT_FLOAT16, FORMAT_ND},
          {{{10}, {10}}, DT_FLOAT16, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND}}},
        {{{{{5, 4, 8, 4, 13, 5, 10}, {5, 4, 8, 4, 13, 5, 10}}, DT_FLOAT16, FORMAT_ND},
          {{{5, 4, 8, 4, 13, 5, 10}, {5, 4, 8, 4, 13, 5, 10}}, DT_FLOAT16, FORMAT_ND},
          {{{5, 4, 8, 4, 13, 5, 10}, {5, 4, 8, 4, 13, 5, 10}}, DT_FLOAT16, FORMAT_ND},
          {{{5, 4, 8, 4, 13, 5, 10}, {5, 4, 8, 4, 13, 5, 10}}, DT_FLOAT16, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

// case15: clamp_min (1,1,8) broadcasts against x (2,4,8) on the last dim — clamp only
// supports scalars, the broadcast form must be rejected
TEST_F(ActsUlqTilingTest, case15_clamp_broadcast_rejected)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{2, 4, 8}, {2, 4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{1, 1, 8}, {1, 1, 8}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{2, 4, 8}, {2, 4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{2, 4, 8}, {2, 4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{2, 4, 8}, {2, 4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{2, 4, 8}, {2, 4, 8}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

// case16: num_bits=4 — quantization bit-width only supports 8, other values must be rejected
TEST_F(ActsUlqTilingTest, case16_num_bits4_rejected)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND}}},
        {{{{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(4))},
        &ci);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

// case17: output y=(1,3,4) vs x=(3,4) — elewise 输出按一维连续布局读写，元素
// 个数与 x 相同（12==12）即放行，前导 1 形态不再拒绝
TEST_F(ActsUlqTilingTest, case17_out_leading_one_numel_equal_success)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{3, 4}, {3, 4}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{1, 3, 4}, {1, 3, 4}}, DT_FLOAT, FORMAT_ND},
          {{{3, 4}, {3, 4}}, DT_FLOAT, FORMAT_ND},
          {{{3, 4}, {3, 4}}, DT_FLOAT, FORMAT_ND},
          {{{3, 4}, {3, 4}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    string expect = "12 512 1 6848 1 512 1 12 1 8 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case30: output y=(2,3) vs x=(3,4) — 元素个数 6 != 12，输出与 x 元素个数不等须拒绝
TEST_F(ActsUlqTilingTest, case30_out_numel_mismatch_rejected)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{3, 4}, {3, 4}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{2, 3}, {2, 3}}, DT_FLOAT, FORMAT_ND},
          {{{3, 4}, {3, 4}}, DT_FLOAT, FORMAT_ND},
          {{{3, 4}, {3, 4}}, DT_FLOAT, FORMAT_ND},
          {{{3, 4}, {3, 4}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

// case31: output y=() vs x=(500000,) — rank-0 的元素个数为 1（零维空积），
// 1 != 500000，输出元素个数不等的 rank-0 形态须拒绝
TEST_F(ActsUlqTilingTest, case31_out_rank0_vs_nonempty_x_rejected)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{500000}, {500000}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{}, {}}, DT_FLOAT, FORMAT_ND},
          {{{500000}, {500000}}, DT_FLOAT, FORMAT_ND},
          {{{500000}, {500000}}, DT_FLOAT, FORMAT_ND},
          {{{500000}, {500000}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

// case32: x=(1,)（rank-0 输入被 GE/TTK 具体化后的平台形态）vs out=() — 元素个数
// 1 == 1 天然互认，rank-0 具体化形态被 numel 判定吸收，须放行
TEST_F(ActsUlqTilingTest, case32_rank0_concretized_x_out_empty_success)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{1}, {1}}, DT_FLOAT, FORMAT_ND}, {{{1}, {1}}, DT_FLOAT, FORMAT_ND}, {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{}, {}}, DT_FLOAT, FORMAT_ND},
          {{{}, {}}, DT_FLOAT, FORMAT_ND},
          {{{}, {}}, DT_FLOAT, FORMAT_ND},
          {{{}, {}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    string expect = "1 512 1 6848 1 512 1 1 1 8 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case18: x=(2^32,2^32) — element count overflows int64 and must be rejected before tiling
TEST_F(ActsUlqTilingTest, case18_x_elems_overflow_rejected)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{4294967296LL, 4294967296LL}, {4294967296LL, 4294967296LL}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{4294967296LL, 4294967296LL}, {4294967296LL, 4294967296LL}}, DT_FLOAT, FORMAT_ND},
          {{{4294967296LL, 4294967296LL}, {4294967296LL, 4294967296LL}}, DT_FLOAT, FORMAT_ND},
          {{{4294967296LL, 4294967296LL}, {4294967296LL, 4294967296LL}}, DT_FLOAT, FORMAT_ND},
          {{{4294967296LL, 4294967296LL}, {4294967296LL, 4294967296LL}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

// case19: clamp_max dtype (fp16) differs from x dtype (fp32) — clamp buffers are read with
// x's dtype, mismatched dtype must be rejected
TEST_F(ActsUlqTilingTest, case19_clampmax_dtype_mismatch_rejected)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND}}},
        {{{{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

// TilingParse: platform parameters are validated before being stored in the compile info.
// A valid Ascend950 platform must pass and fill coreNum/ubSize.
static void RunTilingParseTest(const string& compileInfoStr, map<string, string> socVersion, ge::graphStatus expect)
{
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    optiling::ActsUlqCompileInfo compileInfo = {};
    string opType("ActsULQ");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
    ASSERT_NE(tilingParseFunc, nullptr);

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    auto* parsePlatform = kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo();
    parsePlatform->SetPlatformRes("version", socVersion);
    parsePlatform->SetPlatformRes("SoCInfo", socInfos);
    parsePlatform->SetPlatformRes("AICoreSpec", aicoreSpec);
    parsePlatform->SetCoreNumByCoreType("AICore");
    parsePlatform->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), expect);
    if (expect == ge::GRAPH_SUCCESS) {
        EXPECT_GT(compileInfo.coreNum, 0);
        EXPECT_GT(compileInfo.ubSize, 0);
    }
}

// case20: valid Ascend950 platform (AIV core num + UB size) passes TilingParse
TEST_F(ActsUlqTilingTest, case20_parse_platform_success)
{
    string compileInfoStr = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64, "socVersion": "Ascend950"}
    })";
    map<string, string> socVersion = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    RunTilingParseTest(compileInfoStr, socVersion, ge::GRAPH_SUCCESS);
}

// case21: UB size 0 is an invalid platform parameter and must be rejected
TEST_F(ActsUlqTilingTest, case21_parse_ub_zero_rejected)
{
    string compileInfoStr = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 0, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64, "socVersion": "Ascend950"}
    })";
    map<string, string> socVersion = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    RunTilingParseTest(compileInfoStr, socVersion, ge::GRAPH_FAILED);
}

// case22: AIV core number 0 is an invalid platform parameter and must be rejected
TEST_F(ActsUlqTilingTest, case22_parse_corenum_zero_rejected)
{
    string compileInfoStr = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 0, "socVersion": "Ascend950"}
    })";
    map<string, string> socVersion = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    RunTilingParseTest(compileInfoStr, socVersion, ge::GRAPH_FAILED);
}

// case23: bool clamp_min_mask/clamp_max_mask output request — tiling is dtype-blind on outputs,
// the result must equal the fp-typed form for the same inputs (case1)
TEST_F(ActsUlqTilingTest, case23_fp32_1d_bool_mask_output_success)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{128}, {128}}, DT_FLOAT, FORMAT_ND}, {{{1}, {1}}, DT_FLOAT, FORMAT_ND}, {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{128}, {128}}, DT_FLOAT, FORMAT_ND},
          {{{128}, {128}}, DT_BOOL, FORMAT_ND},
          {{{128}, {128}}, DT_BOOL, FORMAT_ND},
          {{{128}, {128}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    string expect = "128 512 1 6848 1 512 1 128 1 8 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case24: clamp_min is an empty tensor (0,) — clamp must hold exactly one element,
// the empty form (numel=0, first dim 0 != 1) must be rejected
TEST_F(ActsUlqTilingTest, case24_empty_clamp_min_rejected)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{0}, {0}}, DT_FLOAT16, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND}}},
        {{{{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

// case25: clamp_max is an empty tensor (0,) — same single-element constraint as clamp_min,
// the empty form must be rejected (scalar-shaped clamp_min alone does not make the inputs valid)
TEST_F(ActsUlqTilingTest, case25_empty_clamp_max_rejected)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, DT_FLOAT16, FORMAT_ND},
          {{{0}, {0}}, DT_FLOAT16, FORMAT_ND}}},
        {{{{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

// case26: x=(2^62, 2, 0) — the true element count is 0 (empty tensor), while the
// prefix product 2^62 * 2 overflows before the trailing 0 dim is reached; the zero-dim
// pre-scan must classify it as empty and let it pass the overflow guard
TEST_F(ActsUlqTilingTest, case26_empty_prefix_overflow_tensor_success)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{4611686018427387904, 2, 0}, {4611686018427387904, 2, 0}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{4611686018427387904, 2, 0}, {4611686018427387904, 2, 0}}, DT_FLOAT, FORMAT_ND},
          {{{4611686018427387904, 2, 0}, {4611686018427387904, 2, 0}}, DT_FLOAT, FORMAT_ND},
          {{{4611686018427387904, 2, 0}, {4611686018427387904, 2, 0}}, DT_FLOAT, FORMAT_ND},
          {{{4611686018427387904, 2, 0}, {4611686018427387904, 2, 0}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    string expect = "0 0 0 0 0 0 0 0 0 8 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case27: placeholder dynamic shapes — x 携带 -1 占位维（clamp 为静态标量）时元素
// 总数求积为负，步骤 5 直接拒绝（占位短路分支已按用户裁决移除：动态图编译期从
// 占位放行变为拒绝，运行期以具体化 shape 重走完整校验）
TEST_F(ActsUlqTilingTest, case27_placeholder_dynamic_shapes_rejected)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{-1}, {-1}}, DT_FLOAT, FORMAT_ND}, {{{1}, {1}}, DT_FLOAT, FORMAT_ND}, {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{-1}, {-1}}, DT_FLOAT, FORMAT_ND},
          {{{-1}, {-1}}, DT_FLOAT, FORMAT_ND},
          {{{-1}, {-1}}, DT_FLOAT, FORMAT_ND},
          {{{-1}, {-1}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

// case28: tiny UB (1024B) cannot hold one 256B-aligned fp32 segment —
// (1024-576)/38=11 → 11/64*64=0, the ubFormer<=0 guard must reject the
// platform parameter as invalid instead of hitting a division by zero
TEST_F(ActsUlqTilingTest, case28_ub_too_small_rejected)
{
    optiling::ActsUlqCompileInfo ci = {64, 1024};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{128}, {128}}, DT_FLOAT, FORMAT_ND}, {{{1}, {1}}, DT_FLOAT, FORMAT_ND}, {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{128}, {128}}, DT_FLOAT, FORMAT_ND},
          {{{128}, {128}}, DT_FLOAT, FORMAT_ND},
          {{{128}, {128}}, DT_FLOAT, FORMAT_ND},
          {{{128}, {128}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

// case29: rank-12 cube x (2^12 elements) — rank has no operator-level upper bound,
// the flat split must be computed from numel alone (4 cores × 1024-element base blocks)
TEST_F(ActsUlqTilingTest, case29_rank12_cube_success)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND},
          {{{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND},
          {{{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND},
          {{{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    string expect = "4096 1024 4 6848 1 1024 1 1024 1 8 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case33: x (fp32) is the dtype odd one out against fp16 clamps — the step-1 input
// dtype consistency is a three-way check over x/clamp_min/clamp_max, any mismatched
// side must be rejected (complements case13/case19 where a clamp is the odd one out)
TEST_F(ActsUlqTilingTest, case33_x_dtype_odd_one_out_rejected)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT16, FORMAT_ND}}},
        {{{{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

// case34: output y dtype (fp16) differs from x dtype (fp32) — per the ops-info truth
// (output0.dtype column-aligned with input0) y must carry the same dtype as x, the
// mismatched form must be rejected (step 2)
TEST_F(ActsUlqTilingTest, case34_out_y_dtype_mismatch_rejected)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

// case35: mask output dtype int32 — per the ops-info truth the two masks only support
// x dtype or bool (and must stay consistent with each other), an illegal dtype must be
// rejected (step 2)
TEST_F(ActsUlqTilingTest, case35_out_mask_dtype_illegal_rejected)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND},
          {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_INT32, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_INT32, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

// case36: unknown-rank shape {-2} — gert represents unknown rank as the single-dim
// shape {-2} whose GetShapeSize() is -2 < 0, the negative element count of step 5
// covers and rejects the unknown-rank form (clamp stays a static scalar)
TEST_F(ActsUlqTilingTest, case36_unknown_rank_rejected)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{-2}, {-2}}, DT_FLOAT, FORMAT_ND}, {{{1}, {1}}, DT_FLOAT, FORMAT_ND}, {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{-2}, {-2}}, DT_FLOAT, FORMAT_ND},
          {{{-2}, {-2}}, DT_FLOAT, FORMAT_ND},
          {{{-2}, {-2}}, DT_FLOAT, FORMAT_ND},
          {{{-2}, {-2}}, DT_FLOAT, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

// case37: all inputs/outputs int32 and mutually consistent — the step-1/2 dtype
// consistency fully passes (clamp==x, y==x, masks==x), only the x-dtype whitelist
// ({fp16, fp32} per the 4 dispatch variants and the canndev acts_ulq.ini truth,
// no int32 variant in binList) rejects it fail-fast before tiling proceeds
TEST_F(ActsUlqTilingTest, case37_int32_consistent_whitelist_rejected)
{
    optiling::ActsUlqCompileInfo ci = {64, 262144};
    gert::TilingContextPara ctx(
        "ActsULQ",
        {{{{{4, 8}, {4, 8}}, DT_INT32, FORMAT_ND},
          {{{1}, {1}}, DT_INT32, FORMAT_ND},
          {{{1}, {1}}, DT_INT32, FORMAT_ND}}},
        {{{{{4, 8}, {4, 8}}, DT_INT32, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_INT32, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_INT32, FORMAT_ND},
          {{{4, 8}, {4, 8}}, DT_INT32, FORMAT_ND}}},
        {gert::TilingContextPara::OpAttr("fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8))},
        &ci);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}
