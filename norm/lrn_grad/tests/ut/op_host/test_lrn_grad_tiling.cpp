/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_lrn_grad_tiling.cpp
 * \brief LRNGrad算子tiling的UT用例
 *
 * 覆盖：属性合法性（半径范围/正数约束）、三输入同形校验、rank-4校验、
 * tiling data字段填充、RadiusCap桶的tiling key选择、block dim计算与空batch退化。
 * tiling data布局来自PyPTO codegen生成的LrnGradTiling（与kernel共享）。
 */
#include <gtest/gtest.h>
#include <cstring>
#include <string>
#include <vector>

#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
// PyPTO 生成的头文件（顺序：tilingkey在前，tiling在后）
#include "LrnGradTilingKey_tilingkey.h"
#include "LrnGradTiling_tiling.h"

using namespace std;
using namespace ge;

namespace {
// 与op_host/lrn_grad_tiling.cpp中的空编译信息对应（本算子无静态tiling信息）
struct LrnGradCompileInfo {};

gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (const int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

constexpr int64_t CORE_NUM = 20;
constexpr int64_t UB_SIZE = 262144;
constexpr size_t TILING_DATA_SIZE = 4096;
// 与op_host/lrn_grad_tiling.cpp、op_kernel/lrn_grad.py保持一致
constexpr int64_t CHANNEL_BLOCK = 16;
constexpr int64_t VL = 64;

struct LrnGradCaseResult {
    bool succeeded = false;
    TilingInfo info;
    LrnGradTiling tiling;
};

LrnGradCaseResult RunLrnGradCase(const vector<int64_t>& gradsShape, const vector<int64_t>& xShape,
                                  const vector<int64_t>& yShape, ge::DataType dtype, int64_t depthRadius,
                                  float bias, float alpha, float beta)
{
    const gert::StorageShape gradsS = MakeShape(gradsShape);
    const gert::StorageShape xS = MakeShape(xShape);
    const gert::StorageShape yS = MakeShape(yShape);
    vector<gert::TilingContextPara::TensorDescription> inputs = {
        {gradsS, dtype, ge::FORMAT_NCHW},
        {xS, dtype, ge::FORMAT_NCHW},
        {yS, dtype, ge::FORMAT_NCHW},
    };
    vector<gert::TilingContextPara::TensorDescription> outputs = {
        {gradsS, dtype, ge::FORMAT_NCHW},
    };
    vector<gert::TilingContextPara::OpAttr> attrs = {
        {"depth_radius", Ops::NN::AnyValue::CreateFrom<int64_t>(depthRadius)},
        {"bias", Ops::NN::AnyValue::CreateFrom<float>(bias)},
        {"alpha", Ops::NN::AnyValue::CreateFrom<float>(alpha)},
        {"beta", Ops::NN::AnyValue::CreateFrom<float>(beta)},
    };
    LrnGradCompileInfo compileInfo;
    gert::TilingContextPara para("LRNGrad", inputs, outputs, attrs, &compileInfo, CORE_NUM, UB_SIZE,
                                 TILING_DATA_SIZE);
    LrnGradCaseResult result;
    result.succeeded = ExecuteTiling(para, result.info);
    if (result.succeeded && result.info.tilingDataSize == sizeof(result.tiling)) {
        std::memcpy(&result.tiling, result.info.tilingData.get(), sizeof(result.tiling));
    }
    return result;
}

int64_t ExpectedTotalTasks(const vector<int64_t>& shape)
{
    const int64_t n = shape[0];
    const int64_t c = shape[1];
    const int64_t hw = shape[2] * shape[3];
    const int64_t cBlocks = (c + CHANNEL_BLOCK - 1) / CHANNEL_BLOCK;
    const int64_t wBlocks = (hw + VL - 1) / VL;
    return n * cBlocks * wBlocks;
}
} // namespace

class LrnGradTilingTest : public testing::Test {
public:
    static void SetUpTestCase() { cout << "LrnGradTilingTest SetUp" << endl; }
    static void TearDownTestCase() { cout << "LrnGradTilingTest TearDown" << endl; }
};

// AlexNet norm2代表规格：radius=2命中RadiusCap=2桶（下标1）
TEST_F(LrnGradTilingTest, alexnet_norm2_fp32)
{
    auto result = RunLrnGradCase({1, 256, 13, 13}, {1, 256, 13, 13}, {1, 256, 13, 13}, ge::DT_FLOAT, 2, 2.0F,
                                  1e-4F, 0.75F);
    ASSERT_TRUE(result.succeeded);
    EXPECT_EQ(result.tiling.n_total, 1);
    EXPECT_EQ(result.tiling.channels, 256);
    EXPECT_EQ(result.tiling.hw, 169);
    EXPECT_EQ(result.tiling.radius, 2);
    EXPECT_FLOAT_EQ(result.tiling.bias, 2.0F);
    EXPECT_FLOAT_EQ(result.tiling.alpha, 1e-4F);
    EXPECT_FLOAT_EQ(result.tiling.beta, 0.75F);
    EXPECT_EQ(result.info.tilingKey, 1); // RadiusCap候选{0,2,4,8,16,32,48}中2的下标
    // 本算子申请1个workspace槽位且大小为0
    EXPECT_EQ(result.info.workspaceSizes, (std::vector<int64_t>{0}));
}

// AlexNet norm1（fp16，多batch）
TEST_F(LrnGradTilingTest, alexnet_norm1_fp16)
{
    auto result = RunLrnGradCase({2, 96, 27, 27}, {2, 96, 27, 27}, {2, 96, 27, 27}, ge::DT_FLOAT16, 2, 2.0F,
                                  1e-4F, 0.75F);
    ASSERT_TRUE(result.succeeded);
    EXPECT_EQ(result.tiling.n_total, 2);
    EXPECT_EQ(result.tiling.channels, 96);
    EXPECT_EQ(result.tiling.hw, 729);
    EXPECT_EQ(result.tiling.radius, 2);
    EXPECT_EQ(result.info.tilingKey, 1);
}

// block dim = min(coreNum, totalTasks)
TEST_F(LrnGradTilingTest, block_dim_clamped_to_tasks)
{
    // totalTasks = 1 * ceil(64/16) * ceil(3136/64) = 4 * 49 = 196 > CORE_NUM(20)
    auto result = RunLrnGradCase({1, 64, 56, 56}, {1, 64, 56, 56}, {1, 64, 56, 56}, ge::DT_FLOAT, 2, 1.0F, 1e-4F,
                                 0.75F);
    ASSERT_TRUE(result.succeeded);
    EXPECT_EQ(result.info.blockNum, CORE_NUM);
}

TEST_F(LrnGradTilingTest, block_dim_clamped_to_cores)
{
    // totalTasks = 1 * 1 * 1 = 1 < CORE_NUM
    auto result = RunLrnGradCase({1, 7, 1, 5}, {1, 7, 1, 5}, {1, 7, 1, 5}, ge::DT_FLOAT, 2, 1.0F, 0.1F, 0.75F);
    ASSERT_TRUE(result.succeeded);
    EXPECT_EQ(result.info.blockNum, ExpectedTotalTasks({1, 7, 1, 5}));
}

// 空batch：totalTasks=0，至少1个block空转
TEST_F(LrnGradTilingTest, empty_batch_single_block)
{
    auto result = RunLrnGradCase({0, 64, 56, 56}, {0, 64, 56, 56}, {0, 64, 56, 56}, ge::DT_FLOAT, 2, 1.0F, 1e-4F,
                                 0.75F);
    ASSERT_TRUE(result.succeeded);
    EXPECT_EQ(result.tiling.n_total, 0);
    EXPECT_EQ(result.info.blockNum, 1);
}

// 半径桶边界：r=0命中下标0；r=3命中cap=4（下标2）；r=48命中下标6；r=49拒绝
TEST_F(LrnGradTilingTest, radius_bucket_selection)
{
    auto r0 = RunLrnGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 0, 1.0F, 0.1F, 0.75F);
    ASSERT_TRUE(r0.succeeded);
    EXPECT_EQ(r0.info.tilingKey, 0);

    auto r3 = RunLrnGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 3, 1.0F, 0.1F, 0.75F);
    ASSERT_TRUE(r3.succeeded);
    EXPECT_EQ(r3.info.tilingKey, 2);

    auto r48 = RunLrnGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 48, 1.0F, 0.1F, 0.75F);
    ASSERT_TRUE(r48.succeeded);
    EXPECT_EQ(r48.info.tilingKey, 6);
}

// 三输入shape不一致拒绝
TEST_F(LrnGradTilingTest, shape_mismatch_rejected)
{
    auto result = RunLrnGradCase({1, 96, 27, 27}, {1, 96, 27, 26}, {1, 96, 27, 27}, ge::DT_FLOAT, 2, 1.0F, 1e-4F,
                                 0.75F);
    EXPECT_FALSE(result.succeeded);
}

// rank != 4 拒绝
TEST_F(LrnGradTilingTest, rank_mismatch_rejected)
{
    auto result = RunLrnGradCase({96, 27, 27}, {96, 27, 27}, {96, 27, 27}, ge::DT_FLOAT, 2, 1.0F, 1e-4F, 0.75F);
    EXPECT_FALSE(result.succeeded);
}

// depth_radius超上限拒绝
TEST_F(LrnGradTilingTest, radius_over_max_rejected)
{
    auto result = RunLrnGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 49, 1.0F, 1e-4F, 0.75F);
    EXPECT_FALSE(result.succeeded);
}

// bias/alpha/beta非正拒绝（D>0是ln/exp数值稳定与无除零前提）
TEST_F(LrnGradTilingTest, non_positive_bias_rejected)
{
    EXPECT_FALSE(RunLrnGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 2, 0.0F, 1e-4F, 0.75F)
                     .succeeded);
}

TEST_F(LrnGradTilingTest, non_positive_alpha_rejected)
{
    EXPECT_FALSE(RunLrnGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 2, 1.0F, -1e-4F, 0.75F)
                     .succeeded);
}

TEST_F(LrnGradTilingTest, non_positive_beta_rejected)
{
    EXPECT_FALSE(RunLrnGradCase({1, 8, 2, 2}, {1, 8, 2, 2}, {1, 8, 2, 2}, ge::DT_FLOAT, 2, 1.0F, 1e-4F, 0.0F)
                     .succeeded);
}
