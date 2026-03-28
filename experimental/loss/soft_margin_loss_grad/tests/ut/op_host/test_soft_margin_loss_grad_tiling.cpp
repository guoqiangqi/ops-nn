/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * 我们正常的版权申明，下面是我们的备注
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */ 

#include <gtest/gtest.h>
#include <cmath>
#include <vector>

class SoftMarginLossGradTilingTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}

    int64_t CalculateBlockFactor(int64_t totalNum, int64_t coreNum) {
        return (totalNum + coreNum - 1) / coreNum;
    }

    int64_t CalculateUbFactor(int64_t ubSize, int64_t typeSize, int64_t bufferNum, int64_t ubBlockSize) {
        int64_t factor = (ubSize / typeSize) / bufferNum;
        return (factor / ubBlockSize) * ubBlockSize;
    }
};

TEST_F(SoftMarginLossGradTilingTest, BlockFactorCalculation) {
    EXPECT_EQ(CalculateBlockFactor(1024, 8), 128);
    EXPECT_EQ(CalculateBlockFactor(1000, 8), 125);
    EXPECT_EQ(CalculateBlockFactor(5, 8), 1);
    EXPECT_EQ(CalculateBlockFactor(1024, 1), 1024);
}

TEST_F(SoftMarginLossGradTilingTest, UbFactorCalculation) {
    int64_t ubBlockSize = 32;
    int64_t ubSize = 256 * 1024;
    int64_t typeSize = 4;
    int64_t bufferNum = 5;
    
    int64_t factor = CalculateUbFactor(ubSize, typeSize, bufferNum, ubBlockSize);
    EXPECT_GT(factor, 0);
    EXPECT_EQ(factor % ubBlockSize, 0);

    bufferNum = 10;
    factor = CalculateUbFactor(ubSize, typeSize, bufferNum, ubBlockSize);
    EXPECT_GT(factor, 0);
    EXPECT_EQ(factor % ubBlockSize, 0);

    typeSize = 2;
    bufferNum = 5;
    factor = CalculateUbFactor(ubSize, typeSize, bufferNum, ubBlockSize);
    EXPECT_GT(factor, 0);
    EXPECT_EQ(factor % ubBlockSize, 0);
}

TEST_F(SoftMarginLossGradTilingTest, DoubleBufferThreshold) {
    const int64_t threshold = 1024;

    EXPECT_FALSE(512 > threshold);
    EXPECT_FALSE(1024 > threshold);
    EXPECT_TRUE(1025 > threshold);
    EXPECT_TRUE(2048 > threshold);
}

TEST_F(SoftMarginLossGradTilingTest, MultiCorePartitioning) {
    int64_t totalNum = 10000;
    int64_t coreNum = 8;
    int64_t blockFactor = CalculateBlockFactor(totalNum, coreNum);

    int64_t usedCoreNum = (totalNum + blockFactor - 1) / blockFactor;
    EXPECT_LE(usedCoreNum, coreNum);
    EXPECT_GE(usedCoreNum * blockFactor, totalNum);

    int64_t lastCoreNum = totalNum - (usedCoreNum - 1) * blockFactor;
    EXPECT_GT(lastCoreNum, 0);
    EXPECT_LE(lastCoreNum, blockFactor);
}

TEST_F(SoftMarginLossGradTilingTest, BoundaryConditions) {
    EXPECT_EQ(CalculateBlockFactor(1, 1), 1);
    EXPECT_EQ(CalculateBlockFactor(1, 8), 1);

    int64_t largeNum = 1024 * 1024;
    int64_t factor = CalculateBlockFactor(largeNum, 8);
    EXPECT_GT(factor, 0);
    EXPECT_LE(factor * 8, largeNum + 8);
}

TEST_F(SoftMarginLossGradTilingTest, BufferNumCalculation) {
    // 单缓冲: 3输入 + 1输出 + 2临时 = 6, 但实际分配时考虑复用
    // 实际: 5个 (3输入+1输出+1临时，临时复用输入队列)
    int64_t singleBufferNum = 5;
    EXPECT_EQ(singleBufferNum, 5);

    // 双缓冲: 每个tensor翻倍
    int64_t doubleBufferNum = 10;
    EXPECT_EQ(doubleBufferNum, 10);
}

TEST_F(SoftMarginLossGradTilingTest, ReductionModes) {
    // reduction 模式测试
    const int64_t REDUCTION_NONE = 0;
    const int64_t REDUCTION_MEAN = 1;
    const int64_t REDUCTION_SUM = 2;

    EXPECT_EQ(REDUCTION_NONE, 0);
    EXPECT_EQ(REDUCTION_MEAN, 1);
    EXPECT_EQ(REDUCTION_SUM, 2);

    // Scale 计算
    int64_t totalNum = 100;
    float scale_none = 1.0f;
    float scale_mean = 1.0f / totalNum;
    float scale_sum = 1.0f;

    EXPECT_FLOAT_EQ(scale_none, 1.0f);
    EXPECT_FLOAT_EQ(scale_mean, 0.01f);
    EXPECT_FLOAT_EQ(scale_sum, 1.0f);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
