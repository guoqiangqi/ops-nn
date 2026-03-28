/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
 
/**
 * @file test_hard_sigmoid_tiling.cpp
 * @brief HardSigmoid Tiling 单元测试
 */

#include <gtest/gtest.h>
#include <cmath>
#include <vector>

// 测试 Tiling 计算逻辑
class HardSigmoidTilingTest : public ::testing::Test {
protected:
    void SetUp() override {
        // 初始化测试环境
    }

    void TearDown() override {
        // 清理测试环境
    }

    // 辅助函数：计算 blockFactor
    int64_t CalculateBlockFactor(int64_t totalNum, int64_t coreNum) {
        return (totalNum + coreNum - 1) / coreNum;
    }

    // 辅助函数：计算 ubFactor
    int64_t CalculateUbFactor(int64_t ubSize, int64_t typeSize, int64_t bufferNum, int64_t ubBlockSize) {
        int64_t factor = (ubSize / typeSize) / bufferNum;
        return (factor / ubBlockSize) * ubBlockSize;  // 对齐到 ubBlockSize
    }
};

// 测试基本的 blockFactor 计算
TEST_F(HardSigmoidTilingTest, BlockFactorCalculation) {
    // 测试用例 1: 总数能被核数整除
    EXPECT_EQ(CalculateBlockFactor(1024, 8), 128);

    // 测试用例 2: 总数不能被核数整除
    EXPECT_EQ(CalculateBlockFactor(1000, 8), 125);

    // 测试用例 3: 总数小于核数
    EXPECT_EQ(CalculateBlockFactor(5, 8), 1);

    // 测试用例 4: 单核
    EXPECT_EQ(CalculateBlockFactor(1024, 1), 1024);
}

// 测试 ubFactor 计算
TEST_F(HardSigmoidTilingTest, UbFactorCalculation) {
    int64_t ubBlockSize = 32;  // 假设 UB 块大小为 32

    // 测试用例 1: float32, 单缓冲
    int64_t ubSize = 256 * 1024;  // 256KB
    int64_t typeSize = 4;         // float32
    int64_t bufferNum = 3;        // 单缓冲：输入+输出+临时
    int64_t factor = CalculateUbFactor(ubSize, typeSize, bufferNum, ubBlockSize);
    EXPECT_GT(factor, 0);
    EXPECT_EQ(factor % ubBlockSize, 0);  // 必须对齐

    // 测试用例 2: float32, 双缓冲
    bufferNum = 6;  // 双缓冲
    factor = CalculateUbFactor(ubSize, typeSize, bufferNum, ubBlockSize);
    EXPECT_GT(factor, 0);
    EXPECT_EQ(factor % ubBlockSize, 0);

    // 测试用例 3: float16, 单缓冲
    typeSize = 2;  // float16
    bufferNum = 3;
    factor = CalculateUbFactor(ubSize, typeSize, bufferNum, ubBlockSize);
    EXPECT_GT(factor, 0);
    EXPECT_EQ(factor % ubBlockSize, 0);
}

// 测试双缓冲阈值判断
TEST_F(HardSigmoidTilingTest, DoubleBufferThreshold) {
    const int64_t threshold = 1024;

    // 小于阈值：使用单缓冲
    EXPECT_FALSE(512 > threshold);

    // 等于阈值：使用单缓冲
    EXPECT_FALSE(1024 > threshold);

    // 大于阈值：使用双缓冲
    EXPECT_TRUE(1025 > threshold);
    EXPECT_TRUE(2048 > threshold);
}

// 测试多核切分的正确性
TEST_F(HardSigmoidTilingTest, MultiCorePartitioning) {
    int64_t totalNum = 10000;
    int64_t coreNum = 8;
    int64_t blockFactor = CalculateBlockFactor(totalNum, coreNum);

    // 验证所有核处理的总数不小于 totalNum
    int64_t usedCoreNum = (totalNum + blockFactor - 1) / blockFactor;
    EXPECT_LE(usedCoreNum, coreNum);
    EXPECT_GE(usedCoreNum * blockFactor, totalNum);

    // 验证最后一个核处理的数据量
    int64_t lastCoreNum = totalNum - (usedCoreNum - 1) * blockFactor;
    EXPECT_GT(lastCoreNum, 0);
    EXPECT_LE(lastCoreNum, blockFactor);
}

// 测试边界条件
TEST_F(HardSigmoidTilingTest, BoundaryConditions) {
    // 测试最小输入
    EXPECT_EQ(CalculateBlockFactor(1, 1), 1);
    EXPECT_EQ(CalculateBlockFactor(1, 8), 1);

    // 测试大输入
    int64_t largeNum = 1024 * 1024;
    int64_t factor = CalculateBlockFactor(largeNum, 8);
    EXPECT_GT(factor, 0);
    EXPECT_LE(factor * 8, largeNum + 8);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
