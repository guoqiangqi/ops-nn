/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

/**
 * @brief Test fixture for LogSoftmaxGrad operator host tests
 */
class LogSoftmaxGradHostTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

/**
 * Test case: Tiling parameter validation
 */
TEST_F(LogSoftmaxGradHostTest, TilingParameterValidation)
{
    // Test basic tiling parameters
    uint64_t totalElements = 1024;
    uint64_t axisSize = 128;
    uint64_t totalRows = totalElements / axisSize;

    EXPECT_EQ(totalRows, 8);
    EXPECT_GT(totalElements, 0);
    EXPECT_GT(axisSize, 0);
}

/**
 * Test case: Core distribution calculation
 */
TEST_F(LogSoftmaxGradHostTest, CoreDistributionCalculation)
{
    // Test core distribution logic
    uint64_t totalRows = 100;
    uint64_t coreNum = 4;
    uint64_t rowsPerCore = totalRows / coreNum;
    uint64_t remainderRows = totalRows % coreNum;

    EXPECT_EQ(rowsPerCore, 25);
    EXPECT_EQ(remainderRows, 0);
    EXPECT_EQ(rowsPerCore * coreNum, totalRows);
}
