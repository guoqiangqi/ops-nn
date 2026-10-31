/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <limits>
#include "gtest/gtest.h"
#include "../../../examples/arch35/conv2d_example_data.h"

TEST(Conv2DExampleData, EveryElementUsesFloat16Encoding)
{
    for (const int64_t count : {1, 2, 3, 9}) {
        std::vector<uint16_t> data;
        ASSERT_TRUE(conv2d_example::MakeFloat16Twos({count}, data));
        ASSERT_EQ(data.size(), static_cast<size_t>(count));
        const auto* bytes = reinterpret_cast<const uint8_t*>(data.data());
        for (size_t i = 0; i < data.size(); ++i) {
            uint16_t encoded = 0;
            std::memcpy(&encoded, bytes + i * sizeof(encoded), sizeof(encoded));
            EXPECT_EQ(encoded, uint16_t{0x4000});
        }
    }
}

TEST(Conv2DExampleData, ScalarAndEmptyShapesHaveCorrectElementCounts)
{
    std::vector<uint16_t> data;
    ASSERT_TRUE(conv2d_example::MakeFloat16Twos({}, data));
    EXPECT_EQ(data, std::vector<uint16_t>{0x4000});
    ASSERT_TRUE(conv2d_example::MakeFloat16Twos({2, 0, 3}, data));
    EXPECT_TRUE(data.empty());
}

TEST(Conv2DExampleData, InvalidDimensionsDoNotReplaceTheBuffer)
{
    std::vector<uint16_t> data = {0x1234};
    EXPECT_FALSE(conv2d_example::MakeFloat16Twos({-1, 3}, data));
    EXPECT_EQ(data, std::vector<uint16_t>{0x1234});
    EXPECT_FALSE(conv2d_example::MakeFloat16Twos({std::numeric_limits<int64_t>::max(), 2}, data));
    EXPECT_EQ(data, std::vector<uint16_t>{0x1234});
}
