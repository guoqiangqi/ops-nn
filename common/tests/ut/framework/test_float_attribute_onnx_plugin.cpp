/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

#include "plugin_util.h"

namespace {
uint32_t FloatBits(float value)
{
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value), "Expected a 32-bit float");
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

void ExpectFloatBits(const char* text, uint32_t expected_bits)
{
    SCOPED_TRACE(text);
    float value = 123.75f;
    ASSERT_TRUE(domi::StrToFloat(text, value));
    EXPECT_EQ(FloatBits(value), expected_bits);
}

void ExpectRejectedWithoutChangingOutput(const char* text)
{
    SCOPED_TRACE(text);
    float value = 123.75f;
    const uint32_t original_bits = FloatBits(value);
    EXPECT_FALSE(domi::StrToFloat(text, value));
    EXPECT_EQ(FloatBits(value), original_bits);
}

class RestoreRoundingMode {
public:
    RestoreRoundingMode() : saved_mode_(std::fegetround()) {}
    ~RestoreRoundingMode() { std::fesetround(saved_mode_); }

private:
    int saved_mode_;
};
} // namespace

TEST(OnnxFloatAttributePluginTest, PreservePositiveSubnormalBits)
{
    RestoreRoundingMode restore;
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
    ExpectFloatBits("1.401298464324817070923729583289916131280e-45", 0x00000001U);
    ExpectFloatBits("1e-40", 0x000116c2U);
    ExpectFloatBits("5.87747175411143753984368268611122838909e-39", 0x00400000U);
    ExpectFloatBits("1.175494210692441075487029444849287348827e-38", 0x007fffffU);
}

TEST(OnnxFloatAttributePluginTest, PreserveNegativeSubnormalBits)
{
    RestoreRoundingMode restore;
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
    ExpectFloatBits("-1.401298464324817070923729583289916131280e-45", 0x80000001U);
    ExpectFloatBits("-1e-40", 0x800116c2U);
    ExpectFloatBits("-5.87747175411143753984368268611122838909e-39", 0x80400000U);
    ExpectFloatBits("-1.175494210692441075487029444849287348827e-38", 0x807fffffU);
}

TEST(OnnxFloatAttributePluginTest, PreserveNormalBoundaryBits)
{
    RestoreRoundingMode restore;
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
    ExpectFloatBits("0x1p-126", 0x00800000U);
    ExpectFloatBits("-0x1p-126", 0x80800000U);
    ExpectFloatBits("3.40282346638528859811704183484516925440e38", 0x7f7fffffU);
    ExpectFloatBits("-3.40282346638528859811704183484516925440e38", 0xff7fffffU);
    ExpectFloatBits("1.00000011920928955078125", 0x3f800001U);
}

TEST(OnnxFloatAttributePluginTest, PreserveSignedZeroBits)
{
    ExpectFloatBits("0", 0x00000000U);
    ExpectFloatBits("-0", 0x80000000U);
}

TEST(OnnxFloatAttributePluginTest, RejectInvalidTextWithoutChangingOutput)
{
    for (const char* text : {"", " ", "invalid", "1.0suffix", "1.0 "}) {
        ExpectRejectedWithoutChangingOutput(text);
    }
}

TEST(OnnxFloatAttributePluginTest, RejectOverflowWithoutChangingOutput)
{
    ExpectRejectedWithoutChangingOutput("1e100");
    ExpectRejectedWithoutChangingOutput("-1e100");
}

TEST(OnnxFloatAttributePluginTest, RejectUnderflowToZeroWithoutChangingOutput)
{
    RestoreRoundingMode restore;
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
    ExpectRejectedWithoutChangingOutput("1e-100");
    ExpectRejectedWithoutChangingOutput("-1e-100");
}

TEST(OnnxFloatAttributePluginTest, RejectDirectedOverflowToFiniteMaximum)
{
    RestoreRoundingMode restore;
    ASSERT_EQ(std::fesetround(FE_DOWNWARD), 0);
    ExpectRejectedWithoutChangingOutput("1e100");
    ASSERT_EQ(std::fesetround(FE_UPWARD), 0);
    ExpectRejectedWithoutChangingOutput("-1e100");
}

TEST(OnnxFloatAttributePluginTest, PreserveExistingInfinityAndNanSemantics)
{
    float value = 0.0f;
    ASSERT_TRUE(domi::StrToFloat("inf", value));
    EXPECT_EQ(FloatBits(value), 0x7f800000U);
    ASSERT_TRUE(domi::StrToFloat("-inf", value));
    EXPECT_EQ(FloatBits(value), 0xff800000U);
    ASSERT_TRUE(domi::StrToFloat("nan", value));
    EXPECT_TRUE(std::isnan(value));
}
