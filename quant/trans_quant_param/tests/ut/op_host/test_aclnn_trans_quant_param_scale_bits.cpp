/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cstdint>
#include <vector>
#include "gtest/gtest.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "opdev/platform.h"
#include "../../../op_host/op_api/aclnn_trans_quant_param.h"

#include <cstring>
#include <cstdlib>
#include <memory>

using namespace op;
using namespace std;

TEST(TransQuantScaleBits, MasksReservedBitsAndPreservesOffset)
{
    const vector<float> scale = {0.5f, 0.501f, 0.502f, -0.501f, 1.1f};
    uint64_t* raw = nullptr;
    uint64_t size = 0;
    ASSERT_EQ(aclnnTransQuantParam(scale.data(), scale.size(), nullptr, 0, &raw, &size), ACLNN_SUCCESS);
    std::unique_ptr<uint64_t, decltype(&free)> output(raw, &free);
    ASSERT_NE(output.get(), nullptr);
    ASSERT_EQ(size, 16U);
    for (size_t i = 0; i < scale.size(); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &scale[i], sizeof(bits));
        EXPECT_EQ(output.get()[i], (uint64_t{bits} & 0xffffe000ULL) | (uint64_t{1} << 46));
        EXPECT_EQ(output.get()[i] & 0x1fffULL, 0U);
    }
    for (size_t i = scale.size(); i < size; ++i) {
        EXPECT_EQ(output.get()[i], 0U);
    }
    const vector<float> offset = {0.0f, 1.0f, -1.0f, 255.0f, -256.0f};
    ASSERT_EQ(aclnnTransQuantParam(scale.data(), scale.size(), offset.data(), offset.size(), &raw, &size),
              ACLNN_SUCCESS);
    std::unique_ptr<uint64_t, decltype(&free)> withOffset(raw, &free);
    ASSERT_NE(withOffset.get(), nullptr);
    for (size_t i = 0; i < scale.size(); ++i) {
        const uint64_t offsetBits = (static_cast<uint64_t>(static_cast<int>(offset[i])) & 0x1ffULL) << 37;
        EXPECT_EQ(withOffset.get()[i], (output.get()[i] & 0x4000ffffffffULL) | offsetBits);
        EXPECT_EQ(withOffset.get()[i] & 0x1fffULL, 0U);
    }
}
TEST(TransQuantScaleBits, AlignedSingleScaleControl)
{
    float scale = 0.5f;
    uint64_t* raw = nullptr;
    uint64_t size = 0;
    ASSERT_EQ(aclnnTransQuantParam(&scale, 1, nullptr, 0, &raw, &size), ACLNN_SUCCESS);
    std::unique_ptr<uint64_t, decltype(&free)> output(raw, &free);
    ASSERT_NE(output.get(), nullptr);
    ASSERT_EQ(size, 1U);
    EXPECT_EQ(output.get()[0], 0x40003f000000ULL);
}
