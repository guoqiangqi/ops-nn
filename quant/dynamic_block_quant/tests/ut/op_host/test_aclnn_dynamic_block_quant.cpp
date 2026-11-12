/**
 * Copyright (c) 2026 qi-wutu.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <memory>
#include "gtest/gtest.h"
#include "../../../op_host/op_api/aclnn_dynamic_block_quant.h"
#include "../../../op_host/op_api/aclnn_dynamic_block_quant_v2.h"
#include "opdev/op_errno.h"

namespace {
using Shape = std::array<int64_t, 2>;
using Tensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

Tensor MakeTensor(const Shape& shape, aclDataType dtype, const Shape& strides, const Shape& storage)
{
    return Tensor(aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, storage.data(),
                                  storage.size(), nullptr),
                  aclDestroyTensor);
}

void ExpectInvalidOutput(const Tensor& y, const Tensor& scale)
{
    const auto x = MakeTensor({16, 8}, ACL_FLOAT16, {8, 1}, {16, 8});
    ASSERT_NE(x.get(), nullptr);
    ASSERT_NE(y.get(), nullptr);
    ASSERT_NE(scale.get(), nullptr);
    char roundMode[] = "rint";
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    EXPECT_EQ(aclnnDynamicBlockQuantGetWorkspaceSize(x.get(), 0.0, roundMode, ACL_INT8, 1, 128, y.get(), scale.get(),
                                                     &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(aclnnDynamicBlockQuantV2GetWorkspaceSize(x.get(), 0.0, roundMode, ACL_INT8, 1, 128, 0.0, y.get(),
                                                       scale.get(), &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);
}
} // namespace

TEST(DynamicBlockQuantOutputLayout, RejectsStridedY)
{
    ExpectInvalidOutput(MakeTensor({16, 8}, ACL_INT8, {16, 2}, {16, 16}),
                        MakeTensor({16, 1}, ACL_FLOAT, {1, 1}, {16, 1}));
}

TEST(DynamicBlockQuantOutputLayout, RejectsStridedScale)
{
    ExpectInvalidOutput(MakeTensor({16, 8}, ACL_INT8, {8, 1}, {16, 8}),
                        MakeTensor({16, 1}, ACL_FLOAT, {2, 1}, {16, 2}));
}
