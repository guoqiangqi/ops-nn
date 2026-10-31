/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <tuple>
#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_unique.h"
#include "../../../op_api/aclnn_unique2.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

namespace {
using UniqueDtypeCase = std::tuple<bool, aclDataType, bool, bool>;
class UniqueValueDtypeTest : public testing::TestWithParam<UniqueDtypeCase> {};

TEST_P(UniqueValueDtypeTest, BothApisEnforceOutputTypeBeforeEmptyReturn)
{
    const auto [empty, outputType, returnInverse, returnCounts] = GetParam();
    op::SocVersionManager platform(op::SocVersion::ASCEND910B);
    const std::vector<int64_t> shape = {empty ? 0 : 4};
    auto self = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto values = TensorDesc(shape, outputType, ACL_FORMAT_ND);
    auto inverse = TensorDesc(shape, ACL_INT64, ACL_FORMAT_ND);
    auto counts = TensorDesc(shape, ACL_INT64, ACL_FORMAT_ND);
    // Nonempty positive computation is covered by the existing operator suite;
    // the new controls here also exercise the empty fast path without a kernel.
    const auto expected = outputType == ACL_FLOAT ? ACLNN_SUCCESS : ACLNN_ERR_PARAM_INVALID;
    uint64_t workspaceSize = 0;
    auto unique = OP_API_UT(aclnnUnique, INPUT(self, false, returnInverse), OUTPUT(values, inverse));
    EXPECT_EQ(unique.TestGetWorkspaceSize(&workspaceSize), expected);
    auto unique2 = OP_API_UT(aclnnUnique2, INPUT(self, false, returnInverse, returnCounts),
                             OUTPUT(values, inverse, counts));
    EXPECT_EQ(unique2.TestGetWorkspaceSize(&workspaceSize), expected);
}

INSTANTIATE_TEST_SUITE_P(EmptyAndNonempty, UniqueValueDtypeTest,
                         testing::Combine(testing::Bool(),
                                          testing::Values(ACL_FLOAT, ACL_FLOAT16, ACL_INT32, ACL_COMPLEX64),
                                          testing::Bool(), testing::Bool()));
} // namespace
