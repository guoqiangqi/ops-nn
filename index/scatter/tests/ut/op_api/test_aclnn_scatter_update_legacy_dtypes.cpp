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
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_scatter_update.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

namespace {
class ScatterLegacyDtypeTest : public testing::TestWithParam<std::tuple<op::SocVersion, aclDataType>> {};

TEST_P(ScatterLegacyDtypeTest, DocumentsLegacyWhitelistWithoutEnablingUint8)
{
    const auto [soc, dtype] = GetParam();
    op::SocVersionManager platform(soc);
    auto data = TensorDesc({2, 4}, dtype, ACL_FORMAT_ND);
    auto indices = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).Value(std::vector<int64_t>{0, 0});
    auto updates = TensorDesc({2, 1}, dtype, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceScatterUpdate, INPUT(data, indices, updates, int64_t{1}), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), dtype == ACL_UINT8 ? ACLNN_ERR_PARAM_INVALID : ACLNN_SUCCESS);
}

INSTANTIATE_TEST_SUITE_P(A2AndA3, ScatterLegacyDtypeTest,
                         testing::Combine(testing::Values(op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93),
                                          testing::Values(ACL_INT8, ACL_FLOAT16, ACL_FLOAT, ACL_INT32, ACL_BF16,
                                                          ACL_UINT8)));
} // namespace
