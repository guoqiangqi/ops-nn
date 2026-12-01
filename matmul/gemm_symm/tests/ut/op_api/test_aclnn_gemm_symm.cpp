/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <gtest/gtest.h>

#include "../../../op_api/aclnn_gemm_symm.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/op_errno.h"
#include "opdev/platform.h"

TEST(GemmSymmApiTest, RejectKAboveInt32Max)
{
    op::SocVersionManager socVersionManager(op::SocVersion::ASCEND950);
    const auto c = TensorDesc({1, 1}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    const auto y = TensorDesc({1, 1}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();

    for (const int64_t k : {static_cast<int64_t>(INT32_MAX) + 1, int64_t{1} << 32}) {
        const auto a = TensorDesc({1, k}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        const auto b = TensorDesc({k, 1}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;

        EXPECT_EQ(aclnnGemmSymmGetWorkspaceSize(a.get(), b.get(), c.get(), y.get(), nullptr, nullptr, false,
                                              false, "full", 0, &workspaceSize, &executor),
                  ACLNN_ERR_PARAM_INVALID) << "k=" << k;
        EXPECT_EQ(executor, nullptr);
    }
}
