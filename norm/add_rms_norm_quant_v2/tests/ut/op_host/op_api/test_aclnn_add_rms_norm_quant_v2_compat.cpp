/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <tuple>
#include <vector>
#include "gtest/gtest.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"
#include "../../../../op_host/op_api/aclnn_add_rms_norm_quant_v2.h"

using ScalarCompatibilityParam = std::tuple<op::SocVersion, aclDataType, bool, bool>;
class AddRmsNormQuantV2ScalarCompatibility : public testing::TestWithParam<ScalarCompatibilityParam> {};

TEST_P(AddRmsNormQuantV2ScalarCompatibility, PreservesLegacyScalarOutputCombinations)
{
    const auto soc = std::get<0>(GetParam());
    const auto dtype = std::get<1>(GetParam());
    const bool gammaAlias = std::get<2>(GetParam());
    const bool resOnly = std::get<3>(GetParam());
    op::SocVersionManager versionManager(soc);
    const std::vector<int64_t> gammaShape = gammaAlias ? std::vector<int64_t>{1, 64} : std::vector<int64_t>{64};
    auto x1 = TensorDesc({2, 64}, dtype, ACL_FORMAT_ND);
    auto x2 = TensorDesc({2, 64}, dtype, ACL_FORMAT_ND);
    auto gamma = TensorDesc(gammaShape, dtype, ACL_FORMAT_ND);
    auto beta = TensorDesc(gammaShape, dtype, ACL_FORMAT_ND);
    auto scales = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto zeroPoints = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND);
    auto y1 = TensorDesc({2, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto y2 = TensorDesc({2, 64}, ACL_INT8, ACL_FORMAT_ND);
    auto xOut = TensorDesc({2, 64}, dtype, ACL_FORMAT_ND);
    auto resOut = TensorDesc({2, 64}, dtype, ACL_FORMAT_ND);
    aclTensor* betaPtr = resOnly ? nullptr : beta.ToAclTypeRawPtr();
    aclTensor* xPtr = resOnly ? nullptr : xOut.ToAclTypeRawPtr();
    aclTensor* resPtr = resOnly ? resOut.ToAclTypeRawPtr() : nullptr;
    auto ut = OP_API_UT(
        aclnnAddRmsNormQuantV2,
        INPUT(x1, x2, gamma, scales, (aclTensor*)nullptr, zeroPoints, (aclTensor*)nullptr, betaPtr, -1L, 1e-6, true),
        OUTPUT(y1, y2, xPtr, resPtr));
    uint64_t workspace = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace), ACLNN_SUCCESS);
}

INSTANTIATE_TEST_SUITE_P(BaselineAndRegbase, AddRmsNormQuantV2ScalarCompatibility,
                         testing::Combine(testing::Values(op::SocVersion::ASCEND910B, op::SocVersion::ASCEND950),
                                          testing::Values(ACL_FLOAT16, ACL_BF16), testing::Bool(), testing::Bool()));
