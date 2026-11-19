/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <array>
#include <string>
#include <float.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "gtest/gtest.h"
#include "../../../../op_host/op_api/aclnn_foreach_log10.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_foreach_log10_test : public testing::Test {
protected:
    void SetUp() override
    {
        auto& errorManager = ErrorManager::GetInstance();
        errorManager.GenWorkStreamIdDefault();
        (void)errorManager.GetRawErrorMessages();
    }

    // The host executor can also emit EE runtime context diagnostics without an NPU.
    static std::vector<ErrorManager::ErrorItem> GetEzErrors()
    {
        std::vector<ErrorManager::ErrorItem> errors;
        for (const auto& error : ErrorManager::GetInstance().GetRawErrorMessages()) {
            if (error.error_id.compare(0, 2, "EZ") == 0) {
                errors.push_back(error);
            }
        }
        return errors;
    }

    static void ExpectError(const char* code)
    {
        const auto errors = GetEzErrors();
        ASSERT_EQ(errors.size(), 1U);
        EXPECT_EQ(errors[0].error_id, code);
    }

    static void SetUpTestCase() { cout << "foreach_log10_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "foreach_log10_test TearDown" << endl; }
};

// 统一入口：只走第一段接口（workspace 计算 + executor 组装），与仓内其它 l2_* 用例口径一致。
static aclnnStatus CallGetWorkspaceSize(const aclTensorList* self, const aclTensorList* out, uint64_t* workspaceSize)
{
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnForeachLog10GetWorkspaceSize(self, const_cast<aclTensorList*>(out), workspaceSize, &executor);
    if (executor != nullptr) {
        delete executor;
    }
    return ret;
}

// support non-contiguous input and output
TEST_F(l2_foreach_log10_test, ascend910B2_foreach_log10_test_non_contiguous)
{
    vector<int64_t> selfDims = {2, 4};
    vector<int64_t> outDims = {2, 4};
    auto x = TensorDesc(selfDims, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2}).ValueRange(0.5, 2.0);
    auto out = TensorDesc(outDims, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2}).Precision(0.001, 0.001);
    auto xList = TensorListDesc({x});
    auto outList = TensorListDesc({out});

    auto ut = OP_API_UT(aclnnForeachLog10, INPUT(xList), OUTPUT(outList));
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
    // 正常路径不得产生任何 EZ 错误码记录
    EXPECT_TRUE(GetEzErrors().empty());
}

// 反向：self 为空指针，由 CheckNotNull 首报 EZ1001。
TEST_F(l2_foreach_log10_test, rejects_null_self)
{
    auto out = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(CallGetWorkspaceSize(nullptr, DescToAclContainer(TensorListDesc({out})), &workspaceSize),
              ACLNN_ERR_PARAM_NULLPTR);
    ExpectError("EZ1001");
}

// 反向：tensor list 内元素为空指针，必须在解引用前被 CheckTensorListNotNull 拦下。
TEST_F(l2_foreach_log10_test, rejects_null_list_member)
{
    const aclTensor* nullEntry[] = {nullptr};
    aclTensorList* selfList = aclCreateTensorList(nullEntry, 1);
    ASSERT_NE(selfList, nullptr);
    auto out = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    uint64_t workspaceSize = 0;
    EXPECT_EQ(CallGetWorkspaceSize(selfList, DescToAclContainer(TensorListDesc({out})), &workspaceSize),
              ACLNN_ERR_PARAM_INVALID);
    ExpectError("EZ1001");
    aclDestroyTensorList(selfList);
}

// 反向：dtype 不在支持列表内。
TEST_F(l2_foreach_log10_test, rejects_unsupported_dtype)
{
    auto x = TensorDesc({2, 4}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 4}, ACL_DOUBLE, ACL_FORMAT_ND);

    uint64_t workspaceSize = 0;
    EXPECT_EQ(CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), DescToAclContainer(TensorListDesc({out})),
                                   &workspaceSize),
              ACLNN_ERR_PARAM_INVALID);
    ExpectError("EZ1001");
}

// 反向：self 与 out 的 view shape 不一致。
TEST_F(l2_foreach_log10_test, rejects_shape_mismatch)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    uint64_t workspaceSize = 0;
    EXPECT_EQ(CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), DescToAclContainer(TensorListDesc({out})),
                                   &workspaceSize),
              ACLNN_ERR_PARAM_INVALID);
    ExpectError("EZ1001");
}

// 反向：私有 format 不支持。
TEST_F(l2_foreach_log10_test, rejects_private_format)
{
    auto x = TensorDesc({1, 2, 4, 4}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ);
    auto out = TensorDesc({1, 2, 4, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    uint64_t workspaceSize = 0;
    EXPECT_EQ(CallGetWorkspaceSize(DescToAclContainer(TensorListDesc({x})), DescToAclContainer(TensorListDesc({out})),
                                   &workspaceSize),
              ACLNN_ERR_PARAM_INVALID);
    ExpectError("EZ1001");
}
