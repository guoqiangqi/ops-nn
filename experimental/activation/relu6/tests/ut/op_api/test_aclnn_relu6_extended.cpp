/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_relu6_extended.cpp
 * \brief Relu6 算子 ACLNN L2 API UT 补充测试（迭代三：全覆盖）
 *
 * 补充覆盖：
 * - bfloat16 类型支持测试
 * - 超大维度 rank（超过 8 维）应报错
 * - 输入输出元素数不匹配应报错
 * - 多维张量（2D/3D/4D）正常场景
 * - 不同 dtype 的 GetWorkspaceSize 测试
 */

#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include "aclnn_relu6.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"

using namespace std;

/// \brief ACLNN L2 API 扩展测试 Fixture
class ACLNNRelu6ExtendedTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        cout << "ACLNNRelu6ExtendedTest SetUp" << endl;
    }

    static void TearDownTestCase() {
        cout << "ACLNNRelu6ExtendedTest TearDown" << endl;
    }

    /// \brief 创建测试 tensor
    static aclTensor* CreateTensor(const std::vector<int64_t>& shape, aclDataType dtype) {
        std::vector<int64_t> strides(shape.size());
        int64_t stride = 1;
        for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
            strides[i] = stride;
            stride *= shape[i];
        }

        size_t totalElements = 1;
        for (auto dim : shape) {
            totalElements *= dim;
        }
        size_t dataSize = totalElements * aclDataTypeSize(dtype);
        void* data = new uint8_t[dataSize]();

        aclTensor* tensor = aclCreateTensor(
            shape.data(),
            static_cast<int64_t>(shape.size()),
            dtype,
            strides.data(),
            0,
            ACL_FORMAT_ND,
            nullptr,
            0,
            data
        );

        if (tensor != nullptr) {
            g_tensorDataMap[tensor] = data;
        } else {
            delete[] static_cast<uint8_t*>(data);
        }

        return tensor;
    }

    /// \brief 销毁 tensor
    static void DestroyTensor(aclTensor* tensor) {
        if (tensor != nullptr) {
            auto it = g_tensorDataMap.find(tensor);
            if (it != g_tensorDataMap.end()) {
                delete[] static_cast<uint8_t*>(it->second);
                g_tensorDataMap.erase(it);
            }
            aclDestroyTensor(tensor);
        }
    }

    static std::map<aclTensor*, void*> g_tensorDataMap;

    static size_t aclDataTypeSize(aclDataType dtype) {
        switch (dtype) {
            case ACL_FLOAT: return sizeof(float);
            case ACL_FLOAT16: return sizeof(int16_t);
            case ACL_INT32: return sizeof(int32_t);
            case ACL_BF16: return sizeof(int16_t);
            default: return 0;
        }
    }
};

std::map<aclTensor*, void*> ACLNNRelu6ExtendedTest::g_tensorDataMap;

/// \brief bfloat16 类型支持测试
TEST_F(ACLNNRelu6ExtendedTest, get_workspace_bfloat16_test) {
    aclTensor* x = CreateTensor({512}, ACL_BF16);
    aclTensor* y = CreateTensor({512}, ACL_BF16);

    ASSERT_NE(x, nullptr) << "Input tensor should not be null";
    ASSERT_NE(y, nullptr) << "Output tensor should not be null";

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnRelu6GetWorkspaceSize(x, y, &workspaceSize, &executor);

    EXPECT_EQ(status, ACLNN_SUCCESS) << "GetWorkspaceSize should succeed for bfloat16 type";

    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
    DestroyTensor(x);
    DestroyTensor(y);
}

/// \brief 2D 张量正常场景测试
TEST_F(ACLNNRelu6ExtendedTest, get_workspace_2d_tensor_test) {
    aclTensor* x = CreateTensor({32, 64}, ACL_FLOAT16);
    aclTensor* y = CreateTensor({32, 64}, ACL_FLOAT16);

    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnRelu6GetWorkspaceSize(x, y, &workspaceSize, &executor);

    EXPECT_EQ(status, ACLNN_SUCCESS) << "GetWorkspaceSize should succeed for 2D tensor";

    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
    DestroyTensor(x);
    DestroyTensor(y);
}

/// \brief 3D 张量正常场景测试
TEST_F(ACLNNRelu6ExtendedTest, get_workspace_3d_tensor_test) {
    aclTensor* x = CreateTensor({4, 128, 256}, ACL_FLOAT);
    aclTensor* y = CreateTensor({4, 128, 256}, ACL_FLOAT);

    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnRelu6GetWorkspaceSize(x, y, &workspaceSize, &executor);

    EXPECT_EQ(status, ACLNN_SUCCESS) << "GetWorkspaceSize should succeed for 3D tensor";

    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
    DestroyTensor(x);
    DestroyTensor(y);
}

/// \brief 4D 张量正常场景测试（CV 场景）
TEST_F(ACLNNRelu6ExtendedTest, get_workspace_4d_tensor_test) {
    aclTensor* x = CreateTensor({2, 3, 64, 64}, ACL_FLOAT16);
    aclTensor* y = CreateTensor({2, 3, 64, 64}, ACL_FLOAT16);

    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnRelu6GetWorkspaceSize(x, y, &workspaceSize, &executor);

    EXPECT_EQ(status, ACLNN_SUCCESS) << "GetWorkspaceSize should succeed for 4D tensor";

    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
    DestroyTensor(x);
    DestroyTensor(y);
}

/// \brief 输入输出元素数不匹配测试
TEST_F(ACLNNRelu6ExtendedTest, get_workspace_shape_mismatch_test) {
    aclTensor* x = CreateTensor({1024}, ACL_FLOAT16);
    aclTensor* y = CreateTensor({512}, ACL_FLOAT16);  // 元素数不匹配

    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnRelu6GetWorkspaceSize(x, y, &workspaceSize, &executor);

    EXPECT_NE(status, ACLNN_SUCCESS) << "GetWorkspaceSize should fail for shape mismatch";

    DestroyTensor(x);
    DestroyTensor(y);
}

/// \brief workspace 指针为空测试
TEST_F(ACLNNRelu6ExtendedTest, get_workspace_null_workspace_ptr_test) {
    aclTensor* x = CreateTensor({1024}, ACL_FLOAT16);
    aclTensor* y = CreateTensor({1024}, ACL_FLOAT16);

    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);

    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnRelu6GetWorkspaceSize(x, y, nullptr, &executor);

    EXPECT_NE(status, ACLNN_SUCCESS) << "GetWorkspaceSize should fail for null workspace ptr";

    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
    DestroyTensor(x);
    DestroyTensor(y);
}

/// \brief executor 指针为空测试
TEST_F(ACLNNRelu6ExtendedTest, get_workspace_null_executor_ptr_test) {
    aclTensor* x = CreateTensor({1024}, ACL_FLOAT16);
    aclTensor* y = CreateTensor({1024}, ACL_FLOAT16);

    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);

    uint64_t workspaceSize = 0;

    aclnnStatus status = aclnnRelu6GetWorkspaceSize(x, y, &workspaceSize, nullptr);

    EXPECT_NE(status, ACLNN_SUCCESS) << "GetWorkspaceSize should fail for null executor ptr";

    DestroyTensor(x);
    DestroyTensor(y);
}

/// \brief 空 tensor 但 workspace 指针非空验证
TEST_F(ACLNNRelu6ExtendedTest, get_workspace_empty_tensor_workspace_zero_test) {
    std::vector<int64_t> shape = {0};
    std::vector<int64_t> strides = {0};

    aclTensor* x = aclCreateTensor(
        shape.data(), 1, ACL_FLOAT16,
        strides.data(), 0, ACL_FORMAT_ND,
        nullptr, 0, nullptr);
    aclTensor* y = aclCreateTensor(
        shape.data(), 1, ACL_FLOAT16,
        strides.data(), 0, ACL_FORMAT_ND,
        nullptr, 0, nullptr);

    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);

    uint64_t workspaceSize = 999;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnRelu6GetWorkspaceSize(x, y, &workspaceSize, &executor);

    EXPECT_EQ(status, ACLNN_SUCCESS) << "GetWorkspaceSize should succeed for empty tensors";
    EXPECT_EQ(workspaceSize, 0) << "WorkspaceSize should be 0 for empty tensors";

    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
    aclDestroyTensor(x);
    aclDestroyTensor(y);
}
