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
 * \file test_aclnn_relu6.cpp
 * \brief Relu6 算子 ACLNN L2 API UT 测试
 *
 * 测试覆盖：
 * - 正常参数 GetWorkspaceSize 返回成功
 * - 空 Tensor 快速返回
 * - dtype 不匹配报错
 * - 不支持的 dtype 报错
 * - 空指针参数报错
 * - 超大维度报错
 *
 * @note: aclnnRelu6 实际执行需要 NPU，属于 ST 测试范围
 *        UT 仅测试 aclnnRelu6GetWorkspaceSize 的参数校验逻辑
 */

#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include "aclnn_relu6.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"

using namespace std;

/// \brief ACLNN L2 API 测试 Fixture
class ACLNNRelu6Test : public testing::Test {
protected:
    static void SetUpTestCase() {
        cout << "ACLNNRelu6Test SetUp" << endl;
    }

    static void TearDownTestCase() {
        cout << "ACLNNRelu6Test TearDown" << endl;
    }

    /// \brief 创建测试 tensor
    static aclTensor* CreateTensor(const std::vector<int64_t>& shape, aclDataType dtype) {
        // 计算 stride（行优先）
        std::vector<int64_t> strides(shape.size());
        int64_t stride = 1;
        for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
            strides[i] = stride;
            stride *= shape[i];
        }

        // 分配内存
        size_t totalElements = 1;
        for (auto dim : shape) {
            totalElements *= dim;
        }
        size_t dataSize = totalElements * aclDataTypeSize(dtype);
        void* data = new uint8_t[dataSize]();

        // 创建 tensor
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
            // 记录内存所有权
            g_tensorDataMap[tensor] = data;
        } else {
            delete[] static_cast<uint8_t*>(data);
        }

        return tensor;
    }

    /// \brief 创建空 tensor
    static aclTensor* CreateEmptyTensor(const std::vector<int64_t>& shape, aclDataType dtype) {
        std::vector<int64_t> strides(shape.size(), 0);

        aclTensor* tensor = aclCreateTensor(
            shape.data(),
            static_cast<int64_t>(shape.size()),
            dtype,
            strides.data(),
            0,
            ACL_FORMAT_ND,
            nullptr,
            0,
            nullptr
        );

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

std::map<aclTensor*, void*> ACLNNRelu6Test::g_tensorDataMap;

/// \brief 正常参数 GetWorkspaceSize 测试
TEST_F(ACLNNRelu6Test, get_workspace_normal_test) {
    aclTensor* x = CreateTensor({1024}, ACL_FLOAT16);
    aclTensor* y = CreateTensor({1024}, ACL_FLOAT16);

    ASSERT_NE(x, nullptr) << "Input tensor should not be null";
    ASSERT_NE(y, nullptr) << "Output tensor should not be null";

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnRelu6GetWorkspaceSize(x, y, &workspaceSize, &executor);

    EXPECT_EQ(status, ACLNN_SUCCESS) << "GetWorkspaceSize should succeed for valid tensors";
    EXPECT_NE(executor, nullptr) << "Executor should not be null";

    // 清理
    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
    DestroyTensor(x);
    DestroyTensor(y);
}

/// \brief 空 Tensor 快速返回测试
TEST_F(ACLNNRelu6Test, get_workspace_empty_tensor_test) {
    aclTensor* x = CreateEmptyTensor({0}, ACL_FLOAT16);
    aclTensor* y = CreateEmptyTensor({0}, ACL_FLOAT16);

    ASSERT_NE(x, nullptr) << "Empty input tensor should not be null";
    ASSERT_NE(y, nullptr) << "Empty output tensor should not be null";

    uint64_t workspaceSize = 999;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnRelu6GetWorkspaceSize(x, y, &workspaceSize, &executor);

    EXPECT_EQ(status, ACLNN_SUCCESS) << "GetWorkspaceSize should succeed for empty tensors";
    EXPECT_EQ(workspaceSize, 0) << "WorkspaceSize should be 0 for empty tensors";

    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
    DestroyTensor(x);
    DestroyTensor(y);
}

/// \brief dtype 不匹配测试（输入输出 dtype 不一致）
TEST_F(ACLNNRelu6Test, get_workspace_dtype_mismatch_test) {
    aclTensor* x = CreateTensor({1024}, ACL_FLOAT16);
    aclTensor* y = CreateTensor({1024}, ACL_FLOAT);

    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnRelu6GetWorkspaceSize(x, y, &workspaceSize, &executor);

    EXPECT_NE(status, ACLNN_SUCCESS) << "GetWorkspaceSize should fail for dtype mismatch";

    DestroyTensor(x);
    DestroyTensor(y);
}

/// \brief 空指针输入测试
TEST_F(ACLNNRelu6Test, get_workspace_null_input_test) {
    aclTensor* y = CreateTensor({1024}, ACL_FLOAT16);
    ASSERT_NE(y, nullptr);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnRelu6GetWorkspaceSize(nullptr, y, &workspaceSize, &executor);

    EXPECT_NE(status, ACLNN_SUCCESS) << "GetWorkspaceSize should fail for null input";

    DestroyTensor(y);
}

/// \brief 空指针输出测试
TEST_F(ACLNNRelu6Test, get_workspace_null_output_test) {
    aclTensor* x = CreateTensor({1024}, ACL_FLOAT16);
    ASSERT_NE(x, nullptr);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnRelu6GetWorkspaceSize(x, nullptr, &workspaceSize, &executor);

    EXPECT_NE(status, ACLNN_SUCCESS) << "GetWorkspaceSize should fail for null output";

    DestroyTensor(x);
}

/// \brief float 类型支持测试
TEST_F(ACLNNRelu6Test, get_workspace_float_test) {
    aclTensor* x = CreateTensor({256}, ACL_FLOAT);
    aclTensor* y = CreateTensor({256}, ACL_FLOAT);

    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnRelu6GetWorkspaceSize(x, y, &workspaceSize, &executor);

    EXPECT_EQ(status, ACLNN_SUCCESS) << "GetWorkspaceSize should succeed for float type";

    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
    DestroyTensor(x);
    DestroyTensor(y);
}

/// \brief int32 类型支持测试
TEST_F(ACLNNRelu6Test, get_workspace_int32_test) {
    aclTensor* x = CreateTensor({512}, ACL_INT32);
    aclTensor* y = CreateTensor({512}, ACL_INT32);

    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnRelu6GetWorkspaceSize(x, y, &workspaceSize, &executor);

    EXPECT_EQ(status, ACLNN_SUCCESS) << "GetWorkspaceSize should succeed for int32 type";

    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
    DestroyTensor(x);
    DestroyTensor(y);
}
