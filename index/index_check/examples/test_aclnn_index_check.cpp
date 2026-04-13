/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_index_check.h"

int32_t main(int32_t argc, char* argv[])
{
    // 初始化 ACL
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclInit failed, ret = " << ret << std::endl;
        return 1;
    }

    // 设置 device
    int32_t deviceId = 0;
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtSetDevice failed, ret = " << ret << std::endl;
        aclFinalize();
        return 1;
    }

    // 创建 context
    aclrtContext context;
    ret = aclrtCreateContext(&context, deviceId);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtCreateContext failed, ret = " << ret << std::endl;
        aclrtResetDevice(deviceId);
        aclFinalize();
        return 1;
    }

    // 创建 stream
    aclrtStream stream;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtCreateStream failed, ret = " << ret << std::endl;
        aclrtDestroyContext(context);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return 1;
    }

    // 测试 1: 正常索引
    {
        std::cout << "\n=== Test 1: Valid indices ===" << std::endl;
        
        // 创建 self tensor (shape: [3, 4])
        std::vector<int64_t> selfShape = {3, 4};
        int64_t selfNumel = 3 * 4;
        std::vector<float> selfData(selfNumel, 1.0f);
        
        aclTensor* self = nullptr;
        aclTensorList* indices = nullptr;
        
        // 创建 self tensor
        aclTensorDesc* selfDesc = aclCreateTensorDesc(ACL_FLOAT, selfShape.size(), selfShape.data(), ACL_FORMAT_ND);
        aclDataBuffer* selfDataBuffer = aclCreateDataBuffer(selfData.data(), selfNumel * sizeof(float));
        self = aclCreateTensor(selfDesc, selfDataBuffer);
        
        // 创建 indices tensor list
        std::vector<aclTensor*> indexTensors;
        
        // 第一个索引 tensor (对应维度 0)
        std::vector<int64_t> idx0Shape = {2};
        std::vector<int64_t> idx0Data = {0, 1};  // 有效索引
        aclTensorDesc* idx0Desc = aclCreateTensorDesc(ACL_INT64, idx0Shape.size(), idx0Shape.data(), ACL_FORMAT_ND);
        aclDataBuffer* idx0DataBuffer = aclCreateDataBuffer(idx0Data.data(), 2 * sizeof(int64_t));
        aclTensor* idx0 = aclCreateTensor(idx0Desc, idx0DataBuffer);
        indexTensors.push_back(idx0);
        
        // 第二个索引 tensor (对应维度 1)
        std::vector<int64_t> idx1Shape = {2};
        std::vector<int64_t> idx1Data = {2, 3};  // 有效索引
        aclTensorDesc* idx1Desc = aclCreateTensorDesc(ACL_INT64, idx1Shape.size(), idx1Shape.data(), ACL_FORMAT_ND);
        aclDataBuffer* idx1DataBuffer = aclCreateDataBuffer(idx1Data.data(), 2 * sizeof(int64_t));
        aclTensor* idx1 = aclCreateTensor(idx1Desc, idx1DataBuffer);
        indexTensors.push_back(idx1);
        
        // 创建 tensor list
        indices = aclCreateTensorList(indexTensors.data(), indexTensors.size());
        
        // 调用 IndexCheck
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        
        ret = aclnnIndexCheckGetWorkspaceSize(self, indices, &workspaceSize, &executor);
        if (ret != ACL_SUCCESS) {
            std::cout << "aclnnIndexCheckGetWorkspaceSize failed, ret = " << ret << std::endl;
        } else {
            void* workspace = nullptr;
            if (workspaceSize > 0) {
                aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            }
            
            ret = aclnnIndexCheck(workspace, workspaceSize, executor, stream);
            if (ret != ACL_SUCCESS) {
                std::cout << "aclnnIndexCheck failed, ret = " << ret << std::endl;
            } else {
                std::cout << "Test 1 passed: Valid indices check succeeded" << std::endl;
            }
            
            if (workspace != nullptr) {
                aclrtFree(workspace);
            }
        }
        
        // 清理资源
        aclDestroyTensorList(indices);
        aclDestroyTensor(idx0);
        aclDestroyTensor(idx1);
        aclDestroyTensor(self);
        aclDestroyDataBuffer(selfDataBuffer);
        aclDestroyDataBuffer(idx0DataBuffer);
        aclDestroyDataBuffer(idx1DataBuffer);
        aclDestroyTensorDesc(selfDesc);
        aclDestroyTensorDesc(idx0Desc);
        aclDestroyTensorDesc(idx1Desc);
    }

    // 测试 2: 负数索引
    {
        std::cout << "\n=== Test 2: Negative indices ===" << std::endl;
        
        // 创建 self tensor (shape: [3, 4])
        std::vector<int64_t> selfShape = {3, 4};
        int64_t selfNumel = 3 * 4;
        std::vector<float> selfData(selfNumel, 1.0f);
        
        aclTensor* self = nullptr;
        aclTensorList* indices = nullptr;
        
        // 创建 self tensor
        aclTensorDesc* selfDesc = aclCreateTensorDesc(ACL_FLOAT, selfShape.size(), selfShape.data(), ACL_FORMAT_ND);
        aclDataBuffer* selfDataBuffer = aclCreateDataBuffer(selfData.data(), selfNumel * sizeof(float));
        self = aclCreateTensor(selfDesc, selfDataBuffer);
        
        // 创建 indices tensor list
        std::vector<aclTensor*> indexTensors;
        
        // 第一个索引 tensor (对应维度 0)
        std::vector<int64_t> idx0Shape = {2};
        std::vector<int64_t> idx0Data = {-1, -2};  // 负数索引，应该转换为 2 和 1
        aclTensorDesc* idx0Desc = aclCreateTensorDesc(ACL_INT64, idx0Shape.size(), idx0Shape.data(), ACL_FORMAT_ND);
        aclDataBuffer* idx0DataBuffer = aclCreateDataBuffer(idx0Data.data(), 2 * sizeof(int64_t));
        aclTensor* idx0 = aclCreateTensor(idx0Desc, idx0DataBuffer);
        indexTensors.push_back(idx0);
        
        // 第二个索引 tensor (对应维度 1)
        std::vector<int64_t> idx1Shape = {2};
        std::vector<int64_t> idx1Data = {-1, -2};  // 负数索引，应该转换为 3 和 2
        aclTensorDesc* idx1Desc = aclCreateTensorDesc(ACL_INT64, idx1Shape.size(), idx1Shape.data(), ACL_FORMAT_ND);
        aclDataBuffer* idx1DataBuffer = aclCreateDataBuffer(idx1Data.data(), 2 * sizeof(int64_t));
        aclTensor* idx1 = aclCreateTensor(idx1Desc, idx1DataBuffer);
        indexTensors.push_back(idx1);
        
        // 创建 tensor list
        indices = aclCreateTensorList(indexTensors.data(), indexTensors.size());
        
        // 调用 IndexCheck
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        
        ret = aclnnIndexCheckGetWorkspaceSize(self, indices, &workspaceSize, &executor);
        if (ret != ACL_SUCCESS) {
            std::cout << "aclnnIndexCheckGetWorkspaceSize failed, ret = " << ret << std::endl;
        } else {
            void* workspace = nullptr;
            if (workspaceSize > 0) {
                aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            }
            
            ret = aclnnIndexCheck(workspace, workspaceSize, executor, stream);
            if (ret != ACL_SUCCESS) {
                std::cout << "aclnnIndexCheck failed, ret = " << ret << std::endl;
            } else {
                std::cout << "Test 2 passed: Negative indices check succeeded" << std::endl;
            }
            
            if (workspace != nullptr) {
                aclrtFree(workspace);
            }
        }
        
        // 清理资源
        aclDestroyTensorList(indices);
        aclDestroyTensor(idx0);
        aclDestroyTensor(idx1);
        aclDestroyTensor(self);
        aclDestroyDataBuffer(selfDataBuffer);
        aclDestroyDataBuffer(idx0DataBuffer);
        aclDestroyDataBuffer(idx1DataBuffer);
        aclDestroyTensorDesc(selfDesc);
        aclDestroyTensorDesc(idx0Desc);
        aclDestroyTensorDesc(idx1Desc);
    }

    // 测试 3: 越界索引 (预期会报错)
    {
        std::cout << "\n=== Test 3: Out of bounds indices (expect error) ===" << std::endl;
        
        // 创建 self tensor (shape: [3, 4])
        std::vector<int64_t> selfShape = {3, 4};
        int64_t selfNumel = 3 * 4;
        std::vector<float> selfData(selfNumel, 1.0f);
        
        aclTensor* self = nullptr;
        aclTensorList* indices = nullptr;
        
        // 创建 self tensor
        aclTensorDesc* selfDesc = aclCreateTensorDesc(ACL_FLOAT, selfShape.size(), selfShape.data(), ACL_FORMAT_ND);
        aclDataBuffer* selfDataBuffer = aclCreateDataBuffer(selfData.data(), selfNumel * sizeof(float));
        self = aclCreateTensor(selfDesc, selfDataBuffer);
        
        // 创建 indices tensor list
        std::vector<aclTensor*> indexTensors;
        
        // 第一个索引 tensor (对应维度 0)
        std::vector<int64_t> idx0Shape = {2};
        std::vector<int64_t> idx0Data = {0, 5};  // 5 越界了 (维度 0 的大小是 3)
        aclTensorDesc* idx0Desc = aclCreateTensorDesc(ACL_INT64, idx0Shape.size(), idx0Shape.data(), ACL_FORMAT_ND);
        aclDataBuffer* idx0DataBuffer = aclCreateDataBuffer(idx0Data.data(), 2 * sizeof(int64_t));
        aclTensor* idx0 = aclCreateTensor(idx0Desc, idx0DataBuffer);
        indexTensors.push_back(idx0);
        
        // 第二个索引 tensor (对应维度 1)
        std::vector<int64_t> idx1Shape = {2};
        std::vector<int64_t> idx1Data = {2, 3};  // 有效索引
        aclTensorDesc* idx1Desc = aclCreateTensorDesc(ACL_INT64, idx1Shape.size(), idx1Shape.data(), ACL_FORMAT_ND);
        aclDataBuffer* idx1DataBuffer = aclCreateDataBuffer(idx1Data.data(), 2 * sizeof(int64_t));
        aclTensor* idx1 = aclCreateTensor(idx1Desc, idx1DataBuffer);
        indexTensors.push_back(idx1);
        
        // 创建 tensor list
        indices = aclCreateTensorList(indexTensors.data(), indexTensors.size());
        
        // 调用 IndexCheck
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        
        ret = aclnnIndexCheckGetWorkspaceSize(self, indices, &workspaceSize, &executor);
        if (ret != ACL_SUCCESS) {
            std::cout << "aclnnIndexCheckGetWorkspaceSize failed, ret = " << ret << std::endl;
        } else {
            void* workspace = nullptr;
            if (workspaceSize > 0) {
                aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            }
            
            ret = aclnnIndexCheck(workspace, workspaceSize, executor, stream);
            if (ret != ACL_SUCCESS) {
                std::cout << "Test 3 passed: Out of bounds index detected as expected" << std::endl;
            } else {
                std::cout << "Test 3 failed: Out of bounds index not detected" << std::endl;
            }
            
            if (workspace != nullptr) {
                aclrtFree(workspace);
            }
        }
        
        // 清理资源
        aclDestroyTensorList(indices);
        aclDestroyTensor(idx0);
        aclDestroyTensor(idx1);
        aclDestroyTensor(self);
        aclDestroyDataBuffer(selfDataBuffer);
        aclDestroyDataBuffer(idx0DataBuffer);
        aclDestroyDataBuffer(idx1DataBuffer);
        aclDestroyTensorDesc(selfDesc);
        aclDestroyTensorDesc(idx0Desc);
        aclDestroyTensorDesc(idx1Desc);
    }

    // 清理 ACL 资源
    aclrtDestroyStream(stream);
    aclrtDestroyContext(context);
    aclrtResetDevice(deviceId);
    aclFinalize();

    std::cout << "\nAll tests completed!" << std::endl;
    return 0;
}
