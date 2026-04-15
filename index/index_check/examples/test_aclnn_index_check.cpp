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

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // ============================================================
  // Test 1: Valid indices with int64
  // self shape [3, 4], indices: [0], [2]
  // ============================================================
  LOG_PRINT("\n=== Test 1: Valid indices (int64) ===\n");
  {
    std::vector<int64_t> selfShape = {3, 4};
    std::vector<int64_t> indexShape = {1};
    void* selfDeviceAddr = nullptr;
    void* indexOneDeviceAddr = nullptr;
    void* indexTwoDeviceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* indexOne = nullptr;
    aclTensor* indexTwo = nullptr;

    std::vector<float> selfHostData = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<int64_t> indexOneHostData = {0};
    std::vector<int64_t> indexTwoHostData = {2};

    ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indexOneHostData, indexShape, &indexOneDeviceAddr, aclDataType::ACL_INT64, &indexOne);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indexTwoHostData, indexShape, &indexTwoDeviceAddr, aclDataType::ACL_INT64, &indexTwo);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* indices[] = {indexOne, indexTwo};
    auto indexTensorList = aclCreateTensorList(indices, 2);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnIndexCheckGetWorkspaceSize(self, indexTensorList, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnIndexCheckGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
      ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnIndexCheck(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnIndexCheck failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("Test 1 passed: Valid indices (int64) check succeeded\n");

    aclDestroyTensor(self);
    aclDestroyTensorList(indexTensorList);
    aclrtFree(selfDeviceAddr);
    aclrtFree(indexOneDeviceAddr);
    aclrtFree(indexTwoDeviceAddr);
    if (workspaceSize > 0) {
      aclrtFree(workspaceAddr);
    }
  }

  // ============================================================
  // Test 2: Negative indices with int64 (should pass after conversion)
  // self shape [3, 4], indices: [-1], [-2]
  // ============================================================
  LOG_PRINT("\n=== Test 2: Negative indices (int64) ===\n");
  {
    std::vector<int64_t> selfShape = {3, 4};
    std::vector<int64_t> indexShape = {1};
    void* selfDeviceAddr = nullptr;
    void* indexOneDeviceAddr = nullptr;
    void* indexTwoDeviceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* indexOne = nullptr;
    aclTensor* indexTwo = nullptr;

    std::vector<float> selfHostData = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<int64_t> indexOneHostData = {-1};
    std::vector<int64_t> indexTwoHostData = {-2};

    ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indexOneHostData, indexShape, &indexOneDeviceAddr, aclDataType::ACL_INT64, &indexOne);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indexTwoHostData, indexShape, &indexTwoDeviceAddr, aclDataType::ACL_INT64, &indexTwo);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* indices[] = {indexOne, indexTwo};
    auto indexTensorList = aclCreateTensorList(indices, 2);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnIndexCheckGetWorkspaceSize(self, indexTensorList, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnIndexCheckGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
      ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnIndexCheck(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnIndexCheck failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("Test 2 passed: Negative indices (int64) check succeeded\n");

    aclDestroyTensor(self);
    aclDestroyTensorList(indexTensorList);
    aclrtFree(selfDeviceAddr);
    aclrtFree(indexOneDeviceAddr);
    aclrtFree(indexTwoDeviceAddr);
    if (workspaceSize > 0) {
      aclrtFree(workspaceAddr);
    }
  }

  // ============================================================
  // Test 3: Valid indices with int32
  // self shape [3, 4], indices: [1], [3]
  // ============================================================
  LOG_PRINT("\n=== Test 3: Valid indices (int32) ===\n");
  {
    std::vector<int64_t> selfShape = {3, 4};
    std::vector<int64_t> indexShape = {1};
    void* selfDeviceAddr = nullptr;
    void* indexOneDeviceAddr = nullptr;
    void* indexTwoDeviceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* indexOne = nullptr;
    aclTensor* indexTwo = nullptr;

    std::vector<float> selfHostData = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<int32_t> indexOneHostData = {1};
    std::vector<int32_t> indexTwoHostData = {3};

    ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indexOneHostData, indexShape, &indexOneDeviceAddr, aclDataType::ACL_INT32, &indexOne);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indexTwoHostData, indexShape, &indexTwoDeviceAddr, aclDataType::ACL_INT32, &indexTwo);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* indices[] = {indexOne, indexTwo};
    auto indexTensorList = aclCreateTensorList(indices, 2);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnIndexCheckGetWorkspaceSize(self, indexTensorList, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnIndexCheckGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
      ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnIndexCheck(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnIndexCheck failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("Test 3 passed: Valid indices (int32) check succeeded\n");

    aclDestroyTensor(self);
    aclDestroyTensorList(indexTensorList);
    aclrtFree(selfDeviceAddr);
    aclrtFree(indexOneDeviceAddr);
    aclrtFree(indexTwoDeviceAddr);
    if (workspaceSize > 0) {
      aclrtFree(workspaceAddr);
    }
  }

  // ============================================================
  // Test 4: Multi-element indices with int64
  // self shape [3, 4], indices: [0, 1, 2], [1, 2, 3]
  // ============================================================
  LOG_PRINT("\n=== Test 4: Multi-element indices (int64) ===\n");
  {
    std::vector<int64_t> selfShape = {3, 4};
    std::vector<int64_t> indexShape = {3};
    void* selfDeviceAddr = nullptr;
    void* indexOneDeviceAddr = nullptr;
    void* indexTwoDeviceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* indexOne = nullptr;
    aclTensor* indexTwo = nullptr;

    std::vector<float> selfHostData = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<int64_t> indexOneHostData = {0, 1, 2};
    std::vector<int64_t> indexTwoHostData = {1, 2, 3};

    ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indexOneHostData, indexShape, &indexOneDeviceAddr, aclDataType::ACL_INT64, &indexOne);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indexTwoHostData, indexShape, &indexTwoDeviceAddr, aclDataType::ACL_INT64, &indexTwo);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* indices[] = {indexOne, indexTwo};
    auto indexTensorList = aclCreateTensorList(indices, 2);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnIndexCheckGetWorkspaceSize(self, indexTensorList, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnIndexCheckGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
      ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnIndexCheck(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnIndexCheck failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("Test 4 passed: Multi-element indices (int64) check succeeded\n");

    aclDestroyTensor(self);
    aclDestroyTensorList(indexTensorList);
    aclrtFree(selfDeviceAddr);
    aclrtFree(indexOneDeviceAddr);
    aclrtFree(indexTwoDeviceAddr);
    if (workspaceSize > 0) {
      aclrtFree(workspaceAddr);
    }
  }

  // ============================================================
  // Test 5: Out of bounds index (should trigger assert in kernel)
  // self shape [3, 4], indices: [5], [0] -> index 5 is out of bounds for dim 0 (size 3)
  // NOTE: This test will cause the program to abort with an assert error
  //       Uncomment to test the out-of-bounds detection
  // ============================================================
  LOG_PRINT("\n=== Test 5: Out of bounds index (expect assert error) ===\n");
  {
    std::vector<int64_t> selfShape = {3, 4};
    std::vector<int64_t> indexShape = {1};
    void* selfDeviceAddr = nullptr;
    void* indexOneDeviceAddr = nullptr;
    void* indexTwoDeviceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* indexOne = nullptr;
    aclTensor* indexTwo = nullptr;
  
    std::vector<float> selfHostData = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<int64_t> indexOneHostData = {5};  // out of bounds for dim 0 (size 3)
    std::vector<int64_t> indexTwoHostData = {0};
  
    ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indexOneHostData, indexShape, &indexOneDeviceAddr, aclDataType::ACL_INT64, &indexOne);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indexTwoHostData, indexShape, &indexTwoDeviceAddr, aclDataType::ACL_INT64, &indexTwo);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
  
    aclTensor* indices[] = {indexOne, indexTwo};
    auto indexTensorList = aclCreateTensorList(indices, 2);
  
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnIndexCheckGetWorkspaceSize(self, indexTensorList, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnIndexCheckGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
      ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
  
    ret = aclnnIndexCheck(workspaceAddr, workspaceSize, executor, stream);
    // This should trigger an assert in the kernel and abort the program
  
    aclDestroyTensor(self);
    aclDestroyTensorList(indexTensorList);
    aclrtFree(selfDeviceAddr);
    aclrtFree(indexOneDeviceAddr);
    aclrtFree(indexTwoDeviceAddr);
    if (workspaceSize > 0) {
      aclrtFree(workspaceAddr);
    }
  }

  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  LOG_PRINT("\nAll tests completed!\n");
  return 0;
}
