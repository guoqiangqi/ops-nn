/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#include <iostream>
#include <vector>
#include <unistd.h>
#include "acl/acl.h"
#include "../op_api/aclnn_scatter_elements_with_sorted.h"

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
  // 1. device/stream初始化
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出
  // Example: Basic scatter with reduction=none (last update wins)
  // Input data: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
  // Sorted indices: [0, 2, 2, 5] - indices must be sorted!
  // Sorted updates: [10.0, 20.0, 30.0, 40.0]
  // Expected output: [10.0, 2.0, 30.0, 4.0, 5.0, 40.0, 7.0, 8.0]
  //   - Index 0: updated to 10.0
  //   - Index 2: has two updates (20.0, 30.0), last one wins -> 30.0
  //   - Index 5: updated to 40.0
  
  std::vector<int64_t> dataShape = {8};
  std::vector<int64_t> indicesShape = {4};
  std::vector<int64_t> updatesShape = {4};
  std::vector<int64_t> outShape = {8};

  void* dataDeviceAddr = nullptr;
  void* indicesDeviceAddr = nullptr;
  void* updatesDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;

  aclTensor* data = nullptr;
  aclTensor* sortedIndices = nullptr;
  aclTensor* sortedUpdates = nullptr;
  aclTensor* out = nullptr;

  std::vector<float> dataHostData = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
  std::vector<int32_t> indicesHostData = {0, 2, 2, 5};  // Must be sorted!
  std::vector<float> updatesHostData = {10.0, 20.0, 30.0, 40.0};
  // Initialize output with obviously wrong values to detect if kernel executes
  std::vector<float> outHostData = {99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0};

  int64_t axis = 0;
  int64_t reduction = 0;  // 0=none, 1=add, 2=mul, 3=min, 4=max

  // 创建 data aclTensor
  ret = CreateAclTensor(dataHostData, dataShape, &dataDeviceAddr, aclDataType::ACL_FLOAT, &data);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 创建 sortedIndices aclTensor
  ret = CreateAclTensor(indicesHostData, indicesShape, &indicesDeviceAddr, aclDataType::ACL_INT32, &sortedIndices);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 创建 sortedUpdates aclTensor
  ret = CreateAclTensor(updatesHostData, updatesShape, &updatesDeviceAddr, aclDataType::ACL_FLOAT, &sortedUpdates);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 创建 out aclTensor
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用CANN算子库API
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;

  // 调用第一段接口
  ret = aclnnScatterElementsWithSortedGetWorkspaceSize(
      data, sortedIndices, sortedUpdates, axis, reduction, out, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnScatterElementsWithSortedGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }

  // 调用第二段接口
  ret = aclnnScatterElementsWithSorted(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnScatterElementsWithSorted failed. ERROR: %d\n", ret); return ret);

  // 4. 同步等待任务执行结束
  LOG_PRINT("DEBUG: Before synchronize, waiting for kernel execution...\n");
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
  LOG_PRINT("DEBUG: Stream synchronized\n");

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧
  auto size = GetShapeSize(outShape);
  std::vector<float> resultData(size, 0);
  LOG_PRINT("DEBUG: Copying %ld elements from device (addr=%p) to host\n", size, outDeviceAddr);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  LOG_PRINT("DEBUG: Copy complete, first 3 values: [%.1f, %.1f, %.1f]\n", resultData[0], resultData[1], resultData[2]);

  // 6. 打印结果
  LOG_PRINT("\n========================================\n");
  LOG_PRINT("ScatterElementsWithSorted Result:\n");
  LOG_PRINT("========================================\n");
  LOG_PRINT("Input data:   [");
  for (size_t i = 0; i < dataHostData.size(); i++) {
    LOG_PRINT("%.1f%s", dataHostData[i], (i < dataHostData.size() - 1) ? ", " : "");
  }
  LOG_PRINT("]\n");
  
  LOG_PRINT("Sorted indices: [");
  for (size_t i = 0; i < indicesHostData.size(); i++) {
    LOG_PRINT("%d%s", indicesHostData[i], (i < indicesHostData.size() - 1) ? ", " : "");
  }
  LOG_PRINT("]\n");
  
  LOG_PRINT("Sorted updates: [");
  for (size_t i = 0; i < updatesHostData.size(); i++) {
    LOG_PRINT("%.1f%s", updatesHostData[i], (i < updatesHostData.size() - 1) ? ", " : "");
  }
  LOG_PRINT("]\n");
  
  LOG_PRINT("\nReduction mode: %ld (0=none, 1=add, 2=mul, 3=min, 4=max)\n", reduction);
  LOG_PRINT("Axis: %ld\n", axis);
  
  LOG_PRINT("\nOutput result: [");
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("%.1f%s", resultData[i], (i < size - 1) ? ", " : "");
  }
  LOG_PRINT("]\n");
  
  LOG_PRINT("\nExpected:      [10.0, 2.0, 30.0, 4.0, 5.0, 40.0, 7.0, 8.0]\n");
  LOG_PRINT("  - Index 0: updated to 10.0\n");
  LOG_PRINT("  - Index 2: has two updates (20.0, 30.0), last wins -> 30.0\n");
  LOG_PRINT("  - Index 5: updated to 40.0\n");
  LOG_PRINT("========================================\n");

  // 7. 释放aclTensor
  aclDestroyTensor(data);
  aclDestroyTensor(sortedIndices);
  aclDestroyTensor(sortedUpdates);
  aclDestroyTensor(out);

  // 8. 释放device资源
  aclrtFree(dataDeviceAddr);
  aclrtFree(indicesDeviceAddr);
  aclrtFree(updatesDeviceAddr);
  aclrtFree(outDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return 0;
}