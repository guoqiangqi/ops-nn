/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include "acl/acl.h"
#include "aclnn_swiglu_group_grad.h"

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

int CreateEmptyAclTensor(const std::vector<int64_t>& shape, void** deviceAddr,
                         aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape);
  int elemSize = 0;
  if (dataType == ACL_FLOAT) elemSize = 4;
  else if (dataType == ACL_FLOAT16 || dataType == ACL_BF16) elemSize = 2;
  else if (dataType == ACL_INT64) elemSize = 8;
  else elemSize = 4;

  auto bytes = size * elemSize;
  auto ret = aclrtMalloc(deviceAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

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
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  const int T = 4;
  const int H = 8;

  std::vector<int64_t> gradYShape = {T, H};
  std::vector<int64_t> xShape = {T, 2 * H};
  std::vector<int64_t> weightShape = {T, 1};
  std::vector<int64_t> yOriginShape = {T, H};
  std::vector<int64_t> gradXShape = {T, 2 * H};
  std::vector<int64_t> gradWeightShape = {T, 1};

  std::vector<float> gradYHost(T * H);
  std::vector<float> xHost(T * 2 * H);
  std::vector<float> weightHost(T * 1);
  std::vector<float> yOriginHost(T * H);

  for (int i = 0; i < T * H; i++) gradYHost[i] = 0.1f * (i % 7 - 3);
  for (int i = 0; i < T * 2 * H; i++) xHost[i] = 0.1f * (i % 11 - 5);
  for (int i = 0; i < T; i++) weightHost[i] = 1.0f;
  for (int i = 0; i < T * H; i++) yOriginHost[i] = 0.1f * (i % 5 - 2);

  void* gradYDeviceAddr = nullptr;
  void* xDeviceAddr = nullptr;
  void* weightDeviceAddr = nullptr;
  void* yOriginDeviceAddr = nullptr;
  void* gradXDeviceAddr = nullptr;
  void* gradWeightDeviceAddr = nullptr;
  aclTensor* gradY = nullptr;
  aclTensor* x = nullptr;
  aclTensor* weight = nullptr;
  aclTensor* yOrigin = nullptr;
  aclTensor* gradX = nullptr;
  aclTensor* gradWeight = nullptr;

  ret = CreateAclTensor(gradYHost, gradYShape, &gradYDeviceAddr, ACL_FLOAT, &gradY);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(xHost, xShape, &xDeviceAddr, ACL_FLOAT, &x);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(weightHost, weightShape, &weightDeviceAddr, ACL_FLOAT, &weight);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(yOriginHost, yOriginShape, &yOriginDeviceAddr, ACL_FLOAT, &yOrigin);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateEmptyAclTensor(gradXShape, &gradXDeviceAddr, ACL_FLOAT, &gradX);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateEmptyAclTensor(gradWeightShape, &gradWeightDeviceAddr, ACL_FLOAT, &gradWeight);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  float clampLimit = 0.0f;
  aclScalar* clampLimitScalar = aclCreateScalar(&clampLimit, ACL_FLOAT);
  CHECK_RET(clampLimitScalar != nullptr, LOG_PRINT("aclCreateScalar failed.\n"); return -1);

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnSwigluGroupGradGetWorkspaceSize(gradY, x, weight, yOrigin, nullptr, clampLimitScalar,
                                              gradX, gradWeight, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSwigluGroupGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  LOG_PRINT("workspaceSize: %lu\n", workspaceSize);

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }

  ret = aclnnSwigluGroupGrad(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSwigluGroupGrad failed. ERROR: %d\n", ret); return ret);

  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  std::vector<float> gradXResult(T * 2 * H, 0);
  ret = aclrtMemcpy(gradXResult.data(), gradXResult.size() * sizeof(float),
                    gradXDeviceAddr, gradXResult.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy gradX failed. ERROR: %d\n", ret); return ret);

  std::vector<float> gradWeightResult(T * 1, 0);
  ret = aclrtMemcpy(gradWeightResult.data(), gradWeightResult.size() * sizeof(float),
                    gradWeightDeviceAddr, gradWeightResult.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy gradWeight failed. ERROR: %d\n", ret); return ret);

  LOG_PRINT("\n=== gradX output (T=%d, 2H=%d) ===\n", T, 2 * H);
  for (int t = 0; t < T; t++) {
    LOG_PRINT("  row[%d]: ", t);
    for (int h = 0; h < 2 * H; h++) {
      LOG_PRINT("%.4f ", gradXResult[t * 2 * H + h]);
    }
    LOG_PRINT("\n");
  }

  LOG_PRINT("\n=== gradWeight output (T=%d, 1) ===\n", T);
  for (int t = 0; t < T; t++) {
    LOG_PRINT("  row[%d]: %.6f\n", t, gradWeightResult[t]);
  }

  aclDestroyScalar(clampLimitScalar);
  aclDestroyTensor(gradY);
  aclDestroyTensor(x);
  aclDestroyTensor(weight);
  aclDestroyTensor(yOrigin);
  aclDestroyTensor(gradX);
  aclDestroyTensor(gradWeight);
  aclrtFree(gradYDeviceAddr);
  aclrtFree(xDeviceAddr);
  aclrtFree(weightDeviceAddr);
  aclrtFree(yOriginDeviceAddr);
  aclrtFree(gradXDeviceAddr);
  aclrtFree(gradWeightDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
