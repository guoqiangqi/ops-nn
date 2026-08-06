/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

#include "acl/acl.h"
#include "aclnn_mul_example.h"
#include <iostream>
#include <memory>
#include <numeric>
#include <vector>

#define CHECK_RET(cond, return_expr)                                           \
  do {                                                                         \
    if (!(cond)) {                                                             \
      return_expr;                                                             \
    }                                                                          \
  } while (0)

#define LOG_PRINT(message, ...)                                                \
  do {                                                                         \
    printf(message, ##__VA_ARGS__);                                            \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t> &shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

void PrintOutResult(std::vector<int64_t> &shape, void **deviceAddr,
                    const std::vector<float> &selfXHostData,
                    const std::vector<float> &selfYHostData) {
  auto size = std::min(GetShapeSize(shape), static_cast<int64_t>(10));
  std::vector<float> resultData(size, 0);
  auto ret = aclrtMemcpy(
      resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr,
      size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(
      ret == ACL_SUCCESS,
      LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
      return);
  LOG_PRINT("Notice: Only printing the first 10 elements. If you need to print "
            "more, please modify the code.\n");
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("mul_example first input[%ld] is: %f, second input[%ld] is: %f, "
              "result[%ld] is: %f\n",
              i, selfXHostData[i], i, selfYHostData[i], i, resultData[i]);
  }
}

int Init(int32_t deviceId, aclrtStream *stream) {
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret);
            return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret);
            return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
            return ret);
  return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T> &hostData,
                    const std::vector<int64_t> &shape, void **deviceAddr,
                    aclDataType dataType, aclTensor **tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret);
            return ret);
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size,
                    ACL_MEMCPY_HOST_TO_DEVICE);
  if (ret != ACL_SUCCESS) {
    LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
    aclrtFree(*deviceAddr);
    *deviceAddr = nullptr;
    return ret;
  }

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
                            strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  if (*tensor == nullptr) {
    LOG_PRINT("aclCreateTensor failed.\n");
    aclrtFree(*deviceAddr);
    *deviceAddr = nullptr;
    return -1;
  }
  return 0;
}

int aclnnMulExampleTest(int32_t deviceId, aclrtStream &stream) {
  // 1. 调用 acl 进行 device/stream 初始化
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
            return ret);

  // 2. 构造输入与输出
  aclTensor *selfX = nullptr;
  void *selfXDeviceAddr = nullptr;
  std::vector<int64_t> selfXShape = {32, 4, 4, 4};
  std::vector<float> selfXHostData(2048);
  std::iota(selfXHostData.begin(), selfXHostData.end(), 1.0f); // 1,2,3,...,2048
  ret = CreateAclTensor(selfXHostData, selfXShape, &selfXDeviceAddr,
                        aclDataType::ACL_FLOAT, &selfX);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> selfXPtr(
      selfX, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> selfXDeviceAddrPtr(
      selfXDeviceAddr, aclrtFree);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  aclTensor *selfY = nullptr;
  void *selfYDeviceAddr = nullptr;
  std::vector<int64_t> selfYShape = {32, 4, 4, 4};
  std::vector<float> selfYHostData(2048);
  for (size_t i = 0; i < selfYHostData.size(); i++) {
    selfYHostData[i] = 0.5f * static_cast<float>(i + 1); // 0.5,1.0,1.5,2.0,...
  }
  ret = CreateAclTensor(selfYHostData, selfYShape, &selfYDeviceAddr,
                        aclDataType::ACL_FLOAT, &selfY);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> selfYPtr(
      selfY, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> selfYDeviceAddrPtr(
      selfYDeviceAddr, aclrtFree);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  aclTensor *out = nullptr;
  void *outDeviceAddr = nullptr;
  std::vector<int64_t> outShape = {32, 4, 4, 4};
  std::vector<float> outHostData(2048, 0);
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr,
                        aclDataType::ACL_FLOAT, &out);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> outPtr(
      out, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> outDeviceAddrPtr(outDeviceAddr,
                                                               aclrtFree);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用 aclnnMulExample 第一段接口
  uint64_t workspaceSize = 0;
  aclOpExecutor *executor;
  ret = aclnnMulExampleGetWorkspaceSize(selfX, selfY, out, &workspaceSize,
                                        &executor);
  CHECK_RET(
      ret == ACL_SUCCESS,
      LOG_PRINT("aclnnMulExampleGetWorkspaceSize failed. ERROR: %d\n", ret);
      return ret);

  // 根据第一段接口计算出的 workspaceSize 申请 device 内存
  void *workspaceAddr = nullptr;
  std::unique_ptr<void, aclError (*)(void *)> workspaceAddrPtr(nullptr,
                                                               aclrtFree);
  if (workspaceSize > static_cast<uint64_t>(0)) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
              return ret);
    workspaceAddrPtr.reset(workspaceAddr);
  }

  // 4. 调用 aclnnMulExample 第二段接口
  ret = aclnnMulExample(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnMulExample failed. ERROR: %d\n", ret);
            return ret);

  // 5. 同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
            return ret);

  // 6. 获取输出结果
  PrintOutResult(outShape, &outDeviceAddr, selfXHostData, selfYHostData);
  return ACL_SUCCESS;
}

int main() {
  int32_t deviceId = 0;
  aclrtStream stream = nullptr;

  auto ret = aclnnMulExampleTest(deviceId, stream);
  if (stream != nullptr) {
    aclrtDestroyStream(stream);
  }
  aclrtResetDevice(deviceId);
  aclFinalize();

  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnMulExampleTest failed. ERROR: %d\n", ret);
            return ret);

  return 0;
}
