/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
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
#include "aclnnop/aclnn_lamb_apply_optimizer_assign.h"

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

void PrintOutResult(std::vector<int64_t> &shape, void** deviceAddr, const char* name) {
  auto size = GetShapeSize(shape);
  std::vector<float> resultData(size, 0);
  auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
                         *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("%s[%ld] is: %f\n", name, i, resultData[i]);
  }
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // 固定写法，初始化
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
  // 调用aclrtMalloc申请device侧内存
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // 计算连续tensor的strides
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // 调用aclCreateTensor接口创建aclTensor
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. （固定写法）device/stream初始化，参考acl API文档
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  // 4 个主张量同 shape；8 个标量张量 shape=(1,)
  std::vector<int64_t> mainShape = {4, 2};
  std::vector<int64_t> scalarShape = {1};
  int64_t mainSize = GetShapeSize(mainShape);

  std::vector<float> gradData(mainSize, 0.1f);
  std::vector<float> inputvData(mainSize, 0.02f);
  std::vector<float> inputmData(mainSize, 0.05f);
  std::vector<float> inputParamData(mainSize, 1.0f);
  std::vector<float> beta1Data = {0.9f};
  std::vector<float> oneMinusBeta1Data = {0.1f};
  std::vector<float> beta2Data = {0.999f};
  std::vector<float> oneMinusBeta2Data = {0.001f};
  std::vector<float> epsilonData = {1e-6f};
  std::vector<float> stepsData = {10.0f};
  std::vector<float> doUseWeightData = {1.0f};
  std::vector<float> weightDecayData = {0.01f};
  std::vector<float> updateOutData(mainSize, 0.0f);

  void* gradAddr = nullptr; void* inputvAddr = nullptr; void* inputmAddr = nullptr; void* inputParamAddr = nullptr;
  void* beta1Addr = nullptr; void* oneMinusBeta1Addr = nullptr; void* beta2Addr = nullptr; void* oneMinusBeta2Addr = nullptr;
  void* epsilonAddr = nullptr; void* stepsAddr = nullptr; void* doUseWeightAddr = nullptr; void* weightDecayAddr = nullptr;
  void* updateAddr = nullptr;

  aclTensor* grad = nullptr; aclTensor* inputv = nullptr; aclTensor* inputm = nullptr; aclTensor* inputParam = nullptr;
  aclTensor* beta1 = nullptr; aclTensor* oneMinusBeta1 = nullptr; aclTensor* beta2 = nullptr; aclTensor* oneMinusBeta2 = nullptr;
  aclTensor* epsilon = nullptr; aclTensor* steps = nullptr; aclTensor* doUseWeight = nullptr; aclTensor* weightDecay = nullptr;
  aclTensor* update = nullptr;

  ret = CreateAclTensor(gradData, mainShape, &gradAddr, aclDataType::ACL_FLOAT, &grad);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(inputvData, mainShape, &inputvAddr, aclDataType::ACL_FLOAT, &inputv);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(inputmData, mainShape, &inputmAddr, aclDataType::ACL_FLOAT, &inputm);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(inputParamData, mainShape, &inputParamAddr, aclDataType::ACL_FLOAT, &inputParam);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(beta1Data, scalarShape, &beta1Addr, aclDataType::ACL_FLOAT, &beta1);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(oneMinusBeta1Data, scalarShape, &oneMinusBeta1Addr, aclDataType::ACL_FLOAT, &oneMinusBeta1);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(beta2Data, scalarShape, &beta2Addr, aclDataType::ACL_FLOAT, &beta2);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(oneMinusBeta2Data, scalarShape, &oneMinusBeta2Addr, aclDataType::ACL_FLOAT, &oneMinusBeta2);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(epsilonData, scalarShape, &epsilonAddr, aclDataType::ACL_FLOAT, &epsilon);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(stepsData, scalarShape, &stepsAddr, aclDataType::ACL_FLOAT, &steps);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(doUseWeightData, scalarShape, &doUseWeightAddr, aclDataType::ACL_FLOAT, &doUseWeight);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(weightDecayData, scalarShape, &weightDecayAddr, aclDataType::ACL_FLOAT, &weightDecay);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(updateOutData, mainShape, &updateAddr, aclDataType::ACL_FLOAT, &update);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用CANN算子库API
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;

  // 调用aclnnLambApplyOptimizerAssign第一段接口
  // inputv/inputm 为 in-place（既输入又原地输出 next_v/next_m），不在末尾重复；output0 用 update，共 13 路 tensor
  ret = aclnnLambApplyOptimizerAssignGetWorkspaceSize(
      grad, inputv, inputm, inputParam, beta1, oneMinusBeta1, beta2, oneMinusBeta2,
      epsilon, steps, doUseWeight, weightDecay, update, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnLambApplyOptimizerAssignGetWorkspaceSize failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg());
            return ret);

  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > static_cast<uint64_t>(0)) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);
  }

  // 调用aclnnLambApplyOptimizerAssign第二段接口
  ret = aclnnLambApplyOptimizerAssign(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLambApplyOptimizerAssign failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);

  // 5. 获取输出的值（inputv/inputm 为 in-place，next_v/next_m 原地写回），拷贝至host侧
  PrintOutResult(mainShape, &updateAddr, "output0");
  PrintOutResult(mainShape, &inputvAddr, "inputv");
  PrintOutResult(mainShape, &inputmAddr, "inputm");

  // 6. 释放aclTensor
  aclDestroyTensor(grad); aclDestroyTensor(inputv); aclDestroyTensor(inputm); aclDestroyTensor(inputParam);
  aclDestroyTensor(beta1); aclDestroyTensor(oneMinusBeta1); aclDestroyTensor(beta2); aclDestroyTensor(oneMinusBeta2);
  aclDestroyTensor(epsilon); aclDestroyTensor(steps); aclDestroyTensor(doUseWeight); aclDestroyTensor(weightDecay);
  aclDestroyTensor(update);

  // 7. 释放device资源
  aclrtFree(gradAddr); aclrtFree(inputvAddr); aclrtFree(inputmAddr); aclrtFree(inputParamAddr);
  aclrtFree(beta1Addr); aclrtFree(oneMinusBeta1Addr); aclrtFree(beta2Addr); aclrtFree(oneMinusBeta2Addr);
  aclrtFree(epsilonAddr); aclrtFree(stepsAddr); aclrtFree(doUseWeightAddr); aclrtFree(weightDecayAddr);
  aclrtFree(updateAddr);
  if (workspaceSize > static_cast<uint64_t>(0)) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return 0;
}
