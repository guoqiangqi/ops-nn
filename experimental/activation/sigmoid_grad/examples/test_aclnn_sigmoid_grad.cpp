/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <iostream>
#include <vector>
#include <unistd.h>
#include "acl/acl.h"
#include "aclnnop/aclnn_sigmoid_grad.h"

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
  // 固定写法，资源初始化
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

template <typename T>
int TestSigmoidGrad(aclrtStream stream, const std::string& typeName, aclDataType dataType) {
  LOG_PRINT("\n========== Testing %s ==========\n", typeName.c_str());
  
  // 构造输入与输出
  std::vector<int64_t> gradOutputShape = {2, 2};
  std::vector<int64_t> outputShape = {2, 2};
  std::vector<int64_t> gradInputShape = {2, 2};
  void* gradOutputDeviceAddr = nullptr;
  void* outputDeviceAddr = nullptr;
  void* gradInputDeviceAddr = nullptr;
  aclTensor* gradOutput = nullptr;
  aclTensor* output = nullptr;
  aclTensor* gradInput = nullptr;
  
  // grad_output: 从后向传播传来的梯度
  std::vector<float> gradOutputHostDataFloat = {1.0, 1.0, 1.0, 1.0};
  // output: sigmoid 的输出值，范围 (0, 1)
  std::vector<float> outputHostDataFloat = {0.5, 0.7, 0.8, 0.9};
  std::vector<float> gradInputHostDataFloat(4, 0);
  
  // 根据数据类型转换
  std::vector<T> gradOutputHostData(gradOutputHostDataFloat.begin(), gradOutputHostDataFloat.end());
  std::vector<T> outputHostData(outputHostDataFloat.begin(), outputHostDataFloat.end());
  std::vector<T> gradInputHostData(4, 0);
  
  // 创建gradOutput aclTensor (第一个输入)
  auto ret = CreateAclTensor(gradOutputHostData, gradOutputShape, &gradOutputDeviceAddr, dataType, &gradOutput);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建output aclTensor (第二个输入)
  ret = CreateAclTensor(outputHostData, outputShape, &outputDeviceAddr, dataType, &output);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建gradInput aclTensor (输出)
  ret = CreateAclTensor(gradInputHostData, gradInputShape, &gradInputDeviceAddr, dataType, &gradInput);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 调用CANN算子库API
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // 调用aclnnSigmoidGrad第一段接口
  ret = aclnnSigmoidGradGetWorkspaceSize(gradOutput, output, gradInput, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSigmoidGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // 调用aclnnSigmoidGrad第二段接口
  ret = aclnnSigmoidGrad(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSigmoidGrad failed. ERROR: %d\n", ret); return ret);

  // 同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 获取输出的值，将device侧内存上的结果拷贝至host侧
  auto size = GetShapeSize(gradInputShape);
  std::vector<T> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(T), gradInputDeviceAddr,
                    size * sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  
  // 打印结果
  LOG_PRINT("Input grad_output: [");
  for (size_t i = 0; i < gradOutputHostDataFloat.size(); i++) {
    LOG_PRINT("%.2f%s", gradOutputHostDataFloat[i], i < gradOutputHostDataFloat.size() - 1 ? ", " : "");
  }
  LOG_PRINT("]\n");
  
  LOG_PRINT("Input output: [");
  for (size_t i = 0; i < outputHostDataFloat.size(); i++) {
    LOG_PRINT("%.2f%s", outputHostDataFloat[i], i < outputHostDataFloat.size() - 1 ? ", " : "");
  }
  LOG_PRINT("]\n");
  
  LOG_PRINT("Result grad_input: [");
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("%.6f%s", static_cast<float>(resultData[i]), i < size - 1 ? ", " : "");
  }
  LOG_PRINT("]\n");
  
  // 计算期望值并验证 (grad_input = grad_output * output * (1 - output))
  LOG_PRINT("Expected grad_input: [");
  bool allCorrect = true;
  for (int64_t i = 0; i < size; i++) {
    float expected = gradOutputHostDataFloat[i] * outputHostDataFloat[i] * (1.0f - outputHostDataFloat[i]);
    float actual = static_cast<float>(resultData[i]);
    float diff = std::abs(actual - expected);
    float tolerance = (typeName == "float32") ? 1e-5f : 1e-2f;
    
    LOG_PRINT("%.6f%s", expected, i < size - 1 ? ", " : "");
    
    if (diff > tolerance) {
      allCorrect = false;
    }
  }
  LOG_PRINT("]\n");
  
  if (allCorrect) {
    LOG_PRINT("✓ %s test PASSED!\n", typeName.c_str());
  } else {
    LOG_PRINT("✗ %s test FAILED!\n", typeName.c_str());
  }

  // 释放aclTensor
  aclDestroyTensor(gradOutput);
  aclDestroyTensor(output);
  aclDestroyTensor(gradInput);
  // 释放device资源
  aclrtFree(gradOutputDeviceAddr);
  aclrtFree(outputDeviceAddr);
  aclrtFree(gradInputDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  
  return 0;
}

int main() {
  // 1. （固定写法）device/stream初始化，参考acl API手册
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 测试不同数据类型
  LOG_PRINT("\n========================================\n");
  LOG_PRINT("SigmoidGrad Operator Test\n");
  LOG_PRINT("========================================\n");
  
  // 测试 float32
  ret = TestSigmoidGrad<float>(stream, "float32", aclDataType::ACL_FLOAT);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("float32 test failed\n"); return ret);
  
  // 测试 float16
  ret = TestSigmoidGrad<aclFloat16>(stream, "float16", aclDataType::ACL_FLOAT16);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("float16 test failed\n"); return ret);
  
  // 测试 bfloat16
  ret = TestSigmoidGrad<aclBFloat16>(stream, "bfloat16", aclDataType::ACL_BF16);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("bfloat16 test failed\n"); return ret);

  LOG_PRINT("\n========================================\n");
  LOG_PRINT("All tests completed!\n");
  LOG_PRINT("========================================\n\n");

  // 3. 释放资源
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}