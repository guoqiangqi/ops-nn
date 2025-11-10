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

// 验证计算结果的辅助函数
// Precision requirements: float: 1e-4, float16: 1e-3, bfloat16: 1e-3
bool VerifyResult(const std::vector<float>& result, const std::vector<float>& expected, 
                  float tolerance = 1e-4f) {
  if (result.size() != expected.size()) {
    LOG_PRINT("Size mismatch: result=%zu, expected=%zu\n", result.size(), expected.size());
    return false;
  }
  bool allMatch = true;
  for (size_t i = 0; i < result.size(); i++) {
    float diff = std::abs(result[i] - expected[i]);
    if (diff > tolerance) {
      LOG_PRINT("Mismatch at index %zu: result=%.6f, expected=%.6f, diff=%.6f\n", 
                i, result[i], expected[i], diff);
      allMatch = false;
    }
  }
  return allMatch;
}

// 测试用例结构
struct TestCase {
  std::string name;
  std::vector<int64_t> shape;
  std::vector<float> gradOutput;
  std::vector<float> output;
  std::vector<float> expected;
};

int RunTestCase(const TestCase& testCase, int32_t deviceId, aclrtStream stream) {
  LOG_PRINT("\n========================================\n");
  LOG_PRINT("Running Test: %s\n", testCase.name.c_str());
  LOG_PRINT("========================================\n");

  void* gradOutputDeviceAddr = nullptr;
  void* outputDeviceAddr = nullptr;
  void* gradInputDeviceAddr = nullptr;
  aclTensor* gradOutput = nullptr;
  aclTensor* output = nullptr;
  aclTensor* gradInput = nullptr;
  
  int64_t size = GetShapeSize(testCase.shape);
  std::vector<float> gradInputHostData(size, 0);

  // 创建张量
  auto ret = CreateAclTensor(testCase.gradOutput, testCase.shape, &gradOutputDeviceAddr, 
                             aclDataType::ACL_FLOAT, &gradOutput);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  
  ret = CreateAclTensor(testCase.output, testCase.shape, &outputDeviceAddr, 
                        aclDataType::ACL_FLOAT, &output);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  
  ret = CreateAclTensor(gradInputHostData, testCase.shape, &gradInputDeviceAddr, 
                        aclDataType::ACL_FLOAT, &gradInput);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 调用算子
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  ret = aclnnSigmoidGradGetWorkspaceSize(gradOutput, output, gradInput, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSigmoidGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }

  ret = aclnnSigmoidGrad(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSigmoidGrad failed. ERROR: %d\n", ret); return ret);

  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 获取结果
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(float), gradInputDeviceAddr,
                    size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);

  // 打印结果
  LOG_PRINT("Results:\n");
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("  result[%ld] = %.6f (expected: %.6f)\n", i, resultData[i], testCase.expected[i]);
  }

  // 验证结果
  bool passed = VerifyResult(resultData, testCase.expected);
  LOG_PRINT("\nTest %s: %s\n", testCase.name.c_str(), passed ? "PASSED ✓" : "FAILED ✗");

  // 释放资源
  aclDestroyTensor(gradOutput);
  aclDestroyTensor(output);
  aclDestroyTensor(gradInput);
  aclrtFree(gradOutputDeviceAddr);
  aclrtFree(outputDeviceAddr);
  aclrtFree(gradInputDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }

  return passed ? 0 : 1;
}

int main() {
  // 1. 初始化
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 定义测试用例
  // Precision requirements: float: 1e-4, float16: 1e-3, bfloat16: 1e-3
  // Formula: grad_input = grad_output * output * (1 - output)
  std::vector<TestCase> testCases = {
    // 测试1: 混合sigmoid输出值
    {
      "Mixed Sigmoid Outputs",
      {2, 3},
      {2.0f, 1.5f, 0.8f, 1.2f, 0.6f, 1.8f},
      {0.3f, 0.6f, 0.85f, 0.15f, 0.45f, 0.73f},
      // grad_input = grad_output * output * (1 - output)
      {0.42f, 0.36f, 0.102f, 0.153f, 0.1485f, 0.35478f}
    },
    
    // 测试2: 极端sigmoid输出值
    {
      "Extreme Sigmoid Outputs",
      {5},
      {1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
      {0.05f, 0.2f, 0.5f, 0.8f, 0.95f},
      // grad_input = 1.0 * output * (1 - output)
      {0.0475f, 0.16f, 0.25f, 0.16f, 0.0475f}
    },
    
    // 测试3: 多样化梯度和输出组合
    {
      "Diverse Gradients and Outputs",
      {2, 2},
      {3.0f, -1.5f, 0.25f, 2.5f},
      {0.4f, 0.65f, 0.55f, 0.28f},
      // grad_input = grad_output * output * (1 - output)
      {0.72f, -0.34125f, 0.061875f, 0.504f}
    }
  };

  // 3. 运行所有测试用例
  int totalTests = testCases.size();
  int passedTests = 0;
  
  for (const auto& testCase : testCases) {
    ret = RunTestCase(testCase, deviceId, stream);
    if (ret == 0) {
      passedTests++;
    }
  }

  // 4. 打印测试总结
  LOG_PRINT("\n========================================\n");
  LOG_PRINT("Test Summary\n");
  LOG_PRINT("========================================\n");
  LOG_PRINT("Total Tests: %d\n", totalTests);
  LOG_PRINT("Passed: %d\n", passedTests);
  LOG_PRINT("Failed: %d\n", totalTests - passedTests);
  LOG_PRINT("Success Rate: %.1f%%\n", (passedTests * 100.0 / totalTests));
  LOG_PRINT("========================================\n");

  // 5. 释放资源
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return (passedTests == totalTests) ? 0 : 1;
}