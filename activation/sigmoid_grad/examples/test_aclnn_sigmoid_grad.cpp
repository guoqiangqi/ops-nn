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
#include "aclnnop/aclnn_sigmoid_backward.h"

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
bool VerifyResult(const std::vector<float>& result, const std::vector<float>& expected, 
                  float tolerance = 1e-5) {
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
  ret = aclnnSigmoidBackwardGetWorkspaceSize(gradOutput, output, gradInput, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSigmoidBackwardGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }

  ret = aclnnSigmoidBackward(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSigmoidBackward failed. ERROR: %d\n", ret); return ret);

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
  std::vector<TestCase> testCases = {
    // 测试1: 基本功能测试 (2x2)
    {
      "Basic 2x2",
      {2, 2},
      {1.0f, 1.0f, 1.0f, 1.0f},           // grad_output
      {0.5f, 0.7f, 0.8f, 0.9f},           // output (sigmoid输出)
      {0.25f, 0.21f, 0.16f, 0.09f}        // expected: grad * output * (1-output)
    },
    
    // 测试2: 边界值测试 - 接近0和1
    {
      "Boundary Values",
      {4},
      {1.0f, 1.0f, 1.0f, 1.0f},
      {0.01f, 0.1f, 0.9f, 0.99f},         // 接近边界的值
      {0.0099f, 0.09f, 0.09f, 0.0099f}    // 边界处梯度很小
    },
    
    // 测试3: 不同的grad_output值
    {
      "Variable Gradients",
      {4},
      {0.5f, 1.0f, 2.0f, 0.1f},           // 不同的梯度值
      {0.5f, 0.5f, 0.5f, 0.5f},           // 相同的output
      {0.125f, 0.25f, 0.5f, 0.025f}       // grad * 0.25
    },
    
    // 测试4: 较大的张量 (3x3)
    {
      "Larger Tensor 3x3",
      {3, 3},
      {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
      {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f},
      {0.09f, 0.16f, 0.21f, 0.24f, 0.25f, 0.24f, 0.21f, 0.16f, 0.09f}
    },
    
    // 测试5: 极端情况 - 非常小的值
    {
      "Small Values",
      {4},
      {1.0f, 1.0f, 1.0f, 1.0f},
      {0.001f, 0.01f, 0.1f, 0.5f},
      {0.000999f, 0.00990f, 0.09f, 0.25f}
    },
    
    // 测试6: 1D 向量测试
    {
      "1D Vector",
      {8},
      {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
      {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f},
      {0.09f, 0.16f, 0.21f, 0.24f, 0.25f, 0.24f, 0.21f, 0.16f}
    },
    
    // 测试7: 梯度为0的情况
    {
      "Zero Gradients",
      {4},
      {0.0f, 0.0f, 0.0f, 0.0f},           // 梯度为0
      {0.5f, 0.7f, 0.8f, 0.9f},
      {0.0f, 0.0f, 0.0f, 0.0f}            // 结果应该全为0
    },
    
    // 测试8: 混合测试 - 负梯度
    {
      "Negative Gradients",
      {4},
      {-1.0f, -0.5f, 0.5f, 1.0f},         // 包含负梯度
      {0.5f, 0.5f, 0.5f, 0.5f},
      {-0.25f, -0.125f, 0.125f, 0.25f}
    },
    
    // 测试9: 大型2D矩阵 (256x256)
    {
      "Large 2D Matrix 256x256",
      {256, 256},
      std::vector<float>(256 * 256, 1.0f),
      std::vector<float>(256 * 256, 0.5f),
      std::vector<float>(256 * 256, 0.25f)
    },
    
    // 测试10: 3D张量 (32x32x32)
    {
      "3D Tensor 32x32x32",
      {32, 32, 32},
      std::vector<float>(32 * 32 * 32, 1.0f),
      std::vector<float>(32 * 32 * 32, 0.7f),
      std::vector<float>(32 * 32 * 32, 0.21f)
    },
    
    // 测试11: 4D张量 (8x16x16x16)
    {
      "4D Tensor 8x16x16x16",
      {8, 16, 16, 16},
      std::vector<float>(8 * 16 * 16 * 16, 2.0f),
      std::vector<float>(8 * 16 * 16 * 16, 0.5f),
      std::vector<float>(8 * 16 * 16 * 16, 0.5f)
    },
    
    // 测试12: 超大1D向量 (65536)
    {
      "Large 1D Vector 65536",
      {65536},
      std::vector<float>(65536, 1.0f),
      std::vector<float>(65536, 0.8f),
      std::vector<float>(65536, 0.16f)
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