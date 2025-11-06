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
#include <cmath>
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

// 验证结果正确性
// grad_input = grad_output * output * (1 - output)
template <typename T>
bool VerifyResult(const std::vector<T>& gradOutput, const std::vector<T>& output, 
                  const std::vector<T>& gradInput, float tolerance = 1e-5) {
  if (gradOutput.size() != output.size() || gradOutput.size() != gradInput.size()) {
    LOG_PRINT("Size mismatch!\n");
    return false;
  }
  
  bool allCorrect = true;
  for (size_t i = 0; i < gradOutput.size(); i++) {
    float expected = gradOutput[i] * output[i] * (1.0f - output[i]);
    float actual = gradInput[i];
    float diff = std::abs(expected - actual);
    
    if (diff > tolerance) {
      LOG_PRINT("❌ Index %zu: expected %.6f, got %.6f, diff %.6f\n", 
                i, expected, actual, diff);
      allCorrect = false;
    } else {
      LOG_PRINT("✅ Index %zu: %.6f (expected %.6f)\n", i, actual, expected);
    }
  }
  return allCorrect;
}

// 测试用例结构
struct TestCase {
  std::string name;
  std::vector<int64_t> shape;
  std::vector<float> gradOutputData;
  std::vector<float> outputData;
  aclDataType dtype;
};

int RunTestCase(const TestCase& testCase, aclrtStream stream) {
  LOG_PRINT("\n========================================\n");
  LOG_PRINT("Running Test: %s\n", testCase.name.c_str());
  LOG_PRINT("Shape: [");
  for (size_t i = 0; i < testCase.shape.size(); i++) {
    LOG_PRINT("%ld%s", testCase.shape[i], i < testCase.shape.size() - 1 ? ", " : "");
  }
  LOG_PRINT("]\n");
  LOG_PRINT("========================================\n");

  void* gradOutputDeviceAddr = nullptr;
  void* outputDeviceAddr = nullptr;
  void* gradInputDeviceAddr = nullptr;
  aclTensor* gradOutput = nullptr;
  aclTensor* output = nullptr;
  aclTensor* gradInput = nullptr;
  
  auto size = GetShapeSize(testCase.shape);
  std::vector<float> gradInputHostData(size, 0);

  // 创建 tensors
  auto ret = CreateAclTensor(testCase.gradOutputData, testCase.shape, &gradOutputDeviceAddr, 
                             testCase.dtype, &gradOutput);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  
  ret = CreateAclTensor(testCase.outputData, testCase.shape, &outputDeviceAddr, 
                       testCase.dtype, &output);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  
  ret = CreateAclTensor(gradInputHostData, testCase.shape, &gradInputDeviceAddr, 
                       testCase.dtype, &gradInput);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 调用算子
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  ret = aclnnSigmoidBackwardGetWorkspaceSize(gradOutput, output, gradInput, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, 
            LOG_PRINT("aclnnSigmoidBackwardGetWorkspaceSize failed. ERROR: %d\n", ret); 
            return ret);
  
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, 
              LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); 
              return ret);
  }
  
  ret = aclnnSigmoidBackward(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, 
            LOG_PRINT("aclnnSigmoidBackward failed. ERROR: %d\n", ret); 
            return ret);

  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, 
            LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); 
            return ret);

  // 获取结果
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(float), 
                    gradInputDeviceAddr, size * sizeof(float), 
                    ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, 
            LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); 
            return ret);

  // 验证结果
  bool passed = VerifyResult(testCase.gradOutputData, testCase.outputData, resultData);
  LOG_PRINT("\n%s: %s\n", testCase.name.c_str(), passed ? "✅ PASSED" : "❌ FAILED");

  // 清理资源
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
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 定义测试用例
  std::vector<TestCase> testCases = {
    // 基础测试：小尺寸
    {
      "Basic 2x2 FP32",
      {2, 2},
      {1.0f, 1.0f, 1.0f, 1.0f},
      {0.5f, 0.7f, 0.3f, 0.9f},  // sigmoid 输出范围 (0, 1)
      aclDataType::ACL_FLOAT
    },
    
    // 1D tensor
    {
      "1D Tensor",
      {4},
      {1.0f, 2.0f, 0.5f, 1.5f},
      {0.1f, 0.5f, 0.9f, 0.99f},
      aclDataType::ACL_FLOAT
    },
    
    // 3D tensor
    {
      "3D Tensor",
      {2, 2, 2},
      {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
      {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f},
      aclDataType::ACL_FLOAT
    },
    
    // 边界值测试
    {
      "Boundary Values",
      {4},
      {1.0f, 1.0f, 1.0f, 1.0f},
      {0.01f, 0.5f, 0.99f, 0.999f},  // 接近 0 和 1 的边界
      aclDataType::ACL_FLOAT
    },
    
    // 大尺寸测试
    {
      "Large Tensor",
      {128},
      std::vector<float>(128, 1.0f),
      std::vector<float>(128, 0.5f),
      aclDataType::ACL_FLOAT
    }
  };

  int passedCount = 0;
  int failedCount = 0;

  for (const auto& testCase : testCases) {
    if (RunTestCase(testCase, stream) == 0) {
      passedCount++;
    } else {
      failedCount++;
    }
  }

  LOG_PRINT("\n========================================\n");
  LOG_PRINT("Test Summary:\n");
  LOG_PRINT("  Total:  %d\n", passedCount + failedCount);
  LOG_PRINT("  Passed: %d ✅\n", passedCount);
  LOG_PRINT("  Failed: %d ❌\n", failedCount);
  LOG_PRINT("========================================\n");

  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  
  return failedCount > 0 ? 1 : 0;
}
