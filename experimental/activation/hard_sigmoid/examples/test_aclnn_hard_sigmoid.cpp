/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * 我们正常的版权申明，下面是我们的备注
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#include <iostream>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnn_hard_sigmoid.h"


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
    int64_t shape_size = 1;
    for (auto i : shape) {
    shape_size *= i;
    }
    return shape_size;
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
    // 调用aclrtMalloc申请Device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将Host侧数据拷贝到Device侧内存上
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

// CPU 参考实现：HardSigmoid
float HardSigmoidCPU(float x) {
    if (x <= -3.0f) {
        return 0.0f;
    } else if (x >= 3.0f) {
        return 1.0f;
    } else {
        return (x + 3.0f) / 6.0f;
    }
}

// 验证结果
bool VerifyResult(const std::vector<float>& result, const std::vector<float>& input, float tolerance = 1e-5f) {
    if (result.size() != input.size()) {
        LOG_PRINT("Error: result size mismatch\n");
        return false;
    }

    bool allPass = true;
    for (size_t i = 0; i < result.size(); i++) {
        float expected = HardSigmoidCPU(input[i]);
        float diff = std::abs(result[i] - expected);
        if (diff > tolerance) {
            LOG_PRINT("Mismatch at index %zu: input=%.6f, expected=%.6f, got=%.6f, diff=%.6f\n",
                     i, input[i], expected, result[i], diff);
            allPass = false;
        }
    }
    return allPass;
}

int main() {
  // 1. （固定写法）device/stream初始化, 参考acl对外接口列表
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  // check根据自己的需要处理
  CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  std::vector<int64_t> inputShape = {2, 4};
  std::vector<int64_t> outputShape = {2, 4};
  void* inputDeviceAddr = nullptr;
  void* outputDeviceAddr = nullptr;
  aclTensor* input = nullptr;
  aclTensor* output = nullptr;

  // 测试数据: 包含边界值和典型值
  // x <= -3: 输出0, x >= 3: 输出1, -3 < x < 3: 输出(x+3)/6
  std::vector<float> inputHostData = {
      -5.0f,  // 应输出 0.0
      -3.0f,  // 应输出 0.0 (边界)
      -1.5f,  // 应输出 0.25
      0.0f,   // 应输出 0.5
      1.5f,   // 应输出 0.75
      3.0f,   // 应输出 1.0 (边界)
      5.0f,   // 应输出 1.0
      2.0f    // 应输出 0.833...
  };
  std::vector<float> outputHostData(inputHostData.size(), 0.0f);

  // 创建input aclTensor
  ret = CreateAclTensor(inputHostData, inputShape, &inputDeviceAddr, aclDataType::ACL_FLOAT, &input);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建output aclTensor
  ret = CreateAclTensor(outputHostData, outputShape, &outputDeviceAddr, aclDataType::ACL_FLOAT, &output);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用CANN算子库API
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // 调用aclnnHardSigmoid第一段接口
  ret = aclnnHardSigmoidGetWorkspaceSize(input, output, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHardSigmoidGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret;);
  }
  // 调用aclnnHardSigmoid第二段接口
  ret = aclnnHardSigmoid(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHardSigmoid failed. ERROR: %d\n", ret); return ret);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
  auto size = GetShapeSize(outputShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outputDeviceAddr, size * sizeof(float),
                    ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);

  // 打印结果并验证
  LOG_PRINT("\n========================================\n");
  LOG_PRINT("HardSigmoid 算子测试结果\n");
  LOG_PRINT("========================================\n");
  LOG_PRINT("输入数据: ");
  for (size_t i = 0; i < inputHostData.size(); i++) {
    LOG_PRINT("%.2f ", inputHostData[i]);
  }
  LOG_PRINT("\n\n详细结果:\n");
  for (int64_t i = 0; i < size; i++) {
    float expected = HardSigmoidCPU(inputHostData[i]);
    LOG_PRINT("result[%ld] = %.6f (input=%.2f, expected=%.6f)\n",
             i, resultData[i], inputHostData[i], expected);
  }

  // 验证正确性
  bool passed = VerifyResult(resultData, inputHostData);
  LOG_PRINT("\n========================================\n");
  if (passed) {
    LOG_PRINT("✓ 测试通过！所有结果正确。\n");
  } else {
    LOG_PRINT("✗ 测试失败！存在结果不匹配。\n");
  }
  LOG_PRINT("========================================\n");

  // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
  aclDestroyTensor(input);
  aclDestroyTensor(output);

  // 7. 释放device资源，需要根据具体API的接口定义修改
  aclrtFree(inputDeviceAddr);
  aclrtFree(outputDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return passed ? 0 : 1;
}
