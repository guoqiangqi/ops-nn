/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */
#include <iostream>
#include <vector>
#include <unistd.h>
#include "acl/acl.h"
#include "aclnnop/aclnn_max_pool_v3.h"

// 条件检查宏：条件不满足时执行返回表达式
#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

// 日志打印宏
#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

// 计算 shape 的元素总数
int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

// 固定写法：ACL 资源初始化（device / stream）
int Init(int32_t deviceId, aclrtStream* stream) {
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

// 创建 aclTensor 的通用辅助函数
// hostData: 主机侧数据；shape: 张量形状；deviceAddr: 返回设备侧内存地址；
// dataType: 数据类型；tensor: 返回创建的 aclTensor
template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // 调用 aclrtMalloc 申请 device 侧内存
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // 调用 aclrtMemcpy 将 host 侧数据拷贝到 device 侧内存
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // 计算连续 tensor 的 strides
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // 调用 aclCreateTensor 接口创建 aclTensor
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  if (*tensor == nullptr) {
    LOG_PRINT("aclCreateTensor failed: returned nullptr\n");
    // 注意：*deviceAddr 已在 aclrtMalloc 中分配，此处返回失败后由调用者负责释放
    return -1;
  }
  return 0;
}

int main() {
  // 1. （固定写法）device/stream 初始化，参考 acl API 手册
  // 根据自己的实际 device 填写 deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据 API 的接口自定义构造
  // 输入 x: NCHW 格式，shape 为 [1, 1, 4, 4]，float32 类型
  std::vector<int64_t> xShape = {1, 1, 4, 4};
  // 输出 y: shape 为 [1, 1, 2, 2]
  // （kernel_size[2,2]=2x2, stride[2,2]=2x2, pad[0,0,0,0]=0 → Hout=(4-2)/2+1=2, Wout=(4-2)/2+1=2）
  std::vector<int64_t> yShape = {1, 1, 2, 2};

  void* xDeviceAddr = nullptr;
  void* yDeviceAddr = nullptr;
  aclTensor* x = nullptr;
  aclTensor* y = nullptr;
  void* workspaceAddr = nullptr;
  aclIntArray* ksize = nullptr;
  aclIntArray* strides = nullptr;
  aclIntArray* pads = nullptr;
  aclScalar* ceilMode = nullptr;

  // 将所有带析构函数的变量提前声明，避免 goto cleanup 跨越初始化
  std::vector<int64_t> ksizeData = {1, 1, 2, 2};
  std::vector<int64_t> stridesData = {1, 1, 2, 2};
  std::vector<int64_t> padsData = {0, 0, 0, 0};
  int64_t ceilModeValue = 0;
  uint64_t workspaceSize = 0;
  int64_t ySize = GetShapeSize(yShape);
  std::vector<float> yResultData;

  // 输入数据: 1x1x4x4 的 float32 矩阵，值范围为 0~15
  std::vector<float> xHostData = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  std::vector<float> yHostData(4, 0);  // 输出有 4 个元素（2x2），初始化为 0

  // 创建输入 x aclTensor
  ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
  // 创建输出 y aclTensor
  ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT, &y);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);

  // 3. 构造算子属性参数
  ksize = aclCreateIntArray(ksizeData.data(), ksizeData.size());
  strides = aclCreateIntArray(stridesData.data(), stridesData.size());
  pads = aclCreateIntArray(padsData.data(), padsData.size());
  ceilMode = aclCreateScalar(&ceilModeValue, aclDataType::ACL_INT64);

  // 4. 调用 CANN 算子库 API（两段式接口）
  aclOpExecutor* executor;
  ret = aclnnMaxPoolV3GetWorkspaceSize(x, ksize, strides, pads, ceilMode, y, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnMaxPoolV3GetWorkspaceSize failed. ERROR: %d\n", ret); goto cleanup);
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); goto cleanup);
  }
  ret = aclnnMaxPoolV3(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMaxPoolV3 failed. ERROR: %d\n", ret); goto cleanup);

  // 5. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); goto cleanup);

  // 6. 获取输出的值，将 device 侧内存上的结果拷贝至 host 侧
  yResultData.resize(ySize);
  ret = aclrtMemcpy(yResultData.data(), yResultData.size() * sizeof(yResultData[0]), yDeviceAddr,
                    ySize * sizeof(yResultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y result from device to host failed. ERROR: %d\n", ret); goto cleanup);

  // 7. 打印结果
  // 预期结果: 每个 2x2 窗口的最大值
  // 窗口 [0,0] → max(0,1,4,5)=5  窗口 [0,1] → max(2,3,6,7)=7
  // 窗口 [1,0] → max(8,9,12,13)=13 窗口 [1,1] → max(10,11,14,15)=15
  for (int64_t i = 0; i < ySize; i++) {
    LOG_PRINT("y[%ld] is: %f\n", i, yResultData[i]);
  }

cleanup:
  // 8. 释放 aclTensor、aclIntArray 和 aclScalar
  if (x != nullptr) { aclDestroyTensor(x); }
  if (y != nullptr) { aclDestroyTensor(y); }
  if (ksize != nullptr) { aclDestroyIntArray(ksize); }
  if (strides != nullptr) { aclDestroyIntArray(strides); }
  if (pads != nullptr) { aclDestroyIntArray(pads); }
  if (ceilMode != nullptr) { aclDestroyScalar(ceilMode); }

  // 9. 释放 device 资源
  if (xDeviceAddr != nullptr) { aclrtFree(xDeviceAddr); }
  if (yDeviceAddr != nullptr) { aclrtFree(yDeviceAddr); }
  if (workspaceAddr != nullptr && workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return ret;
}
