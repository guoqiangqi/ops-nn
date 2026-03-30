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
#include "acl/acl.h"
#include "aclnn_apply_adagrad_d.h"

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
  // 固定写法，AscendCL初始化
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d", ret); return ret);
  return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // 调用aclrtMalloc申请device侧内存
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d", ret); return ret);

  // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d", ret); return ret);

  // 计算连续tensor的strides
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // 调用aclCreateTensor接口创建aclTensor
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_FAILURE);
  return 0;
}

int main() {
  // 1. （固定写法）device/stream初始化，参考AscendCL对外接口列表
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream = nullptr;
  auto ret = Init(deviceId, &stream);
  // check根据自己的需要处理
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  std::vector<int64_t> varShape = {2, 2};
  std::vector<int64_t> accumShape = {2, 2};
  std::vector<int64_t> lrShape = {1};
  std::vector<int64_t> gradShape = {2, 2};
  std::vector<int64_t> varOutShape = {2, 2};
  std::vector<int64_t> accumOutShape = {2, 2};

  void* varDeviceAddr = nullptr;
  void* accumDeviceAddr = nullptr;
  void* lrDeviceAddr = nullptr;
  void* gradDeviceAddr = nullptr;
  void* varOutDeviceAddr = nullptr;
  void* accumOutDeviceAddr = nullptr;

  aclTensor* var = nullptr;
  aclTensor* accum = nullptr;
  aclTensor* lr = nullptr;
  aclTensor* grad = nullptr;
  aclTensor* var_out = nullptr;
  aclTensor* accum_out = nullptr;

  std::vector<float> varHostData = {0, 1, 2, 3};
  std::vector<float> accumHostData = {1, 1, 1, 1};
  std::vector<float> lrHostData = {0.001};
  std::vector<float> gradHostData = {0, 1, 2, 3};

  // 输出tensor初始化数据
  std::vector<float> varOutHostData = {0, 0, 0, 0};
  std::vector<float> accumOutHostData = {0, 0, 0, 0};

  bool update_slots = true;

  // 创建var aclTensor
  ret = CreateAclTensor(varHostData, varShape, &varDeviceAddr, aclDataType::ACL_FLOAT, &var);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建accum aclTensor
  ret = CreateAclTensor(accumHostData, accumShape, &accumDeviceAddr, aclDataType::ACL_FLOAT, &accum);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建lr aclTensor
  ret = CreateAclTensor(lrHostData, lrShape, &lrDeviceAddr, aclDataType::ACL_FLOAT, &lr);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建grad aclTensor
  ret = CreateAclTensor(gradHostData, gradShape, &gradDeviceAddr, aclDataType::ACL_FLOAT, &grad);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建var_out aclTensor
  ret = CreateAclTensor(varOutHostData, varOutShape, &varOutDeviceAddr, aclDataType::ACL_FLOAT, &var_out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建accum_out aclTensor
  ret = CreateAclTensor(accumOutHostData, accumOutShape, &accumOutDeviceAddr, aclDataType::ACL_FLOAT, &accum_out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用CANN算子库API
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;

  bool update_slots = true;
  // 调用aclnnApplyAdagradD第一段接口
  ret = aclnnApplyAdagradDGetWorkspaceSize(var, accum, lr, grad, update_slots,
                                           var_out, accum_out, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnApplyAdagradDGetWorkspaceSize failed. ERROR: %d", ret); return ret);

  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d", ret); return ret);
  }

  // 调用aclnnApplyAdagradD第二段接口
  ret = aclnnApplyAdagradD(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyAdagradD failed. ERROR: %d", ret); return ret);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧
  auto varSize = GetShapeSize(varOutShape);
  auto accumSize = GetShapeSize(accumOutShape);

  std::vector<float> varResultData(varSize, 0);
  std::vector<float> accumResultData(accumSize, 0);

  ret = aclrtMemcpy(varResultData.data(), varResultData.size() * sizeof(float),
                    varOutDeviceAddr, varSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("copy var_out result from device to host failed. ERROR: %d", ret); return ret);

  ret = aclrtMemcpy(accumResultData.data(), accumResultData.size() * sizeof(float),
                    accumOutDeviceAddr, accumSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("copy accum_out result from device to host failed. ERROR: %d", ret); return ret);

  LOG_PRINT("var_out result:\n");
  for (int64_t i = 0; i < varSize; i++) {
    LOG_PRINT("var_out[%ld] is: %f", i, varResultData[i]);
  }

  LOG_PRINT("accum_out result:\n");
  for (int64_t i = 0; i < accumSize; i++) {
    LOG_PRINT("accum_out[%ld] is: %f", i, accumResultData[i]);
  }

  // 6. 释放aclTensor
  aclDestroyTensor(var);
  aclDestroyTensor(accum);
  aclDestroyTensor(lr);
  aclDestroyTensor(grad);
  aclDestroyTensor(var_out);
  aclDestroyTensor(accum_out);

  // 7. 释放device资源
  aclrtFree(varDeviceAddr);
  aclrtFree(accumDeviceAddr);
  aclrtFree(lrDeviceAddr);
  aclrtFree(gradDeviceAddr);
  aclrtFree(varOutDeviceAddr);
  aclrtFree(accumOutDeviceAddr);
  if (workspaceAddr != nullptr) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return 0;
}
