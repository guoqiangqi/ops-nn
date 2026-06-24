/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <cstdint>
#include <string>
#include <type_traits>
#include "acl/acl.h"
#include "aclnnop/aclnn_foreach_neg.h"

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

int Init(int32_t deviceId, aclrtStream *stream)
{
    // 固定写法，资源初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

void ReleaseDeviceAddr(void* deviceAddr)
{
  if (deviceAddr != nullptr) {
    aclrtFree(deviceAddr);
  }
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // 调用aclrtMalloc申请device侧内存
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // 调用aclrtMemcpy将host侧数据复制到device侧内存上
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
typename std::enable_if<std::is_floating_point<T>::value>::type PrintValue(
    const std::string& caseName, const std::string& tensorName, int64_t index, T value)
{
  LOG_PRINT("%s %s result[%ld] is: %f\n", caseName.c_str(), tensorName.c_str(), index,
            static_cast<double>(value));
}

template <typename T>
typename std::enable_if<!std::is_floating_point<T>::value>::type PrintValue(
    const std::string& caseName, const std::string& tensorName, int64_t index, T value)
{
  LOG_PRINT("%s %s result[%ld] is: %ld\n", caseName.c_str(), tensorName.c_str(), index,
            static_cast<int64_t>(value));
}

template <typename T>
int RunForeachNegCase(const std::string& caseName, aclrtStream stream, aclDataType dataType,
                      const std::vector<T>& input1HostData, const std::vector<T>& input2HostData,
                      const std::vector<T>& expect1HostData, const std::vector<T>& expect2HostData)
{
  LOG_PRINT("Run %s case.\n", caseName.c_str());
  std::vector<int64_t> selfShape1 = {static_cast<int64_t>(input1HostData.size())};
  std::vector<int64_t> selfShape2 = {static_cast<int64_t>(input2HostData.size())};
  std::vector<int64_t> outShape1 = selfShape1;
  std::vector<int64_t> outShape2 = selfShape2;

  void* input1DeviceAddr = nullptr;
  void* input2DeviceAddr = nullptr;
  void* out1DeviceAddr = nullptr;
  void* out2DeviceAddr = nullptr;
  aclTensor* input1 = nullptr;
  aclTensor* input2 = nullptr;
  aclTensor* out1 = nullptr;
  aclTensor* out2 = nullptr;
  std::vector<T> out1HostData(input1HostData.size(), static_cast<T>(0));
  std::vector<T> out2HostData(input2HostData.size(), static_cast<T>(0));

  auto ret = CreateAclTensor(input1HostData, selfShape1, &input1DeviceAddr, dataType, &input1);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(input2HostData, selfShape2, &input2DeviceAddr, dataType, &input2);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(out1HostData, outShape1, &out1DeviceAddr, dataType, &out1);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(out2HostData, outShape2, &out2DeviceAddr, dataType, &out2);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  std::vector<aclTensor*> tempInput{input1, input2};
  aclTensorList* tensorListInput = aclCreateTensorList(tempInput.data(), tempInput.size());
  std::vector<aclTensor*> tempOutput{out1, out2};
  aclTensorList* tensorListOutput = aclCreateTensorList(tempOutput.data(), tempOutput.size());

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnForeachNegGetWorkspaceSize(tensorListInput, tensorListOutput, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachNegGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }

  ret = aclnnForeachNeg(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachNeg failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  std::vector<T> out1Data(out1HostData.size(), static_cast<T>(0));
  ret = aclrtMemcpy(out1Data.data(), out1Data.size() * sizeof(T), out1DeviceAddr,
                    out1Data.size() * sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy out1 from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < static_cast<int64_t>(out1Data.size()); i++) {
    PrintValue(caseName, "out1", i, out1Data[i]);
    PrintValue(caseName, "out1 torch_expected", i, expect1HostData[i]);
  }

  std::vector<T> out2Data(out2HostData.size(), static_cast<T>(0));
  ret = aclrtMemcpy(out2Data.data(), out2Data.size() * sizeof(T), out2DeviceAddr,
                    out2Data.size() * sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy out2 from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < static_cast<int64_t>(out2Data.size()); i++) {
    PrintValue(caseName, "out2", i, out2Data[i]);
    PrintValue(caseName, "out2 torch_expected", i, expect2HostData[i]);
  }

  aclDestroyTensorList(tensorListInput);
  aclDestroyTensorList(tensorListOutput);
  ReleaseDeviceAddr(input1DeviceAddr);
  ReleaseDeviceAddr(input2DeviceAddr);
  ReleaseDeviceAddr(out1DeviceAddr);
  ReleaseDeviceAddr(out2DeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  return ACL_SUCCESS;
}

int main() {
  // 1. （固定写法）device/stream初始化，参考acl API手册
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  ret = RunForeachNegCase<float>("float", stream, aclDataType::ACL_FLOAT,
                                 {1, 2, 3, 4, 5, 6}, {7, 8, 9},
                                 {-1, -2, -3, -4, -5, -6}, {-7, -8, -9});
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  ret = RunForeachNegCase<int16_t>("int16_boundary", stream, aclDataType::ACL_INT16,
                                   {-32768, -32767, -1, 0, 1, 32767}, {-32768, 32767, 0},
                                   {-32768, 32767, 1, 0, -1, -32767}, {-32768, -32767, 0});
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  ret = RunForeachNegCase<int8_t>("int8_boundary", stream, aclDataType::ACL_INT8,
                                  {-128, -127, -1, 0, 1, 127}, {-128, 127, 0},
                                  {-128, 127, 1, 0, -1, -127}, {-128, -127, 0});
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  ret = RunForeachNegCase<uint8_t>("uint8_boundary", stream, aclDataType::ACL_UINT8,
                                   {0, 1, 2, 127, 128, 255}, {0, 1, 255},
                                   {0, 255, 254, 129, 128, 1}, {0, 255, 1});
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
