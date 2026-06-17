/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdint>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_fast_hadamard.h"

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

// Timing config (mirrors pto-kernels bench: warmup then timed repeats).
constexpr int WARMUP = 5;
constexpr int REPEATS = 50;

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

// us/iter for a device-side body, timed with ACL events (warmup then REPEATS).
template <typename Body>
double TimeUs(aclrtStream stream, int warmup, int repeats, Body body) {
  for (int i = 0; i < warmup; ++i) {
    body();
  }
  aclrtSynchronizeStream(stream);

  aclrtEvent start = nullptr;
  aclrtEvent end = nullptr;
  aclrtCreateEventWithFlag(&start, ACL_EVENT_TIME_LINE);
  aclrtCreateEventWithFlag(&end, ACL_EVENT_TIME_LINE);

  aclrtRecordEvent(start, stream);
  for (int i = 0; i < repeats; ++i) {
    body();
  }
  aclrtRecordEvent(end, stream);
  aclrtSynchronizeStream(stream);

  float ms = 0.0f;
  aclrtEventElapsedTime(&ms, start, end);
  aclrtDestroyEvent(start);
  aclrtDestroyEvent(end);
  return static_cast<double>(ms) / repeats * 1e3;  // ms -> us/iter
}

static double BandwidthGbs(int64_t bytes, double us) {
  return us > 0.0 ? static_cast<double>(bytes) / (us * 1e3) : 0.0;  // bytes / (us*1e3) = GB/s
}

// Functional sanity check on a tiny known case: H4 of [1,1,1,1]=[4,0,0,0], [1,-1,1,-1]=[0,4,0,0].
static int RunCorrectness(aclrtStream stream) {
  std::vector<int64_t> xShape = {2, 4};
  std::vector<int64_t> yShape = {2, 4};
  void* xDev = nullptr;
  void* yDev = nullptr;
  aclTensor* x = nullptr;
  aclTensor* y = nullptr;

  std::vector<float> xFloat = {1, 1, 1, 1, 1, -1, 1, -1};
  std::vector<aclFloat16> xHost(xFloat.size());
  for (size_t i = 0; i < xFloat.size(); ++i) {
    xHost[i] = aclFloatToFloat16(xFloat[i]);
  }
  std::vector<aclFloat16> yHost(GetShapeSize(yShape), aclFloatToFloat16(0.0f));

  auto ret = CreateAclTensor(xHost, xShape, &xDev, aclDataType::ACL_FLOAT16, &x);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(yHost, yShape, &yDev, aclDataType::ACL_FLOAT16, &y);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnFastHadamardGetWorkspaceSize(x, y, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFastHadamardGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  ret = aclnnFastHadamard(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFastHadamard failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  auto size = GetShapeSize(yShape);
  std::vector<aclFloat16> resultData(size, aclFloatToFloat16(0.0f));
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), yDev,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result failed. ERROR: %d\n", ret); return ret);
  LOG_PRINT("=== correctness (x=[1,1,1,1; 1,-1,1,-1], expect 4,0,0,0; 0,4,0,0) ===\n");
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, aclFloat16ToFloat(resultData[i]));
  }

  aclDestroyTensor(x);
  aclDestroyTensor(y);
  aclrtFree(xDev);
  aclrtFree(yDev);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  return 0;
}

// Memory-bound check: FHT vs pure device-to-device copy (HBM/DMA ceiling) at matched bytes.
static int RunPerf(aclrtStream stream) {
  const std::vector<std::pair<int64_t, int64_t>> shapes = {
      {32, 2048}, {32, 4096}, {128, 4096}, {512, 4096}, {1024, 8192}};

  LOG_PRINT("\n=== perf: fast_hadamard vs device-to-device copy (warmup=%d, repeats=%d) ===\n", WARMUP, REPEATS);
  LOG_PRINT("%6s %6s %10s %10s %10s %10s %10s\n", "batch", "N", "copy_us", "copy_gbs", "fht_us", "fht_gbs",
            "fht/copy");

  for (const auto& s : shapes) {
    const int64_t batch = s.first;
    const int64_t n = s.second;
    const std::vector<int64_t> shape = {batch, n};
    const int64_t elems = batch * n;
    const int64_t tensorBytes = elems * static_cast<int64_t>(sizeof(aclFloat16));
    const int64_t trafficBytes = 2 * tensorBytes;  // read x + write y

    std::vector<aclFloat16> xHost(elems, aclFloatToFloat16(1.0f));
    std::vector<aclFloat16> yHost(elems, aclFloatToFloat16(0.0f));
    void* xDev = nullptr;
    void* yDev = nullptr;
    aclTensor* x = nullptr;
    aclTensor* y = nullptr;
    if (CreateAclTensor(xHost, shape, &xDev, aclDataType::ACL_FLOAT16, &x) != 0) return 1;
    if (CreateAclTensor(yHost, shape, &yDev, aclDataType::ACL_FLOAT16, &y) != 0) return 1;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnFastHadamardGetWorkspaceSize(x, y, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    aclSetAclOpExecutorRepeatable(executor);  // allow timing the execute segment in a loop
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
      ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    double copyUs = TimeUs(stream, WARMUP, REPEATS, [&]() {
      aclrtMemcpyAsync(yDev, tensorBytes, xDev, tensorBytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
    });
    double fhtUs = TimeUs(stream, WARMUP, REPEATS, [&]() {
      aclnnFastHadamard(workspaceAddr, workspaceSize, executor, stream);
    });

    double copyGbs = BandwidthGbs(trafficBytes, copyUs);
    double fhtGbs = BandwidthGbs(trafficBytes, fhtUs);
    LOG_PRINT("%6ld %6ld %10.2f %10.2f %10.2f %10.2f %10.3f\n", batch, n, copyUs, copyGbs, fhtUs, fhtGbs,
              copyUs > 0.0 ? fhtUs / copyUs : 0.0);

    aclDestroyTensor(x);
    aclDestroyTensor(y);
    aclrtFree(xDev);
    aclrtFree(yDev);
    if (workspaceSize > 0) {
      aclrtFree(workspaceAddr);
    }
  }
  return 0;
}

int main() {
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  ret = RunCorrectness(stream);
  CHECK_RET(ret == 0, return ret);

  ret = RunPerf(stream);
  CHECK_RET(ret == 0, return ret);

  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
