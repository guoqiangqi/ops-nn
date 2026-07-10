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
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_apply_top_k_top_p.h"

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

int main(int argc, char* argv[]) {
  // 1. （固定写法）device/stream初始化，参考acl API
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  // 用法: ./test_aclnn_apply_top_k_top_p <vocabSize> [batchSize] [mode]
  int64_t vocabSize = 1024;
  int64_t batchSize = 1;
  int mode = 0;  // 0=both(p,k), 1=top-k only(p=nullptr), 2=top-p only(k=nullptr)
  if (argc > 1) vocabSize = static_cast<int64_t>(atoll(argv[1]));
  if (argc > 2) batchSize = static_cast<int64_t>(atoll(argv[2]));
  if (argc > 3) mode = atoi(argv[3]);
  std::vector<int64_t> logitsShape = {batchSize, vocabSize};
  std::vector<int64_t> pShape = {batchSize};
  std::vector<int64_t> kShape = {batchSize};
  std::vector<int64_t> outShape = {batchSize, vocabSize};
  void* logitsDeviceAddr = nullptr;
  void* pDeviceAddr = nullptr;
  void* kDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;
  aclTensor* logits = nullptr;
  aclTensor* p = nullptr;
  aclTensor* k = nullptr;
  aclTensor* out = nullptr;
  int64_t total = batchSize * vocabSize;
  std::vector<float> logitsHostData(total);
  srand(42);
  for (int64_t i = 0; i < total; i++) {
      logitsHostData[i] = static_cast<float>(rand()) / RAND_MAX;
  }
  std::vector<float> pHostData(batchSize);
  for (int64_t i = 0; i < batchSize; i++) {
      pHostData[i] = (i % 2 == 0) ? 0.2f : 0.9f;
  }
  std::vector<int32_t> kHostData(batchSize);
  for (int64_t i = 0; i < batchSize; i++) {
      kHostData[i] = (i % 2 == 0) ? static_cast<int32_t>(vocabSize) + 100 : 512;
  }
  std::vector<float> outHostData(total, 0);
  // 创建logits aclTensor
  ret = CreateAclTensor(logitsHostData, logitsShape, &logitsDeviceAddr, aclDataType::ACL_FLOAT, &logits);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建p aclTensor (mode 1 = top-k only, p=nullptr)
  if (mode != 1) {
      ret = CreateAclTensor(pHostData, pShape, &pDeviceAddr, aclDataType::ACL_FLOAT, &p);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
  }
  // 创建k aclTensor (mode 2 = top-p only, k=nullptr)
  if (mode != 2) {
      ret = CreateAclTensor(kHostData, kShape, &kDeviceAddr, aclDataType::ACL_INT32, &k);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
  }
  // 创建out aclTensor
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用CANN算子库API，需要修改为具体的Api名称
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // 调用aclnnMyApplyTopKTopP第一段接口
  ret = aclnnMyApplyTopKTopPGetWorkspaceSize(logits, p, k, out, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMyApplyTopKTopPGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // 调用aclnnMyApplyTopKTopP第二段接口
  ret = aclnnMyApplyTopKTopP(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMyApplyTopKTopP failed. ERROR: %d\n", ret); return ret);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧
  auto size = GetShapeSize(outShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);

  // 6. host侧参考实现
  std::vector<float> refData(size, 0.0f);
  for (int64_t b = 0; b < batchSize; b++) {
      const float* row = &logitsHostData[b * vocabSize];
      float* refRow = &refData[b * vocabSize];
      std::vector<int64_t> idx(vocabSize);
      for (int64_t v = 0; v < vocabSize; v++) idx[v] = v;
      std::stable_sort(idx.begin(), idx.end(), [&](int64_t a, int64_t c) { return row[a] < row[c]; });
      std::vector<float> svf(vocabSize);
      for (int64_t v = 0; v < vocabSize; v++) svf[v] = row[idx[v]];
      for (int64_t v = 0; v < vocabSize; v++) refRow[v] = -INFINITY;
      if (mode == 1) {
          int32_t kv = kHostData[b];
          int32_t kEff = std::min(kv, static_cast<int32_t>(vocabSize));
          if (kEff > 0) {
              float kth = svf[vocabSize - kEff];
              for (int64_t v = 0; v < vocabSize; v++) {
                  if (svf[v] >= kth) refRow[idx[v]] = svf[v];
              }
          }
      } else if (mode == 2) {
          float mx = -INFINITY;
          for (int64_t v = 0; v < vocabSize; v++) if (svf[v] > mx) mx = svf[v];
          std::vector<double> probs(vocabSize, 0.0);
          double sum = 0.0;
          for (int64_t v = 0; v < vocabSize; v++) {
              probs[v] = std::exp(static_cast<double>(svf[v] - mx));
              sum += probs[v];
          }
          std::vector<double> cs(vocabSize, 0.0);
          double acc = 0.0;
          for (int64_t v = 0; v < vocabSize; v++) { acc += probs[v] / sum; cs[v] = acc; }
          float thresh = 1.0f - pHostData[b];
          for (int64_t v = 0; v < vocabSize; v++) {
              bool kept = (v == vocabSize - 1) ? true : (cs[v] > static_cast<double>(thresh));
              refRow[idx[v]] = kept ? svf[v] : -INFINITY;
          }
      } else {
          int32_t kv = kHostData[b];
          float kth = svf[vocabSize - kv];
          for (int64_t v = 0; v < vocabSize; v++) if (svf[v] < kth) svf[v] = -INFINITY;
          float mx = -INFINITY;
          for (int64_t v = 0; v < vocabSize; v++) if (svf[v] > mx) mx = svf[v];
          std::vector<double> probs(vocabSize, 0.0);
          double sum = 0.0;
          for (int64_t v = 0; v < vocabSize; v++) {
              probs[v] = (svf[v] == -INFINITY) ? 0.0 : std::exp(static_cast<double>(svf[v] - mx));
              sum += probs[v];
          }
          std::vector<double> cs(vocabSize, 0.0);
          double acc = 0.0;
          for (int64_t v = 0; v < vocabSize; v++) { acc += probs[v] / sum; cs[v] = acc; }
          float thresh = 1.0f - pHostData[b];
          for (int64_t v = 0; v < vocabSize; v++) {
              bool kept = (v == vocabSize - 1) ? true : (cs[v] > static_cast<double>(thresh));
              refRow[idx[v]] = kept ? svf[v] : -INFINITY;
          }
      }
  }

  // 7. 对比device结果与参考实现
  int64_t batchMismatch = 0;
  int64_t totalKeptDiff = 0;
  double maxValDiff = 0.0;
  for (int64_t b = 0; b < batchSize; b++) {
      int64_t devKept = 0, refKept = 0, setDiff = 0;
      double bDiff = 0.0;
      int64_t diffPos[8];
      float diffDev[8], diffRef[8];
      int diffCnt = 0;
      for (int64_t v = 0; v < vocabSize; v++) {
          float dv = resultData[b * vocabSize + v];
          float rv = refData[b * vocabSize + v];
          bool dk = (dv > -1e30f), rk = (rv > -1e30f);
          if (dk) devKept++;
          if (rk) refKept++;
          if (dk != rk) setDiff++;
          double d = std::fabs(static_cast<double>(dv) - static_cast<double>(rv));
          if (dk && rk && d > bDiff) bDiff = d;
          if (diffCnt < 8 && (dk != rk || (dk && rk && d > 1e-3))) {
              diffPos[diffCnt] = v; diffDev[diffCnt] = dv; diffRef[diffCnt] = rv; diffCnt++;
          }
      }
      if (bDiff > maxValDiff) maxValDiff = bDiff;
      totalKeptDiff += setDiff;
      if (setDiff > 1 || bDiff > 1e-3) {
          batchMismatch++;
          if (batchMismatch <= 3) {
              LOG_PRINT("b%ld: devKept=%ld refKept=%ld setDiff=%ld valDiff=%.3e\n",
                        b, devKept, refKept, setDiff, bDiff);
              for (int i = 0; i < diffCnt; i++) {
                  LOG_PRINT("    pos=%ld dev=%f ref=%f\n", diffPos[i], diffDev[i], diffRef[i]);
              }
          }
      }
  }
  LOG_PRINT("=== vocab=%ld batch=%ld | batchMismatch=%ld totalKeptDiff=%ld maxValDiff=%.3e ===\n",
            vocabSize, batchSize, batchMismatch, totalKeptDiff, maxValDiff);
  if (batchMismatch == 0) {
      LOG_PRINT("RESULT: PASS\n");
  } else {
      LOG_PRINT("RESULT: FAIL (note: 1-elem/batch diff near p-boundary may be the known FP edge)\n");
  }

  // 6. 释放aclTensor，需要根据具体API的接口定义修改
  aclDestroyTensor(logits);
  if (p != nullptr) aclDestroyTensor(p);
  if (k != nullptr) aclDestroyTensor(k);
  aclDestroyTensor(out);

  // 7. 释放Device资源，需要根据具体API的接口定义修改
  aclrtFree(logitsDeviceAddr);
  if (pDeviceAddr != nullptr) aclrtFree(pDeviceAddr);
  if (kDeviceAddr != nullptr) aclrtFree(kDeviceAddr);
  aclrtFree(outDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return 0;
}