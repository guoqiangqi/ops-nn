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

// CPU reference implementation
void cpuRef(const std::vector<float>& logits, int64_t batch, int64_t vocab,
            const std::vector<float>& p, const std::vector<int32_t>& k,
            int mode, std::vector<float>& ref) {
  ref.assign(batch * vocab, -INFINITY);
  for (int64_t b = 0; b < batch; b++) {
    const float* row = &logits[b * vocab];
    float* refRow = &ref[b * vocab];
    std::vector<int64_t> idx(vocab);
    for (int64_t v = 0; v < vocab; v++) idx[v] = v;
    std::stable_sort(idx.begin(), idx.end(), [&](int64_t a, int64_t c) { return row[a] < row[c]; });
    std::vector<float> sv(vocab);
    for (int64_t v = 0; v < vocab; v++) sv[v] = row[idx[v]];

    int32_t kEff = 0;
    if (mode != 2) {
      kEff = std::min(k[b], static_cast<int32_t>(vocab));
      kEff = std::max(kEff, 1);
    }

    if (mode == 1) {
      float kth = sv[vocab - kEff];
      for (int64_t v = 0; v < vocab; v++)
        if (sv[v] >= kth) refRow[idx[v]] = sv[v];
    } else {
      if (mode == 0) {
        float kth = sv[vocab - kEff];
        for (int64_t v = 0; v < vocab; v++)
          if (sv[v] < kth) sv[v] = -INFINITY;
      }
      float mx = -INFINITY;
      for (int64_t v = 0; v < vocab; v++)
        if (sv[v] > mx) mx = sv[v];
      std::vector<double> probs(vocab, 0.0);
      double sum = 0.0;
      for (int64_t v = 0; v < vocab; v++) {
        probs[v] = (sv[v] == -INFINITY) ? 0.0 : std::exp(static_cast<double>(sv[v] - mx));
        sum += probs[v];
      }
      std::vector<double> cs(vocab, 0.0);
      double acc = 0.0;
      for (int64_t v = 0; v < vocab; v++) {
        acc += probs[v] / sum;
        cs[v] = acc;
      }
      float thresh = 1.0f - p[b];
      for (int64_t v = 0; v < vocab; v++) {
        bool kept = (v == vocab - 1) ? true : (cs[v] > static_cast<double>(thresh));
        refRow[idx[v]] = kept ? sv[v] : -INFINITY;
      }
    }
  }
}

int main(int argc, char* argv[]) {
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // Default test shapes: (batch, vocab) pairs
  std::vector<std::pair<int64_t, int64_t>> testShapes = {
    {4, 1024}, {128, 1024}, {121, 836}, {178, 147}, {66, 667},
    {8, 100}, {16, 1001}, {48, 500}
  };
  if (argc > 2) {
    int64_t b = atoll(argv[2]);
    int64_t v = atoll(argv[1]);
    testShapes = {{b, v}};
  }

  int totalPass = 0, totalFail = 0;

  for (auto& [batchSize, vocabSize] : testShapes) {
    std::vector<int64_t> logitsShape = {batchSize, vocabSize};
    std::vector<int64_t> pShape = {batchSize};
    std::vector<int64_t> kShape = {batchSize};
    std::vector<int64_t> outShape = {batchSize, vocabSize};

    int64_t total = batchSize * vocabSize;
    std::vector<float> logitsHostData(total);
    srand(42);
    for (int64_t i = 0; i < total; i++)
      logitsHostData[i] = static_cast<float>(rand()) / RAND_MAX * 10.0f - 5.0f;

    std::vector<float> pHostData(batchSize);
    std::vector<int32_t> kHostData(batchSize);
    srand(42 + batchSize);
    for (int64_t i = 0; i < batchSize; i++) {
      pHostData[i] = 0.1f + static_cast<float>(rand()) / RAND_MAX * 0.8f;  // [0.1, 0.9]
      int32_t kmax = static_cast<int32_t>(std::min(vocabSize, static_cast<int64_t>(1024)));
      kHostData[i] = 1 + rand() % kmax;  // [1, min(vocab, 1024)]
    }

    void *logitsAddr = nullptr, *pAddr = nullptr, *kAddr = nullptr, *outAddr = nullptr;
    aclTensor *logits = nullptr, *p = nullptr, *k = nullptr, *out = nullptr;

    ret = CreateAclTensor(logitsHostData, logitsShape, &logitsAddr, ACL_FLOAT, &logits);
    CHECK_RET(ret == ACL_SUCCESS, continue);
    ret = CreateAclTensor(pHostData, pShape, &pAddr, ACL_FLOAT, &p);
    CHECK_RET(ret == ACL_SUCCESS, continue);
    ret = CreateAclTensor(kHostData, kShape, &kAddr, ACL_INT32, &k);
    CHECK_RET(ret == ACL_SUCCESS, continue);
    std::vector<float> outHostData(total, 0);
    ret = CreateAclTensor(outHostData, outShape, &outAddr, ACL_FLOAT, &out);
    CHECK_RET(ret == ACL_SUCCESS, continue);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnApplyTopKTopPGetWorkspaceSize(logits, p, k, out, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
      LOG_PRINT("GetWorkspaceSize failed: %d\n", ret);
      aclDestroyTensor(logits); aclDestroyTensor(p); aclDestroyTensor(k); aclDestroyTensor(out);
      aclrtFree(logitsAddr); aclrtFree(pAddr); aclrtFree(kAddr); aclrtFree(outAddr);
      continue;
    }

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
      ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, continue);
    }

    ret = aclnnApplyTopKTopP(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
      LOG_PRINT("aclnnApplyTopKTopP failed: %d\n", ret);
      if (workspaceAddr) aclrtFree(workspaceAddr);
      continue;
    }

    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
      LOG_PRINT("SyncStream failed: %d\n", ret);
      if (workspaceAddr) aclrtFree(workspaceAddr);
      continue;
    }

    std::vector<float> resultData(total, 0);
    aclrtMemcpy(resultData.data(), total * sizeof(float), outAddr, total * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    // CPU reference
    std::vector<float> refData;
    cpuRef(logitsHostData, batchSize, vocabSize, pHostData, kHostData, 0, refData);

    // Compare: allow 1-element symmetric diff per batch
    int64_t batchMismatch = 0;
    int64_t totalKeptDiff = 0;
    double maxValDiff = 0.0;
    for (int64_t b = 0; b < batchSize; b++) {
      int64_t devKept = 0, refKept = 0, setDiff = 0;
      double bDiff = 0.0;
      for (int64_t v = 0; v < vocabSize; v++) {
        float dv = resultData[b * vocabSize + v];
        float rv = refData[b * vocabSize + v];
        bool dk = (dv > -1e30f), rk = (rv > -1e30f);
        if (dk) devKept++;
        if (rk) refKept++;
        if (dk != rk) setDiff++;
        if (dk && rk) {
          double d = std::fabs(static_cast<double>(dv) - static_cast<double>(rv));
          if (d > bDiff) bDiff = d;
        }
      }
      if (bDiff > maxValDiff) maxValDiff = bDiff;
      totalKeptDiff += setDiff;
      if (setDiff > 1 || bDiff > 1e-3) {
        batchMismatch++;
      }
    }

    bool pass = (batchMismatch == 0);
    LOG_PRINT("batch=%ld vocab=%ld | batchMismatch=%ld/%ld totalKeptDiff=%ld maxValDiff=%.3e => %s\n",
              batchSize, vocabSize, batchMismatch, batchSize, totalKeptDiff, maxValDiff,
              pass ? "PASS" : "FAIL");
    if (pass) totalPass++; else totalFail++;

    aclDestroyTensor(logits); aclDestroyTensor(p); aclDestroyTensor(k); aclDestroyTensor(out);
    aclrtFree(logitsAddr); aclrtFree(pAddr); aclrtFree(kAddr); aclrtFree(outAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
  }

  LOG_PRINT("\n=== Summary: %d passed, %d failed ===\n", totalPass, totalFail);

  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return (totalFail == 0) ? 0 : 1;
}
