/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Runner for the fast Hadamard transform family (matmul_fp32-style golden flow):
 *   1) reads input/x.bin, runs all three ops, writes output/out_*.bin for
 *      scripts/verify_result.py to check against the goldens;
 *   2) prints a bandwidth table vs a device-to-device copy baseline (memory-bound).
 * Device id is selectable via the FHT_DEVICE_ID env var.
 */
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_fast_hadamard.h"
#include "aclnnop/aclnn_fast_hadamard_quant.h"
#include "aclnnop/aclnn_fast_hadamard_dynamic_quant.h"

#define CHECK_RET(cond, expr) do { if (!(cond)) { expr; } } while (0)
#define LOG(msg, ...) do { printf(msg, ##__VA_ARGS__); } while (0)

// Correctness shape (must match gen_data.py BATCH/N).
constexpr int64_t CB = 8;
constexpr int64_t CN = 4096;
constexpr int WARMUP = 5;
constexpr int REPEATS = 50;
// pto traffic_copy launches cube_core_num cores then doubles internally to AIV.
constexpr uint32_t COPY_BLOCK_DIM = 20;

// Vector-core HBM->UB->HBM copy from the pto test-harness kernel (traffic_copy.so),
// the apples-to-apples memory-bound baseline (same load/store path as the kernels).
using TrafficCopyFn = void (*)(uint32_t blockDim, void* stream, uint8_t* src, uint8_t* dst, uint32_t byteCount);
static TrafficCopyFn g_trafficCopy = nullptr;

static std::vector<char> ReadBin(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) { LOG("cannot open %s\n", path.c_str()); return {}; }
  std::streamsize sz = f.tellg();
  f.seekg(0);
  std::vector<char> buf(sz);
  f.read(buf.data(), sz);
  return buf;
}

static void WriteBin(const std::string& path, const void* data, size_t bytes) {
  std::ofstream f(path, std::ios::binary);
  f.write(static_cast<const char*>(data), bytes);
}

static int64_t ShapeSize(const std::vector<int64_t>& s) {
  int64_t n = 1;
  for (auto d : s) n *= d;
  return n;
}

static int DevTensor(size_t bytes, const std::vector<int64_t>& shape, aclDataType dt, void** dev, aclTensor** t) {
  auto ret = aclrtMalloc(dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG("malloc failed %d\n", ret); return ret);
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) strides[i] = shape[i + 1] * strides[i + 1];
  *t = aclCreateTensor(shape.data(), shape.size(), dt, strides.data(), 0, ACL_FORMAT_ND, shape.data(), shape.size(),
                       *dev);
  return 0;
}

static void* MallocWs(uint64_t ws) {
  void* a = nullptr;
  if (ws > 0) aclrtMalloc(&a, ws, ACL_MEM_MALLOC_HUGE_FIRST);
  return a;
}

template <typename Body>
static double TimeUs(aclrtStream stream, Body body) {
  for (int i = 0; i < WARMUP; ++i) body();
  aclrtSynchronizeStream(stream);
  aclrtEvent s = nullptr, e = nullptr;
  aclrtCreateEventWithFlag(&s, ACL_EVENT_TIME_LINE);
  aclrtCreateEventWithFlag(&e, ACL_EVENT_TIME_LINE);
  aclrtRecordEvent(s, stream);
  for (int i = 0; i < REPEATS; ++i) body();
  aclrtRecordEvent(e, stream);
  aclrtSynchronizeStream(stream);
  float ms = 0.0f;
  aclrtEventElapsedTime(&ms, s, e);
  aclrtDestroyEvent(s);
  aclrtDestroyEvent(e);
  return static_cast<double>(ms) / REPEATS * 1e3;
}

static double Gbps(int64_t bytes, double us) { return us > 0.0 ? static_cast<double>(bytes) / (us * 1e3) : 0.0; }

// Read input/x.bin, run all three ops at [CB, CN], write output/out_*.bin.
static int RunCorrectness(aclrtStream stream) {
  std::vector<char> xBytes = ReadBin("input/x.bin");
  CHECK_RET(static_cast<int64_t>(xBytes.size()) == CB * CN * 2, LOG("x.bin size mismatch\n"); return 1);

  void* xDev = nullptr; aclTensor* x = nullptr;
  CHECK_RET(DevTensor(xBytes.size(), {CB, CN}, ACL_FLOAT16, &xDev, &x) == 0, return 1);
  aclrtMemcpy(xDev, xBytes.size(), xBytes.data(), xBytes.size(), ACL_MEMCPY_HOST_TO_DEVICE);

  // fast_hadamard
  LOG("[INFO] running fast_hadamard ...\n");
  void* yDev = nullptr; aclTensor* y = nullptr;
  DevTensor(CB * CN * 2, {CB, CN}, ACL_FLOAT16, &yDev, &y);
  uint64_t ws = 0; aclOpExecutor* exec = nullptr;
  auto ret = aclnnFastHadamardGetWorkspaceSize(x, y, &ws, &exec);
  CHECK_RET(ret == ACL_SUCCESS, LOG("fht GetWs %d\n", ret); return ret);
  void* wsA = MallocWs(ws);
  ret = aclnnFastHadamard(wsA, ws, exec, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG("fht run %d\n", ret); return ret);
  aclrtSynchronizeStream(stream);
  std::vector<char> yHost(CB * CN * 2);
  aclrtMemcpy(yHost.data(), yHost.size(), yDev, yHost.size(), ACL_MEMCPY_DEVICE_TO_HOST);
  WriteBin("output/out_fht.bin", yHost.data(), yHost.size());

  // fast_hadamard_quant (uniform scale=1, group_size=0, no offset)
  LOG("[INFO] running fast_hadamard_quant ...\n");
  void* yqDev = nullptr; aclTensor* yq = nullptr;
  DevTensor(CB * CN / 2, {CB, CN / 2}, ACL_INT8, &yqDev, &yq);
  uint64_t wsq = 0; aclOpExecutor* execQ = nullptr;
  ret = aclnnFastHadamardQuantGetWorkspaceSize(x, nullptr, nullptr, 1.0, 0, 0.0, yq, &wsq, &execQ);
  CHECK_RET(ret == ACL_SUCCESS, LOG("quant GetWs %d\n", ret); return ret);
  void* wsqA = MallocWs(wsq);
  ret = aclnnFastHadamardQuant(wsqA, wsq, execQ, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG("quant run %d\n", ret); return ret);
  aclrtSynchronizeStream(stream);
  std::vector<char> yqHost(CB * CN / 2);
  aclrtMemcpy(yqHost.data(), yqHost.size(), yqDev, yqHost.size(), ACL_MEMCPY_DEVICE_TO_HOST);
  WriteBin("output/out_quant.bin", yqHost.data(), yqHost.size());

  // fast_hadamard_dynamic_quant (hadamard_n=0 => whole row)
  LOG("[INFO] running fast_hadamard_dynamic_quant ...\n");
  void* ydDev = nullptr; aclTensor* yd = nullptr;
  void* sDev = nullptr; aclTensor* rowScales = nullptr;
  DevTensor(CB * CN / 2, {CB, CN / 2}, ACL_INT8, &ydDev, &yd);
  DevTensor(CB * 4, {CB}, ACL_FLOAT, &sDev, &rowScales);
  uint64_t wsd = 0; aclOpExecutor* execD = nullptr;
  ret = aclnnFastHadamardDynamicQuantGetWorkspaceSize(x, 0, yd, rowScales, &wsd, &execD);
  CHECK_RET(ret == ACL_SUCCESS, LOG("dyn GetWs %d\n", ret); return ret);
  void* wsdA = MallocWs(wsd);
  ret = aclnnFastHadamardDynamicQuant(wsdA, wsd, execD, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG("dyn run %d\n", ret); return ret);
  aclrtSynchronizeStream(stream);
  std::vector<char> ydHost(CB * CN / 2);
  std::vector<char> sHost(CB * 4);
  aclrtMemcpy(ydHost.data(), ydHost.size(), ydDev, ydHost.size(), ACL_MEMCPY_DEVICE_TO_HOST);
  aclrtMemcpy(sHost.data(), sHost.size(), sDev, sHost.size(), ACL_MEMCPY_DEVICE_TO_HOST);
  WriteBin("output/out_dyn.bin", ydHost.data(), ydHost.size());
  WriteBin("output/out_dyn_scale.bin", sHost.data(), sHost.size());

  LOG("[INFO] ran all 3 ops on input/x.bin, wrote output/out_*.bin\n");

  aclDestroyTensor(x); aclDestroyTensor(y); aclDestroyTensor(yq); aclDestroyTensor(yd); aclDestroyTensor(rowScales);
  aclrtFree(xDev); aclrtFree(yDev); aclrtFree(yqDev); aclrtFree(ydDev); aclrtFree(sDev);
  if (wsA) aclrtFree(wsA);
  if (wsqA) aclrtFree(wsqA);
  if (wsdA) aclrtFree(wsdA);
  return 0;
}

static int RunPerf(aclrtStream stream) {
  // Sweep N (transform length); batch = 2^27 / N keeps per-tensor data at 256 MB (> L2)
  // so every shape streams real HBM. Memory-bound (fht/copy -> 1) is governed by N: fewer
  // log2(N) butterfly stages -> closer to the copy. Small N (64-256) is the QuaRot regime.
  const std::vector<std::pair<int64_t, int64_t>> shapes = {
      {2097152, 64}, {1048576, 128}, {524288, 256}, {262144, 512},
      {131072, 1024}, {65536, 2048}, {32768, 4096}, {16384, 8192}};
  LOG("\n=== bandwidth: FHT variants vs device-to-device copy (warmup=%d, repeats=%d) ===\n", WARMUP, REPEATS);
  LOG("%6s %6s %24s %10s %10s\n", "batch", "N", "op", "us", "GBps");

  for (const auto& sh : shapes) {
    const int64_t batch = sh.first, n = sh.second, elems = batch * n;
    const int64_t xBytes = elems * 2, packedBytes = elems / 2;
    const int64_t copyTraffic = 2 * xBytes, quantTraffic = xBytes + packedBytes;

    void* xDev = nullptr; aclTensor* x = nullptr;
    void* yDev = nullptr; aclTensor* y = nullptr;
    void* yqDev = nullptr; aclTensor* yq = nullptr;
    void* ydDev = nullptr; aclTensor* yd = nullptr;
    void* sDev = nullptr; aclTensor* rowScales = nullptr;
    DevTensor(xBytes, {batch, n}, ACL_FLOAT16, &xDev, &x);
    DevTensor(xBytes, {batch, n}, ACL_FLOAT16, &yDev, &y);
    DevTensor(packedBytes, {batch, n / 2}, ACL_INT8, &yqDev, &yq);
    DevTensor(packedBytes, {batch, n / 2}, ACL_INT8, &ydDev, &yd);
    DevTensor(batch * 4, {batch}, ACL_FLOAT, &sDev, &rowScales);
    aclrtMemset(xDev, xBytes, 0, xBytes);

    double copyUbUs = g_trafficCopy ? TimeUs(stream, [&]() {
      g_trafficCopy(COPY_BLOCK_DIM, stream, static_cast<uint8_t*>(xDev), static_cast<uint8_t*>(yDev),
                    static_cast<uint32_t>(xBytes));
    }) : 0.0;

    uint64_t ws = 0; aclOpExecutor* exec = nullptr;
    aclnnFastHadamardGetWorkspaceSize(x, y, &ws, &exec);
    aclSetAclOpExecutorRepeatable(exec);
    void* wsA = MallocWs(ws);
    double fhtUs = TimeUs(stream, [&]() { aclnnFastHadamard(wsA, ws, exec, stream); });

    uint64_t wsq = 0; aclOpExecutor* execQ = nullptr;
    aclnnFastHadamardQuantGetWorkspaceSize(x, nullptr, nullptr, 1.0, 0, 0.0, yq, &wsq, &execQ);
    aclSetAclOpExecutorRepeatable(execQ);
    void* wsqA = MallocWs(wsq);
    double quantUs = TimeUs(stream, [&]() { aclnnFastHadamardQuant(wsqA, wsq, execQ, stream); });

    uint64_t wsd = 0; aclOpExecutor* execD = nullptr;
    aclnnFastHadamardDynamicQuantGetWorkspaceSize(x, 0, yd, rowScales, &wsd, &execD);
    aclSetAclOpExecutorRepeatable(execD);
    void* wsdA = MallocWs(wsd);
    double dynUs = TimeUs(stream, [&]() { aclnnFastHadamardDynamicQuant(wsdA, wsd, execD, stream); });

    if (g_trafficCopy)
      LOG("%6ld %6ld %24s %10.2f %10.2f\n", batch, n, "copy(ub,vec)", copyUbUs, Gbps(copyTraffic, copyUbUs));
    LOG("%6ld %6ld %24s %10.2f %10.2f\n", batch, n, "fast_hadamard", fhtUs, Gbps(copyTraffic, fhtUs));
    LOG("%6ld %6ld %24s %10.2f %10.2f\n", batch, n, "fast_hadamard_quant", quantUs, Gbps(quantTraffic, quantUs));
    LOG("%6ld %6ld %24s %10.2f %10.2f\n", batch, n, "fast_hadamard_dynamic", dynUs, Gbps(quantTraffic, dynUs));

    aclDestroyTensor(x); aclDestroyTensor(y); aclDestroyTensor(yq); aclDestroyTensor(yd); aclDestroyTensor(rowScales);
    aclrtFree(xDev); aclrtFree(yDev); aclrtFree(yqDev); aclrtFree(ydDev); aclrtFree(sDev);
    if (wsA) aclrtFree(wsA);
    if (wsqA) aclrtFree(wsqA);
    if (wsdA) aclrtFree(wsdA);
  }
  return 0;
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);  // unbuffered so progress shows live (even through a pipe)
  // Select the physical NPU with ASCEND_RT_VISIBLE_DEVICES (Ascend's analog of
  // CUDA_VISIBLE_DEVICES); the runtime remaps it to logical device 0 here.
  int32_t deviceId = 0;
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG("aclInit %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG("aclrtSetDevice(%d) %d\n", deviceId, ret); return ret);
  aclrtStream stream;
  aclrtCreateStream(&stream);

  // Load the vector-core HBM->UB->HBM copy baseline (test-harness kernel, not a shipped op).
  void* tcLib = dlopen("./traffic_copy.so", RTLD_NOW);
  if (tcLib != nullptr) {
    g_trafficCopy = reinterpret_cast<TrafficCopyFn>(dlsym(tcLib, "call_traffic_copy_kernel"));
  }
  if (g_trafficCopy == nullptr) {
    LOG("[WARN] traffic_copy.so not loaded; vector-path copy baseline disabled\n");
  }

  ret = RunCorrectness(stream);
  CHECK_RET(ret == 0, return ret);
  ret = RunPerf(stream);
  CHECK_RET(ret == 0, return ret);

  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
