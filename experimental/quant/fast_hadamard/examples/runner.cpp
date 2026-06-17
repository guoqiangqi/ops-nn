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

// body(i) picks buffer i % POOL so consecutive iterations hit different HBM
// (pto's make_buffer_pool / pool_item) — defeats L2 when the pool exceeds it.
template <typename Body>
static double TimeUs(aclrtStream stream, Body body) {
  for (int i = 0; i < WARMUP; ++i) body(i);
  aclrtSynchronizeStream(stream);
  aclrtEvent s = nullptr, e = nullptr;
  aclrtCreateEventWithFlag(&s, ACL_EVENT_TIME_LINE);
  aclrtCreateEventWithFlag(&e, ACL_EVENT_TIME_LINE);
  aclrtRecordEvent(s, stream);
  for (int i = 0; i < REPEATS; ++i) body(WARMUP + i);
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
  // Rotate POOL buffers per iteration (pto make_buffer_pool) so consecutive iterations
  // touch different HBM and defeat L2 -- effective once POOL*tensor exceeds L2; for very
  // small shapes the working set still fits L2, so read fht vs copy as relative efficiency.
  constexpr int POOL = 8;
  std::vector<std::pair<int64_t, int64_t>> shapes;
  for (int64_t batch : {64, 128, 256}) {
    for (int64_t n : {128, 256, 512, 1024, 2048, 4096, 8192}) {
      shapes.emplace_back(batch, n);
    }
  }
  LOG("\n=== bandwidth: FHT variants vs vector-core copy (warmup=%d, repeats=%d, pool=%d) ===\n", WARMUP, REPEATS,
      POOL);
  LOG("%6s %6s %24s %10s %10s\n", "batch", "N", "op", "us", "GBps");

  for (const auto& sh : shapes) {
    const int64_t batch = sh.first, n = sh.second, elems = batch * n;
    const int64_t xBytes = elems * 2, packedBytes = elems / 2;
    const int64_t copyTraffic = 2 * xBytes, quantTraffic = xBytes + packedBytes;

    // Pools of POOL buffers each; consecutive timed iterations rotate through them.
    void* xDev[POOL]; aclTensor* x[POOL];
    void* yDev[POOL]; aclTensor* y[POOL];
    void* yqDev[POOL]; aclTensor* yq[POOL];
    void* ydDev[POOL]; aclTensor* yd[POOL];
    void* sDev[POOL]; aclTensor* rowScales[POOL];
    for (int p = 0; p < POOL; ++p) {
      DevTensor(xBytes, {batch, n}, ACL_FLOAT16, &xDev[p], &x[p]);
      DevTensor(xBytes, {batch, n}, ACL_FLOAT16, &yDev[p], &y[p]);
      DevTensor(packedBytes, {batch, n / 2}, ACL_INT8, &yqDev[p], &yq[p]);
      DevTensor(packedBytes, {batch, n / 2}, ACL_INT8, &ydDev[p], &yd[p]);
      DevTensor(batch * 4, {batch}, ACL_FLOAT, &sDev[p], &rowScales[p]);
      aclrtMemset(xDev[p], xBytes, 0, xBytes);
    }

    // One repeatable executor per pool slot; workspace shared per op (executors run
    // sequentially on one stream).
    uint64_t ws = 0, wsq = 0, wsd = 0;
    aclOpExecutor *exec[POOL], *execQ[POOL], *execD[POOL];
    for (int p = 0; p < POOL; ++p) {
      aclnnFastHadamardGetWorkspaceSize(x[p], y[p], &ws, &exec[p]);
      aclSetAclOpExecutorRepeatable(exec[p]);
      aclnnFastHadamardQuantGetWorkspaceSize(x[p], nullptr, nullptr, 1.0, 0, 0.0, yq[p], &wsq, &execQ[p]);
      aclSetAclOpExecutorRepeatable(execQ[p]);
      aclnnFastHadamardDynamicQuantGetWorkspaceSize(x[p], 0, yd[p], rowScales[p], &wsd, &execD[p]);
      aclSetAclOpExecutorRepeatable(execD[p]);
    }
    void* wsA = MallocWs(ws);
    void* wsqA = MallocWs(wsq);
    void* wsdA = MallocWs(wsd);

    double copyUbUs = g_trafficCopy ? TimeUs(stream, [&](int i) {
      int p = i % POOL;
      g_trafficCopy(COPY_BLOCK_DIM, stream, static_cast<uint8_t*>(xDev[p]), static_cast<uint8_t*>(yDev[p]),
                    static_cast<uint32_t>(xBytes));
    }) : 0.0;
    double fhtUs = TimeUs(stream, [&](int i) { aclnnFastHadamard(wsA, ws, exec[i % POOL], stream); });
    double quantUs = TimeUs(stream, [&](int i) { aclnnFastHadamardQuant(wsqA, wsq, execQ[i % POOL], stream); });
    double dynUs = TimeUs(stream, [&](int i) { aclnnFastHadamardDynamicQuant(wsdA, wsd, execD[i % POOL], stream); });

    if (g_trafficCopy)
      LOG("%6ld %6ld %24s %10.2f %10.2f\n", batch, n, "copy(ub,vec)", copyUbUs, Gbps(copyTraffic, copyUbUs));
    LOG("%6ld %6ld %24s %10.2f %10.2f\n", batch, n, "fast_hadamard", fhtUs, Gbps(copyTraffic, fhtUs));
    LOG("%6ld %6ld %24s %10.2f %10.2f\n", batch, n, "fast_hadamard_quant", quantUs, Gbps(quantTraffic, quantUs));
    LOG("%6ld %6ld %24s %10.2f %10.2f\n", batch, n, "fast_hadamard_dynamic", dynUs, Gbps(quantTraffic, dynUs));

    for (int p = 0; p < POOL; ++p) {
      aclDestroyTensor(x[p]); aclDestroyTensor(y[p]); aclDestroyTensor(yq[p]);
      aclDestroyTensor(yd[p]); aclDestroyTensor(rowScales[p]);
      aclrtFree(xDev[p]); aclrtFree(yDev[p]); aclrtFree(yqDev[p]); aclrtFree(ydDev[p]); aclrtFree(sDev[p]);
    }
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
