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
#include <fstream>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_fast_hadamard.h"
#include "aclnnop/aclnn_fast_hadamard_quant.h"
#include "aclnnop/aclnn_fast_hadamard_dynamic_quant.h"
#include "aclnnop/aclnn_rotate_quant.h"  // matmul-based rotate+int8-quant baseline

#define CHECK_RET(cond, expr) do { if (!(cond)) { expr; } } while (0)
#define LOG(msg, ...) do { printf(msg, ##__VA_ARGS__); } while (0)

// Correctness shape (must match gen_data.py BATCH/N).
constexpr int64_t CB = 8;
constexpr int64_t CN = 4096;
constexpr int WARMUP = 8;
constexpr int REPEATS = 64;  // must be >= POOL so the timed loop cycles the whole buffer pool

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
  // touch different HBM and defeat L2 -- effective once POOL*tensor exceeds L2 AND
  // repeats >= POOL (else the timed loop only touches `repeats` distinct buffers). At the
  // larger grid points POOL*tensor > L2 -> the copy reads real HBM; tiny shapes still fit
  // cache (data too small to escape), so read those fht-vs-copy as relative efficiency.
  constexpr int POOL = 16;
  std::vector<std::pair<int64_t, int64_t>> shapes;
  for (int64_t batch : {8192}) {
    for (int64_t n : {128, 256, 512, 1024}) {
      shapes.emplace_back(batch, n);
    }
  }
  LOG("\n=== FHT variants: per-call latency (warmup=%d, repeats=%d, pool=%d) ===\n", WARMUP, REPEATS, POOL);
  LOG("(run under msprof for the MTE/Vector pipe breakdown -> memory-bound fraction)\n");
  LOG("%6s %6s %24s %12s\n", "batch", "N", "op", "us");

  for (const auto& sh : shapes) {
    const int64_t batch = sh.first, n = sh.second, elems = batch * n;
    const int64_t xBytes = elems * 2, packedBytes = elems / 2;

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

    double fhtUs = TimeUs(stream, [&](int i) { aclnnFastHadamard(wsA, ws, exec[i % POOL], stream); });
    double quantUs = TimeUs(stream, [&](int i) { aclnnFastHadamardQuant(wsqA, wsq, execQ[i % POOL], stream); });
    double dynUs = TimeUs(stream, [&](int i) { aclnnFastHadamardDynamicQuant(wsdA, wsd, execD[i % POOL], stream); });

    // Apples-to-apples baseline: RotateQuant does the SAME Hadamard rotation via a
    // cube matmul (x[batch,n] @ rotation[n,n]) fused with per-row dynamic int8 quant
    // -- the cube counterpart to fast_hadamard_dynamic's vector-butterfly + int4.
    // Reuses the x pool; rotation is a constant n x n Hadamard loaded from gen_data.
    // K=N=n must satisfy RotateQuant's K<=1024 / N>=128, so skip n outside that range.
    double rotqUs = -1.0;
    if (n >= 128 && n <= 1024) {
      std::vector<char> hBytes = ReadBin("input/hadamard_" + std::to_string(n) + ".bin");
      void* rotDev = nullptr; aclTensor* rot = nullptr;
      DevTensor(n * n * 2, {n, n}, ACL_FLOAT16, &rotDev, &rot);
      if (static_cast<int64_t>(hBytes.size()) == n * n * 2) {
        aclrtMemcpy(rotDev, n * n * 2, hBytes.data(), hBytes.size(), ACL_MEMCPY_HOST_TO_DEVICE);
      } else {
        LOG("[WARN] missing input/hadamard_%ld.bin (run gen_data.py); using zeros\n", n);
        aclrtMemset(rotDev, n * n * 2, 0, n * n * 2);
      }
      void* yrDev[POOL]; aclTensor* yr[POOL];   // int8 [batch, n] (full width, not packed)
      void* srDev[POOL]; aclTensor* sr[POOL];   // float [batch] per-row scale
      for (int p = 0; p < POOL; ++p) {
        DevTensor(elems, {batch, n}, ACL_INT8, &yrDev[p], &yr[p]);
        DevTensor(batch * 4, {batch}, ACL_FLOAT, &srDev[p], &sr[p]);
      }
      uint64_t wsr = 0; aclOpExecutor* execR[POOL]; bool ok = true;
      char roundMode[] = "rint";
      for (int p = 0; p < POOL; ++p) {
        auto r = aclnnRotateQuantGetWorkspaceSize(x[p], rot, nullptr, -1, roundMode, 0, 0.0, false,
                                                  yr[p], sr[p], &wsr, &execR[p]);
        if (r != ACL_SUCCESS) { LOG("[WARN] RotateQuant GetWs %d (skipping n=%ld)\n", r, n); ok = false; break; }
        aclSetAclOpExecutorRepeatable(execR[p]);
      }
      if (ok) {
        void* wsrA = MallocWs(wsr);
        rotqUs = TimeUs(stream, [&](int i) { aclnnRotateQuant(wsrA, wsr, execR[i % POOL], stream); });
        if (wsrA) aclrtFree(wsrA);
      }
      for (int p = 0; p < POOL; ++p) {
        aclDestroyTensor(yr[p]); aclDestroyTensor(sr[p]);
        aclrtFree(yrDev[p]); aclrtFree(srDev[p]);
      }
      aclDestroyTensor(rot); aclrtFree(rotDev);
    }

    LOG("%6ld %6ld %24s %12.2f\n", batch, n, "fast_hadamard", fhtUs);
    LOG("%6ld %6ld %24s %12.2f\n", batch, n, "fast_hadamard_quant", quantUs);
    LOG("%6ld %6ld %24s %12.2f\n", batch, n, "fast_hadamard_dynamic", dynUs);
    if (rotqUs >= 0)
      LOG("%6ld %6ld %24s %12.2f\n", batch, n, "rotate_quant_int8", rotqUs);
    else
      LOG("%6ld %6ld %24s %12s\n", batch, n, "rotate_quant_int8", "-");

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

// Profiling mode for msprof. Each launch reads a FRESH, never-touched buffer, so the
// kernel's first read is a cold miss -> real HBM (no L2 reuse, at any size). No memset
// (warming would cache it). Each op gets its own disjoint set of buffers, so one op's
// reads don't warm the next op's input. The three op names are distinct, so a single
// msprof run over this cleanly separates them.
static int RunProfileShape(aclrtStream stream, int64_t batch, int64_t n) {
  constexpr int IT = 8;  // launches per op, one fresh buffer each
  const int64_t elems = batch * n, xBytes = elems * 2, packedBytes = elems / 2;

  void *xF[IT], *yF[IT], *xQ[IT], *yQ[IT], *xD[IT], *yD[IT], *sD[IT];
  aclTensor *xFt[IT], *yFt[IT], *xQt[IT], *yQt[IT], *xDt[IT], *yDt[IT], *sDt[IT];
  for (int i = 0; i < IT; ++i) {
    DevTensor(xBytes, {batch, n}, ACL_FLOAT16, &xF[i], &xFt[i]);
    DevTensor(xBytes, {batch, n}, ACL_FLOAT16, &yF[i], &yFt[i]);
    DevTensor(xBytes, {batch, n}, ACL_FLOAT16, &xQ[i], &xQt[i]);
    DevTensor(packedBytes, {batch, n / 2}, ACL_INT8, &yQ[i], &yQt[i]);
    DevTensor(xBytes, {batch, n}, ACL_FLOAT16, &xD[i], &xDt[i]);
    DevTensor(packedBytes, {batch, n / 2}, ACL_INT8, &yD[i], &yDt[i]);
    DevTensor(batch * 4, {batch}, ACL_FLOAT, &sD[i], &sDt[i]);
  }
  // No memset: buffers stay untouched until each kernel's first read (cold -> HBM).

  uint64_t ws = 0, wsq = 0, wsd = 0;
  aclOpExecutor *execF[IT], *execQ[IT], *execD[IT];
  for (int i = 0; i < IT; ++i) {
    aclnnFastHadamardGetWorkspaceSize(xFt[i], yFt[i], &ws, &execF[i]);
    aclSetAclOpExecutorRepeatable(execF[i]);
    aclnnFastHadamardQuantGetWorkspaceSize(xQt[i], nullptr, nullptr, 1.0, 0, 0.0, yQt[i], &wsq, &execQ[i]);
    aclSetAclOpExecutorRepeatable(execQ[i]);
    aclnnFastHadamardDynamicQuantGetWorkspaceSize(xDt[i], 0, yDt[i], sDt[i], &wsd, &execD[i]);
    aclSetAclOpExecutorRepeatable(execD[i]);
  }
  void* wsA = MallocWs(ws);
  void* wsqA = MallocWs(wsq);
  void* wsdA = MallocWs(wsd);

  // Each launch i hits a fresh buffer/executor -> cold HBM load, no L2 reuse, no warmup.
  for (int i = 0; i < IT; ++i) aclnnFastHadamard(wsA, ws, execF[i], stream);
  for (int i = 0; i < IT; ++i) aclnnFastHadamardQuant(wsqA, wsq, execQ[i], stream);
  for (int i = 0; i < IT; ++i) aclnnFastHadamardDynamicQuant(wsdA, wsd, execD[i], stream);
  aclrtSynchronizeStream(stream);
  LOG("[INFO] profiled batch=%ld N=%ld (fresh buffer/launch, x%d each op)\n", batch, n, IT);

  for (int i = 0; i < IT; ++i) {
    aclDestroyTensor(xFt[i]); aclDestroyTensor(yFt[i]); aclDestroyTensor(xQt[i]); aclDestroyTensor(yQt[i]);
    aclDestroyTensor(xDt[i]); aclDestroyTensor(yDt[i]); aclDestroyTensor(sDt[i]);
    aclrtFree(xF[i]); aclrtFree(yF[i]); aclrtFree(xQ[i]); aclrtFree(yQ[i]);
    aclrtFree(xD[i]); aclrtFree(yD[i]); aclrtFree(sD[i]);
  }
  if (wsA) aclrtFree(wsA);
  if (wsqA) aclrtFree(wsqA);
  if (wsdA) aclrtFree(wsdA);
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

  // Profiling mode (driven by run.sh under msprof, one shape per process): if
  // FHT_PROF_N is set, just run the 3 ops at that shape for the profiler and exit.
  const char* profN = std::getenv("FHT_PROF_N");
  if (profN != nullptr) {
    const char* profB = std::getenv("FHT_PROF_BATCH");
    ret = RunProfileShape(stream, profB ? atoi(profB) : 256, atoi(profN));
  } else {
    ret = RunCorrectness(stream);
    CHECK_RET(ret == 0, return ret);
    ret = RunPerf(stream);
    CHECK_RET(ret == 0, return ret);
  }

  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
