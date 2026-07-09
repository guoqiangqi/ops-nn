/**
 * Perf harness for aclnnMaxUnpool2d / aclnnMaxUnpool3d.
 * Times the full two-stage aclnn call (GetWorkspaceSize + exec + sync) over N iters,
 * for bf16 vs fp16 and int32 vs int64 indices, to check perf parity.
 * Link against cust_opapi (vendor custom_nn). Compile on device (see _mu_perf_build.sh).
 */
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_max_unpool2d.h"
#include "aclnn_max_unpool3d.h"

#define CK(expr) do { auto _r = (expr); if (_r != ACL_SUCCESS) { printf("FAIL %s -> %d\n", #expr, (int)_r); return -1; } } while (0)

static uint16_t F2BF16(float x){ uint32_t u; std::memcpy(&u,&x,4); return (uint16_t)(u>>16); }

template <typename T>
static int mkTensor(const std::vector<T>& host, const std::vector<int64_t>& shape, void** dev,
                    aclDataType dt, aclTensor** t) {
  int64_t n = 1; for (auto s : shape) n *= s;
  size_t sz = n * sizeof(T);
  if (aclrtMalloc(dev, sz, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return -1;
  if (aclrtMemcpy(*dev, sz, host.data(), sz, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) return -1;
  std::vector<int64_t> st(shape.size(), 1);
  for (int i = (int)shape.size() - 2; i >= 0; i--) st[i] = shape[i+1] * st[i+1];
  *t = aclCreateTensor(shape.data(), shape.size(), dt, st.data(), 0, ACL_FORMAT_ND,
                       shape.data(), shape.size(), *dev);
  return *t ? 0 : -1;
}

// 2d: self [N,C,H,W] -> out [N,C,oH,oW]; identity-style valid indices (i % outLen)
template <typename SelfT, typename IdxT>
int perf2d(const char* tag, aclDataType selfDt, aclDataType idxDt, aclrtStream stream, int iters) {
  std::vector<int64_t> selfShape = {8, 16, 64, 64}, outShape = {8, 16, 128, 128};
  std::vector<int64_t> outputSize = {128, 128};
  int64_t rows = 8 * 16, L = 64 * 64, outLen = 128 * 128;
  std::vector<SelfT> selfH(rows * L);
  for (size_t i = 0; i < selfH.size(); i++) selfH[i] = (SelfT)((i % 7) + 1);
  std::vector<IdxT> idxH(rows * L);
  for (int64_t r = 0; r < rows; r++) for (int64_t k = 0; k < L; k++) idxH[r*L+k] = (IdxT)(k % outLen);
  std::vector<SelfT> outH(rows * outLen, (SelfT)0);

  void *sd=nullptr,*id=nullptr,*od=nullptr; aclTensor *self=nullptr,*idx=nullptr,*out=nullptr;
  if (mkTensor(selfH, selfShape, &sd, selfDt, &self)) return -1;
  if (mkTensor(idxH, selfShape, &id, idxDt, &idx)) return -1;
  if (mkTensor(outH, outShape, &od, selfDt, &out)) return -1;
  const aclIntArray* osz = aclCreateIntArray(outputSize.data(), outputSize.size());

  auto once = [&]() -> int {
    uint64_t ws = 0; aclOpExecutor* exe = nullptr;
    CK(aclnnMaxUnpool2dGetWorkspaceSize(self, idx, osz, out, &ws, &exe));
    void* wsd = nullptr; if (ws) CK(aclrtMalloc(&wsd, ws, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclnnMaxUnpool2d(wsd, ws, exe, stream));
    CK(aclrtSynchronizeStream(stream));
    if (ws) aclrtFree(wsd);
    return 0;
  };
  for (int i = 0; i < 5; i++) if (once()) return -1;            // warmup
  auto t0 = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < iters; i++) if (once()) return -1;
  auto t1 = std::chrono::high_resolution_clock::now();
  double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
  printf("[2d] %-14s %8.2f us/call\n", tag, us);

  aclDestroyTensor(self); aclDestroyTensor(idx); aclDestroyTensor(out); aclDestroyIntArray(osz);
  aclrtFree(sd); aclrtFree(id); aclrtFree(od);
  return 0;
}

// 3d: self [N,C,D,H,W] -> out [N,C,oD,oH,oW]
template <typename SelfT, typename IdxT>
int perf3d(const char* tag, aclDataType selfDt, aclDataType idxDt, aclrtStream stream, int iters) {
  std::vector<int64_t> selfShape = {4, 8, 8, 16, 16}, outShape = {4, 8, 16, 32, 32};
  std::vector<int64_t> outputSize = {16, 32, 32}, stride = {1, 1, 1}, padding = {0, 0, 0};
  int64_t rows = 4 * 8, L = 8 * 16 * 16, outLen = 16 * 32 * 32;
  std::vector<SelfT> selfH(rows * L);
  for (size_t i = 0; i < selfH.size(); i++) selfH[i] = (SelfT)((i % 7) + 1);
  std::vector<IdxT> idxH(rows * L);
  for (int64_t r = 0; r < rows; r++) for (int64_t k = 0; k < L; k++) idxH[r*L+k] = (IdxT)(k % outLen);
  std::vector<SelfT> outH(rows * outLen, (SelfT)0);

  void *sd=nullptr,*id=nullptr,*od=nullptr; aclTensor *self=nullptr,*idx=nullptr,*out=nullptr;
  if (mkTensor(selfH, selfShape, &sd, selfDt, &self)) return -1;
  if (mkTensor(idxH, selfShape, &id, idxDt, &idx)) return -1;
  if (mkTensor(outH, outShape, &od, selfDt, &out)) return -1;
  const aclIntArray* osz = aclCreateIntArray(outputSize.data(), outputSize.size());
  const aclIntArray* str = aclCreateIntArray(stride.data(), stride.size());
  const aclIntArray* pad = aclCreateIntArray(padding.data(), padding.size());

  auto once = [&]() -> int {
    uint64_t ws = 0; aclOpExecutor* exe = nullptr;
    CK(aclnnMaxUnpool3dGetWorkspaceSize(self, idx, osz, str, pad, out, &ws, &exe));
    void* wsd = nullptr; if (ws) CK(aclrtMalloc(&wsd, ws, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclnnMaxUnpool3d(wsd, ws, exe, stream));
    CK(aclrtSynchronizeStream(stream));
    if (ws) aclrtFree(wsd);
    return 0;
  };
  for (int i = 0; i < 5; i++) if (once()) return -1;
  auto t0 = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < iters; i++) if (once()) return -1;
  auto t1 = std::chrono::high_resolution_clock::now();
  double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
  printf("[3d] %-14s %8.2f us/call\n", tag, us);

  aclDestroyTensor(self); aclDestroyTensor(idx); aclDestroyTensor(out);
  aclDestroyIntArray(osz); aclDestroyIntArray(str); aclDestroyIntArray(pad);
  aclrtFree(sd); aclrtFree(id); aclrtFree(od);
  return 0;
}

int main() {
  CK(aclInit(nullptr)); CK(aclrtSetDevice(0));
  aclrtStream stream; CK(aclrtCreateStream(&stream));
  const int N = 50;
  printf("==== MaxUnpool2d perf (shape 8x16x64x64 -> 128x128, %d iters) ====\n", N);
  perf2d<uint16_t, int64_t>("bf16+int64", ACL_BF16,  ACL_INT64, stream, N);
  perf2d<uint16_t, int32_t>("bf16+int32", ACL_BF16,  ACL_INT32, stream, N);
  perf2d<uint16_t, int64_t>("fp16+int64", ACL_FLOAT16, ACL_INT64, stream, N);  // store as 16-bit, dtype fp16
  perf2d<uint16_t, int32_t>("fp16+int32", ACL_FLOAT16, ACL_INT32, stream, N);
  printf("==== MaxUnpool3d perf (shape 4x8x8x16x16 -> 16x32x32, %d iters) ====\n", N);
  perf3d<uint16_t, int64_t>("bf16+int64", ACL_BF16,  ACL_INT64, stream, N);
  perf3d<uint16_t, int32_t>("bf16+int32", ACL_BF16,  ACL_INT32, stream, N);
  perf3d<uint16_t, int64_t>("fp16+int64", ACL_FLOAT16, ACL_INT64, stream, N);
  perf3d<uint16_t, int32_t>("fp16+int32", ACL_FLOAT16, ACL_INT32, stream, N);
  aclrtDestroyStream(stream); aclrtResetDevice(0); aclFinalize();
  return 0;
}
