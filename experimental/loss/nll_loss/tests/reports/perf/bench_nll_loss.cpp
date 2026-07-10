/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * NLLLoss aclnn-direct host wall-clock micro-benchmark.
 *
 * This single source is compiled twice with an identical calling convention but
 * linked against two different aclnnNLLLoss implementations:
 *   - "custom"   : linked against opp_deploy/.../op_api/lib/libcust_opapi.so
 *                  (dispatches to the custom ascend910b AICore kernel, resolved
 *                   at runtime via ASCEND_CUSTOM_OPP_PATH).
 *   - "baseline" : linked against CANN builtin lib64/libopapi.so
 *                  (the builtin combined/decomposed NLLLoss implementation).
 *
 * Both binaries share ONE timing methodology (host wall-clock over
 * GetWorkspaceSize + aclnnNLLLoss + aclrtSynchronizeStream), so the per-case
 * numbers are directly comparable and both include host launch overhead.
 *
 * Input tensors are generated deterministically in-harness (fixed per-case
 * seed), so custom and baseline see byte-identical inputs for every case.
 * There is no golden comparison here; correctness is validated separately by
 * the probe/ST harness. This tool measures latency only.
 */
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnn_nll_loss.h"

namespace {

constexpr int kWarmup = 15;   // discarded launches to stabilise caches/tiling
constexpr int kIters = 50;    // timed launches (>= 30 required)
constexpr int kDevice = 0;

// float -> IEEE half (round to nearest even).
uint16_t FloatToHalf(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);  // flush subnormals/zero to signed zero
    }
    if (exp >= 0x1F) {
        return static_cast<uint16_t>(sign | 0x7C00u);  // overflow -> inf
    }
    uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    uint32_t roundBit = mant & 0x1000u;
    if (roundBit != 0 && ((mant & 0x0FFFu) != 0 || (half & 1u) != 0)) {
        half += 1;
    }
    return static_cast<uint16_t>(half);
}

// float -> bfloat16 (round to nearest even).
uint16_t FloatToBf16(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t roundBias = 0x7FFFu + ((x >> 16) & 1u);
    return static_cast<uint16_t>((x + roundBias) >> 16);
}

aclDataType XAcl(const std::string& x)
{
    if (x == "fp32") {
        return ACL_FLOAT;
    }
    if (x == "fp16") {
        return ACL_FLOAT16;
    }
    return ACL_BF16;
}

int XSize(const std::string& x)
{
    return x == "fp32" ? 4 : 2;
}

int RedEnum(const std::string& r)
{
    if (r == "none") {
        return 0;
    }
    if (r == "mean") {
        return 1;
    }
    return 2;  // sum
}

aclTensor* MakeTensor(const std::vector<int64_t>& shape, aclDataType dt, void** devAddr, const void* hostBytes,
                      size_t bytes)
{
    aclrtMalloc(devAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (hostBytes != nullptr) {
        aclrtMemcpy(*devAddr, bytes, hostBytes, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    } else {
        aclrtMemset(*devAddr, bytes, 0, bytes);
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return aclCreateTensor(shape.data(), shape.size(), dt, strides.data(), 0, ACL_FORMAT_ND, shape.data(), shape.size(),
                           *devAddr);
}

// Encode a float vector into raw dtype bytes.
std::vector<char> EncodeX(const std::vector<float>& vals, const std::string& xdt)
{
    if (xdt == "fp32") {
        std::vector<char> out(vals.size() * sizeof(float));
        std::memcpy(out.data(), vals.data(), out.size());
        return out;
    }
    std::vector<char> out(vals.size() * sizeof(uint16_t));
    auto* p = reinterpret_cast<uint16_t*>(out.data());
    for (size_t i = 0; i < vals.size(); i++) {
        p[i] = (xdt == "fp16") ? FloatToHalf(vals[i]) : FloatToBf16(vals[i]);
    }
    return out;
}

struct Case {
    int idx;
    const char* name;
    int64_t N;
    int64_t C;
    const char* xdt;
    const char* red;
    int64_t ign;
};

// >= 8 representative cases. Each dtype {fp32,fp16,bf16} appears with each
// reduction {none,sum,mean}. Single-core small N (256,8) and multi-core large
// N (20000,16 / 65536,32) both appear across dtypes and reductions.
const Case kCases[] = {
    {0, "fp32_none_small", 256, 8, "fp32", "none", -100},
    {1, "fp32_sum_large", 20000, 16, "fp32", "sum", -100},
    {2, "fp32_mean_xlarge", 65536, 32, "fp32", "mean", -100},
    {3, "fp16_none_large", 20000, 16, "fp16", "none", -100},
    {4, "fp16_sum_small", 256, 8, "fp16", "sum", -100},
    {5, "fp16_mean_xlarge", 65536, 32, "fp16", "mean", -100},
    {6, "bf16_none_xlarge", 65536, 32, "bf16", "none", -100},
    {7, "bf16_sum_large", 20000, 16, "bf16", "sum", -100},
    {8, "bf16_mean_small", 256, 8, "bf16", "mean", -100},
};

int RunCase(const Case& c, aclrtStream stream)
{
    const std::string xdt = c.xdt;
    const std::string red = c.red;
    const int xsz = XSize(xdt);
    const int64_t N = c.N;
    const int64_t Cc = c.C;

    // Deterministic inputs: identical bytes for custom and baseline runs.
    std::mt19937 rng(0x5eed0000u + static_cast<uint32_t>(c.idx));
    std::uniform_real_distribution<float> du(-5.0f, 5.0f);
    std::uniform_real_distribution<float> dw(0.1f, 2.0f);
    std::uniform_int_distribution<int64_t> dt(0, Cc - 1);

    std::vector<float> xF(static_cast<size_t>(N * Cc));
    for (auto& v : xF) {
        v = du(rng);
    }
    std::vector<float> wF(static_cast<size_t>(Cc));
    for (auto& v : wF) {
        v = dw(rng);
    }
    std::vector<int64_t> tI(static_cast<size_t>(N));
    for (auto& v : tI) {
        v = dt(rng);
    }

    std::vector<char> xBytes = EncodeX(xF, xdt);
    std::vector<char> wBytes = EncodeX(wF, xdt);

    void* xd = nullptr;
    void* td = nullptr;
    void* wd = nullptr;
    void* od = nullptr;
    void* twd = nullptr;
    void* ws = nullptr;

    aclTensor* self = MakeTensor({N, Cc}, XAcl(xdt), &xd, xBytes.data(), static_cast<size_t>(N * Cc) * xsz);
    aclTensor* target = MakeTensor({N}, ACL_INT64, &td, tI.data(), static_cast<size_t>(N) * sizeof(int64_t));
    aclTensor* weight = MakeTensor({Cc}, XAcl(xdt), &wd, wBytes.data(), static_cast<size_t>(Cc) * xsz);
    const int64_t outN = (red == "none") ? N : 1;
    std::vector<int64_t> outShape = (red == "none") ? std::vector<int64_t>{N} : std::vector<int64_t>{1};
    aclTensor* out = MakeTensor(outShape, XAcl(xdt), &od, nullptr, static_cast<size_t>(outN) * xsz);
    aclTensor* totalWeight = MakeTensor({1}, XAcl(xdt), &twd, nullptr, static_cast<size_t>(xsz));

    const int64_t redEnum = RedEnum(red);

    // Probe workspace size once and allocate a reusable buffer.
    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    aclnnStatus ret =
        aclnnNLLLossGetWorkspaceSize(self, target, weight, redEnum, c.ign, out, totalWeight, &wsSize, &exec);
    if (ret != ACL_SUCCESS) {
        printf("CASE|idx=%d|name=%s|dtype=%s|red=%s|N=%ld|C=%ld|status=FAIL_GETWS|ret=%d\n", c.idx, c.name, c.xdt,
               c.red, static_cast<long>(N), static_cast<long>(Cc), static_cast<int>(ret));
        return -1;
    }
    uint64_t wsCap = wsSize;
    if (wsCap > 0) {
        aclrtMalloc(&ws, wsCap, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    // Execute the probe launch so the probed executor is consumed (not leaked).
    ret = aclnnNLLLoss(ws, wsSize, exec, stream);
    if (ret != ACL_SUCCESS) {
        printf("CASE|idx=%d|name=%s|dtype=%s|red=%s|N=%ld|C=%ld|status=FAIL_EXEC|ret=%d\n", c.idx, c.name, c.xdt,
               c.red, static_cast<long>(N), static_cast<long>(Cc), static_cast<int>(ret));
        return -1;
    }
    aclrtSynchronizeStream(stream);

    // Warmup.
    for (int i = 0; i < kWarmup; i++) {
        uint64_t s = 0;
        aclOpExecutor* e = nullptr;
        aclnnNLLLossGetWorkspaceSize(self, target, weight, redEnum, c.ign, out, totalWeight, &s, &e);
        if (s > wsCap) {
            if (ws != nullptr) {
                aclrtFree(ws);
            }
            wsCap = s;
            aclrtMalloc(&ws, wsCap, ACL_MEM_MALLOC_HUGE_FIRST);
        }
        aclnnNLLLoss(ws, s, e, stream);
        aclrtSynchronizeStream(stream);
    }

    // Timed loop: host wall-clock over the full two-phase call + sync.
    double totalUs = 0.0;
    double minUs = 1e30;
    double maxUs = 0.0;
    for (int i = 0; i < kIters; i++) {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t s = 0;
        aclOpExecutor* e = nullptr;
        aclnnNLLLossGetWorkspaceSize(self, target, weight, redEnum, c.ign, out, totalWeight, &s, &e);
        aclnnNLLLoss(ws, s, e, stream);
        aclrtSynchronizeStream(stream);
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        totalUs += us;
        minUs = us < minUs ? us : minUs;
        maxUs = us > maxUs ? us : maxUs;
    }
    double avgUs = totalUs / kIters;

    printf("CASE|idx=%d|name=%s|dtype=%s|red=%s|N=%ld|C=%ld|ign=%ld|ws=%lu|iters=%d|avg_us=%.3f|min_us=%.3f|max_us=%.3f|status=OK\n",
           c.idx, c.name, c.xdt, c.red, static_cast<long>(N), static_cast<long>(Cc), static_cast<long>(c.ign),
           static_cast<unsigned long>(wsSize), kIters, avgUs, minUs, maxUs);

    aclDestroyTensor(self);
    aclDestroyTensor(target);
    aclDestroyTensor(weight);
    aclDestroyTensor(out);
    aclDestroyTensor(totalWeight);
    aclrtFree(xd);
    aclrtFree(td);
    aclrtFree(wd);
    aclrtFree(od);
    aclrtFree(twd);
    if (ws != nullptr) {
        aclrtFree(ws);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    const char* label = (argc > 1) ? argv[1] : "unknown";
    const char* customOpp = std::getenv("ASCEND_CUSTOM_OPP_PATH");
    printf("BENCH|label=%s|ASCEND_CUSTOM_OPP_PATH=%s\n", label, customOpp ? customOpp : "(unset)");

    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        printf("FATAL aclInit ret=%d\n", static_cast<int>(ret));
        return 1;
    }
    ret = aclrtSetDevice(kDevice);
    if (ret != ACL_SUCCESS) {
        printf("FATAL aclrtSetDevice ret=%d\n", static_cast<int>(ret));
        return 1;
    }
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        printf("FATAL aclrtCreateStream ret=%d\n", static_cast<int>(ret));
        return 1;
    }

    int rc = 0;
    for (const auto& c : kCases) {
        if (RunCase(c, stream) != 0) {
            rc = 1;
        }
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(kDevice);
    aclFinalize();
    return rc;
}
