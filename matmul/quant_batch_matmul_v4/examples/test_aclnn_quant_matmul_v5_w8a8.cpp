/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * 310P W8A8 KG(pergroup) 精度测试：aclnnQuantMatmulV5 直调 + 宿主 FP64 golden 对拍。
 *
 * 契约: x1 INT8 (m,k) / x2 INT8 (n,k) transposeX2=true / x1Scale FP32 (m,)
 *       x2Scale FP32 (k/gs,n) / bias FP32 (n,) 可选 / out FP16 (m,n) / groupSize=gs
 * 公式: y[m,n] = x1Scale[m] * Σ_j x2Scale[j,n] * (Σ_{k∈Gj} x1[m,k]*x2[n,k]) + bias[n]
 *
 * 用例集来自 tests/w8a8-test-cases.md（代表性子集，含 decode GEMV / 多token尾块 / prefill /
 * gs 变体 / 边界值 / bias）。
 */

#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_quant_matmul_v5.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

static int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t s = 1;
    for (auto d : shape) {
        s *= d;
    }
    return s;
}

static int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

static void Finalize(int32_t deviceId, aclrtStream stream)
{
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
}

template <typename T>
static int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                           aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

/* fp16 (half) 与 fp32 互转（宿主侧软件实现） */
static float Fp16ToFp32(uint16_t h)
{
    uint32_t sign = (h >> 15) & 0x1;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t frac = h & 0x3FF;
    float val;
    if (exp == 0) {
        val = std::ldexp(static_cast<float>(frac), -24);  // 次正规
    } else if (exp == 31) {
        val = (frac == 0) ? INFINITY : NAN;
    } else {
        val = std::ldexp(1.0f + static_cast<float>(frac) / 1024.0f, static_cast<int>(exp) - 15);
    }
    return sign ? -val : val;
}

/* 确定性 LCG，保证可复现 */
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    uint64_t Next()
    {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return s >> 33;
    }
    int8_t Int8()
    {
        return static_cast<int8_t>(Next() % 239 - 119);
    }
    float ScaleF32()
    {
        return static_cast<float>(Next() % 10000) / 1000000.0f + 1e-5f;  // [1e-5, 1.005e-2]
    }
};

struct CaseResult {
    int64_t m, n, k, gs;
    bool hasBias;
    double maxAbsErr, meanAbsErr, cosSim;
    bool pass;
};

static bool RunCase(int32_t deviceId, aclrtStream& stream, int64_t m, int64_t n, int64_t k, int64_t gs, bool hasBias,
                    int fillMode, CaseResult& cr)
{
    cr.m = m;
    cr.n = n;
    cr.k = k;
    cr.gs = gs;
    cr.hasBias = hasBias;

    std::vector<int64_t> x1Shape = {m, k};
    std::vector<int64_t> x2Shape = {n, k};           // (n,k)，transposeX2=true
    std::vector<int64_t> x1ScaleShape = {m};
    std::vector<int64_t> x2ScaleShape = {k / gs, n};
    std::vector<int64_t> biasShape = {n};
    std::vector<int64_t> outShape = {m, n};

    Lcg rng(42u + static_cast<uint64_t>(m * 1000003 + n * 1009 + k * 7 + gs));

    std::vector<int8_t> x1Host(static_cast<size_t>(m * k));
    std::vector<int8_t> x2Host(static_cast<size_t>(n * k));
    std::vector<float> x1sHost(static_cast<size_t>(m));
    std::vector<float> x2sHost(static_cast<size_t>((k / gs) * n));
    std::vector<float> biasHost(static_cast<size_t>(n), 0.0f);
    for (auto& v : x1Host) {
        v = rng.Int8();
    }
    for (auto& v : x2Host) {
        v = rng.Int8();
    }
    for (auto& v : x1sHost) {
        v = rng.ScaleF32();
    }
    for (auto& v : x2sHost) {
        v = rng.ScaleF32();
    }
    if (hasBias) {
        for (auto& v : biasHost) {
            v = static_cast<float>(rng.Next() % 2000) / 100.0f - 10.0f;
        }
    }
    if (fillMode == 1) {  // 边界: x1 全 -128
        for (auto& v : x1Host) {
            v = -128;
        }
    } else if (fillMode == 2) {  // 边界: x2 全 +127
        for (auto& v : x2Host) {
            v = 127;
        }
    } else if (fillMode == 3) {  // 边界: x2 全零
        for (auto& v : x2Host) {
            v = 0;
        }
    } else if (fillMode == 4) {  // 边界: x1Scale 全零
        for (auto& v : x1sHost) {
            v = 0.0f;
        }
    }

    void* x1Dev = nullptr;
    void* x2Dev = nullptr;
    void* x1sDev = nullptr;
    void* x2sDev = nullptr;
    void* biasDev = nullptr;
    void* outDev = nullptr;
    aclTensor* x1 = nullptr;
    aclTensor* x2 = nullptr;
    aclTensor* x1s = nullptr;
    aclTensor* x2s = nullptr;
    aclTensor* bias = nullptr;
    aclTensor* out = nullptr;
    int ret = CreateAclTensor(x1Host, x1Shape, &x1Dev, aclDataType::ACL_INT8, &x1);
    CHECK_RET(ret == 0, printf("[%ldx%ldx%ld gs=%ld] create x1 failed\n", m, n, k, gs); return false);
    /* N1: x2 物理布局为分形序 [kf][ng][16n][32B]（kf=k/32、ng=n/16 全局分形）。
     * golden 仍按行主序 x2Host 计算，此处仅重排上传数据。 */
    std::vector<int8_t> x2Fractal(static_cast<size_t>(n * k));
    {
        const int64_t kfNum = k / 32;
        const int64_t ngNum = n / 16;
        for (int64_t kf = 0; kf < kfNum; ++kf) {
            for (int64_t ng = 0; ng < ngNum; ++ng) {
                for (int64_t r = 0; r < 16; ++r) {
                    std::memcpy(&x2Fractal[static_cast<size_t>(((kf * ngNum + ng) * 16 + r) * 32)],
                                &x2Host[static_cast<size_t>((ng * 16 + r) * k + kf * 32)], 32);
                }
            }
        }
    }
    ret = CreateAclTensor(x2Fractal, x2Shape, &x2Dev, aclDataType::ACL_INT8, &x2);
    CHECK_RET(ret == 0, printf("[%ldx%ldx%ld gs=%ld] create x2 failed\n", m, n, k, gs); return false);
    ret = CreateAclTensor(x1sHost, x1ScaleShape, &x1sDev, aclDataType::ACL_FLOAT, &x1s);
    CHECK_RET(ret == 0, printf("[%ldx%ldx%ld gs=%ld] create x1Scale failed\n", m, n, k, gs); return false);
    ret = CreateAclTensor(x2sHost, x2ScaleShape, &x2sDev, aclDataType::ACL_FLOAT, &x2s);
    CHECK_RET(ret == 0, printf("[%ldx%ldx%ld gs=%ld] create x2Scale failed\n", m, n, k, gs); return false);
    if (hasBias) {
        ret = CreateAclTensor(biasHost, biasShape, &biasDev, aclDataType::ACL_FLOAT, &bias);
        CHECK_RET(ret == 0, printf("[%ldx%ldx%ld gs=%ld] create bias failed\n", m, n, k, gs); return false);
    }
    {
        std::vector<uint16_t> outHost(static_cast<size_t>(m * n), 0);
        ret = CreateAclTensor(outHost, outShape, &outDev, aclDataType::ACL_FLOAT16, &out);
        CHECK_RET(ret == 0, printf("[%ldx%ldx%ld gs=%ld] create out failed\n", m, n, k, gs); return false);
    }

    // 调用 aclnnQuantMatmulV5
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    auto aclRet = aclnnQuantMatmulV5GetWorkspaceSize(x1, x2, x1s, x2s, nullptr, nullptr, nullptr, nullptr, bias,
                                                     /*transposeX1=*/false, /*transposeX2=*/true, gs, out, &wsSize,
                                                     &executor);
    if (aclRet != 0) {
        printf("[%ldx%ldx%ld gs=%ld] GetWorkspaceSize FAILED: %d\n", m, n, k, gs, static_cast<int>(aclRet));
        aclDestroyTensor(x1);
        aclDestroyTensor(x2);
        aclDestroyTensor(x1s);
        aclDestroyTensor(x2s);
        if (bias != nullptr) {
            aclDestroyTensor(bias);
        }
        aclDestroyTensor(out);
        return false;
    }
    void* ws = nullptr;
    if (wsSize > 0) {
        auto mret = aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(mret == ACL_SUCCESS, printf("ws malloc failed\n"); return false);
    }
    aclRet = aclnnQuantMatmulV5(ws, wsSize, executor, stream);
    if (aclRet != 0) {
        printf("[%ldx%ldx%ld gs=%ld] aclnnQuantMatmulV5 FAILED: %d\n", m, n, k, gs, static_cast<int>(aclRet));
        return false;
    }
    auto sret = aclrtSynchronizeStream(stream);
    CHECK_RET(sret == ACL_SUCCESS, printf("sync stream failed\n"); return false);

    // 取回输出
    std::vector<uint16_t> outHost(static_cast<size_t>(m * n), 0);
    sret = aclrtMemcpy(outHost.data(), outHost.size() * sizeof(uint16_t), outDev, outHost.size() * sizeof(uint16_t),
                       ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(sret == ACL_SUCCESS, printf("copyout failed\n"); return false);

    // 宿主 FP64 golden
    double maxAbs = 0.0;
    double sumAbs = 0.0;
    double dot = 0.0, gn2 = 0.0, on2 = 0.0;
    int64_t nOut = m * n;
    for (int64_t r = 0; r < m; ++r) {
        for (int64_t c = 0; c < n; ++c) {
            double acc = 0.0;
            for (int64_t j = 0; j < k / gs; ++j) {
                double g = 0.0;
                for (int64_t t = 0; t < gs; ++t) {
                    int64_t kk = j * gs + t;
                    g += static_cast<double>(x1Host[r * k + kk]) * static_cast<double>(x2Host[c * k + kk]);
                }
                acc += g * static_cast<double>(x2sHost[j * n + c]);
            }
            acc *= static_cast<double>(x1sHost[r]);
            if (hasBias) {
                acc += static_cast<double>(biasHost[c]);
            }
            double got = static_cast<double>(Fp16ToFp32(outHost[r * n + c]));
            double err = std::fabs(acc - got);
            if (err > maxAbs) {
                maxAbs = err;
            }
            sumAbs += err;
            dot += acc * got;
            gn2 += acc * acc;
            on2 += got * got;
        }
    }
    cr.maxAbsErr = maxAbs;
    cr.meanAbsErr = sumAbs / static_cast<double>(nOut);
    cr.cosSim = (gn2 == 0.0 && on2 == 0.0) ? 1.0 : dot / (std::sqrt(gn2) * std::sqrt(on2) + 1e-300);
    cr.pass = (cr.cosSim >= 0.999) && (maxAbs <= 0.51);  // fp16 量化容差 + 余弦阈值

    (void)aclDestroyTensor(x1);
    (void)aclDestroyTensor(x2);
    (void)aclDestroyTensor(x1s);
    (void)aclDestroyTensor(x2s);
    if (bias != nullptr) {
        (void)aclDestroyTensor(bias);
    }
    (void)aclDestroyTensor(out);
    if (ws != nullptr) {
        (void)aclrtFree(ws);
    }
    (void)aclrtFree(x1Dev);
    (void)aclrtFree(x2Dev);
    (void)aclrtFree(x1sDev);
    (void)aclrtFree(x2sDev);
    if (biasDev != nullptr) {
        (void)aclrtFree(biasDev);
    }
    (void)aclrtFree(outDev);
    return true;
}

int main(int argc, char** argv)
{
    int32_t deviceId = (argc > 1) ? atoi(argv[1]) : 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, printf("init failed %d\n", ret); return ret);

    struct CaseDef {
        int64_t m, n, k, gs;
        bool bias;
        int fill;
        const char* tag;
    };
    std::vector<CaseDef> cases = {
        {1, 16, 32, 32, false, 0, "minimal"},
        {2, 128, 256, 32, false, 0, "small"},
        {1, 512, 512, 32, false, 0, "gemv512"},
        {1, 2048, 2048, 32, false, 0, "decode_gemv"},
        {1, 5120, 2048, 32, false, 0, "decode_ffn"},
        {2, 2048, 2048, 32, false, 0, "m2"},
        {33, 2048, 2048, 32, false, 0, "m33_tail"},
        {128, 2048, 2048, 32, false, 0, "prefill128"},
        {64, 2048, 512, 32, false, 0, "k512"},
        {33, 512, 2048, 32, false, 1, "x1_all_-128"},
        {33, 512, 2048, 32, false, 2, "x2_all_127"},
        {33, 512, 2048, 32, false, 3, "x2_zero"},
        {33, 512, 2048, 32, false, 4, "x1s_zero"},
        {128, 2048, 2048, 64, false, 0, "gs64"},
        {128, 2048, 2048, 128, false, 0, "gs128"},
        {128, 2048, 2048, 256, false, 0, "gs256"},
        {128, 2048, 2048, 32, true, 0, "bias_on"},
        {4, 128, 256, 256, false, 0, "gs_eq_k"},
        {128, 5120, 2048, 32, false, 0, "n5120"},
        {128, 6144, 6144, 32, false, 0, "k6144n6144"},
        {1024, 2048, 2048, 32, false, 0, "prefill1024"},
        {4096, 2048, 2048, 32, false, 0, "prefill4096"},
        {8192, 2048, 2048, 32, false, 0, "prefill8192"},
    };

    int passCnt = 0;
    int failCnt = 0;
    printf("%-14s %6s %6s %6s %4s %6s %12s %12s %10s %s\n", "case", "m", "n", "k", "gs", "bias", "maxAbsErr",
           "meanAbsErr", "cosine", "result");
    printf("------------------------------------------------------------------------------------------\n");
    for (auto& c : cases) {
        CaseResult cr = {};
        bool ok = RunCase(deviceId, stream, c.m, c.n, c.k, c.gs, c.bias, c.fill, cr);
        if (!ok) {
            printf("%-14s %6ld %6ld %6ld %4ld %6s %12s %12s %10s %s\n", c.tag, c.m, c.n, c.k, c.gs,
                   c.bias ? "y" : "n", "-", "-", "-", "RUN_FAIL");
            failCnt++;
            continue;
        }
        printf("%-14s %6ld %6ld %6ld %4ld %6s %12.6f %12.6f %10.6f %s\n", c.tag, c.m, c.n, c.k, c.gs,
               c.bias ? "y" : "n", cr.maxAbsErr, cr.meanAbsErr, cr.cosSim, cr.pass ? "PASS" : "FAIL");
        if (cr.pass) {
            passCnt++;
        } else {
            failCnt++;
        }
        (void)fflush(stdout);
    }
    printf("------------------------------------------------------------------------------------------\n");
    printf("TOTAL: %d cases, PASS %d, FAIL %d\n", static_cast<int>(cases.size()), passCnt, failCnt);

    Finalize(deviceId, stream);
    return (failCnt == 0) ? 0 : 1;
}
