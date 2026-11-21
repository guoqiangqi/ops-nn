/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
 * See the LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file perf_aclnn_flceg.cpp
 * \brief fused_linear_cross_entropy_loss_grad 迭代三性能对比测试（NPU aclnn 端到端计时）。
 *
 * 用途：cb 256→1024 tile 扩满（迭代三性能落地）优化前后耗时对比。测量口径与
 * ops-profiling「标准可比较计时」一致：每 shape warmup 3 次 + 连续 10 轮
 * （每轮 = GetWorkspaceSize + Call + SynchronizeStream 端到端），报告中位数/最小值。
 *
 * shape 矩阵（REQUIREMENTS §10.1 画像 + 常规形态 + Vector 主导形态）：
 *   hp_big      BT=8192 V=16384 H=4096 highPerf —— 典型负载（GEMM 主导，Vector 占比小）
 *   ms_big      BT=8192 V=16384 H=4096 memSave  —— 典型负载省显存全链
 *   hp_vecbound BT=8192 V=16384 H=64   highPerf —— Vector 主导形态（softmax 读 + U 写主导，
 *                 cb 改动的敏感形态；GEMM 仅 4·BT·V·H≈34 GFLOP）
 *   hp_mid      BT=4096 V=4096  H=2048 highPerf —— 常规 BT 形态
 *   hp_small    BT=1024 V=2048  H=1024 highPerf —— 常规小形态
 *
 * 数据为性能形态（正常幅值、无 denormal/溢出），不做 golden 校验（正确性由 ST 21/21 承接）。
 * 链接纪律同 ST：vendor libcust_opapi.so 前置 + --no-as-needed（官方 libopapi.so 同名符号劫持防护）。
 */

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn_fused_linear_cross_entropy_loss_grad.h"

#define CHECK_RET(cond, msg)                                                                        \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            printf("[perf][ERROR] %s (ret line %d)\n", msg, __LINE__);                              \
            return 1;                                                                               \
        }                                                                                           \
    } while (0)

namespace {

struct PerfCase {
    const char *name;
    int64_t bt;
    int64_t v;
    int64_t h;
    bool memSave;  // true: softmax 置空 + lmax/lsum 供给；false: softmax 供给
};

constexpr int32_t WARMUP_ROUNDS = 3;
constexpr int32_t TIMED_ROUNDS = 10;
constexpr size_t H2D_CHUNK_BYTES = 32 << 20;  // 大 tensor 分块 H2D（32MB）

double NowMs()
{
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// FP32→FP16 位型（RNE；宿主无 half 头依赖，性能形态数据用）
uint16_t Fp16FromFloat(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFU;
    if (exp >= 0x1F) {  // 溢出/NaN/Inf → Inf（性能数据不会触发）
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exp <= 0) {  // 下溢 → 0（性能数据不会触发）
        return static_cast<uint16_t>(sign);
    }
    uint32_t m = mant >> 13;  // 10bit 尾数
    const uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (m & 1U) != 0U)) {  // RNE
        m += 1U;
    }
    if (m > 0x3FFU) {
        m = 0;
        exp += 1;
        if (exp >= 0x1F) {
            return static_cast<uint16_t>(sign | 0x7C00U);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | m);
}

// 按模板分块生成并搬运（host 不驻留全量大 tensor；pattern 以 32MB 为周期）
int FillDevicePattern(void *dev, size_t bytes, const std::vector<uint8_t> &chunk)
{
    const size_t chunkSize = chunk.size();
    uint8_t *host = new (std::nothrow) uint8_t[chunkSize];
    CHECK_RET(host != nullptr, "alloc host chunk failed");
    memcpy(host, chunk.data(), chunkSize);
    for (size_t off = 0; off < bytes; off += chunkSize) {
        const size_t n = std::min(chunkSize, bytes - off);
        const aclError r = aclrtMemcpy(static_cast<uint8_t *>(dev) + off, n, host, n,
            ACL_MEMCPY_HOST_TO_DEVICE);
        if (r != ACL_SUCCESS) {
            delete[] host;
            printf("[perf][ERROR] H2D at off=%zu ret=%d\n", off, static_cast<int>(r));
            return 1;
        }
    }
    delete[] host;
    return 0;
}

int CreateAclTensorFp16(const std::vector<int64_t> &shape, void *dev, aclTensor **tensor)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), aclDataType::ACL_FLOAT16, strides.data(),
        0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), dev);
    CHECK_RET(*tensor != nullptr, "aclCreateTensor fp16 failed");
    return 0;
}

template <aclDataType T>
int CreateAclTensorT(const std::vector<int64_t> &shape, void *dev, aclTensor **tensor)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), T, strides.data(), 0,
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), dev);
    CHECK_RET(*tensor != nullptr, "aclCreateTensor failed");
    return 0;
}

int RunCase(const PerfCase &c, aclrtStream stream, FILE *csv)
{
    printf("[perf] case=%s BT=%ld V=%ld H=%ld mode=%s\n", c.name, static_cast<long>(c.bt),
        static_cast<long>(c.v), static_cast<long>(c.h), c.memSave ? "memSave" : "highPerf");

    const std::vector<int64_t> gradShape{c.bt};
    const std::vector<int64_t> inputShape{c.bt, c.h};
    const std::vector<int64_t> weightShape{c.v, c.h};
    const std::vector<int64_t> maskShape{c.bt};      // uint8 位图（numel ≥ BT）
    const std::vector<int64_t> idxShape{c.bt};
    const std::vector<int64_t> softShape{c.bt, c.v};
    const std::vector<int64_t> igShape{c.bt, c.h};
    const std::vector<int64_t> wgShape{c.v, c.h};

    const size_t gradBytes = static_cast<size_t>(c.bt) * 4;
    const size_t inBytes = static_cast<size_t>(c.bt) * c.h * 2;
    const size_t wBytes = static_cast<size_t>(c.v) * c.h * 2;
    const size_t maskBytes = static_cast<size_t>(c.bt);
    const size_t idxBytes = static_cast<size_t>(c.bt) * 8;
    const size_t softBytes = static_cast<size_t>(c.bt) * c.v * 4;
    const size_t igBytes = inBytes;
    const size_t wgBytes = wBytes;

    void *gradDev = nullptr;
    void *inDev = nullptr;
    void *wDev = nullptr;
    void *maskDev = nullptr;
    void *idxDev = nullptr;
    void *softDev = nullptr;
    void *lmaxDev = nullptr;
    void *lsumDev = nullptr;
    void *igDev = nullptr;
    void *wgDev = nullptr;
    aclrtMalloc(&gradDev, std::max<size_t>(gradBytes, 32), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&inDev, inBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&wDev, wBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&maskDev, std::max<size_t>(maskBytes, 32), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&idxDev, idxBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&igDev, igBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&wgDev, wgBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(gradDev && inDev && wDev && maskDev && idxDev && igDev && wgDev, "aclrtMalloc inputs");

    // ---- 数据生成（正常幅值；fp16 位型手写避免宿主 half 依赖） ----
    {
        // grad FP32 [BT]
        std::vector<uint8_t> chunk(32 << 20);
        const size_t gN = static_cast<size_t>(c.bt);
        auto *g = reinterpret_cast<float *>(chunk.data());
        for (size_t i = 0; i < gN; i++) {
            g[i] = 0.5f + 0.05f * static_cast<float>(i % 13);
        }
        CHECK_RET(FillDevicePattern(gradDev, gradBytes,
            std::vector<uint8_t>(chunk.begin(), chunk.begin() + gradBytes)) == 0, "fill grad");
        // input FP16 [BT,H]：((k%17)-8)*0.01
        const size_t inHalfs = inBytes / 2;
        auto *ih = reinterpret_cast<uint16_t *>(chunk.data());
        for (size_t k = 0; k < std::min(inHalfs, static_cast<size_t>(32 << 20) / 2); k++) {
            const float v = 0.01f * static_cast<float>(static_cast<int>(k % 17) - 8);
            ih[k] = Fp16FromFloat(v);
        }
        CHECK_RET(FillDevicePattern(inDev, inBytes, chunk) == 0, "fill input");
        // weight FP16 [V,H]：0.25 + 0.005*(k%31)
        const size_t wHalfs = wBytes / 2;
        for (size_t k = 0; k < std::min(wHalfs, static_cast<size_t>(32 << 20) / 2); k++) {
            const float v = 0.25f + 0.005f * static_cast<float>(k % 31);
            reinterpret_cast<uint16_t *>(chunk.data())[k] = Fp16FromFloat(v);
        }
        CHECK_RET(FillDevicePattern(wDev, wBytes, chunk) == 0, "fill weight");
        // mask uint8 全 0（范围内 one-hot 减 1；性能形态）
        std::vector<uint8_t> z(maskBytes, 0);
        CHECK_RET(FillDevicePattern(maskDev, maskBytes, z) == 0, "fill mask");
        // idx int64 [BT]：(i*17)%V
        auto *ix = reinterpret_cast<int64_t *>(chunk.data());
        for (size_t i = 0; i < gN; i++) {
            ix[i] = static_cast<int64_t>((i * 17) % static_cast<size_t>(c.v));
        }
        CHECK_RET(FillDevicePattern(idxDev, idxBytes,
            std::vector<uint8_t>(chunk.begin(), chunk.begin() + idxBytes)) == 0, "fill idx");
        if (!c.memSave) {
            // softmax FP32 [BT,V]：0.01*((k%97)/97)
            const size_t sWords = softBytes / 4;
            auto *sp = reinterpret_cast<float *>(chunk.data());
            const size_t gen = std::min(sWords, static_cast<size_t>(32 << 20) / 4);
            for (size_t k = 0; k < gen; k++) {
                sp[k] = 0.01f * static_cast<float>(k % 97) / 97.0f;
            }
            CHECK_RET(softDev == nullptr || true, "");
            aclError r = aclrtMalloc(&softDev, softBytes, ACL_MEM_MALLOC_HUGE_FIRST);
            CHECK_RET(r == ACL_SUCCESS && softDev != nullptr, "malloc softmax");
            CHECK_RET(FillDevicePattern(softDev, softBytes, chunk) == 0, "fill softmax");
        } else {
            // lmax=0 / lsum=V（数值稳定即可，perf 不校验）
            std::vector<float> lmax(c.bt, 0.0f);
            std::vector<float> lsum(c.bt, static_cast<float>(c.v) * 4.0f);
            aclError r = aclrtMalloc(&lmaxDev, gradBytes, ACL_MEM_MALLOC_HUGE_FIRST);
            r |= aclrtMalloc(&lsumDev, gradBytes, ACL_MEM_MALLOC_HUGE_FIRST);
            CHECK_RET(r == ACL_SUCCESS && lmaxDev && lsumDev, "malloc lmax/lsum");
            CHECK_RET(FillDevicePattern(lmaxDev, gradBytes,
                std::vector<uint8_t>(reinterpret_cast<uint8_t *>(lmax.data()),
                                     reinterpret_cast<uint8_t *>(lmax.data()) + gradBytes)) == 0,
                "fill lmax");
            CHECK_RET(FillDevicePattern(lsumDev, gradBytes,
                std::vector<uint8_t>(reinterpret_cast<uint8_t *>(lsum.data()),
                                     reinterpret_cast<uint8_t *>(lsum.data()) + gradBytes)) == 0,
                "fill lsum");
        }
    }

    // ---- aclTensor 创建 ----
    aclTensor *grad = nullptr;
    aclTensor *input = nullptr;
    aclTensor *weight = nullptr;
    aclTensor *mask = nullptr;
    aclTensor *idx = nullptr;
    aclTensor *soft = nullptr;
    aclTensor *lmax = nullptr;
    aclTensor *lsum = nullptr;
    aclTensor *ig = nullptr;
    aclTensor *wg = nullptr;
    CHECK_RET(CreateAclTensorT<aclDataType::ACL_FLOAT>(gradShape, gradDev, &grad) == 0, "grad");
    CHECK_RET(CreateAclTensorFp16(inputShape, inDev, &input) == 0, "input");
    CHECK_RET(CreateAclTensorFp16(weightShape, wDev, &weight) == 0, "weight");
    CHECK_RET(CreateAclTensorT<aclDataType::ACL_UINT8>(maskShape, maskDev, &mask) == 0, "mask");
    CHECK_RET(CreateAclTensorT<aclDataType::ACL_INT64>(idxShape, idxDev, &idx) == 0, "idx");
    if (!c.memSave) {
        CHECK_RET(CreateAclTensorT<aclDataType::ACL_FLOAT>(softShape, softDev, &soft) == 0, "soft");
    } else {
        CHECK_RET(CreateAclTensorT<aclDataType::ACL_FLOAT>(gradShape, lmaxDev, &lmax) == 0, "lmax");
        CHECK_RET(CreateAclTensorT<aclDataType::ACL_FLOAT>(gradShape, lsumDev, &lsum) == 0, "lsum");
    }
    CHECK_RET(CreateAclTensorFp16(igShape, igDev, &ig) == 0, "ig");
    CHECK_RET(CreateAclTensorFp16(wgShape, wgDev, &wg) == 0, "wg");

    // ---- 计时（warmup + N 轮端到端：GWS + Call + Sync）----
    uint64_t wsSize = 0;
    void *ws = nullptr;
    double times[TIMED_ROUNDS] = {0};
    for (int32_t r = -WARMUP_ROUNDS; r < TIMED_ROUNDS; r++) {
        uint64_t cur = 0;
        aclOpExecutor *exec = nullptr;
        const double t0 = NowMs();
        aclnnStatus st = aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize(grad, input, weight,
            mask, idx, 0.0f, lmax, lsum, soft, ig, wg, &cur, &exec);
        CHECK_RET(st == ACL_SUCCESS && exec != nullptr, "GetWorkspaceSize failed");
        if (ws == nullptr || cur > wsSize) {
            if (ws != nullptr) {
                (void)aclrtFree(ws);
            }
            wsSize = cur;
            const aclError mr = aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
            CHECK_RET(mr == ACL_SUCCESS && (ws != nullptr || wsSize == 0), "malloc workspace");
        }
        st = aclnnFusedLinearCrossEntropyLossGrad(ws, wsSize, exec, stream);
        CHECK_RET(st == ACL_SUCCESS, "aclnn call failed");
        const aclError sr = aclrtSynchronizeStream(stream);
        CHECK_RET(sr == ACL_SUCCESS, "sync stream");
        const double ms = NowMs() - t0;
        if (r >= 0) {
            times[r] = ms;
        }
        printf("  round=%d %.4f ms\n", r, ms);
    }
    std::vector<double> sorted(times, times + TIMED_ROUNDS);
    std::sort(sorted.begin(), sorted.end());
    const double med = sorted[TIMED_ROUNDS / 2];
    const double mn = sorted[0];
    const double mx = sorted[TIMED_ROUNDS - 1];
    const double mean = [&sorted]() {
        double s = 0;
        for (double v : sorted) {
            s += v;
        }
        return s / sorted.size();
    }();
    printf("[perf] case=%s RESULT median=%.4f min=%.4f mean=%.4f max=%.4f (rounds=%d)\n", c.name,
        med, mn, mean, mx, TIMED_ROUNDS);
    if (csv != nullptr) {
        fprintf(csv, "%s,%ld,%ld,%ld,%s,%d,%.4f,%.4f,%.4f,%.4f\n", c.name, static_cast<long>(c.bt),
            static_cast<long>(c.v), static_cast<long>(c.h), c.memSave ? "memSave" : "highPerf",
            TIMED_ROUNDS, med, mn, mean, mx);
        fflush(csv);
    }

    (void)aclrtFree(ws);
    (void)aclDestroyTensor(grad);
    (void)aclDestroyTensor(input);
    (void)aclDestroyTensor(weight);
    (void)aclDestroyTensor(mask);
    (void)aclDestroyTensor(idx);
    (void)aclDestroyTensor(soft);
    (void)aclDestroyTensor(lmax);
    (void)aclDestroyTensor(lsum);
    (void)aclDestroyTensor(ig);
    (void)aclDestroyTensor(wg);
    (void)aclrtFree(gradDev);
    (void)aclrtFree(inDev);
    (void)aclrtFree(wDev);
    (void)aclrtFree(maskDev);
    (void)aclrtFree(idxDev);
    (void)aclrtFree(softDev);
    (void)aclrtFree(lmaxDev);
    (void)aclrtFree(lsumDev);
    (void)aclrtFree(igDev);
    (void)aclrtFree(wgDev);
    return 0;
}

}  // namespace

int main(int argc, char **argv)
{
    const char *csvPath = (argc > 1) ? argv[1] : "perf_flceg.csv";
    FILE *csv = fopen(csvPath, "w");
    CHECK_RET(csv != nullptr, "open csv failed");
    fprintf(csv, "case,bt,v,h,mode,rounds,median_ms,min_ms,mean_ms,max_ms\n");

    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, "aclInit");
    CHECK_RET(aclrtSetDevice(0) == ACL_SUCCESS, "aclrtSetDevice");
    aclrtStream stream = nullptr;
    CHECK_RET(aclrtCreateStream(&stream) == ACL_SUCCESS, "aclrtCreateStream");

    const std::vector<PerfCase> cases = {
        {"hp_big", 8192, 16384, 4096, false},   // 典型画像（REQUIREMENTS §10.1）
        {"ms_big", 8192, 16384, 4096, true},    // 典型画像省显存全链
        {"hp_vecbound", 8192, 16384, 64, false}, // Vector 主导形态（cb 敏感）
        {"hp_mid", 4096, 4096, 2048, false},    // 常规 BT 形态
        {"hp_small", 1024, 2048, 1024, false},  // 常规小形态
    };
    for (const auto &c : cases) {
        const int rc = RunCase(c, stream, csv);
        CHECK_RET(rc == 0, "case failed");
    }

    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(0);
    (void)fclose(csv);
    printf("[perf] ALL DONE -> %s\n", csvPath);
    return 0;
}
