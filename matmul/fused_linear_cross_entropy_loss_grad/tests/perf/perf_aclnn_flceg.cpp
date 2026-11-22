/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
 * See the LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file perf_aclnn_flceg.cpp
 * \brief fused_linear_cross_entropy_loss_grad 库上（origin/master）vs 我方 A5 实现对比 perf 工具。
 *
 * 用途：同 case 集、同输入数据、同计时口径下对比两版本算子包端到端耗时。测量口径与
 * ops-profiling「标准可比较计时」一致：每 shape warmup 3 次 + 连续 10 轮
 * （每轮 = GetWorkspaceSize + Call + SynchronizeStream 端到端 host 计时），报告中位数/最小值。
 *
 * case 集（双模式大中小 + Vector 主导 + 库上 e2e 形态）：
 *   e2e_hp_8192_19392_4096 / e2e_ms_8192_19392_4096 —— 库上 e2e ST 形态（V=19392）
 *   big_hp_8192_16384_4096 / big_ms_8192_16384_4096 —— 典型负载（REQUIREMENTS §10.1 画像）
 *   mid_hp_4096_4096_2048   —— 常规 BT 形态
 *   small_hp_1024_2048_1024 —— 常规小形态
 *   vecbound_hp_8192_16384_64 —— Vector 主导形态（H=64，GEMM 占比最小）
 *
 * 数据构造（两容器同 seed 同分布；自研 splitmix64 RNG，跨标准库确定）：
 *   grad  FP32 [BT]      ~ U(0.5, 1.5)（随机非 1——one-hot 乘序敏感输入）
 *   input FP16 [BT,H]    ~ U(-0.08, 0.08)
 *   weight FP16 [V,H]    ~ U(-0.08, 0.08)
 *   mask  uint8 [BT]byte 全 0（位图语义：全行生效 one-hot 减 1）
 *   idx   int64 [BT]     (i*17) % V（确定性散布）
 *   HP:   softmax FP32 [BT,V] —— 按行 softmax 归一化 U(-1,1) 随机数据（合法概率分布，行和=1）
 *   MS:   lmax/lsum FP32 [BT] —— D-1 近似一致链：lmax=6σ（行 max 安全上界，E[logit]=0、
 *         σ²=H·E[x²]·E[w²]），lsum=V·exp(σ²/2−6σ)（期望行 exp 和，重建 softmax 行和≈1）
 *
 * 输入一致性对账：逐 tensor FNV-1a64 哈希打印（两容器运行日志比对必须一致）。
 * 正确性对拍：argv[2] 传入 dump 目录时，计时轮后追加 1 轮（不计入统计）并 D2H
 * 输出 ig/wg 原始 fp16 落盘（<case>_ig.f16 / <case>_wg.f16），供两版本 max_abs 交叉比对。
 *
 * 链接纪律同 ST：vendor libcust_opapi.so 前置 + --no-as-needed（官方 libopapi.so 同名符号劫持防护）。
 */

#include <algorithm>
#include <chrono>
#include <cmath>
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

// ---- 自研确定性 RNG（splitmix64）：跨 libstdc++/平台逐位一致 ----
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t Next()
    {
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double Uniform(double a, double b)
    {
        return a + (b - a) * (static_cast<double>(Next() >> 11)) * (1.0 / 9007199254740992.0);
    }
};

// ---- FNV-1a64 哈希（输入一致性对账）----
constexpr uint64_t FNV_OFFSET = 14695981039346656037ULL;
uint64_t FnvUpdate(const uint8_t *p, size_t n, uint64_t h)
{
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

double NowMs()
{
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// FP32→FP16 位型（RNE；宿主无 half 头依赖）
uint16_t Fp16FromFloat(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFU;
    if (exp >= 0x1F) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (m & 1U) != 0U)) {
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

// 逐块生成搬运（随机数据不可周期复用：顺序生成 → 哈希 → H2D）
// F: void(uint8_t* chunk, size_t nBytes) —— 顺序填充 n 字节（跨块续接 RNG 状态）
template <typename F>
int FillDeviceSeq(void *dev, size_t bytes, F fillChunk, uint64_t &hash)
{
    std::vector<uint8_t> chunk(H2D_CHUNK_BYTES);
    uint64_t h = FNV_OFFSET;
    for (size_t off = 0; off < bytes; off += H2D_CHUNK_BYTES) {
        const size_t n = std::min(H2D_CHUNK_BYTES, bytes - off);
        fillChunk(chunk.data(), n);
        h = FnvUpdate(chunk.data(), n, h);
        const aclError r = aclrtMemcpy(static_cast<uint8_t *>(dev) + off, n, chunk.data(), n,
            ACL_MEMCPY_HOST_TO_DEVICE);
        if (r != ACL_SUCCESS) {
            printf("[perf][ERROR] H2D at off=%zu ret=%d\n", off, static_cast<int>(r));
            return 1;
        }
    }
    hash = h;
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

int DumpTensorToFile(const char *path, void *dev, size_t bytes)
{
    std::vector<uint8_t> buf(bytes);
    const aclError r = aclrtMemcpy(buf.data(), bytes, dev, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (r != ACL_SUCCESS) {
        printf("[perf][ERROR] D2H for dump %s ret=%d\n", path, static_cast<int>(r));
        return 1;
    }
    FILE *f = fopen(path, "wb");
    CHECK_RET(f != nullptr, "fopen dump");
    const size_t w = fwrite(buf.data(), 1, bytes, f);
    fclose(f);
    CHECK_RET(w == bytes, "fwrite dump");
    return 0;
}

int RunCase(const PerfCase &c, aclrtStream stream, FILE *csv, const std::string &dumpDir)
{
    printf("[perf] case=%s BT=%ld V=%ld H=%ld mode=%s\n", c.name, static_cast<long>(c.bt),
        static_cast<long>(c.v), static_cast<long>(c.h), c.memSave ? "memSave" : "highPerf");

    const std::vector<int64_t> gradShape{c.bt};
    const std::vector<int64_t> inputShape{c.bt, c.h};
    const std::vector<int64_t> weightShape{c.v, c.h};
    const std::vector<int64_t> maskShape{c.bt};      // uint8 位图（字节数 ≥ BT 即合法）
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

    // ---- 数据生成（splitmix64 定长 seed；FNV 哈希随生成链累积） ----
    uint64_t hGrad = 0;
    uint64_t hIn = 0;
    uint64_t hW = 0;
    uint64_t hMask = 0;
    uint64_t hIdx = 0;
    uint64_t hSoft = 0;
    uint64_t hLmax = 0;
    uint64_t hLsum = 0;
    {
        // 每 case 独立 seed（case 序号混入）
        Rng rngGrad(0x5EEDA5C0DE2026ULL ^ static_cast<uint64_t>(c.bt) * 31 +
                    static_cast<uint64_t>(c.v) * 17 + (c.memSave ? 7 : 13));
        // grad FP32 [BT] ~ U(0.5, 1.5)（随机非 1）
        CHECK_RET(FillDeviceSeq(gradDev, gradBytes, [&](uint8_t *chunk, size_t n) {
            const size_t cnt = n / 4;
            auto *p = reinterpret_cast<float *>(chunk);
            for (size_t i = 0; i < cnt; i++) {
                p[i] = static_cast<float>(rngGrad.Uniform(0.5, 1.5));
            }
        }, hGrad) == 0, "fill grad");

        // input FP16 [BT,H] ~ U(-0.08, 0.08)
        Rng rngIn(0x5EEDA5C0DE2026ULL ^ (static_cast<uint64_t>(c.bt) * 131 + 7));
        CHECK_RET(FillDeviceSeq(inDev, inBytes, [&](uint8_t *chunk, size_t n) {
            const size_t cnt = n / 2;
            auto *p = reinterpret_cast<uint16_t *>(chunk);
            for (size_t i = 0; i < cnt; i++) {
                p[i] = Fp16FromFloat(static_cast<float>(rngIn.Uniform(-0.08, 0.08)));
            }
        }, hIn) == 0, "fill input");

        // weight FP16 [V,H] ~ U(-0.08, 0.08)
        Rng rngW(0x5EEDA5C0DE2026ULL ^ (static_cast<uint64_t>(c.v) * 131 + 17));
        CHECK_RET(FillDeviceSeq(wDev, wBytes, [&](uint8_t *chunk, size_t n) {
            const size_t cnt = n / 2;
            auto *p = reinterpret_cast<uint16_t *>(chunk);
            for (size_t i = 0; i < cnt; i++) {
                p[i] = Fp16FromFloat(static_cast<float>(rngW.Uniform(-0.08, 0.08)));
            }
        }, hW) == 0, "fill weight");

        // mask uint8 全 0（位图：所有行 one-hot 减 1 生效）
        std::vector<uint8_t> z(maskBytes, 0);
        uint64_t hm = FNV_OFFSET;
        hm = FnvUpdate(z.data(), maskBytes, hm);
        hMask = hm;
        CHECK_RET(aclrtMemcpy(maskDev, maskBytes, z.data(), maskBytes, ACL_MEMCPY_HOST_TO_DEVICE) ==
                  ACL_SUCCESS, "fill mask");

        // idx int64 [BT]：(i*17)%V
        std::vector<int64_t> ix(static_cast<size_t>(c.bt));
        for (size_t i = 0; i < ix.size(); i++) {
            ix[i] = static_cast<int64_t>((i * 17) % static_cast<size_t>(c.v));
        }
        hIdx = FnvUpdate(reinterpret_cast<const uint8_t *>(ix.data()), idxBytes, FNV_OFFSET);
        CHECK_RET(aclrtMemcpy(idxDev, idxBytes, ix.data(), idxBytes, ACL_MEMCPY_HOST_TO_DEVICE) ==
                  ACL_SUCCESS, "fill idx");

        if (!c.memSave) {
            // HP: softmaxOptional FP32 [BT,V] —— 按行 softmax 归一化 U(-1,1)（合法概率分布）
            aclError r = aclrtMalloc(&softDev, softBytes, ACL_MEM_MALLOC_HUGE_FIRST);
            CHECK_RET(r == ACL_SUCCESS && softDev != nullptr, "malloc softmax");
            Rng rngSoft(0x5EED50F7C0DE2026ULL ^ (static_cast<uint64_t>(c.bt) * 31 +
                        static_cast<uint64_t>(c.v)));
            std::vector<float> row(static_cast<size_t>(c.v));
            const size_t rowBytes = row.size() * 4;
            size_t rowIdx = 0;       // 下一个待生成行
            size_t rowByteOff = 0;   // 当前行已消费字节（行可跨 chunk 边界）
            CHECK_RET(FillDeviceSeq(softDev, softBytes, [&](uint8_t *chunk, size_t n) {
                size_t off = 0;
                while (off < n) {
                    if (rowByteOff == 0) {
                        float rowMax = -1e30f;
                        for (size_t j = 0; j < row.size(); j++) {
                            row[j] = static_cast<float>(rngSoft.Uniform(-1.0, 1.0));
                            if (row[j] > rowMax) {
                                rowMax = row[j];
                            }
                        }
                        float rowSum = 0.0f;
                        for (size_t j = 0; j < row.size(); j++) {
                            row[j] = std::exp(row[j] - rowMax);
                            rowSum += row[j];
                        }
                        for (size_t j = 0; j < row.size(); j++) {
                            row[j] /= rowSum;
                        }
                    }
                    const size_t take = std::min(rowBytes - rowByteOff, n - off);
                    memcpy(chunk + off, reinterpret_cast<const uint8_t *>(row.data()) + rowByteOff,
                           take);
                    rowByteOff += take;
                    if (rowByteOff == rowBytes) {
                        rowByteOff = 0;
                        rowIdx++;
                    }
                    off += take;
                }
            }, hSoft) == 0, "fill softmax");
            (void)rowIdx;
        } else {
            // MS: lmax/lsum —— D-1 近似一致链（x,w 零均值：E[logit]=0；σ²=H·E[x²]·E[w²]）
            const double ex2 = 0.08 * 0.08 / 3.0;   // U(-c,c) 的 E[x²] = c²/3
            const double sigma2 = static_cast<double>(c.h) * ex2 * ex2;
            const double sigma = std::sqrt(sigma2);
            const double lmaxV = 6.0 * sigma;                                   // 行 max 安全上界
            const double lsumV = static_cast<double>(c.v) *
                                  std::exp(sigma2 / 2.0 - lmaxV);               // 期望行 exp 和
            std::vector<float> lmax(static_cast<size_t>(c.bt),
                                    static_cast<float>(lmaxV));
            std::vector<float> lsum(static_cast<size_t>(c.bt),
                                    static_cast<float>(lsumV));
            hLmax = FnvUpdate(reinterpret_cast<const uint8_t *>(lmax.data()), gradBytes, FNV_OFFSET);
            hLsum = FnvUpdate(reinterpret_cast<const uint8_t *>(lsum.data()), gradBytes, FNV_OFFSET);
            aclError r = aclrtMalloc(&lmaxDev, gradBytes, ACL_MEM_MALLOC_HUGE_FIRST);
            r |= aclrtMalloc(&lsumDev, gradBytes, ACL_MEM_MALLOC_HUGE_FIRST);
            CHECK_RET(r == ACL_SUCCESS && lmaxDev && lsumDev, "malloc lmax/lsum");
            CHECK_RET(aclrtMemcpy(lmaxDev, gradBytes, lmax.data(), gradBytes,
                ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS, "fill lmax");
            CHECK_RET(aclrtMemcpy(lsumDev, gradBytes, lsum.data(), gradBytes,
                ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS, "fill lsum");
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

    // 输入一致性对账哈希（两容器运行日志必须一致）
    printf("[perf][hash] case=%s grad=%016llx input=%016llx weight=%016llx mask=%016llx "
           "idx=%016llx soft=%016llx lmax=%016llx lsum=%016llx\n", c.name,
        static_cast<unsigned long long>(hGrad), static_cast<unsigned long long>(hIn),
        static_cast<unsigned long long>(hW), static_cast<unsigned long long>(hMask),
        static_cast<unsigned long long>(hIdx), static_cast<unsigned long long>(hSoft),
        static_cast<unsigned long long>(hLmax), static_cast<unsigned long long>(hLsum));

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

    // ---- 输出对拍 dump（追加 1 轮，不计入统计） ----
    if (!dumpDir.empty()) {
        uint64_t cur = 0;
        aclOpExecutor *exec = nullptr;
        aclnnStatus st = aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize(grad, input, weight,
            mask, idx, 0.0f, lmax, lsum, soft, ig, wg, &cur, &exec);
        CHECK_RET(st == ACL_SUCCESS && exec != nullptr, "dump GWS failed");
        if (cur > wsSize) {
            (void)aclrtFree(ws);
            wsSize = cur;
            const aclError mr = aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
            CHECK_RET(mr == ACL_SUCCESS && (ws != nullptr || wsSize == 0), "dump malloc ws");
        }
        st = aclnnFusedLinearCrossEntropyLossGrad(ws, wsSize, exec, stream);
        CHECK_RET(st == ACL_SUCCESS, "dump aclnn call failed");
        CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, "dump sync");
        std::vector<uint8_t> igBuf(igBytes);
        std::vector<uint8_t> wgBuf(wgBytes);
        CHECK_RET(aclrtMemcpy(igBuf.data(), igBytes, igDev, igBytes, ACL_MEMCPY_DEVICE_TO_HOST) ==
                  ACL_SUCCESS, "dump ig D2H");
        CHECK_RET(aclrtMemcpy(wgBuf.data(), wgBytes, wgDev, wgBytes, ACL_MEMCPY_DEVICE_TO_HOST) ==
                  ACL_SUCCESS, "dump wg D2H");
        const uint64_t hIg = FnvUpdate(igBuf.data(), igBytes, FNV_OFFSET);
        const uint64_t hWg = FnvUpdate(wgBuf.data(), wgBytes, FNV_OFFSET);
        const std::string igPath = dumpDir + "/" + c.name + "_ig.f16";
        const std::string wgPath = dumpDir + "/" + c.name + "_wg.f16";
        FILE *f = fopen(igPath.c_str(), "wb");
        CHECK_RET(f != nullptr, "fopen ig dump");
        CHECK_RET(fwrite(igBuf.data(), 1, igBytes, f) == igBytes, "fwrite ig");
        fclose(f);
        f = fopen(wgPath.c_str(), "wb");
        CHECK_RET(f != nullptr, "fopen wg dump");
        CHECK_RET(fwrite(wgBuf.data(), 1, wgBytes, f) == wgBytes, "fwrite wg");
        fclose(f);
        printf("[perf][dump] case=%s ig=%s wg=%s hash_ig=%016llx hash_wg=%016llx\n", c.name,
            igPath.c_str(), wgPath.c_str(), static_cast<unsigned long long>(hIg),
            static_cast<unsigned long long>(hWg));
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
    const std::string dumpDir = (argc > 2) ? argv[2] : "";
    FILE *csv = fopen(csvPath, "w");
    CHECK_RET(csv != nullptr, "open csv failed");
    fprintf(csv, "case,bt,v,h,mode,rounds,median_ms,min_ms,mean_ms,max_ms\n");

    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, "aclInit");
    CHECK_RET(aclrtSetDevice(0) == ACL_SUCCESS, "aclrtSetDevice");
    aclrtStream stream = nullptr;
    CHECK_RET(aclrtCreateStream(&stream) == ACL_SUCCESS, "aclrtCreateStream");

    const std::vector<PerfCase> cases = {
        {"e2e_hp_8192_19392_4096", 8192, 19392, 4096, false},  // 库上 e2e 形态（高性能）
        {"e2e_ms_8192_19392_4096", 8192, 19392, 4096, true},   // 库上 e2e 形态（省显存）
        {"big_hp_8192_16384_4096", 8192, 16384, 4096, false},  // 典型画像（高性能）
        {"big_ms_8192_16384_4096", 8192, 16384, 4096, true},   // 典型画像（省显存）
        {"mid_hp_4096_4096_2048", 4096, 4096, 2048, false},    // 常规 BT 形态
        {"small_hp_1024_2048_1024", 1024, 2048, 1024, false},  // 常规小形态
        {"vecbound_hp_8192_16384_64", 8192, 16384, 64, false}, // Vector 主导形态（H=64）
    };
    for (const auto &c : cases) {
        const int rc = RunCase(c, stream, csv, dumpDir);
        CHECK_RET(rc == 0, "case failed");
    }

    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(0);
    (void)fclose(csv);
    printf("[perf] ALL DONE -> %s\n", csvPath);
    return 0;
}
