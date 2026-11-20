/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_flceg_a5_smoke.cpp
 * \brief fused_linear_cross_entropy_loss_grad A5（arch35）主线 NPU 冒烟测试（迭代一）。
 *
 * 覆盖（PLAN.md 迭代一 L0 主线 + 边界）：
 *   case1 正常 shape：BT=8, V=128, H=4（高性能模式 fp16 × int64，softmaxOptional 非空）
 *   case2 BT=1 单 token
 *   case3 BT=13 位图尾块（仅读前 BT bit，padding bit 置 1）
 *   case4 BT=0 空 tensor（inputGradOut [0,H] 空、weightGradOut [V,H] 全 0）
 *
 * golden 按 spec.yaml math_semantics（REQUIREMENTS §4.2.3 统一语义）CPU FP64/FP32 高精度实现；
 * 比对口径 spec numerical_tolerance fp16：atol=rtol=1.953125e-3（2^-9）、matched_ratio ≥ 0.99、
 * max_abs_error ≤ 0.1。
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <vector>
#include <cstdint>
#include <cstring>
#include "acl/acl.h"
#include "aclnn_fused_linear_cross_entropy_loss_grad.h"

#define CHECK_RET(cond, expr) \
    do {                       \
        if (!(cond)) {         \
            expr;              \
        }                      \
    } while (0)

static int64_t ShapeSize(const std::vector<int64_t> &shape)
{
    int64_t s = 1;
    for (auto d : shape) s *= d;
    return s;
}

// aclCreateTensor 连续张量封装（examples 样例同款调用形态）
static aclTensor *MakeTensor(void *devAddr, const std::vector<int64_t> &shape, aclDataType dtype)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
        shape.data(), shape.size(), devAddr);
}

static void *H2D(const void *host, size_t bytes)
{
    void *dev = nullptr;
    CHECK_RET(aclrtMalloc(&dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, printf("malloc fail\n"); exit(1));
    CHECK_RET(aclrtMemcpy(dev, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS, printf("memcpy fail\n"); exit(1));
    return dev;
}

// 软件 fp32<->fp16 位级转换（就近舍入到偶，容器 GCC 无 _Float16 支持）
static uint16_t Fp32ToFp16Bits(float v)
{
    uint32_t x;
    std::memcpy(&x, &v, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) {  // inf/nan
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (((x >> 23) & 0xFFu) == 0) {  // denormal/zero in fp32
        return sign;  // 数值极小按 0 处理（本测试数据不会出现 fp32 denormal）
    }
    if (exp >= 0x1F) {  // overflow -> inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {  // fp16 denormal
        mant |= 0x800000u;
        const int shift = 14 - exp + 13;
        if (shift > 24) return sign;
        uint32_t dm = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (dm & 1u))) dm++;
        return static_cast<uint16_t>(sign | dm);
    }
    uint16_t h = static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) |
                                      static_cast<uint16_t>(mant >> 13));
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) {
        h++;  // 就近舍入到偶
    }
    return h;
}

static float Fp16BitsToFp32(uint16_t bits)
{
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x3FFu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {  // fp16 denormal
            const int e = static_cast<int>(mant);
            int shift = 0;
            uint32_t m = e;
            while ((m & 0x400u) == 0) { m <<= 1; shift++; }
            m &= 0x3FFu;
            x = sign | ((static_cast<uint32_t>(127 - 15 - shift + 1)) << 23) | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

struct CaseResult {
    bool pass;
    double maxAbsErr;
    double matchedRatio;
    double maxAllowedAbs;
    int64_t mismatchDgrad;
    int64_t mismatchWgrad;
};

// CPU golden（spec formula，FP64 中间）：U = P*grad − onehot*(1−bit)；dgrad=U·W；wgrad=U^T·x
static void GoldenCompute(int64_t bt, int64_t v, int64_t h, const std::vector<float> &softmax,
    const std::vector<float> &grad, const std::vector<uint8_t> &maskBytes, const std::vector<int64_t> &target,
    const std::vector<float> &inputFp32, const std::vector<float> &weightFp32, std::vector<float> &dgradGolden,
    std::vector<float> &wgradGolden)
{
    dgradGolden.assign(static_cast<size_t>(bt * h), 0.0);
    wgradGolden.assign(static_cast<size_t>(v * h), 0.0);
    for (int64_t i = 0; i < bt; i++) {
        const uint8_t mbyte = maskBytes[static_cast<size_t>(i >> 3)];
        const float bit = static_cast<float>((mbyte >> (i & 7)) & 1);
        const float upd = 1.0f - bit;
        for (int64_t j = 0; j < v; j++) {
            double u = static_cast<double>(softmax[static_cast<size_t>(i * v + j)]) *
                       static_cast<double>(grad[static_cast<size_t>(i)]);
            if (j == target[static_cast<size_t>(i)] && upd != 0.0f) {
                u -= static_cast<double>(upd);
            }
            for (int64_t kk = 0; kk < h; kk++) {
                dgradGolden[static_cast<size_t>(i * h + kk)] +=
                    u * static_cast<double>(weightFp32[static_cast<size_t>(j * h + kk)]);
                wgradGolden[static_cast<size_t>(j * h + kk)] +=
                    u * static_cast<double>(inputFp32[static_cast<size_t>(i * h + kk)]);
            }
        }
    }
}

static bool CompareFp16(const std::vector<uint16_t> &actual, const std::vector<float> &golden, const char *tag,
    int64_t &mismatchOut)
{
    const double atol = 1.953125e-3;  // 2^-9（spec fp16）
    const double rtol = 1.953125e-3;
    const double maxAbsLimit = 0.1;
    int64_t mismatch = 0;
    double maxAbs = 0.0;
    for (size_t k = 0; k < actual.size(); k++) {
        const double a = static_cast<double>(Fp16BitsToFp32(actual[k]));
        const double g = static_cast<double>(golden[k]);
        const double absErr = std::fabs(a - g);
        const double allow = atol + rtol * std::fabs(g);
        if (absErr > maxAbs) maxAbs = absErr;
        if (!(absErr <= allow)) mismatch++;
    }
    const double ratio = actual.empty() ? 1.0 : 1.0 - static_cast<double>(mismatch) / static_cast<double>(actual.size());
    const bool pass = (ratio >= 0.99) && (maxAbs <= maxAbsLimit) && actual.empty() == golden.empty();
    printf("  [%s] elems=%zu mismatch=%ld ratio=%.6f maxAbsErr=%.8f(maxLimit=%.2f) -> %s\n", tag, actual.size(),
        static_cast<long>(mismatch), ratio, maxAbs, maxAbsLimit, pass ? "PASS" : "FAIL");
    mismatchOut = mismatch;
    return pass;
}

static CaseResult RunCase(aclrtStream stream, int64_t bt, int64_t v, int64_t h, uint32_t seed)
{
    CaseResult res{true, 0.0, 1.0, 0.1, 0, 0};
    std::mt19937 rng(seed);

    // ── 构造输入（fp16 主线：input/weight fp16，grad/softmax fp32，mask uint8，target int64）──
    std::vector<float> gradFp32(static_cast<size_t>(bt));
    std::vector<float> softmaxFp32(static_cast<size_t>(bt * v));
    std::vector<float> inputFp32(static_cast<size_t>(bt * h));
    std::vector<float> weightFp32(static_cast<size_t>(v * h));
    std::vector<int64_t> target(static_cast<size_t>(bt));
    std::vector<uint8_t> maskBytes(static_cast<size_t>((bt + 7) / 8), 0xFF);  // padding bit 置 1（上游契约）
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_real_distribution<float> upm(-1.0f, 1.0f);
    for (int64_t i = 0; i < bt; i++) {
        gradFp32[static_cast<size_t>(i)] = upm(rng);
        // softmax 行归一化（高性能模式 P 直通消费：行内合法概率分布）
        double rowSum = 0.0;
        for (int64_t j = 0; j < v; j++) {
            double x = std::exp(4.0 * u01(rng) - 2.0);  // (0, e^2]
            softmaxFp32[static_cast<size_t>(i * v + j)] = static_cast<float>(x);
            rowSum += x;
        }
        for (int64_t j = 0; j < v; j++) {
            softmaxFp32[static_cast<size_t>(i * v + j)] =
                static_cast<float>(softmaxFp32[static_cast<size_t>(i * v + j)] / rowSum);
        }
        const bool outOfRange = (i % 4 == 3);  // 每 4 行 1 个越界样本（bit=1 → 本卡不减 1）
        const uint8_t bit = outOfRange ? 1 : 0;
        if (bit == 0) {
            maskBytes[static_cast<size_t>(i >> 3)] &= static_cast<uint8_t>(~(1u << (i & 7)));
        } else {
            maskBytes[static_cast<size_t>(i >> 3)] |= static_cast<uint8_t>(1u << (i & 7));
        }
        // maskedTarget：范围内 = 随机局部索引；越界 = 0（上游契约）
        target[static_cast<size_t>(i)] = outOfRange ? 0 : static_cast<int64_t>(rng() % static_cast<uint32_t>(v));
        for (int64_t k = 0; k < h; k++) {
            inputFp32[static_cast<size_t>(i * h + k)] = upm(rng);
        }
    }
    for (auto &w : weightFp32) w = upm(rng);

    // fp16 化（kernel GEMM A/B 面为 fp16，golden 用 fp32 输入序列以隔离 GEMM 输入舍入差异于容差内）
    std::vector<uint16_t> inputFp16(inputFp32.size());
    for (size_t k = 0; k < inputFp32.size(); k++) inputFp16[k] = Fp32ToFp16Bits(inputFp32[k]);
    std::vector<uint16_t> weightFp16(weightFp32.size());
    for (size_t k = 0; k < weightFp32.size(); k++) weightFp16[k] = Fp32ToFp16Bits(weightFp32[k]);

    // ── golden（FP64 中间）──
    std::vector<float> dgradGolden;
    std::vector<float> wgradGolden;
    GoldenCompute(bt, v, h, softmaxFp32, gradFp32, maskBytes, target, inputFp32, weightFp32, dgradGolden, wgradGolden);

    // ── device 侧构造 + aclnn 两段式调用 ──
    const std::vector<int64_t> gradShape{bt};
    const std::vector<int64_t> inputShape{bt, h};
    const std::vector<int64_t> weightShape{v, h};
    const std::vector<int64_t> maskShape{static_cast<int64_t>(maskBytes.size())};
    const std::vector<int64_t> targetShape{bt};
    const std::vector<int64_t> softmaxShape{bt, v};
    const std::vector<int64_t> dgradShape{bt, h};
    const std::vector<int64_t> wgradShape{v, h};

    // BT=0：宿主侧至少 1 元素（避免空指针 memcpy），shape 仍为真实 0 维
    if (gradFp32.empty()) gradFp32.resize(1);
    if (inputFp16.empty()) inputFp16.resize(1);
    if (weightFp16.empty()) weightFp16.resize(1);
    if (maskBytes.empty()) maskBytes.resize(1, 0xFF);
    if (target.empty()) target.resize(1);
    if (softmaxFp32.empty()) softmaxFp32.resize(1);
    void *gradDev = H2D(gradFp32.data(), gradFp32.size() * sizeof(float));
    void *inputDev = H2D(inputFp16.data(), inputFp16.size() * sizeof(uint16_t));
    void *weightDev = H2D(weightFp16.data(), weightFp16.size() * sizeof(uint16_t));
    void *maskDev = H2D(maskBytes.data(), maskBytes.size());
    void *targetDev = H2D(target.data(), target.size() * sizeof(int64_t));
    void *softmaxDev = H2D(softmaxFp32.data(), softmaxFp32.size() * sizeof(float));
    std::vector<uint16_t> dgradHost(static_cast<size_t>(std::max<int64_t>(bt * h, 1)), 0x7CFF /*fill junk*/);
    std::vector<uint16_t> wgradHost(static_cast<size_t>(std::max<int64_t>(v * h, 1)), 0x7CFF);
    void *dgradDev = H2D(dgradHost.data(), std::max<size_t>(dgradHost.size() * sizeof(uint16_t), 4));
    void *wgradDev = H2D(wgradHost.data(), wgradHost.size() * sizeof(uint16_t));

    aclTensor *gradT = MakeTensor(gradDev, gradShape, ACL_FLOAT);
    aclTensor *inputT = MakeTensor(inputDev, inputShape, ACL_FLOAT16);
    aclTensor *weightT = MakeTensor(weightDev, weightShape, ACL_FLOAT16);
    aclTensor *maskT = MakeTensor(maskDev, maskShape, ACL_UINT8);
    aclTensor *targetT = MakeTensor(targetDev, targetShape, ACL_INT64);
    aclTensor *softmaxT = MakeTensor(softmaxDev, softmaxShape, ACL_FLOAT);
    aclTensor *dgradT = MakeTensor(dgradDev, dgradShape, ACL_FLOAT16);
    aclTensor *wgradT = MakeTensor(wgradDev, wgradShape, ACL_FLOAT16);

    const float labelSmoothing = 0.0f;
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    auto ret = aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize(gradT, inputT, weightT, maskT, targetT,
        labelSmoothing, nullptr, nullptr, softmaxT, dgradT, wgradT, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
        printf("GetWorkspaceSize failed ret=%d\n", ret); res.pass = false; return res);
    void *workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
            printf("ws malloc fail\n"); res.pass = false; return res);
    }
    ret = aclnnFusedLinearCrossEntropyLossGrad(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, printf("Run failed ret=%d\n", ret); res.pass = false; return res);
    CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, printf("sync fail\n"); res.pass = false; return res);

    // ── 拷回比对 ──
    const size_t dgradBytes = static_cast<size_t>(bt * h) * sizeof(uint16_t);
    const size_t wgradBytes = static_cast<size_t>(v * h) * sizeof(uint16_t);
    std::vector<uint16_t> dgradOut(static_cast<size_t>(bt * h), 0);
    std::vector<uint16_t> wgradOut(static_cast<size_t>(v * h), 0);
    if (dgradBytes > 0) {
        CHECK_RET(aclrtMemcpy(dgradOut.data(), dgradBytes, dgradDev, dgradBytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
            printf("dgrad copy fail\n"); res.pass = false; return res);
    }
    CHECK_RET(aclrtMemcpy(wgradOut.data(), wgradBytes, wgradDev, wgradBytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
        printf("wgrad copy fail\n"); res.pass = false; return res);

    printf("case bt=%ld v=%ld h=%ld (ws=%luB):\n", bt, v, h, static_cast<unsigned long>(workspaceSize));

    // ── U workspace 回读诊断：判定 AIV 侧写入是否生效（U 布局 = workspace 起始 [BT,V] fp16）──
    if (bt > 0 && workspace != nullptr) {
        // ── 全 workspace 扫描：按 golden U 首行 fp16 位模式定位真实 U 偏移 ──
        {
            const size_t wsTotal = static_cast<size_t>(workspaceSize);
            std::vector<uint16_t> wsDump(wsTotal / sizeof(uint16_t), 0);
            CHECK_RET(aclrtMemcpy(wsDump.data(), wsTotal, workspace, wsTotal, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
                printf("ws scan copy failed\n"); res.pass = false; return res);
            // golden U 首行前 4 个值的 fp16 位模式
            const float g0v = gradFp32[0];
            const int64_t t0v = target[0];
            const float upd0v = 1.0f - static_cast<float>((maskBytes[0]) & 1);
            uint16_t pat[4];
            for (int k = 0; k < 4; k++) {
                float u = softmaxFp32[static_cast<size_t>(k)] * g0v - ((t0v == k && upd0v != 0.0f) ? 1.0f : 0.0f);
                pat[k] = Fp32ToFp16Bits(u);
            }
            printf("  [ws scan] pattern fp16 bits: %04x %04x %04x %04x\n", pat[0], pat[1], pat[2], pat[3]);
            int hits = 0;
            for (size_t i = 0; i + 4 <= wsDump.size() && hits < 3; i++) {
                if (wsDump[i] == pat[0] && wsDump[i + 1] == pat[1] && wsDump[i + 2] == pat[2] &&
                    wsDump[i + 3] == pat[3]) {
                    printf("  [ws scan] FOUND at byte offset %zu (0x%zx)\n", i * sizeof(uint16_t), i * sizeof(uint16_t));
                    hits++;
                }
            }
            if (hits == 0) {
                printf("  [ws scan] pattern NOT found anywhere in %zuB workspace\n", wsTotal);
            }
        }
        // user workspace 起点 = workspace + 系统区（host tiling 预留 SYS_WORKSPACE_BYTES=16MB）
        const size_t sysPart = 16 * 1024 * 1024;
        std::vector<uint16_t> uDump(static_cast<size_t>(bt * v), 0);
        CHECK_RET(aclrtMemcpy(uDump.data(), uDump.size() * sizeof(uint16_t),
            static_cast<char *>(workspace) + sysPart, uDump.size() * sizeof(uint16_t),
            ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
            printf("U dump copy failed\n"); res.pass = false; return res);
        {
            printf("  [U dump] per-row first 3 elems (rows=%ld):\n", static_cast<long>(bt));
            for (int64_t r = 0; r < bt && r < 8; r++) {
                printf("    row%ld: %.6f %.6f %.6f  (grad=%.6f target=%ld bit=%d)\n", static_cast<long>(r),
                    Fp16BitsToFp32(uDump[static_cast<size_t>(r * v)]),
                    Fp16BitsToFp32(uDump[static_cast<size_t>(r * v + 1)]),
                    Fp16BitsToFp32(uDump[static_cast<size_t>(r * v + 2)]),
                    gradFp32[static_cast<size_t>(r)], static_cast<long>(target[static_cast<size_t>(r)]),
                    (maskBytes[static_cast<size_t>(r >> 3)] >> (r & 7)) & 1);
            }
            printf("  [U golden] per-row first 3 elems:\n");
            for (int64_t r = 0; r < bt && r < 8; r++) {
                const float g = gradFp32[static_cast<size_t>(r)];
                const int64_t t = target[static_cast<size_t>(r)];
                const float upd = 1.0f - static_cast<float>((maskBytes[static_cast<size_t>(r >> 3)] >> (r & 7)) & 1);
                printf("    row%ld: %.6f %.6f %.6f\n", static_cast<long>(r),
                    softmaxFp32[static_cast<size_t>(r * v)] * g - ((t == 0 && upd != 0.0f) ? 1.0f : 0.0f),
                    softmaxFp32[static_cast<size_t>(r * v + 1)] * g - ((t == 1 && upd != 0.0f) ? 1.0f : 0.0f),
                    softmaxFp32[static_cast<size_t>(r * v + 2)] * g - ((t == 2 && upd != 0.0f) ? 1.0f : 0.0f));
            }
            {
                // AIV 心跳探针：U 尾 64B（16 个 uint32；多核 last-writer-wins）
                const size_t tail32 = static_cast<size_t>(bt * v * 2 - 64) / 4;
                const uint32_t *hb = reinterpret_cast<const uint32_t *>(uDump.data()) + tail32;
                printf("  [AIV heartbeat] magic=%08x ubSize=%u(0x%x) blockIdx=%u taskRation=%u\n",
                    hb[0], hb[1], hb[1], hb[2], hb[3]);
                if (hb[0] == 0xC0DEC0DEu) {
                    printf("  [AIV heartbeat] *** AIV PARTITION ALIVE *** (UB budget=%uB)\n", hb[1]);
                } else {
                    printf("  [AIV heartbeat] *** AIV PARTITION DEAD (no marker written) ***\n");
                }
            }
            printf("  [softmax raw] row0 first 3: %.6f %.6f %.6f; row1 first 3: %.6f %.6f %.6f\n",
                softmaxFp32[0], softmaxFp32[1], softmaxFp32[2],
                softmaxFp32[static_cast<size_t>(v)], softmaxFp32[static_cast<size_t>(v + 1)],
                softmaxFp32[static_cast<size_t>(v + 2)]);
            // 与 golden U 首行对比（利用 golden 重算）
            std::vector<float> uGoldenRow(static_cast<size_t>(v));
            const float g0 = gradFp32[0];
            const int64_t t0 = target[0];
            const float upd0 = 1.0f - static_cast<float>((maskBytes[0] >> 0) & 1);
            for (int64_t j = 0; j < v; j++) {
                float u = softmaxFp32[static_cast<size_t>(j)] * g0;
                if (j == t0 && upd0 != 0.0f) u -= 1.0f;
                uGoldenRow[static_cast<size_t>(j)] = u;
            }
            printf("  [U golden row (10 elems)]: ");
            for (int k = 0; k < 10 && k < v; k++) printf("%.6f ", uGoldenRow[static_cast<size_t>(k)]);
            printf("\n");
        }
    }
    const bool passD = CompareFp16(dgradOut, dgradGolden, "inputGradOut", res.mismatchDgrad);
    const bool passW = CompareFp16(wgradOut, wgradGolden, "weightGradOut", res.mismatchWgrad);
    res.pass = passD && passW;

    aclDestroyTensor(gradT);
    aclDestroyTensor(inputT);
    aclDestroyTensor(weightT);
    aclDestroyTensor(maskT);
    aclDestroyTensor(targetT);
    aclDestroyTensor(softmaxT);
    aclDestroyTensor(dgradT);
    aclDestroyTensor(wgradT);
    return res;
}

int main()
{
    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, printf("aclInit fail\n"); return 1);
    aclrtStream stream = nullptr;
    CHECK_RET(aclrtSetDevice(0) == ACL_SUCCESS, printf("setDevice fail\n"); return 1);
    CHECK_RET(aclrtCreateStream(&stream) == ACL_SUCCESS, printf("createStream fail\n"); return 1);

    bool allPass = true;
    // case1：正常 shape（PLAN L0 主线）
    allPass &= RunCase(stream, 8, 128, 4, 20261120).pass;
    // case2：BT=1 单 token
    allPass &= RunCase(stream, 1, 128, 4, 20261121).pass;
    // case3：BT=13 位图尾块（2 字节 16 bit ≥ 13，padding bit 置 1）
    allPass &= RunCase(stream, 13, 128, 4, 20261122).pass;
    // case4：BT=0 空 tensor（weightGradOut 全 0 断言在 golden 内：对 0 行求和）
    allPass &= RunCase(stream, 0, 128, 4, 20261123).pass;

    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(0);
    (void)aclFinalize();
    printf(allPass ? "\n==== ALL CASES PASS ====\n" : "\n==== SOME CASES FAIL ====\n");
    return allPass ? 0 : 1;
}
