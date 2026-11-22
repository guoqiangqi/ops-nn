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
 * \brief fused_linear_cross_entropy_loss_grad A5（arch35）主线 NPU 冒烟测试。
 *
 * 迭代一覆盖（PLAN.md L0 主线 + 边界，回归项）：
 *   case1 正常 shape：BT=8, V=128, H=4（高性能模式 fp16 × int64，softmaxOptional 非空）
 *   case2 BT=1 单 token / case3 BT=13 位图尾块 / case4 BT=0 空 tensor
 *
 * 迭代二覆盖（PLAN.md iterations[2]：省显存全链 + 全 dtype 矩阵抽查）：
 *   case5 省显存 fp16×int64 多 wave：BT=320, V=256, H=8——3 stripes（128+128+64）→ 2 waves，
 *        fwd N 列切分（V=256 经收缩网格切分，transB 列切片闭合）+ wgrad M 切分 + dgrad M 切分；
 *   case6 省显存 fp16×int64 位图尾块：BT=13, V=128, H=4（单 stripe 尾行 < R，仅读前 BT bit）；
 *   case7 高性能 bf16×int64：BT=64, V=512, H=256（穿刺2 shape 回归；bf16 容差 2^-6）；
 *   case8 高性能 fp16×int32：BT=64, V=256, H=128（穿刺3 shape 回归；int32 零开销扩展）；
 *   case9 省显存 bf16×int32：BT=160, V=256, H=8（全矩阵余下组合，2 waves）。
 *
 * golden 按 spec.yaml math_semantics（REQUIREMENTS §4.2.3 统一语义）CPU FP64/FP32 高精度实现；
 * 高性能模式 P=softmaxOptional 直通；省显存模式 P=exp(logits−lmax)/lsum（logits=input·weight^T
 * FP64 重算，lmax/lsum 取该 logits 的行 max/行 exp 和——模拟上游 all-reduce 给定值，AP-004 口径）。
 * 比对口径 spec numerical_tolerance：fp16 atol=rtol=2^-9 / bf16 2^-6、matched_ratio ≥ 0.99、
 * max_abs_error ≤ 0.1 / 1.0。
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

enum InDtype { IN_FP16, IN_BF16 };
enum IdxDtype { IDX_INT64, IDX_INT32 };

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

// 软件 fp32→bf16 位级转换（就近舍入到偶，bf16 = fp32 高 16 位 + RNE）
static uint16_t Fp32ToBf16Bits(float v)
{
    uint32_t x;
    std::memcpy(&x, &v, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t mant = x & 0x7FFFFFu;
    uint16_t high = static_cast<uint16_t>(x >> 16);
    const uint32_t rem = mant & 0xFFFFu;       // 低 16 位（舍入判据）
    const uint32_t half = 0x8000u;
    if (rem > half || (rem == half && (high & 1u))) {
        high++;  // 就近舍入到偶（含尾数进位到指数）
    }
    return sign | (high & 0x7FFFu);
}

static float Bf16BitsToFp32(uint16_t bits)
{
    const uint32_t x = static_cast<uint32_t>(bits) << 16;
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

// CPU golden 后段（spec formula，FP64 中间；乘序修订 iter-fix-onemul-order：先减后乘）：
// U = (P − onehot*(1−bit))*grad；dgrad=U·W；wgrad=U^T·x
// （P 由调用方按模式构造：高性能=softmaxOptional 直通；省显存=exp(logits−lmax)/lsum）
static void GoldenCompute(int64_t bt, int64_t v, int64_t h, const std::vector<float> &prob,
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
            double u = static_cast<double>(prob[static_cast<size_t>(i * v + j)]);
            if (j == target[static_cast<size_t>(i)] && upd != 0.0f) {
                u -= static_cast<double>(upd);  // one-hot 先减（减项随行乘 grad）
            }
            u *= static_cast<double>(grad[static_cast<size_t>(i)]);  // 后行乘 grad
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
    int64_t &mismatchOut, bool isBf16)
{
    const double atol = isBf16 ? 1.5625e-2 : 1.953125e-3;  // bf16 2^-6 / fp16 2^-9（spec）
    const double rtol = atol;
    const double maxAbsLimit = isBf16 ? 1.0 : 0.1;
    int64_t mismatch = 0;
    double maxAbs = 0.0;
    for (size_t k = 0; k < actual.size(); k++) {
        const double a = static_cast<double>(isBf16 ? Bf16BitsToFp32(actual[k]) : Fp16BitsToFp32(actual[k]));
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

// 通用用例：mode（highPerf=softmax 直通 / memSave=softmax 空指针 + 给定 lmax/lsum）× inDtype × idxDtype
static CaseResult RunCase(aclrtStream stream, int64_t bt, int64_t v, int64_t h, uint32_t seed, InDtype inDtype,
    IdxDtype idxDtype, bool memSave)
{
    CaseResult res{true, 0.0, 1.0, inDtype == IN_BF16 ? 1.0 : 0.1, 0, 0};
    const bool isBf16 = (inDtype == IN_BF16);
    std::mt19937 rng(seed);

    // ── 构造输入（grad/softmax/lmax/lsum FP32；input/weight 目标 dtype；mask uint8；target idx dtype）──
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
        // softmax 行归一化（高性能模式 P 直通消费：行内合法概率分布；省显存模式不消费此输入）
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

    // ── P 构造 + golden（FP64 中间；省显存模式按 AP-004 口径使用"给定的"全局 lmax/lsum）──
    std::vector<float> prob(static_cast<size_t>(bt * v));
    std::vector<float> lmaxFp32(static_cast<size_t>(bt));
    std::vector<float> lsumFp32(static_cast<size_t>(bt));
    if (memSave) {
        // logits = input·weight^T（FP64）；lmax/lsum = 该 logits 的行 max / 行 exp 和（上游 all-reduce 模拟）
        for (int64_t i = 0; i < bt; i++) {
            double rowMax = -1e300;
            for (int64_t j = 0; j < v; j++) {
                double s = 0.0;
                for (int64_t k = 0; k < h; k++) {
                    s += static_cast<double>(inputFp32[static_cast<size_t>(i * h + k)]) *
                         static_cast<double>(weightFp32[static_cast<size_t>(j * h + k)]);
                }
                softmaxFp32[static_cast<size_t>(i * v + j)] = static_cast<float>(s);  // 复用缓存 logits
                if (s > rowMax) rowMax = s;
            }
            double se = 0.0;
            for (int64_t j = 0; j < v; j++) {
                se += std::exp(static_cast<double>(softmaxFp32[static_cast<size_t>(i * v + j)]) - rowMax);
            }
            lmaxFp32[static_cast<size_t>(i)] = static_cast<float>(rowMax);
            lsumFp32[static_cast<size_t>(i)] = static_cast<float>(se);
            for (int64_t j = 0; j < v; j++) {
                prob[static_cast<size_t>(i * v + j)] = static_cast<float>(
                    std::exp(static_cast<double>(softmaxFp32[static_cast<size_t>(i * v + j)]) - rowMax) / se);
            }
        }
    } else {
        prob = softmaxFp32;  // 高性能模式：P 直通（不重新归一化）
    }
    std::vector<float> dgradGolden;
    std::vector<float> wgradGolden;
    GoldenCompute(bt, v, h, prob, gradFp32, maskBytes, target, inputFp32, weightFp32, dgradGolden, wgradGolden);

    // ── 目标 dtype 位级转换（kernel GEMM A/B 面；golden 用 fp32 输入序列以隔离输入舍入差异于容差内）──
    std::vector<uint16_t> inputBits(inputFp32.size());
    std::vector<uint16_t> weightBits(weightFp32.size());
    for (size_t k = 0; k < inputFp32.size(); k++) {
        inputBits[k] = isBf16 ? Fp32ToBf16Bits(inputFp32[k]) : Fp32ToFp16Bits(inputFp32[k]);
    }
    for (size_t k = 0; k < weightFp32.size(); k++) {
        weightBits[k] = isBf16 ? Fp32ToBf16Bits(weightFp32[k]) : Fp32ToFp16Bits(weightFp32[k]);
    }
    const aclDataType inAcl = isBf16 ? ACL_BF16 : ACL_FLOAT16;
    const aclDataType idxAcl = (idxDtype == IDX_INT32) ? ACL_INT32 : ACL_INT64;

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
    if (inputBits.empty()) inputBits.resize(1);
    if (weightBits.empty()) weightBits.resize(1);
    if (maskBytes.empty()) maskBytes.resize(1, 0xFF);
    if (target.empty()) target.resize(1);
    if (softmaxFp32.empty()) softmaxFp32.resize(1);
    if (lmaxFp32.empty()) lmaxFp32.resize(1);
    if (lsumFp32.empty()) lsumFp32.resize(1);
    // maskedTarget 按 idx dtype 下发（int32 用独立缓冲；上游契约索引 ∈ [0,V)，int32 无损承载）
    std::vector<int32_t> targetI32;
    if (idxDtype == IDX_INT32) {
        targetI32.reserve(target.size());
        for (auto t : target) targetI32.push_back(static_cast<int32_t>(t));
    }
    void *gradDev = H2D(gradFp32.data(), gradFp32.size() * sizeof(float));
    void *inputDev = H2D(inputBits.data(), inputBits.size() * sizeof(uint16_t));
    void *weightDev = H2D(weightBits.data(), weightBits.size() * sizeof(uint16_t));
    void *maskDev = H2D(maskBytes.data(), maskBytes.size());
    void *targetDev = (idxDtype == IDX_INT32) ?
        H2D(targetI32.data(), targetI32.size() * sizeof(int32_t)) :
        H2D(target.data(), target.size() * sizeof(int64_t));
    void *lmaxDev = H2D(lmaxFp32.data(), lmaxFp32.size() * sizeof(float));
    void *lsumDev = H2D(lsumFp32.data(), lsumFp32.size() * sizeof(float));
    void *softmaxDev = H2D(softmaxFp32.data(), softmaxFp32.size() * sizeof(float));
    std::vector<uint16_t> dgradHost(static_cast<size_t>(std::max<int64_t>(bt * h, 1)), 0x7CFF /*fill junk*/);
    std::vector<uint16_t> wgradHost(static_cast<size_t>(std::max<int64_t>(v * h, 1)), 0x7CFF);
    void *dgradDev = H2D(dgradHost.data(), std::max<size_t>(dgradHost.size() * sizeof(uint16_t), 4));
    void *wgradDev = H2D(wgradHost.data(), wgradHost.size() * sizeof(uint16_t));

    aclTensor *gradT = MakeTensor(gradDev, gradShape, ACL_FLOAT);
    aclTensor *inputT = MakeTensor(inputDev, inputShape, inAcl);
    aclTensor *weightT = MakeTensor(weightDev, weightShape, inAcl);
    aclTensor *maskT = MakeTensor(maskDev, maskShape, ACL_UINT8);
    aclTensor *targetT = MakeTensor(targetDev, targetShape, idxAcl);
    aclTensor *lmaxT = MakeTensor(lmaxDev, gradShape, ACL_FLOAT);
    aclTensor *lsumT = MakeTensor(lsumDev, gradShape, ACL_FLOAT);
    aclTensor *softmaxT = MakeTensor(softmaxDev, softmaxShape, ACL_FLOAT);
    aclTensor *dgradT = MakeTensor(dgradDev, dgradShape, inAcl);
    aclTensor *wgradT = MakeTensor(wgradDev, wgradShape, inAcl);

    const float labelSmoothing = 0.0f;
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    // 高性能：softmax 非空（lmax/lsum 空指针，spec 注释口径——被忽略）；省显存：softmax 空指针 +
    // lmax/lsum 必填（模拟上游 all-reduce 给定值）
    auto ret = aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize(gradT, inputT, weightT, maskT, targetT,
        labelSmoothing, memSave ? lmaxT : nullptr, memSave ? lsumT : nullptr, memSave ? nullptr : softmaxT,
        dgradT, wgradT, &workspaceSize, &executor);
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

    const char *modeTag = memSave ? "memSave" : "highPerf";
    const char *inTag = isBf16 ? "bf16" : "fp16";
    const char *idxTag = (idxDtype == IDX_INT32) ? "int32" : "int64";
    printf("case bt=%ld v=%ld h=%ld mode=%s in=%s idx=%s (ws=%luB):\n", bt, v, h, modeTag, inTag, idxTag,
        static_cast<unsigned long>(workspaceSize));

    const bool passD = CompareFp16(dgradOut, dgradGolden, "inputGradOut", res.mismatchDgrad, isBf16);
    const bool passW = CompareFp16(wgradOut, wgradGolden, "weightGradOut", res.mismatchWgrad, isBf16);
    res.pass = passD && passW;
    if (bt == 0) {
        // BT=0 诊断：输出是否仍为宿主 junk 填充（0x7CFF=NaN → 清零未执行的指纹）
        printf("  [BT=0 wgrad first 8 bits]:");
        for (int k = 0; k < 8; k++) printf(" %04x", wgradOut[static_cast<size_t>(k)]);
        printf(" (junk-fill=7cff -> zero-path NOT executed; all-0 -> executed)\n");
    }

    aclDestroyTensor(gradT);
    aclDestroyTensor(inputT);
    aclDestroyTensor(weightT);
    aclDestroyTensor(maskT);
    aclDestroyTensor(targetT);
    aclDestroyTensor(lmaxT);
    aclDestroyTensor(lsumT);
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
    // ── 迭代一回归（高性能 fp16 × int64）──
    allPass &= RunCase(stream, 8, 128, 4, 20261120, IN_FP16, IDX_INT64, false).pass;
    allPass &= RunCase(stream, 1, 128, 4, 20261121, IN_FP16, IDX_INT64, false).pass;
    allPass &= RunCase(stream, 13, 128, 4, 20261122, IN_FP16, IDX_INT64, false).pass;
    allPass &= RunCase(stream, 0, 128, 4, 20261123, IN_FP16, IDX_INT64, false).pass;
    // ── 迭代二：省显存全链（fp16 × int64 新链路）──
    // BT=320/V=256/H=8：3 stripes（128+128+64）→ 2 waves；wgrad M 切分（transA M 列切片）+ dgrad M 切分
    allPass &= RunCase(stream, 320, 256, 8, 20261124, IN_FP16, IDX_INT64, true).pass;
    // BT=13 位图尾块（单 stripe 尾行 13 < R=128；仅读前 BT bit）
    allPass &= RunCase(stream, 13, 128, 4, 20261125, IN_FP16, IDX_INT64, true).pass;
    // BT=160/V=2048/H=8：fwd N 列切分（V=2048/scN 多块，transB 列切片闭合）+ 大网格双 GEMM
    allPass &= RunCase(stream, 160, 2048, 8, 20261129, IN_FP16, IDX_INT64, true).pass;
    // ── 迭代二：dtype 矩阵抽查 ──
    // 高性能 bf16 × int64（穿刺2 shape 回归；bf16 容差 2^-6）
    allPass &= RunCase(stream, 64, 512, 256, 20261126, IN_BF16, IDX_INT64, false).pass;
    // 高性能 fp16 × int32（穿刺3 shape 回归；int32 零开销扩展）
    allPass &= RunCase(stream, 64, 256, 128, 20261127, IN_FP16, IDX_INT32, false).pass;
    // 省显存 bf16 × int32（全矩阵余下组合；2 stripes → 1 wave + 尾 stripe 32 行）
    allPass &= RunCase(stream, 160, 256, 8, 20261128, IN_BF16, IDX_INT32, true).pass;
    // 高性能 fp16 × int64 大 H：dgrad/wgrad N 列切分（B 侧列切片闭合，H=1024 → 多 N 块）
    allPass &= RunCase(stream, 64, 128, 1024, 20261130, IN_FP16, IDX_INT64, false).pass;

    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(0);
    (void)aclFinalize();
    printf(allPass ? "\n==== ALL CASES PASS ====\n" : "\n==== SOME CASES FAIL ====\n");
    return allPass ? 0 : 1;
}
