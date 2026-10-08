/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_dec_enc_fused_kernel.cpp
 * \brief DecEncFusedKernel 四个向量原语的 CPU 仿真 UT（MC62CM12AA / 5102）
 *
 * ---------------------------------------------------------------------------
 * 为什么测原语而不是整个算子
 * ---------------------------------------------------------------------------
 * 这个算子只支持一个形状：x 是 133 MB，y 是 1.06 GB。CPU 仿真要把 y 整个分配出来
 * （搬出的目的偏移按 channel * 2160 * 3840 算，第 31 个通道就落在那 1.06 GB 的末尾,
 * 没法只分配一小块），一个 UT 吃 1.2 GB 显存级的 host 内存不合适。
 *
 * 而这个算子的全部算术都集中在四个向量原语里，剩下的是搬运和下标。所以这里直接在小
 * 缓冲上驱动那四个原语 —— 代价是毫秒级，覆盖的正是会算错的那部分。
 *
 * 分块下标、UB 预算、形状拦截由 op_tiling 的 UT 覆盖（那些是纯 host 逻辑）。
 *
 * ---------------------------------------------------------------------------
 * 这个测试存在的首要理由：钉死 Axpy 的累加语义
 * ---------------------------------------------------------------------------
 * 混合路（路 3 / 路 7）把 MicroAPI::Axpy 当累加器用：首项 Muls 起头，后三项 Axpy
 * 累加，期望 dst = dst + src * scalar。这是从 vaxpy 这个名字和它的形参顺序推断的,
 * **没有文档明文保证**。
 *
 * 如果 Axpy 其实是覆盖（dst = src * scalar），混合路只会剩下最后一项，而且
 * **不会报任何错** —— 它是一个安静的错数。所以 MixAccumulatesNotOverwrites 这条用例
 * 故意把四个通道填成 1 / 2 / 4 / 8、权重全取 1：
 *   - 累加 -> 15
 *   - 覆盖 -> 8
 * 两者差了近一倍，不可能看错。这条用例红了就把 VecMix 换成 Muls + Add 的写法。
 */

#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>

#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "kernel_operator.h"

#include "arch35/dec_enc_fused_kernel_impl.h"

using namespace AscendC;
namespace K = DecEncFusedKernel;
namespace S = DecEncFusedKernelShape;

namespace {
// 探针用的元素数。必须是向量长度 (64) 的整数倍 —— VecXxx 的 vfLoop 是 count / VL,
// 不处理尾段（真几何里 5760 = 90 * 64 也是整除的，见 impl.h 顶上的 static_assert）。
constexpr int32_t PROBE_N = 256;
constexpr int32_t PROBE_CIN = S::CIN;

// 探针的参数布局（一块 GM 缓冲，按下标取）。
constexpr int32_t P_SCALE = 0;               // VecMuls 的标量
constexpr int32_t P_BIAS = 1;                // VecAdds 的标量
constexpr int32_t P_EXP = 2;                 // VecPow 的指数
constexpr int32_t P_WEIGHT = 3;              // VecMix 的 4 个权重
constexpr int32_t P_TOTAL = P_WEIGHT + S::CIN;

// 输出按原语分段摆放。
constexpr int32_t OUT_MULS = 0;
constexpr int32_t OUT_ADDS = 1;
constexpr int32_t OUT_POW = 2;
constexpr int32_t OUT_MIX = 3;
constexpr int32_t OUT_SEGMENTS = 4;
} // namespace

/*!
 * \brief 在小缓冲上依次驱动四个向量原语。
 *
 * xGm      PROBE_CIN 个通道，每个 PROBE_N 个 fp32，通道首尾相接
 * paramGm  P_TOTAL 个 fp32
 * outGm    OUT_SEGMENTS 段，每段 PROBE_N 个 fp32
 *
 * 逐元素的原语（Muls / Adds / Pow）只作用在通道 0 上；混合原语吃全部 PROBE_CIN 个
 * 通道，出一个通道。
 */
extern "C" __global__ __aicore__ void defk_probe_primitives(GM_ADDR xGm, GM_ADDR paramGm, GM_ADDR outGm)
{
    // 必须有。CPU 仿真下 LocalTensor 的地址解析要走全局 TPipe，缺了它会在 fork 出来的
    // 子进程里直接 SIGSEGV，而主进程只看到"输出没被写过"，看不到崩溃原因。
    TPipe pipe;

    GlobalTensor<float> xg;
    xg.SetGlobalBuffer((__gm__ float*)xGm);
    GlobalTensor<float> pg;
    pg.SetGlobalBuffer((__gm__ float*)paramGm);
    GlobalTensor<float> og;
    og.SetGlobalBuffer((__gm__ float*)outGm);

    TBuf<TPosition::VECCALC> xBuf;
    TBuf<TPosition::VECCALC> yBuf;
    TBuf<TPosition::VECCALC> pBuf;
    pipe.InitBuffer(xBuf, PROBE_CIN * PROBE_N * sizeof(float));
    pipe.InitBuffer(yBuf, PROBE_N * sizeof(float));
    pipe.InitBuffer(pBuf, ((P_TOTAL * (int32_t)sizeof(float) + 31) / 32) * 32);
    LocalTensor<float> x = xBuf.Get<float>();
    LocalTensor<float> y = yBuf.Get<float>();
    LocalTensor<float> p = pBuf.Get<float>();

    DataCopyPadExtParams<float> pad{false, 0, 0, 0};
    DataCopyExtParams xCopy{1, PROBE_CIN * PROBE_N * (uint32_t)sizeof(float), 0, 0, 0};
    DataCopyPad(x, xg, xCopy, pad);
    DataCopyExtParams pCopy{1, P_TOTAL * (uint32_t)sizeof(float), 0, 0, 0};
    DataCopyPad(p, pg, pCopy, pad);
    // MTE2 -> S：下面要用 GetValue 读标量，和 MTE2 之间没有隐式依赖。
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    // MTE2 -> V：向量原语要读刚搬进来的 x。
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    const float scaleValue = p.GetValue(P_SCALE);
    const float biasValue = p.GetValue(P_BIAS);
    const float exponent = p.GetValue(P_EXP);
    float weight[S::CIN];
    for (int32_t i = 0; i < S::CIN; ++i) {
        weight[i] = p.GetValue(P_WEIGHT + i);
    }

    DataCopyExtParams outCopy{1, PROBE_N * (uint32_t)sizeof(float), 0, 0, 0};

    K::VecMuls(y, x, scaleValue, PROBE_N);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(og[OUT_MULS * PROBE_N], y, outCopy);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

    K::VecAdds(y, x, biasValue, PROBE_N);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(og[OUT_ADDS * PROBE_N], y, outCopy);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

    K::VecPow(y, x, exponent, PROBE_N);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(og[OUT_POW * PROBE_N], y, outCopy);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

    K::VecMix(y, x, weight, PROBE_N, PROBE_N);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(og[OUT_MIX * PROBE_N], y, outCopy);
}

namespace {
struct ProbeResult {
    std::vector<float> out; // OUT_SEGMENTS * PROBE_N
};

/*!
 * \brief 跑一遍探针。x 的通道 c 第 i 个元素取 chValue[c] 和 ramp 的组合。
 *
 * \param chValue   每个通道的基值
 * \param useRamp   true 时在基值上叠加 i / PROBE_N 的斜坡，用来验证逐元素而非逐块
 */
ProbeResult RunProbe(const float chValue[S::CIN], const float weight[S::CIN], float scaleValue, float biasValue,
                     float exponent, bool useRamp)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    std::vector<float> hx((size_t)PROBE_CIN * PROBE_N);
    for (int32_t c = 0; c < PROBE_CIN; ++c) {
        for (int32_t i = 0; i < PROBE_N; ++i) {
            const float ramp = useRamp ? (float)i / (float)PROBE_N : 0.0f;
            hx[(size_t)c * PROBE_N + i] = chValue[c] + ramp;
        }
    }
    std::vector<float> hp(P_TOTAL, 0.0f);
    hp[P_SCALE] = scaleValue;
    hp[P_BIAS] = biasValue;
    hp[P_EXP] = exponent;
    for (int32_t i = 0; i < S::CIN; ++i) {
        hp[P_WEIGHT + i] = weight[i];
    }

    const size_t outElems = (size_t)OUT_SEGMENTS * PROBE_N;
    uint8_t* xBuf = (uint8_t*)AscendC::GmAlloc(hx.size() * sizeof(float));
    uint8_t* pBuf = (uint8_t*)AscendC::GmAlloc(hp.size() * sizeof(float));
    uint8_t* oBuf = (uint8_t*)AscendC::GmAlloc(outElems * sizeof(float));
    std::memcpy(xBuf, hx.data(), hx.size() * sizeof(float));
    std::memcpy(pBuf, hp.data(), hp.size() * sizeof(float));
    // 哨兵预填：用一个计算绝不会产生的值，这样"没写"和"写了个 0"区分得开。
    // 零预填在这个算子里尤其危险 —— 0 是一堆合法结果（x = 0 的 pow、权重全 0 的
    // 混合），分不清是算出来的还是压根没算。
    std::vector<float> sentinel(outElems, -12345.0f);
    std::memcpy(oBuf, sentinel.data(), outElems * sizeof(float));

    ICPU_RUN_KF(defk_probe_primitives, 1, xBuf, pBuf, oBuf);

    ProbeResult r;
    r.out.resize(outElems);
    std::memcpy(r.out.data(), oBuf, outElems * sizeof(float));

    AscendC::GmFree(xBuf);
    AscendC::GmFree(pBuf);
    AscendC::GmFree(oBuf);
    return r;
}

const float* Segment(const ProbeResult& r, int32_t segment)
{
    return r.out.data() + (size_t)segment * PROBE_N;
}

// 每一段都必须被写过。哨兵还在说明那条原语根本没执行 —— 在 regbase 通路上这是个真实
// 的失败模式：__VEC_SCOPE__ 里的 intrinsic 可能链接得上却什么都不做。
void ExpectSegmentWritten(const ProbeResult& r, int32_t segment, const char* name)
{
    const float* seg = Segment(r, segment);
    for (int32_t i = 0; i < PROBE_N; ++i) {
        ASSERT_NE(seg[i], -12345.0f) << name << " 段第 " << i << " 个元素没有被写过";
    }
}
} // namespace

class DecEncFusedKernelPrimitives : public testing::Test {
protected:
    void SetUp() override { AscendC::SetKernelMode(KernelMode::AIV_MODE); }
};

/*!
 * 本文件的首要用例：混合原语必须是累加，不是覆盖。
 *
 * 四个通道取 1 / 2 / 4 / 8，四个权重全取 1：
 *   累加 -> 1 + 2 + 4 + 8 = 15
 *   覆盖 -> 只剩最后一项 = 8
 * 这两个数差了近一倍，任何一眼都能分辨。见文件头的说明。
 */
TEST_F(DecEncFusedKernelPrimitives, MixAccumulatesNotOverwrites)
{
    const float chValue[S::CIN] = {1.0f, 2.0f, 4.0f, 8.0f};
    const float weight[S::CIN] = {1.0f, 1.0f, 1.0f, 1.0f};
    ProbeResult r = RunProbe(chValue, weight, 1.0f, 0.0f, 1.0f, /*useRamp=*/false);

    ExpectSegmentWritten(r, OUT_MIX, "mix");
    const float* mix = Segment(r, OUT_MIX);
    for (int32_t i = 0; i < PROBE_N; ++i) {
        EXPECT_NEAR(mix[i], 15.0f, 1e-5f) << "第 " << i << " 个元素：期望四个通道之和 15；"
                                          << "拿到 8 说明 Axpy 是覆盖而不是累加，"
                                          << "VecMix 要改成 Muls + Add 的写法";
    }
}

/*!
 * 混合原语的完整 4x4 算术：权重互不相同，确认每个权重配到的是正确的通道。
 * 权重取 2 的幂、通道值取另一组 2 的幂，于是每一项的乘积都不同，任何配错都会让
 * 总和偏离。
 */
TEST_F(DecEncFusedKernelPrimitives, MixPairsEachWeightWithItsChannel)
{
    const float chValue[S::CIN] = {1.0f, 2.0f, 4.0f, 8.0f};
    const float weight[S::CIN] = {16.0f, 32.0f, 64.0f, 128.0f};
    ProbeResult r = RunProbe(chValue, weight, 1.0f, 0.0f, 1.0f, /*useRamp=*/false);

    // 1*16 + 2*32 + 4*64 + 8*128 = 16 + 64 + 256 + 1024 = 1360
    const float expected = 1360.0f;
    const float* mix = Segment(r, OUT_MIX);
    for (int32_t i = 0; i < PROBE_N; ++i) {
        EXPECT_NEAR(mix[i], expected, 1e-3f) << "第 " << i << " 个元素：权重和通道的配对错了";
    }
}

/*!
 * 逐元素的三个原语。带斜坡，所以"整段填同一个值"这种错会被抓到。
 */
TEST_F(DecEncFusedKernelPrimitives, ScalarPrimitivesAreElementwise)
{
    const float chValue[S::CIN] = {0.25f, 0.5f, 0.75f, 1.0f};
    const float weight[S::CIN] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float scaleValue = 3.0f;
    const float biasValue = -0.125f;
    const float exponent = 2.0f;
    ProbeResult r = RunProbe(chValue, weight, scaleValue, biasValue, exponent, /*useRamp=*/true);

    ExpectSegmentWritten(r, OUT_MULS, "muls");
    ExpectSegmentWritten(r, OUT_ADDS, "adds");
    ExpectSegmentWritten(r, OUT_POW, "pow");

    const float* muls = Segment(r, OUT_MULS);
    const float* adds = Segment(r, OUT_ADDS);
    const float* pow3 = Segment(r, OUT_POW);
    for (int32_t i = 0; i < PROBE_N; ++i) {
        // 原语只作用在通道 0 上。
        const float xv = chValue[0] + (float)i / (float)PROBE_N;
        EXPECT_NEAR(muls[i], xv * scaleValue, 1e-5f) << "muls 第 " << i << " 个元素";
        EXPECT_NEAR(adds[i], xv + biasValue, 1e-5f) << "adds 第 " << i << " 个元素";
        // pow 走 exp(s * ln x)，不是精确幂，所以给相对容差。指数 2、底数不到 2,
        // 1e-4 的相对误差对 fp32 的 ln/exp 组合是宽松但有意义的。
        EXPECT_NEAR(pow3[i], std::pow(xv, exponent), 1e-4f * std::fabs(std::pow(xv, exponent)) + 1e-6f)
            << "pow 第 " << i << " 个元素";
    }
}

/*!
 * pow 路的零值保护：x == 0 必须出 0，不能是 NaN 或 inf。
 *
 * 这条是 VecPow 里那次比较 + 选择的全部理由。x == 0 时 ln 给 -inf，之后乘指数再取
 * exp，结果取决于硬件超越函数单元怎么处理 -inf —— 可能出 0，也可能出 NaN 或一个
 * 饱和值，不可依赖。所以 kernel 显式判了一次，这里确认那一判生效。
 */
TEST_F(DecEncFusedKernelPrimitives, PowClampsZeroBaseToZero)
{
    const float chValue[S::CIN] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float weight[S::CIN] = {0.0f, 0.0f, 0.0f, 0.0f};
    ProbeResult r = RunProbe(chValue, weight, 1.0f, 0.0f, /*exponent=*/2.0f, /*useRamp=*/false);

    ExpectSegmentWritten(r, OUT_POW, "pow");
    const float* pow3 = Segment(r, OUT_POW);
    for (int32_t i = 0; i < PROBE_N; ++i) {
        EXPECT_FALSE(std::isnan(pow3[i])) << "第 " << i << " 个元素是 NaN —— 零值保护没生效";
        EXPECT_FALSE(std::isinf(pow3[i])) << "第 " << i << " 个元素是 inf —— 零值保护没生效";
        EXPECT_FLOAT_EQ(pow3[i], 0.0f) << "第 " << i << " 个元素：x == 0 应当出 0";
    }
}
