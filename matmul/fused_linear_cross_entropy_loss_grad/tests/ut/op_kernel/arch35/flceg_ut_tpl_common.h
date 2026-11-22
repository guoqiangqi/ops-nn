/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flceg_ut_tpl_common.h
 * \brief fused_linear_cross_entropy_loss_grad arch35 kernel CPU 仿真 UT——迭代二 TPL 全 KEY 扩展
 *        的共享 golden 公共头（KEY=0~7 非主线组合的实例化编译 + 运行）。
 *
 * 使用方式（per-bin TU，一个 TU 一组 DTYPE_INPUT/DTYPE_MASKED_TARGET 宏，仿设备构建链
 * asc_opc 按 binary.json 下发宏的语义；QBMM/KFC 多 TU 先例同款）：
 *   #include "flceg_tiling_def.h"
 *   #include "flceg_stage_vector.h"
 *   #include "fused_linear_cross_entropy_loss_grad.cpp"   // 本 TU 专属宏生效
 *   #include "flceg_ut_tpl_common.h"
 *   ... RunXxxFullChain(&fused_linear_cross_entropy_loss_grad<tIdx, tIn, mode>, ...)
 *
 * ⚠️ ODR 纪律：kernel 模板体消费 per-bin 宏（DTYPE_INPUT/DTYPE_MASKED_TARGET 为模板实参），
 * 同一 <T_IDX, T_IN, MODE> 组合只允许出现在一个 TU——4 个 TU 按下表互斥瓜分 8 组 KEY：
 *   TU(fp16/int64)  → KEY=0 <0,0,0>、KEY=4 <0,0,1>   （迭代一/二主线，既有 TU）
 *   TU(fp16/int32)  → KEY=1 <1,0,0>、KEY=5 <1,0,1>   （本头消费方）
 *   TU(bf16/int64)  → KEY=2 <0,1,0>、KEY=6 <0,1,1>
 *   TU(bf16/int32)  → KEY=3 <1,1,0>、KEY=7 <1,1,1>
 *
 * golden 舍入口径（与既有 6 用例 bit 级一致，CPU 仿真实测校准）：
 *   - FP32→FP16/BF16 舍入：half/bfloat16_t 宿主构造（RNE）≡ CPU 仿真 CAST_RINT
 *     （simt_stub HandleRound / kernel_bf16 IsRoundOne 同为 round-half-to-even）；
 *   - softmax 重建链 golden：exp/除法以 double 中间态单次舍入回 FP32
 *     （kernel_entry_full_memsave_wave_golden 既有实证口径）；
 *   - GEMM：FP32 语义累加（K 维升序）、输出单次舍入到 input dtype。
 */

#ifndef FLCEG_UT_TPL_COMMON_H
#define FLCEG_UT_TPL_COMMON_H

#include <cstring>
#include <cmath>
#include <vector>
#include "tikicpulib.h"
#include "gtest/gtest.h"
#include "flceg_tiling_def.h"
#include "flceg_stage_vector.h"

#ifndef DTYPE_INPUT
#error "flceg_ut_tpl_common.h requires per-bin macro DTYPE_INPUT (half / bfloat16_t) defined by the UT CMake target"
#endif
#ifndef DTYPE_MASKED_TARGET
#error "flceg_ut_tpl_common.h requires per-bin macro DTYPE_MASKED_TARGET (int64_t / int32_t) defined by the UT CMake target"
#endif

namespace flceg_ut {

// ⚠️ ODR/弱符号纪律：本头所有实体置于匿名命名空间（内部链接）——per-bin 宏使各 TU 的
// 定义互不相同（TIn/TIdx 不同），若为外部链接模板/函数，链接器会按弱符号把 4 个 TU 的
// 实例合并为一份（实测：首个 TU 的 fp16 版本被复用到 bf16 TU → golden 位型错 + idx 缓冲
// 尺寸错 → SIGSEGV）。匿名命名空间保证每 TU 私有实体，调用点无需显式模板实参。
namespace {

// 本 TU 的 per-bin dtype（与设备构建链 asc_opc 下发宏一致；kernel 模板体消费同一宏，
// 故 golden 的 TIn/TIdx 直接取自此处，无需调用方显式指定模板实参）
using FlcegBinInT = DTYPE_INPUT;
using FlcegBinIdxT = DTYPE_MASKED_TARGET;

// ── dtype 位级 traits：fp16（half 构造）/ bf16（bfloat16_t 构造），均 RNE ──
inline uint16_t Fp32ToFp16Bits(float v)
{
    half h(v);
    uint16_t bits;
    (void)memcpy(&bits, &h, sizeof(bits));
    return bits;
}

inline float Fp16BitsToFp32(uint16_t bits)
{
    half h;
    uint16_t b = bits;
    (void)memcpy(&h, &b, sizeof(h));
    return static_cast<float>(h);
}

inline uint16_t Fp32ToBf16Bits(float v)
{
    bfloat16_t bf(v);
    uint16_t bits;
    (void)memcpy(&bits, &bf, sizeof(bits));
    return bits;
}

inline float Bf16BitsToFp32(uint16_t bits)
{
    bfloat16_t bf;
    uint16_t b = bits;
    (void)memcpy(&bf, &b, sizeof(bf));
    return static_cast<float>(bf);
}

template <typename TIn>
struct FlcegBits;

template <>
struct FlcegBits<half> {
    static uint16_t ToBits(float v)
    {
        return Fp32ToFp16Bits(v);
    }
    static float ToFloat(uint16_t b)
    {
        return Fp16BitsToFp32(b);
    }
    static const char *Name()
    {
        return "fp16";
    }
};

template <>
struct FlcegBits<bfloat16_t> {
    static uint16_t ToBits(float v)
    {
        return Fp32ToBf16Bits(v);
    }
    static float ToFloat(uint16_t b)
    {
        return Bf16BitsToFp32(b);
    }
    static const char *Name()
    {
        return "bf16";
    }
};

// ── tiling 填充（与 arch35 host tiling 公式逐字段一致；CPU 仿真小 shape 单核网格）──

// 高性能模式基础字段（vector 编排 + 维度 + blockDim=1 单核仿真）
inline void FillVectorTiling(FusedLinearCrossEntropyLossGradTilingData &t, uint32_t bt, uint32_t v, uint32_t h)
{
    t = FusedLinearCrossEntropyLossGradTilingData{};
    t.bt = bt;
    t.v = v;
    t.h = h;
    t.maskIsBitmap = 1;  // TOPK-6：既有全链用例均为 uint8 位图语义
    t.blockDim = 1;
    t.vecBtTile = 16;
    uint32_t cb = v < 1024 ? ((v + 15) / 16 * 16) : 1024;  // 镜像 host VEC_V_TILE_MAX=1024（迭代三定稿）
    if (cb == 0) {
        cb = 16;
    }
    t.vecVTile = cb;
    t.vecRowCnt = (bt + 15) / 16;
    t.vecRowTail = bt - (t.vecRowCnt - 1) * 16;
    t.vecColCnt = (v + cb - 1) / cb;
    t.vecColTail = v - (t.vecColCnt - 1) * cb;
    t.vecTileCnt = t.vecRowCnt * t.vecColCnt;
    t.wsUSize = (bt == 0) ? 0 : (((int64_t)bt * v * 2 + 31) / 32 * 32);
}

// 单核 GEMM tiling（CPU 仿真全链用例；多核网格由 host 侧 MatmulApiTiling UT 覆盖，
// 此处仅需给 Matmul::Init 一个自洽的单核 tile 配置）
inline void FillSingleCoreCubeTiling(FlcegTCubeTiling &ct, int32_t m, int32_t n, int32_t k)
{
    ct.usedCoreNum = 1;
    ct.M = m;
    ct.N = n;
    ct.Ka = k;
    ct.Kb = k;
    ct.singleCoreM = m;
    ct.singleCoreN = n;
    ct.singleCoreK = k;
    ct.baseM = 16;
    ct.baseN = 16;
    ct.baseK = 64;
    ct.depthA1 = 1;
    ct.depthB1 = 1;
    ct.stepM = 1;
    ct.stepN = 1;
    ct.stepKa = 1;
    ct.stepKb = 1;
    ct.dbL0A = 1;
    ct.dbL0B = 1;
    ct.dbL0C = 1;
}

// 双反向 GEMM 单核网格 + 尾块（dgrad M=BT/N=H/K=V；wgrad M=V/N=H/K=BT）
inline void FillDualGemmTiling(FusedLinearCrossEntropyLossGradTilingData &t, uint32_t bt, uint32_t v, uint32_t h)
{
    FillSingleCoreCubeTiling(t.dgradT, (int32_t)bt, (int32_t)h, (int32_t)v);
    FillSingleCoreCubeTiling(t.wgradT, (int32_t)v, (int32_t)h, (int32_t)bt);
    t.dgradMIdxCnt = 1;
    t.dgradNIdxCnt = 1;
    t.wgradMIdxCnt = 1;
    t.wgradNIdxCnt = 1;
    t.dgradBlockCnt = 1;
    t.wgradBlockCnt = 1;
    t.dgradTailM = (int32_t)bt;
    t.dgradTailN = (int32_t)h;
    t.wgradTailM = (int32_t)v;
    t.wgradTailN = (int32_t)h;
}

// 省显存编排字段（host tiling 公式：R/stripe/wave + fwd 单核网格 + logits 双缓冲）
inline void FillMemSaveTiling(FusedLinearCrossEntropyLossGradTilingData &t, uint32_t bt, uint32_t v, uint32_t h, uint32_t r)
{
    t.stripeRows = r;
    t.stripeCnt = (bt + r - 1) / r;
    t.stripeTailRows = bt - (t.stripeCnt - 1) * r;
    t.waveCnt = (t.stripeCnt + 1) / 2;
    FillSingleCoreCubeTiling(t.fwdT, (int32_t)r, (int32_t)v, (int32_t)h);
    t.fwdMIdxCnt = 1;
    t.fwdNIdxCnt = 1;
}

// ── 全链 golden runner（高性能模式：P 直通 → U 物化 → KFC 双反向 GEMM）──
// KernFn = &fused_linear_cross_entropy_loss_grad<tIdx, tIn, 0>；TIn/TIdx 取本 TU per-bin 宏。
template <typename KernFn>
void RunHighPerfFullChain(KernFn kernFunc, uint32_t bt, uint32_t v, uint32_t h, const char *tag)
{
    using TIn = FlcegBinInT;
    using TIdx = FlcegBinIdxT;
    using Bits = FlcegBits<TIn>;
    FusedLinearCrossEntropyLossGradTilingData tiling;
    FillVectorTiling(tiling, bt, v, h);
    FillDualGemmTiling(tiling, bt, v, h);

    // host 侧输入与 golden 参考（数值生成器与迭代一主线全链用例同族）
    std::vector<float> soft((size_t)bt * v);
    std::vector<float> gradF(bt);
    std::vector<uint16_t> inF((size_t)bt * h);
    std::vector<uint16_t> wF((size_t)v * h);
    std::vector<TIdx> idx(bt);
    std::vector<uint8_t> mask((bt + 7) / 8, 0);  // 全 0：范围内 one-hot 减 1
    for (size_t k = 0; k < soft.size(); k++) {
        soft[k] = 0.01f * (float)((k * 37) % 89) / 89.0f;
    }
    for (uint32_t i = 0; i < bt; i++) {
        gradF[i] = 0.5f + 0.25f * (float)i;
    }
    for (size_t k = 0; k < inF.size(); k++) {
        inF[k] = Bits::ToBits(0.5f + 0.01f * (float)(k % 23));
    }
    for (size_t k = 0; k < wF.size(); k++) {
        wF[k] = Bits::ToBits(0.25f + 0.005f * (float)(k % 31));
    }
    for (uint32_t i = 0; i < bt; i++) {
        idx[i] = (TIdx)((i * 17) % v);
    }

    const size_t softBytes = soft.size() * 4;
    const size_t inBytes = inF.size() * 2;
    const size_t wBytes = wF.size() * 2;
    const size_t igradBytes = (size_t)bt * h * 2;
    const size_t wgradBytes = (size_t)v * h * 2;

    uint8_t *grad = (uint8_t *)AscendC::GmAlloc(bt * 4);
    uint8_t *in = (uint8_t *)AscendC::GmAlloc(inBytes);
    uint8_t *weight = (uint8_t *)AscendC::GmAlloc(wBytes);
    uint8_t *mk = (uint8_t *)AscendC::GmAlloc(32);
    uint8_t *idxGm = (uint8_t *)AscendC::GmAlloc(bt * sizeof(TIdx));
    uint8_t *softGm = (uint8_t *)AscendC::GmAlloc(softBytes);
    uint8_t *inputGradOut = (uint8_t *)AscendC::GmAlloc(igradBytes);
    uint8_t *weightGradOut = (uint8_t *)AscendC::GmAlloc(wgradBytes);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(16 * 1024 * 1024 + (size_t)tiling.wsUSize + 4096);
    uint8_t *tilingGm = (uint8_t *)AscendC::GmAlloc(sizeof(FusedLinearCrossEntropyLossGradTilingData));
    ASSERT_NE(inputGradOut, nullptr);
    ASSERT_NE(weightGradOut, nullptr);
    ASSERT_NE(workspace, nullptr);
    memcpy(grad, gradF.data(), bt * 4);
    memcpy(in, inF.data(), inBytes);
    memcpy(weight, wF.data(), wBytes);
    memcpy(mk, mask.data(), mask.size());
    memcpy(idxGm, idx.data(), bt * sizeof(TIdx));
    memcpy(softGm, soft.data(), softBytes);
    memset(inputGradOut, 0x11, igradBytes);
    memset(weightGradOut, 0x22, wgradBytes);
    memcpy(tilingGm, &tiling, sizeof(FusedLinearCrossEntropyLossGradTilingData));

    {
        AscendC::SetKernelMode(KernelMode::MIX_MODE);
        ICPU_RUN_KF(kernFunc, 1, grad, in, weight, mk, idxGm, nullptr, nullptr, softGm,
                    inputGradOut, weightGradOut, workspace, tilingGm);
    }

    // golden：U（TIn 物化，先减后乘——乘序修订 iter-fix-onemul-order：减项随行乘 grad）
    //        → dgrad = U·weight、wgrad = U^T·input（FP32 累加、单次舍入）
    std::vector<uint16_t> uExp((size_t)bt * v);
    for (uint32_t i = 0; i < bt; i++) {
        const uint32_t ci = (uint32_t)idx[i];
        for (uint32_t j = 0; j < v; j++) {
            float u = soft[(size_t)i * v + j];
            if (j == ci) {
                u -= 1.0f;  // mask 全 0：范围内 one-hot 先减 1
            }
            u *= gradF[i];  // 后行乘 grad
            uExp[(size_t)i * v + j] = Bits::ToBits(u);
        }
    }

    // U workspace 内容（U 物化数据流锚点：GM workspace U 与 golden 逐元素位级一致）
    const uint16_t *uWsBits = reinterpret_cast<const uint16_t *>(workspace);
    for (size_t k = 0; k < (size_t)bt * v; k++) {
        ASSERT_EQ(uWsBits[k], uExp[k]) << tag << ": U[" << (k / v) << "][" << (k % v) << "] mismatch";
    }

    // dgrad：inputGrad[i][hh] = Σ_j U[i][j]·weight[j][hh]
    const uint16_t *igBits = reinterpret_cast<const uint16_t *>(inputGradOut);
    for (uint32_t i = 0; i < bt; i++) {
        for (uint32_t hh = 0; hh < h; hh++) {
            float acc = 0.0f;
            for (uint32_t j = 0; j < v; j++) {
                acc += Bits::ToFloat(uExp[(size_t)i * v + j]) * Bits::ToFloat(wF[(size_t)j * h + hh]);
            }
            const uint16_t expect = Bits::ToBits(acc);
            ASSERT_EQ(igBits[(size_t)i * h + hh], expect) << tag << ": inputGradOut[" << i << "]["
                                                          << hh << "] expect " << Bits::ToFloat(expect)
                                                          << " got " << Bits::ToFloat(igBits[(size_t)i * h + hh]);
        }
    }

    // wgrad：weightGrad[j][hh] = Σ_i U^T[j][i]·input[i][hh]（isTransposeA 直表转置）
    const uint16_t *wgBits = reinterpret_cast<const uint16_t *>(weightGradOut);
    for (uint32_t j = 0; j < v; j++) {
        for (uint32_t hh = 0; hh < h; hh++) {
            float acc = 0.0f;
            for (uint32_t i = 0; i < bt; i++) {
                acc += Bits::ToFloat(uExp[(size_t)i * v + j]) * Bits::ToFloat(inF[(size_t)i * h + hh]);
            }
            const uint16_t expect = Bits::ToBits(acc);
            ASSERT_EQ(wgBits[(size_t)j * h + hh], expect) << tag << ": weightGradOut[" << j << "]["
                                                          << hh << "] expect " << Bits::ToFloat(expect)
                                                          << " got " << Bits::ToFloat(wgBits[(size_t)j * h + hh]);
        }
    }

    AscendC::GmFree(grad);
    AscendC::GmFree(in);
    AscendC::GmFree(weight);
    AscendC::GmFree(mk);
    AscendC::GmFree(idxGm);
    AscendC::GmFree(softGm);
    AscendC::GmFree(inputGradOut);
    AscendC::GmFree(weightGradOut);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingGm);
}

// ── 全链 golden runner（省显存模式：fwdGemm 分块 → 重建链 → U → 双 GEMM）──
// KernFn = &fused_linear_cross_entropy_loss_grad<tIdx, tIn, 1>；lmax/lsum 按给定值口径（AP-004）
// 从 FP32 语义 logits 派生（上游 all-reduce 结果模拟）。
template <typename KernFn>
void RunMemSaveFullChain(KernFn kernFunc, uint32_t bt, uint32_t v, uint32_t h, uint32_t r, const char *tag)
{
    using TIn = FlcegBinInT;
    using TIdx = FlcegBinIdxT;
    using Bits = FlcegBits<TIn>;
    FusedLinearCrossEntropyLossGradTilingData tiling;
    FillVectorTiling(tiling, bt, v, h);
    FillMemSaveTiling(tiling, bt, v, h, r);
    FillDualGemmTiling(tiling, bt, v, h);

    // host 侧输入（GEMM 面 TIn 位）与位图（行 3/7 越界不减；其余范围内 one-hot 减 1）
    std::vector<float> gradF(bt);
    std::vector<uint16_t> inF((size_t)bt * h);
    std::vector<uint16_t> wF((size_t)v * h);
    std::vector<TIdx> idx(bt);
    std::vector<uint8_t> mask((bt + 7) / 8, 0);
    if (bt > 3) {
        mask[0] = (uint8_t)(1u << 3);  // bit3 → 行 3
    }
    if (bt > 7) {
        mask[0] |= 0x80u;              // bit7 → 行 7
    }
    for (uint32_t i = 0; i < bt; i++) {
        gradF[i] = 0.5f + 0.25f * (float)((i * 13) % 7);
    }
    for (size_t k = 0; k < inF.size(); k++) {
        inF[k] = Bits::ToBits(-0.5f + 0.01f * (float)(k % 29));
    }
    for (size_t k = 0; k < wF.size(); k++) {
        wF[k] = Bits::ToBits(-0.4f + 0.01f * (float)(k % 31));
    }
    for (uint32_t i = 0; i < bt; i++) {
        idx[i] = (TIdx)((i * 19) % v);
    }

    // logits（FP32 语义：TIn 位积和）→ lmax/lsum（给定值模拟，AP-004 口径）
    std::vector<float> logits((size_t)bt * v);
    std::vector<float> lmaxF(bt);
    std::vector<float> lsumF(bt);
    for (uint32_t i = 0; i < bt; i++) {
        float rowMax = -3.4e38f;
        for (uint32_t j = 0; j < v; j++) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < h; k++) {
                acc += Bits::ToFloat(inF[(size_t)i * h + k]) * Bits::ToFloat(wF[(size_t)j * h + k]);
            }
            logits[(size_t)i * v + j] = acc;
            if (acc > rowMax) {
                rowMax = acc;
            }
        }
        double se = 0.0;
        for (uint32_t j = 0; j < v; j++) {
            se += std::exp((double)logits[(size_t)i * v + j] - (double)rowMax);
        }
        lmaxF[i] = rowMax;
        lsumF[i] = (float)se;
    }

    const size_t inBytes = inF.size() * 2;
    const size_t wBytes = wF.size() * 2;
    const size_t igradBytes = (size_t)bt * h * 2;
    const size_t wgradBytes = (size_t)v * h * 2;
    // logits 双缓冲槽尺寸（镜像 host 公式：2×R×V×4B 对齐 32B；tiling 数据字段已随 GEN-1.3 清理）
    const size_t wsLogitsBytes = (size_t)(((int64_t)2 * r * v * 4 + 31) / 32 * 32);
    const size_t wsBytes = 16 * 1024 * 1024 + (size_t)tiling.wsUSize + wsLogitsBytes + 4096;

    uint8_t *grad = (uint8_t *)AscendC::GmAlloc(bt * 4);
    uint8_t *in = (uint8_t *)AscendC::GmAlloc(inBytes);
    uint8_t *weight = (uint8_t *)AscendC::GmAlloc(wBytes);
    uint8_t *mk = (uint8_t *)AscendC::GmAlloc(32);
    uint8_t *idxGm = (uint8_t *)AscendC::GmAlloc(bt * sizeof(TIdx));
    uint8_t *lmaxGm = (uint8_t *)AscendC::GmAlloc(bt * 4);
    uint8_t *lsumGm = (uint8_t *)AscendC::GmAlloc(bt * 4);
    uint8_t *inputGradOut = (uint8_t *)AscendC::GmAlloc(igradBytes);
    uint8_t *weightGradOut = (uint8_t *)AscendC::GmAlloc(wgradBytes);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(wsBytes);
    uint8_t *tilingGm = (uint8_t *)AscendC::GmAlloc(sizeof(FusedLinearCrossEntropyLossGradTilingData));
    ASSERT_NE(workspace, nullptr);
    memcpy(grad, gradF.data(), bt * 4);
    memcpy(in, inF.data(), inBytes);
    memcpy(weight, wF.data(), wBytes);
    memcpy(mk, mask.data(), mask.size());
    memcpy(idxGm, idx.data(), bt * sizeof(TIdx));
    memcpy(lmaxGm, lmaxF.data(), bt * 4);
    memcpy(lsumGm, lsumF.data(), bt * 4);
    memset(inputGradOut, 0x11, igradBytes);
    memset(weightGradOut, 0x22, wgradBytes);
    memcpy(tilingGm, &tiling, sizeof(FusedLinearCrossEntropyLossGradTilingData));

    {
        // memSave 入口：softmax=nullptr、lmax/lsum 非空（op_api 组合契约）
        AscendC::SetKernelMode(KernelMode::MIX_MODE);
        ICPU_RUN_KF(kernFunc, 1, grad, in, weight, mk, idxGm, lmaxGm, lsumGm, nullptr,
                    inputGradOut, weightGradOut, workspace, tilingGm);
    }

    // golden：P=exp(l−mx)/sm（double 中间态单次舍入）→ U=(P−onehot)·g（先减后乘，
    //        乘序修订 iter-fix-onemul-order；TIn 物化）→ 双 GEMM
    std::vector<uint16_t> uExp((size_t)bt * v);
    for (uint32_t i = 0; i < bt; i++) {
        const uint32_t ci = (uint32_t)idx[i];
        const bool outOfRange = ((mask[i >> 3] >> (i & 7)) & 1) != 0;
        for (uint32_t j = 0; j < v; j++) {
            float p = (float)(std::exp((double)logits[(size_t)i * v + j] - (double)lmaxF[i]) / (double)lsumF[i]);
            float u = p;
            if (j == ci && !outOfRange) {
                u -= 1.0f;  // one-hot 先减
            }
            u *= gradF[i];  // 后行乘 grad
            uExp[(size_t)i * v + j] = Bits::ToBits(u);
        }
    }

    // U workspace 内容（省显存重建链数据流锚点）
    const uint16_t *uWsBits = reinterpret_cast<const uint16_t *>(workspace);
    for (size_t k = 0; k < (size_t)bt * v; k++) {
        ASSERT_EQ(uWsBits[k], uExp[k]) << tag << ": U[" << (k / v) << "][" << (k % v) << "] mismatch";
    }

    const uint16_t *igBits = reinterpret_cast<const uint16_t *>(inputGradOut);
    for (uint32_t i = 0; i < bt; i++) {
        for (uint32_t hh = 0; hh < h; hh++) {
            float acc = 0.0f;
            for (uint32_t j = 0; j < v; j++) {
                acc += Bits::ToFloat(uExp[(size_t)i * v + j]) * Bits::ToFloat(wF[(size_t)j * h + hh]);
            }
            const uint16_t expect = Bits::ToBits(acc);
            ASSERT_EQ(igBits[(size_t)i * h + hh], expect) << tag << ": memSave inputGradOut[" << i << "]["
                                                          << hh << "]";
        }
    }
    const uint16_t *wgBits = reinterpret_cast<const uint16_t *>(weightGradOut);
    for (uint32_t j = 0; j < v; j++) {
        for (uint32_t hh = 0; hh < h; hh++) {
            float acc = 0.0f;
            for (uint32_t i = 0; i < bt; i++) {
                acc += Bits::ToFloat(uExp[(size_t)i * v + j]) * Bits::ToFloat(inF[(size_t)i * h + hh]);
            }
            const uint16_t expect = Bits::ToBits(acc);
            ASSERT_EQ(wgBits[(size_t)j * h + hh], expect) << tag << ": memSave weightGradOut[" << j << "]["
                                                          << hh << "]";
        }
    }

    AscendC::GmFree(grad);
    AscendC::GmFree(in);
    AscendC::GmFree(weight);
    AscendC::GmFree(mk);
    AscendC::GmFree(idxGm);
    AscendC::GmFree(lmaxGm);
    AscendC::GmFree(lsumGm);
    AscendC::GmFree(inputGradOut);
    AscendC::GmFree(weightGradOut);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingGm);
}

}  // namespace（匿名：per-TU 内部链接）

}  // namespace flceg_ut

#endif  // FLCEG_UT_TPL_COMMON_H
