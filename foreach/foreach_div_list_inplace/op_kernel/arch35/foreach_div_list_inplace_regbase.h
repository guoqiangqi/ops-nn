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
 * \file foreach_div_list_inplace_regbase.h
 * \brief
 */
#ifndef FOREACH_DIV_LIST_INPLACE_REGBASE_H
#define FOREACH_DIV_LIST_INPLACE_REGBASE_H

#include "../../foreach_utils/arch35/foreach_regbase_binary.h"

namespace ForeachDivListInplace {
using namespace AscendC;
// Div 缺省用 DEFAULT_DIV_CONFIG = {DivAlgo::INTRINSIC}，在 dav-3510 上是 1 ULP 保真舍入
// （实测 8.3% 的元素偏 1 ULP）；竞品 fp32 除法是 0 ULP 正确舍入，cross_check 的 rmse
// 比值因此在大量级输出上被抬高。显式选 0 ULP 档与竞品对齐。
//
// 取 FTZ_TRUE 而非仓内他处常见的 FTZ_FALSE：FTZ_FALSE 的非规格数完整处理代价极大——
// 同条件 --run 12 实测 218.7us -> 2028.1us（9.3x），而正常数域上 FTZ_TRUE 与竞品逐位一致。
//
// ⚠️ 但 FTZ_TRUE 会把 fp32 **非规格数操作数**冲零（正常/非规格 -> x/0 = ±inf）。
// 用例的 x2 可能声明为 float32 全值域（如 ±3.4028235e38），TTK 对该区间走 log-uniform
// 采样，会产生 |x2| < 1.17549435e-38 的非规格除数；此时真商往往仍是 float32 可表示的
// 有限值（如 2.5e38），却被算成 ±inf，cross_check 判 "NaN/Inf mismatch"
// （issue: ForeachDivListInplace_L1_182/193）。
//
// 修法：除法前对「任一操作数为非规格数」的元素做**同因子 2^24 缩放**：
//   (a*2^24)/(b*2^24) == a/b
// 2 的幂缩放无舍入，且非规格操作数被抬进正规数范围（最小非规格数 1.4e-45 * 2^24 = 2.35e-38
// > FLT_MIN），不再触发输入 FTZ（同仓 foreach_binary_op_simt.h 的既有范式）。
// 正常数域元素不做任何改动，Div 仍是 0 ULP 档。
//
// 残余：商本身是非规格数时仍会被 FTZ 冲零（|商| < 1.17549435e-38，低于 cross_check
// small_value_atol = 2^-30，判定无影响）；若要严格 IEEE 语义需换 FTZ_FALSE。
static constexpr DivConfig DIV_PRECISE = {DivAlgo::PRECISION_0ULP_FTZ_TRUE};
// 非规格数上界（FLT_MIN）与 2^24 缩放因子（一次缩放即可覆盖全部 fp32 非规格数）
static constexpr float SUB_DIV_BOUND = 1.17549435e-38f;
static constexpr float SUB_DIV_SCALE = 16777216.0f;
// In-place foreach div-list: y(=x1) = x1 * x2. Reuses the shared ForeachRegbaseBinary base
// (two input tensor lists); the apt entry feeds x1 as both the first input and the output.
template <typename T, typename Tiling>
class ForeachDivListInplaceRegbase : public ForeachRegbaseBinary<T, Tiling, ForeachDivListInplaceRegbase<T, Tiling>> {
public:
    using Base = ForeachRegbaseBinary<T, Tiling, ForeachDivListInplaceRegbase<T, Tiling>>;
    using Base::Process;
    __aicore__ inline ForeachDivListInplaceRegbase() : Base(*this){};
    __aicore__ inline void Init(GM_ADDR tensor1, GM_ADDR tensor2, GM_ADDR outputs, GM_ADDR workspace,
                                const Tiling* tilingData, TPipe* tPipe)
    {
        Base::Init(tensor1, tensor2, outputs, workspace, tilingData, tPipe);
        if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
            tPipe->InitBuffer(castBuf1_, tilingData->inputsTensorUbSize * sizeof(float));
            tPipe->InitBuffer(castBuf2_, tilingData->inputsTensorUbSize * sizeof(float));
            cast1_ = castBuf1_.template Get<float>();
            cast2_ = castBuf2_.template Get<float>();
        } else if constexpr (IsSameType<T, float>::value) {
            InitSubnormalMaskStorage();
        }
    }

    // dav-3510 vdiv does not support half/bfloat16, so those compute in float.
    __aicore__ inline void Compute(LocalTensor<T> in1Local, LocalTensor<T> in2Local, LocalTensor<T> outLocal,
                                   int64_t dataCount)
    {
        if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
            Cast(cast1_, in1Local, RoundMode::CAST_NONE, dataCount);
            Cast(cast2_, in2Local, RoundMode::CAST_NONE, dataCount);
            Div<float, DIV_PRECISE>(cast1_, cast1_, cast2_, dataCount);
            Cast(outLocal, cast1_, RoundMode::CAST_RINT, dataCount);
        } else if constexpr (IsSameType<T, float>::value) {
            if (maskBytes_ > 0 && dataCount > 0) {
                ScaleSubnormalOperands(in1Local, in2Local, outLocal, dataCount);
                // 缩放后的 a 在 outLocal、缩放后的 b 在 in1Local（in2Local 已不再使用）
                Div<T, DIV_PRECISE>(outLocal, outLocal, in1Local, dataCount);
            } else {
                Div<T, DIV_PRECISE>(outLocal, in1Local, in2Local, dataCount);
            }
        } else {
            Div<T, DIV_PRECISE>(outLocal, in1Local, in2Local, dataCount);
        }
    }

private:
    // UB 已被三个双缓冲队列按 6*sizeof(float) 切满（见 tiling SetInputsTensorUbSize），不额外申请 TBuf：
    // 把 out 队列缓冲的尾部（本 chunk 用不到的部分）借给三块 32B 对齐的掩码，并把每块处理量降到 ~7/8。
    __aicore__ inline void InitSubnormalMaskStorage()
    {
        constexpr int64_t kMaskAlign = 32; // 掩码 LocalTensor 需 32B 对齐
        constexpr int64_t kFloatBytes = static_cast<int64_t>(sizeof(float));
        constexpr int64_t kCountAlign = 64; // 64 个 float = 256B，保证掩码基址 32B 对齐
        int64_t ubCount = static_cast<int64_t>(this->inputsTensorUbSize_);
        if (ubCount <= 0) {
            return;
        }
        int64_t maskBytes = ((ubCount + 7) / 8 + kMaskAlign - 1) / kMaskAlign * kMaskAlign;
        int64_t reserve = (3 * maskBytes + kFloatBytes - 1) / kFloatBytes + 8;
        int64_t usable = (ubCount - reserve) / kCountAlign * kCountAlign;
        if (usable > 0 && usable < ubCount) {
            this->maxDataCount_ = static_cast<uint32_t>(usable);
            maskBytes_ = maskBytes;
            maskOffset_ = static_cast<int64_t>(this->maxDataCount_) * kFloatBytes; // 掩码区字节偏移
        }
        // 余量不足时保持 maskBytes_=0，Compute 退回原始除法（至少不会越界）
    }

    // 除法前把「a 或 b 为非规格数」的元素同乘 2^24：商不变，非规格操作数进入正规数域，
    // 避免 PRECISION_0ULP_FTZ_TRUE 的输入 FTZ 把除数当 0 而输出 ±inf。
    // 出口约定：outLocal = 缩放后的 a，in1Local = 缩放后的 b（in2Local 保持原值）。
    __aicore__ inline void ScaleSubnormalOperands(LocalTensor<T> in1Local, LocalTensor<T> in2Local,
                                                  LocalTensor<T> outLocal, int64_t dataCount)
    {
        const int32_t count = static_cast<int32_t>(dataCount);
        LocalTensor<uint8_t> maskBuf = outLocal.template ReinterpretCast<uint8_t>();
        LocalTensor<uint8_t> maskA = maskBuf[maskOffset_];
        LocalTensor<uint8_t> maskB = maskBuf[maskOffset_ + maskBytes_];
        LocalTensor<uint8_t> maskC = maskBuf[maskOffset_ + 2 * maskBytes_];

        // maskA = |a| < FLT_MIN，maskB = |b| < FLT_MIN（NaN/Inf 比较为假，不会被缩放）
        Abs(outLocal, in1Local, count);
        PipeBarrier<PIPE_V>();
        Compares(maskA, outLocal, SUB_DIV_BOUND, CMPMODE::LT, count);
        PipeBarrier<PIPE_V>();
        Abs(outLocal, in2Local, count);
        PipeBarrier<PIPE_V>();
        Compares(maskB, outLocal, SUB_DIV_BOUND, CMPMODE::LT, count);
        PipeBarrier<PIPE_V>();
        // 掩码按位打包，按字节做按位或；尾部多余位不影响 Select（只消费前 count 位）
        Or(maskC, maskA, maskB, (count + 7) / 8);
        PipeBarrier<PIPE_V>();

        // out = maskC ? a*2^24 : a
        Muls(outLocal, in1Local, SUB_DIV_SCALE, count);
        PipeBarrier<PIPE_V>();
        Select(outLocal, maskC, outLocal, in1Local, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        PipeBarrier<PIPE_V>();
        // in1 = maskC ? b*2^24 : b（此时 in1 中的 a 已保存到 outLocal）
        Muls(in1Local, in2Local, SUB_DIV_SCALE, count);
        PipeBarrier<PIPE_V>();
        Select(in1Local, maskC, in1Local, in2Local, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        PipeBarrier<PIPE_V>();
    }

    TBuf<TPosition::VECCALC> castBuf1_;
    TBuf<TPosition::VECCALC> castBuf2_;
    LocalTensor<float> cast1_;
    LocalTensor<float> cast2_;
    int64_t maskBytes_ = 0;  // 单块掩码字节数（32B 对齐）；0 = 未启用预缩放
    int64_t maskOffset_ = 0; // 掩码区在 out 缓冲中的字节偏移
};
} // namespace ForeachDivListInplace

#endif // FOREACH_DIV_LIST_INPLACE_REGBASE_H
