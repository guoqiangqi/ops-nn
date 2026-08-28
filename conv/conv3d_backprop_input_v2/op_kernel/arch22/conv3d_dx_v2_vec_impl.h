/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS PROGRAM IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file conv3d_dx_v2_vec_impl.h
 * \brief Multi-core scalar vector implementation of Conv3DBackpropInput.
 *        Reads gradOutput directly from GM (no workspace expand) — eliminates
 *        all workspace/expand/sync complexity. UB staging (MTE bulk load +
 *        vector accumulation) is a known future optimization.
 */
#ifndef CONV3D_DX_V2_VEC_IMPL_H
#define CONV3D_DX_V2_VEC_IMPL_H

#include "kernel_operator.h"
#include "conv3d_backprop_input_v2_tiling_data.h"
#include <type_traits>

using namespace AscendC;

template <typename T>
__aicore__ inline float VecToFloat(T value)
{
    if constexpr (std::is_same<T, bfloat16_t>::value) {
        return AscendC::ToFloat(value);
    } else {
        return static_cast<float>(value);
    }
}

template <typename T>
__aicore__ inline T VecFromFloat(float value)
{
    if constexpr (std::is_same<T, bfloat16_t>::value) {
        return AscendC::Cast(value);
    } else {
        return static_cast<T>(value);
    }
}

template <typename T>
class KernelConv3dBackpropInputVecImpl {
public:
    __aicore__ inline KernelConv3dBackpropInputVecImpl() {}

    __aicore__ inline void Init(GM_ADDR gradOutput, GM_ADDR weight, GM_ADDR gradInput,
                                GM_ADDR workspace, const Conv3DBackpropInputV2TilingData* tilingData)
    {
        const auto& dx = tilingData->conv3DDxTiling;
        batch = dx.batch;
        gradOutC = dx.cout;
        gradOutD = dx.dout;
        gradOutH = dx.ho;
        gradOutW = dx.wo;
        gradInC = dx.cin;
        gradInD = dx.di;
        gradInH = dx.hi;
        gradInW = dx.wi;
        kernelD = dx.dk;
        kernelH = dx.hk;
        kernelW = dx.wk;
        // groups>1 时 weight 为 [Cout, Cin/groups, kD,kH,kW] 分组布局，需按组定位
        groups = dx.group == 0 ? 1 : dx.group;
        cinPerGroup = gradInC / groups;
        coutPerGroup = gradOutC / groups;

        strideD = dx.strideD; strideH = dx.strideH; strideW = dx.strideW;
        dilationD = dx.dilationD; dilationH = dx.dilationH; dilationW = dx.dilationW;
        padFront = dx.padFront;
        padHDx = dx.padHDx; padUDx = dx.padUDx; padLDx = dx.padLDx;
        dilatedHk = dx.dilatedHk; dilatedWk = dx.dilatedWk;
        alignedDilatedW = dx.alignedDilatedW;
        dataPerBlock = dx.dataPerBlock == 0 ? static_cast<uint32_t>(32 / sizeof(T)) : dx.dataPerBlock;
        alignedWi = ((gradInW + dataPerBlock - 1) / dataPerBlock) * dataPerBlock;
        // strideW>1 时相位分解的类缓冲长度：类元素 wi = p + k*strideW，类长 ≈ gradInW/strideW
        const uint32_t sW = strideW > 1 ? static_cast<uint32_t>(strideW) : 1;
        classAlignedWi = (((gradInW + sW - 1) / sW + dataPerBlock - 1) / dataPerBlock) * dataPerBlock;
        vecScalarOnly = dx.vecScalarOnly;
        useScalarAcc = dx.useScalarAcc;

        blockDim = static_cast<uint32_t>(tilingData->params.coreNum);

        uint64_t totalGradOut = static_cast<uint64_t>(batch) * gradOutC * gradOutD * gradOutH * gradOutW;
        uint64_t totalWeight = static_cast<uint64_t>(gradOutC) * cinPerGroup * kernelD * kernelH * kernelW;
        uint64_t totalGradIn = static_cast<uint64_t>(batch) * gradInC * gradInD * gradInH * gradInW;

        gradOutputGm.SetGlobalBuffer((__gm__ T*)gradOutput, totalGradOut);
        weightGm.SetGlobalBuffer((__gm__ T*)weight, totalWeight);
        gradInputGm.SetGlobalBuffer((__gm__ T*)gradInput, totalGradIn);

        pipe.InitBuffer(tmpBufWeightDilated, dilatedHk * alignedDilatedW * sizeof(T));
        // BF16/FP16 共用：W 维向量化快路径（DataCopyPad + FP32 rowAcc）+ 标量 FP32 累加兜底。
        // 缓冲分配与 tiling UB 预算按同一套路径口径核算：
        //   vecScalarOnly=1 && useScalarAcc=1 → ComputeRowScalarAcc（rowAcc+outH，alignedWi*8B）
        //   vecScalarOnly=1 && useScalarAcc=0 → 纯标量 ComputeRow（仅 weightDilated）
        //   strideW>1 相位分解（BF16）       → 类缓冲（classAlignedWi*12B）
        //   strideW==1 向量快路径            → 全行缓冲（alignedWi*12B）
        //   其余（标量 FP32 累加兜底）        → rowAcc+outH（alignedWi*8B）
        if constexpr (std::is_same<T, bfloat16_t>::value) {
            if (vecScalarOnly) {
                if (useScalarAcc) {
                    // 向量缓冲放不下但 rowAcc+outH 可容纳：降级 FP32 累加标量兜底，精度口径不变
                    pipe.InitBuffer(tmpBufRowAcc, alignedWi * sizeof(float));
                    pipe.InitBuffer(tmpBufOutH, alignedWi * sizeof(T));
                }
                // useScalarAcc=0：极端大 wi，仅保留 weightDilated，走纯标量 ComputeRow
            } else if (CanUseBf16VecStridedRow()) {
                // strideW>1 相位分解向量化（仅 BF16）：只需类缓冲（约 gradInW/strideW 宽）
                pipe.InitBuffer(tmpBufRowAccP, classAlignedWi * sizeof(float));
                pipe.InitBuffer(tmpBufProdP, classAlignedWi * sizeof(float));
                pipe.InitBuffer(tmpBufGradRowP, classAlignedWi * sizeof(T));
                pipe.InitBuffer(tmpBufOutHP, classAlignedWi * sizeof(T));
            } else if (CanUseBf16VecRow()) {
                // strideW==1 向量快路径：全行缓冲
                pipe.InitBuffer(tmpBufRowAcc, alignedWi * sizeof(float));
                pipe.InitBuffer(tmpBufProd, alignedWi * sizeof(float));
                pipe.InitBuffer(tmpBufGradRow, alignedWi * sizeof(T));
                pipe.InitBuffer(tmpBufOutH, alignedWi * sizeof(T));
            } else {
                // 其余场景（strideW==1 但 pad 超限 / strideW>1 但相位分解不可用）：
                // 只走 ComputeRowScalarAcc，仅需 rowAcc+outH
                pipe.InitBuffer(tmpBufRowAcc, alignedWi * sizeof(float));
                pipe.InitBuffer(tmpBufOutH, alignedWi * sizeof(T));
            }
        } else if constexpr (std::is_same<T, half>::value) {
            // FP16 与 BF16 共用 FP32 累加路径
            if (vecScalarOnly) {
                if (useScalarAcc) {
                    pipe.InitBuffer(tmpBufRowAcc, alignedWi * sizeof(float));
                    pipe.InitBuffer(tmpBufOutH, alignedWi * sizeof(T));
                }
            } else if (CanUseBf16VecRow()) {
                pipe.InitBuffer(tmpBufRowAcc, alignedWi * sizeof(float));
                pipe.InitBuffer(tmpBufProd, alignedWi * sizeof(float));
                pipe.InitBuffer(tmpBufGradRow, alignedWi * sizeof(T));
                pipe.InitBuffer(tmpBufOutH, alignedWi * sizeof(T));
            } else {
                pipe.InitBuffer(tmpBufRowAcc, alignedWi * sizeof(float));
                pipe.InitBuffer(tmpBufOutH, alignedWi * sizeof(T));
            }
        } else if constexpr (std::is_same<T, float>::value) {
            // FP32 与 FP16/BF16 共用 FP32 累加向量路径：strideW==1 走 W 维向量化快路径
            // （消除逐 tap 标量 GM 读改写，大 shape 不再 AI core 超时）；strideW>1 或
            // pad 超限时降级 ComputeRowScalarAcc，只需 rowAcc/outH 两个缓冲（省一半 UB）。
            if (vecScalarOnly) {
                // 极端大 wi 时 tiling 已降级：仅保留 weightDilated，走 ComputeRow 标量路径
            } else if (CanUseBf16VecRow()) {
                pipe.InitBuffer(tmpBufRowAcc, alignedWi * sizeof(float));
                pipe.InitBuffer(tmpBufProd, alignedWi * sizeof(float));
                pipe.InitBuffer(tmpBufGradRow, alignedWi * sizeof(T));
                pipe.InitBuffer(tmpBufOutH, alignedWi * sizeof(T));
            } else {
                pipe.InitBuffer(tmpBufRowAcc, alignedWi * sizeof(float));
                pipe.InitBuffer(tmpBufOutH, alignedWi * sizeof(T));
            }
        }
        if constexpr (std::is_same<T, bfloat16_t>::value || std::is_same<T, half>::value ||
                      std::is_same<T, float>::value) {
            // F1 fix: 事件 ID 一次性获取、循环内复用。禁止在热循环里反复
            // FetchEventID（EventID 数量有限，且连续 Set 同一 ID 是未定义行为）。
            evtVToMte2_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
            evtMte2ToV_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
            evtVToMte3_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
            evtMte3ToV_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
            evtVToS_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
            evtSToV_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_V));
        }
    }

    __aicore__ inline void Process()
    {
        uint32_t blockIdx = GetBlockIdx();
        if (blockIdx >= blockDim) {
            return;
        }
        // 行分区：gradInput 的 (n,ci,di,hi) 行扁平化后均分给各核。
        // 行内完整持有 (co,dk) 归约 → 无竞争；gradOutput 只读 → 无需 SyncAll。
        uint64_t totalRows = static_cast<uint64_t>(batch) * gradInC * gradInD * gradInH;
        uint64_t start, end;
        Partition(blockIdx, blockDim, totalRows, start, end);
        for (uint64_t r = start; r < end; r++) {
            if constexpr (std::is_same<T, bfloat16_t>::value) {
                if (vecScalarOnly) {
                    // tiling 因 UB 预算降级：优先 FP32 累加标量兜底（精度口径不变），
                    // 仅极端大 wi（rowAcc+outH 也放不下）才走逐点舍入的纯标量 ComputeRow。
                    if (useScalarAcc) {
                        ComputeRowScalarAcc(r);
                    } else {
                        ComputeRow(r);
                    }
                } else if (CanUseBf16VecRow()) {
                    ComputeRowBf16Vec(r);
                } else if (CanUseBf16VecStridedRow()) {
                    ComputeRowBf16VecStrided(r);
                } else {
                    ComputeRowScalarAcc(r);
                }
            } else if constexpr (std::is_same<T, half>::value) {
                // FP16 与 BF16 共用 FP32 累加：strideW==1 走 W 维向量化快路径（FP32 rowAcc，
                // 末尾单次 CAST_RINT 舍入），其余场景走标量 FP32 累加兜底。消除逐点半精度
                // 舍入漂移，大 kernel 归约精度满足 L2。
                if (vecScalarOnly) {
                    if (useScalarAcc) {
                        ComputeRowScalarAcc(r);
                    } else {
                        ComputeRow(r);
                    }
                } else if (CanUseBf16VecRow()) {
                    ComputeRowBf16Vec(r);
                } else {
                    ComputeRowScalarAcc(r);
                }
            } else if constexpr (std::is_same<T, float>::value) {
                // FP32 原生 fp32 累加，数值语义与 ComputeRow 完全一致（同累加顺序、无中间
                // 舍入），向量化后无精度变化；向量快路径把 W 维从逐元素标量变成向量指令，
                // 33~67M 元素大 shape 不再因纯标量 ComputeRow 导致 AI core 超时。
                if (vecScalarOnly) {
                    ComputeRow(r);
                } else if (CanUseBf16VecRow()) {
                    ComputeRowBf16Vec(r);
                } else {
                    ComputeRowScalarAcc(r);
                }
            } else {
                ComputeRow(r);
            }
        }
    }

private:
    __aicore__ inline void Partition(uint32_t idx, uint32_t cores, uint64_t total, uint64_t& start,
                                     uint64_t& end) const
    {
        uint64_t per = (total + cores - 1) / cores;
        start = static_cast<uint64_t>(idx) * per;
        end = (start + per < total) ? (start + per) : total;
        if (start > total) start = total;
    }

    // 仅 BF16 使用：strideW=1 时，W 维的错位用 DataCopyPad 的左右零填充在 UB
    // 内构造出来，从而避免逐点 scalar GetValue/SetValue。
    __aicore__ inline bool CanUseBf16VecRow() const
    {
        if (strideW != 1) {
            return false;
        }
        if (padLDx < 0 || padLDx > 255) {
            return false;
        }
        if (dilatedWk > 255 || gradInW == 0 || gradOutW == 0 || dataPerBlock == 0) {
            return false;
        }
        // DataCopyPad 的左右填充区按字节计不能超过 32B（元素级 uint8 上限对 bf16/fp16 不够）。
        // 左填充最大为 padLDx 个元素；右填充最大为 gradInW - gradOutW + padLeft 个元素
        // （padLeft = (kernelW-1)*dilationW - padLDx，见 AccumulateBf16Tap 的 rightPad 上界）。
        if (static_cast<int64_t>(padLDx) * sizeof(T) > 32) {
            return false;
        }
        const int64_t rightPadMax = static_cast<int64_t>(gradInW) - static_cast<int64_t>(gradOutW) +
                                    (static_cast<int64_t>(kernelW) - 1) * dilationW - padLDx;
        if (rightPadMax > 0 && rightPadMax * sizeof(T) > 32) {
            return false;
        }
        return alignedWi <= 0xFFFFU;
    }

    // 仅 BF16 使用：strideW>1 时按相位分解把 W 维向量化（ComputeRowBf16VecStrided）。
    // 每个相位 p 的输入位置 wi = p + k*strideW 与输出位置 wo = delta + k 一一对应，
    // wo 为连续序列，因此每个 tap 仍是一条连续 DataCopyPad，rowAcc 用紧凑类缓冲。
    // 约束：padLDx 与最坏 leftPad/rightPad 必须在 DataCopyPad uint8 范围内。
    __aicore__ inline bool CanUseBf16VecStridedRow() const
    {
        if (strideW <= 1) {
            return false;
        }
        if (padLDx < 0 || padLDx > 255) {
            return false;
        }
        if (dilatedWk > 255 || gradInW == 0 || gradOutW == 0 || dataPerBlock == 0) {
            return false;
        }
        if (classAlignedWi == 0 || classAlignedWi > 0xFFFFU) {
            return false;
        }
        const int32_t sW = strideW;
        const int32_t gradOutWI = static_cast<int32_t>(gradOutW);
        const int32_t gradInWI = static_cast<int32_t>(gradInW);
        for (int32_t p = 0; p < sW; p++) {
            const int32_t kMax = (gradInWI > p) ? (gradInWI - p + sW - 1) / sW : 0;
            if (kMax == 0) {
                continue;
            }
            const uint32_t kAligned = ((static_cast<uint32_t>(kMax) + dataPerBlock - 1) / dataPerBlock) *
                                      dataPerBlock;
            const int32_t dw0 = ((padLDx - p) % sW + sW) % sW;
            const int32_t c0 = (dw0 + p - padLDx) / sW;
            for (int32_t dw = dw0; dw < static_cast<int32_t>(dilatedWk); dw += sW) {
                const int32_t delta = c0 + (dw - dw0) / sW;
                const int32_t first = delta < 0 ? -delta : 0;
                int32_t endExclusive = gradOutWI - delta;
                if (endExclusive > kMax) {
                    endExclusive = kMax;
                }
                if (endExclusive <= first) {
                    continue;
                }
                if (first > 255 || static_cast<int32_t>(kAligned) - endExclusive > 255) {
                    return false;
                }
                // DataCopyPad 左填充区按字节计不能超过 32B（bf16 下 16 元素即达上限），
                // 否则降级标量路径；右填充在 AccumulateBf16TapClass 内按字节上限置 0 处理。
                if (first * static_cast<int32_t>(sizeof(T)) > 32) {
                    return false;
                }
            }
        }
        return true;
    }

    __aicore__ inline void AccumulateBf16Tap(uint64_t goRowBase, uint32_t dw, float wv,
                                             LocalTensor<float>& rowAcc, LocalTensor<float>& prod,
                                             LocalTensor<T>& gradRow)
    {
        const int32_t delta = static_cast<int32_t>(dw) - padLDx;
        const int32_t first = delta < 0 ? -delta : 0;
        const int64_t endExclusive64 = static_cast<int64_t>(gradOutW) - delta;
        if (endExclusive64 <= first) {
            return;
        }
        uint32_t endExclusive = static_cast<uint32_t>(endExclusive64);
        if (endExclusive > gradInW) {
            endExclusive = gradInW;
        }
        const uint32_t leftPad = static_cast<uint32_t>(first);
        if (leftPad >= endExclusive) {
            return;
        }
        const uint32_t validLen = endExclusive - leftPad;
        if (validLen == 0) {
            return;
        }
        const uint32_t rightPad = gradInW - endExclusive;
        const uint32_t srcStart = delta > 0 ? static_cast<uint32_t>(delta) : 0;
        if (srcStart >= gradOutW) {
            return;
        }

        Duplicate(gradRow, static_cast<T>(0), alignedWi);
        SetFlag<HardEvent::V_MTE2>(evtVToMte2_);
        WaitFlag<HardEvent::V_MTE2>(evtVToMte2_);
        DataCopyExtParams tapParams(1, validLen * sizeof(T), 0, 0, 0);
        DataCopyPadExtParams<T> tapPad(true, static_cast<uint8_t>(leftPad),
                                       static_cast<uint8_t>(rightPad), static_cast<T>(0));
        DataCopyPad<T>(gradRow, gradOutputGm[goRowBase + srcStart], tapParams, tapPad);
        SetFlag<HardEvent::MTE2_V>(evtMte2ToV_);
        WaitFlag<HardEvent::MTE2_V>(evtMte2ToV_);

        if constexpr (std::is_same<T, float>::value) {
            // 同型 Cast 不被 AscendC 支持（CheckFunVecBinaryScalarDiffType 校验源/目标
            // 类型必须不同）：fp32 下 gradRow 已是 fp32，用 Adds+0 等价拷贝到 prod，
            // 后续 Muls/Add 与 FP16/BF16 路径完全一致。
            Adds(prod, gradRow, 0.0f, alignedWi);
        } else {
            Cast(prod, gradRow, RoundMode::CAST_NONE, alignedWi);
        }
        SetFlag<HardEvent::V_S>(evtVToS_);   // 屏障1: Cast 完成后 Muls 才能读 prod（缺失会读到旧 prod）
        WaitFlag<HardEvent::V_S>(evtVToS_);
        Muls(prod, prod, wv, alignedWi);
        SetFlag<HardEvent::V_S>(evtVToS_);   // 屏障2: Muls 完成后 Add 才能读 prod（缺失=未加权累加）
        WaitFlag<HardEvent::V_S>(evtVToS_);
        Add(rowAcc, rowAcc, prod, alignedWi);
    }

    // FP32 下 Cast 同型不被 AscendC 支持：CAST_RINT(fp32→fp32) 本为恒等，
    // 用 Adds+0 等价拷贝，语义与 CAST_RINT 一致。
    __aicore__ inline void CastRowAccToOutH(const LocalTensor<float>& rowAcc, const LocalTensor<T>& outH,
                                            uint32_t len)
    {
        if constexpr (std::is_same<T, float>::value) {
            Adds(outH, rowAcc, 0.0f, len);
        } else {
            Cast(outH, rowAcc, RoundMode::CAST_RINT, len);
        }
    }

    // 相位分解的 tap 累加：与 AccumulateBf16Tap 同构，但作用于紧凑类缓冲。
    // 类内输入位置 k 与输出位置 wo = delta + k 一一对应，wo 为连续序列，
    // 因此 src 仍是一次连续 DataCopyPad（左/右零填充覆盖类边界）。
    __aicore__ inline void AccumulateBf16TapClass(uint64_t goRowBase, int32_t delta, float wv,
                                                  LocalTensor<float>& rowAcc, LocalTensor<float>& prod,
                                                  LocalTensor<T>& gradRow, uint32_t outLen, uint32_t alignedLen)
    {
        const int32_t first = delta < 0 ? -delta : 0;
        const int64_t endExclusive64 = static_cast<int64_t>(gradOutW) - delta;
        if (endExclusive64 <= first) {
            return;
        }
        uint32_t endExclusive = static_cast<uint32_t>(endExclusive64);
        if (endExclusive > outLen) {
            endExclusive = outLen;
        }
        const uint32_t leftPad = static_cast<uint32_t>(first);
        if (leftPad >= endExclusive) {
            return;
        }
        const uint32_t validLen = endExclusive - leftPad;
        if (validLen == 0) {
            return;
        }
        const uint32_t rightPad = alignedLen - endExclusive;
        // DataCopyPad 填充区按字节计不能超过 32B（元素级 255 上限对 bf16 不够，
        // 例如 k9/dil2/pad0 时 rightPad 可达 20 元素 = 40B，会触发 MTE2 aicore 异常）。
        // 超限时置 0：尾部零值已由上方 Duplicate 预置，结果与带 rightPad 填充完全一致。
        const uint32_t copyRightPad = (rightPad * static_cast<uint32_t>(sizeof(T)) > 32U) ? 0U : rightPad;
        const uint32_t srcStart = delta > 0 ? static_cast<uint32_t>(delta) : 0;
        if (srcStart >= gradOutW) {
            return;
        }

        Duplicate(gradRow, static_cast<T>(0), alignedLen);
        SetFlag<HardEvent::V_MTE2>(evtVToMte2_);
        WaitFlag<HardEvent::V_MTE2>(evtVToMte2_);
        DataCopyExtParams tapParams(1, validLen * sizeof(T), 0, 0, 0);
        DataCopyPadExtParams<T> tapPad(true, static_cast<uint8_t>(leftPad),
                                       static_cast<uint8_t>(copyRightPad), static_cast<T>(0));
        DataCopyPad<T>(gradRow, gradOutputGm[goRowBase + srcStart], tapParams, tapPad);
        SetFlag<HardEvent::MTE2_V>(evtMte2ToV_);
        WaitFlag<HardEvent::MTE2_V>(evtMte2ToV_);

        if (copyRightPad == 0 && rightPad > 0) {
            // rightPad>32B 被截断为 0 时，尾部 [leftPad+validLen, alignedLen) 依赖拷贝前的
            // Duplicate 零值。MTE2 拷贝引擎对最后不足 32B 的数据块可能越界写脏尾部（例如
            // k9/dil2/pad0 下 rightPad=20 元素=40B，尾部 8 元素会被污染并累加进 rowAcc 的
            // 有效类位置）。在拷贝完成后显式清零尾部，保证 Cast 读到的尾部一定为 0，
            // 与带 rightPad 填充的结果完全一致。
            Duplicate(gradRow[leftPad + validLen], static_cast<T>(0), alignedLen - leftPad - validLen);
        }

        Cast(prod, gradRow, RoundMode::CAST_NONE, alignedLen);
        SetFlag<HardEvent::V_S>(evtVToS_);
        WaitFlag<HardEvent::V_S>(evtVToS_);
        Muls(prod, prod, wv, alignedLen);
        SetFlag<HardEvent::V_S>(evtVToS_);
        WaitFlag<HardEvent::V_S>(evtVToS_);
        Add(rowAcc, rowAcc, prod, alignedLen);
    }

    __aicore__ inline void ComputeRowBf16Vec(uint64_t r)
    {
        uint64_t rest = r;
        const uint32_t hi = rest % gradInH; rest /= gradInH;
        const uint32_t diRow = rest % gradInD; rest /= gradInD;
        const uint32_t ci = rest % gradInC; rest /= gradInC;
        const uint32_t n = static_cast<uint32_t>(rest);

        const uint64_t rowBase = (static_cast<uint64_t>(n) * gradInC + ci) * gradInD * gradInH * gradInW +
                                 static_cast<uint64_t>(diRow) * gradInH * gradInW +
                                 static_cast<uint64_t>(hi) * gradInW;

        LocalTensor<float> rowAcc = tmpBufRowAcc.Get<float>();
        LocalTensor<float> prod = tmpBufProd.Get<float>();
        LocalTensor<T> gradRow = tmpBufGradRow.Get<T>();
        LocalTensor<T> outH = tmpBufOutH.Get<T>();
        LocalTensor<T> weightDilated = tmpBufWeightDilated.Get<T>();


        Duplicate(rowAcc, 0.0f, alignedWi);

        // groups>1：输入行 ci 只归约同组输出通道 [coStart, coEnd)，weight 通道步长为 cinPerGroup
        const uint32_t group = ci / cinPerGroup;
        const uint32_t ciLocal = ci - group * cinPerGroup;
        const uint32_t coStart = group * coutPerGroup;
        const uint32_t coEnd = coStart + coutPerGroup;
        for (uint32_t co = coStart; co < coEnd; co++) {
            for (uint32_t doIdx = 0; doIdx < gradOutD; doIdx++) {
                for (uint32_t dk = 0; dk < kernelD; dk++) {
                    const int32_t di = static_cast<int32_t>(doIdx) * strideD +
                                       static_cast<int32_t>(dk) * dilationD - padFront;
                    if (di != static_cast<int32_t>(diRow)) continue;

                    for (uint32_t i = 0; i < dilatedHk * alignedDilatedW; i++) {
                        weightDilated.SetValue(i, static_cast<T>(0));
                    }
                    const uint64_t wBase = (static_cast<uint64_t>(co) * cinPerGroup + ciLocal) *
                                               kernelD * kernelH * kernelW +
                                           static_cast<uint64_t>(dk) * kernelH * kernelW;
                    for (uint32_t kh = 0; kh < kernelH; kh++) {
                        for (uint32_t kw = 0; kw < kernelW; kw++) {
                            const uint32_t dh = (kernelH - 1 - kh) * dilationH;
                            const uint32_t dw = (kernelW - 1 - kw) * dilationW;
                            weightDilated.SetValue(dh * alignedDilatedW + dw,
                                                   weightGm.GetValue(wBase + kh * kernelW + kw));
                        }
                    }

                    const uint64_t goPlaneBase = (static_cast<uint64_t>(n) * gradOutC + co) *
                                                     gradOutD * gradOutH * gradOutW +
                                                 static_cast<uint64_t>(doIdx) * gradOutH * gradOutW;

                    for (uint32_t dh = 0; dh < dilatedHk; dh++) {
                        const int32_t hoRaw = static_cast<int32_t>(dh + hi) - padUDx;
                        if (hoRaw < 0 || hoRaw % strideH != 0) continue;
                        const int32_t ho = hoRaw / strideH;
                        if (ho >= static_cast<int32_t>(gradOutH)) continue;

                        const uint64_t goRowBase = goPlaneBase + static_cast<uint64_t>(ho) * gradOutW;

                        for (uint32_t dw = 0; dw < dilatedWk; dw++) {
                            const float wv = VecToFloat(
                                weightDilated.GetValue(dh * alignedDilatedW + dw));
                            if (wv == 0.0f) continue;
                            AccumulateBf16Tap(goRowBase, dw, wv, rowAcc, prod, gradRow);
                        }
                    }
                }
            }
        }


        CastRowAccToOutH(rowAcc, outH, alignedWi);
        SetFlag<HardEvent::V_MTE3>(evtVToMte3_);
        WaitFlag<HardEvent::V_MTE3>(evtVToMte3_);


        DataCopyExtParams outParams(1, static_cast<uint32_t>(gradInW) * sizeof(T), 0, 0, 0);
        DataCopyPad<T>(gradInputGm[rowBase], outH, outParams);

        // 等本次 MTE3 读完 outH，下一行的 Cast 才能覆写 outH。
        SetFlag<HardEvent::MTE3_V>(evtMte3ToV_);
        WaitFlag<HardEvent::MTE3_V>(evtMte3ToV_);

    }

    // BF16 strided-W vector path: strideW>1 时按相位分解把 W 维向量化。
    // 相位 p 的输入位置 wi = p + k*strideW 只接收相位 tap（dw ≡ padLDx - p mod strideW）
    // 的贡献，且 wo = delta + k 为连续序列 → 每个 tap 一条连续 DataCopyPad；
    // rowAcc 用紧凑类缓冲全程 fp32，末尾单次 CAST_RINT 后按类回写 GM
    // （类内位置在行内间隔 strideW，用标量写回，写回量 = gradInW/行，与标量路径的
    //  累加量相比可忽略）。舍入口径与 ComputeRowBf16Vec/ComputeRowScalarAcc 一致。
    __aicore__ inline void ComputeRowBf16VecStrided(uint64_t r)
    {
        uint64_t rest = r;
        const uint32_t hi = rest % gradInH; rest /= gradInH;
        const uint32_t diRow = rest % gradInD; rest /= gradInD;
        const uint32_t ci = rest % gradInC; rest /= gradInC;
        const uint32_t n = static_cast<uint32_t>(rest);

        const uint64_t rowBase = (static_cast<uint64_t>(n) * gradInC + ci) * gradInD * gradInH * gradInW +
                                 static_cast<uint64_t>(diRow) * gradInH * gradInW +
                                 static_cast<uint64_t>(hi) * gradInW;

        LocalTensor<float> rowAccP = tmpBufRowAccP.Get<float>();
        LocalTensor<float> prodP = tmpBufProdP.Get<float>();
        LocalTensor<T> gradRowP = tmpBufGradRowP.Get<T>();
        LocalTensor<T> outHP = tmpBufOutHP.Get<T>();
        LocalTensor<T> weightDilated = tmpBufWeightDilated.Get<T>();

        const uint32_t sW = static_cast<uint32_t>(strideW);

        // groups>1：输入行 ci 只归约同组输出通道 [coStart, coEnd)，weight 通道步长为 cinPerGroup
        const uint32_t group = ci / cinPerGroup;
        const uint32_t ciLocal = ci - group * cinPerGroup;
        const uint32_t coStart = group * coutPerGroup;
        const uint32_t coEnd = coStart + coutPerGroup;

        for (uint32_t p = 0; p < sW; p++) {
            const uint32_t kMax = (gradInW > p) ? (gradInW - p + sW - 1) / sW : 0;
            if (kMax == 0) {
                continue;
            }
            const uint32_t kAligned = ((kMax + dataPerBlock - 1) / dataPerBlock) * dataPerBlock;
            const int32_t dw0 = ((padLDx - static_cast<int32_t>(p)) % static_cast<int32_t>(sW) +
                                 static_cast<int32_t>(sW)) % static_cast<int32_t>(sW);
            const int32_t c0 = (dw0 + static_cast<int32_t>(p) - padLDx) / static_cast<int32_t>(sW);

            Duplicate(rowAccP, 0.0f, kAligned);

            for (uint32_t co = coStart; co < coEnd; co++) {
                for (uint32_t doIdx = 0; doIdx < gradOutD; doIdx++) {
                    for (uint32_t dk = 0; dk < kernelD; dk++) {
                        const int32_t di = static_cast<int32_t>(doIdx) * strideD +
                                           static_cast<int32_t>(dk) * dilationD - padFront;
                        if (di != static_cast<int32_t>(diRow)) continue;

                        for (uint32_t i = 0; i < dilatedHk * alignedDilatedW; i++) {
                            weightDilated.SetValue(i, static_cast<T>(0));
                        }
                        const uint64_t wBase = (static_cast<uint64_t>(co) * cinPerGroup + ciLocal) *
                                                   kernelD * kernelH * kernelW +
                                               static_cast<uint64_t>(dk) * kernelH * kernelW;
                        for (uint32_t kh = 0; kh < kernelH; kh++) {
                            for (uint32_t kw = 0; kw < kernelW; kw++) {
                                const uint32_t dh = (kernelH - 1 - kh) * dilationH;
                                const uint32_t dw = (kernelW - 1 - kw) * dilationW;
                                weightDilated.SetValue(dh * alignedDilatedW + dw,
                                                       weightGm.GetValue(wBase + kh * kernelW + kw));
                            }
                        }

                        const uint64_t goPlaneBase = (static_cast<uint64_t>(n) * gradOutC + co) *
                                                         gradOutD * gradOutH * gradOutW +
                                                     static_cast<uint64_t>(doIdx) * gradOutH * gradOutW;

                        for (uint32_t dh = 0; dh < dilatedHk; dh++) {
                            const int32_t hoRaw = static_cast<int32_t>(dh + hi) - padUDx;
                            if (hoRaw < 0 || hoRaw % strideH != 0) continue;
                            const int32_t ho = hoRaw / strideH;
                            if (ho >= static_cast<int32_t>(gradOutH)) continue;

                            const uint64_t goRowBase = goPlaneBase + static_cast<uint64_t>(ho) * gradOutW;

                            for (int32_t dw = dw0; dw < static_cast<int32_t>(dilatedWk); dw += static_cast<int32_t>(sW)) {
                                const float wv = VecToFloat(
                                    weightDilated.GetValue(dh * alignedDilatedW + static_cast<uint32_t>(dw)));
                                if (wv == 0.0f) continue;
                                const int32_t delta = c0 + (dw - dw0) / static_cast<int32_t>(sW);
                                AccumulateBf16TapClass(goRowBase, delta, wv, rowAccP, prodP, gradRowP,
                                                       kMax, kAligned);
                            }
                        }
                    }
                }
            }

            // 累加完成 → 单次 CAST_RINT（与快路径/兜底同一舍入口径）
            SetFlag<HardEvent::V_S>(evtVToS_);
            WaitFlag<HardEvent::V_S>(evtVToS_);
            Cast(outHP, rowAccP, RoundMode::CAST_RINT, kAligned);
            SetFlag<HardEvent::V_S>(evtVToS_);
            WaitFlag<HardEvent::V_S>(evtVToS_);

            // 按类回写：类内位置在行内间隔 strideW，标量写回（量 = gradInW/行）
            const uint64_t rowBaseP = rowBase + p;
            for (uint32_t k = 0; k < kMax; k++) {
                gradInputGm.SetValue(rowBaseP + static_cast<uint64_t>(k) * sW, outHP.GetValue(k));
            }
            // 标量回写完成后才能进入下一相位（防止下一相位 Cast 覆写 outHP）
            SetFlag<HardEvent::S_V>(evtSToV_);
            WaitFlag<HardEvent::S_V>(evtSToV_);
        }
    }

    // BF16/FP16 fallback path: used when the vector fast-path conditions are not met
    // (strideW != 1, padLDx out of range, or row width out of range).
    // Keeps the same rounding semantics as ComputeRowBf16Vec: FP32 row accumulation
    // in UB and a single rounding at the row end (CAST_RINT), which eliminates the
    // per-tap BF16/FP16 rounding drift and per-tap GM writeback of the old scalar path.
    // gradOutput is still read via scalar GM access, but the writeback becomes a
    // per-row bulk copy (segmented to satisfy DataCopyPad length limits).
    // Shared by BF16 and FP16: for half the input/output stay FP16 while rowAcc
    // accumulates in FP32, so FP16 large-kernel reductions meet L2 precision.
    __aicore__ inline void ComputeRowScalarAcc(uint64_t r)
    {
        uint64_t rest = r;
        const uint32_t hi = rest % gradInH; rest /= gradInH;
        const uint32_t diRow = rest % gradInD; rest /= gradInD;
        const uint32_t ci = rest % gradInC; rest /= gradInC;
        const uint32_t n = static_cast<uint32_t>(rest);

        const uint64_t rowBase = (static_cast<uint64_t>(n) * gradInC + ci) * gradInD * gradInH * gradInW +
                                 static_cast<uint64_t>(diRow) * gradInH * gradInW +
                                 static_cast<uint64_t>(hi) * gradInW;

        LocalTensor<float> rowAcc = tmpBufRowAcc.Get<float>();
        LocalTensor<T> outH = tmpBufOutH.Get<T>();
        LocalTensor<T> weightDilated = tmpBufWeightDilated.Get<T>();

        Duplicate(rowAcc, 0.0f, alignedWi);
        // Vector zeroing must finish before scalar reads of rowAcc (V->S sync).
        SetFlag<HardEvent::V_S>(evtVToS_);
        WaitFlag<HardEvent::V_S>(evtVToS_);

        // groups>1: row ci only reduces over same-group output channels [coStart, coEnd).
        const uint32_t group = ci / cinPerGroup;
        const uint32_t ciLocal = ci - group * cinPerGroup;
        const uint32_t coStart = group * coutPerGroup;
        const uint32_t coEnd = coStart + coutPerGroup;
        for (uint32_t co = coStart; co < coEnd; co++) {
            for (uint32_t doIdx = 0; doIdx < gradOutD; doIdx++) {
                for (uint32_t dk = 0; dk < kernelD; dk++) {
                    const int32_t di = static_cast<int32_t>(doIdx) * strideD +
                                       static_cast<int32_t>(dk) * dilationD - padFront;
                    if (di != static_cast<int32_t>(diRow)) continue;

                    for (uint32_t i = 0; i < dilatedHk * alignedDilatedW; i++) {
                        weightDilated.SetValue(i, static_cast<T>(0));
                    }
                    const uint64_t wBase = (static_cast<uint64_t>(co) * cinPerGroup + ciLocal) *
                                               kernelD * kernelH * kernelW +
                                           static_cast<uint64_t>(dk) * kernelH * kernelW;
                    for (uint32_t kh = 0; kh < kernelH; kh++) {
                        for (uint32_t kw = 0; kw < kernelW; kw++) {
                            const uint32_t dh = (kernelH - 1 - kh) * dilationH;
                            const uint32_t dw = (kernelW - 1 - kw) * dilationW;
                            weightDilated.SetValue(dh * alignedDilatedW + dw,
                                                   weightGm.GetValue(wBase + kh * kernelW + kw));
                        }
                    }

                    const uint64_t goPlaneBase = (static_cast<uint64_t>(n) * gradOutC + co) *
                                                     gradOutD * gradOutH * gradOutW +
                                                 static_cast<uint64_t>(doIdx) * gradOutH * gradOutW;

                    for (uint32_t dh = 0; dh < dilatedHk; dh++) {
                        const int32_t hoRaw = static_cast<int32_t>(dh + hi) - padUDx;
                        if (hoRaw < 0 || hoRaw % strideH != 0) continue;
                        const int32_t ho = hoRaw / strideH;
                        if (ho >= static_cast<int32_t>(gradOutH)) continue;

                        const uint64_t goRowBase = goPlaneBase + static_cast<uint64_t>(ho) * gradOutW;

                        for (uint32_t dw = 0; dw < dilatedWk; dw++) {
                            const float wv = VecToFloat(
                                weightDilated.GetValue(dh * alignedDilatedW + dw));
                            if (wv == 0.0f) continue;

                            for (uint32_t wi = 0; wi < gradInW; wi++) {
                                const int32_t woRaw = static_cast<int32_t>(dw + wi) - padLDx;
                                if (woRaw < 0 || woRaw % strideW != 0) continue;
                                const int32_t wo = woRaw / strideW;
                                if (wo >= static_cast<int32_t>(gradOutW)) continue;

                                const float gVal = VecToFloat(
                                    gradOutputGm.GetValue(goRowBase + static_cast<uint32_t>(wo)));
                                rowAcc.SetValue(wi, rowAcc.GetValue(wi) + gVal * wv);
                            }
                        }
                    }
                }
            }
        }

        // Scalar accumulation must finish before vector Cast reads rowAcc (S->V sync).
        SetFlag<HardEvent::S_V>(evtSToV_);
        WaitFlag<HardEvent::S_V>(evtSToV_);

        CastRowAccToOutH(rowAcc, outH, alignedWi);
        SetFlag<HardEvent::V_MTE3>(evtVToMte3_);
        WaitFlag<HardEvent::V_MTE3>(evtVToMte3_);

        // Segmented writeback: DataCopyPad block length is limited, so split the row
        // into fixed-size segments to support arbitrary gradInW.
        constexpr uint32_t kMaxCopyElems = 0x7FF8;
        uint32_t wiOffset = 0;
        while (wiOffset < gradInW) {
            const uint32_t segLen = (gradInW - wiOffset < kMaxCopyElems) ? (gradInW - wiOffset) : kMaxCopyElems;
            DataCopyExtParams segParams(1, segLen * sizeof(T), 0, 0, 0);
            DataCopyPad<T>(gradInputGm[rowBase + wiOffset], outH[wiOffset], segParams);
            wiOffset += segLen;
        }
        SetFlag<HardEvent::MTE3_V>(evtMte3ToV_);
        WaitFlag<HardEvent::MTE3_V>(evtMte3ToV_);
    }

    __aicore__ inline void ComputeRow(uint64_t r)
    {
        uint64_t rest = r;
        const uint32_t hi = rest % gradInH; rest /= gradInH;
        const uint32_t diRow = rest % gradInD; rest /= gradInD;
        const uint32_t ci = rest % gradInC; rest /= gradInC;
        const uint32_t n = static_cast<uint32_t>(rest);

        const uint64_t rowBase = (static_cast<uint64_t>(n) * gradInC + ci) * gradInD * gradInH * gradInW +
                                 static_cast<uint64_t>(diRow) * gradInH * gradInW +
                                 static_cast<uint64_t>(hi) * gradInW;
        for (uint32_t wi = 0; wi < gradInW; wi++) {
            gradInputGm.SetValue(rowBase + wi, T(0));
        }

        LocalTensor<T> weightDilated = tmpBufWeightDilated.Get<T>();
        // groups>1：输入行 ci 只归约同组输出通道 [coStart, coEnd)，weight 通道步长为 cinPerGroup
        const uint32_t group = ci / cinPerGroup;
        const uint32_t ciLocal = ci - group * cinPerGroup;
        const uint32_t coStart = group * coutPerGroup;
        const uint32_t coEnd = coStart + coutPerGroup;
        for (uint32_t co = coStart; co < coEnd; co++) {
            for (uint32_t doIdx = 0; doIdx < gradOutD; doIdx++) {
                for (uint32_t dk = 0; dk < kernelD; dk++) {
                    const int32_t di = static_cast<int32_t>(doIdx) * strideD +
                                       static_cast<int32_t>(dk) * dilationD - padFront;
                    if (di != static_cast<int32_t>(diRow)) continue;

                    for (uint32_t i = 0; i < dilatedHk * alignedDilatedW; i++) {
                        weightDilated.SetValue(i, T(0));
                    }
                    const uint64_t wBase = (static_cast<uint64_t>(co) * cinPerGroup + ciLocal) *
                                               kernelD * kernelH * kernelW +
                                           static_cast<uint64_t>(dk) * kernelH * kernelW;
                    for (uint32_t kh = 0; kh < kernelH; kh++) {
                        for (uint32_t kw = 0; kw < kernelW; kw++) {
                            const uint32_t dh = (kernelH - 1 - kh) * dilationH;
                            const uint32_t dw = (kernelW - 1 - kw) * dilationW;
                            weightDilated.SetValue(dh * alignedDilatedW + dw,
                                                   weightGm.GetValue(wBase + kh * kernelW + kw));
                        }
                    }

                    const uint64_t goPlaneBase = (static_cast<uint64_t>(n) * gradOutC + co) *
                                                     gradOutD * gradOutH * gradOutW +
                                                 static_cast<uint64_t>(doIdx) * gradOutH * gradOutW;

                    for (uint32_t dh = 0; dh < dilatedHk; dh++) {
                        const int32_t hoRaw = static_cast<int32_t>(dh + hi) - padUDx;
                        if (hoRaw < 0 || hoRaw % strideH != 0) continue;
                        const int32_t ho = hoRaw / strideH;
                        if (ho >= static_cast<int32_t>(gradOutH)) continue;

                        const uint64_t goRowBase = goPlaneBase + static_cast<uint64_t>(ho) * gradOutW;

                        for (uint32_t dw = 0; dw < dilatedWk; dw++) {
                            const float wv = VecToFloat(
                                weightDilated.GetValue(dh * alignedDilatedW + dw));
                            if (wv == 0.0f) continue;

                            for (uint32_t wi = 0; wi < gradInW; wi++) {
                                const int32_t woRaw = static_cast<int32_t>(dw + wi) - padLDx;
                                if (woRaw < 0 || woRaw % strideW != 0) continue;
                                const int32_t wo = woRaw / strideW;
                                if (wo >= static_cast<int32_t>(gradOutW)) continue;

                                const float gVal = VecToFloat(
                                    gradOutputGm.GetValue(goRowBase + static_cast<uint32_t>(wo)));
                                const float cur = VecToFloat(gradInputGm.GetValue(rowBase + wi));
                                gradInputGm.SetValue(rowBase + wi, VecFromFloat<T>(cur + gVal * wv));
                            }
                        }
                    }
                }
            }
        }
    }

private:
    uint32_t batch, gradOutC, gradOutD, gradOutH, gradOutW;
    uint32_t gradInC, gradInD, gradInH, gradInW;
    uint32_t groups, cinPerGroup, coutPerGroup;
    uint32_t kernelD, kernelH, kernelW;
    int32_t strideD, strideH, strideW;
    uint32_t dilationD, dilationH, dilationW;
    int32_t padFront, padHDx, padUDx, padLDx;
    uint32_t dilatedHk, dilatedWk, alignedDilatedW;
    uint32_t dataPerBlock, alignedWi, classAlignedWi;
    uint32_t vecScalarOnly = 0;
    uint32_t useScalarAcc = 0;
    uint32_t blockDim;

    TPipe pipe;
    TBuf<QuePosition::VECCALC> tmpBufWeightDilated;
    TBuf<QuePosition::VECCALC> tmpBufRowAcc;
    TBuf<QuePosition::VECCALC> tmpBufProd;
    TBuf<QuePosition::VECCALC> tmpBufGradRow;
    TBuf<QuePosition::VECCALC> tmpBufOutH;
    TBuf<QuePosition::VECCALC> tmpBufRowAccP;
    TBuf<QuePosition::VECCALC> tmpBufProdP;
    TBuf<QuePosition::VECCALC> tmpBufGradRowP;
    TBuf<QuePosition::VECCALC> tmpBufOutHP;

    event_t evtVToMte2_;
    event_t evtMte2ToV_;
    event_t evtVToMte3_;
    event_t evtMte3ToV_;
    event_t evtVToS_;
    event_t evtSToV_;

    GlobalTensor<T> gradOutputGm;
    GlobalTensor<T> weightGm;
    GlobalTensor<T> gradInputGm;
};

#endif // CONV3D_DX_V2_VEC_IMPL_H
