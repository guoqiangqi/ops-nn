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
 * \file bn3_d_training_update_common.h
 * \brief BN3DTrainingUpdate arch35(regbase)公共件:向量宽度、随路 cast 的寄存器载入/存储、
 *        非对齐访存惯用法、以及**唯一一份通道数学**(FoldRegs / VFFoldChunk)。
 *
 * 通道数学(02 设计 §2.1 相 S)只在这里实现一次,相 X(系数折叠)与相 S(统计量折叠)复用:
 *   batchMean    = sum * numRec                 // 先取倒数再乘,非除法(01 §2 式 1/2/3)
 *   saveVar      = square_sum * numRec - batchMean^2
 *   multiplier   = scale / sqrt(saveVar + epsilon)
 *   addend       = offset - multiplier * batchMean
 * 加 epsilon → 开方 → 除 的顺序不可变;除法走高精度模式(默认 Div 可差 1 ULP)。
 */

#ifndef BN3_D_TRAINING_UPDATE_COMMON_H
#define BN3_D_TRAINING_UPDATE_COMMON_H

#include <cstdint>
#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "bn3_d_training_update_tiling_data.h"

namespace Bn3dTrainingUpdateOps {
using namespace AscendC;

using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::MaskMergeMode;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::StoreDist;
using AscendC::MicroAPI::UnalignRegForLoad;
using AscendC::MicroAPI::UnalignRegForStore;

// UB 对齐粒度与一个 fp32 向量寄存器的车道数:均由平台信息推导。
constexpr int64_t UB_BLOCK_BYTES = Ops::Base::GetUbBlockSize();
constexpr uint32_t VL_FP32 = Ops::Base::GetVRegSize() / sizeof(float);

// b16 → fp32 加宽(升精度):RoundMode 无关。
constexpr AscendC::MicroAPI::CastTrait kCastB16ToFp32 = {AscendC::MicroAPI::RegLayout::ZERO,
                                                         AscendC::MicroAPI::SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                                         AscendC::RoundMode::UNKNOWN};
// fp32 → b16 收窄(降精度):单次就近舍入 CAST_RINT。
constexpr AscendC::MicroAPI::CastTrait kCastFp32ToB16 = {AscendC::MicroAPI::RegLayout::ZERO,
                                                         AscendC::MicroAPI::SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                                         AscendC::RoundMode::CAST_RINT};
// fp32 除法高精度模式:默认 Div 与真值可差 1 ULP,在近零处可观测。
static constexpr AscendC::Reg::DivSpecificMode kHighPrecisionDiv = {AscendC::Reg::MaskMergeMode::ZEROING, true};

// ------------------------------------------------------------------ 载入 / 存储

// ALIGNED:按整 VL 载入 T_X 并随路升 fp32(x/y 的偏移恒为 VL 的整数倍时使用)。
template <typename T_X>
__simd_callee__ inline void LoadAlignedXToFp32(RegTensor<float>& dst, __ubuf__ T_X* src, uint32_t offset, MaskReg& mask)
{
    if constexpr (IsSameType<T_X, float>::value) {
        AscendC::Reg::LoadAlign<float, LoadDist::DIST_NORM>(dst, src + offset);
    } else {
        RegTensor<T_X> raw;
        AscendC::Reg::LoadAlign<T_X, LoadDist::DIST_UNPACK_B16>(raw, src + offset);
        AscendC::Reg::Cast<float, T_X, kCastB16ToFp32>(dst, raw, mask);
    }
}

// ALIGNED:把 fp32 寄存器降回 T_X 写回(单次 CAST_RINT 舍入)。
template <typename T_X>
__simd_callee__ inline void StoreAlignedYFromFp32(__ubuf__ T_X* dst, RegTensor<float>& src, uint32_t offset,
                                                  MaskReg& mask)
{
    if constexpr (IsSameType<T_X, float>::value) {
        AscendC::Reg::StoreAlign<float, StoreDist::DIST_NORM>(dst + offset, src, mask);
    } else {
        RegTensor<T_X> narrowed;
        AscendC::Reg::Cast<T_X, float, kCastFp32ToB16>(narrowed, src, mask);
        AscendC::Reg::StoreAlign<T_X, StoreDist::DIST_PACK_B32>(dst + offset, narrowed, mask);
    }
}

// UNALIGNED:流式载入 T_X 并随路升 fp32,src 按 stride 前进(channel-last 的瓦片起点不保证 VL 对齐)。
template <typename T_X>
__simd_callee__ inline void LoadUnalignedXToFp32(__ubuf__ T_X*& src, RegTensor<float>& dst, UnalignRegForLoad& state,
                                                 MaskReg& mask, uint32_t stride)
{
    if constexpr (IsSameType<T_X, float>::value) {
        AscendC::MicroAPI::LoadUnAlign<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(dst, state, src,
                                                                                                stride);
    } else {
        RegTensor<T_X> raw;
        RegTensor<T_X> unpacked;
        AscendC::MicroAPI::LoadUnAlign<T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(raw, state, src, stride);
        AscendC::MicroAPI::UnPack((RegTensor<uint32_t>&)unpacked, (RegTensor<uint16_t>&)raw);
        AscendC::Reg::Cast<float, T_X, kCastB16ToFp32>(dst, unpacked, mask);
    }
}

// UNALIGNED:流式写回 T_X,dst 按 stride 前进。
template <typename T_X>
__simd_callee__ inline void StoreUnalignedYFromFp32(__ubuf__ T_X*& dst, RegTensor<float>& src,
                                                    UnalignRegForStore& state, MaskReg& mask, uint32_t stride)
{
    if constexpr (IsSameType<T_X, float>::value) {
        AscendC::MicroAPI::StoreUnAlign<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(dst, src, state,
                                                                                                 stride);
    } else {
        RegTensor<T_X> narrowed;
        RegTensor<T_X> packed;
        AscendC::Reg::Cast<T_X, float, kCastFp32ToB16>(narrowed, src, mask);
        AscendC::MicroAPI::Pack((RegTensor<uint16_t>&)packed, (RegTensor<uint32_t>&)narrowed);
        AscendC::MicroAPI::StoreUnAlign<T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(dst, packed, state,
                                                                                               stride);
    }
}

// raw fp32(系数 tile / 模式 tile:数据本来就是 fp32,不需要 cast)。
__simd_callee__ inline void LoadFp32Aligned(RegTensor<float>& dst, __ubuf__ float* src, uint32_t offset)
{
    AscendC::Reg::LoadAlign<float, LoadDist::DIST_NORM>(dst, src + offset);
}

__simd_callee__ inline void StoreFp32Aligned(__ubuf__ float* dst, RegTensor<float>& src, uint32_t offset, MaskReg& mask)
{
    AscendC::Reg::StoreAlign<float, StoreDist::DIST_NORM>(dst + offset, src, mask);
}

// ------------------------------------------------------------------ 通道数学

// 一个 VL 块上的通道折叠纯寄存器实现(被 VFFoldChunk / VFStatEma 共同调用)。
// bmReg/saveVarReg 既是出参也是中间量:调用方按需消费(mult/add 服务相 X;bm/saveVar 服务相 S)。
__simd_callee__ inline void FoldRegs(RegTensor<float>& sumReg, RegTensor<float>& sqReg, RegTensor<float>& scaleReg,
                                     RegTensor<float>& offsetReg, RegTensor<float>& multReg, RegTensor<float>& addReg,
                                     RegTensor<float>& bmReg, RegTensor<float>& saveVarReg, MaskReg& mask, float numRec,
                                     float epsilon)
{
    RegTensor<float> tmpReg;
    // batchMean = sum * numRec(乘倒数,非除法)
    AscendC::Reg::Muls(bmReg, sumReg, numRec, mask);
    // saveVar = square_sum * numRec - batchMean^2(平方差形式 E[x^2]-mu^2,先缩放再相减)
    AscendC::Reg::Muls(saveVarReg, sqReg, numRec, mask);
    AscendC::Reg::Mul(tmpReg, bmReg, bmReg, mask);
    AscendC::Reg::Sub(saveVarReg, saveVarReg, tmpReg, mask);
    // multiplier = scale / sqrt(saveVar + epsilon)(先加 eps、再开方、再除;高精度除法)
    AscendC::Reg::Adds(addReg, saveVarReg, epsilon, mask);
    AscendC::Reg::Sqrt(addReg, addReg, mask);
    AscendC::Reg::Div<float, &kHighPrecisionDiv>(multReg, scaleReg, addReg, mask);
    // addend = offset - multiplier * batchMean
    AscendC::Reg::Mul(tmpReg, multReg, bmReg, mask);
    AscendC::Reg::Sub(addReg, offsetReg, tmpReg, mask);
}

// VF 承载点 ①:按 VL 分块折叠 len(≤ kParamChunk)个通道。
// 相 X 只消费 mult/add;相 S 只消费 bm/saveVar —— 两侧共用这一份折叠,不存在第二份通道数学。
// 调用方保证各缓冲至少 AlignUpBlock(kParamChunk * 4) 字节(VL 整数倍),整 VL 对齐 load 恒在界内。
__simd_vf__ inline void VFFoldChunk(__ubuf__ float* sumAddr, __ubuf__ float* sqAddr, __ubuf__ float* scaleAddr,
                                    __ubuf__ float* offsetAddr, __ubuf__ float* multAddr, __ubuf__ float* addAddr,
                                    __ubuf__ float* bmAddr, __ubuf__ float* saveVarAddr, float numRec, float epsilon,
                                    uint32_t len)
{
    __VEC_SCOPE__
    {
        RegTensor<float> sumReg;
        RegTensor<float> sqReg;
        RegTensor<float> scaleReg;
        RegTensor<float> offsetReg;
        RegTensor<float> multReg;
        RegTensor<float> addReg;
        RegTensor<float> bmReg;
        RegTensor<float> saveVarReg;
        const uint16_t loopCount = static_cast<uint16_t>((len + VL_FP32 - 1) / VL_FP32);
        for (uint16_t i = 0; i < loopCount; ++i) {
            const uint32_t offset = static_cast<uint32_t>(i) * VL_FP32;
            uint32_t maskCount = len - offset;
            MaskReg mask = AscendC::MicroAPI::UpdateMask<float>(maskCount);
            LoadFp32Aligned(sumReg, sumAddr, offset);
            LoadFp32Aligned(sqReg, sqAddr, offset);
            LoadFp32Aligned(scaleReg, scaleAddr, offset);
            LoadFp32Aligned(offsetReg, offsetAddr, offset);
            FoldRegs(sumReg, sqReg, scaleReg, offsetReg, multReg, addReg, bmReg, saveVarReg, mask, numRec, epsilon);
            StoreFp32Aligned(multAddr, multReg, offset, mask);
            StoreFp32Aligned(addAddr, addReg, offset, mask);
            StoreFp32Aligned(bmAddr, bmReg, offset, mask);
            StoreFp32Aligned(saveVarAddr, saveVarReg, offset, mask);
        }
    }
}

// VF 承载点 ②:running 统计量的 EMA 合并 + 4 路 (C,) 结果的原地写出(仅相 S 单元执行)。
//   meanOut = batchMean * factor + mean * (1 - factor)
//   varOut  = (saveVar * besselScaler) * factor + variance * (1 - factor)   // 无偏 batch var 只进 EMA
//   batchMean(有偏)/ saveVar(有偏)原样写出(01 §2 式 11/12)
__simd_vf__ inline void VFStatEma(__ubuf__ float* bmAddr, __ubuf__ float* saveVarAddr, __ubuf__ float* meanAddr,
                                  __ubuf__ float* varianceAddr, __ubuf__ float* meanOutAddr, __ubuf__ float* varOutAddr,
                                  float factor, float oneMinusFactor, float besselScaler, uint32_t len)
{
    __VEC_SCOPE__
    {
        RegTensor<float> bmReg;
        RegTensor<float> saveVarReg;
        RegTensor<float> meanReg;
        RegTensor<float> varianceReg;
        RegTensor<float> meanOutReg;
        RegTensor<float> varOutReg;
        RegTensor<float> tmpReg;
        const uint16_t loopCount = static_cast<uint16_t>((len + VL_FP32 - 1) / VL_FP32);
        for (uint16_t i = 0; i < loopCount; ++i) {
            const uint32_t offset = static_cast<uint32_t>(i) * VL_FP32;
            uint32_t maskCount = len - offset;
            MaskReg mask = AscendC::MicroAPI::UpdateMask<float>(maskCount);
            LoadFp32Aligned(bmReg, bmAddr, offset);
            LoadFp32Aligned(saveVarReg, saveVarAddr, offset);
            LoadFp32Aligned(meanReg, meanAddr, offset);
            LoadFp32Aligned(varianceReg, varianceAddr, offset);

            AscendC::Reg::Muls(meanOutReg, bmReg, factor, mask);
            AscendC::Reg::Muls(tmpReg, meanReg, oneMinusFactor, mask);
            AscendC::Reg::Add(meanOutReg, meanOutReg, tmpReg, mask);

            AscendC::Reg::Muls(tmpReg, saveVarReg, besselScaler, mask);
            AscendC::Reg::Muls(varOutReg, tmpReg, factor, mask);
            AscendC::Reg::Muls(tmpReg, varianceReg, oneMinusFactor, mask);
            AscendC::Reg::Add(varOutReg, varOutReg, tmpReg, mask);

            StoreFp32Aligned(meanOutAddr, meanOutReg, offset, mask);
            StoreFp32Aligned(varOutAddr, varOutReg, offset, mask);
        }
    }
}

// ------------------------------------------------------------------ 热循环

// VF 承载点 ③:channel-first 的通道窗热循环(§2.4)。
// CF 的瓦片是 K 个连续通道平面的一段空间数据(UB 内按 `[K][count]` 紧密排布);**逐平面**取该平面的
// 标量系数,在寄存器内全宽广播后跑该平面的空间段。平面内的 x/y 流走与 CL 逐行**同一对**非对齐惯用法
// (`LoadUnAlignPre` + `LoadUnAlign` / `StoreUnAlign` + 每平面一次 `StoreUnAlignPost`)。
// 系数取用是非零元素偏移广播(`coeffMult + row`)—— 该用法仓内已上库(`bn_training_update_v3` 对 64 通道
// chunk 的 `DIST_BRC_B32(mulReg, multiplierAddr + j)`),不是新原语。
template <typename T_X>
__simd_vf__ inline void VFChannelFirst(__ubuf__ T_X* xAddr, __ubuf__ T_X* yAddr, __ubuf__ float* coeffMult,
                                       __ubuf__ float* coeffAdd, uint32_t planes, uint32_t count)
{
    __VEC_SCOPE__
    {
        RegTensor<float> multReg;
        RegTensor<float> addReg;
        RegTensor<float> xReg;
        RegTensor<float> yReg;
        const uint16_t planeCount = static_cast<uint16_t>(planes);
        const uint16_t loopCount = static_cast<uint16_t>((count + VL_FP32 - 1) / VL_FP32);
        for (uint16_t row = 0; row < planeCount; ++row) {
            const uint32_t rowBase = static_cast<uint32_t>(row) * count;
            __ubuf__ T_X* xRow = xAddr + rowBase;
            __ubuf__ T_X* yRow = yAddr + rowBase;
            AscendC::Reg::LoadAlign<float, LoadDist::DIST_BRC_B32>(multReg, coeffMult + row);
            AscendC::Reg::LoadAlign<float, LoadDist::DIST_BRC_B32>(addReg, coeffAdd + row);
            UnalignRegForLoad xState;
            UnalignRegForStore yState;
            AscendC::MicroAPI::LoadUnAlignPre(xState, xRow);
            for (uint16_t i = 0; i < loopCount; ++i) {
                const uint32_t offset = static_cast<uint32_t>(i) * VL_FP32;
                const uint32_t remain = count - offset;
                const uint32_t active = remain < VL_FP32 ? remain : VL_FP32;
                uint32_t maskCount = active;
                MaskReg mask = AscendC::MicroAPI::UpdateMask<float>(maskCount);
                LoadUnalignedXToFp32<T_X>(xRow, xReg, xState, mask, active);
                AscendC::Reg::Mul(yReg, xReg, multReg, mask); // 两步非融合(§2.5)
                AscendC::Reg::Add(yReg, yReg, addReg, mask);
                StoreUnalignedYFromFp32<T_X>(yRow, yReg, yState, mask, active);
            }
            AscendC::MicroAPI::StoreUnAlignPost(yRow, yState, 0);
        }
    }
}

// ------------------------------------------------------------------ channel-last 热循环

// 系数寄存器驻留的块数上界(§8.8.3-F3-a):R = ceil(cLen/VL) <= 该值时,把系数的各 VL 块在**行循环
// 之外**读进寄存器对并驻留,行内做到**零系数读**;R 更大时回落"行内逐块读系数"——该回落分支与
// F3-a 之前的实现**逐字相同**(见分支体)。常量只被 kernel 使用(host 不引用、TilingData 无新字段)。
constexpr int64_t kCoeffResidentBlocks = 3;

// __simd_callee__:一个 VL 块的"逐元素乘加"(x 非对齐读 → Mul → Add → y 非对齐写)。
// 系数由调用方**以寄存器传入**:驻留路径传行外预读的寄存器对,回落路径传行内逐块读的寄存器。
// 非对齐访存成对(LoadUnAlignPre 由调用方在行首做、StoreUnAlignPost 由调用方在行尾做)。
template <typename T_X>
__simd_callee__ inline void RowBlockMulAdd(__ubuf__ T_X*& xRow, __ubuf__ T_X*& yRow, UnalignRegForLoad& xState,
                                           UnalignRegForStore& yState, RegTensor<float>& multReg,
                                           RegTensor<float>& addReg, uint32_t active)
{
    uint32_t maskCount = active;
    MaskReg mask = AscendC::MicroAPI::UpdateMask<float>(maskCount);
    RegTensor<float> xReg;
    RegTensor<float> yReg;
    LoadUnalignedXToFp32<T_X>(xRow, xReg, xState, mask, active);
    AscendC::Reg::Mul(yReg, xReg, multReg, mask); // 两步非融合(§2.5)
    AscendC::Reg::Add(yReg, yReg, addReg, mask);
    StoreUnalignedYFromFp32<T_X>(yRow, yReg, yState, mask, active);
}

// VF 承载点 ④:channel-last 的逐行热循环。一行 = 一个通道块(cLen 个元素),行内通道下标与元素下标
// 一一对应 ⇒ 行内 lanes i 的系数就是 coeff[i],按行内 VL 整数倍偏移对齐读即可 ——
// **行内不存在相位回绕,因此不需要任何"周期展开/模式 tile"**。
//
// F3-a(§8.8.3):`R = ceil(cLen/VL) <= kCoeffResidentBlocks` 时,把系数各 VL 块在**行循环外**读进
// 寄存器对并驻留 ⇒ 行内零系数读(profiling 实测的主导因素:每行重复读整行系数占每行固定项 ~77%)。
// 尾块沿用现有掩码路径(整 VL 块读、按 active 掩码),驻留只改变"系数从哪来",不改掩码/地址/算子序列。
// **VF 内不得出现 return**(实测 `Outputs are not allowed in vector function`)⇒ 分支写成完整的
// if / else if / else 分支体(与 §2.4/§2.5 "VF 内不设 if" 的口径一致:分支只在 VF 顶层、按 R 一次性选择)。
template <typename T_X>
__simd_vf__ inline void VFChannelLast(__ubuf__ T_X* xAddr, __ubuf__ T_X* yAddr, __ubuf__ float* coeffMult,
                                      __ubuf__ float* coeffAdd, uint32_t rows, uint32_t cLen)
{
    __VEC_SCOPE__
    {
        const uint16_t rowCount = static_cast<uint16_t>(rows);
        const uint16_t loopCount = static_cast<uint16_t>((cLen + VL_FP32 - 1) / VL_FP32);
        if (loopCount == 1) {
            // R == 1:cLen <= VL ⇒ 驻留 1 对寄存器
            RegTensor<float> mult0;
            RegTensor<float> add0;
            LoadFp32Aligned(mult0, coeffMult, 0);
            LoadFp32Aligned(add0, coeffAdd, 0);
            for (uint16_t row = 0; row < rowCount; ++row) {
                const uint32_t rowBase = static_cast<uint32_t>(row) * cLen;
                __ubuf__ T_X* xRow = xAddr + rowBase;
                __ubuf__ T_X* yRow = yAddr + rowBase;
                UnalignRegForLoad xState;
                UnalignRegForStore yState;
                AscendC::MicroAPI::LoadUnAlignPre(xState, xRow);
                RowBlockMulAdd<T_X>(xRow, yRow, xState, yState, mult0, add0, cLen);
                AscendC::MicroAPI::StoreUnAlignPost(yRow, yState, 0);
            }
        } else if (loopCount == 2) {
            // R == 2:驻留 2 对寄存器
            RegTensor<float> mult0;
            RegTensor<float> add0;
            RegTensor<float> mult1;
            RegTensor<float> add1;
            LoadFp32Aligned(mult0, coeffMult, 0);
            LoadFp32Aligned(add0, coeffAdd, 0);
            LoadFp32Aligned(mult1, coeffMult, VL_FP32);
            LoadFp32Aligned(add1, coeffAdd, VL_FP32);
            for (uint16_t row = 0; row < rowCount; ++row) {
                const uint32_t rowBase = static_cast<uint32_t>(row) * cLen;
                __ubuf__ T_X* xRow = xAddr + rowBase;
                __ubuf__ T_X* yRow = yAddr + rowBase;
                UnalignRegForLoad xState;
                UnalignRegForStore yState;
                AscendC::MicroAPI::LoadUnAlignPre(xState, xRow);
                RowBlockMulAdd<T_X>(xRow, yRow, xState, yState, mult0, add0, VL_FP32);
                RowBlockMulAdd<T_X>(xRow, yRow, xState, yState, mult1, add1, cLen - VL_FP32);
                AscendC::MicroAPI::StoreUnAlignPost(yRow, yState, 0);
            }
        } else if (loopCount == static_cast<uint16_t>(kCoeffResidentBlocks)) {
            // R == kCoeffResidentBlocks:驻留 3 对寄存器
            RegTensor<float> mult0;
            RegTensor<float> add0;
            RegTensor<float> mult1;
            RegTensor<float> add1;
            RegTensor<float> mult2;
            RegTensor<float> add2;
            LoadFp32Aligned(mult0, coeffMult, 0);
            LoadFp32Aligned(add0, coeffAdd, 0);
            LoadFp32Aligned(mult1, coeffMult, VL_FP32);
            LoadFp32Aligned(add1, coeffAdd, VL_FP32);
            LoadFp32Aligned(mult2, coeffMult, 2 * VL_FP32);
            LoadFp32Aligned(add2, coeffAdd, 2 * VL_FP32);
            for (uint16_t row = 0; row < rowCount; ++row) {
                const uint32_t rowBase = static_cast<uint32_t>(row) * cLen;
                __ubuf__ T_X* xRow = xAddr + rowBase;
                __ubuf__ T_X* yRow = yAddr + rowBase;
                UnalignRegForLoad xState;
                UnalignRegForStore yState;
                AscendC::MicroAPI::LoadUnAlignPre(xState, xRow);
                RowBlockMulAdd<T_X>(xRow, yRow, xState, yState, mult0, add0, VL_FP32);
                RowBlockMulAdd<T_X>(xRow, yRow, xState, yState, mult1, add1, VL_FP32);
                RowBlockMulAdd<T_X>(xRow, yRow, xState, yState, mult2, add2, cLen - 2 * VL_FP32);
                AscendC::MicroAPI::StoreUnAlignPost(yRow, yState, 0);
            }
        } else {
            // R > kCoeffResidentBlocks:**回落分支,与 F3-a 之前的实现逐字相同**(行内逐块读系数)。
            RegTensor<float> multReg;
            RegTensor<float> addReg;
            RegTensor<float> xReg;
            RegTensor<float> yReg;
            for (uint16_t row = 0; row < rowCount; ++row) {
                const uint32_t rowBase = static_cast<uint32_t>(row) * cLen;
                __ubuf__ T_X* xRow = xAddr + rowBase;
                __ubuf__ T_X* yRow = yAddr + rowBase;
                UnalignRegForLoad xState;
                UnalignRegForStore yState;
                AscendC::MicroAPI::LoadUnAlignPre(xState, xRow);
                for (uint16_t i = 0; i < loopCount; ++i) {
                    const uint32_t offset = static_cast<uint32_t>(i) * VL_FP32;
                    const uint32_t remain = cLen - offset;
                    const uint32_t active = remain < VL_FP32 ? remain : VL_FP32;
                    uint32_t maskCount = active;
                    MaskReg mask = AscendC::MicroAPI::UpdateMask<float>(maskCount);
                    LoadUnalignedXToFp32<T_X>(xRow, xReg, xState, mask, active);
                    LoadFp32Aligned(multReg, coeffMult, offset);
                    LoadFp32Aligned(addReg, coeffAdd, offset);
                    AscendC::Reg::Mul(yReg, xReg, multReg, mask);
                    AscendC::Reg::Add(yReg, yReg, addReg, mask);
                    StoreUnalignedYFromFp32<T_X>(yRow, yReg, yState, mask, active);
                }
                AscendC::MicroAPI::StoreUnAlignPost(yRow, yState, 0);
            }
        }
    }
}

} // namespace Bn3dTrainingUpdateOps

#endif // BN3_D_TRAINING_UPDATE_COMMON_H
