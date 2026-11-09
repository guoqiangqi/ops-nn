/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// QuantMaxV2 向量函数，通过 asc_vf_call 发射；仅接收 UB 地址和标量参数，不在 VF 内执行标量 UB
// 访问，组最大值通过广播加载续接。

#ifndef QUANT_MAX_V2_VF_H
#define QUANT_MAX_V2_VF_H

#include "kernel_operator.h"
#include "../quant_max_v2_common.h"

namespace NsQuantMaxV2 {
using namespace AscendC;

// 清除 BF16/FP16 符号位，非负绝对值可以按 uint16 比较。
constexpr uint16_t BF16_ABS_MASK = 0x7fff;

// 静态量化和动态第二遍共用的量化计算。
template <typename T, typename U, uint64_t RoundMode, bool WriteY, bool ComputeMax>
__simd_vf__ inline void GroupedQuantComputeVf(__ubuf__ T* xAddr, __ubuf__ U* outAddr, __ubuf__ float* maxAddr,
                                              float scaleValue, uint32_t dataCount, int64_t groupIndex,
                                              uint32_t vectorLength);

// 动态 BF16 首遍：位级求 tile 绝对值最大值，写入 16 位暂存区。
__simd_vf__ inline void GroupedQuantBf16TileMaxVf(__ubuf__ uint16_t* xAddr, __ubuf__ uint16_t* tileMaxAddr,
                                                  uint32_t dataCount, uint32_t tileMaxCount, uint32_t vectorLengthB16);

// 动态 BF16 首遍：将各 tile 的 16 位结果归约为组最大值。
template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantBf16GroupMaxVf(__ubuf__ uint16_t* tileMaxAddr, __ubuf__ float* groupMaxAddr,
                                                   uint32_t count, uint32_t vectorLengthB16);

// 动态单组归并：对连续核间矩阵求最大值。
__simd_vf__ inline void GroupedQuantMergeSingleGroupVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                       uint32_t count, uint32_t vectorLength);

// 动态至少 8 组：四路展开，跨核归并各组最大值。
__simd_vf__ inline void GroupedQuantMergeScaleVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                 uint32_t numGroups, uint16_t actualCoreNum, int64_t groupStride,
                                                 uint32_t vectorLength);

// 静态/动态至少 8 组：跨步归并各核的逐组最大值。
__simd_vf__ inline void GroupedQuantMergeAmaxVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                uint32_t numGroups, uint16_t actualCoreNum, int64_t groupStride,
                                                uint32_t vectorLength);

// amax 输出：将 FP32 结果转换并打包为输入类型 T。
template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantCastAmaxVf(__ubuf__ float* mergedAddr, __ubuf__ T* amaxAddr, uint32_t numGroups,
                                               uint32_t vectorLength);

// 动态 y_scale[g] = max(amax[g], 0) * invDstTypeMax；amax 非负，乘正倒数生成输出，VF 通过模板承载标量参数。
template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantEmitYScaleVf(__ubuf__ float* amaxAddr, __ubuf__ float* yScaleAddr,
                                                 uint32_t numGroups, float invDstTypeMax, uint32_t vectorLength);

template <typename T, typename U, uint64_t RoundMode, bool WriteY, bool ComputeMax>
__simd_vf__ inline void GroupedQuantComputeVf(__ubuf__ T* xAddr, __ubuf__ U* outAddr, __ubuf__ float* maxAddr,
                                              float scaleValue, uint32_t dataCount, int64_t groupIndex,
                                              uint32_t vectorLength)
{
    uint16_t vfLoopNum = (dataCount + vectorLength - 1) / vectorLength;

    AscendC::Reg::RegTensor<T> vregX;
    AscendC::Reg::RegTensor<float> vregFloatAbsT;
    AscendC::Reg::RegTensor<float> vregTileMaxFp32;
    constexpr bool StaticBf16Bits = WriteY && ComputeMax && IsSameType<T, bfloat16_t>::value;
    AscendC::Reg::RegTensor<uint32_t> vregBitsMax;
    AscendC::Reg::RegTensor<uint32_t> vregBitsMax1;
    AscendC::Reg::RegTensor<uint32_t> vregBitsAbs;
    AscendC::Reg::RegTensor<uint32_t> vregBitsMask;
    AscendC::Reg::RegTensor<float> vregFloatX;
    AscendC::Reg::RegTensor<float> vregS;
    AscendC::Reg::RegTensor<float> vregFloatY;
    AscendC::Reg::RegTensor<U> vregY;

    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<float>();
    uint32_t countOne = 1;
    AscendC::Reg::MaskReg maskOne = AscendC::Reg::UpdateMask<float>(countOne);

    if constexpr (ComputeMax) {
        // 广播加载前一 tile 写入的最大值以续接归约；前一 VF 存储先于本次向量加载，VF 内不执行标量 UB 访问。
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vregTileMaxFp32, maxAddr + groupIndex);
    }
    if constexpr (StaticBf16Bits) {
        // DIST_UNPACK_B16 将 BF16 数据放在 B32 通道低半部；前一非负最大值可精确表示为 BF16。
        AscendC::Reg::ShiftRights(vregBitsMax, (AscendC::Reg::RegTensor<uint32_t>&)vregTileMaxFp32,
                                  static_cast<int16_t>(16), maskAll);
        AscendC::Reg::Duplicate<uint32_t>(vregBitsMask, 0x7fff, maskAll);
    }
    if constexpr (WriteY) {
        AscendC::Reg::Duplicate<float>(vregS, scaleValue, mask);
    }

    uint32_t count = dataCount;
    if constexpr (ComputeMax && !WriteY && IsSameType<T, float>::value) {
        // FP32 首遍用四路累积打破 Max 串行依赖；整向量掩码移出循环，仅尾部使用精确掩码。
        uint32_t fullCount = vectorLength;
        AscendC::Reg::MaskReg maskFull = AscendC::Reg::UpdateMask<float>(fullCount);
        const uint16_t fullLoops = static_cast<uint16_t>(dataCount / vectorLength);
        uint32_t tailCount = dataCount % vectorLength;
        AscendC::Reg::RegTensor<float> vregAcc1;
        AscendC::Reg::RegTensor<float> vregAcc2;
        AscendC::Reg::RegTensor<float> vregAcc3;
        // 四路累积均从广播的组最大值开始。
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vregAcc1, maxAddr + groupIndex);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vregAcc2, maxAddr + groupIndex);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vregAcc3, maxAddr + groupIndex);

        const uint16_t unroll4 = (fullLoops / 4) * 4;
        for (uint16_t block = 0; block < unroll4; block += 4) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX, xAddr + block * vectorLength);
            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                           vregFloatAbsT, maskFull);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                              xAddr + (block + 1) * vectorLength);
            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregAcc1, vregAcc1, vregFloatAbsT, maskFull);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                              xAddr + (block + 2) * vectorLength);
            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregAcc2, vregAcc2, vregFloatAbsT, maskFull);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                              xAddr + (block + 3) * vectorLength);
            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregAcc3, vregAcc3, vregFloatAbsT, maskFull);
        }
        // 剩余整向量使用单路累积。
        for (uint16_t i = unroll4; i < fullLoops; ++i) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX, xAddr + i * vectorLength);
            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                           vregFloatAbsT, maskFull);
        }
        // 尾向量使用精确掩码。
        if (tailCount != 0) {
            mask = AscendC::Reg::UpdateMask<float>(tailCount);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                              xAddr + fullLoops * vectorLength);
            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, mask);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                           vregFloatAbsT, mask);
        }
        // 合并四路结果，再统一归约和存储。
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32, vregAcc1,
                                                                       maskAll);
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregAcc2, vregAcc2, vregAcc3, maskAll);
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32, vregAcc2,
                                                                       maskAll);
    } else {
        // 整向量掩码移出循环，尾向量使用精确掩码；此循环用于静态量化和动态第二遍的各类型 tile。
        const uint16_t fullLoops = static_cast<uint16_t>(dataCount / vectorLength);
        uint32_t tailCount = dataCount % vectorLength;
        uint32_t fullCount = vectorLength;
        AscendC::Reg::MaskReg maskFull = AscendC::Reg::UpdateMask<float>(fullCount);
        uint16_t firstSingleLoop = 0;
        if constexpr (WriteY && ComputeMax) {
            // 静态量化使用两条独立加载/计算链，使加载与计算重叠；每条最大值链交替推进，保留原类型转换和存储规则。
            AscendC::Reg::RegTensor<T> vregX1;
            AscendC::Reg::RegTensor<float> vregFloatX1;
            AscendC::Reg::RegTensor<float> vregFloatAbs1;
            AscendC::Reg::RegTensor<float> vregTileMaxFp32_1;
            AscendC::Reg::RegTensor<float> vregFloatY1;
            AscendC::Reg::RegTensor<U> vregY1;
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vregTileMaxFp32_1,
                                                                                 maxAddr + groupIndex);
            if constexpr (StaticBf16Bits) {
                AscendC::Reg::ShiftRights(vregBitsMax1, (AscendC::Reg::RegTensor<uint32_t>&)vregTileMaxFp32_1,
                                          static_cast<int16_t>(16), maskAll);
            }
            const uint16_t pairedLoops = (fullLoops / 2) * 2;
            for (uint16_t i = 0; i < pairedLoops; i += 2) {
                if constexpr (IsSameType<T, float>::value) {
                    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                                      xAddr + i * vectorLength);
                    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX1,
                                                                                      xAddr + (i + 1) * vectorLength);
                } else if constexpr (IsSameType<T, half>::value) {
                    AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vregX,
                                                                                           xAddr + i * vectorLength);
                    AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                        vregX1, xAddr + (i + 1) * vectorLength);
                    AscendC::Reg::Cast<float, half, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                        vregFloatX, vregX, maskFull);
                    AscendC::Reg::Cast<float, half, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                        vregFloatX1, vregX1, maskFull);
                } else {
                    AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                        vregX, xAddr + i * vectorLength);
                    AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                        vregX1, xAddr + (i + 1) * vectorLength);
                    AscendC::Reg::Cast<float, bfloat16_t, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                        vregFloatX, vregX, maskFull);
                    AscendC::Reg::Cast<float, bfloat16_t, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                        vregFloatX1, vregX1, maskFull);
                }
                if constexpr (StaticBf16Bits) {
                    AscendC::Reg::And(vregBitsAbs, (AscendC::Reg::RegTensor<uint32_t>&)vregX, vregBitsMask, maskFull);
                    AscendC::Reg::Max<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(vregBitsMax, vregBitsMax,
                                                                                      vregBitsAbs, maskFull);
                    AscendC::Reg::And(vregBitsAbs, (AscendC::Reg::RegTensor<uint32_t>&)vregX1, vregBitsMask, maskFull);
                    AscendC::Reg::Max<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(vregBitsMax1, vregBitsMax1,
                                                                                      vregBitsAbs, maskFull);
                } else {
                    AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
                    AscendC::Reg::Abs<float>(vregFloatAbs1, vregFloatX1, maskFull);
                    AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                                   vregFloatAbsT, maskFull);
                    AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32_1, vregTileMaxFp32_1,
                                                                                   vregFloatAbs1, maskFull);
                }
                AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, maskFull);
                AscendC::Reg::Mul(vregFloatY1, vregFloatX1, vregS, maskFull);
                if constexpr (IsSameType<U, hifloat8_t>::value) {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                        vregY, vregFloatY, maskFull);
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                        vregY1, vregFloatY1, maskFull);
                } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                        vregY, vregFloatY, maskFull);
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                        vregY1, vregFloatY1, maskFull);
                } else {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                        vregY, vregFloatY, maskFull);
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                        vregY1, vregFloatY1, maskFull);
                }
                AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + i * vectorLength, vregY,
                                                                            maskFull);
                AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + (i + 1) * vectorLength, vregY1,
                                                                            maskFull);
            }
            if constexpr (StaticBf16Bits) {
                AscendC::Reg::Max<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(vregBitsMax, vregBitsMax,
                                                                                  vregBitsMax1, maskAll);
            } else {
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                               vregTileMaxFp32_1, maskAll);
            }
            firstSingleLoop = pairedLoops;
        }
        // 静态最多剩一个整向量；动态继续原循环。
        for (uint16_t i = firstSingleLoop; i < fullLoops; ++i) {
            if constexpr (IsSameType<T, float>::value) {
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX, xAddr + i * vectorLength);
            } else if constexpr (IsSameType<T, half>::value) {
                AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vregX, xAddr + i * vectorLength);
                AscendC::Reg::Cast<float, half, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                    vregFloatX, vregX, maskFull);
            } else {
                AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vregX,
                                                                                             xAddr + i * vectorLength);
                AscendC::Reg::Cast<float, bfloat16_t, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                    vregFloatX, vregX, maskFull);
            }
            if constexpr (StaticBf16Bits) {
                AscendC::Reg::And(vregBitsAbs, (AscendC::Reg::RegTensor<uint32_t>&)vregX, vregBitsMask, maskFull);
                AscendC::Reg::Max<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(vregBitsMax, vregBitsMax, vregBitsAbs,
                                                                                  maskFull);
            } else if constexpr (ComputeMax) {
                AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                               vregFloatAbsT, maskFull);
            }
            if constexpr (WriteY) {
                AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, maskFull);
                if constexpr (IsSameType<U, hifloat8_t>::value) {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                        vregY, vregFloatY, maskFull);
                    AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + i * vectorLength, vregY,
                                                                                maskFull);
                } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                        vregY, vregFloatY, maskFull);
                    AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + i * vectorLength, vregY,
                                                                                maskFull);
                } else {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                        vregY, vregFloatY, maskFull);
                    AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + i * vectorLength, vregY,
                                                                                maskFull);
                }
            }
        }
        if (tailCount != 0) {
            mask = AscendC::Reg::UpdateMask<float>(tailCount);
            if constexpr (IsSameType<T, float>::value) {
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                                  xAddr + fullLoops * vectorLength);
            } else if constexpr (IsSameType<T, half>::value) {
                AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    vregX, xAddr + fullLoops * vectorLength);
                AscendC::Reg::Cast<float, half, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(vregFloatX,
                                                                                                          vregX, mask);
            } else {
                AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    vregX, xAddr + fullLoops * vectorLength);
                AscendC::Reg::Cast<float, bfloat16_t, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                    vregFloatX, vregX, mask);
            }
            if constexpr (StaticBf16Bits) {
                AscendC::Reg::And(vregBitsAbs, (AscendC::Reg::RegTensor<uint32_t>&)vregX, vregBitsMask, mask);
                AscendC::Reg::Max<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(vregBitsMax, vregBitsMax, vregBitsAbs,
                                                                                  mask);
            } else if constexpr (ComputeMax) {
                AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, mask);
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                               vregFloatAbsT, mask);
            }
            if constexpr (WriteY) {
                AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, mask);
                if constexpr (IsSameType<U, hifloat8_t>::value) {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                        vregY, vregFloatY, mask);
                    AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + fullLoops * vectorLength,
                                                                                vregY, mask);
                } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                        vregY, vregFloatY, mask);
                    AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + fullLoops * vectorLength,
                                                                                vregY, mask);
                } else {
                    AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                        vregY, vregFloatY, mask);
                    AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + fullLoops * vectorLength,
                                                                                vregY, mask);
                }
            }
        }
    } // 非四路归约路径。

    if constexpr (StaticBf16Bits) {
        AscendC::Reg::Reduce<Reg::ReduceType::MAX>(vregBitsMax, vregBitsMax, maskAll);
        AscendC::Reg::ShiftLefts((AscendC::Reg::RegTensor<uint32_t>&)vregTileMaxFp32, vregBitsMax,
                                 static_cast<int16_t>(16), maskAll);
    }
    if constexpr (ComputeMax) {
        if constexpr (!StaticBf16Bits) {
            AscendC::Reg::Reduce<Reg::ReduceType::MAX>(vregTileMaxFp32, vregTileMaxFp32, maskAll);
        }
        AscendC::Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(maxAddr + groupIndex, vregTileMaxFp32,
                                                                                maskOne);
    }
}

// 双tile消融路径，保留原类型转换及逐元素计算顺序。
template <typename T, typename U, uint64_t RoundMode, bool WriteY, bool ComputeMax>
__simd_vf__ inline void GroupedQuantComputePairVf(__ubuf__ T* firstX, __ubuf__ T* secondX, __ubuf__ U* firstY,
                                                  __ubuf__ U* secondY, __ubuf__ float* maxAddr, float scaleValue,
                                                  uint32_t firstCount, uint32_t secondCount, int64_t groupIndex,
                                                  uint32_t vectorLength)
{
    AscendC::Reg::RegTensor<T> vregX;
    AscendC::Reg::RegTensor<float> vregFloatAbsT;
    AscendC::Reg::RegTensor<float> vregTileMaxFp32;
    constexpr bool StaticBf16Bits = WriteY && ComputeMax && IsSameType<T, bfloat16_t>::value;
    AscendC::Reg::RegTensor<uint32_t> vregBitsMax;
    AscendC::Reg::RegTensor<uint32_t> vregBitsMax1;
    AscendC::Reg::RegTensor<uint32_t> vregBitsAbs;
    AscendC::Reg::RegTensor<uint32_t> vregBitsMask;
    AscendC::Reg::RegTensor<float> vregFloatX;
    AscendC::Reg::RegTensor<float> vregS;
    AscendC::Reg::RegTensor<float> vregFloatY;
    AscendC::Reg::RegTensor<U> vregY;

    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<float>();
    uint32_t countOne = 1;
    AscendC::Reg::MaskReg maskOne = AscendC::Reg::UpdateMask<float>(countOne);

    if constexpr (ComputeMax) {
        // 广播加载前一 tile 写入的最大值以续接归约；前一 VF 存储先于本次向量加载，VF 内不执行标量 UB 访问。
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vregTileMaxFp32, maxAddr + groupIndex);
    }
    if constexpr (StaticBf16Bits) {
        // DIST_UNPACK_B16 将 BF16 数据放在 B32 通道低半部；前一非负最大值可精确表示为 BF16。
        AscendC::Reg::ShiftRights(vregBitsMax, (AscendC::Reg::RegTensor<uint32_t>&)vregTileMaxFp32,
                                  static_cast<int16_t>(16), maskAll);
        AscendC::Reg::Duplicate<uint32_t>(vregBitsMask, 0x7fff, maskAll);
    }
    if constexpr (WriteY) {
        AscendC::Reg::Duplicate<float>(vregS, scaleValue, mask);
    }

    // 系数广播、最大值初始化与最终横向归约由两个tile共用。
    for (uint16_t part = 0; part < 2; ++part) {
        __ubuf__ T* xAddr = part == 0 ? firstX : secondX;
        __ubuf__ U* outAddr = part == 0 ? firstY : secondY;
        const uint32_t dataCount = part == 0 ? firstCount : secondCount;
        if constexpr (ComputeMax && !WriteY && IsSameType<T, float>::value) {
            // FP32 首遍用四路累积打破 Max 串行依赖；整向量掩码移出循环，仅尾部使用精确掩码。
            uint32_t fullCount = vectorLength;
            AscendC::Reg::MaskReg maskFull = AscendC::Reg::UpdateMask<float>(fullCount);
            const uint16_t fullLoops = static_cast<uint16_t>(dataCount / vectorLength);
            uint32_t tailCount = dataCount % vectorLength;
            AscendC::Reg::RegTensor<float> vregAcc1;
            AscendC::Reg::RegTensor<float> vregAcc2;
            AscendC::Reg::RegTensor<float> vregAcc3;
            // 四路累积均从广播的组最大值开始。
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vregAcc1, maxAddr + groupIndex);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vregAcc2, maxAddr + groupIndex);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vregAcc3, maxAddr + groupIndex);

            const uint16_t unroll4 = (fullLoops / 4) * 4;
            for (uint16_t block = 0; block < unroll4; block += 4) {
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                                  xAddr + block * vectorLength);
                AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                               vregFloatAbsT, maskFull);
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                                  xAddr + (block + 1) * vectorLength);
                AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregAcc1, vregAcc1, vregFloatAbsT,
                                                                               maskFull);
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                                  xAddr + (block + 2) * vectorLength);
                AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregAcc2, vregAcc2, vregFloatAbsT,
                                                                               maskFull);
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                                  xAddr + (block + 3) * vectorLength);
                AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregAcc3, vregAcc3, vregFloatAbsT,
                                                                               maskFull);
            }
            // 剩余整向量使用单路累积。
            for (uint16_t i = unroll4; i < fullLoops; ++i) {
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX, xAddr + i * vectorLength);
                AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                               vregFloatAbsT, maskFull);
            }
            // 尾向量使用精确掩码。
            if (tailCount != 0) {
                mask = AscendC::Reg::UpdateMask<float>(tailCount);
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                                  xAddr + fullLoops * vectorLength);
                AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, mask);
                AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                               vregFloatAbsT, mask);
            }
            // 合并四路结果，再统一归约和存储。
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32, vregAcc1,
                                                                           maskAll);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregAcc2, vregAcc2, vregAcc3, maskAll);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32, vregAcc2,
                                                                           maskAll);
        } else {
            // 整向量掩码移出循环，尾向量使用精确掩码；此循环用于静态量化和动态第二遍的各类型 tile。
            const uint16_t fullLoops = static_cast<uint16_t>(dataCount / vectorLength);
            uint32_t tailCount = dataCount % vectorLength;
            uint32_t fullCount = vectorLength;
            AscendC::Reg::MaskReg maskFull = AscendC::Reg::UpdateMask<float>(fullCount);
            uint16_t firstSingleLoop = 0;
            if constexpr (WriteY && ComputeMax) {
                // 静态量化使用两条独立加载/计算链，使加载与计算重叠；每条最大值链交替推进，保留原类型转换和存储规则。
                AscendC::Reg::RegTensor<T> vregX1;
                AscendC::Reg::RegTensor<float> vregFloatX1;
                AscendC::Reg::RegTensor<float> vregFloatAbs1;
                AscendC::Reg::RegTensor<float> vregTileMaxFp32_1;
                AscendC::Reg::RegTensor<float> vregFloatY1;
                AscendC::Reg::RegTensor<U> vregY1;
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vregTileMaxFp32_1,
                                                                                     maxAddr + groupIndex);
                if constexpr (StaticBf16Bits) {
                    AscendC::Reg::ShiftRights(vregBitsMax1, (AscendC::Reg::RegTensor<uint32_t>&)vregTileMaxFp32_1,
                                              static_cast<int16_t>(16), maskAll);
                }
                const uint16_t pairedLoops = (fullLoops / 2) * 2;
                for (uint16_t i = 0; i < pairedLoops; i += 2) {
                    if constexpr (IsSameType<T, float>::value) {
                        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                                          xAddr + i * vectorLength);
                        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                            vregFloatX1, xAddr + (i + 1) * vectorLength);
                    } else if constexpr (IsSameType<T, half>::value) {
                        AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                            vregX, xAddr + i * vectorLength);
                        AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                            vregX1, xAddr + (i + 1) * vectorLength);
                        AscendC::Reg::Cast<float, half, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                            vregFloatX, vregX, maskFull);
                        AscendC::Reg::Cast<float, half, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                            vregFloatX1, vregX1, maskFull);
                    } else {
                        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                            vregX, xAddr + i * vectorLength);
                        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                            vregX1, xAddr + (i + 1) * vectorLength);
                        AscendC::Reg::Cast<float, bfloat16_t, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                            vregFloatX, vregX, maskFull);
                        AscendC::Reg::Cast<float, bfloat16_t, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                            vregFloatX1, vregX1, maskFull);
                    }
                    if constexpr (StaticBf16Bits) {
                        AscendC::Reg::And(vregBitsAbs, (AscendC::Reg::RegTensor<uint32_t>&)vregX, vregBitsMask,
                                          maskFull);
                        AscendC::Reg::Max<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(vregBitsMax, vregBitsMax,
                                                                                          vregBitsAbs, maskFull);
                        AscendC::Reg::And(vregBitsAbs, (AscendC::Reg::RegTensor<uint32_t>&)vregX1, vregBitsMask,
                                          maskFull);
                        AscendC::Reg::Max<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(vregBitsMax1, vregBitsMax1,
                                                                                          vregBitsAbs, maskFull);
                    } else {
                        AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
                        AscendC::Reg::Abs<float>(vregFloatAbs1, vregFloatX1, maskFull);
                        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                                       vregFloatAbsT, maskFull);
                        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(
                            vregTileMaxFp32_1, vregTileMaxFp32_1, vregFloatAbs1, maskFull);
                    }
                    AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, maskFull);
                    AscendC::Reg::Mul(vregFloatY1, vregFloatX1, vregS, maskFull);
                    if constexpr (IsSameType<U, hifloat8_t>::value) {
                        AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                            vregY, vregFloatY, maskFull);
                        AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                            vregY1, vregFloatY1, maskFull);
                    } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                        AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                            vregY, vregFloatY, maskFull);
                        AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                            vregY1, vregFloatY1, maskFull);
                    } else {
                        AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                            vregY, vregFloatY, maskFull);
                        AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                            vregY1, vregFloatY1, maskFull);
                    }
                    AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + i * vectorLength, vregY,
                                                                                maskFull);
                    AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + (i + 1) * vectorLength,
                                                                                vregY1, maskFull);
                }
                if constexpr (StaticBf16Bits) {
                    AscendC::Reg::Max<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(vregBitsMax, vregBitsMax,
                                                                                      vregBitsMax1, maskAll);
                } else {
                    AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                                   vregTileMaxFp32_1, maskAll);
                }
                firstSingleLoop = pairedLoops;
            }
            // 静态最多剩一个整向量；动态继续原循环。
            for (uint16_t i = firstSingleLoop; i < fullLoops; ++i) {
                if constexpr (IsSameType<T, float>::value) {
                    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                                      xAddr + i * vectorLength);
                } else if constexpr (IsSameType<T, half>::value) {
                    AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vregX,
                                                                                           xAddr + i * vectorLength);
                    AscendC::Reg::Cast<float, half, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                        vregFloatX, vregX, maskFull);
                } else {
                    AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                        vregX, xAddr + i * vectorLength);
                    AscendC::Reg::Cast<float, bfloat16_t, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                        vregFloatX, vregX, maskFull);
                }
                if constexpr (StaticBf16Bits) {
                    AscendC::Reg::And(vregBitsAbs, (AscendC::Reg::RegTensor<uint32_t>&)vregX, vregBitsMask, maskFull);
                    AscendC::Reg::Max<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(vregBitsMax, vregBitsMax,
                                                                                      vregBitsAbs, maskFull);
                } else if constexpr (ComputeMax) {
                    AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, maskFull);
                    AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                                   vregFloatAbsT, maskFull);
                }
                if constexpr (WriteY) {
                    AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, maskFull);
                    if constexpr (IsSameType<U, hifloat8_t>::value) {
                        AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                            vregY, vregFloatY, maskFull);
                        AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + i * vectorLength, vregY,
                                                                                    maskFull);
                    } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                        AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                            vregY, vregFloatY, maskFull);
                        AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + i * vectorLength, vregY,
                                                                                    maskFull);
                    } else {
                        AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                            vregY, vregFloatY, maskFull);
                        AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + i * vectorLength, vregY,
                                                                                    maskFull);
                    }
                }
            }
            if (tailCount != 0) {
                mask = AscendC::Reg::UpdateMask<float>(tailCount);
                if constexpr (IsSameType<T, float>::value) {
                    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloatX,
                                                                                      xAddr + fullLoops * vectorLength);
                } else if constexpr (IsSameType<T, half>::value) {
                    AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                        vregX, xAddr + fullLoops * vectorLength);
                    AscendC::Reg::Cast<float, half, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                        vregFloatX, vregX, mask);
                } else {
                    AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                        vregX, xAddr + fullLoops * vectorLength);
                    AscendC::Reg::Cast<float, bfloat16_t, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                        vregFloatX, vregX, mask);
                }
                if constexpr (StaticBf16Bits) {
                    AscendC::Reg::And(vregBitsAbs, (AscendC::Reg::RegTensor<uint32_t>&)vregX, vregBitsMask, mask);
                    AscendC::Reg::Max<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(vregBitsMax, vregBitsMax,
                                                                                      vregBitsAbs, mask);
                } else if constexpr (ComputeMax) {
                    AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, mask);
                    AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMaxFp32, vregTileMaxFp32,
                                                                                   vregFloatAbsT, mask);
                }
                if constexpr (WriteY) {
                    AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, mask);
                    if constexpr (IsSameType<U, hifloat8_t>::value) {
                        AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                            vregY, vregFloatY, mask);
                        AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + fullLoops * vectorLength,
                                                                                    vregY, mask);
                    } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                        AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                            vregY, vregFloatY, mask);
                        AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + fullLoops * vectorLength,
                                                                                    vregY, mask);
                    } else {
                        AscendC::Reg::Cast<U, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                            vregY, vregFloatY, mask);
                        AscendC::Reg::StoreAlign<U, Reg::StoreDist::DIST_PACK4_B32>(outAddr + fullLoops * vectorLength,
                                                                                    vregY, mask);
                    }
                }
            }
        } // 非四路归约路径。
    }

    if constexpr (StaticBf16Bits) {
        AscendC::Reg::Reduce<Reg::ReduceType::MAX>(vregBitsMax, vregBitsMax, maskAll);
        AscendC::Reg::ShiftLefts((AscendC::Reg::RegTensor<uint32_t>&)vregTileMaxFp32, vregBitsMax,
                                 static_cast<int16_t>(16), maskAll);
    }
    if constexpr (ComputeMax) {
        if constexpr (!StaticBf16Bits) {
            AscendC::Reg::Reduce<Reg::ReduceType::MAX>(vregTileMaxFp32, vregTileMaxFp32, maskAll);
        }
        AscendC::Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(maxAddr + groupIndex, vregTileMaxFp32,
                                                                                maskOne);
    }
}

__simd_vf__ inline void GroupedQuantBf16TileMaxVf(__ubuf__ uint16_t* xAddr, __ubuf__ uint16_t* tileMaxAddr,
                                                  uint32_t dataCount, uint32_t tileMaxCount, uint32_t vectorLengthB16)
{
    const uint16_t loopNum = (dataCount + vectorLengthB16 - 1) / vectorLengthB16;

    AscendC::Reg::RegTensor<uint16_t> vregInput;
    AscendC::Reg::RegTensor<uint16_t> vregAbs;
    AscendC::Reg::RegTensor<uint16_t> vregAbsMask;
    AscendC::Reg::RegTensor<uint16_t> vregTileMax0;
    AscendC::Reg::RegTensor<uint16_t> vregTileMax1;
    AscendC::Reg::RegTensor<uint16_t> vregTileMax2;
    AscendC::Reg::RegTensor<uint16_t> vregTileMax3;
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<uint16_t>();
    AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<uint16_t>();
    uint32_t fullCount = vectorLengthB16;
    AscendC::Reg::MaskReg maskFull = AscendC::Reg::UpdateMask<uint16_t>(fullCount);
    uint32_t one = 1;
    AscendC::Reg::MaskReg maskOne = AscendC::Reg::UpdateMask<uint16_t>(one);

    AscendC::Reg::Duplicate<uint16_t>(vregAbsMask, BF16_ABS_MASK, maskAll);
    AscendC::Reg::Duplicate<uint16_t>(vregTileMax0, 0, maskAll);
    AscendC::Reg::Duplicate<uint16_t>(vregTileMax1, 0, maskAll);
    AscendC::Reg::Duplicate<uint16_t>(vregTileMax2, 0, maskAll);
    AscendC::Reg::Duplicate<uint16_t>(vregTileMax3, 0, maskAll);
    uint16_t fullLoopNum = ((dataCount / vectorLengthB16) / 4) * 4;
    for (uint16_t block = 0; block < fullLoopNum; block += 4) {
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput,
                                                                             xAddr + block * vectorLengthB16);
        AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, maskFull);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax0, vregTileMax0, vregAbs,
                                                                          maskFull);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput,
                                                                             xAddr + (block + 1) * vectorLengthB16);
        AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, maskFull);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax1, vregTileMax1, vregAbs,
                                                                          maskFull);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput,
                                                                             xAddr + (block + 2) * vectorLengthB16);
        AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, maskFull);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax2, vregTileMax2, vregAbs,
                                                                          maskFull);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput,
                                                                             xAddr + (block + 3) * vectorLengthB16);
        AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, maskFull);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax3, vregTileMax3, vregAbs,
                                                                          maskFull);
    }
    uint16_t tailStart = fullLoopNum;
    for (uint16_t i = tailStart; i < loopNum; ++i) {
        // 最多剩三个整向量和一个尾向量；尾部必须使用精确掩码，防止 UB 旧填充值参与最大值计算。
        uint32_t remaining = static_cast<uint32_t>(dataCount - i * vectorLengthB16);
        mask = AscendC::Reg::UpdateMask<uint16_t>(remaining);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput, xAddr + i * vectorLengthB16);
        AscendC::Reg::And(vregAbs, vregInput, vregAbsMask, mask);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax0, vregTileMax0, vregAbs, mask);
    }

    AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax0, vregTileMax0, vregTileMax1,
                                                                      maskAll);
    AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax2, vregTileMax2, vregTileMax3,
                                                                      maskAll);
    AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax0, vregTileMax0, vregTileMax2,
                                                                      maskAll);
    AscendC::Reg::Reduce<Reg::ReduceType::MAX>(vregTileMax0, vregTileMax0, maskAll);
    AscendC::Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(tileMaxAddr + tileMaxCount, vregTileMax0,
                                                                               maskOne);
}

template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantBf16GroupMaxVf(__ubuf__ uint16_t* tileMaxAddr, __ubuf__ float* groupMaxAddr,
                                                   uint32_t count, uint32_t vectorLengthB16)
{
    AscendC::Reg::RegTensor<uint16_t> vregInput;
    AscendC::Reg::RegTensor<uint16_t> vregTileMax;
    AscendC::Reg::RegTensor<bfloat16_t> vregTileMaxBf16;
    AscendC::Reg::RegTensor<float> vregTileMaxFp32;
    AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<uint16_t>();
    AscendC::Reg::MaskReg tileMask = AscendC::Reg::CreateMask<uint16_t>();
    uint32_t one = 1;
    AscendC::Reg::MaskReg maskOne = AscendC::Reg::UpdateMask<float>(one);
    const uint16_t loopNum = static_cast<uint16_t>((count + vectorLengthB16 - 1) / vectorLengthB16);
    AscendC::Reg::Duplicate<uint16_t>(vregTileMax, 0, maskAll);
    for (uint16_t i = 0; i < loopNum; ++i) {
        uint32_t remaining = count - i * vectorLengthB16;
        tileMask = AscendC::Reg::UpdateMask<uint16_t>(remaining);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::LoadDist::DIST_NORM>(vregInput,
                                                                             tileMaxAddr + i * vectorLengthB16);
        AscendC::Reg::Max<uint16_t, AscendC::Reg::MaskMergeMode::MERGING>(vregTileMax, vregTileMax, vregInput,
                                                                          tileMask);
    }
    AscendC::Reg::Reduce<Reg::ReduceType::MAX>(vregTileMax, vregTileMax, maskAll);
    vregTileMaxBf16 = (AscendC::Reg::RegTensor<bfloat16_t>&)vregTileMax;
    AscendC::Reg::Cast<float, bfloat16_t, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
        vregTileMaxFp32, vregTileMaxBf16, maskOne);
    AscendC::Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(groupMaxAddr, vregTileMaxFp32, maskOne);
}

__simd_vf__ inline void GroupedQuantMergeSingleGroupVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                       uint32_t count, uint32_t vectorLength)
{
    AscendC::Reg::RegTensor<float> vregMax;
    AscendC::Reg::RegTensor<float> vregPart;
    AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::Duplicate<float>(vregMax, 0.0f, maskAll);
    uint16_t loops = (count + vectorLength - 1) / vectorLength;
    for (uint16_t i = 0; i < loops; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(count);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregPart, groupMaxAddr + i * vectorLength);
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vregMax, vregMax, vregPart, mask);
    }
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(vregMax, vregMax, maskAll);
    uint32_t one = 1;
    AscendC::Reg::MaskReg maskOne = AscendC::Reg::UpdateMask<float>(one);
    AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(mergedAddr, vregMax, maskOne);
}

__simd_vf__ inline void GroupedQuantMergeScaleVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                 uint32_t numGroups, uint16_t actualCoreNum, int64_t groupStride,
                                                 uint32_t vectorLength)
{
    AscendC::Reg::RegTensor<float> vregMax;
    AscendC::Reg::RegTensor<float> vregMax1;
    AscendC::Reg::RegTensor<float> vregMax2;
    AscendC::Reg::RegTensor<float> vregMax3;
    AscendC::Reg::RegTensor<float> vregPart;
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    uint32_t count = numGroups;
    uint16_t loops = (numGroups + vectorLength - 1) / vectorLength;
    for (uint16_t i = 0; i < loops; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(count);
        AscendC::Reg::Duplicate<float>(vregMax, 0.0f, mask);
        AscendC::Reg::Duplicate<float>(vregMax1, 0.0f, mask);
        AscendC::Reg::Duplicate<float>(vregMax2, 0.0f, mask);
        AscendC::Reg::Duplicate<float>(vregMax3, 0.0f, mask);
        uint16_t fullCoreNum = (actualCoreNum / 4) * 4;
        for (uint16_t core = 0; core < fullCoreNum; core += 4) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregPart, groupMaxAddr + core * groupStride + i * vectorLength);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregPart, mask);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregPart, groupMaxAddr + (core + 1) * groupStride + i * vectorLength);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax1, vregMax1, vregPart, mask);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregPart, groupMaxAddr + (core + 2) * groupStride + i * vectorLength);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax2, vregMax2, vregPart, mask);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregPart, groupMaxAddr + (core + 3) * groupStride + i * vectorLength);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax3, vregMax3, vregPart, mask);
        }
        for (uint16_t core = fullCoreNum; core < actualCoreNum; ++core) {
            // VF 内不增加运行时分支；最多三个剩余核使用单链归约，Max 满足结合律。
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregPart, groupMaxAddr + core * groupStride + i * vectorLength);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregPart, mask);
        }
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregMax1, mask);
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax2, vregMax2, vregMax3, mask);
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregMax2, mask);
        AscendC::Reg::StoreAlign<float>(mergedAddr + i * vectorLength, vregMax, mask);
    }
}

__simd_vf__ inline void GroupedQuantMergeAmaxVf(__ubuf__ float* groupMaxAddr, __ubuf__ float* mergedAddr,
                                                uint32_t numGroups, uint16_t actualCoreNum, int64_t groupStride,
                                                uint32_t vectorLength)
{
    AscendC::Reg::RegTensor<float> vregMax;
    AscendC::Reg::RegTensor<float> vregPart;
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    uint32_t count = numGroups;
    uint16_t loops = (numGroups + vectorLength - 1) / vectorLength;
    for (uint16_t i = 0; i < loops; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(count);
        AscendC::Reg::Duplicate<float>(vregMax, 0.0f, mask);
        for (uint16_t core = 0; core < actualCoreNum; ++core) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                vregPart, groupMaxAddr + core * groupStride + i * vectorLength);
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregMax, vregMax, vregPart, mask);
        }
        AscendC::Reg::StoreAlign<float>(mergedAddr + i * vectorLength, vregMax, mask);
    }
}

template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantCastAmaxVf(__ubuf__ float* mergedAddr, __ubuf__ T* amaxAddr, uint32_t numGroups,
                                               uint32_t vectorLength)
{
    AscendC::Reg::RegTensor<float> vregFloat;
    AscendC::Reg::RegTensor<T> vregOut;
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg maskU8 = AscendC::Reg::CreateMask<uint8_t>();
    uint32_t count = numGroups;
    uint16_t vfLoopNum = (numGroups + vectorLength - 1) / vectorLength;
    for (uint16_t i = 0; i < vfLoopNum; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(count);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregFloat, mergedAddr + i * vectorLength);
        if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
            AscendC::Reg::Cast<T, float, QuantMaxV2Base<T, U, RoundMode>::CAST_TRAIT_FP32_TO_X_DETYPE>(
                vregOut, vregFloat, maskU8);
            AscendC::Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(amaxAddr + i * vectorLength, vregOut, mask);
        } else {
            AscendC::Reg::StoreAlign<T>(amaxAddr + i * vectorLength, vregFloat, mask);
        }
    }
}

template <typename T, typename U, uint64_t RoundMode>
__simd_vf__ inline void GroupedQuantEmitYScaleVf(__ubuf__ float* amaxAddr, __ubuf__ float* yScaleAddr,
                                                 uint32_t numGroups, float invDstTypeMax, uint32_t vectorLength)
{
    AscendC::Reg::RegTensor<float> vregAmax;
    AscendC::Reg::RegTensor<float> vregScale;
    AscendC::Reg::RegTensor<float> vregZero;
    AscendC::Reg::RegTensor<float> vregInv;
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<float>();
    AscendC::Reg::Duplicate<float>(vregZero, 0.0f, maskAll);
    AscendC::Reg::Duplicate<float>(vregInv, invDstTypeMax, maskAll);
    const uint16_t loops = static_cast<uint16_t>((numGroups + vectorLength - 1) / vectorLength);
    for (uint16_t i = 0; i < loops; ++i) {
        // 逐轮更新剩余数量，保持尾掩码精确；固定数量会使最后一块读取越过 groupStride 填充区。
        uint32_t remaining = numGroups - i * vectorLength;
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(vregAmax, amaxAddr + i * vectorLength);
        AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::ZEROING>(vregAmax, vregAmax, vregZero, mask);
        AscendC::Reg::Mul(vregScale, vregAmax, vregInv, mask);
        AscendC::Reg::StoreAlign<float>(yScaleAddr + i * vectorLength, vregScale, mask);
    }
}

} // namespace NsQuantMaxV2
#endif // QUANT_MAX_V2_VF_H
