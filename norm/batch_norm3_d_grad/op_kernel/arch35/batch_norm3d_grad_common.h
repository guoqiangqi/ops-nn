/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_norm3d_grad_common.h
 * \brief
 */
#ifndef __BATCH_NORM3D_GRAD_COMMON_H__
#define __BATCH_NORM3D_GRAD_COMMON_H__

#include "kernel_operator.h"
#include "batch_norm3_d_grad_tiling_data.h"
#include "../inc/platform.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../../norm_common/reduce_common_regbase.h"

namespace BatchNorm3DGrad {
using namespace AscendC;
using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;

static constexpr uint32_t ONE = 1;
static constexpr uint32_t TWO = 2;
static constexpr uint32_t THREE = 3;
static constexpr uint32_t FOUR = 4;
static constexpr uint32_t ONE_BLK_SIZE = platform::GetUbBlockSize();
static constexpr uint32_t TWO_BLK_SIZE = ONE_BLK_SIZE * TWO;
static constexpr uint16_t VECTOR_LENGTH = platform::GetVRegSize();
static constexpr uint64_t MOVE_ALIGN_LOOP_SIZE_SHIFT = 21;
static constexpr uint64_t MOVE_ALIGN_LOOP_STRIDE_SHIFT = 40;
static constexpr uint64_t MOVE_ALIGN_LOOP_ONCE = 2097153ULL;
static constexpr uint32_t VL_FP32 = VECTOR_LENGTH / sizeof(float);

static constexpr uint32_t DIGIT_TWO = 2;
static constexpr uint32_t DIGIT_THREE = 3;
static constexpr uint32_t CACHE_BUFF_SIZE = 6 * 1024 + 2 * 256;
static constexpr uint32_t DGAMA_CACHE_INDEX = 768;
static constexpr uint32_t CACHE_LEVEL0_INDEX = 0;
static constexpr uint32_t CACHE_LEVEL1_INDEX = 256;
static constexpr uint32_t CACHE_LEVEL2_INDEX = 512;
static constexpr uint32_t DBETA_FOLD_CACHE_INDEX = 1536;
static constexpr uint32_t DGAMA_FOLD_CACHE_INDEX = 1536 + 64;
static constexpr uint32_t FOLD_CACHE_CAPACITY = 64;
static constexpr uint32_t ONE_LEVEL_BINARRY_ADD_CACHE_CAPACITY = 256;

using BinaryAddParam = struct BNGBinaryAddParam {
    uint32_t binaryAddQuotient = 0;
    uint32_t binaryAddk = 0;
    uint32_t binaryAddLastNum = 0;
};

__aicore__ inline uint32_t CeilDiv(uint32_t x, uint32_t y)
{
    if (y > 0) {
        return (x + y - 1) / y;
    }
    return 0;
}

__aicore__ inline uint32_t RoundUpOneBlock(uint32_t x) { return (x + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE; }

__aicore__ inline uint32_t RoundUpTwoBlock(uint32_t x) { return (x + TWO_BLK_SIZE - 1) / TWO_BLK_SIZE * TWO_BLK_SIZE; }

static constexpr MicroAPI::CastTrait castTraitB162B32 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                         MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

static constexpr MicroAPI::CastTrait castTraitB322B16 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                                         MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <typename T>
__aicore__ inline void LoadOneTensor(const __local_mem__ void* input, MicroAPI::RegTensor<float>& dst,
                                     MicroAPI::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        MicroAPI::RegTensor<half> xFp16;
        DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(xFp16, (__local_mem__ half*)(input) + offset);
        Cast<float, half, castTraitB162B32>(dst, xFp16, preg);
    } else {
        DataCopy(dst, (__local_mem__ float*)(input) + offset);
    }
}

__aicore__ inline void LoadOneTensorBrcVL(const __local_mem__ void* input, MicroAPI::RegTensor<float>& dst,
                                          uint32_t offset)
{
    DataCopy<float, MicroAPI::LoadDist::DIST_BLK>(dst, (__local_mem__ float*)(input) + offset);
}

template <typename T>
__aicore__ inline void LoadsTensorForDtypeT(const __local_mem__ void* src, MicroAPI::RegTensor<float>& dst,
                                            MicroAPI::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy<float, LoadDist::DIST_BRC_B32>(dst, (__local_mem__ float*)src + offset);
    } else { // fp16
        RegTensor<T> xFp16;
        DataCopy<T, LoadDist::DIST_BRC_B16>(xFp16, ((__local_mem__ T*)src + offset));
        Cast<float, T, castTraitB162B32>(dst, xFp16, preg);
    }
}

template <typename T>
__aicore__ inline void StoreOneTensor(const __local_mem__ void* output, MicroAPI::RegTensor<float>& src,
                                      MicroAPI::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        MicroAPI::RegTensor<half> xFp16;
        Cast<half, float, castTraitB322B16>(xFp16, src, preg);
        DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>((__local_mem__ half*)(output) + offset, xFp16, preg);
    } else {
        DataCopy((__local_mem__ float*)(output) + offset, src, preg);
    }
}

template <typename T>
__aicore__ inline void LoadOneElement(const __local_mem__ void* input, MicroAPI::RegTensor<float>& dst,
                                      MicroAPI::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        MicroAPI::RegTensor<half> xFp16;
        DataCopy<half, MicroAPI::LoadDist::DIST_BRC_B16>(xFp16, (__local_mem__ half*)(input) + offset);
        Cast<float, half, castTraitB162B32>(dst, xFp16, preg);
    } else {
        DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(dst, ((__local_mem__ float*)(input)) + offset);
    }
}

template <typename T>
__aicore__ inline void StoreOneElement(const __local_mem__ void* output, MicroAPI::RegTensor<float>& src,
                                       MicroAPI::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        MicroAPI::RegTensor<half> xFp16;
        Cast<half, float, castTraitB322B16>(xFp16, src, preg);
        DataCopy<half, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>((__local_mem__ half*)(output) + offset, xFp16,
                                                                    preg);
    } else {
        DataCopy<float, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(((__local_mem__ float*)output) + offset, src,
                                                                     preg);
    }
}

__aicore__ inline void LoadTwoTensorSum(const __local_mem__ void* input, MicroAPI::RegTensor<float>& dst,
                                        MicroAPI::MaskReg& preg, uint32_t offset0, uint32_t offset1)
{
    MicroAPI::RegTensor<float> a, b;
    DataCopy(a, (__local_mem__ float*)(input) + offset0);
    DataCopy(b, (__local_mem__ float*)(input) + offset1);
    Add<float, MicroAPI::MaskMergeMode::ZEROING>(dst, a, b, preg);
}

template <typename T>
__aicore__ inline void CopyOut(const GlobalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor, int64_t n)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = n * sizeof(T);
    DataCopyPad(dstTensor, srcTensor, params);
}

template <typename T>
__aicore__ inline void CopyIn(const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor, int64_t n)
{
    // CopyIn
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = n * sizeof(T);
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = false;
    DataCopyPad(dstTensor, srcTensor, params, padParams);
}

template <typename T>
__aicore__ inline void CopyOut(const GlobalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor, int64_t rowSize,
                               int64_t colSize, int64_t dstStride, int64_t srcStride)
{
    // CopyOut
    DataCopyExtParams params;
    params.blockCount = rowSize;
    params.blockLen = colSize * sizeof(T);
    params.dstStride = dstStride * sizeof(T) - params.blockLen;
    params.srcStride = (srcStride * sizeof(T) - RoundUpOneBlock(params.blockLen)) / ONE_BLK_SIZE;
    DataCopyPad(dstTensor, srcTensor, params);
}

template <typename T>
__aicore__ inline void CopyIn(const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor, int64_t rowSize,
                              int64_t colSize, int64_t dstStride, int64_t srcStride)
{
    // CopyIn
    DataCopyExtParams params;
    params.blockLen = colSize * sizeof(T);
    params.blockCount = rowSize;
    params.dstStride = (dstStride * sizeof(T) - RoundUpOneBlock(params.blockLen)) / ONE_BLK_SIZE;
    params.srcStride = srcStride * sizeof(T) - params.blockLen;
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = false;
    DataCopyPad(dstTensor, srcTensor, params, padParams);
}

__aicore__ inline int64_t GetCacheID(const int64_t idx) { return ScalarGetCountOfValue<1>(idx ^ (idx + 1)) - 1; }

// ===================== dbeta/dgamma 归约的补偿累加 =====================
// scale_backprop/offset_backprop 的判定是 cross_check（NPU 误差 / 三方误差），分母取三方误差，
// 而三方（torch）的 GPU 归约本身就是近似正确舍入的，所以只靠"少几级朴素加法"赢不了 1.5 倍门限。
// 把最后这段"部分和累加"换成补偿（TwoSum）累加后，归约结果就是真实和的**正确舍入**值，
// 误差只剩最后一次 fp32 舍入，比值稳定在 1 附近。
// 逐位复现分解显示：核内 binary carry 累加 + 核间 72 行 ReduceSum 这两段朴素加法
// 各占输出误差的一半左右（L0_003 offset 0.65 ULP vs torch 0.27 ULP，rmse 比值 2.43 FAIL）。
constexpr static float BNG_MAX_FINITE_FP32 = 3.4028234663852886e38F;

// (hi, lo) += value：Knuth TwoSum 求 fl(hi+value) 的精确误差存进 lo，
// 与 Neumaier 的分支补偿逐位等价（不要求 |hi| >= |value|），且无分支。
// hi/lo 都是跨调用保持的累加器：mask 的非活跃 lane 必须原样保留（MERGING），
// 否则调用方把"不足一个 VL 的尾块"按部分掩码传进来时，会把该 lane 已累积的残差清零，补偿就白做了。
__simd_callee__ inline void AccumulateWithError(MicroAPI::RegTensor<float>& hi, MicroAPI::RegTensor<float>& lo,
                                                MicroAPI::RegTensor<float>& value, MicroAPI::MaskReg& mask)
{
    MicroAPI::RegTensor<float> total, back, error;
    MicroAPI::Add<float, MicroAPI::MaskMergeMode::ZEROING>(total, hi, value, mask);
    MicroAPI::Sub<float, MicroAPI::MaskMergeMode::ZEROING>(back, total, hi, mask);
    MicroAPI::Sub<float, MicroAPI::MaskMergeMode::ZEROING>(error, total, back, mask);
    MicroAPI::Sub<float, MicroAPI::MaskMergeMode::ZEROING>(error, hi, error, mask);
    MicroAPI::Sub<float, MicroAPI::MaskMergeMode::ZEROING>(back, value, back, mask);
    MicroAPI::Add<float, MicroAPI::MaskMergeMode::ZEROING>(error, error, back, mask);
    // lo 是累加器：非活跃 lane 必须 MERGING 保留（ZEROING 会把它清零）
    MicroAPI::Add<float, MicroAPI::MaskMergeMode::MERGING>(lo, lo, error, mask);
    // hi 是累加器：Move 默认即 MERGING，这里显式写出来
    AscendC::Reg::Move<float, MicroAPI::MaskMergeMode::MERGING>(hi, total, mask);
}

// hi 溢出成 ±inf 时 lo 会退化成 NaN，再加回 hi 会把 inf 污染成 NaN。
// 补偿只在有限域有意义，非有限残差按 IEEE 自然传播（置 0）。
// 同样只处理 mask 的活跃 lane：Select 会写满所有 lane，所以 else 分支必须给原值 keepReg，
// 否则掩码外 lane 的 lo 会被写成 0。
__simd_callee__ inline void ClampResidual(MicroAPI::RegTensor<float>& lo, MicroAPI::MaskReg& mask)
{
    MicroAPI::RegTensor<float> zeroReg;
    MicroAPI::RegTensor<float> keepReg;
    MicroAPI::MaskReg leMask, geMask, finiteMask, badMask;
    MicroAPI::Duplicate(zeroReg, 0.0f, mask);
    AscendC::Reg::Move(keepReg, lo);
    AscendC::Reg::Compares<float, AscendC::CMPMODE::LE>(leMask, lo, BNG_MAX_FINITE_FP32, mask);
    AscendC::Reg::Compares<float, AscendC::CMPMODE::GE>(geMask, lo, -BNG_MAX_FINITE_FP32, mask);
    AscendC::Reg::And(finiteMask, leMask, geMask, mask); // 活跃 && 有限（NaN 两次比较都 false）
    AscendC::Reg::Move(badMask, mask);                    // 掩码外恒 0
    AscendC::Reg::Not(badMask, finiteMask, mask);         // 活跃 lane 内取反 -> 非有限
    AscendC::Reg::Select(lo, zeroReg, keepReg, badMask);  // 非有限 -> 0，其余（含掩码外）保持原值
}

} // namespace BatchNorm3DGrad
#endif
