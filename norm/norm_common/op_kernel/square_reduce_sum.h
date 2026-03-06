/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file square_reduce_sum.h
 * \brief Square Reduce Sum common compute primitives for Norm operators
 */
#ifndef NORM_COMMON_SQUARE_REDUCE_SUM_H
#define NORM_COMMON_SQUARE_REDUCE_SUM_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace NormCommon {
using namespace AscendC;
using namespace AscendC::MicroAPI;
using AscendC::MicroAPI::CreateMask;
using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::StoreDist;
using AscendC::MicroAPI::UpdateMask;

constexpr int32_t VL_SIZE = 256;
constexpr int32_t VL_FP32 = (VL_SIZE / static_cast<int32_t>(sizeof(float)));
constexpr int32_t BLK_B32 = 32;

namespace SquareReduceSum {

__aicore__ inline void SquareReduceSumLessThanVL(
    __local_mem__ float* srcData, __local_mem__ float* dstReduce, uint32_t rowCount, uint32_t colAlign, uint32_t colNum)
{
    uint32_t sreg0 = colNum;
    MaskReg pregLoop = UpdateMask<float>(sreg0);
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

    __VEC_SCOPE__()
    {
        RegTensor<float> x;
        RegTensor<float> vMean;
        RegTensor<float> onesReg;
        Duplicate(onesReg, float(1.0), pregOne);

        for (uint32_t i = 0; i < rowCount; i++) {
            LoadTensorForDtypeTIn<float>(srcData, x, pregLoop, i * colAlign);
            Mul(x, x, x, pregLoop);
            ReduceSum(vMean, x, pregLoop);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstReduce + i, vMean, pregOne);
        }
    }
}

__aicore__ inline void SquareReduceSumLessThanTwoVL(
    __local_mem__ float* srcData, __local_mem__ float* dstReduce, uint32_t rowCount, uint32_t colAlign, uint32_t colNum)
{
    uint32_t tailLen = colNum - VL_FP32;
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregTail = UpdateMask<float>(tailLen);

    __VEC_SCOPE__()
    {
        RegTensor<float> x;
        RegTensor<float> xFold;
        RegTensor<float> sumReg;
        RegTensor<float> vMean;
        RegTensor<float> onesReg;
        Duplicate(onesReg, float(1.0), pregOne);

        for (uint32_t i = 0; i < rowCount; ++i) {
            LoadTensorForDtypeTIn<float>(srcData, x, pregFull, i * colAlign);
            LoadTensorForDtypeTIn<float>(srcData + VL_FP32, xFold, pregTail, i * colAlign);
            Mul(x, x, x, pregFull);
            Mul(xFold, xFold, xFold, pregTail);
            ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, static_cast<int16_t>(0), pregTail);
            Add(sumReg, x, xFold, pregFull);
            ReduceSum(vMean, sumReg, pregFull);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstReduce + i, vMean, pregOne);
        }
    }
}

template <int32_t LAST_LOOP_NUMS>
__aicore__ inline void SquareReduceSumCommon(
    __local_mem__ float* srcData, __local_mem__ float* dstReduce, __local_mem__ float* tmpBuf, uint32_t rowCount,
    uint32_t colAlign, uint32_t colNum, uint32_t binaryAddQuotient)
{
    uint16_t binaryAddQuotientLoop = (binaryAddQuotient + VL_FP32 - 1) / VL_FP32;
    uint32_t lastBinaryAddNum = binaryAddQuotient / VL_FP32;
    uint32_t lastBinaryAddNumAlign = (binaryAddQuotientLoop + BLK_B32 - 1) / BLK_B32 * BLK_B32;

    uint32_t binaryAddRemainder = colNum - binaryAddQuotient;
    uint16_t binaryAddRemainderCeilLoop = (binaryAddRemainder + VL_FP32 - 1) / VL_FP32;
    uint16_t binaryAddRemainderFloorLoop = binaryAddRemainder / VL_FP32;

    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregLoop;

    __VEC_SCOPE__()
    {
        RegTensor<float> x;
        RegTensor<float> xFold;
        RegTensor<float> sumReg;
        RegTensor<float> vMean;
        RegTensor<float> onesReg;
        Duplicate(onesReg, float(1.0), pregOne);

        for (uint32_t i = 0; i < rowCount; ++i) {
            uint32_t baseOffset = i * colAlign;
            for (uint16_t r = 0; r < binaryAddRemainderFloorLoop; ++r) {
                uint32_t offset = r * VL_FP32 + baseOffset;
                LoadTensorForDtypeTIn<float>(srcData, x, pregFull, offset);
                LoadTensorForDtypeTIn<float>(srcData + binaryAddQuotient, xFold, pregFull, offset);
                Mul(x, x, x, pregFull);
                Mul(xFold, xFold, xFold, pregFull);
                Add(sumReg, x, xFold, pregFull);
                ReduceSum(vMean, sumReg, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpBuf + static_cast<uint32_t>(i * lastBinaryAddNumAlign + r), vMean, pregOne);
            }
            uint32_t sregRemainder = binaryAddRemainder - binaryAddRemainderFloorLoop * VL_FP32;
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddRemainderCeilLoop - binaryAddRemainderFloorLoop);
                 r++) {
                uint16_t offset = baseOffset;
                pregLoop = UpdateMask<float>(sregRemainder);
                LoadTensorForDtypeTIn<float>(srcData + binaryAddRemainderFloorLoop * VL_FP32, x, pregFull, offset);
                LoadTensorForDtypeTIn<float>(
                    srcData + binaryAddRemainderFloorLoop * VL_FP32 + binaryAddQuotient, xFold, pregLoop, offset);
                Mul(x, x, x, pregFull);
                Mul(xFold, xFold, xFold, pregLoop);
                ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, static_cast<int16_t>(0), pregLoop);
                Add(sumReg, x, xFold, pregFull);
                ReduceSum(vMean, sumReg, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpBuf + static_cast<uint32_t>(i * lastBinaryAddNumAlign + binaryAddRemainderFloorLoop), vMean,
                    pregOne);
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop); r++) {
                uint32_t offset = r * VL_FP32 + baseOffset;
                LoadTensorForDtypeTIn<float>(srcData + binaryAddRemainderCeilLoop * VL_FP32, x, pregFull, offset);
                Mul(x, x, x, pregFull);
                ReduceSum(vMean, x, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpBuf + static_cast<uint32_t>(i * lastBinaryAddNumAlign + binaryAddRemainderCeilLoop + r), vMean,
                    pregOne);
            }
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        if constexpr (LAST_LOOP_NUMS == 1) {
            MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
            for (uint32_t i = 0; i < rowCount; ++i) {
                DataCopy(x, tmpBuf + static_cast<uint32_t>(i * lastBinaryAddNumAlign));
                ReduceSum(vMean, x, pregLast);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstReduce + i, vMean, pregOne);
            }
        } else if constexpr (LAST_LOOP_NUMS == 2) {
            lastBinaryAddNum -= VL_FP32;
            MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
            for (uint32_t i = 0; i < rowCount; ++i) {
                DataCopy(x, tmpBuf + static_cast<uint32_t>(i * lastBinaryAddNumAlign));
                DataCopy(xFold, tmpBuf + static_cast<uint32_t>(i * lastBinaryAddNumAlign + VL_FP32));
                ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, static_cast<int16_t>(0), pregLast);
                Add(sumReg, x, xFold, pregFull);
                ReduceSum(vMean, sumReg, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstReduce + i, vMean, pregOne);
            }
        }
    }
}

__aicore__ inline void SquareReduceSumSingleRowLessThanVL(
    __local_mem__ float* srcData, __local_mem__ float* dstReduce, uint32_t colNum)
{
    uint32_t sreg0 = colNum;
    MaskReg pregLoop = UpdateMask<float>(sreg0);
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

    __VEC_SCOPE__()
    {
        RegTensor<float> x;
        RegTensor<float> vMean;
        RegTensor<float> onesReg;
        Duplicate(onesReg, float(1.0), pregOne);

        LoadTensorForDtypeTIn<float>(srcData, x, pregLoop, 0);
        Mul(x, x, x, pregLoop);
        ReduceSum(vMean, x, pregLoop);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstReduce, vMean, pregOne);
    }
}

__aicore__ inline void SquareReduceSumSingleRowLessThanTwoVL(
    __local_mem__ float* srcData, __local_mem__ float* dstReduce, uint32_t colNum)
{
    uint32_t tailLen = colNum - VL_FP32;
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregTail = UpdateMask<float>(tailLen);

    __VEC_SCOPE__()
    {
        RegTensor<float> x;
        RegTensor<float> xFold;
        RegTensor<float> sumReg;
        RegTensor<float> vMean;
        RegTensor<float> onesReg;
        Duplicate(onesReg, float(1.0), pregOne);

        LoadTensorForDtypeTIn<float>(srcData, x, pregFull, 0);
        LoadTensorForDtypeTIn<float>(srcData + VL_FP32, xFold, pregTail, 0);
        ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, static_cast<int16_t>(0), pregTail);
        Add(sumReg, x, xFold, pregFull);
        ReduceSum(vMean, sumReg, pregFull);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstReduce, vMean, pregOne);
    }
}

template <int32_t LAST_LOOP_NUMS>
__aicore__ inline void SquareReduceSumSingleRowCommon(
    __local_mem__ float* srcData, __local_mem__ float* dstReduce, __local_mem__ float* tmpBuf, uint32_t colNum,
    uint32_t binaryAddQuotient)
{
    uint16_t binaryAddQuotientLoop = (binaryAddQuotient + VL_FP32 - 1) / VL_FP32;
    uint32_t lastBinaryAddNum = binaryAddQuotient / VL_FP32;

    uint32_t binaryAddRemainder = colNum - binaryAddQuotient;
    uint16_t binaryAddRemainderCeilLoop = (binaryAddRemainder + VL_FP32 - 1) / VL_FP32;
    uint16_t binaryAddRemainderFloorLoop = binaryAddRemainder / VL_FP32;

    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregLoop;

    __VEC_SCOPE__()
    {
        RegTensor<float> x;
        RegTensor<float> xFold;
        RegTensor<float> sumReg;
        RegTensor<float> vMean;
        RegTensor<float> onesReg;
        Duplicate(onesReg, float(1.0), pregOne);

        for (uint16_t r = 0; r < binaryAddRemainderFloorLoop; ++r) {
            uint32_t offset = r * VL_FP32;
            LoadTensorForDtypeTIn<float>(srcData, x, pregFull, offset);
            LoadTensorForDtypeTIn<float>(srcData + binaryAddQuotient, xFold, pregFull, offset);
            Add(sumReg, x, xFold, pregFull);
            ReduceSum(vMean, sumReg, pregFull);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(tmpBuf + r, vMean, pregOne);
        }
        uint32_t sregRemainder = binaryAddRemainder - binaryAddRemainderFloorLoop * VL_FP32;
        for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddRemainderCeilLoop - binaryAddRemainderFloorLoop); r++) {
            pregLoop = UpdateMask<float>(sregRemainder);
            LoadTensorForDtypeTIn<float>(srcData + binaryAddRemainderFloorLoop * VL_FP32, x, pregFull, 0);
            LoadTensorForDtypeTIn<float>(
                srcData + binaryAddRemainderFloorLoop * VL_FP32 + binaryAddQuotient, xFold, pregLoop, 0);
            Add(sumReg, x, xFold, pregFull);
            ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, static_cast<int16_t>(0), pregLoop);
            ReduceSum(vMean, sumReg, pregFull);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(tmpBuf + binaryAddRemainderFloorLoop, vMean, pregOne);
        }
        for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop); r++) {
            uint32_t offset = r * VL_FP32;
            LoadTensorForDtypeTIn<float>(srcData + binaryAddRemainderCeilLoop * VL_FP32, x, pregFull, offset);
            Mul(x, x, x, pregFull);
            ReduceSum(vMean, x, pregFull);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(tmpBuf + binaryAddRemainderCeilLoop + r, vMean, pregOne);
        }
    }
}

} // namespace SquareReduceSum
} // namespace NormCommon

#endif
