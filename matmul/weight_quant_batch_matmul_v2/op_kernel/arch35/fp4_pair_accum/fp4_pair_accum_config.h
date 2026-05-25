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
 * \file fp4_pair_accum_config.h
 * \brief Initial standalone FP4 E1M2 pair-accum matmul config.
 */
#pragma once

#include "../tool_arch35.h"
#include "../../weight_quant_batch_matmul_v2_constant.h"
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif
#include "lib/matmul_intf.h"

using AscendC::fp8_e8m0_t;
using AscendC::BLOCK_CUBE;
using AscendC::int4b_t;
using AscendC::TPipe;

namespace WeightQuantBatchMatmulV2::Arch35::Fp4PairAccum {

static constexpr uint64_t FP4_PAIR_ACCUM_PAIR_NUM = 2;
static constexpr uint64_t FP4_PAIR_ACCUM_L1_M = 224;
static constexpr uint64_t FP4_PAIR_ACCUM_L1_N = 256; // Tune this to 512 or other N tile sizes when L0C allows it.
static constexpr uint64_t FP4_PAIR_ACCUM_M_WINDOW = 8;
static constexpr uint64_t FP4_PAIR_ACCUM_L0_K = 128;
static constexpr uint64_t FP4_PAIR_ACCUM_DEFAULT_K_L1 = 512;
static constexpr uint64_t FP4_PAIR_ACCUM_L1_SIZE_BYTES = 512 * 1024;
static constexpr uint64_t FP4_PAIR_ACCUM_L0_BUFFER_NUM = 2;
static constexpr uint64_t FP4_PAIR_ACCUM_L0_OFFSET_B8 = 32 * 1024;
static constexpr uint64_t FP4_PAIR_ACCUM_L0A_PAIR_OFFSET_B8 = 0;
static constexpr uint64_t FP4_PAIR_ACCUM_L0A_A0_OFFSET_B8 = 0;
static constexpr uint64_t FP4_PAIR_ACCUM_L0A_A1_OFFSET_B8 = 16 * 1024;
static constexpr uint64_t FP4_PAIR_ACCUM_L0B_OFFSET_B8 = 0;
static constexpr uint64_t FP4_PAIR_ACCUM_BIAS_TABLE_OFFSET_B32 = 0;
static constexpr uint16_t FP4_PAIR_ACCUM_UNIT_FLAG_ENABLE = 2;
static constexpr uint16_t FP4_PAIR_ACCUM_UNIT_FLAG_ENABLE_AUTO_CLOSE = 3;
static constexpr uint64_t FP4_PAIR_ACCUM_MOCK_M = FP4_PAIR_ACCUM_L1_M;
static constexpr uint64_t FP4_PAIR_ACCUM_MOCK_N = FP4_PAIR_ACCUM_L1_N;
static constexpr uint64_t FP4_PAIR_ACCUM_MOCK_K = FP4_PAIR_ACCUM_DEFAULT_K_L1;
static constexpr uint64_t FP4_PAIR_ACCUM_MOCK_CORE_NUM = 1;
static constexpr uint64_t FP4_PAIR_ACCUM_MOCK_M_TAIL_TILE = 1;
static constexpr uint64_t FP4_PAIR_ACCUM_MOCK_N_TAIL_TILE = 1;
static constexpr bool FP4_PAIR_ACCUM_MOCK_HAS_BIAS = false;

struct Fp4PairAccumTiling {
    uint64_t mSize;
    uint64_t nSize;
    uint64_t kSize;
    uint64_t coreNum;
    uint64_t kL1Size;
    uint64_t mTailTile;
    uint64_t nTailTile;
    bool hasBias;
};

struct Fp4PairAccumOffsetParam {
    uint64_t mSize;
    uint64_t nSize;
    uint64_t kSize;
    uint64_t mOffset;
    uint64_t nOffset;
    uint64_t kOffset;
    uint64_t mL1Size;
    uint64_t nL1Size;
    uint64_t kL1Size;
    uint64_t scaleKSize;
};

__aicore__ constexpr uint64_t Fp4PairAccumCeilDiv(uint64_t a, uint64_t b)
{
    return (a + b - 1) / b;
}

__aicore__ constexpr uint64_t Fp4PairAccumCeilAlign(uint64_t a, uint64_t b)
{
    return Fp4PairAccumCeilDiv(a, b) * b;
}

__aicore__ inline Fp4PairAccumTiling GetFp4PairAccumMockTiling()
{
    Fp4PairAccumTiling tiling = {};
    tiling.mSize = FP4_PAIR_ACCUM_MOCK_M;
    tiling.nSize = FP4_PAIR_ACCUM_MOCK_N;
    tiling.kSize = FP4_PAIR_ACCUM_MOCK_K;
    tiling.coreNum = FP4_PAIR_ACCUM_MOCK_CORE_NUM;
    tiling.kL1Size = FP4_PAIR_ACCUM_DEFAULT_K_L1;
    tiling.mTailTile = FP4_PAIR_ACCUM_MOCK_M_TAIL_TILE;
    tiling.nTailTile = FP4_PAIR_ACCUM_MOCK_N_TAIL_TILE;
    tiling.hasBias = FP4_PAIR_ACCUM_MOCK_HAS_BIAS;
    return tiling;
}

template <typename T>
__aicore__ constexpr bool IsFp4Packed()
{
    return IsSameType<T, fp4x2_e2m1_t>::value || IsSameType<T, fp4x2_e1m2_t>::value;
}

template <typename T>
__aicore__ constexpr uint64_t PackedElemToBytes(uint64_t elemCount)
{
    if constexpr (IsFp4Packed<T>() || IsSameType<T, int4b_t>::value) {
        return Fp4PairAccumCeilDiv(elemCount, static_cast<uint64_t>(2));
    } else {
        return elemCount * sizeof(T);
    }
}

template <typename T>
__aicore__ constexpr uint64_t Fp4PairAccumC0Size()
{
    if constexpr (IsFp4Packed<T>() || IsSameType<T, int4b_t>::value) {
        return static_cast<uint64_t>(64);
    } else if constexpr (IsSameType<T, int8_t>::value || IsSameType<T, uint8_t>::value) {
        return static_cast<uint64_t>(32);
    } else {
        return static_cast<uint64_t>(BLOCK_CUBE);
    }
}

template <typename T>
__aicore__ constexpr bool UseByteDataCopyPad()
{
    return IsFp4Packed<T>() || IsSameType<T, int4b_t>::value || IsSameType<T, fp8_e8m0_t>::value;
}

template <typename T>
__aicore__ inline void CopyGm2L1Nd2Nz(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint64_t srcOffset,
                                      uint64_t rows, uint64_t cols, uint64_t srcStride)
{
    if (rows == 0 || cols == 0) {
        return;
    }

    AscendC::Nd2NzParams nd2nzParams = {};
    nd2nzParams.ndNum = 1;
    nd2nzParams.nValue = rows;
    nd2nzParams.srcNdMatrixStride = 0;
    nd2nzParams.dstNzC0Stride = Fp4PairAccumCeilAlign(rows, static_cast<uint64_t>(BLOCK_CUBE));
    nd2nzParams.dstNzNStride = 1;
    nd2nzParams.dstNzMatrixStride = 0;
    if constexpr (IsFp4Packed<T>() || IsSameType<T, int4b_t>::value) {
        GlobalTensor<int8_t> srcI8;
        srcI8.SetGlobalBuffer((__gm__ int8_t*)src.GetPhyAddr());
        auto dstI8 = dst.template ReinterpretCast<int8_t>();
        nd2nzParams.dValue = PackedElemToBytes<T>(cols);
        nd2nzParams.srcDValue = PackedElemToBytes<T>(srcStride);
        AscendC::DataCopy(dstI8, srcI8[PackedElemToBytes<T>(srcOffset)], nd2nzParams);
    } else {
        nd2nzParams.dValue = cols;
        nd2nzParams.srcDValue = srcStride;
        AscendC::DataCopy(dst, src[srcOffset], nd2nzParams);
    }
}

template <typename T>
__aicore__ inline void CopyGm2L1Direct2D(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint64_t rows,
                                         uint64_t cols, uint64_t dstStride, uint64_t srcStride)
{
    if (rows == 0 || cols == 0) {
        return;
    }

    uint64_t blockBytes = PackedElemToBytes<T>(cols);
    DataCopyExtParams copyParams = {};
    copyParams.blockCount = static_cast<uint16_t>(rows);
    copyParams.blockLen = static_cast<uint32_t>(blockBytes);
    copyParams.srcStride = static_cast<uint32_t>(PackedElemToBytes<T>(srcStride - cols));
    copyParams.dstStride = static_cast<uint32_t>(
        Fp4PairAccumCeilDiv(PackedElemToBytes<T>(dstStride - cols), static_cast<uint64_t>(ONE_BLK_SIZE)));

    uint64_t alignedBlockBytes = Fp4PairAccumCeilAlign(blockBytes, static_cast<uint64_t>(ONE_BLK_SIZE));
    if constexpr (UseByteDataCopyPad<T>()) {
        GlobalTensor<uint8_t> srcU8;
        srcU8.SetGlobalBuffer((__gm__ uint8_t*)src.GetPhyAddr());
        auto dstU8 = dst.template ReinterpretCast<uint8_t>();
        DataCopyPadExtParams<uint8_t> padParamsU8 = {};
        if (alignedBlockBytes != blockBytes) {
            padParamsU8.isPad = true;
            padParamsU8.rightPadding = static_cast<uint8_t>(alignedBlockBytes - blockBytes);
            padParamsU8.paddingValue = 0;
        }
        DataCopyPad(dstU8, srcU8, copyParams, padParamsU8);
    } else {
        DataCopyPadExtParams<T> padParams = {};
        if (alignedBlockBytes != blockBytes) {
            padParams.isPad = true;
            padParams.rightPadding = static_cast<uint8_t>((alignedBlockBytes - blockBytes) / sizeof(T));
            padParams.paddingValue = 0;
        }
        DataCopyPad(dst, src, copyParams, padParams);
    }
}

template <typename T>
__aicore__ constexpr uint64_t BytesToL1Elements(uint64_t bytes)
{
    if constexpr (IsFp4Packed<T>() || IsSameType<T, int4b_t>::value) {
        return bytes * 2;
    } else {
        return bytes / sizeof(T);
    }
}

} // namespace WeightQuantBatchMatmulV2::Arch35::Fp4PairAccum
