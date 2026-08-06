/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the CANN Open Software License Agreement Version 2.0.
 */

/*!
 * \file pool_kernel_common.h
 * \brief Pooling kernel common utilities shared across avg_pool and max_pool_v3 operators.
 */

#ifndef POOLING_COMMON_POOL_KERNEL_COMMON_H_
#define POOLING_COMMON_POOL_KERNEL_COMMON_H_

#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"

namespace PoolingCommon {
using namespace AscendC;

// gather/scatter mode constants (shared between avg_pool and max_pool_v3)
constexpr int32_t GATHER_SINGLE_ROW = 0;
constexpr int32_t GATHER_MULTI_ROW = 1;
constexpr int32_t GATHER_MULTI_BATCH = 2;
constexpr int32_t GATHER_SINGLE_KERNEL = 3;
constexpr int32_t NOT_GATHER = 1001;

constexpr int32_t SCATTER_SINGLE_ROW = 0;
constexpr int32_t SCATTER_MULTI_ROW = 1;
constexpr int32_t COPY_SINGLE_ROW = 2;

constexpr int32_t SPLIT_COLS = 1;
constexpr int32_t SPLIT_ROWS = 2;
constexpr int32_t SPLIT_BATCHS = 3;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t INDEX_SIZE = 256;
constexpr int32_t B64 = 8;
constexpr int32_t B8 = 1;
constexpr int32_t B16 = 2;
constexpr int32_t B32 = 4;

template <typename T>
struct VciTypeGet {
    using type = typename std::conditional<
        std::is_same<T, uint32_t>::value, int32_t,
        typename std::conditional<
            std::is_same<T, uint16_t>::value, int16_t,
            typename std::conditional<std::is_same<T, uint64_t>::value, int64_t, T>::type>::type>::type;
};

constexpr int32_t ONE = 1;
constexpr int32_t TWO = 2;
constexpr int32_t THREE = 3;
constexpr int32_t FOUR = 4;
constexpr int32_t FIVE = 5;
constexpr int32_t SIX = 6;
constexpr int32_t SEVEN = 7;
constexpr int32_t EIGHT = 8;
constexpr int32_t NINE = 9;
constexpr int32_t TEN = 10;
constexpr int32_t ELEVEN = 11;
constexpr int32_t TWELVE = 12;
constexpr int32_t THIRTEEN = 13;
constexpr int32_t FOURTEEN = 14;
constexpr int32_t FIFTEEN = 15;
constexpr int32_t SIXTEEN = 16;

struct PoolParamsForDim {
    int64_t in = 0;
    int64_t o = 0;
    int64_t k = 0;
    int64_t s = 0;
    int64_t pl = 0;
    int64_t pr = 0;
};

__aicore__ inline void CalcKernelSizeCore(const PoolParamsForDim& paramsInfo, int64_t& curk, int64_t& curkWithPad,
                                          int64_t& curOrigin)
{
    curOrigin = paramsInfo.s * paramsInfo.o - paramsInfo.pl;
    int64_t leftInvaild = 0;
    if (curOrigin < 0) {
        leftInvaild = -curOrigin;
    }
    curk = min(paramsInfo.in - curOrigin - leftInvaild, paramsInfo.k - leftInvaild);
    curkWithPad = min(paramsInfo.in + paramsInfo.pr - curOrigin, paramsInfo.k);
    curOrigin += leftInvaild;
}

__aicore__ inline void FastDivImpl(AscendC::MicroAPI::RegTensor<uint32_t>& res,
                                   AscendC::MicroAPI::RegTensor<uint32_t>& src,
                                   AscendC::MicroAPI::RegTensor<uint32_t>& magic, int16_t shift,
                                   AscendC::MicroAPI::MaskReg& mask)
{
    AscendC::MicroAPI::RegTensor<uint32_t> tmp;
    AscendC::MicroAPI::Mull(tmp, res, src, magic, mask);
    AscendC::MicroAPI::Add(tmp, src, res, mask);
    AscendC::MicroAPI::ShiftRights(res, tmp, shift, mask);
}

// ============================================================
// CeilDiv — use this instead of local __aicore__ CeilDiv copies
// This replaces duplicates in max_pool3d_with_argmax_v2_no_expand_indices.h
// and pool_3d_common/arch32/max_pool3d_grad_common.h
// ============================================================
__aicore__ inline uint64_t CeilDivKernel(uint64_t x, uint64_t y) { return y == 0 ? x : (x + y - 1) / y; }

// ============================================================
// SToVSync — identical in adaptive_avg_pool3d_common.h and avg_pool3d_common.h
// ============================================================
__aicore__ inline void SToVSync()
{
    event_t eventIDSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIDSToV);
    WaitFlag<HardEvent::S_V>(eventIDSToV);
}

// ============================================================
// CycleUpdate — identical in max_pool3d_grad_simt, max_pool3d_with_argmax_v2_simt, max_pool_grad_simt
// ============================================================
template <typename VALUE_T, typename PROCESS_T>
__simt_callee__ __aicore__ inline void CycleUpdate(VALUE_T val, PROCESS_T idxOffset, VALUE_T* maxVal, PROCESS_T* maxIdx)
{
    if ((static_cast<VALUE_T>(val) > *maxVal) || isnan(static_cast<float>(val))) {
        *maxIdx = idxOffset;
        *maxVal = val;
    }
}

// ShrinkInnerStrict — was identical in adaptive_avg_pool2d_grad and adaptive_avg_pool3d_grad tiling files
static inline int64_t ShrinkInnerStrict(int64_t total, int64_t curInner, int64_t limit)
{
    if (curInner <= limit) {
        return limit;
    }
    const int64_t curOuter = Ops::Base::CeilDiv(total, curInner);
    int64_t nextInner = Ops::Base::CeilDiv(total, curOuter + 1);
    if (nextInner >= curInner) {
        nextInner = curInner - 1;
    }
    return std::max<int64_t>(limit, nextInner);
}

// ============================================================
// SetNegInfReg — IDENTICAL in max_pool3d_grad_small_kernel_gather.h and max_pool3d_with_argmax_v2_base.h
// ============================================================
template <typename T>
__aicore__ inline void SetNegInfRegCommon(MicroAPI::RegTensor<T>& negInfReg)
{
    constexpr uint32_t FLOAT32_NEG_INF = 0xFF800000;
    constexpr uint16_t FLOAT16_NEG_INF = 0xFC00;
    constexpr uint16_t BFLOAT16_NEG_INF = 0xFF80;
    using computeType = std::conditional_t<std::is_same<T, float>::value, uint32_t, uint16_t>;
    if constexpr (std::is_same<T, float>::value) {
        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<computeType>&)negInfReg, (FLOAT32_NEG_INF));
    } else if constexpr (std::is_same<T, half>::value) {
        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<computeType>&)negInfReg, (FLOAT16_NEG_INF));
    } else {
        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<computeType>&)negInfReg, (BFLOAT16_NEG_INF));
    }
}

template <bool CHECK_ZERO_STRIDE>
__aicore__ inline int64_t PStartCommon(int64_t index, int64_t pad, int64_t kernel, int64_t dilation, int64_t stride)
{
    if constexpr (CHECK_ZERO_STRIDE) {
        if (stride == 0) {
            return 0;
        }
    }
    return (index + pad < (kernel - 1) * dilation + 1) ? 0 : (index + pad - ((kernel - 1) * dilation + 1)) / stride + 1;
}

__aicore__ inline int64_t PEndCommon(int64_t index, int64_t pad, int64_t stride, int64_t pooledSize)
{
    return (index + pad) / stride + 1 < pooledSize ? (index + pad) / stride + 1 : pooledSize;
}

} // namespace PoolingCommon
#endif // POOLING_COMMON_POOL_KERNEL_COMMON_H_
