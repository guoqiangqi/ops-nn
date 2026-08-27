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
 * \file max_pool3d_big_pool_common.h
 * \brief MaxPool3DWithArgmaxV2 / AdaptiveMaxPool3D big-pool kernel 共用的 NaN 判定、输入搬入、
 *        索引还原与最大值搬出接口。
 */

#ifndef POOL_UTILS_COMPUTE_MAX_POOL3D_BIG_POOL_COMMON_H_
#define POOL_UTILS_COMPUTE_MAX_POOL3D_BIG_POOL_COMMON_H_

#include <cstdint>

#include "kernel_operator.h"
#include "op_kernel/math_util.h"

namespace PoolUtils {
namespace BigPool {

constexpr uint16_t FP16_EXPONENT_ALL_1_MASK = 0x7C00;    // 指数位全为1的掩码（5位指数位）
constexpr uint16_t FP16_MANTISSA_NON_ZERO_MASK = 0x03FF; // 尾数位非0的掩码（10位尾数位）

constexpr uint32_t FP32_EXPONENT_ALL_1_MASK = 0x7F800000;    // 指数位全为1的掩码（8位指数位）
constexpr uint32_t FP32_MANTISSA_NON_ZERO_MASK = 0x007FFFFF; // 尾数位非0的掩码（23位尾数位）

/*
 * 功能：判断输入值是否为 NaN。
 * 说明：inputDataTypeKey 为 1 表示 fp16，其余表示 fp32/bf16。
 *    NaN定义：符号位取值无关紧要，指数位全为1，小数部分不全为0，表示为NaN
 *    INF定义：符号为代表正负，指数位全为1，小数部分全为0，表示为INF
 */
template <typename T2>
__aicore__ inline bool IsNan(T2 value, int64_t inputDataTypeKey)
{
    if (inputDataTypeKey == 1) { // 输入数据为fp16
        uint16_t nan = *reinterpret_cast<uint16_t*>(&value);
        return (nan & FP16_EXPONENT_ALL_1_MASK) == FP16_EXPONENT_ALL_1_MASK && (nan & FP16_MANTISSA_NON_ZERO_MASK) != 0;
    } else { // 输入数据为fp32或bf16
        uint32_t nan = *reinterpret_cast<uint32_t*>(&value);
        return (nan & FP32_EXPONENT_ALL_1_MASK) == FP32_EXPONENT_ALL_1_MASK && (nan & FP32_MANTISSA_NON_ZERO_MASK) != 0;
    }
    return false;
}

/*
 * 功能：kernel 内 d/h/w 三维完全连续时，一次搬入 blockLen 个元素，返回对齐后的元素数。
 */
template <typename T1>
__aicore__ inline int64_t DhwCopyInput(AscendC::TQue<AscendC::QuePosition::VECIN, 1>& inputQue,
                                       const AscendC::GlobalTensor<T1>& xGm, int64_t offset, int64_t blockLen, T1 minT1,
                                       int64_t blockNumT1)
{
    AscendC::LocalTensor<T1> xLocal = inputQue.AllocTensor<T1>();
    int64_t blockLenAlign = Ops::Base::CeilAlign(blockLen, blockNumT1);
    int64_t alignNum = blockLenAlign - blockLen;
    AscendC::DataCopyPadExtParams<T1> padExtParams;
    padExtParams.isPad = alignNum != 0;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = padExtParams.isPad ? alignNum : 0;
    padExtParams.paddingValue = minT1;

    AscendC::DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = blockLen * sizeof(T1);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    AscendC::DataCopyPad(xLocal, xGm[offset], extParams, padExtParams);
    inputQue.EnQue(xLocal);
    return blockLenAlign;
}

/*
 * 功能：kernel 内 h/w 连续时，按 inHW 跨度搬入 blockCount 行，返回对齐后的元素总数。
 */
template <typename T1>
__aicore__ inline int64_t HwCopyInput(AscendC::TQue<AscendC::QuePosition::VECIN, 1>& inputQue,
                                      const AscendC::GlobalTensor<T1>& xGm, int64_t offset, int64_t blockLen,
                                      int64_t blockCount, T1 minT1, int64_t blockNumT1, int64_t inHW)
{
    AscendC::LocalTensor<T1> xLocal = inputQue.AllocTensor<T1>();
    int64_t blockLenAlign = Ops::Base::CeilAlign(blockLen, blockNumT1);
    int64_t alignNum = blockLenAlign - blockLen;
    AscendC::DataCopyPadExtParams<T1> padExtParams;
    padExtParams.isPad = alignNum != 0;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = padExtParams.isPad ? alignNum : 0;
    padExtParams.paddingValue = minT1;

    if (UINT32_MAX >= (inHW - blockLen) * sizeof(T1)) {
        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = blockCount;
        extParams.blockLen = blockLen * sizeof(T1);
        extParams.srcStride = (inHW - blockLen) * sizeof(T1);
        extParams.dstStride = 0;
        AscendC::DataCopyPad(xLocal, xGm[offset], extParams, padExtParams);
    } else {
        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = blockLen * sizeof(T1);
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        for (int i = 0; i < blockCount; i++) {
            AscendC::DataCopyPad(xLocal[i * blockLenAlign], xGm[offset + i * inHW], extParams, padExtParams);
        }
    }
    inputQue.EnQue(xLocal);
    return blockLenAlign * blockCount;
}

/*
 * 功能：仅 w 连续时，按 w / inHW 跨度搬入 dLen * blockCount 行，返回对齐后的元素总数。
 */
template <typename T1>
__aicore__ inline int64_t WCopyInput(AscendC::TQue<AscendC::QuePosition::VECIN, 1>& inputQue,
                                     const AscendC::GlobalTensor<T1>& xGm, int64_t offset, int64_t blockLen,
                                     int64_t blockCount, int64_t dLen, T1 minT1, int64_t blockNumT1, int64_t inHW,
                                     int64_t w)
{
    AscendC::LocalTensor<T1> xLocal = inputQue.AllocTensor<T1>();
    int64_t blockLenAlign = Ops::Base::CeilAlign(blockLen, blockNumT1);
    int64_t alignNum = blockLenAlign - blockLen;
    AscendC::DataCopyPadExtParams<T1> padExtParams;
    padExtParams.isPad = alignNum != 0;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = padExtParams.isPad ? alignNum : 0;
    padExtParams.paddingValue = minT1;

    if (UINT32_MAX >= (w - blockLen) * sizeof(T1)) {
        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = blockCount;
        extParams.blockLen = blockLen * sizeof(T1);
        extParams.srcStride = (w - blockLen) * sizeof(T1);
        extParams.dstStride = 0;
        for (int i = 0; i < dLen; i++) {
            AscendC::DataCopyPad(xLocal[i * blockLenAlign * blockCount], xGm[offset + i * inHW], extParams,
                                 padExtParams);
        }
    } else {
        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = blockLen * sizeof(T1);
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        for (int i = 0; i < dLen * blockCount; i++) {
            AscendC::DataCopyPad(xLocal[i * blockLenAlign], xGm[offset + i * w], extParams, padExtParams);
        }
    }
    inputQue.EnQue(xLocal);
    return blockLenAlign * blockCount * dLen;
}

/*
 * 功能：把 kernel 内的线性 index 还原为输入 GM 上的真实偏移。
 */
__aicore__ inline int64_t RestoreIndex(int32_t index, int64_t dLen, int64_t hLen, int64_t wLen, int64_t w, int64_t h,
                                       int64_t inHW, int64_t curOriginIndex)
{
    int64_t realIndex = 0;
    if (wLen == w && hLen == h) {
        realIndex = curOriginIndex + index; // 数据连续，直接加偏移量
    } else if (wLen == w) {
        realIndex = curOriginIndex + index / (wLen * hLen) * inHW +
                    index % (wLen * hLen); // hw连续，根据index计算kernel内的d和h
    } else {
        realIndex = curOriginIndex + index / (hLen * wLen) * inHW + index % (hLen * wLen) / wLen * w +
                    index % wLen; // w连续，根据index计算kernel内d、h、w
    }
    return realIndex;
}

/*
 * 功能：扣除搬入时的对齐 pad，反推 kernel 内真实 index。
 */
__aicore__ inline int32_t KernelRealIndex(int32_t index, int64_t blockLen, int64_t blockNumT1)
{
    int64_t blockLenAlign = Ops::Base::CeilAlign(blockLen, blockNumT1); // 计算对齐值
    int64_t alignNum = blockLenAlign - blockLen;                        // 计算pad个数
    if (alignNum != 0) {
        return index - alignNum * (index / blockLenAlign); // 反推真实index
    } else {
        return index;
    }
}

/*
 * 功能：把 UB 上的单个最大值搬出到 GM，bf16 场景（inputDataTypeKey == 2）先由 fp32 转回 bf16。
 */
template <typename T1>
__aicore__ inline void CopyMaxOut(AscendC::TBuf<>& maxUB, const AscendC::GlobalTensor<T1>& maxGm, int64_t curIdx,
                                  int64_t inputDataTypeKey)
{
    AscendC::DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = 1 * sizeof(T1);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    if (inputDataTypeKey == 2) {
        AscendC::LocalTensor<float> maxfloat32 = maxUB.Get<float>();
        AscendC::LocalTensor<bfloat16_t> maxbfloat16 = maxUB.Get<bfloat16_t>();
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(maxbfloat16, maxfloat32, AscendC::RoundMode::CAST_RINT, 8);
        AscendC::PipeBarrier<PIPE_V>();
        event_t eventIDVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    }
    AscendC::LocalTensor<T1> maxOutLocal = maxUB.Get<T1>();
    AscendC::DataCopyPad(maxGm[curIdx], maxOutLocal[0], extParams);
}

} // namespace BigPool
} // namespace PoolUtils

#endif // POOL_UTILS_COMPUTE_MAX_POOL3D_BIG_POOL_COMMON_H_
