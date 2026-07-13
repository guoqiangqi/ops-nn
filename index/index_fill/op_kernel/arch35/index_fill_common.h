/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index_fill_common.h
 * \brief common kernel function of index_fill
 */

#ifndef INDEX_FILL_COMMON_H
#define INDEX_FILL_COMMON_H

#include <limits>
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "simt_api/asc_simt.h"
#include "index_fill_struct.h"

namespace IndexFill {
using namespace AscendC;

constexpr uint64_t UB_AGLIN_VALUE = 32;
constexpr int64_t VFLEN_INT64 = platform::GetVRegSize() / sizeof(int64_t);
constexpr int64_t VFLEN_INT32 = platform::GetVRegSize() / sizeof(int32_t);

constexpr SortConfig sortConfig{SortType::RADIX_SORT, false};

template <typename INDEX_TYPE>
constexpr INDEX_TYPE INDEX_TYPE_MAX = std::numeric_limits<INDEX_TYPE>::max();

template <typename INDEX_TYPE>
constexpr INDEX_TYPE INDEX_TYPE_MIN = std::numeric_limits<INDEX_TYPE>::min();

__aicore__ inline void PIPE_V_S()
{
    event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIDVToS);
    WaitFlag<HardEvent::V_S>(eventIDVToS);
}

__aicore__ inline void PIPE_MTE2_S()
{
    event_t eventIDMTE2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
    WaitFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
}

__aicore__ inline void PIPE_V_MTE3()
{
    event_t eventIDVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
}

__aicore__ inline void PIPE_S_V()
{
    event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIdSToV);
    WaitFlag<HardEvent::S_V>(eventIdSToV);
}

__aicore__ inline void PIPE_MTE3_V() {
    event_t eventIdMTE3ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventIdMTE3ToV);
    WaitFlag<HardEvent::MTE3_V>(eventIdMTE3ToV);
}

__aicore__ inline void ZeroMemory(GlobalTensor<int8_t>& tensor, uint64_t length)
{
    __gm__ int8_t* baseAddr = (__gm__ int8_t*)tensor.GetPhyAddr();
    int8_t zero = 0;
    if (length <= MASK_THRESHPLD) {
        AscendC::Fill(tensor, length, zero);
        return;
    }

    uint64_t usedCoreNum = GetBlockNum();
    if (usedCoreNum == 0) {
        return;
    }
    uint64_t numelPerCore = length / usedCoreNum;
    uint64_t tailBlockNum = length - numelPerCore * usedCoreNum;
    if (numelPerCore <= 0) {
        usedCoreNum = tailBlockNum;
    }

    uint32_t blockIdx = GetBlockIdx();
    if (blockIdx >= usedCoreNum) {
        return;
    }

    uint64_t offset = 0;
    uint64_t len = 0;
    GlobalTensor<int8_t> subMask;
    if (blockIdx < tailBlockNum) {
        len = numelPerCore + 1;
        offset = blockIdx * (numelPerCore + 1);
    } else {
        len = numelPerCore;
        offset = tailBlockNum * (numelPerCore + 1) + (blockIdx - tailBlockNum) * numelPerCore;
    }

    subMask.SetGlobalBuffer(baseAddr + offset, len);
    AscendC::Fill(subMask, len, zero);
}

template <typename INDEX_TYPE>
__aicore__ inline INDEX_TYPE GetFrontSentinelValue(INDEX_TYPE first)
{
    // 获取前向区域的哨兵值: 只要哨兵值与首元素值不同，则是合适的哨兵值
    INDEX_TYPE minValue = INDEX_TYPE_MIN<INDEX_TYPE>;
    return (minValue == first) ? static_cast<INDEX_TYPE>(-1) : minValue;
}

template <typename INDEX_TYPE>
__aicore__ inline INDEX_TYPE GetTailSentinelValue(INDEX_TYPE last)
{
    // 获取后向区域的哨兵值: 只要哨兵值与尾元素不同，则是合适的哨兵值
    INDEX_TYPE maxValue = INDEX_TYPE_MAX<INDEX_TYPE>;
    return (maxValue == last) ? static_cast<INDEX_TYPE>(1) : maxValue;
}

template <typename INDEX_TYPE>
__simd_callee__ inline void ComputeUniqueIdNumInt64(__ubuf__ INDEX_TYPE* sortedInputAddr,
                                                    __ubuf__ int32_t* uniqueIndicesAddr, uint16_t loopCnt,
                                                    int64_t dataLen)
{
    uint32_t counter = dataLen + 1;
    AscendC::MicroAPI::RegTensor<int32_t> orderReg, selReg;
    AscendC::MicroAPI::RegTensor<INDEX_TYPE> sortedIdxReg, sortedIdxShiftOneReg;
    AscendC::MicroAPI::MaskReg cmpMask, maskReg, maskHalf;
    AscendC::MicroAPI::UnalignReg u0, uOut;
    for (uint16_t i = 0; i < loopCnt; ++i) {
        AscendC::MicroAPI::Arange(orderReg, i * VFLEN_INT64);
        maskReg = AscendC::MicroAPI::UpdateMask<INDEX_TYPE>(counter);
        auto startAddr = sortedInputAddr + i * VFLEN_INT64;
        DataCopy(sortedIdxReg, startAddr);
        AscendC::MicroAPI::DataCopyUnAlignPre(u0, startAddr - 1);
        AscendC::MicroAPI::DataCopyUnAlign<INDEX_TYPE>(sortedIdxShiftOneReg, u0, startAddr - 1);
        AscendC::MicroAPI::Compare<INDEX_TYPE, CMPMODE::NE>(cmpMask, sortedIdxReg, sortedIdxShiftOneReg, maskReg);
        AscendC::MicroAPI::MaskPack<AscendC::MicroAPI::HighLowPart::LOWEST>(maskHalf, cmpMask);
        AscendC::MicroAPI::GatherMask<int32_t, AscendC::MicroAPI::GatherMaskMode::STORE_REG>(selReg, orderReg,
                                                                                             maskHalf);
        AscendC::MicroAPI::DataCopyUnAlign<int32_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(uniqueIndicesAddr,
                                                                                                      selReg, uOut);
    }
    AscendC::MicroAPI::DataCopyUnAlignPost(uniqueIndicesAddr, uOut);
}

template <typename INDEX_TYPE>
__simd_callee__ inline void ComputeUniqueIdNumInt32(__ubuf__ INDEX_TYPE* sortedInputAddr,
                                                    __ubuf__ int32_t* uniqueIndicesAddr, uint16_t loopCnt,
                                                    int64_t dataLen)
{
    uint32_t counter = dataLen + 1;
    AscendC::MicroAPI::RegTensor<int32_t> orderReg, selReg;
    AscendC::MicroAPI::RegTensor<INDEX_TYPE> sortedIdxReg, sortedIdxShiftOneReg;
    AscendC::MicroAPI::MaskReg cmpMask, maskReg;
    AscendC::MicroAPI::UnalignReg u0, uOut;
    for (uint16_t i = 0; i < loopCnt; ++i) {
        AscendC::MicroAPI::Arange(orderReg, i * VFLEN_INT32);
        maskReg = AscendC::MicroAPI::UpdateMask<INDEX_TYPE>(counter);
        auto startAddr = sortedInputAddr + i * VFLEN_INT32;
        DataCopy(sortedIdxReg, startAddr);
        AscendC::MicroAPI::DataCopyUnAlignPre(u0, startAddr - 1);
        AscendC::MicroAPI::DataCopyUnAlign<INDEX_TYPE>(sortedIdxShiftOneReg, u0, startAddr - 1);
        AscendC::MicroAPI::Compare<INDEX_TYPE, CMPMODE::NE>(cmpMask, sortedIdxReg, sortedIdxShiftOneReg, maskReg);
        AscendC::MicroAPI::GatherMask<int32_t, AscendC::MicroAPI::GatherMaskMode::STORE_REG>(selReg, orderReg, cmpMask);
        AscendC::MicroAPI::DataCopyUnAlign<int32_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(uniqueIndicesAddr,
                                                                                                      selReg, uOut);
    }
    AscendC::MicroAPI::DataCopyUnAlignPost(uniqueIndicesAddr, uOut);
}

template <typename INDEX_TYPE>
__simd_vf__ inline void ComputeUniqueIdNumVf(__ubuf__ INDEX_TYPE* sortedInputAddr, __ubuf__ int32_t* uniqueIndicesAddr,
                                             uint16_t loopCnt, int64_t dataLen)
{
    AscendC::MicroAPI::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    if constexpr (std::is_same<int64_t, INDEX_TYPE>::value) {
        ComputeUniqueIdNumInt64<INDEX_TYPE>(sortedInputAddr, uniqueIndicesAddr, loopCnt, dataLen);
    } else if constexpr (std::is_same<int32_t, INDEX_TYPE>::value) {
        ComputeUniqueIdNumInt32<INDEX_TYPE>(sortedInputAddr, uniqueIndicesAddr, loopCnt, dataLen);
    }
}

template <typename INDEX_TYPE>
__aicore__ inline uint32_t ComputeUniqueIdNum(LocalTensor<INDEX_TYPE> sortedInput,
                                              LocalTensor<int32_t> uniqueIndicesOut, int64_t dataLen)
{
    constexpr int64_t vfLen = platform::GetVRegSize() / sizeof(INDEX_TYPE);
    uint16_t loopCnt = ops::CeilDiv(dataLen + 1, vfLen);
    ComputeUniqueIdNumVf<INDEX_TYPE>(
        (__ubuf__ INDEX_TYPE*)sortedInput[(UB_AGLIN_VALUE / sizeof(INDEX_TYPE))].GetPhyAddr(),
        (__ubuf__ int32_t*)uniqueIndicesOut.GetPhyAddr(), loopCnt, dataLen);
    uint32_t uniqueIdNum = ((AscendC::MicroAPI::GetSpr<AscendC::SpecialPurposeReg::AR>()) / sizeof(int32_t)) - 1;
    return uniqueIdNum;
}

/**
 * 将大小为size的输入tensor: src， 排序并去重
 *
 * @param sortedOut 输出: 排序后的结果。
 *     1).sortedOut的前32字节为前哨兵区域，值都为actualSortOut[0] - 1,区域为: [0, frontSentinelAreaSize - 1],
 * 哨兵区域大小为: frontSentinelAreaSize 2).sortedOut[frontSentinelAreaSize, size - 1]为实际的排序结果
 *     3).后哨兵区域只有一个元素: sortedOut[size]，值为actualSortOut[size - 1] + 1.
 * @param uniqueIndicesOut  输出: 去重的位置索引
 * @param src               输入: 待排序去重的输入张量
 * @param size              输入: 输入张量的大小
 * @return 返回有不重复的元素的总数
 */
template <typename INDEX_TYPE>
__aicore__ inline uint32_t SortAndUnique(LocalTensor<INDEX_TYPE> sortedOut, LocalTensor<int32_t> uniqueIndicesOut,
                                         LocalTensor<INDEX_TYPE> src, int64_t size)
{
    PIPE_V_S();

    int64_t frontSentinelAreaSize = UB_AGLIN_VALUE / sizeof(INDEX_TYPE);
    LocalTensor<INDEX_TYPE> actualSortOut = sortedOut[frontSentinelAreaSize];
    AscendC::Sort<INDEX_TYPE, true, sortConfig>(actualSortOut, src, static_cast<uint32_t>(size));
    PIPE_V_S();

    INDEX_TYPE frontSentinel = GetFrontSentinelValue(actualSortOut(0));
    INDEX_TYPE tailSentinel = GetTailSentinelValue(actualSortOut(size - 1));
    Duplicate(sortedOut, frontSentinel, frontSentinelAreaSize);
    PIPE_V_S();
    actualSortOut(size) = tailSentinel;

    PIPE_S_V();
    return ComputeUniqueIdNum(sortedOut, uniqueIndicesOut, size);
}

template<typename T, typename INDEX_TYPE, typename COM_T>
class IndexFillCommonBase
{
public:
    __aicore__ inline IndexFillCommonBase() {};

protected:
    __aicore__ inline void BuildIndicesMask(TPipe& pipe, int64_t indicesUbFactor, int64_t indicesNum, COM_T n);

private:
    static __simt_vf__ __aicore__ inline void SetMaskSimt(__local_mem__ INDEX_TYPE* indicesLocalAddr, __local_mem__ int32_t* uniqueIndicesAddr, __gm__ int8_t* mask, COM_T processNum, COM_T n, int64_t length);
    __aicore__ inline void CopyInIndices(int64_t offset, int64_t dataLen);
    __aicore__ inline void FillMaskWithUniqueIndices(COM_T n, int64_t indicesNum);

protected:
    TQue<QuePosition::VECIN, DB_BUFFER> indicesQueue_;
    TBuf<QuePosition::VECCALC> indicesBuff_;
    TBuf<QuePosition::VECCALC> uniqueIdBuff_;

    AscendC::GlobalTensor<INDEX_TYPE> indices_;
    AscendC::GlobalTensor<int8_t> maskGm_;
};

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillCommonBase<T, INDEX_TYPE, COM_T>::CopyInIndices(int64_t offset, int64_t dataLen)
{
    DataCopyExtParams inParams = {
        static_cast<uint16_t>(1),
        static_cast<uint32_t>(dataLen * sizeof(INDEX_TYPE)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)
    };
    DataCopyPadExtParams<INDEX_TYPE> padParams = { false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<INDEX_TYPE>(0) };
    LocalTensor<INDEX_TYPE> indicesLocal = indicesQueue_.AllocTensor<INDEX_TYPE>();
    DataCopyPad(indicesLocal, indices_[offset], inParams, padParams);
    indicesQueue_.EnQue(indicesLocal);
}

template<typename T, typename INDEX_TYPE, typename COM_T>
 __simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void IndexFillCommonBase<T, INDEX_TYPE, COM_T>::SetMaskSimt(__local_mem__ INDEX_TYPE* indicesLocalAddr,
    __local_mem__ int32_t* uniqueIndicesAddr, __gm__ int8_t* mask, COM_T processNum, COM_T n, int64_t length)
{
    for (COM_T i = static_cast<COM_T>(threadIdx.x); i < processNum; i += static_cast<COM_T>(blockDim.x)) {
        int32_t id = uniqueIndicesAddr[i];
        if (id < 0 || id >= length) {
            continue;
        }
        INDEX_TYPE index = indicesLocalAddr[id];
        index = index < 0 ? index + n : index;
        if (index < 0 || index >= n) {
            continue;
        }
        mask[index] = 1;
    }
}

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillCommonBase<T, INDEX_TYPE, COM_T>::FillMaskWithUniqueIndices(COM_T n, int64_t length)
{
    // sortedOut输出结果的ub布局: 32字节前哨兵区 + length * sizeof(INDEX_TYPE) + 1个sizeof(INDEX_TYPE)后哨兵区
    int64_t shiftOffset = UB_AGLIN_VALUE / sizeof(INDEX_TYPE);
    LocalTensor<INDEX_TYPE> sortedOut = indicesBuff_.Get<INDEX_TYPE>();
    LocalTensor<int32_t> uniqueIndicesOut = uniqueIdBuff_.Get<int32_t>();
    LocalTensor<INDEX_TYPE> indicesLocal = indicesQueue_.DeQue<INDEX_TYPE>();
    uint32_t uniqueNum = SortAndUnique(sortedOut, uniqueIndicesOut, indicesLocal, length);

    __local_mem__ INDEX_TYPE* actualSortOut = ((__local_mem__ INDEX_TYPE*)sortedOut.GetPhyAddr()) + shiftOffset;
    asc_vf_call<IndexFillCommonBase<T, INDEX_TYPE, COM_T>::SetMaskSimt>(dim3{THREAD_NUM}, actualSortOut,
        (__local_mem__ int32_t*)uniqueIndicesOut.GetPhyAddr(), (__gm__ int8_t*)maskGm_.GetPhyAddr(), uniqueNum, n, length);

    indicesQueue_.FreeTensor(indicesLocal);
}

template<typename T, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void IndexFillCommonBase<T, INDEX_TYPE, COM_T>::BuildIndicesMask(TPipe& pipe, int64_t indicesUbFactor, int64_t indicesNum, COM_T n)
{
    int64_t totalBlocks = ops::Ceil(indicesNum, indicesUbFactor);
    int64_t usedCoreNum = AscendC::Std::min(totalBlocks, static_cast<int64_t>(GetBlockNum()));
    int64_t tailIndicesUbFactor = indicesNum - (totalBlocks - 1) * indicesUbFactor; // 得到尾块大小
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= usedCoreNum) {
        return;
    }

    int64_t tailBlocksPerCore = totalBlocks / usedCoreNum;
    int64_t frontBlocksPerCore = totalBlocks % usedCoreNum == 0 ? tailBlocksPerCore : tailBlocksPerCore + 1;
    int64_t frontCoreNum = totalBlocks % usedCoreNum;
    int64_t tailCoreNum = usedCoreNum - frontCoreNum;

    // 表示当前核要处理的块数, 处理的块的索引范围: [start, end)
    uint64_t loop = 0;
    uint64_t start = 0;
    uint64_t end = 0;
    if (blockIdx < frontCoreNum) {
        loop = frontBlocksPerCore;
        start = frontBlocksPerCore * blockIdx;
        end = start + loop;
    } else {
        loop = tailBlocksPerCore;
        start = frontBlocksPerCore * frontCoreNum + (blockIdx - frontCoreNum) * tailBlocksPerCore;
        end = start + loop;
    }

    int64_t vfLen = platform::GetVRegSize() / sizeof(INDEX_TYPE);
    int64_t indicesBuffSize = ops::CeilDiv(indicesUbFactor + 1, vfLen) * vfLen * sizeof(INDEX_TYPE) + UB_AGLIN_VALUE;
    pipe.Reset();
    pipe.InitBuffer(indicesQueue_, DB_BUFFER, indicesUbFactor * sizeof(INDEX_TYPE));
    pipe.InitBuffer(indicesBuff_, indicesBuffSize);
    pipe.InitBuffer(uniqueIdBuff_, (indicesUbFactor + 1) * sizeof(int32_t));

    int64_t offset = 0;
    for (int64_t i = start; i < end; i++) {
        offset = i * indicesUbFactor;
        // 尾块场景
        if (i == totalBlocks - 1) {
            CopyInIndices(offset, tailIndicesUbFactor);
            FillMaskWithUniqueIndices(n, tailIndicesUbFactor);
            break;
        }

        CopyInIndices(offset, indicesUbFactor);
        FillMaskWithUniqueIndices(n, indicesUbFactor);
    }
}

}
#endif  // INDEX_FILL_COMMON_H
