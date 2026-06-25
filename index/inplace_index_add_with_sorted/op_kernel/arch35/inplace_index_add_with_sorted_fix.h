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
 * \file inplace_index_add_with_sorted_fix.h
 * \brief A5 (ascend950) Fix kernel implementation with MicroAPI SimdVf
 */
#ifndef INPLACE_INDEX_ADD_WITH_SORTED_ARCH35_FIX_H_
#define INPLACE_INDEX_ADD_WITH_SORTED_ARCH35_FIX_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "inplace_index_add_with_sorted_struct.h"

using namespace AscendC;

constexpr int64_t BUFFER_NUM = 1;
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t NUM_TWO = 2;
constexpr int64_t INDEX_UB_NUM = 1536;
constexpr uint32_t B32_REP_SIZE = 256 / sizeof(float);  // = 64

constexpr MicroAPI::CastTrait castTraitB162B32 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};

constexpr MicroAPI::CastTrait castTraitB322B16 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::NO_SAT,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

// ============================================================================
// VF Helper: ceil alignment
// ============================================================================
__aicore__ inline int64_t CeilAlignFix(int64_t val, int64_t align)
{
    return ((val + align - 1) / align) * align;
}

// ============================================================================
// 4 VF functions — zero-branch linear SIMD pipeline
// ============================================================================

// ---------- F16/BF16 No-Alpha Main ----------
template <typename T>
__simd_vf__ inline void IndexAddSimdVfMain(
    __ubuf__ T* selfUb, __ubuf__ T* valueUb,
    __ubuf__ T* outUb, uint32_t repeat)
{
    MicroAPI::MaskReg maskB32 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

    for (uint32_t r = 0; r < repeat; ++r) {
        uint32_t offset = r * B32_REP_SIZE;
        MicroAPI::RegTensor<float> selfB32, valueB32, outB32;
        MicroAPI::RegTensor<T> selfB16, valueB16, outB16;

        MicroAPI::LoadAlign<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(selfB16,  selfUb  + offset);
        MicroAPI::LoadAlign<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(valueB16, valueUb + offset);
        MicroAPI::Cast<float, T, castTraitB162B32>(selfB32,  selfB16,  maskB32);
        MicroAPI::Cast<float, T, castTraitB162B32>(valueB32, valueB16, maskB32);
        MicroAPI::Add(outB32, selfB32, valueB32, maskB32);
        MicroAPI::Cast<T, float, castTraitB322B16>(outB16, outB32, maskB32);
        MicroAPI::StoreAlign<T, MicroAPI::StoreDist::DIST_PACK_B32>(outUb + offset, outB16, maskB32);
    }
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
}

// ---------- F16/BF16 No-Alpha Tail ----------
template <typename T>
__simd_vf__ inline void IndexAddSimdVfTail(
    __ubuf__ T* selfUb, __ubuf__ T* valueUb,
    __ubuf__ T* outUb, uint32_t tailOffset, uint32_t tail)
{
    MicroAPI::MaskReg maskTail = MicroAPI::UpdateMask<float>(tail);
    MicroAPI::RegTensor<float> selfB32, valueB32, outB32;
    MicroAPI::RegTensor<T> selfB16, valueB16, outB16;

    MicroAPI::LoadAlign<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(selfB16,  selfUb  + tailOffset);
    MicroAPI::LoadAlign<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(valueB16, valueUb + tailOffset);
    MicroAPI::Cast<float, T, castTraitB162B32>(selfB32,  selfB16,  maskTail);
    MicroAPI::Cast<float, T, castTraitB162B32>(valueB32, valueB16, maskTail);
    MicroAPI::Add(outB32, selfB32, valueB32, maskTail);
    MicroAPI::Cast<T, float, castTraitB322B16>(outB16, outB32, maskTail);
    MicroAPI::StoreAlign<T, MicroAPI::StoreDist::DIST_PACK_B32>(outUb + tailOffset, outB16, maskTail);
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
}

// ---------- F16/BF16 Alpha Main ----------
template <typename T>
__simd_vf__ inline void IndexAddSimdVfAlphaMain(
    __ubuf__ T* selfUb, __ubuf__ T* valueUb,
    __ubuf__ T* outUb, uint32_t repeat, float alphaVal)
{
    MicroAPI::MaskReg maskB32 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

    for (uint32_t r = 0; r < repeat; ++r) {
        uint32_t offset = r * B32_REP_SIZE;
        MicroAPI::RegTensor<float> selfB32, valueB32, scaledB32, outB32;
        MicroAPI::RegTensor<T> selfB16, valueB16, outB16;

        MicroAPI::LoadAlign<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(selfB16,  selfUb  + offset);
        MicroAPI::LoadAlign<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(valueB16, valueUb + offset);
        MicroAPI::Cast<float, T, castTraitB162B32>(selfB32,  selfB16,  maskB32);
        MicroAPI::Cast<float, T, castTraitB162B32>(valueB32, valueB16, maskB32);
        MicroAPI::Muls(scaledB32, valueB32, alphaVal, maskB32);
        MicroAPI::Add(outB32, selfB32, scaledB32, maskB32);
        MicroAPI::Cast<T, float, castTraitB322B16>(outB16, outB32, maskB32);
        MicroAPI::StoreAlign<T, MicroAPI::StoreDist::DIST_PACK_B32>(outUb + offset, outB16, maskB32);
    }
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
}

// ---------- F16/BF16 Alpha Tail ----------
template <typename T>
__simd_vf__ inline void IndexAddSimdVfAlphaTail(
    __ubuf__ T* selfUb, __ubuf__ T* valueUb,
    __ubuf__ T* outUb, uint32_t tailOffset, uint32_t tail, float alphaVal)
{
    MicroAPI::MaskReg maskTail = MicroAPI::UpdateMask<float>(tail);
    MicroAPI::RegTensor<float> selfB32, valueB32, scaledB32, outB32;
    MicroAPI::RegTensor<T> selfB16, valueB16, outB16;

    MicroAPI::LoadAlign<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(selfB16,  selfUb  + tailOffset);
    MicroAPI::LoadAlign<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(valueB16, valueUb + tailOffset);
    MicroAPI::Cast<float, T, castTraitB162B32>(selfB32,  selfB16,  maskTail);
    MicroAPI::Cast<float, T, castTraitB162B32>(valueB32, valueB16, maskTail);
    MicroAPI::Muls(scaledB32, valueB32, alphaVal, maskTail);
    MicroAPI::Add(outB32, selfB32, scaledB32, maskTail);
    MicroAPI::Cast<T, float, castTraitB322B16>(outB16, outB32, maskTail);
    MicroAPI::StoreAlign<T, MicroAPI::StoreDist::DIST_PACK_B32>(outUb + tailOffset, outB16, maskTail);
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
}

// ============================================================================
// A5 Fix Kernel Class
// ============================================================================
template <typename T>
class InplaceIndexAddWithSortedFix
{
public:
    __aicore__ inline InplaceIndexAddWithSortedFix(
        TPipe* pipeIn, const InplaceIndexAddWithSortedTilingData* __restrict tilingData)
    {
        pipe = pipeIn;
        coreId = GetBlockIdx();
        usedCoreNum = tilingData->usedCoreNum;
        enableAlpha = tilingData->enableAlpha;
        eachIndexCountFix = tilingData->eachIndexCount;
        lastIndexCountFix = tilingData->lastIndexCount;
        inputCountFix = tilingData->inputCount;
        indicesCountFix = tilingData->indicesCount;
        updatesCountFix = tilingData->updatesCount;
        updatesOneTime = tilingData->updatesOneTime;
        maxSize = tilingData->maxSize;
        eachNumFix = tilingData->eachNum;
        eachLoopFix = tilingData->eachLoop;
        eachTailFix = tilingData->eachTail;
        eachUBIndexRound = tilingData->eachUBIndexRound;
        eachUBIndexCount = tilingData->eachUBIndexCount;
        eachUBIndexTail = tilingData->eachUBIndexTail;
        lastUBIndexRound = tilingData->lastUBIndexRound;
        lastUBIndexCount = tilingData->lastUBIndexCount;
        lastUBIndexTail = tilingData->lastUBIndexTail;

        currentUBIndexRound = coreId == (usedCoreNum - 1) ? lastUBIndexRound : eachUBIndexRound;
        currentIndexCount = coreId == (usedCoreNum - 1) ? lastUBIndexCount : eachUBIndexCount;
        currentUBIndexTail = coreId == (usedCoreNum - 1) ? lastUBIndexTail : eachUBIndexTail;
    }

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR value, GM_ADDR sorted_indices, GM_ADDR pos, GM_ADDR alpha)
    {
        inputGmFix.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(var), inputCountFix);
        valueGmFix.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(value), updatesCountFix);
        if (enableAlpha == 1) {
            alphaGmFix.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alpha), 1);
            alphaDataFix = alphaGmFix.GetValue(0);
            if (alphaDataFix == static_cast<float>(1.0)) {
                enableAlpha = 0;
            }
        }
        indicesGmFix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sorted_indices), indicesCountFix);
        posGmFix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos), indicesCountFix);
        finalIndex = indicesGmFix.GetValue(indicesCountFix - 1);
        pipe->InitBuffer(inQueueSelfFix, BUFFER_NUM, maxSize * sizeof(T));
        pipe->InitBuffer(inQueueValueFix, BUFFER_NUM, maxSize * sizeof(T));
        pipe->InitBuffer(inQueueIndex, 1, NUM_TWO * INDEX_UB_NUM * sizeof(int32_t));
        pipe->InitBuffer(outQueueOutFix, BUFFER_NUM, maxSize * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        if (coreId != 0) {
            int64_t lastOffset = eachIndexCountFix * coreId - 1;
            lastCoreIndex = indicesGmFix.GetValue(lastOffset);
        }
        for (int64_t i = 0; i < eachLoopFix; ++i) {
            currentEachNum = i == eachLoopFix - 1 ? eachTailFix : eachNumFix;
            currentEachNumAlign = CeilAlignFix(currentEachNum, BLOCK_SIZE);
            AvgProcess(i);
            if (coreId == usedCoreNum - 1 && lastCoreIndex != finalIndex) {
                CopyOut(finalIndex, i, currentEachNum);
                continue;
            } else if (coreId == usedCoreNum - 1) {
                continue;
            }
            PipeBarrier<PIPE_ALL>();
            SameIndexProcess(i);
        }
    }

private:
    __aicore__ inline void AvgProcess(int64_t loopIdx)
    {
        int32_t updateIndex, updatePos, lastUpdateIndex = -1;
        bool firstMov = true;
        for (int64_t idxRound = 0; idxRound < currentUBIndexRound; ++idxRound) {
            currentEachIndex = idxRound == currentUBIndexRound - 1 ? currentUBIndexTail : currentIndexCount;
            indexLocal = inQueueIndex.AllocTensor<int32_t>();
            int64_t indexOffset = coreId * eachIndexCountFix + idxRound * eachUBIndexCount;
            DataCopyPadExtParams<int32_t> tPadParams = {false, 0, 0, static_cast<int32_t>(0)};
            DataCopyExtParams updatesExtParams = {
                (uint16_t)1, static_cast<uint32_t>(currentEachIndex * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(indexLocal, indicesGmFix[indexOffset], updatesExtParams, tPadParams);
            DataCopyPad(indexLocal[INDEX_UB_NUM], posGmFix[indexOffset], updatesExtParams, tPadParams);
            event_t eventIDMTE2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
            SetFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
            WaitFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
            for (int64_t j = 0; j < currentEachIndex; ++j) {
                int64_t indicesOffset = INDEX_UB_NUM + j;
                updateIndex = indexLocal.GetValue(j);
                if (coreId != 0 && updateIndex == lastCoreIndex) {
                    continue;
                }
                bool ifSyncIn = firstMov || updateIndex != lastUpdateIndex;
                bool ifSyncOut = (!firstMov && updateIndex != lastUpdateIndex);
                if (ifSyncOut) {
                    CopyOut(lastUpdateIndex, loopIdx, currentEachNum);
                }
                updatePos = indexLocal.GetValue(indicesOffset);
                event_t eventIDSToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE2));
                SetFlag<HardEvent::S_MTE2>(eventIDSToMTE2);
                WaitFlag<HardEvent::S_MTE2>(eventIDSToMTE2);
                if (ifSyncIn) {
                    CopySelfIn(updateIndex, loopIdx, currentEachNum);
                }
                CopyValueIn(updatePos, loopIdx, currentEachNum);
                Compute(currentEachNumAlign);
                lastUpdateIndex = updateIndex;
                firstMov = false;
            }
            inQueueIndex.FreeTensor(indexLocal);
        }
    }

    __aicore__ inline void SameIndexProcess(int64_t loopIdx)
    {
        int32_t lastIndex = indicesGmFix.GetValue(eachIndexCountFix * (coreId + 1) - 1);
        int32_t nextIndex = indicesGmFix.GetValue(eachIndexCountFix * (coreId + 1));
        bool ifContinue = lastIndex == nextIndex;
        int32_t updatePos = 0;
        int64_t offset = 0;
        if ((coreId != 0 && lastCoreIndex == lastIndex)) {
            return;
        }
        if (!ifContinue) {
            CopyOut(lastIndex, loopIdx, currentEachNum);
            return;
        }
        while (ifContinue) {
            int64_t indicesOffset = eachIndexCountFix * (coreId + 1) + offset;
            updatePos = posGmFix.GetValue(indicesOffset);
            nextIndex = indicesGmFix.GetValue(indicesOffset);
            event_t eventIDSToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE2));
            SetFlag<HardEvent::S_MTE2>(eventIDSToMTE2);
            WaitFlag<HardEvent::S_MTE2>(eventIDSToMTE2);
            CopyValueIn(updatePos, loopIdx, currentEachNum);
            Compute(currentEachNumAlign);
            offset += 1;
            indicesOffset = eachIndexCountFix * (coreId + 1) + offset;
            if (indicesOffset >= indicesCountFix) {
                break;
            }
            nextIndex = indicesGmFix.GetValue(indicesOffset);
            ifContinue = lastIndex == nextIndex;
        }
        CopyOut(lastIndex, loopIdx, currentEachNum);
        offset = 0;
        ifContinue = true;
    }

    __aicore__ inline void CopySelfIn(int32_t index, int64_t progress, int64_t dataLen)
    {
        inputLocal = inQueueSelfFix.AllocTensor<T>();
        DataCopyPadExtParams<T> tPadParams = {false, 0, 0, static_cast<T>(0)};
        DataCopyExtParams updatesExtParams = {(uint16_t)1, static_cast<uint32_t>(dataLen * sizeof(T)), 0, 0, 0};
        DataCopyPad(inputLocal, inputGmFix[index * updatesOneTime + progress * maxSize], updatesExtParams, tPadParams);
        inQueueSelfFix.EnQue(inputLocal);
        inputLocal = inQueueSelfFix.DeQue<T>();
        // A5: no Cast to calcSelfBuf (VF handles B16→B32 internally)
        outLocal = outQueueOutFix.AllocTensor<T>();
    }

    __aicore__ inline void CopyValueIn(int32_t index, int64_t progress, int64_t dataLen)
    {
        valueLocal = inQueueValueFix.AllocTensor<T>();
        DataCopyPadExtParams<T> tPadParams = {false, 0, 0, static_cast<T>(0)};
        DataCopyExtParams updatesExtParams = {(uint16_t)1, static_cast<uint32_t>(dataLen * sizeof(T)), 0, 0, 0};
        DataCopyPad(valueLocal, valueGmFix[index * updatesOneTime + progress * maxSize], updatesExtParams, tPadParams);
        inQueueValueFix.EnQue(valueLocal);
    }

    __aicore__ inline void Compute(int64_t dataLenAlign)
    {
        valueLocal = inQueueValueFix.DeQue<T>();

        __ubuf__ T* selfUb  = reinterpret_cast<__ubuf__ T*>(inputLocal.GetPhyAddr());
        __ubuf__ T* valueUb = reinterpret_cast<__ubuf__ T*>(valueLocal.GetPhyAddr());
        __ubuf__ T* outUb   = reinterpret_cast<__ubuf__ T*>(outLocal.GetPhyAddr());

        PipeBarrier<PIPE_V>();

        uint32_t repeat = static_cast<uint32_t>(dataLenAlign) / B32_REP_SIZE;
        uint32_t tail   = static_cast<uint32_t>(dataLenAlign) - repeat * B32_REP_SIZE;
        uint32_t tailOffset = repeat * B32_REP_SIZE;

        if (enableAlpha == 1) {
            IndexAddSimdVfAlphaMain<T>(selfUb, valueUb, outUb, repeat, alphaDataFix);
            if (tail > 0) {
                IndexAddSimdVfAlphaTail<T>(selfUb, valueUb, outUb, tailOffset, tail, alphaDataFix);
            }
        } else {
            IndexAddSimdVfMain<T>(selfUb, valueUb, outUb, repeat);
            if (tail > 0) {
                IndexAddSimdVfTail<T>(selfUb, valueUb, outUb, tailOffset, tail);
            }
        }

        inQueueValueFix.FreeTensor(valueLocal);
    }

    __aicore__ inline void CopyOut(int32_t index, int64_t progress, int64_t dataLen)
    {
        // A5: VF already wrote result directly to outLocal, no Cast needed
        inQueueSelfFix.FreeTensor(inputLocal);
        PipeBarrier<PIPE_V>();
        outQueueOutFix.EnQue(outLocal);
        outLocal = outQueueOutFix.DeQue<T>();
        DataCopyExtParams updatesExtParams = {(uint16_t)1, static_cast<uint32_t>(dataLen * sizeof(T)), 0, 0, 0};
        DataCopyPad(inputGmFix[index * updatesOneTime + progress * maxSize], outLocal, updatesExtParams);
        outQueueOutFix.FreeTensor(outLocal);
    }

private:
    TPipe* pipe;
    GlobalTensor<T> inputGmFix;
    GlobalTensor<T> valueGmFix;
    GlobalTensor<float> alphaGmFix;
    GlobalTensor<int32_t> indicesGmFix;
    GlobalTensor<int32_t> posGmFix;
    LocalTensor<T> inputLocal;
    LocalTensor<T> valueLocal;
    LocalTensor<T> outLocal;
    LocalTensor<int32_t> indexLocal;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueSelfFix;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueValueFix;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueIndex;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueOutFix;

    int64_t coreId;
    int32_t usedCoreNum;
    int32_t enableAlpha;
    int64_t eachIndexCountFix;
    int64_t lastIndexCountFix;
    int64_t inputCountFix;
    int64_t indicesCountFix;
    int64_t updatesCountFix;
    int64_t updatesOneTime;
    int64_t maxSize;
    int64_t eachNumFix;
    int64_t eachLoopFix;
    int64_t eachTailFix;
    int64_t currentEachIndex;
    int32_t finalIndex;
    int64_t currentUBIndexRound;
    int64_t currentIndexCount;
    int64_t currentUBIndexTail;
    int64_t currentEachNum;
    int64_t currentEachNumAlign;
    int32_t lastCoreIndex = -1;
    int64_t eachUBIndexRound = 1;
    int64_t eachUBIndexCount = 1;
    int64_t eachUBIndexTail = 0;
    int64_t lastUBIndexRound = 1;
    int64_t lastUBIndexCount = 1;
    int64_t lastUBIndexTail = 0;
    float alphaDataFix;
};

#endif // INPLACE_INDEX_ADD_WITH_SORTED_ARCH35_FIX_H_
