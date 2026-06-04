/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the 'License').
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dynamic_quant_regbase_split_row_pertensor.h
 * \brief pertensor场景下无smooth时，退化为elementwise分核：所有维度合并为1D，按元素均匀分核，innerLoop分段加载
 *
 * 执行流程：
 * Phase 1 - Compute Scale:
 *   1. 每个chunk: CopyIn X → VF reduce → 写partial max/min到workspace
 *   2. SyncAll
 *   3. 从workspace读入所有partial max/min
 *   4. VF reduce计算全局scale/offset
 *   5. Core 0写scale到GM
 *   6. SyncAll
 *
 * Phase 2 - Quantize:
 *   7. 每个chunk: CopyIn X（同样切分）→ 用scale计算Y → CopyOut Y
 */
#ifndef DYNAMIC_QUANT_REGBASE_SPLIT_ROW_PERTENSOR_H
#define DYNAMIC_QUANT_REGBASE_SPLIT_ROW_PERTENSOR_H

#include <cmath>
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "dynamic_quant_regbase_base.h"

namespace DynamicQuantSplitRowPerTensorOpt {
using namespace AscendC;

constexpr uint32_t DOUBLE_BUFFER_NUM = 2;
constexpr uint32_t FIFTEEN = 15;
constexpr uint32_t SIXTEEN = 16;
constexpr uint32_t THIRTY_ONE = 31;
constexpr uint32_t THIRTY_TWO = 32;
constexpr uint32_t SIXTY_THREE = 63;
constexpr uint32_t SIXTY_FOUR = 64;
constexpr uint32_t TWO_FIVE_SIX = 256;
constexpr uint32_t EIGHT = 8;
constexpr uint32_t ONE = 1;
constexpr float FP8_E5M2_MAX_VALUE = 57344.0f;
constexpr float FP8_E4M3FN_MAX_VALUE = 448.0f;
constexpr float HIFLOAT8_MAX_VALUE = 32768.0f;
constexpr float INT8_MAX_VALUE = 127.0f;
constexpr float INT4_MAX_VALUE = 7.0f;
constexpr float FP8_E5M2_MAX_VALUE_NO_SYM = 114688.0f;
constexpr float FP8_E4M3FN_MAX_VALUE_NO_SYM = 896.0f;
constexpr float HIFLOAT8_MAX_VALUE_NO_SYM = 65536.0f;
constexpr float INT8_MAX_VALUE_NO_SYM = 255.0f;
constexpr float INT4_MAX_VALUE_NO_SYM = 15.0f;
constexpr float MIN_FLOAT_VALUE = -INFINITY;
constexpr float MAX_FLOAT_VALUE = INFINITY;

template <typename T, typename yDtype, bool isSymmertrical>
class DynamicQuantSplitRowPertensor {
public:
    using yCopyDtype = std::conditional_t<IsSameType<yDtype, int4b_t>::value, uint8_t, yDtype>;
    __aicore__ inline DynamicQuantSplitRowPertensor(TPipe *pipe) { pPipe = pipe; }
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR smooth_scales, GM_ADDR y, GM_ADDR scale, GM_ADDR offset,
                                GM_ADDR workSpace, const DynamicQuantTilingDataArch35& tilingData);
    __aicore__ inline void Process();
private:
    __aicore__ inline void SetMaxValue();
    __aicore__ inline void ParseTilingData(const DynamicQuantTilingDataArch35& tilingData);

    // Phase 1
    __aicore__ inline void ProcessScale();
    __aicore__ inline void ProcessScaleRow();
    __aicore__ inline void ProcessScaleCol();

    // Phase 2
    __aicore__ inline void ProcessY();

    // Data movement
    __aicore__ inline void CopyInByEle(int64_t offset, uint32_t elementNum, uint8_t rightPadding);
    __aicore__ inline void CopyOutY(int64_t offset, uint32_t element);
    __aicore__ inline void CopyUB2Workspace(int64_t wsOffset, int64_t size);
    __aicore__ inline void CopyWorkspace2UB(int64_t wsOffset, uint32_t elementNum);

    // Compute
    __aicore__ inline void ComputeMaxRowScale(uint32_t elementNum);
    __aicore__ inline void ComputeMaxColScale(uint32_t elementNum, __local_mem__ float* maxAddr,
                                               __local_mem__ float* minAddr, __local_mem__ float* scaleAddr,
                                               __local_mem__ float* offsetAddr);
    __aicore__ inline void ComputeY(uint32_t elementNum, __local_mem__ float* scaleAddr, __local_mem__ float* offsetAddr);

    // VF functions
    __aicore__ inline void ComputeMaxRowScaleVF(__local_mem__ T* inLocalAddr,
                                                 __local_mem__ float* scaleLocalAddr, __local_mem__ float* maxLocalAddr,
                                                 __local_mem__ float* minLocalAddr, uint32_t elementNum);
    __aicore__ inline void ComputeMaxColScaleVF(__local_mem__ float* scaleLocalAddr, __local_mem__ float* scaleOutLocalAddr,
                                                 __local_mem__ float* maxLocalAddr, __local_mem__ float* maxOutLocalAddr,
                                                 __local_mem__ float* minLocalAddr, __local_mem__ float* minOutLocalAddr,
                                                 uint32_t elementNum);
    __aicore__ inline void ComputeScaleSymVF(__local_mem__ float* maxLocalAddr, __local_mem__ float* minLocalAddr,
                                              __local_mem__ float* scaleLocalAddr, uint32_t elementNum);
    __aicore__ inline void ComputeOffsetSymVF(__local_mem__ float* maxLocalAddr, __local_mem__ float* scaleLocalAddr,
                                               __local_mem__ float* offsetLocalAddr, uint32_t elementNum);
    __aicore__ inline void ComputeYVF(__local_mem__ T* inLocalAddr,
                                       __local_mem__ yCopyDtype* outAddr, __local_mem__ float* scaleLocalAddr,
                                       __local_mem__ float* offsetLocalAddr, uint32_t elementNum);

private:
    TPipe* pPipe = nullptr;
    DynamicQuantTilingDataArch35 tilingData_;

    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> scaleToWorkSpaceQueue;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> scaleFromWorkSpaceQueue;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> MaxToWorkSpaceQueue;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> MaxFromWorkSpaceQueue;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> MinToWorkSpaceQueue;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> MinFromWorkSpaceQueue;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> MaxOutQueue;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> MinOutQueue;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> scaleOutQueue;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> offsetQueue;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> outQueue;

    GlobalTensor<T> inGm;
    GlobalTensor<yCopyDtype> outGm;
    GlobalTensor<float> scaleGm;
    GlobalTensor<float> offsetGm;
    GlobalTensor<float> workspaceTmp1;
    GlobalTensor<float> workspaceTmp2;

    uint32_t blockIdx;
    uint32_t myEleNum;       // total elements this core processes
    int64_t myOffset;        // 1D offset in GM for this core's chunk
    uint32_t numChunks;      // number of full chunks
    uint32_t tailChunkSize;  // size of tail chunk (0 if no tail)
    uint32_t totalChunks;    // numChunks + (tailChunkSize > 0 ? 1 : 0)

    float maxValue = 0.0f;
    float maxValueNoSym = 0.0f;

    constexpr static AscendC::MicroAPI::CastTrait castTrait0 = {
        AscendC::MicroAPI::RegLayout::ZERO,
        AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        RoundMode::UNKNOWN};
    constexpr static AscendC::MicroAPI::CastTrait castTraitOne = {
        AscendC::MicroAPI::RegLayout::ONE,
        AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        RoundMode::UNKNOWN};
    constexpr static AscendC::MicroAPI::CastTrait castTraitF32toB16 = {
        AscendC::MicroAPI::RegLayout::ZERO,
        AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        RoundMode::CAST_RINT};
    constexpr static AscendC::MicroAPI::CastTrait castTraitF32toB16One = {
        AscendC::MicroAPI::RegLayout::ONE,
        AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        RoundMode::CAST_RINT};
    constexpr static AscendC::MicroAPI::CastTrait castTraitF32toI16 = {
        AscendC::MicroAPI::RegLayout::ZERO,
        AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        RoundMode::CAST_RINT};
    constexpr static AscendC::MicroAPI::CastTrait castTraitI16toF16 = {
        AscendC::MicroAPI::RegLayout::ZERO,
        AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        RoundMode::CAST_ROUND};
    constexpr static AscendC::MicroAPI::CastTrait castTraitF16toI8 = {
        AscendC::MicroAPI::RegLayout::ZERO,
        AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        RoundMode::CAST_TRUNC};
    constexpr static AscendC::MicroAPI::CastTrait castTrait32tofp8 = {
        AscendC::MicroAPI::RegLayout::ZERO,
        AscendC::MicroAPI::SatMode::SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        RoundMode::CAST_RINT};
    constexpr static AscendC::MicroAPI::CastTrait castTrait32toh8 = {
        AscendC::MicroAPI::RegLayout::ZERO,
        AscendC::MicroAPI::SatMode::SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        RoundMode::CAST_ROUND};
};

// ============================================================================
// Init and Setup
// ============================================================================

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::ParseTilingData(
    const DynamicQuantTilingDataArch35& tilingData)
{
    tilingData_.coreNum = tilingData.coreNum;
    tilingData_.rowLen = tilingData.rowLen;               // segLen (chunk size per head core)
    tilingData_.headCoreNum = tilingData.headCoreNum;
    tilingData_.rowPerTailCore = tilingData.rowPerTailCore; // tailLen (chunk size for tail core)
    tilingData_.innerLoopEle = tilingData.innerLoopEle;     // UB-limited chunk size
    tilingData_.innerLoopTimes = tilingData.innerLoopTimes; // numChunks
    tilingData_.innerLoopTail = tilingData.innerLoopTail;   // tailChunkSize
    tilingData_.dstTypeMax = tilingData.dstTypeMax;
}

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::SetMaxValue() {
    if constexpr (IsSameType<yDtype, int8_t>::value) {
        maxValue = INT8_MAX_VALUE;
        maxValueNoSym = INT8_MAX_VALUE_NO_SYM;
    } else if constexpr (IsSameType<yDtype, int4b_t>::value) {
        maxValue = INT4_MAX_VALUE;
        maxValueNoSym = INT4_MAX_VALUE_NO_SYM;
    } else if constexpr (IsSameType<yDtype, fp8_e5m2_t>::value) {
        maxValue = FP8_E5M2_MAX_VALUE;
        maxValueNoSym = FP8_E5M2_MAX_VALUE_NO_SYM;
    } else if constexpr (IsSameType<yDtype, fp8_e4m3fn_t>::value) {
        maxValue = FP8_E4M3FN_MAX_VALUE;
        maxValueNoSym = FP8_E4M3FN_MAX_VALUE_NO_SYM;
    } else if constexpr (IsSameType<yDtype, hifloat8_t>::value) {
        maxValue = tilingData_.dstTypeMax;
        maxValueNoSym = tilingData_.dstTypeMax * DynamicQuantNDOpt::SYM_RANGE_MULTI;
    }
}

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::Init(
    GM_ADDR x, GM_ADDR smooth_scales, GM_ADDR y, GM_ADDR scale, GM_ADDR offset,
    GM_ADDR workSpace, const DynamicQuantTilingDataArch35& tilingData)
{
    DynamicQuantNDOpt::SetFloatOverflowModeForRegbase<yDtype>();
    blockIdx = GetBlockIdx();
    ParseTilingData(tilingData);

    // 1D elementwise: each core gets a contiguous chunk
    if (blockIdx < tilingData_.headCoreNum) {
        myEleNum = tilingData_.rowLen; // segLen
    } else {
        myEleNum = tilingData_.rowPerTailCore; // tailLen
    }
    myOffset = static_cast<int64_t>(blockIdx) * tilingData_.rowLen;

    // Compute chunk breakdown based on myEleNum
    numChunks = myEleNum / tilingData_.innerLoopEle;
    tailChunkSize = myEleNum % tilingData_.innerLoopEle;
    totalChunks = numChunks + (tailChunkSize > 0 ? 1 : 0);

    // Set GM buffers
    uint32_t sizeHalfLen = (myEleNum + FIFTEEN) / SIXTEEN * SIXTEEN;
    inGm.SetGlobalBuffer((__gm__ T*)x + myOffset, sizeHalfLen);

    if constexpr (IsSameType<yDtype, int4b_t>::value) {
        uint32_t outAlignLen = (myEleNum + SIXTY_THREE) / SIXTY_FOUR * SIXTY_FOUR;
        outGm.SetGlobalBuffer((__gm__ yCopyDtype*)y + (myOffset / 2), outAlignLen);
    } else {
        uint32_t outAlignLen = (myEleNum + THIRTY_ONE) / THIRTY_TWO * THIRTY_TWO;
        outGm.SetGlobalBuffer((__gm__ yCopyDtype*)y + myOffset, outAlignLen);
    }

    if (blockIdx == 0) {
        scaleGm.SetGlobalBuffer((__gm__ float*)scale, 1);
    }

    // Workspace layout: each core writes 1 entry (final reduced result)
    // workspaceTmp1[blockIdx] = max (or abs_max for sym)
    // workspaceTmp2[blockIdx] = min (asymmetric only)
    uint32_t totalWsEntries = tilingData_.coreNum;
    if constexpr (isSymmertrical == false) {
        offsetGm.SetGlobalBuffer((__gm__ float*)offset);
        workspaceTmp1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workSpace), totalWsEntries);
        workspaceTmp2.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(workSpace + totalWsEntries * sizeof(float)),
            totalWsEntries);
        pPipe->InitBuffer(offsetQueue, DOUBLE_BUFFER_NUM, TWO_FIVE_SIX);
        pPipe->InitBuffer(MaxOutQueue, DOUBLE_BUFFER_NUM, TWO_FIVE_SIX);
        pPipe->InitBuffer(MinOutQueue, DOUBLE_BUFFER_NUM, TWO_FIVE_SIX);
        pPipe->InitBuffer(MaxToWorkSpaceQueue, DOUBLE_BUFFER_NUM, TWO_FIVE_SIX);
        pPipe->InitBuffer(MaxFromWorkSpaceQueue, DOUBLE_BUFFER_NUM, TWO_FIVE_SIX);
        pPipe->InitBuffer(MinToWorkSpaceQueue, DOUBLE_BUFFER_NUM, TWO_FIVE_SIX);
        pPipe->InitBuffer(MinFromWorkSpaceQueue, DOUBLE_BUFFER_NUM, TWO_FIVE_SIX);
    } else {
        workspaceTmp1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workSpace), totalWsEntries);
        pPipe->InitBuffer(scaleToWorkSpaceQueue, DOUBLE_BUFFER_NUM, TWO_FIVE_SIX);
        pPipe->InitBuffer(scaleFromWorkSpaceQueue, DOUBLE_BUFFER_NUM, TWO_FIVE_SIX);
    }

    // Buffer sizes based on UB-limited chunk size
    uint32_t chunkSize = tilingData_.innerLoopEle;
    uint32_t chunkAlign = (chunkSize + FIFTEEN) / SIXTEEN * SIXTEEN;
    pPipe->InitBuffer(inQueue, DOUBLE_BUFFER_NUM, chunkAlign * sizeof(T));

    uint32_t outChunkAlign;
    if constexpr (IsSameType<yDtype, int4b_t>::value) {
        outChunkAlign = (chunkSize + SIXTY_THREE) / SIXTY_FOUR * SIXTY_FOUR;
    } else {
        outChunkAlign = (chunkSize + THIRTY_ONE) / THIRTY_TWO * THIRTY_TWO;
    }
    pPipe->InitBuffer(outQueue, DOUBLE_BUFFER_NUM, outChunkAlign * sizeof(yCopyDtype));
    pPipe->InitBuffer(scaleOutQueue, DOUBLE_BUFFER_NUM, TWO_FIVE_SIX);

    SetMaxValue();
}

// ============================================================================
// Main Process
// ============================================================================

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::Process()
{
    if (blockIdx >= tilingData_.coreNum) {
        return;
    }
    ProcessScale();
    ProcessY();
}

// ============================================================================
// Phase 1: Compute Scale
// ============================================================================

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::ProcessScale()
{
    ProcessScaleRow();
    SyncAll();
    ProcessScaleCol();
}

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::ProcessScaleRow()
{
    int64_t srcOffset = myOffset;

    // Init accumulator once for all chunks
    LocalTensor<float> maxLocal;
    LocalTensor<float> minLocal;
    LocalTensor<float> scaleLocal;

    if constexpr (isSymmertrical == false) {
        maxLocal = MaxToWorkSpaceQueue.AllocTensor<float>();
        AscendC::Duplicate(maxLocal, MIN_FLOAT_VALUE, 64, 1, 1, 8);
        MaxToWorkSpaceQueue.EnQue(maxLocal);

        minLocal = MinToWorkSpaceQueue.AllocTensor<float>();
        AscendC::Duplicate(minLocal, MAX_FLOAT_VALUE, 64, 1, 1, 8);
        MinToWorkSpaceQueue.EnQue(minLocal);
    } else {
        scaleLocal = scaleToWorkSpaceQueue.AllocTensor<float>();
        AscendC::Duplicate(scaleLocal, (float)0.0, 64, 1, 1, 8);
        scaleToWorkSpaceQueue.EnQue(scaleLocal);
    }

    // Process full chunks, accumulating into the same accumulator
    for (uint32_t i = 0; i < numChunks; i++) {
        CopyInByEle(srcOffset, tilingData_.innerLoopEle, 0);
        ComputeMaxRowScale(tilingData_.innerLoopEle);
        srcOffset += tilingData_.innerLoopEle;
    }

    // Process tail chunk
    if (tailChunkSize > 0) {
        uint8_t rightPadding = (tailChunkSize + FIFTEEN) / SIXTEEN * SIXTEEN - tailChunkSize;
        CopyInByEle(srcOffset, tailChunkSize, rightPadding);
        ComputeMaxRowScale(tailChunkSize);
    }

    // Write final result to workspace (one entry per core)
    CopyUB2Workspace(blockIdx, 1);
}

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::ProcessScaleCol()
{
    LocalTensor<float> MaxOutLocal;
    LocalTensor<float> MinOutLocal;
    LocalTensor<float> scaleOutLocal;
    LocalTensor<float> offsetLocal;
    __local_mem__ float* MaxOutLocalAddr;
    __local_mem__ float* MinOutLocalAddr;
    __local_mem__ float* scaleOutLocalAddr;
    __local_mem__ float* offsetLocalAddr;

    if constexpr (isSymmertrical == false) {
        MaxOutLocal = MaxOutQueue.AllocTensor<float>();
        AscendC::Duplicate(MaxOutLocal, MIN_FLOAT_VALUE, 64, 1, 1, 8);
        MaxOutLocalAddr = (__local_mem__ float*)MaxOutLocal.GetPhyAddr();

        MinOutLocal = MinOutQueue.AllocTensor<float>();
        AscendC::Duplicate(MinOutLocal, MAX_FLOAT_VALUE, 64, 1, 1, 8);
        MinOutLocalAddr = (__local_mem__ float*)MinOutLocal.GetPhyAddr();

        scaleOutLocal = scaleOutQueue.AllocTensor<float>();
        AscendC::Duplicate(scaleOutLocal, (float)0.0, 64, 1, 1, 8);
        scaleOutLocalAddr = (__local_mem__ float*)scaleOutLocal.GetPhyAddr();

        offsetLocal = offsetQueue.AllocTensor<float>();
        AscendC::Duplicate(offsetLocal, (float)0.0, 64, 1, 1, 8);
        offsetLocalAddr = (__local_mem__ float*)offsetLocal.GetPhyAddr();
    } else {
        scaleOutLocal = scaleOutQueue.AllocTensor<float>();
        AscendC::Duplicate(scaleOutLocal, (float)0.0, 64, 1, 1, 8);
        scaleOutLocalAddr = (__local_mem__ float*)scaleOutLocal.GetPhyAddr();
    }

    // Read ALL workspace values and reduce (one entry per core)
    uint32_t totalWsEntries = tilingData_.coreNum;
    CopyWorkspace2UB(0, totalWsEntries);
    ComputeMaxColScale(totalWsEntries, MaxOutLocalAddr, MinOutLocalAddr, scaleOutLocalAddr, offsetLocalAddr);

    if constexpr (isSymmertrical == false) {
        MaxOutQueue.FreeTensor(MaxOutLocal);
        MinOutQueue.FreeTensor(MinOutLocal);
        scaleOutQueue.EnQue(scaleOutLocal);
        offsetQueue.EnQue(offsetLocal);
    } else {
        scaleOutQueue.EnQue(scaleOutLocal);
    }
}

// ============================================================================
// Phase 2: Quantize
// ============================================================================

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::ProcessY()
{
    LocalTensor<float> scaleOutLocal = scaleOutQueue.DeQue<float>();
    __local_mem__ float* scaleOutLocalAddr = (__local_mem__ float*)scaleOutLocal.GetPhyAddr();
    LocalTensor<float> offsetLocal;
    __local_mem__ float* offsetLocalAddr = nullptr;

    if constexpr (isSymmertrical == false) {
        offsetLocal = offsetQueue.DeQue<float>();
        offsetLocalAddr = (__local_mem__ float*)offsetLocal.GetPhyAddr();
    }

    int64_t srcOffset = myOffset;
    int64_t dstOffset = 0;

    // Process full chunks
    for (uint32_t i = 0; i < numChunks; i++) {
        CopyInByEle(srcOffset, tilingData_.innerLoopEle, 0);
        ComputeY(tilingData_.innerLoopEle, scaleOutLocalAddr, offsetLocalAddr);
        CopyOutY(dstOffset, tilingData_.innerLoopEle);
        srcOffset += tilingData_.innerLoopEle;
        dstOffset += tilingData_.innerLoopEle;
    }

    // Process tail chunk
    if (tailChunkSize > 0) {
        uint8_t rightPadding = (tailChunkSize + FIFTEEN) / SIXTEEN * SIXTEEN - tailChunkSize;
        CopyInByEle(srcOffset, tailChunkSize, rightPadding);
        ComputeY(tailChunkSize, scaleOutLocalAddr, offsetLocalAddr);
        CopyOutY(dstOffset, tailChunkSize);
    }

    // Core 0 writes scale/offset to GM
    if (blockIdx == 0) {
        DataCopyParams copyParams{1, (uint16_t)(sizeof(float)), 0, 0};
        DataCopyPad(scaleGm[0], scaleOutLocal, copyParams);
        if constexpr (isSymmertrical == false) {
            DataCopyPad(offsetGm[0], offsetLocal, copyParams);
        }
    }
    scaleOutQueue.FreeTensor(scaleOutLocal);
    if constexpr (isSymmertrical == false) {
        offsetQueue.FreeTensor(offsetLocal);
    }
}

// ============================================================================
// Data Movement
// ============================================================================

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::CopyInByEle(
    int64_t offset, uint32_t elementNum, uint8_t rightPadding)
{
    LocalTensor<T> inLocal = inQueue.AllocTensor<T>();
    DataCopyExtParams copyParams = {1, static_cast<uint32_t>(elementNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, rightPadding, 0};
    DataCopyPad(inLocal, inGm[offset - myOffset], copyParams, padParams);
    inQueue.EnQue(inLocal);
}

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::CopyOutY(int64_t offset, uint32_t element)
{
    LocalTensor<yCopyDtype> outLocal = outQueue.DeQue<yCopyDtype>();
    DataCopyExtParams copyExtParams{(uint16_t)1, (uint16_t)(element * sizeof(yCopyDtype)), 0, 0, 0};
    
    if constexpr (IsSameType<yDtype, int4b_t>::value) {
        copyExtParams.blockLen = copyExtParams.blockLen >> 1;
        DataCopyPad(outGm[offset / 2], outLocal, copyExtParams);
    } else {
        DataCopyPad(outGm[offset], outLocal, copyExtParams);
    }
    outQueue.FreeTensor(outLocal);
}

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::CopyUB2Workspace(
    int64_t wsOffset, int64_t size)
{
    if constexpr (isSymmertrical == false) {
        auto tmp1 = MaxToWorkSpaceQueue.DeQue<float>();
        DataCopyPad(workspaceTmp1[wsOffset], tmp1, {1, (uint16_t)(size * sizeof(float)), 0, 0});
        MaxToWorkSpaceQueue.FreeTensor(tmp1);

        auto tmp2 = MinToWorkSpaceQueue.DeQue<float>();
        DataCopyPad(workspaceTmp2[wsOffset], tmp2, {1, (uint16_t)(size * sizeof(float)), 0, 0});
        MinToWorkSpaceQueue.FreeTensor(tmp2);
    } else {
        auto tmp1 = scaleToWorkSpaceQueue.DeQue<float>();
        DataCopyPad(workspaceTmp1[wsOffset], tmp1, {1, (uint16_t)(size * sizeof(float)), 0, 0});
        scaleToWorkSpaceQueue.FreeTensor(tmp1);
    }
}

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::CopyWorkspace2UB(
    int64_t wsOffset, uint32_t elementNum)
{
    if constexpr (isSymmertrical == false) {
        LocalTensor<float> MaxFromWorkSpaceLocal = MaxFromWorkSpaceQueue.AllocTensor<float>();
        DataCopyPad(MaxFromWorkSpaceLocal, workspaceTmp1[wsOffset],
                    {1, (uint16_t)(elementNum * sizeof(float)), 0, 0}, {false, 0, 0, 0});
        MaxFromWorkSpaceQueue.EnQue(MaxFromWorkSpaceLocal);

        LocalTensor<float> MinFromWorkSpaceLocal = MinFromWorkSpaceQueue.AllocTensor<float>();
        DataCopyPad(MinFromWorkSpaceLocal, workspaceTmp2[wsOffset],
                    {1, (uint16_t)(elementNum * sizeof(float)), 0, 0}, {false, 0, 0, 0});
        MinFromWorkSpaceQueue.EnQue(MinFromWorkSpaceLocal);
    } else {
        LocalTensor<float> scaleFromWorkSpaceLocal = scaleFromWorkSpaceQueue.AllocTensor<float>();
        DataCopyPad(scaleFromWorkSpaceLocal, workspaceTmp1[wsOffset],
                    {1, (uint16_t)(elementNum * sizeof(float)), 0, 0}, {false, 0, 0, 0});
        scaleFromWorkSpaceQueue.EnQue(scaleFromWorkSpaceLocal);
    }
}

// ============================================================================
// Compute Functions
// ============================================================================

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::ComputeMaxRowScale(uint32_t elementNum)
{
    LocalTensor<T> inLocal = inQueue.DeQue<T>();
    __local_mem__ T* inLocalAddr = (__local_mem__ T*)inLocal.GetPhyAddr();
    LocalTensor<float> maxToWorkSpaceLocal;
    __local_mem__ float* maxToWorkSpaceLocalAddr;
    LocalTensor<float> minToWorkSpaceLocal;
    __local_mem__ float* minToWorkSpaceLocalAddr;
    LocalTensor<float> scaleToWorkSpaceLocal;
    __local_mem__ float* scaleToWorkSpaceLocalAddr;

    if constexpr (isSymmertrical == false) {
        maxToWorkSpaceLocal = MaxToWorkSpaceQueue.DeQue<float>();
        maxToWorkSpaceLocalAddr = (__local_mem__ float*)maxToWorkSpaceLocal.GetPhyAddr();
        minToWorkSpaceLocal = MinToWorkSpaceQueue.DeQue<float>();
        minToWorkSpaceLocalAddr = (__local_mem__ float*)minToWorkSpaceLocal.GetPhyAddr();
    } else {
        scaleToWorkSpaceLocal = scaleToWorkSpaceQueue.DeQue<float>();
        scaleToWorkSpaceLocalAddr = (__local_mem__ float*)scaleToWorkSpaceLocal.GetPhyAddr();
    }
    ComputeMaxRowScaleVF(inLocalAddr, scaleToWorkSpaceLocalAddr,
                          maxToWorkSpaceLocalAddr, minToWorkSpaceLocalAddr, elementNum);
    if constexpr (isSymmertrical == false) {
        MaxToWorkSpaceQueue.EnQue(maxToWorkSpaceLocal);
        MinToWorkSpaceQueue.EnQue(minToWorkSpaceLocal);
    } else {
        scaleToWorkSpaceQueue.EnQue(scaleToWorkSpaceLocal);
    }
    inQueue.FreeTensor(inLocal);
}

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::ComputeMaxColScale(
    uint32_t elementNum, __local_mem__ float* maxAddr, __local_mem__ float* minAddr,
    __local_mem__ float* scaleAddr, __local_mem__ float* offsetAddr)
{
    LocalTensor<float> maxFromWorkSpaceLocal;
    __local_mem__ float* maxFromWorkSpaceLocalAddr;
    LocalTensor<float> minFromWorkSpaceLocal;
    __local_mem__ float* minFromWorkSpaceLocalAddr;
    LocalTensor<float> scaleFromWorkSpaceLocal;
    __local_mem__ float* scaleFromWorkSpaceLocalAddr;

    if constexpr (isSymmertrical == false) {
        maxFromWorkSpaceLocal = MaxFromWorkSpaceQueue.DeQue<float>();
        maxFromWorkSpaceLocalAddr = (__local_mem__ float*)maxFromWorkSpaceLocal.GetPhyAddr();
        minFromWorkSpaceLocal = MinFromWorkSpaceQueue.DeQue<float>();
        minFromWorkSpaceLocalAddr = (__local_mem__ float*)minFromWorkSpaceLocal.GetPhyAddr();
        ComputeMaxColScaleVF(scaleFromWorkSpaceLocalAddr, scaleAddr, maxFromWorkSpaceLocalAddr, maxAddr,
                              minFromWorkSpaceLocalAddr, minAddr, elementNum);
        ComputeScaleSymVF(maxAddr, minAddr, scaleAddr, 1);
        ComputeOffsetSymVF(maxAddr, scaleAddr, offsetAddr, 1);
        MaxFromWorkSpaceQueue.FreeTensor(maxFromWorkSpaceLocal);
        MinFromWorkSpaceQueue.FreeTensor(minFromWorkSpaceLocal);
    } else {
        scaleFromWorkSpaceLocal = scaleFromWorkSpaceQueue.DeQue<float>();
        scaleFromWorkSpaceLocalAddr = (__local_mem__ float*)scaleFromWorkSpaceLocal.GetPhyAddr();
        ComputeMaxColScaleVF(scaleFromWorkSpaceLocalAddr, scaleAddr, maxFromWorkSpaceLocalAddr, maxAddr,
                              minFromWorkSpaceLocalAddr, minAddr, elementNum);
        scaleFromWorkSpaceQueue.FreeTensor(scaleFromWorkSpaceLocal);
    }
}

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::ComputeY(
    uint32_t elementNum, __local_mem__ float* scaleAddr, __local_mem__ float* offsetAddr)
{
    LocalTensor<T> inLocal = inQueue.DeQue<T>();
    __local_mem__ T* inLocalAddr = (__local_mem__ T*)inLocal.GetPhyAddr();
    LocalTensor<yCopyDtype> outLocal = outQueue.AllocTensor<yCopyDtype>();
    __local_mem__ yCopyDtype* outAddr = (__local_mem__ yCopyDtype*)outLocal.GetPhyAddr();

    ComputeYVF(inLocalAddr, outAddr, scaleAddr, offsetAddr, elementNum);

    inQueue.FreeTensor(inLocal);
    outQueue.EnQue(outLocal);
}

// ============================================================================
// VF Functions
// ============================================================================

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::ComputeMaxRowScaleVF(
    __local_mem__ T* inLocalAddr,
    __local_mem__ float* scaleLocalAddr, __local_mem__ float* maxLocalAddr,
    __local_mem__ float* minLocalAddr, uint32_t elementNum)
{
    uint32_t b16VL = AscendC::VECTOR_REG_WIDTH / sizeof(T);
    uint16_t vfLoopNum = (elementNum + b16VL - 1) / b16VL;
    uint32_t maskNum = elementNum;

    __VEC_SCOPE__ {
        AscendC::MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vreg0;
        AscendC::MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vreg5;
        AscendC::MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vreg6_1;
        AscendC::MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vreg7_1;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg_f32;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg_f32_lo;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg_f32_hi;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg_max_lo;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg_max_hi;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg_min_lo;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg_min_hi;
        AscendC::MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vregAbsMask;
        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<uint16_t, MicroAPI::RegTraitNumOne>&)vregAbsMask,
                                      uint16_t(0x7FFF));

        AscendC::MicroAPI::MaskReg maskAllF32 = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::MaskReg maskAllB16 = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();

        if constexpr (isSymmertrical == false) {
            uint32_t f32VL = AscendC::VECTOR_REG_WIDTH / sizeof(float);
            uint16_t f32LoopNum = (elementNum + f32VL - 1) / f32VL;
            AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg1;
            AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg6_2_f32;
            AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg6_1_f32;
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(vreg6_1_f32, maxLocalAddr);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(vreg6_2_f32, minLocalAddr);
            AscendC::MicroAPI::MaskReg maskF32;
            for (uint16_t i = 0; i < static_cast<uint16_t>(f32LoopNum - 1); i++) {
                maskF32 = AscendC::MicroAPI::UpdateMask<float>(maskNum);
                AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(vreg0, inLocalAddr + i * f32VL);
                AscendC::MicroAPI::Cast<float, T, castTrait0>(vreg1, vreg0, maskF32);
                AscendC::MicroAPI::Max(vreg6_1_f32, vreg1, vreg6_1_f32, maskF32);
                AscendC::MicroAPI::Min(vreg6_2_f32, vreg1, vreg6_2_f32, maskF32);
            }
            {
                uint16_t tailIdx = static_cast<uint16_t>(f32LoopNum - 1);
                maskNum = elementNum - tailIdx * f32VL;
                maskF32 = AscendC::MicroAPI::UpdateMask<float>(maskNum);
                AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(vreg0, inLocalAddr + tailIdx * f32VL);
                AscendC::MicroAPI::Cast<float, T, castTrait0>(vreg1, vreg0, maskF32);
                AscendC::MicroAPI::Max<float, AscendC::MicroAPI::MaskMergeMode::MERGING>(vreg6_1_f32, vreg1, vreg6_1_f32, maskF32);
                AscendC::MicroAPI::Min<float, AscendC::MicroAPI::MaskMergeMode::MERGING>(vreg6_2_f32, vreg1, vreg6_2_f32, maskF32);
            }
            AscendC::MicroAPI::ReduceMax<float>(vreg_max_lo, vreg6_1_f32, maskAllF32);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(
                maxLocalAddr, vreg_max_lo, maskAllF32);
            AscendC::MicroAPI::ReduceMin<float>(vreg_min_lo, vreg6_2_f32, maskAllF32);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(
                minLocalAddr, vreg_min_lo, maskAllF32);
        } else {
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(vreg_f32, scaleLocalAddr);
            AscendC::MicroAPI::Cast<T, float, castTraitF32toB16>(vreg6_1, vreg_f32, maskAllF32);
            AscendC::MicroAPI::Cast<T, float, castTraitF32toB16One>(vreg6_1, vreg_f32, maskAllF32);

            AscendC::MicroAPI::MaskReg mask;
            for (uint16_t i = 0; i < static_cast<uint16_t>(vfLoopNum - 1); i++) {
                mask = AscendC::MicroAPI::UpdateMask<T>(maskNum);
                AscendC::MicroAPI::DataCopy<T>(vreg0, inLocalAddr + i * b16VL);
                AscendC::MicroAPI::And(
                    (AscendC::MicroAPI::RegTensor<uint16_t, MicroAPI::RegTraitNumOne>&)vreg5,
                    (AscendC::MicroAPI::RegTensor<uint16_t, MicroAPI::RegTraitNumOne>&)vreg0,
                    (AscendC::MicroAPI::RegTensor<uint16_t, MicroAPI::RegTraitNumOne>&)vregAbsMask, mask);
                AscendC::MicroAPI::Max<T, AscendC::MicroAPI::MaskMergeMode::MERGING>(vreg6_1, vreg5, vreg6_1, mask);
            }
            {
                uint16_t tailIdx = static_cast<uint16_t>(vfLoopNum - 1);
                maskNum = elementNum - tailIdx * b16VL;
                mask = AscendC::MicroAPI::UpdateMask<T>(maskNum);
                AscendC::MicroAPI::DataCopy<T>(vreg0, inLocalAddr + tailIdx * b16VL);
                AscendC::MicroAPI::And(
                    (AscendC::MicroAPI::RegTensor<uint16_t, MicroAPI::RegTraitNumOne>&)vreg5,
                    (AscendC::MicroAPI::RegTensor<uint16_t, MicroAPI::RegTraitNumOne>&)vreg0,
                    (AscendC::MicroAPI::RegTensor<uint16_t, MicroAPI::RegTraitNumOne>&)vregAbsMask, mask);
                AscendC::MicroAPI::Max<T, AscendC::MicroAPI::MaskMergeMode::MERGING>(vreg6_1, vreg5, vreg6_1, mask);
            }
            AscendC::MicroAPI::ReduceMax(
                (AscendC::MicroAPI::RegTensor<uint16_t, MicroAPI::RegTraitNumOne>&)vreg7_1,
                (AscendC::MicroAPI::RegTensor<uint16_t, MicroAPI::RegTraitNumOne>&)vreg6_1, maskAllB16);
            AscendC::MicroAPI::Duplicate(vreg7_1, vreg7_1, maskAllB16);
            AscendC::MicroAPI::Cast<float, T, castTrait0>(vreg_f32, vreg7_1, maskAllF32);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(
                scaleLocalAddr, vreg_f32, maskAllF32);
        }
    }
}

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::ComputeMaxColScaleVF(
    __local_mem__ float* scaleLocalAddr, __local_mem__ float* scaleOutLocalAddr,
    __local_mem__ float* maxLocalAddr, __local_mem__ float* maxOutLocalAddr,
    __local_mem__ float* minLocalAddr, __local_mem__ float* minOutLocalAddr, uint32_t elementNum)
{
    uint32_t dtypeSize = sizeof(float);
    uint32_t VL = AscendC::VECTOR_REG_WIDTH / dtypeSize;
    uint16_t vfLoopNum = (elementNum + VL - 1) / VL;
    uint32_t maskNum = elementNum;

    __VEC_SCOPE__ {
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg0_1;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg0_2;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg1_1;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg1_2;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg2_1;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg2_2;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg3_1;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg3_2;

        if constexpr (isSymmertrical == false) {
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(vreg1_1, maxOutLocalAddr);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(vreg1_2, minOutLocalAddr);
        } else {
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(vreg1_1, scaleOutLocalAddr);
        }

        AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();

        for (uint16_t i = 0; i < static_cast<uint16_t>(vfLoopNum - 1); i++) {
            mask = AscendC::MicroAPI::UpdateMask<float>(maskNum);
            if constexpr (isSymmertrical == false) {
                AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(vreg0_1, maxLocalAddr + i * VL);
                AscendC::MicroAPI::Max(vreg1_1, vreg0_1, vreg1_1, mask);
                AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(vreg0_2, minLocalAddr + i * VL);
                AscendC::MicroAPI::Min(vreg1_2, vreg0_2, vreg1_2, mask);
            } else {
                AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(vreg0_1, scaleLocalAddr + i * VL);
                AscendC::MicroAPI::Max(vreg1_1, vreg0_1, vreg1_1, mask);
            }
        }
        if constexpr (isSymmertrical == false) {
            AscendC::MicroAPI::ReduceMax<float>(vreg2_1, vreg1_1, mask);
            AscendC::MicroAPI::ReduceMin<float>(vreg2_2, vreg1_2, mask);
        } else {
            AscendC::MicroAPI::ReduceMax<float>(vreg2_1, vreg1_1, mask);
        }

        for (uint16_t i = vfLoopNum - 1; i < vfLoopNum; i++) {
            maskNum = elementNum - i * VL;
            mask = AscendC::MicroAPI::UpdateMask<float>(maskNum);
            if constexpr (isSymmertrical == false) {
                AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(vreg0_1, maxLocalAddr + i * VL);
                AscendC::MicroAPI::Max(vreg1_1, vreg0_1, vreg1_1, mask);
                AscendC::MicroAPI::ReduceMax<float>(vreg3_1, vreg1_1, mask);
                AscendC::MicroAPI::Max(vreg3_1, vreg2_1, vreg3_1, mask);

                AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(vreg0_2, minLocalAddr + i * VL);
                AscendC::MicroAPI::Min(vreg1_2, vreg0_2, vreg1_2, mask);
                AscendC::MicroAPI::ReduceMin<float>(vreg3_2, vreg1_2, mask);
                AscendC::MicroAPI::Min(vreg3_2, vreg2_2, vreg3_2, mask);
            } else {
                AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(vreg0_1, scaleLocalAddr + i * VL);
                AscendC::MicroAPI::Max(vreg1_1, vreg0_1, vreg1_1, mask);
                AscendC::MicroAPI::ReduceMax<float>(vreg3_1, vreg1_1, mask);
                AscendC::MicroAPI::Max(vreg3_1, vreg2_1, vreg3_1, mask);
            }
        }
        if constexpr (isSymmertrical == false) {
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(maxOutLocalAddr, vreg3_1, mask);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(minOutLocalAddr, vreg3_2, mask);
        } else {
            AscendC::MicroAPI::Muls<float>(vreg3_1, vreg3_1, float(1.0) / maxValue, mask);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(scaleOutLocalAddr, vreg3_1, mask);
        }
    }
}

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::ComputeScaleSymVF(
    __local_mem__ float* maxLocalAddr, __local_mem__ float* minLocalAddr,
    __local_mem__ float* scaleLocalAddr, uint32_t elementNum)
{
    uint32_t dtypeSize = sizeof(float);
    uint32_t VL = AscendC::VECTOR_REG_WIDTH / dtypeSize;
    uint16_t vfLoopNum = (elementNum + VL - 1) / VL;
    uint32_t maskNum = elementNum;

    __VEC_SCOPE__ {
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg0;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg1;
        AscendC::MicroAPI::MaskReg mask;

        for (uint16_t i = 0; i < vfLoopNum; i++) {
            mask = AscendC::MicroAPI::UpdateMask<float>(maskNum);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(vreg0, maxLocalAddr + i * VL);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(vreg1, minLocalAddr + i * VL);
            AscendC::MicroAPI::Sub(vreg1, vreg0, vreg1, mask);
            AscendC::MicroAPI::Muls(vreg1, vreg1, float(1.0) / maxValueNoSym, mask);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(scaleLocalAddr, vreg1, mask);
        }
    }
}

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::ComputeOffsetSymVF(
    __local_mem__ float* maxLocalAddr, __local_mem__ float* scaleLocalAddr,
    __local_mem__ float* offsetLocalAddr, uint32_t elementNum)
{
    uint32_t dtypeSize = sizeof(float);
    uint32_t VL = AscendC::VECTOR_REG_WIDTH / dtypeSize;
    uint16_t vfLoopNum = (elementNum + VL - 1) / VL;
    uint32_t maskNum = elementNum;

    __VEC_SCOPE__ {
        static constexpr AscendC::MicroAPI::DivSpecificMode mode = {AscendC::MicroAPI::MaskMergeMode::ZEROING, true};
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg0;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg1;
        AscendC::MicroAPI::MaskReg mask;

        for (uint16_t i = 0; i < vfLoopNum; i++) {
            mask = AscendC::MicroAPI::UpdateMask<float>(maskNum);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(vreg0, maxLocalAddr + i * VL);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(vreg1, scaleLocalAddr + i * VL);
            AscendC::MicroAPI::Div<float, &mode>(vreg1, vreg0, vreg1, mask);
            AscendC::MicroAPI::Muls(vreg1, vreg1, float(-1.0), mask);
            AscendC::MicroAPI::Adds(vreg1, vreg1, maxValue, mask);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(offsetLocalAddr, vreg1, mask);
        }
    }
}

template <typename T, typename yDtype, bool isSymmertrical>
__aicore__ inline void DynamicQuantSplitRowPertensor<T, yDtype, isSymmertrical>::ComputeYVF(
    __local_mem__ T* inLocalAddr,
    __local_mem__ yCopyDtype* outAddr, __local_mem__ float* scaleLocalAddr,
    __local_mem__ float* offsetLocalAddr, uint32_t elementNum)
{
    uint32_t dtypeSize = sizeof(float);
    uint32_t VL = AscendC::VECTOR_REG_WIDTH / dtypeSize;
    uint16_t vfLoopNum = (elementNum + VL - 1) / VL;

    __VEC_SCOPE__ {
        AscendC::MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vreg0;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg1;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg5;
        AscendC::MicroAPI::RegTensor<int16_t, MicroAPI::RegTraitNumOne> vreg6;
        AscendC::MicroAPI::RegTensor<half, MicroAPI::RegTraitNumOne> vreg7;
        AscendC::MicroAPI::RegTensor<yCopyDtype, MicroAPI::RegTraitNumOne> vreg8;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg9;
        AscendC::MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vreg_offset;

        AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(vreg9, scaleLocalAddr);
        if constexpr (isSymmertrical == false) {
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(vreg_offset, offsetLocalAddr);
        }
        AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::MaskReg mask2 = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::H>();

        for (uint16_t i = 0; i < vfLoopNum; i++) {
            auto addr = outAddr + i * VL;
            AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(vreg0, inLocalAddr + i * VL);
            AscendC::MicroAPI::Cast<float, T, castTrait0>(vreg1, vreg0, mask);
            AscendC::MicroAPI::Div(vreg5, vreg1, vreg9, mask);
            if constexpr (isSymmertrical == false) {
                AscendC::MicroAPI::Add(vreg5, vreg5, vreg_offset, mask);
            }

            if constexpr (IsSameType<yDtype, int8_t>::value) {
                AscendC::MicroAPI::Cast<int16_t, float, castTraitF32toI16>(vreg6, vreg5, mask);
                AscendC::MicroAPI::Cast<half, int16_t, castTraitI16toF16>(vreg7, vreg6, mask);
                AscendC::MicroAPI::Cast<yDtype, half, castTraitF16toI8>(vreg8, vreg7, mask);
            } else if constexpr (IsSameType<yDtype, int4b_t>::value) {
                AscendC::MicroAPI::RegTensor<uint16_t, MicroAPI::RegTraitNumOne> vreg20;
                AscendC::MicroAPI::Cast<int16_t, float, castTraitF32toI16>(vreg6, vreg5, mask);
                AscendC::MicroAPI::Cast<half, int16_t, castTraitI16toF16>(vreg7, vreg6, mask);
                AscendC::MicroAPI::Pack(vreg20, (AscendC::MicroAPI::RegTensor<uint32_t>&)vreg7);
                AscendC::MicroAPI::Cast<int4x2_t, half, castTraitF16toI8>(
                    (AscendC::MicroAPI::RegTensor<int4x2_t>&)vreg8,
                    (AscendC::MicroAPI::RegTensor<half>&)vreg20, mask);
                addr = outAddr + (i * VL) / 2;
            } else if constexpr (IsSameType<yDtype, hifloat8_t>::value) {
                AscendC::MicroAPI::Cast<yDtype, float, castTrait32toh8>(vreg8, vreg5, mask);
            } else if constexpr (IsSameType<yDtype, fp8_e4m3fn_t>::value || IsSameType<yDtype, fp8_e5m2_t>::value) {
                AscendC::MicroAPI::Cast<yDtype, float, castTrait32tofp8>(vreg8, vreg5, mask);
            }

            if constexpr (IsSameType<yDtype, int4b_t>::value) {
                AscendC::MicroAPI::DataCopy<yCopyDtype, AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(addr, vreg8, mask2);
            } else {
                AscendC::MicroAPI::DataCopy<yCopyDtype, AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(addr, vreg8, mask);
            }
        }
    }
}

} // namespace DynamicQuantSplitRowPerTensorOpt

#endif // DYNAMIC_QUANT_REGBASE_SPLIT_ROW_PERTENSOR_H
