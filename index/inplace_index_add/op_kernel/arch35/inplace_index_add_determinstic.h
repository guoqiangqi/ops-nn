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
 * \file inplace_index_add_determinstic.h
 * \brief inplace_index_add_determinstic
 */
#ifndef ASCENDC_INPLACE_INDEX_ADD_DETERMINSTIC_H_
#define ASCENDC_INPLACE_INDEX_ADD_DETERMINSTIC_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "inplace_index_add_common.h"

namespace InplaceIndexAdd {
using namespace AscendC;

static constexpr MicroAPI::CastTrait castTraitFp32ToInt32 = {
    MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr MicroAPI::CastTrait castTraitInt32ToFp32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr MicroAPI::CastTrait castTraitFp32ToVarT = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <typename VAR_T, typename IDX_T>
class InplaceIndexAddDeterminstic {
public:
    __aicore__ inline InplaceIndexAddDeterminstic(const InplaceIndexAddDeterminsticTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR alpha, GM_ADDR workspace);
    __aicore__ inline void CopyIndicesAndUpdatesIn(int64_t preAxisIdx, int64_t rowIdx, int64_t colIdx,
                                                   int64_t rowLen, int64_t colLen);
    __aicore__ inline void ComputeUniqueIdNum(int64_t dataLen);
    __aicore__ inline void ComputeUinqueIdTimes(uint32_t uniqueIdNum);
    __aicore__ inline void ComputeSum(uint32_t uniqueIdNum, int64_t colLen);
    __aicore__ inline void ComputeSumForSameIndex(int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopySumOutToWs(int64_t preAxisIdx, int64_t rowIdx, int64_t colIdx,
                                          int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopySumAndRValueIn(int64_t preAxisIdx, int64_t rowIdx, int64_t colIdx,
                                              int64_t rowLen, int64_t colLen);
    __aicore__ inline void QuantizeForSum(int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopyQuantizedSumOutToIntWs(int64_t preAxisIdx, int64_t rowIdx, int64_t colIdx,
                                                      int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopyRValueAndIntWsIn(int64_t rowIdx, int64_t colIdx,
                                                int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopyRValueAndIntWsAndIndexInOpti(int64_t preAxisIdx, int64_t rowIdx, int64_t colIdx,
                                                int64_t rowLen, int64_t colLen);                                                
    __aicore__ inline void InverseQuantize(int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopyInverseQuantizedValueOutOpti(int64_t preAxisIdx, int64_t colLen);
    __aicore__ inline void CopyInverseQuantizedValueOut(int64_t rowIdx, int64_t colIdx,
                                                        int64_t rowLen, int64_t colLen);
    __aicore__ inline void ProcessFirstStep(int64_t preAxisIdx);
    __aicore__ inline void ProcessSecondStep(int64_t preAxisIdx);
    __aicore__ inline void ProcessThirdStep();
    __aicore__ inline void ProcessThirdStepOpti(int64_t preAxisIdx);
    __aicore__ inline void Process();

    static __simd_vf__ inline void ComputeUniqueIdNumVf(__ubuf__ IDX_T* indicesAddr, __ubuf__ int32_t* uniqueIdCountsAddr,
                                                        uint16_t loopCnt, uint32_t counter, int64_t vfLen);
    static __simd_vf__ inline void InverseQuantizeVf(__ubuf__ int32_t* sumQuanToIntAddr, __ubuf__ float* rValueAddr,
                                                    __ubuf__ VAR_T* invQuantDataAddr, uint16_t rowLen, uint32_t colLen, uint16_t loopCnt, 
                                                    uint32_t vfLen, float scaleValue, uint64_t afterAxisAlignFp32, uint64_t afterAxisAlignSize);
    static __simd_vf__ inline void QuantizeForSumVf(__ubuf__ float* sumAddr, __ubuf__ float* rValueAddr, __ubuf__ int32_t* quantaSumAddr, uint16_t rowLen, 
                                                    uint32_t colLen, uint16_t loopCnt, uint32_t vfLen, float scaling, uint64_t afterAxisAlignFp32);
    static __simd_vf__ inline void ComputeSumVf(__ubuf__ float* updatesAddr, __ubuf__ float* updateSumAddr, __ubuf__ int32_t* uniqueIdCountAddr, 
                                                __ubuf__ uint32_t* updatesOriginIdexAddr, uint32_t uniqueIdNum, uint32_t colLen, uint16_t loopSize, 
                                                uint32_t vfLen, uint64_t afterAxisAlignSize, uint64_t afterAxisAlignFp32);
    static __simd_vf__ inline void ComputeUinqueIdTimesVf(__ubuf__ int32_t* uniqueIdCountsAddr, uint32_t vfLen, uint16_t loopSize, uint32_t uniqueIdNum);
private:
    GlobalTensor<VAR_T> var_;
    GlobalTensor<IDX_T> indices_;
    GlobalTensor<VAR_T> updates_;
    GlobalTensor<VAR_T> alpha_;

    GlobalTensor<float> workspaceInitGm_;
    GlobalTensor<float> updateSumWsGm_;
    GlobalTensor<IDX_T> updateSumIdxWsGm_;
    GlobalTensor<float> updateRValueWsGm_;
    GlobalTensor<uint32_t> sameIdxCountWsGm_;
    GlobalTensor<int32_t> sumQuanToIntWsGm_;

    TQue<QuePosition::VECIN, DOUBLE_BUFFER> indicesQue_;
    TBuf<QuePosition::VECCALC> sortIndicesQue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> updatesOriginIdexQue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> updatesQue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> updatesCastQue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> updateSumQue_;

    TQue<QuePosition::VECIN, DOUBLE_BUFFER> uniqueIdCountQue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> updateSumIdxQue_;

    TQue<QuePosition::VECIN, DOUBLE_BUFFER> sumQue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> sumIdxQue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> rValueQue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> quantaSumQue_;

    TQue<QuePosition::VECIN, DOUBLE_BUFFER> sumQuanToIntQue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> invQuanDataQue_;

    TPipe& pipe_;
    const InplaceIndexAddDeterminsticTilingData& tilingData_;

    VAR_T alphaValue_{0};
    int64_t varNumel_{0};
    int64_t sumWsSize_{0};
    int64_t shiftOffset_{0};
    int64_t rValueWsSize_{0};

    int64_t curPreAxisCount_{0};
    int64_t curCoreIndexCount_{0};
    int64_t curCoreVarCount_{0};
    uint32_t uniqueIdNum_{0};
    uint64_t afterAxisAlignSize_{0};
    uint64_t afterAxisAlignFp32_{0};
    uint64_t uniqueSumIdNum_{0};
};

#include "inplace_index_add_determinstic_impl.h"
}  // namespace InplaceIndexAdd

#endif