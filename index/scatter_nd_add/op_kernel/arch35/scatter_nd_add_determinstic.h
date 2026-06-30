/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_nd_add_deterministic.h
 * \brief deterministic kernel of scatter_nd_add
 */

#ifndef SCATTER_ND_ADD_DETERMINISTIC_H
#define SCATTER_ND_ADD_DETERMINISTIC_H

#include "scatter_nd_add_common.h"
#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"

namespace ScatterNdAdd {
using namespace AscendC;

static constexpr MicroAPI::CastTrait castTraitFp32ToInt32 = {
    MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr MicroAPI::CastTrait castTraitInt32ToFp32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr MicroAPI::CastTrait castTraitFp32ToVarT = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <typename T>
__simd_vf__ inline void QuantizeForSumVf(
    __ubuf__ float* sumAddr, __ubuf__ float* rValueAddr, __ubuf__ int32_t* quantaSumAddr, uint16_t rowLen,
    uint16_t loopCnt, uint32_t afterAxis, uint32_t afterAxisAlignFp32, uint32_t vfLen, float scaling)
{
    AscendC::MicroAPI::RegTensor<float> dataReg;
    AscendC::MicroAPI::RegTensor<float> rValueReg;
    AscendC::MicroAPI::RegTensor<float> resReg;
    AscendC::MicroAPI::RegTensor<float> oneReg;
    AscendC::MicroAPI::RegTensor<int32_t> scaleReg;
    AscendC::MicroAPI::MaskReg maskReg;
    AscendC::MicroAPI::MaskReg cmpReg;
    for (uint16_t rowIdx = 0; rowIdx < static_cast<uint16_t>(rowLen); rowIdx++) {
        uint32_t maskLen = afterAxis;
        AscendC::MicroAPI::Duplicate(oneReg, (float)1);
        for (uint16_t i = 0; i < loopCnt; i++) {
            maskReg = AscendC::MicroAPI::UpdateMask<float>(maskLen);
            auto rowAlignOfst = rowIdx * afterAxisAlignFp32 + i * vfLen;
            auto sumAddrOfst = sumAddr + rowAlignOfst;
            auto rValueAddrOfst = rValueAddr + rowAlignOfst;
            auto quantaSumAddrOfst = quantaSumAddr + rowAlignOfst;
            DataCopy(dataReg, sumAddrOfst);
            DataCopy(rValueReg, rValueAddrOfst);
            AscendC::MicroAPI::CompareScalar<float, CMPMODE::EQ>(cmpReg, rValueReg, (float)0, maskReg);
            AscendC::MicroAPI::Select(rValueReg, oneReg, rValueReg, cmpReg);
            AscendC::MicroAPI::Div(resReg, dataReg, rValueReg, maskReg);
            AscendC::MicroAPI::Muls(resReg, resReg, scaling, maskReg);
            AscendC::MicroAPI::Cast<int32_t, float, castTraitFp32ToInt32>(scaleReg, resReg, maskReg);
            DataCopy(quantaSumAddrOfst, scaleReg, maskReg);
        }
    }
}

template <typename T>
__simd_vf__ inline void InverseQuantizeVf(
    __ubuf__ int32_t* sumQuanToIntAddr, __ubuf__ float* rValueAddr, __ubuf__ T* invQuantDataAddr, uint16_t rowLen,
    uint16_t loopCnt, uint32_t colLen, uint32_t afterAxisAlignFp32, uint32_t afterAxisAlignSize, uint32_t vfLen,
    float scaleValue)
{
    AscendC::MicroAPI::RegTensor<int32_t> dataReg;
    AscendC::MicroAPI::RegTensor<float> rReg;
    AscendC::MicroAPI::RegTensor<float> resReg;
    AscendC::MicroAPI::RegTensor<float> scaleReg;
    AscendC::MicroAPI::RegTensor<T> varTReg;
    AscendC::MicroAPI::MaskReg pregLoop;
    AscendC::MicroAPI::MaskReg maskReg;
    maskReg = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Duplicate(scaleReg, scaleValue, maskReg);
    for (uint16_t rowIdx = 0; rowIdx < static_cast<uint16_t>(rowLen); rowIdx++) {
        uint32_t maskLen = colLen;
        for (uint16_t i = 0; i < loopCnt; ++i) {
            pregLoop = AscendC::MicroAPI::UpdateMask<uint32_t>(maskLen);
            auto rowAlignOfst = rowIdx * afterAxisAlignFp32 + i * vfLen;
            DataCopy(dataReg, sumQuanToIntAddr + rowAlignOfst);
            DataCopy(rReg, rValueAddr + rowAlignOfst);
            Cast<float, int32_t, castTraitInt32ToFp32>(resReg, dataReg, pregLoop);
            Mul(resReg, resReg, rReg, pregLoop);
            Div(resReg, resReg, scaleReg, pregLoop);

            auto outOfset = invQuantDataAddr + rowIdx * afterAxisAlignSize + i * vfLen;
            if constexpr (!std::is_same<float, T>::value) {
                Cast<T, float, castTraitFp32ToVarT>(varTReg, resReg, pregLoop);
                DataCopy<T, MicroAPI::StoreDist::DIST_PACK_B32>(outOfset, varTReg, pregLoop);
            } else {
                DataCopy(outOfset, resReg, pregLoop);
            }
        }
    }
}

template <typename T, typename U, typename CAST_T, uint32_t castType>
class ScatterNdAddDeterministic : public ScatterNdAddBase<T, U, CAST_T, castType> {
public:
    __aicore__ inline ScatterNdAddDeterministic(const ScatterNdAddRegBaseTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void ProcessSplitAfter();

    __aicore__ inline void CopyIndicesAndUpdatesIn(int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);
    __aicore__ inline void ComputeSumForSameIndex(int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopySumOutToWs(int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopySumAndRValueIn(int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);
    __aicore__ inline void QuantizeForSum(int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopyQuantizedSumOutToIntWs(int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopyRValueAndIntWsIn(int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopyRValueAndIntWsAndIndexInOpti(
        int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);
    __aicore__ inline void InverseQuantize(int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopyInverseQuantizedValueOutOpti(int64_t colLen);
    __aicore__ inline void CopyInverseQuantizedValueOut(int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);
    __aicore__ inline void ProcessFirstStep();
    __aicore__ inline void ProcessSecondStep();
    __aicore__ inline void ProcessThirdStep();
    __aicore__ inline void Process();

private:
    AscendC::GlobalTensor<T> varGm_;
    AscendC::GlobalTensor<U> indicesGm_;
    AscendC::GlobalTensor<T> updatesGm_;
    AscendC::GlobalTensor<T> yGm_;

    AscendC::GlobalTensor<float> workspaceInitGm_;
    AscendC::GlobalTensor<float> updateSumWsGm_;
    AscendC::GlobalTensor<U> updateSumIdxWsGm_;
    AscendC::GlobalTensor<float> updateRValueWsGm_;
    AscendC::GlobalTensor<uint32_t> sameIdxCountWsGm_;
    AscendC::GlobalTensor<int32_t> sumQuanToIntWsGm_;

    TQue<QuePosition::VECIN, DOUBLE_BUFFER> updatesQue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> sumQue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> sumIdxQue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> rValueQue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> quantaSumQue_;

    TQue<QuePosition::VECIN, DOUBLE_BUFFER> sumQuanToIntQue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> invQuanDataQue_;

    TPipe& pipe_;
    const ScatterNdAddRegBaseTilingData& tilingData_;

    uint64_t indicesUbLoop_{0};
    int64_t curCoreIndexCount_{0};
    int64_t curCoreVarCount_{0};

    uint64_t strideList[MAX_RANK_COUNT];
    int64_t varNumel_{0};
    int64_t sumWsSize_{0};
    int64_t rValueWsSize_{0};

    uint64_t afterAxisAlignSize_{0};
    uint64_t afterAxisAlignFp32_{0};
    uint64_t uniqueSumIdNum_{0};
};
#include "scatter_nd_add_determinstic_impl.h"
} // namespace ScatterNdAdd
#endif // SCATTER_ND_ADD_DETERMINISTIC_H