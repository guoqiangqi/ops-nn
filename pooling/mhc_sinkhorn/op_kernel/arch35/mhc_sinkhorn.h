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
 * \file mhc_sinkhorn.h
 * \brief
 */

#ifndef ASCENDC_MHC_SINKHORN_H
#define ASCENDC_MHC_SINKHORN_H

#include "kernel_operator.h"
#include "mhc_sinkhorn_struct.h"

namespace MhcSinkhorn {
using namespace AscendC;

constexpr int64_t MASK_BUFFER_SIZE = 64;
constexpr uint32_t MASK_4 = 0b10001000100010000000000000000000;
constexpr uint32_t MASK_6 = 0b10001000100010001000100000000000;
constexpr uint32_t MASK_8 = 0b10001000100010001000100010001000;
constexpr int64_t MASK_NUM = 8;
constexpr int64_t INDEX_BLOCK_LEN = 8;
constexpr int64_t MAX_BUFFER_SIZE = 256;

static constexpr MicroAPI::ReduceSpecificMode sprMode = {
    MicroAPI::MaskMergeMode::ZEROING, MicroAPI::DistributionPos::DATABLOCK_DISCRETE};

class MhcSinkhorn {
public:
    __aicore__ inline MhcSinkhorn(TPipe& pipe, const MhcSinkhornTilingData& tilingData)
        : pipe_(pipe), tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR h_res, GM_ADDR y, GM_ADDR norm_out, GM_ADDR sum_out, GM_ADDR tiling);
    __aicore__ inline void Process();

private:
    GlobalTensor<float> hRes_;
    GlobalTensor<float> y_;
    GlobalTensor<float> normOut_;
    GlobalTensor<float> sumOut_;
    TPipe& pipe_;
    const MhcSinkhornTilingData& tilingData_;
    int64_t blockIdx_;
    int64_t loop_;
    int64_t tUbFactor_;
    int64_t tailLoopSize_;
    int64_t T_;
    int64_t n_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> inputQue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outputQue_;
    TBuf<TPosition::VECCALC> maskBuffer_;
    TBuf<TPosition::VECCALC> maxBuffer_;
};

__aicore__ inline void MhcSinkhorn::Init(GM_ADDR h_res, GM_ADDR y, GM_ADDR norm_out, GM_ADDR sum_out, GM_ADDR tiling)
{
    blockIdx_ = GetBlockIdx();
    hRes_.SetGlobalBuffer((__gm__ float*)(h_res));
    y_.SetGlobalBuffer((__gm__ float*)(y));
    normOut_.SetGlobalBuffer((__gm__ float*)(norm_out));
    sumOut_.SetGlobalBuffer((__gm__ float*)(sum_out));
    tUbFactor_ = tilingData_.tUbFactor;
    n_ = tilingData_.n;
    T_ = tilingData_.T;
    pipe_.InitBuffer(inputQue_, DOUBLE_BUFFER, tUbFactor_ * sizeof(float));
    pipe_.InitBuffer(outputQue_, DOUBLE_BUFFER, tUbFactor_ * sizeof(float));
    pipe_.InitBuffer(maskBuffer_, MASK_BUFFER_SIZE);
    pipe_.InitBuffer(maxBuffer_, MAX_BUFFER_SIZE);
    loop_ = tilingData_.tNormCoreLoop;
    tailLoopSize_ = tilingData_.tUbFactorTail;      // 尾循环处理的数量
    if (blockIdx_ == tilingData_.usedCoreNum - 1) { //  尾核
        loop_ = tilingData_.tTailCoreLoop;
        tailLoopSize_ = tilingData_.tUbTailTail;
    }
}

// __aicore__ inline void MhcSinkhorn::InputCopyIn(int64_t inputOffset, int64_t loopSize)
// {

// }

//计算max并存入maxtensor
__aicore__ inline void CalcSoftmax(
    LocalTensor<float>& inputLocal, LocalTensor<uint32_t>& maskTensor, LocalTensor<float>& maxTensor, uint32_t dataLen,
    uint32_t n)
{
    __local_mem__ float* inputAddr = (__local_mem__ float*)inputLocal.GetPhyAddr();
    __local_mem__ float* maskAddr = (__local_mem__ float*)maskTensor.GetPhyAddr();
    __local_mem__ float* maxAddr = (__local_mem__ float*)maxTensor.GetPhyAddr();


    MicroAPI::MaskReg maskReg = MicroAPI::CreateMask<uint32_t>();
    MicroAPI::LoadAlign(maskReg, maskAddr);

    MicroAPI::RegTensor<float> gatherReg;
    MicroAPI::RegTensor<float> maxReg;
    MicroAPI::RegTensor<float> sumReg;
    MicroAPI::RegTensor<float> softmaxReg;
    MicroAPI::RegTensor<uint32_t> indexReg;
    MicroAPI::RegTensor<uint32_t> orderReg;
    MicroAPI::MaskReg indexMask = MicroAPI::UpdateMask<uint32_t>(dataLen);
    MicroAPI::RegTensor<uint32_t> duplicateReg1;
    MicroAPI::RegTensor<uint32_t> duplicateReg2;
    MicroAPI::RegTensor<uint32_t> tmpReg1;
    MicroAPI::RegTensor<uint32_t> tmpReg2;
    MicroAPI::RegTensor<uint32_t> tmpReg3;
    
    MicroAPI::Duplicate(duplicateReg1, INDEX_BLOCK_LEN);
    MicroAPI::Duplicate(duplicateReg2, n * n);
    MicroAPI::Arange(orderReg, static_cast<uint32_t>(0));
    MicroAPI::Div(tmpReg1, orderReg, duplicateReg1, indexMask);
    MicroAPI::Mul(tmpReg2, tmpReg1, duplicateReg1, indexMask);
    MicroAPI::Sub(tmpReg2, orderReg, tmpReg2, indexMask);
    MicroAPI::Mul(tmpReg3, tmpReg1, duplicateReg2, indexMask);
    MicroAPI::Add(indexReg, tmpReg2, tmpReg3, indexMaskValue);
    MicroAPI::DataCopyGather(gatherReg, inputAddr, indexReg, indexMask);

    MicroAPI::ReduceMaxWithDataBlock<float, sprMode>(maxReg, gatherReg, maskReg);
    MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM>(maxAddr, maxReg, maskReg);
    MicroAPI::DataCopy<float, MicroAPI::DIST_E2B_B32>(maxReg, maxAddr);

    MicroAPI::Sub(softmaxReg, gatherReg, maxReg, maskReg);
    MicroAPI::Exp(softmaxReg, softmaxReg, maskReg);

    MicroAPI::ReduceSumWithDataBlock<float, sprMode>(sumReg, softmaxReg, maskReg);
    MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM>(maxAddr, sumReg, maskReg);
    MicroAPI::DataCopy<float, MicroAPI::DIST_E2B_B32>(sumReg, maxAddr);
    MicroAPI::Div(softmaxReg, softmaxReg, sumReg, maskReg);

    MicroAPI::DataCopyScatter(inputAddr, softmaxReg, indexReg, maskReg);
}


__aicore__ inline void CalcCol(
    LocalTensor<float>& inputLocal, LocalTensor<uint32_t>& maskTensor, LocalTensor<float>& maxTensor, uint32_t dataLen,
    uint32_t n)
{
    __local_mem__ float* inputAddr = (__local_mem__ float*)inputLocal.GetPhyAddr();
    __local_mem__ float* maskAddr = (__local_mem__ float*)maskTensor.GetPhyAddr();
    __local_mem__ float* maxAddr = (__local_mem__ float*)maxTensor.GetPhyAddr();
    uint32_t repeatSize = platform::GetVRegSize() / sizeof(float);
    uint16_t repeatTimes = ops::CeilDiv(dataLen, repeatSize);

    MicroAPI::MaskReg maskReg = MicroAPI::CreateMask<uint32_t>();
    MicroAPI::LoadAlign(maskReg, maskAddr);

    MicroAPI::RegTensor<float> gatherReg;
    MicroAPI::RegTensor<float> maxReg;
    MicroAPI::RegTensor<float> sumReg;
    MicroAPI::RegTensor<float> softmaxReg;
    MicroAPI::RegTensor<uint32_t> indexReg;
    MicroAPI::RegTensor<uint32_t> orderReg;
    MicroAPI::MaskReg indexMask = MicroAPI::UpdateMask<uint32_t>(dataLen);
    MicroAPI::RegTensor<uint32_t> duplicateReg1;
    MicroAPI::RegTensor<uint32_t> duplicateReg2;
    MicroAPI::RegTensor<uint32_t> tmpReg1;
    MicroAPI::RegTensor<uint32_t> tmpReg2;
    MicroAPI::RegTensor<uint32_t> tmpReg3;
    
    MicroAPI::Duplicate(duplicateReg1, INDEX_BLOCK_LEN);
    MicroAPI::Duplicate(duplicateReg2, n * n);
    MicroAPI::Arange(orderReg, static_cast<uint32_t>(0));
    MicroAPI::Div(tmpReg1, orderReg, duplicateReg1, indexMask);
    MicroAPI::Mul(tmpReg2, tmpReg1, duplicateReg1, indexMask);
    MicroAPI::Sub(tmpReg2, orderReg, tmpReg2, indexMask);
    MicroAPI::Muls(tmpReg2, tmpReg2, n, indexMask);
    MicroAPI::Mul(tmpReg3, tmpReg1, duplicateReg2, indexMask);
    MicroAPI::Add(indexReg, tmpReg2, tmpReg3, indexMaskValue);
    MicroAPI::DataCopyGather(gatherReg, inputAddr, indexReg, indexMask);

    MicroAPI::ReduceMaxWithDataBlock<float, sprMode>(maxReg, gatherReg, maskReg);
    MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM>(maxAddr, maxReg, maskReg);
    MicroAPI::DataCopy<float, MicroAPI::DIST_E2B_B32>(maxReg, maxAddr);

    MicroAPI::Sub(softmaxReg, gatherReg, maxReg, maskReg);
    MicroAPI::Exp(softmaxReg, softmaxReg, maskReg);

    MicroAPI::ReduceSumWithDataBlock<float, sprMode>(sumReg, softmaxReg, maskReg);
    MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM>(maxAddr, sumReg, maskReg);
    MicroAPI::DataCopy<float, MicroAPI::DIST_E2B_B32>(sumReg, maxAddr);
    MicroAPI::Div(softmaxReg, softmaxReg, sumReg, maskReg);

    MicroAPI::DataCopyScatter(inputAddr, softmaxReg, indexReg, maskReg);
}

__aicore__ inline void CalcRow(
    LocalTensor<float>& inputLocal, LocalTensor<uint32_t>& maskTensor, LocalTensor<float>& maxTensor, uint32_t dataLen,
    uint32_t n)
{
    __local_mem__ float* inputAddr = (__local_mem__ float*)inputLocal.GetPhyAddr();
    __local_mem__ float* maskAddr = (__local_mem__ float*)maskTensor.GetPhyAddr();
    __local_mem__ float* maxAddr = (__local_mem__ float*)maxTensor.GetPhyAddr();
    uint32_t repeatSize = platform::GetVRegSize() / sizeof(float);
    uint16_t repeatTimes = ops::CeilDiv(dataLen, repeatSize);

    MicroAPI::MaskReg maskReg = MicroAPI::CreateMask<uint32_t>();
    MicroAPI::LoadAlign(maskReg, maskAddr);

    MicroAPI::RegTensor<float> gatherReg;
    MicroAPI::RegTensor<float> maxReg;
    MicroAPI::RegTensor<float> sumReg;
    MicroAPI::RegTensor<float> softmaxReg;
    MicroAPI::RegTensor<uint32_t> indexReg;
    MicroAPI::RegTensor<uint32_t> orderReg;
    MicroAPI::MaskReg indexMask = MicroAPI::UpdateMask<uint32_t>(dataLen);
    MicroAPI::RegTensor<uint32_t> duplicateReg1;
    MicroAPI::RegTensor<uint32_t> duplicateReg2;
    MicroAPI::RegTensor<uint32_t> tmpReg1;
    MicroAPI::RegTensor<uint32_t> tmpReg2;
    MicroAPI::RegTensor<uint32_t> tmpReg3;
    
    MicroAPI::Duplicate(duplicateReg1, INDEX_BLOCK_LEN);
    MicroAPI::Duplicate(duplicateReg2, n * n);
    MicroAPI::Arange(orderReg, static_cast<uint32_t>(0));
    MicroAPI::Div(tmpReg1, orderReg, duplicateReg1, indexMask);
    MicroAPI::Mul(tmpReg2, tmpReg1, duplicateReg1, indexMask);
    MicroAPI::Sub(tmpReg2, orderReg, tmpReg2, indexMask);
    MicroAPI::Mul(tmpReg3, tmpReg1, duplicateReg2, indexMask);
    MicroAPI::Add(indexReg, tmpReg2, tmpReg3, indexMaskValue);
    MicroAPI::DataCopyGather(gatherReg, inputAddr, indexReg, indexMask);

    MicroAPI::ReduceMaxWithDataBlock<float, sprMode>(maxReg, gatherReg, maskReg);
    MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM>(maxAddr, maxReg, maskReg);
    MicroAPI::DataCopy<float, MicroAPI::DIST_E2B_B32>(maxReg, maxAddr);

    MicroAPI::Sub(softmaxReg, gatherReg, maxReg, maskReg);
    MicroAPI::Exp(softmaxReg, softmaxReg, maskReg);

    MicroAPI::ReduceSumWithDataBlock<float, sprMode>(sumReg, softmaxReg, maskReg);
    MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM>(maxAddr, sumReg, maskReg);
    MicroAPI::DataCopy<float, MicroAPI::DIST_E2B_B32>(sumReg, maxAddr);
    MicroAPI::Div(softmaxReg, softmaxReg, sumReg, maskReg);

    MicroAPI::DataCopyScatter(inputAddr, softmaxReg, indexReg, maskReg);
}


__aicore__ inline void MhcSinkhorn::Process()
{
    for (int64_t i = 0; i < loop_; i++) {
        int64_t inputOffset = (blockIdx_ * tilingData_.tNormCore + i * tUbFactor_) * n_ * n_;
        int64_t loopSize = (i == loop_ - 1) ? tailLoopSize_ * n_ * n_ : tUbFactor_ * n_ * n_;

        //  copyin
        LocalTensor<float> inputLocal = inputQue_.AllocalTensor<float>();
        DataCopyPadExtParams<float> inputCopyPadExtParams{false, 0, 0, 0};
        DataCopyExtParams inputCopyExtParams{1, static_cast<uint32_t>(loopSize * sizeof(float)), 0, 0, 0};
        DataCopyPad(inputLocal, hRes_[inputOffset], inputCopyExtParams, inputCopyPadExtParams);

        // softmax
        uint32_t mask = 0;
        if (n_ == 4) {
            mask = MASK_4;
        } else if (n == 6) {
            mask = MASK_6;
        } else if (n == 8) {
            mask = MASK_8;
        }
        uint32_t repeatSize = platform::GetVRegSize() / sizeof(float);
        uint16_t repeatTimes = ops::CeilDiv(dataLen, repeatSize);

        LocalTensor<uint32_t> maskTensor = maskBuffer_.Get<uint32_t>();
        LocalTensor<uint32_t> maxTensor = maxBuffer_.Get<float>();
        Duplicate(maskTensor, mask, MASK_NUM);
        CalcSoftmax(inputLocal, maskTensor, maxTensor, loopSize, static_cast<uint32_t>(n_));
        CalcCol();
        CalcRow();
    }
}

} // namespace MhcSinkhorn

#endif