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
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"

namespace MhcSinkhorn {
using namespace AscendC;

constexpr int64_t MASK_BUFFER_SIZE = 64;
constexpr uint32_t MASK_4 = 0b10001000100010000000000000000000;
constexpr uint32_t MASK_6 = 0b10001000100010001000100000000000;
constexpr uint32_t MASK_8 = 0b10001000100010001000100010001000;
constexpr int64_t MASK_NUM = 8;
constexpr int64_t INDEX_BLOCK_LEN = 8;
constexpr int64_t MAX_BUFFER_SIZE = 256;
constexpr int64_t DOUBLE_BUFFER = 2;

// static constexpr MicroAPI::ReduceSpecificMode sprMode = {
//     MicroAPI::MaskMergeMode::ZEROING, MicroAPI::DistributionPos::DATABLOCK_DISCRETE};

class MhcSinkhornSimd {
public:
    __aicore__ inline MhcSinkhornSimd(TPipe& pipe, const MhcSinkhornTilingData& tilingData)
        : pipe_(pipe), tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR h_res, GM_ADDR y, GM_ADDR norm_out, GM_ADDR sum_out, GM_ADDR tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CalcSoftmax(
    __local_mem__ float* inputAddr, __local_mem__ float* outputAddr, __local_mem__ uint32_t* maskAddr,
    __local_mem__ float* maxAddr, uint32_t dataLen, uint32_t n);
    __aicore__ inline void CalcCol(
    __local_mem__ float* inputAddr, __local_mem__ float* outputAddr, __local_mem__ uint32_t* maskAddr,
    __local_mem__ float* maxAddr, uint32_t dataLen, uint32_t n, float eps);
    __aicore__ inline void CalcRow(
    __local_mem__ float* inputAddr, __local_mem__ float* outputAddr, __local_mem__ uint32_t* maskAddr,
    __local_mem__ float* maxAddr, uint32_t dataLen, uint32_t n, float eps);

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

__aicore__ inline void MhcSinkhornSimd::Init(GM_ADDR h_res, GM_ADDR y, GM_ADDR norm_out, GM_ADDR sum_out, GM_ADDR tiling)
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

// 计算max并存入maxtensor
__aicore__ inline void MhcSinkhornSimd::CalcSoftmax(
    __local_mem__ float* inputAddr, __local_mem__ float* outputAddr, __local_mem__ uint32_t* maskAddr,
    __local_mem__ float* maxAddr, uint32_t dataLen, uint32_t n)
{
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg maskReg = MicroAPI::CreateMask<uint32_t>();
        MicroAPI::LoadAlign(maskReg, maskAddr);

        MicroAPI::RegTensor<float> gatherReg;
        MicroAPI::RegTensor<float> maxReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<float> softmaxReg;
        MicroAPI::RegTensor<int32_t> indexReg;
        MicroAPI::RegTensor<int32_t> orderReg;
        MicroAPI::RegTensor<int32_t> duplicateReg1;
        MicroAPI::RegTensor<int32_t> duplicateReg2;
        MicroAPI::RegTensor<int32_t> tmpReg1;
        MicroAPI::RegTensor<int32_t> tmpReg2;
        MicroAPI::RegTensor<int32_t> tmpReg3;
        MicroAPI::MaskReg indexMask = MicroAPI::UpdateMask<uint32_t>(dataLen);

        MicroAPI::Duplicate(duplicateReg1, INDEX_BLOCK_LEN);
        MicroAPI::Duplicate(duplicateReg2, static_cast<int32_t>(n * n));
        MicroAPI::Arange(orderReg, static_cast<int32_t>(0));
        MicroAPI::Div(tmpReg1, orderReg, duplicateReg1, indexMask);
        MicroAPI::Mul(tmpReg2, tmpReg1, duplicateReg1, indexMask);
        MicroAPI::Sub(tmpReg2, orderReg, tmpReg2, indexMask);
        MicroAPI::Mul(tmpReg3, tmpReg1, duplicateReg2, indexMask);
        MicroAPI::Add(indexReg, tmpReg2, tmpReg3, indexMask);
        MicroAPI::DataCopyGather(gatherReg, inputAddr, (MicroAPI::RegTensor<uint32_t>&)(indexReg), indexMask);

        MicroAPI::ReduceMaxWithDataBlock(maxReg, gatherReg, maskReg);
        MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM>(maxAddr, maxReg, maskReg);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_E2B_B32>(maxReg, maxAddr);

        MicroAPI::Sub(softmaxReg, gatherReg, maxReg, maskReg);
        MicroAPI::Exp(softmaxReg, softmaxReg, maskReg);

        MicroAPI::ReduceSumWithDataBlock(sumReg, softmaxReg, maskReg);
        MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM>(maxAddr, sumReg, maskReg);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_E2B_B32>(sumReg, maxAddr);
        MicroAPI::Div(softmaxReg, softmaxReg, sumReg, maskReg);

        MicroAPI::DataCopyScatter(inputAddr, softmaxReg, (MicroAPI::RegTensor<uint32_t>&)(indexReg), maskReg);
    }
}

__aicore__ inline void MhcSinkhornSimd::CalcCol(
    __local_mem__ float* inputAddr, __local_mem__ float* outputAddr, __local_mem__ uint32_t* maskAddr,
    __local_mem__ float* maxAddr, uint32_t dataLen, uint32_t n, float eps)
{
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg maskReg = MicroAPI::CreateMask<uint32_t>();
        MicroAPI::LoadAlign(maskReg, maskAddr);

        MicroAPI::RegTensor<float> gatherReg;
        MicroAPI::RegTensor<float> resReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<int32_t> indexReg;
        MicroAPI::RegTensor<int32_t> orderReg;
        MicroAPI::RegTensor<int32_t> duplicateReg1;
        MicroAPI::RegTensor<int32_t> duplicateReg2;
        MicroAPI::RegTensor<int32_t> tmpReg1;
        MicroAPI::RegTensor<int32_t> tmpReg2;
        MicroAPI::RegTensor<int32_t> tmpReg3;
        MicroAPI::MaskReg indexMask = MicroAPI::UpdateMask<uint32_t>(dataLen);

        MicroAPI::Duplicate(duplicateReg1, INDEX_BLOCK_LEN);
        MicroAPI::Duplicate(duplicateReg2, static_cast<int32_t>(n * n));
        MicroAPI::Arange(orderReg, static_cast<int32_t>(0));
        MicroAPI::Div(tmpReg1, orderReg, duplicateReg1, indexMask);
        MicroAPI::Mul(tmpReg2, tmpReg1, duplicateReg1, indexMask);
        MicroAPI::Sub(tmpReg2, orderReg, tmpReg2, indexMask);
        MicroAPI::Muls(tmpReg2, tmpReg2, n, indexMask);
        MicroAPI::Mul(tmpReg3, tmpReg1, duplicateReg2, indexMask);
        MicroAPI::Add(indexReg, tmpReg2, tmpReg3, indexMask);
        MicroAPI::DataCopyGather(gatherReg, inputAddr, (MicroAPI::RegTensor<uint32_t>&)(indexReg), indexMask);

        MicroAPI::ReduceSumWithDataBlock(sumReg, gatherReg, maskReg);
        MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM>(maxAddr, sumReg, maskReg);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_E2B_B32>(sumReg, maxAddr);
        MicroAPI::Adds(sumReg, sumReg, eps, maskReg);
        MicroAPI::Div(resReg, sumReg, gatherReg, maskReg);

        MicroAPI::DataCopyScatter(inputAddr, resReg, (MicroAPI::RegTensor<uint32_t>&)(indexReg), maskReg);
    }
}

__aicore__ inline void MhcSinkhornSimd::CalcRow(
    __local_mem__ float* inputAddr, __local_mem__ float* outputAddr, __local_mem__ uint32_t* maskAddr,
    __local_mem__ float* maxAddr, uint32_t dataLen, uint32_t n, float eps)
{
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg maskReg = MicroAPI::CreateMask<uint32_t>();
        MicroAPI::LoadAlign(maskReg, maskAddr);

        MicroAPI::RegTensor<float> gatherReg;
        MicroAPI::RegTensor<float> resReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<int32_t> indexReg;
        MicroAPI::RegTensor<int32_t> orderReg;
        MicroAPI::RegTensor<int32_t> duplicateReg1;
        MicroAPI::RegTensor<int32_t> duplicateReg2;
        MicroAPI::RegTensor<int32_t> tmpReg1;
        MicroAPI::RegTensor<int32_t> tmpReg2;
        MicroAPI::RegTensor<int32_t> tmpReg3;
        MicroAPI::MaskReg indexMask = MicroAPI::UpdateMask<uint32_t>(dataLen);

        MicroAPI::Duplicate(duplicateReg1, INDEX_BLOCK_LEN);
        MicroAPI::Duplicate(duplicateReg2, static_cast<int32_t>(n * n));
        MicroAPI::Arange(orderReg, static_cast<int32_t>(0));
        MicroAPI::Div(tmpReg1, orderReg, duplicateReg1, indexMask);
        MicroAPI::Mul(tmpReg2, tmpReg1, duplicateReg1, indexMask);
        MicroAPI::Sub(tmpReg2, orderReg, tmpReg2, indexMask);
        MicroAPI::Mul(tmpReg3, tmpReg1, duplicateReg2, indexMask);
        MicroAPI::Add(indexReg, tmpReg2, tmpReg3, indexMask);
        MicroAPI::DataCopyGather(gatherReg, inputAddr, (MicroAPI::RegTensor<uint32_t>&)(indexReg), indexMask);

        MicroAPI::ReduceSumWithDataBlock(sumReg, gatherReg, maskReg);
        MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM>(maxAddr, sumReg, maskReg);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_E2B_B32>(sumReg, maxAddr);
        MicroAPI::Adds(sumReg, sumReg, eps, maskReg);
        MicroAPI::Div(resReg, sumReg, gatherReg, maskReg);

        MicroAPI::DataCopyScatter(inputAddr, resReg, (MicroAPI::RegTensor<uint32_t>&)(indexReg), maskReg);
    }
}

__aicore__ inline void MhcSinkhornSimd::Process()
{
    LocalTensor<float> inputLocal = inputQue_.AllocTensor<float>();
    LocalTensor<float> outputLocal = outputQue_.AllocTensor<float>();
    LocalTensor<uint32_t> maskLocal = maskBuffer_.Get<uint32_t>();
    LocalTensor<float> maxLocal = maxBuffer_.Get<float>();

    for (int64_t i = 0; i < loop_; i++) {
        int64_t inputOffset = (blockIdx_ * tilingData_.tNormCore + i * tUbFactor_) * n_ * n_;
        uint32_t loopSize = (i == loop_ - 1) ? tailLoopSize_ * n_ * n_ : tUbFactor_ * n_ * n_;

        //  copyin
        DataCopyPadExtParams<float> dataCopyPadExtParams{false, 0, 0, 0};
        DataCopyExtParams dataCopyExtParams{1, static_cast<uint32_t>(loopSize * sizeof(float)), 0, 0, 0};
        DataCopyPad(inputLocal, hRes_[inputOffset], dataCopyExtParams, dataCopyPadExtParams);

        // softmax
        uint32_t mask = 0;
        if (n_ == 4) {
            mask = MASK_4;
        } else if (n_ == 6) {
            mask = MASK_6;
        } else if (n_ == 8) {
            mask = MASK_8;
        }
        Duplicate(maskLocal, mask, MASK_NUM);

        uint32_t repeatSize = platform::GetVRegSize() / sizeof(float);
        repeatSize *= n_;
        uint16_t repeatTimes = ops::CeilDiv(loopSize, repeatSize);
        __local_mem__ float* inputAddr = (__local_mem__ float*)inputLocal.GetPhyAddr();
        __local_mem__ float* outputAddr = (__local_mem__ float*)outputLocal.GetPhyAddr();
        __local_mem__ uint32_t* maskAddr = (__local_mem__ uint32_t*)maskLocal.GetPhyAddr();
        __local_mem__ float* maxAddr = (__local_mem__ float*)maxLocal.GetPhyAddr();

        for (uint16_t i = 0; i < repeatTimes; i++) {
            for (uint16_t j = 0; j < n_; j++) {
                auto curInputAddr = inputAddr + i * repeatSize + j * n_;
                auto curOutputAddr = outputAddr + i * repeatSize + j * n_;
                CalcSoftmax(curInputAddr, curOutputAddr, maskAddr, maxAddr, repeatSize, static_cast<uint32_t>(n_));
            }
        }

        for (int64_t iter = 0; iter < tilingData_.num_iters; iter++) {
            for (uint16_t i = 0; i < repeatTimes; i++) {
                for (uint16_t j = 0; j < n_; j++) {
                    auto curInputAddrCol = inputAddr + i * repeatSize + n_;
                    auto curOutputAddrCol = outputAddr + i * repeatSize + n_;
                    auto curInputAddrRow = inputAddr + i * repeatSize + j * n_;
                    auto curOutputAddrRow = outputAddr + i * repeatSize + j * n_;
                    CalcCol(
                        curInputAddrCol, curOutputAddrCol, maskAddr, maxAddr, repeatSize, static_cast<uint32_t>(n_), tilingData_.eps);
                    CalcRow(
                        curInputAddrCol, curOutputAddrCol, maskAddr, maxAddr, repeatSize, static_cast<uint32_t>(n_), tilingData_.eps);
                }
            }
        }
        DataCopyPad(y_[inputOffset], inputLocal, dataCopyExtParams);
    }
    inputQue_.FreeTensor<float>(inputLocal);
    outputQue_.FreeTensor<float>(outputLocal);
}

} // namespace MhcSinkhorn

#endif