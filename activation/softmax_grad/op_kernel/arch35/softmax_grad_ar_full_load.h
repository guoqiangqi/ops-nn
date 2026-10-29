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
 * \file softmax_grad_ar_full_load.h
 * \brief
 */

#ifndef SOFTMAX_GRAD_AR_FULL_LOAD_H
#define SOFTMAX_GRAD_AR_FULL_LOAD_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "../inc/platform.h"
#include "softmax_grad_base.h"
#include "vf/softmax_grad_vf.h"

namespace SoftmaxGradOps {
using namespace AscendC;
using namespace AscendC::Reg;

using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskMergeMode;
using AscendC::Reg::MaskReg;
using AscendC::Reg::Reduce;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;

static constexpr uint32_t DOUBLE_BUFFER = 2;
static constexpr uint32_t BLOCK_SIZE = Ops::Base::GetUbBlockSize();

template <typename T>
class SoftmaxGradAR : public SoftmaxGradOpsBase {
public:
    __aicore__ inline SoftmaxGradAR(TPipe* pipe) { pipe_ = pipe; };

    __aicore__ inline void Init(GM_ADDR x0, GM_ADDR x1, GM_ADDR y, const SoftmaxGradARTilingData* tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessUB(int64_t ubA, int64_t aOffset);

    __aicore__ inline void NormCompute(const int64_t aSize);

    __aicore__ inline void NormComputePost(const LocalTensor<T>& dstTensor, const LocalTensor<T>& x0Tensor,
                                           const LocalTensor<T>& x1Tensor, const LocalTensor<float>& binAddTmpTensor,
                                           const int64_t aSize, const int64_t rSize, const int64_t stride);

    __aicore__ inline void NormComputeSmallR(const int64_t aSize);

    __aicore__ inline void CopyInX(int64_t ubA, int64_t offset);

    __aicore__ inline void CopyOutY(int64_t ubA, int64_t offset);

private:
    /* global memory address */
    GlobalTensor<T> x0Gm_;
    GlobalTensor<T> x1Gm_;
    GlobalTensor<T> yGm_;

    /* ascendc variable */
    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, 1> x0Queue_;
    TQue<QuePosition::VECIN, 1> x1Queue_;
    TQue<QuePosition::VECOUT, 1> yQueue_;
    TBuf<> binaryTmpLocalBuffer_;

    int64_t blockA_ = 0; // 获取分块操作中的单个块的大小
    const SoftmaxGradARTilingData* tl_ = nullptr;
};

template <typename T>
__aicore__ inline void SoftmaxGradAR<T>::Init(GM_ADDR x0, GM_ADDR x1, GM_ADDR y,
                                              const SoftmaxGradARTilingData* tilingData)
{
    tl_ = tilingData;

    // 获取分块操作中的单个块的大小。判断是否是最后一块，是最后一块，则等于剩余元素的数量，否则等于固定的单核处理的行数
    blockA_ = (AscendC::GetBlockIdx() == AscendC::GetBlockNum() - 1) ?
                  (tl_->a - tl_->aBlockFactor * (AscendC::GetBlockNum() - 1)) :
                  tl_->aBlockFactor;

    // 初始化GM Tensor
    int64_t aGmOffset = tl_->aBlockFactor * AscendC::GetBlockIdx() * tl_->r;
    x0Gm_.SetGlobalBuffer((__gm__ T*)x0 + aGmOffset);
    x1Gm_.SetGlobalBuffer((__gm__ T*)x1 + aGmOffset);
    yGm_.SetGlobalBuffer((__gm__ T*)y + aGmOffset);

    // 初始化Pipe
    int64_t ubBufferSize = tl_->ubFactor * tl_->rAligned;
    pipe_->InitBuffer(x0Queue_, DOUBLE_BUFFER, ubBufferSize * sizeof(T));
    pipe_->InitBuffer(x1Queue_, DOUBLE_BUFFER, ubBufferSize * sizeof(T));
    pipe_->InitBuffer(yQueue_, DOUBLE_BUFFER, ubBufferSize * sizeof(T));
    pipe_->InitBuffer(binaryTmpLocalBuffer_, tl_->binaryTmpSize);
}

template <typename T>
__aicore__ inline void SoftmaxGradAR<T>::Process()
{
    // ubLoop: 表示需要多少个子块来覆盖singleA大小的数据
    int64_t ubLoop = ops::CeilDiv(blockA_, tl_->ubFactor);
    int64_t lastUbFactor = blockA_ - tl_->ubFactor * (ubLoop - 1);
    // 循环处理每个子块
    for (int64_t ubLoopIdx = 0; ubLoopIdx < ubLoop; ubLoopIdx++) {
        // aOffset：计算当前子块的偏移量
        int64_t aOffset = ubLoopIdx * tl_->ubFactor * tl_->r;
        int64_t ubA = (ubLoopIdx == (ubLoop - 1)) ? lastUbFactor : tl_->ubFactor;
        ProcessUB(ubA, aOffset);
    }
}

template <typename T>
__aicore__ inline void SoftmaxGradAR<T>::ProcessUB(int64_t ubA, int64_t aOffset)
{
    if (ubA <= 0 || tl_->r <= 0) {
        return;
    }

    CopyInX(ubA, aOffset);

    if (tl_->r <= CONST_TWO * VL_FP32) {
        NormComputeSmallR(ubA);
    } else {
        NormCompute(ubA);
    }

    CopyOutY(ubA, aOffset);
}

// 块外宿主局部 rLoopCount/oriR/oriRAligned（源自类成员 tl_）经参数传入
template <typename T>
__simd_vf__ inline void ArFullLoadNormComputePost1VF(__ubuf__ T* dst, __ubuf__ T* x0, __ubuf__ T* x1,
                                                     __ubuf__ float* sumTmp, uint16_t loopTimes, int64_t stride,
                                                     int64_t rSize, uint16_t rLoopCount, uint16_t oriR,
                                                     uint16_t oriRAligned)
{
    uint32_t count = static_cast<uint32_t>(rSize);
    AscendC::Reg::RegTensor<float> reg0, reg1, reg2;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; i++) {
        LoadAlign(reg0, sumTmp + i * static_cast<uint32_t>(stride));
        Reduce<AscendC::Reg::ReduceType::SUM>(reg1, reg0, pMask);
        Duplicate(reg2, reg1, pFull);

        uint32_t sreg0 = static_cast<uint32_t>(oriR);
        for (uint16_t j = 0; j < rLoopCount; j++) {
            maskOri = AscendC::Reg::UpdateMask<float>(sreg0);
            AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<T>(i, oriRAligned, j, VL_FP32);
            LoadTensorForDtypeTCallee<T>(x0, reg0, maskOri, dataOff);
            LoadTensorForDtypeTCallee<T>(x1, reg1, maskOri, dataOff);
            Mul(reg1, reg0, reg1, maskOri);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            FusedMulSubDst(reg1, reg0, reg2, maskOri);
#else
            Neg(reg0, reg0, maskOri);
            MulAddDst(reg1, reg0, reg2, maskOri);
#endif
            StoreTensorForDtypeTCallee<T>(dst, reg1, maskOri, dataOff);
        }
    }
}
// 块外宿主局部 rLoopCount/oriR/oriRAligned（源自类成员 tl_）经参数传入
template <typename T>
__simd_vf__ inline void ArFullLoadNormComputePost2VF(__ubuf__ T* dst, __ubuf__ T* x0, __ubuf__ T* x1,
                                                     __ubuf__ float* sumTmpA, __ubuf__ float* sumTmpB,
                                                     uint16_t loopTimes, int64_t stride, int64_t rSize,
                                                     uint16_t rLoopCount, uint16_t oriR, uint16_t oriRAligned)
{
    uint32_t count = static_cast<uint32_t>(rSize - VL_FP32);
    AscendC::Reg::RegTensor<float> reg0, reg1, reg2;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; i++) {
        LoadAlign(reg0, sumTmpA + i * static_cast<uint32_t>(stride));
        LoadAlign(reg1, sumTmpB + i * static_cast<uint32_t>(stride));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(reg0, reg0, reg1, pMask);
#else
        AscendC::Reg::RegTensor<float> cReg;
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, reg0, reg1, pMask);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(reg0, cReg, pMask);
#endif
        Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg0, pFull);
        Duplicate(reg2, reg2, pFull);
        uint32_t sreg0 = static_cast<uint32_t>(oriR);
        for (uint16_t j = 0; j < rLoopCount; j++) {
            maskOri = AscendC::Reg::UpdateMask<float>(sreg0);
            AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<T>(i, oriRAligned, j, VL_FP32);

            LoadTensorForDtypeTCallee<T>(x0, reg0, maskOri, dataOff);
            LoadTensorForDtypeTCallee<T>(x1, reg1, maskOri, dataOff);

            Mul(reg1, reg0, reg1, maskOri);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            FusedMulSubDst(reg1, reg0, reg2, maskOri);
#else
            Neg(reg0, reg0, maskOri);
            MulAddDst(reg1, reg0, reg2, maskOri);
#endif
            StoreTensorForDtypeTCallee<T>(dst, reg1, maskOri, dataOff);
        }
    }
}
template <typename T>
__simd_vf__ inline void ArFullLoadNormComputeSmallR1VF(__ubuf__ T* dst, __ubuf__ T* x0, __ubuf__ T* x1,
                                                       uint16_t loopTimes, uint32_t rAligned, uint32_t rSize)
{
    uint32_t count = static_cast<uint32_t>(rSize);
    AscendC::Reg::RegTensor<float> reg0, reg1, reg2;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; i++) {
        AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<T>(i, rAligned);
        LoadTensorForDtypeTCallee<T>(x0, reg0, pMask, dataOff);
        LoadTensorForDtypeTCallee<T>(x1, reg1, pMask, dataOff);
        Mul(reg2, reg0, reg1, pMask);

        Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg2, pMask);
        Duplicate(reg2, reg2, pFull);

        Mul(reg1, reg0, reg1, pMask);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        FusedMulSubDst(reg1, reg0, reg2, pMask);
#else
        Neg(reg0, reg0, pMask);
        MulAddDst(reg1, reg0, reg2, pMask);
#endif

        StoreTensorForDtypeTCallee<T>(dst, reg1, pMask, dataOff);
    }
}
template <typename T>
__simd_vf__ inline void ArFullLoadNormComputeSmallR2VF(__ubuf__ T* dst, __ubuf__ T* x0, __ubuf__ T* x1,
                                                       __ubuf__ T* x0_1, __ubuf__ T* x1_1, uint16_t loopTimes,
                                                       uint32_t rAligned, uint32_t rSize)
{
    uint32_t count = static_cast<uint32_t>(rSize - VL_FP32);
    AscendC::Reg::RegTensor<float> reg0, reg1, reg0_1, reg1_1, reg2, reg2_1;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; i++) {
        AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<T>(i, rAligned);
        LoadTensorForDtypeTCallee<T>(x0, reg0, pFull, dataOff);
        LoadTensorForDtypeTCallee<T>(x1, reg1, pFull, dataOff);
        LoadTensorForDtypeTCallee<T>(x0_1, reg0_1, pMask, dataOff);
        LoadTensorForDtypeTCallee<T>(x1_1, reg1_1, pMask, dataOff);

        Mul(reg2, reg0, reg1, pFull);
        Mul(reg2_1, reg0_1, reg1_1, pMask);

// 960: Add<MERGING> 融合 Add<ZEROING>+Copy<MERGING>；950: ZEROING 落 reg2_1 + Move
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(reg2, reg2, reg2_1, pMask);
#else
        AscendC::Reg::RegTensor<float> cReg;
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, reg2, reg2_1, pMask);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(reg2, cReg, pMask);
#endif
        Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg2, pFull);
        Duplicate(reg2, reg2, pFull);

        // 950 指令顺序保持 [Mul,Neg,MulAddDst]Store[Mul,Neg,MulAddDst]Store；960 为 [Mul,FMA]Store 同构
        Mul(reg1, reg0, reg1, pFull);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        FusedMulSubDst(reg1, reg0, reg2, pFull);
#else
        Neg(reg0, reg0, pFull);
        MulAddDst(reg1, reg0, reg2, pFull);
#endif
        StoreTensorForDtypeTCallee<T>(dst, reg1, pFull, dataOff);

        Mul(reg1_1, reg0_1, reg1_1, pMask);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        FusedMulSubDst(reg1_1, reg0_1, reg2, pMask);
#else
        Neg(reg0_1, reg0_1, pMask);
        MulAddDst(reg1_1, reg0_1, reg2, pMask);
#endif
        StoreTensorForDtypeTCallee<T>(dst + VL_FP32, reg1_1, pMask, dataOff);
    }
}

template <typename T>
__aicore__ inline void SoftmaxGradAR<T>::NormComputeSmallR(const int64_t aSize)
{
    uint32_t rSize = tl_->r;
    uint32_t rAligned = tl_->rAligned;

    LocalTensor<T> x0Tensor = x0Queue_.DeQue<T>();
    LocalTensor<T> x1Tensor = x1Queue_.DeQue<T>();
    LocalTensor<T> dstTensor = yQueue_.AllocTensor<T>();

    uint16_t loopTimes = aSize;
    if (rSize <= VL_FP32) {
        __ubuf__ T* dst = (__ubuf__ T*)dstTensor.GetPhyAddr();
        __ubuf__ T* x0 = (__ubuf__ T*)x0Tensor.GetPhyAddr();
        __ubuf__ T* x1 = (__ubuf__ T*)x1Tensor.GetPhyAddr();

        asc_vf_call<ArFullLoadNormComputeSmallR1VF<T>>(dst, x0, x1, loopTimes, rAligned, rSize);
    } else {
        __ubuf__ T* dst = (__ubuf__ T*)dstTensor.GetPhyAddr();
        __ubuf__ T* x0 = (__ubuf__ T*)x0Tensor.GetPhyAddr();
        __ubuf__ T* x1 = (__ubuf__ T*)x1Tensor.GetPhyAddr();
        __ubuf__ T* x0_1 = (__ubuf__ T*)x0Tensor.GetPhyAddr() + VL_FP32;
        __ubuf__ T* x1_1 = (__ubuf__ T*)x1Tensor.GetPhyAddr() + VL_FP32;

        asc_vf_call<ArFullLoadNormComputeSmallR2VF<T>>(dst, x0, x1, x0_1, x1_1, loopTimes, rAligned, rSize);
    }

    yQueue_.EnQue(dstTensor);
    x0Queue_.FreeTensor<T>(x0Tensor);
    x1Queue_.FreeTensor<T>(x1Tensor);
}

template <typename T>
__aicore__ inline void SoftmaxGradAR<T>::NormCompute(const int64_t aSize)
{
    LocalTensor<T> x0Tensor = x0Queue_.DeQue<T>();
    LocalTensor<T> x1Tensor = x1Queue_.DeQue<T>();
    LocalTensor<T> dstTensor = yQueue_.AllocTensor<T>();
    LocalTensor<float> reduceSumTempTensor = binaryTmpLocalBuffer_.AllocTensor<float>();

    int64_t ceilVLCount = ops::CeilDiv(static_cast<int64_t>(tl_->r * sizeof(float)),
                                       static_cast<int64_t>(Ops::Base::GetVRegSize()));
    int64_t floorVLCount = ops::FloorDiv(static_cast<int64_t>(tl_->r * sizeof(float)),
                                         static_cast<int64_t>(Ops::Base::GetVRegSize()));
    int64_t foldPoint = FindNearestPower2(ceilVLCount);

    uint16_t outerLoopTimes = aSize;
    uint16_t tailFoldLoopTimes = ceilVLCount - floorVLCount;
    uint32_t tailFoldElemCount = static_cast<uint32_t>(tl_->r - floorVLCount * VL_FP32);
    uint16_t mainFoldLoopTimes = floorVLCount - foldPoint;
    uint16_t unFoldLoopTimes = foldPoint + foldPoint - ceilVLCount;
    uint32_t outerLoopStride = tl_->rAligned;
    uint32_t innerLoopStride = VL_FP32;
    uint32_t outerLoopDstStride = ops::Aligned(static_cast<int64_t>(foldPoint),
                                               static_cast<int64_t>(Ops::Base::GetUbBlockSize() / sizeof(float)));

    int64_t foldSrcBOffset = foldPoint * VL_FP32;
    int64_t tailSrcAOffset = mainFoldLoopTimes * VL_FP32;
    int64_t tailSrcBOffset = floorVLCount * VL_FP32;
    int64_t unFoldSrcOffset = (mainFoldLoopTimes + tailFoldLoopTimes) * VL_FP32;

    __ubuf__ float* dst = (__ubuf__ float*)reduceSumTempTensor.GetPhyAddr();
    __ubuf__ T* foldX0A = (__ubuf__ T*)x0Tensor.GetPhyAddr();
    __ubuf__ T* foldX0B = (__ubuf__ T*)x0Tensor.GetPhyAddr() + foldSrcBOffset;
    __ubuf__ T* tailX0A = (__ubuf__ T*)x0Tensor.GetPhyAddr() + tailSrcAOffset;
    __ubuf__ T* tailX0B = (__ubuf__ T*)x0Tensor.GetPhyAddr() + tailSrcBOffset;
    __ubuf__ T* unFoldX0 = (__ubuf__ T*)x0Tensor.GetPhyAddr() + unFoldSrcOffset;

    __ubuf__ T* foldX1A = (__ubuf__ T*)x1Tensor.GetPhyAddr();
    __ubuf__ T* foldX1B = (__ubuf__ T*)x1Tensor.GetPhyAddr() + foldSrcBOffset;
    __ubuf__ T* tailX1A = (__ubuf__ T*)x1Tensor.GetPhyAddr() + tailSrcAOffset;
    __ubuf__ T* tailX1B = (__ubuf__ T*)x1Tensor.GetPhyAddr() + tailSrcBOffset;
    __ubuf__ T* unFoldX1 = (__ubuf__ T*)x1Tensor.GetPhyAddr() + unFoldSrcOffset;

    ArFullLoadNormComputeAddr<T> addr;
    addr.sumBase = dst;
    addr.foldSrcX0A = foldX0A;
    addr.foldSrcX0B = foldX0B;
    addr.tailSrcX0A = tailX0A;
    addr.tailSrcX0B = tailX0B;
    addr.unFoldX0 = unFoldX0;
    addr.foldSrcX1A = foldX1A;
    addr.foldSrcX1B = foldX1B;
    addr.tailSrcX1A = tailX1A;
    addr.tailSrcX1B = tailX1B;
    addr.unFoldX1 = unFoldX1;
    ArFullLoadNormComputeShape shape;
    shape.outerLoopTimes = outerLoopTimes;
    shape.tailFoldLoopTimes = tailFoldLoopTimes;
    shape.tailFoldElemCount = tailFoldElemCount;
    shape.mainFoldLoopTimes = mainFoldLoopTimes;
    shape.unFoldLoopTimes = unFoldLoopTimes;
    shape.outerLoopStride = outerLoopStride;
    shape.innerLoopStride = innerLoopStride;
    shape.outerLoopDstStride = outerLoopDstStride;
    asc_vf_call<ArFullLoadNormComputeVF<T>>(addr, shape);
    NormComputePost(dstTensor, x0Tensor, x1Tensor, reduceSumTempTensor, aSize, foldPoint, outerLoopDstStride);

    yQueue_.EnQue(dstTensor);
    x0Queue_.FreeTensor<T>(x0Tensor);
    x1Queue_.FreeTensor<T>(x1Tensor);
}

template <typename T>
__aicore__ inline void SoftmaxGradAR<T>::NormComputePost(const LocalTensor<T>& dstTensor,
                                                         const LocalTensor<T>& x0Tensor, const LocalTensor<T>& x1Tensor,
                                                         const LocalTensor<float>& binAddTmpTensor, const int64_t aSize,
                                                         const int64_t rSize, const int64_t stride)
{
    if (rSize <= 0) {
        return;
    }
    if (rSize > CONST_TWO * VL_FP32) {
        return;
    }

    uint16_t loopTimes = aSize;
    uint16_t rLoopCount = tl_->rLoopCount;
    uint16_t oriR = tl_->r;
    uint16_t oriRAligned = tl_->rAligned;

    if (rSize <= VL_FP32) {
        __ubuf__ T* dst = (__ubuf__ T*)dstTensor.GetPhyAddr();
        __ubuf__ T* x0 = (__ubuf__ T*)x0Tensor.GetPhyAddr();
        __ubuf__ T* x1 = (__ubuf__ T*)x1Tensor.GetPhyAddr();
        __ubuf__ float* sumTmp = (__ubuf__ float*)binAddTmpTensor.GetPhyAddr();

        asc_vf_call<ArFullLoadNormComputePost1VF<T>>(dst, x0, x1, sumTmp, loopTimes, stride, rSize, rLoopCount, oriR,
                                                     oriRAligned);
    } else {
        __ubuf__ T* dst = (__ubuf__ T*)dstTensor.GetPhyAddr();
        __ubuf__ float* sumTmpA = (__ubuf__ float*)binAddTmpTensor.GetPhyAddr();
        __ubuf__ float* sumTmpB = (__ubuf__ float*)binAddTmpTensor.GetPhyAddr() + VL_FP32;

        __ubuf__ T* x0 = (__ubuf__ T*)x0Tensor.GetPhyAddr();
        __ubuf__ T* x1 = (__ubuf__ T*)x1Tensor.GetPhyAddr();

        asc_vf_call<ArFullLoadNormComputePost2VF<T>>(dst, x0, x1, sumTmpA, sumTmpB, loopTimes, stride, rSize,
                                                     rLoopCount, oriR, oriRAligned);
    }
}

template <typename T>
__aicore__ inline void SoftmaxGradAR<T>::CopyInX(int64_t ubA, int64_t offset)
{
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyExtParams copyInParams;
    copyInParams.blockCount = ubA;
    copyInParams.blockLen = tl_->r * sizeof(T);
    copyInParams.srcStride = 0;
    copyInParams.dstStride = (tl_->rAligned - tl_->r) * sizeof(T) / BLOCK_SIZE;

    LocalTensor<T> x0InUb = x0Queue_.AllocTensor<T>();
    DataCopyPad(x0InUb, x0Gm_[offset], copyInParams, padParams);
    x0Queue_.EnQue(x0InUb);

    LocalTensor<T> x1InUb = x1Queue_.AllocTensor<T>();
    DataCopyPad(x1InUb, x1Gm_[offset], copyInParams, padParams);
    x1Queue_.EnQue(x1InUb);
}

template <typename T>
__aicore__ inline void SoftmaxGradAR<T>::CopyOutY(int64_t ubA, int64_t offset)
{
    DataCopyExtParams copyOutParams;
    copyOutParams.blockCount = ubA;
    copyOutParams.blockLen = tl_->r * sizeof(T);
    copyOutParams.srcStride = (tl_->rAligned - tl_->r) * sizeof(T) / BLOCK_SIZE;
    copyOutParams.dstStride = 0;

    LocalTensor<T> yOutUb = yQueue_.DeQue<T>();
    DataCopyPad(yGm_[offset], yOutUb, copyOutParams);
    yQueue_.FreeTensor(yOutUb);
}

} // namespace SoftmaxGradOps
#endif // SOFTMAX_GRAD_AR_FULL_LOAD_H
