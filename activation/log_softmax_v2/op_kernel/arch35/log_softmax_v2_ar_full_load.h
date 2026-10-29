/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License") Please refer to the License for details. You may not use this
 * file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON AN
 * "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

/*!
 * \file log_softmax_v2_ar_full_load.h
 * \brief
 */

#ifndef LOG_SOFTMAX_V2_AR_FULL_LOAD_H
#define LOG_SOFTMAX_V2_AR_FULL_LOAD_H

#include "../../softmax_v2/arch35/softmax_v2_base.h"
#include "../inc/kernel_utils.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "op_kernel/math_util.h"
#include "op_kernel/platform_util.h"
#include "vf/log_softmax_v2_vf.h"

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif

namespace LogSoftmaxV2Ops {
using namespace AscendC;
using namespace SoftmaxV2Ops;
using AscendC::Reg::Add;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::Move;
using AscendC::Reg::Reduce;
using AscendC::Reg::StoreAlign;

constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t BLOCK_SIZE = Ops::Base::GetUbBlockSize();

template <typename T_in, typename T_out>
class LogSoftmaxV2AR : public SoftmaxV2OpsBase {
public:
    __aicore__ inline LogSoftmaxV2AR(TPipe* pipe) { pipe_ = pipe; };

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxV2ARTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessUB(int64_t ubA, int64_t aOffset);

    __aicore__ inline void FirstNormCompute(int64_t ubA, __ubuf__ T_in* xInAddr, __ubuf__ float* xTmpLocalAddr);
    __aicore__ inline void SecondNormCompute(const LocalTensor<T_out>& dstTensor, const LocalTensor<float>& srcTensor,
                                             const LocalTensor<float>& reduceSumTempTensor, const int64_t aSize,
                                             const int64_t rSize, const int64_t stride);
    __aicore__ inline void SecondNormComputePost(const LocalTensor<T_out>& dstTensor,
                                                 const LocalTensor<float>& srcTensor,
                                                 const LocalTensor<float>& oriSrcTensor, const int64_t aSize,
                                                 const int64_t rSize, const int64_t stride);
    __aicore__ inline void SecondNormComputeWithExpPost(const LocalTensor<T_out>& dstTensor,
                                                        const LocalTensor<float>& srcTensor,
                                                        const LocalTensor<float>& oriSrcTensor, const int64_t aSize,
                                                        const int64_t rSize, const int64_t stride);
    __aicore__ inline void CopyInX(const LocalTensor<T_in>& xInUb, int64_t ubA, int64_t offset);
    __aicore__ inline void CopyOutY(const LocalTensor<T_out>& yOutUb, int64_t ubA, int64_t offset);

private:
    /* global memory address */
    GlobalTensor<T_in> xGm_;
    GlobalTensor<T_out> yGm_;

    /* ascendc variable */
    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, 1> xQueue_;
    TQue<QuePosition::VECOUT, 1> yQueue_;

    TBuf<> xTmpLocalBuffer_;
    TBuf<> binaryTmpLocalBuffer_;

    int64_t blockA_ = 0; // 获取分块操作中的单个块的大小
    const SoftmaxV2ARTilingData* tl_ = nullptr;
};

template <typename T_in, typename T_out>
__aicore__ inline void LogSoftmaxV2AR<T_in, T_out>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxV2ARTilingData* tilingData)
{
    this->tl_ = tilingData;
    // GM not need align.
    // 获取分块操作中的单个块的大小。判断是否是最后一块，是最后一块，则等于剩余元素的数量，否则等于固定的单核处理的行数
    this->blockA_ = (AscendC::GetBlockIdx() == AscendC::GetBlockNum() - 1) ?
                        (tl_->a - tl_->aBlockFactor * (AscendC::GetBlockNum() - 1)) :
                        tl_->aBlockFactor;
    int64_t aGmOffset = tl_->aBlockFactor * AscendC::GetBlockIdx() * tl_->r;
    // 初始化GM Tensor
    xGm_.SetGlobalBuffer((__gm__ T_in*)x + aGmOffset);
    yGm_.SetGlobalBuffer((__gm__ T_out*)y + aGmOffset);

    // 初始化Pipe
    int64_t ubBufferSize = tl_->ubFactor * tl_->rAligned;
    pipe_->InitBuffer(this->xQueue_, DOUBLE_BUFFER, ubBufferSize * sizeof(T_in));
    pipe_->InitBuffer(this->yQueue_, DOUBLE_BUFFER, ubBufferSize * sizeof(T_out));
    pipe_->InitBuffer(this->xTmpLocalBuffer_, ubBufferSize * sizeof(float));
    pipe_->InitBuffer(this->binaryTmpLocalBuffer_, tl_->binaryTmpSize);
}

template <typename T_in, typename T_out>
__aicore__ inline void LogSoftmaxV2AR<T_in, T_out>::Process()
{
    // ubLoop: 表示需要多少个子块来覆盖singleA大小的数据
    int64_t ubLoop = Ops::Base::CeilDiv(this->blockA_, tl_->ubFactor);
    int64_t lastUbFactor = this->blockA_ - tl_->ubFactor * (ubLoop - 1);
    // 循环处理每个子块
    for (int64_t ubLoopIdx = 0; ubLoopIdx < ubLoop; ubLoopIdx++) {
        // aOffset：计算当前子块的偏移量
        int64_t aOffset = ubLoopIdx * tl_->ubFactor * tl_->r;
        int64_t ubA = (ubLoopIdx == (ubLoop - 1)) ? lastUbFactor : tl_->ubFactor;
        ProcessUB(ubA, aOffset);
    }
}

template <typename T_in, typename T_out>
__aicore__ inline void LogSoftmaxV2AR<T_in, T_out>::ProcessUB(int64_t ubA, int64_t aOffset)
{
    LocalTensor<T_in> xInUb = xQueue_.AllocTensor<T_in>();
    CopyInX(xInUb, ubA, aOffset);
    xQueue_.EnQue(xInUb);
    xInUb = xQueue_.DeQue<T_in>();

    LocalTensor<float> binaryTmpLocalTensor = binaryTmpLocalBuffer_.AllocTensor<float>();
    LocalTensor<float> xTmpLocalTensor = xTmpLocalBuffer_.AllocTensor<float>();

    __ubuf__ T_in* xInUbAddr = (__ubuf__ T_in*)xInUb.GetPhyAddr();
    __ubuf__ float* xTmpLocalAddr = (__ubuf__ float*)xTmpLocalTensor.GetPhyAddr();
    __ubuf__ float* binaryTmpLocalAddr = (__ubuf__ float*)binaryTmpLocalTensor.GetPhyAddr();

    FirstNormCompute(ubA, xInUbAddr, xTmpLocalAddr);
    xQueue_.FreeTensor<T_in>(xInUb);
    LocalTensor<T_out> yInUb = yQueue_.AllocTensor<T_out>();
    SecondNormCompute(yInUb, xTmpLocalTensor, binaryTmpLocalTensor, ubA, tl_->r, tl_->rAligned);
    yQueue_.EnQue(yInUb);

    LocalTensor<T_out> yOutUb = yQueue_.DeQue<T_out>();
    CopyOutY(yOutUb, ubA, aOffset);
    yQueue_.FreeTensor(yOutUb);
}

template <typename T_in, typename T_out>
__aicore__ inline void LogSoftmaxV2AR<T_in, T_out>::FirstNormCompute(int64_t ubA, __ubuf__ T_in* xInAddr,
                                                                     __ubuf__ float* xTmpLocalAddr)
{
    int64_t rAligned = tl_->rAligned;
    int64_t ubActualR = tl_->r;
    uint16_t ubActualA = static_cast<uint16_t>(ubA);
    int64_t tailUbBlockSize = tl_->r - VL_FP32 * (tl_->rLoopCount - 1);
    uint16_t rLoopCount = static_cast<uint16_t>(tl_->rLoopCount);
    uint16_t rLoopCountTmp = rLoopCount - 1;

    asc_vf_call<ArFullLoadFirstNormComputeVF<T_in>>(xInAddr, xTmpLocalAddr, ubActualA, rAligned, ubActualR,
                                                    tailUbBlockSize, rLoopCount, rLoopCountTmp);
}

template <typename T_in, typename T_out>
__aicore__ inline void LogSoftmaxV2AR<T_in, T_out>::SecondNormComputePost(const LocalTensor<T_out>& dstTensor,
                                                                          const LocalTensor<float>& srcTensor,
                                                                          const LocalTensor<float>& oriSrcTensor,
                                                                          const int64_t aSize, const int64_t rSize,
                                                                          const int64_t stride)
{
    if (aSize <= 0) {
        return;
    }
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
        __ubuf__ T_out* dst = (__ubuf__ T_out*)dstTensor.GetPhyAddr();
        __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
        __ubuf__ float* oriSrc = (__ubuf__ float*)oriSrcTensor.GetPhyAddr();

        asc_vf_call<ArFullLoadSecondNormPostSmallVF<T_out>>(dst, src, oriSrc, loopTimes, stride, rSize, rLoopCount,
                                                            oriR, oriRAligned);
    } else {
        __ubuf__ T_out* dst = (__ubuf__ T_out*)dstTensor.GetPhyAddr();
        __ubuf__ float* src0 = (__ubuf__ float*)srcTensor.GetPhyAddr();
        __ubuf__ float* src1 = (__ubuf__ float*)srcTensor.GetPhyAddr() + VL_FP32;
        __ubuf__ float* oriSrc = (__ubuf__ float*)oriSrcTensor.GetPhyAddr();

        asc_vf_call<ArFullLoadSecondNormPostLargeVF<T_out>>(dst, src0, src1, oriSrc, loopTimes, stride, rSize,
                                                            rLoopCount, oriR, oriRAligned);
    }
}

template <typename T_out>
__simd_vf__ inline void ArFullLoadSecondNormExpPostLargeVF(__ubuf__ T_out* dst, __ubuf__ float* src0,
                                                           __ubuf__ float* src1, __ubuf__ float* oriSrc,
                                                           uint16_t loopTimes, int64_t stride, int64_t rSize,
                                                           uint16_t rLoopCount, uint16_t oriR, uint16_t oriRAligned)
{
    uint32_t count = static_cast<uint32_t>(rSize - VL_FP32);
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg, dReg, eReg;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(i, stride);
        LoadAlign(aReg, src0, arOff0);
        AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<float>(i, stride);
        LoadAlign(bReg, src1, arOff1);
        Exp(aReg, aReg, pFull);
        Exp(bReg, bReg, pMask);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, aReg, bReg, pMask);
#else
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
#endif
        Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
        Duplicate(dReg, bReg, pFull);
        Log(dReg, dReg, pFull);
        uint32_t sreg0 = static_cast<uint32_t>(oriR);
        for (uint16_t j = 0; j < rLoopCount; ++j) {
            maskOri = AscendC::Reg::UpdateMask<float>(sreg0);
            AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<float>(i, oriRAligned, j, VL_FP32);
            AscendC::Reg::AddrReg dstOff = AscendC::Reg::CreateAddrReg<T_out>(i, oriRAligned, j, VL_FP32);
            LoadAlign(eReg, oriSrc, dataOff);
            Sub(eReg, eReg, dReg, maskOri);
            StoreTensorForDtypeTCallee<T_out>(dst, eReg, maskOri, dstOff);
        }
    }
}
template <typename T_out>
__simd_vf__ inline void ArFullLoadSecondNormExpPostSmallVF(__ubuf__ T_out* dst, __ubuf__ float* src,
                                                           __ubuf__ float* oriSrc, uint16_t loopTimes, int64_t stride,
                                                           int64_t rSize, uint16_t rLoopCount, uint16_t oriR,
                                                           uint16_t oriRAligned)
{
    uint32_t count = static_cast<uint32_t>(rSize);
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg, dReg;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(i, stride);
        LoadAlign(aReg, src, arOff2);
        Exp(aReg, aReg, pMask);
        Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pMask);
        Duplicate(cReg, bReg, pFull);
        Log(cReg, cReg, pFull);
        uint32_t sreg0 = static_cast<uint32_t>(oriR);
        for (uint16_t j = 0; j < rLoopCount; ++j) {
            maskOri = AscendC::Reg::UpdateMask<float>(sreg0);
            AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<float>(i, oriRAligned, j, VL_FP32);
            AscendC::Reg::AddrReg dstOff = AscendC::Reg::CreateAddrReg<T_out>(i, oriRAligned, j, VL_FP32);
            LoadAlign(dReg, oriSrc, dataOff);
            Sub(dReg, dReg, cReg, maskOri);
            StoreTensorForDtypeTCallee<T_out>(dst, dReg, maskOri, dstOff);
        }
    }
}

template <typename T_in, typename T_out>
__aicore__ inline void LogSoftmaxV2AR<T_in, T_out>::SecondNormComputeWithExpPost(
    const LocalTensor<T_out>& dstTensor, const LocalTensor<float>& srcTensor, const LocalTensor<float>& oriSrcTensor,
    const int64_t aSize, const int64_t rSize, const int64_t stride)
{
    if (aSize <= 0) {
        return;
    }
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
        __ubuf__ T_out* dst = (__ubuf__ T_out*)dstTensor.GetPhyAddr();
        __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
        __ubuf__ float* oriSrc = (__ubuf__ float*)oriSrcTensor.GetPhyAddr();

        asc_vf_call<ArFullLoadSecondNormExpPostSmallVF<T_out>>(dst, src, oriSrc, loopTimes, stride, rSize, rLoopCount,
                                                               oriR, oriRAligned);
    } else {
        __ubuf__ T_out* dst = (__ubuf__ T_out*)dstTensor.GetPhyAddr();
        __ubuf__ float* src0 = (__ubuf__ float*)srcTensor.GetPhyAddr();
        __ubuf__ float* src1 = (__ubuf__ float*)srcTensor.GetPhyAddr() + VL_FP32;
        __ubuf__ float* oriSrc = (__ubuf__ float*)oriSrcTensor.GetPhyAddr();
        asc_vf_call<ArFullLoadSecondNormExpPostLargeVF<T_out>>(dst, src0, src1, oriSrc, loopTimes, stride, rSize,
                                                               rLoopCount, oriR, oriRAligned);
    }
}

template <typename T_in, typename T_out>
__aicore__ inline void LogSoftmaxV2AR<T_in, T_out>::SecondNormCompute(const LocalTensor<T_out>& dstTensor,
                                                                      const LocalTensor<float>& srcTensor,
                                                                      const LocalTensor<float>& reduceSumTempTensor,
                                                                      const int64_t aSize, const int64_t rSize,
                                                                      const int64_t stride)
{
    if (aSize <= 0) {
        return;
    }
    if (rSize <= 0) {
        return;
    }
    if (rSize <= CONST_TWO * VL_FP32) {
        SecondNormComputeWithExpPost(dstTensor, srcTensor, srcTensor, aSize, rSize, stride);
        return;
    }

    int64_t ceilVLCount = Ops::Base::CeilDiv(static_cast<int64_t>(rSize * sizeof(float)),
                                             static_cast<int64_t>(Ops::Base::GetVRegSize()));
    int64_t floorVLCount = Ops::Base::FloorDiv(static_cast<int64_t>(rSize * sizeof(float)),
                                               static_cast<int64_t>(Ops::Base::GetVRegSize()));
    int64_t foldPoint = FindNearestPower2(ceilVLCount);

    uint16_t outerLoopTimes = aSize;
    uint16_t tailFoldLoopTimes = ceilVLCount - floorVLCount;
    uint32_t tailFoldElemCount = static_cast<uint32_t>(rSize - floorVLCount * VL_FP32);
    uint16_t mainFoldLoopTimes = floorVLCount - foldPoint;
    uint16_t unFoldLoopTimes = foldPoint + foldPoint - ceilVLCount;
    uint32_t outerLoopStride = stride;
    uint32_t innerLoopStride = VL_FP32;
    uint32_t outerLoopDstStride = ops::Aligned(static_cast<int64_t>(foldPoint),
                                               static_cast<int64_t>(Ops::Base::GetUbBlockSize() / sizeof(float)));

    int64_t foldSrcBOffset = foldPoint * VL_FP32;
    int64_t tailSrcAOffset = mainFoldLoopTimes * VL_FP32;
    int64_t tailSrcBOffset = floorVLCount * VL_FP32;
    int64_t unFoldSrcOffset = (mainFoldLoopTimes + tailFoldLoopTimes) * VL_FP32;

    __ubuf__ float* reduceSumTempBase = (__ubuf__ float*)reduceSumTempTensor.GetPhyAddr();
    __ubuf__ float* foldSrcA = (__ubuf__ float*)srcTensor.GetPhyAddr();
    __ubuf__ float* foldSrcB = (__ubuf__ float*)srcTensor.GetPhyAddr() + foldSrcBOffset;
    __ubuf__ float* tailSrcA = (__ubuf__ float*)srcTensor.GetPhyAddr() + tailSrcAOffset;
    __ubuf__ float* tailSrcB = (__ubuf__ float*)srcTensor.GetPhyAddr() + tailSrcBOffset;
    __ubuf__ float* unFoldSrc = (__ubuf__ float*)srcTensor.GetPhyAddr() + unFoldSrcOffset;

    asc_vf_call<ArFullLoadSecondNormComputeVF>(reduceSumTempBase, foldSrcA, foldSrcB, tailSrcA, tailSrcB, unFoldSrc,
                                               outerLoopTimes, mainFoldLoopTimes, tailFoldLoopTimes, unFoldLoopTimes,
                                               outerLoopStride, innerLoopStride, outerLoopDstStride, tailFoldElemCount);
    SecondNormComputePost(dstTensor, reduceSumTempTensor, srcTensor, aSize, foldPoint, outerLoopDstStride);
}

template <typename T_in, typename T_out>
__aicore__ inline void LogSoftmaxV2AR<T_in, T_out>::CopyInX(const LocalTensor<T_in>& xInUb, int64_t ubA, int64_t offset)
{
    DataCopyPadExtParams<T_in> padParams{false, 0, 0, 0};
    DataCopyExtParams copyInParams;
    copyInParams.blockCount = ubA;
    copyInParams.blockLen = tl_->r * sizeof(T_in);
    copyInParams.srcStride = 0;
    copyInParams.dstStride = (tl_->rAligned - tl_->r) * sizeof(T_in) / BLOCK_SIZE;
    DataCopyPad(xInUb, xGm_[offset], copyInParams, padParams);
}

template <typename T_in, typename T_out>
__aicore__ inline void LogSoftmaxV2AR<T_in, T_out>::CopyOutY(const LocalTensor<T_out>& yOutUb, int64_t ubA,
                                                             int64_t offset)
{
    DataCopyExtParams copyOutParams;
    copyOutParams.blockCount = ubA;
    copyOutParams.blockLen = tl_->r * sizeof(T_out);
    copyOutParams.srcStride = (tl_->rAligned - tl_->r) * sizeof(T_out) / BLOCK_SIZE;
    copyOutParams.dstStride = 0;
    DataCopyPad(yGm_[offset], yOutUb, copyOutParams);
}

} // namespace LogSoftmaxV2Ops
#endif // SOFTMAX_V2_AR_FULL_LOAD_H
