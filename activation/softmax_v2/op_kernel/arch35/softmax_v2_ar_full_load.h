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
 * \file softmax_v2_ar_full_load.h
 * \brief
 */

#ifndef SOFTMAX_V2_AR_FULL_LOAD_H
#define SOFTMAX_V2_AR_FULL_LOAD_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

#include "softmax_v2_base.h"

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif

namespace SoftmaxV2Ops {
using namespace AscendC;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::Move;
using AscendC::Reg::Reduce;
using AscendC::Reg::StoreAlign;

constexpr static uint32_t DOUBLE_BUFFER = 2;
constexpr static uint32_t BLOCK_SIZE = Ops::Base::GetUbBlockSize();

template <bool Cond, typename T, typename F>
struct SoftmaxV2CondType {
    using type = F;
};
template <typename T, typename F>
struct SoftmaxV2CondType<true, T, F> {
    using type = T;
};

template <typename T_in, typename T_out>
class SoftmaxV2AR : public SoftmaxV2OpsBase {
public:
    __aicore__ inline SoftmaxV2AR(TPipe* pipe) { pipe_ = pipe; };

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxV2ARTilingData* tilingData);
    __aicore__ inline void Process();

private:
    // 小VL平台（VL<64B，如5162）且fp16输入/输出：按b16原生计算不做升精度，exp中间量与部分和存half。
    // 计算采用打包满寄存器惯用法（DIST_NORM装载+UpdateMask<half>），每迭代VL_CMP个元素（half为VL_FP16），
    // 与tiling侧IsNativeB16Compute()同源（均派生自向量寄存器宽度与输入输出dtype），两侧不会失配
    static constexpr bool NATIVE_B16 =
        (VL_FP32 < 16U) && IsSameType<T_in, half>::value && IsSameType<T_out, half>::value;
    using TCompute = typename SoftmaxV2CondType<NATIVE_B16, half, float>::type;
    // 计算dtype的每寄存器元素数：native half为VL_FP16（满寄存器打包），fp32为VL_FP32（与原路径一致）
    static constexpr uint32_t VL_CMP = static_cast<uint32_t>(GetVRegSize()) / sizeof(TCompute);

    __aicore__ inline void ProcessUB(int64_t ubA, int64_t aOffset);

    __aicore__ inline void FirstNormCompute(int64_t ubA, __ubuf__ T_in* xInAddr, __ubuf__ TCompute* xTmpLocalAddr);
    __aicore__ inline void SecondNormCompute(const LocalTensor<T_out>& dstTensor,
                                             const LocalTensor<TCompute>& srcTensor,
                                             const LocalTensor<TCompute>& reduceSumTempTensor, const int64_t aSize,
                                             const int64_t rSize, const int64_t stride);
    __aicore__ inline void SecondNormComputePost(const LocalTensor<T_out>& dstTensor,
                                                 const LocalTensor<TCompute>& srcTensor,
                                                 const LocalTensor<TCompute>& oriSrcTensor, const int64_t aSize,
                                                 const int64_t rSize, const int64_t stride);
    __aicore__ inline void BinaryFoldOnce(const LocalTensor<TCompute>& srcTensor,
                                          const LocalTensor<TCompute>& dstTensor, const int64_t aSize,
                                          const int64_t rSize, const uint32_t srcRowStride,
                                          const uint32_t dstRowStride, const int64_t foldPoint);

    __aicore__ inline void CopyInX(const LocalTensor<T_in>& xInUb, int64_t ubA, int64_t offset);
    __aicore__ inline void CopyOutY(const LocalTensor<T_out>& yOutUb, int64_t ubA, int64_t offset);
    __aicore__ inline void LoadTensorForDtypeTIn(__ubuf__ T_in* src, AscendC::Reg::RegTensor<float>& dst,
                                                 AscendC::Reg::MaskReg& preg, uint32_t offset);
    __aicore__ inline void LoadComputeTensor(AscendC::Reg::RegTensor<TCompute>& dst, __ubuf__ TCompute* src);
    __aicore__ inline void StoreTensorForDtypeTOut(__ubuf__ T_out* dst, AscendC::Reg::RegTensor<TCompute>& src,
                                                   AscendC::Reg::MaskReg& preg, uint32_t offset);

private:
    /* global memory address */
    GlobalTensor<T_in> xGm_;
    GlobalTensor<T_out> yGm_;

    /* ascendc variable */
    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, 1> xQueue_;
    TQue<QuePosition::VECOUT, 1> yQueue_;

    TBuf<> tmpLocalBuffer_;

    int64_t blockA_ = 0; // 获取分块操作中的单个块的大小
    const SoftmaxV2ARTilingData* tl_ = nullptr;
};

template <typename T_in, typename T_out>
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxV2ARTilingData* tilingData)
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
    pipe_->InitBuffer(this->tmpLocalBuffer_, ubBufferSize * sizeof(TCompute) + tl_->binaryTmpSize);
}

template <typename T_in, typename T_out>
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::Process()
{
    // ubLoop: 表示需要多少个子块来覆盖singleA大小的数据
    int64_t ubLoop = ops::CeilDiv(this->blockA_, tl_->ubFactor);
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
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::ProcessUB(int64_t ubA, int64_t aOffset)
{
    LocalTensor<T_in> xInUb = xQueue_.AllocTensor<T_in>();
    CopyInX(xInUb, ubA, aOffset);
    xQueue_.EnQue(xInUb);
    xInUb = xQueue_.DeQue<T_in>();

    LocalTensor<TCompute> tmpLocalTensor = tmpLocalBuffer_.AllocTensor<TCompute>();
    LocalTensor<TCompute> binaryTmpLocalTensor = tmpLocalTensor[tl_->ubFactor * tl_->rAligned];
    LocalTensor<TCompute> xTmpLocalTensor = tmpLocalTensor[0];

    __ubuf__ T_in* xInUbAddr = (__ubuf__ T_in*)xInUb.GetPhyAddr();
    __ubuf__ TCompute* xTmpLocalAddr = (__ubuf__ TCompute*)xTmpLocalTensor.GetPhyAddr();
    __ubuf__ TCompute* binaryTmpLocalAddr = (__ubuf__ TCompute*)binaryTmpLocalTensor.GetPhyAddr();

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
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::FirstNormCompute(int64_t ubA, __ubuf__ T_in* xInAddr,
                                                                   __ubuf__ TCompute* xTmpLocalAddr)
{
    int64_t rAligned = tl_->rAligned;
    int64_t ubActualR = tl_->r;
    uint16_t ubActualA = static_cast<uint16_t>(ubA);
    int64_t tailUbBlockSize = tl_->r - VL_CMP * (tl_->rLoopCount - 1);
    uint16_t rLoopCount = static_cast<uint16_t>(tl_->rLoopCount);
    uint16_t rLoopCountTmp = rLoopCount - 1;

    if constexpr (NATIVE_B16) {
        // b16原生路径：满寄存器打包装载（VL_FP16个half/块，块步长32B对齐）+UpdateMask<half>，
        // 直接half运算（max为纯比较无舍入），exp结果按half写回临时区，全程不做升精度。
        // rLoopCount由tiling按vlFp16_重算（每块元素数翻倍，循环次数减半）
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<half> vreg0;
            AscendC::Reg::RegTensor<half> vreg1;
            AscendC::Reg::RegTensor<half> vreg2;
            AscendC::Reg::RegTensor<half> vreg3;
            AscendC::Reg::RegTensor<half> vreg4;
            AscendC::Reg::RegTensor<half> vreg5;

            AscendC::Reg::MaskReg maskTail;
            AscendC::Reg::MaskReg maskSub;
            AscendC::Reg::MaskReg maskMax;
            AscendC::Reg::MaskReg maskAll;

            uint32_t sreg0 = tailUbBlockSize;
            uint32_t sreg1 = VL_CMP;
            maskTail = AscendC::Reg::UpdateMask<half>(sreg0);
            maskAll = AscendC::Reg::UpdateMask<half>(sreg1);
            // mask的count在行/块循环间恒定：外提一次构造，消除热循环内每块一次的PLT（UpdateMask）开销
            uint32_t sreg2 = static_cast<uint32_t>(ubActualR - tailUbBlockSize);
            uint32_t sreg3 = ubActualR;
            maskMax = AscendC::Reg::UpdateMask<half>(sreg2);
            maskSub = AscendC::Reg::UpdateMask<half>(sreg3);

            for (uint16_t k = 0; k < ubActualA; k++) {
                uint32_t tailAddrPtr = k * rAligned + VL_CMP * (rLoopCount - 1);
                AscendC::Reg::Duplicate(vreg0, static_cast<half>(-INFINITY), maskAll);
                AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_NORM>(vreg1, xInAddr + tailAddrPtr);
                AscendC::Reg::Max(vreg1, vreg0, vreg1, maskTail);
                AscendC::Reg::Move<half, AscendC::Reg::MaskMergeMode::MERGING>(vreg0, vreg1, maskTail);

                for (uint16_t i = 0; i < rLoopCountTmp; i++) {
                    uint32_t addrPtr = i * VL_CMP + k * rAligned;
                    AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_NORM>(vreg1, xInAddr + addrPtr);
                    AscendC::Reg::Max(vreg0, vreg0, vreg1, maskMax);
                }
                AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(vreg2, vreg0, maskAll);
                AscendC::Reg::Duplicate(vreg3, vreg2, maskAll);

                // 求sub和exp
                for (uint16_t i = 0; i < rLoopCount; i++) {
                    uint32_t addrPtr = i * VL_CMP + k * rAligned;
                    AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_NORM>(vreg1, xInAddr + addrPtr);
                    AscendC::Reg::Sub(vreg4, vreg1, vreg3, maskSub);
                    AscendC::Reg::Exp(vreg5, vreg4, maskSub);
                    AscendC::Reg::StoreAlign<half, AscendC::Reg::StoreDist::DIST_NORM>(
                        ((__ubuf__ half*)xTmpLocalAddr + addrPtr), vreg5, maskSub);
                }
            }
        }
    } else {
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<float> vreg0;
            AscendC::Reg::RegTensor<float> vreg1;
            AscendC::Reg::RegTensor<float> vreg2;
            AscendC::Reg::RegTensor<float> vreg3;
            AscendC::Reg::RegTensor<float> vreg4;
            AscendC::Reg::RegTensor<float> vreg5;

            AscendC::Reg::MaskReg maskTail;
            AscendC::Reg::MaskReg maskSub;
            AscendC::Reg::MaskReg maskMax;
            AscendC::Reg::MaskReg maskAll;

            uint32_t sreg0 = tailUbBlockSize;
            uint32_t sreg1 = VL_CMP;
            maskTail = AscendC::Reg::UpdateMask<uint32_t>(sreg0);
            maskAll = AscendC::Reg::UpdateMask<uint32_t>(sreg1);

            for (uint16_t k = 0; k < ubActualA; k++) {
                uint32_t tailAddrPtr = k * rAligned + VL_CMP * (rLoopCount - 1);
                AscendC::Reg::Duplicate(vreg0, static_cast<float>(-INFINITY), maskAll);
                LoadTensorForDtypeTIn(xInAddr, vreg1, maskTail, tailAddrPtr);
                AscendC::Reg::Max(vreg1, vreg0, vreg1, maskTail);
                AscendC::Reg::Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vreg0, vreg1, maskTail);

                uint32_t sreg2 = static_cast<uint32_t>(ubActualR - tailUbBlockSize);
                for (uint16_t i = 0; i < rLoopCountTmp; i++) {
                    maskMax = AscendC::Reg::UpdateMask<float>(sreg2);
                    uint32_t addrPtr = i * VL_CMP + k * rAligned;
                    LoadTensorForDtypeTIn(xInAddr, vreg1, maskMax, addrPtr);
                    AscendC::Reg::Max(vreg0, vreg0, vreg1, maskMax);
                }
                AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(vreg2, vreg0, maskAll);
                AscendC::Reg::Duplicate(vreg3, vreg2, maskAll);

                // 求sub和exp
                uint32_t sreg3 = ubActualR;
                for (uint16_t i = 0; i < rLoopCount; i++) {
                    maskSub = AscendC::Reg::UpdateMask<float>(sreg3);
                    uint32_t addrPtr = i * VL_CMP + k * rAligned;
                    LoadTensorForDtypeTIn(xInAddr, vreg1, maskSub, addrPtr);
                    AscendC::Reg::Sub(vreg4, vreg1, vreg3, maskSub);
                    AscendC::Reg::Exp(vreg5, vreg4, maskSub);
                    AscendC::Reg::StoreAlign(((__ubuf__ float*)xTmpLocalAddr + addrPtr), vreg5, maskSub);
                }
            }
        }
    }
}

template <typename T_in, typename T_out>
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::SecondNormComputePost(const LocalTensor<T_out>& dstTensor,
                                                                       const LocalTensor<TCompute>& srcTensor,
                                                                       const LocalTensor<TCompute>& oriSrcTensor,
                                                                       const int64_t aSize, const int64_t rSize,
                                                                       const int64_t stride)
{
    if (aSize <= 0) {
        return;
    }
    if (rSize <= 0) {
        return;
    }
    if (rSize > CONST_TWO * VL_CMP) {
        return;
    }

    uint16_t loopTimes = aSize;
    uint16_t rLoopCount = tl_->rLoopCount;
    uint16_t oriR = tl_->r;
    uint16_t oriRAligned = tl_->rAligned;

    if (rSize <= VL_CMP) {
        __ubuf__ T_out* dst = (__ubuf__ T_out*)dstTensor.GetPhyAddr();
        __ubuf__ TCompute* src = (__ubuf__ TCompute*)srcTensor.GetPhyAddr();
        __ubuf__ TCompute* oriSrc = (__ubuf__ TCompute*)oriSrcTensor.GetPhyAddr();

        __VEC_SCOPE__
        {
            uint32_t count = static_cast<uint32_t>(rSize);
            AscendC::Reg::RegTensor<TCompute> aReg, bReg, cReg, dReg;
            AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<TCompute>(count);
            AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<TCompute, AscendC::Reg::MaskPattern::ALL>();
            // 除法遍mask的count恒为r：外提一次构造，消除内层每块一次的PLT开销
            uint32_t sregOri = static_cast<uint32_t>(oriR);
            AscendC::Reg::MaskReg maskOri = AscendC::Reg::UpdateMask<TCompute>(sregOri);
            for (uint16_t i = 0; i < loopTimes; ++i) {
                LoadComputeTensor(aReg, (__ubuf__ TCompute*)src + i * static_cast<uint32_t>(stride));
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pMask);
                Duplicate(cReg, bReg, pFull);
                for (uint16_t j = 0; j < rLoopCount; ++j) {
                    uint32_t addrPtr = j * VL_CMP + i * oriRAligned;
                    LoadComputeTensor(dReg, ((__ubuf__ TCompute*)oriSrc + addrPtr));
                    Div(dReg, dReg, cReg, maskOri);
                    StoreTensorForDtypeTOut(dst, dReg, maskOri, addrPtr);
                }
            }
        }
    } else {
        __ubuf__ T_out* dst = (__ubuf__ T_out*)dstTensor.GetPhyAddr();
        __ubuf__ TCompute* src0 = (__ubuf__ TCompute*)srcTensor.GetPhyAddr();
        __ubuf__ TCompute* src1 = (__ubuf__ TCompute*)srcTensor.GetPhyAddr() + VL_CMP;
        __ubuf__ TCompute* oriSrc = (__ubuf__ TCompute*)oriSrcTensor.GetPhyAddr();

        __VEC_SCOPE__
        {
            uint32_t count = static_cast<uint32_t>(rSize - VL_CMP);
            AscendC::Reg::RegTensor<TCompute> aReg, bReg, cReg, dReg, eReg;
            AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<TCompute>(count);
            AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<TCompute, AscendC::Reg::MaskPattern::ALL>();
            // 除法遍mask的count恒为r：外提一次构造，消除内层每块一次的PLT开销
            uint32_t sregOri = static_cast<uint32_t>(oriR);
            AscendC::Reg::MaskReg maskOri = AscendC::Reg::UpdateMask<TCompute>(sregOri);
            for (uint16_t i = 0; i < loopTimes; ++i) {
                LoadComputeTensor(aReg, (__ubuf__ TCompute*)src0 + i * static_cast<uint32_t>(stride));
                LoadComputeTensor(bReg, (__ubuf__ TCompute*)src1 + i * static_cast<uint32_t>(stride));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                Add<TCompute, AscendC::Reg::MaskMergeMode::MERGING>(aReg, aReg, bReg, pMask);
#else
                Add<TCompute, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
                Move<TCompute, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
#endif
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                Duplicate(dReg, bReg, pFull);
                for (uint16_t j = 0; j < rLoopCount; ++j) {
                    uint32_t addrPtr = j * VL_CMP + i * oriRAligned;
                    LoadComputeTensor(eReg, ((__ubuf__ TCompute*)oriSrc + addrPtr));
                    Div(eReg, eReg, dReg, maskOri);
                    StoreTensorForDtypeTOut(dst, eReg, maskOri, addrPtr);
                }
            }
        }
    }
}

template <typename T_in, typename T_out>
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::BinaryFoldOnce(const LocalTensor<TCompute>& srcTensor,
                                                               const LocalTensor<TCompute>& dstTensor,
                                                               const int64_t aSize, const int64_t rSize,
                                                               const uint32_t srcRowStride,
                                                               const uint32_t dstRowStride, const int64_t foldPoint)
{
    int64_t ceilVLCount = ops::CeilDiv(static_cast<int64_t>(rSize * sizeof(TCompute)),
                                       static_cast<int64_t>(GetVRegSize()));
    int64_t floorVLCount = ops::FloorDiv(static_cast<int64_t>(rSize * sizeof(TCompute)),
                                         static_cast<int64_t>(GetVRegSize()));

    uint16_t outerLoopTimes = static_cast<uint16_t>(aSize);
    uint16_t tailFoldLoopTimes = static_cast<uint16_t>(ceilVLCount - floorVLCount);
    uint32_t tailFoldElemCount = static_cast<uint32_t>(rSize - floorVLCount * VL_CMP);
    uint16_t mainFoldLoopTimes = static_cast<uint16_t>(floorVLCount - foldPoint);
    uint16_t unFoldLoopTimes = static_cast<uint16_t>(foldPoint + foldPoint - ceilVLCount);
    uint32_t outerLoopStride = srcRowStride;
    uint32_t innerLoopStride = VL_CMP;

    int64_t foldSrcBOffset = foldPoint * VL_CMP;
    int64_t tailSrcAOffset = mainFoldLoopTimes * VL_CMP;
    int64_t tailSrcBOffset = floorVLCount * VL_CMP;
    int64_t unFoldSrcOffset = (mainFoldLoopTimes + tailFoldLoopTimes) * VL_CMP;

    __ubuf__ TCompute* dst = (__ubuf__ TCompute*)dstTensor.GetPhyAddr();
    __ubuf__ TCompute* foldSrcA = (__ubuf__ TCompute*)srcTensor.GetPhyAddr();
    __ubuf__ TCompute* foldSrcB = (__ubuf__ TCompute*)srcTensor.GetPhyAddr() + foldSrcBOffset;
    __ubuf__ TCompute* tailSrcA = (__ubuf__ TCompute*)srcTensor.GetPhyAddr() + tailSrcAOffset;
    __ubuf__ TCompute* tailSrcB = (__ubuf__ TCompute*)srcTensor.GetPhyAddr() + tailSrcBOffset;
    __ubuf__ TCompute* unFoldSrc = (__ubuf__ TCompute*)srcTensor.GetPhyAddr() + unFoldSrcOffset;

    __VEC_SCOPE__
    {
        AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<TCompute, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::UnalignRegForStore UReg;
        // 尾块mask的count恒定：外提一次构造，消除行循环内每行一次的PLT开销
        uint32_t tailCount = static_cast<uint32_t>(tailFoldElemCount);
        AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<TCompute>(tailCount);

        for (uint16_t i = 0; i < outerLoopTimes; ++i) {
            dst = (__ubuf__ TCompute*)dstTensor.GetPhyAddr() + i * dstRowStride;
            for (uint16_t j = 0; j < mainFoldLoopTimes; ++j) {
                AscendC::Reg::RegTensor<TCompute> aReg, bReg, cReg, dReg;
                LoadComputeTensor(aReg, (__ubuf__ TCompute*)foldSrcA + i * outerLoopStride + j * innerLoopStride);
                LoadComputeTensor(bReg, (__ubuf__ TCompute*)foldSrcB + i * outerLoopStride + j * innerLoopStride);
                Add<TCompute, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pFull);
                AscendC::Reg::StoreUnAlign((__ubuf__ TCompute*&)dst, dReg, UReg, 1);
            }
            for (uint16_t j = 0; j < tailFoldLoopTimes; ++j) {
                AscendC::Reg::RegTensor<TCompute> aReg, bReg, cReg;
                LoadComputeTensor(aReg, (__ubuf__ TCompute*)tailSrcA + i * outerLoopStride + j * innerLoopStride);
                LoadComputeTensor(bReg, (__ubuf__ TCompute*)tailSrcB + i * outerLoopStride + j * innerLoopStride);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                Add<TCompute, AscendC::Reg::MaskMergeMode::MERGING>(aReg, aReg, bReg, pMask);
#else
                Add<TCompute, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
                Move<TCompute, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
#endif
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                AscendC::Reg::StoreUnAlign((__ubuf__ TCompute*&)dst, bReg, UReg, 1);
            }
            for (uint16_t j = 0; j < unFoldLoopTimes; ++j) {
                AscendC::Reg::RegTensor<TCompute> aReg, bReg;
                LoadComputeTensor(aReg, (__ubuf__ TCompute*)unFoldSrc + i * outerLoopStride + j * innerLoopStride);
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                AscendC::Reg::StoreUnAlign((__ubuf__ TCompute*&)dst, bReg, UReg, 1);
            }
            AscendC::Reg::StoreUnAlignPost((__ubuf__ TCompute*&)dst, UReg, 0);
        }
    }
}

template <typename T_in, typename T_out>
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::SecondNormCompute(const LocalTensor<T_out>& dstTensor,
                                                                   const LocalTensor<TCompute>& srcTensor,
                                                                   const LocalTensor<TCompute>& reduceSumTempTensor,
                                                                   const int64_t aSize, const int64_t rSize,
                                                                   const int64_t stride)
{
    if (aSize <= 0) {
        return;
    }
    if (rSize <= 0) {
        return;
    }
    if (rSize <= CONST_TWO * VL_CMP) {
        SecondNormComputePost(dstTensor, srcTensor, srcTensor, aSize, rSize, stride);
        return;
    }

    // 首轮二分累加：exp结果折叠为foldPoint个部分和，写入临时区并确定其物理行距（按计算dtype对齐32B）
    int64_t ceilVLCount = ops::CeilDiv(static_cast<int64_t>(rSize * sizeof(TCompute)),
                                       static_cast<int64_t>(GetVRegSize()));
    int64_t foldPoint = FindNearestPower2(ceilVLCount);
    uint32_t tempRowStride = static_cast<uint32_t>(
        ops::Aligned(static_cast<int64_t>(foldPoint), static_cast<int64_t>(GetUbBlockSize() / sizeof(TCompute))));
    BinaryFoldOnce(srcTensor, reduceSumTempTensor, aSize, rSize, static_cast<uint32_t>(stride), tempRowStride,
                   foldPoint);

    // 小VL平台（如VL=32B）一轮折叠后部分和个数仍大于2*VL：在临时区内原地继续二分累加直至Post可收尾。
    // 原地安全：第j次迭代读第j及第j+foldPoint个VL对齐块（起始j*VL_CMP），写标量位置j，读写不重叠；
    // 每行StoreUnAlignPost落盘后才进入下一轮
    while (foldPoint > CONST_TWO * VL_CMP) {
        int64_t nextFoldPoint = FindNearestPower2(ops::CeilDiv(static_cast<int64_t>(foldPoint * sizeof(TCompute)),
                                                               static_cast<int64_t>(GetVRegSize())));
        BinaryFoldOnce(reduceSumTempTensor, reduceSumTempTensor, aSize, foldPoint, tempRowStride, tempRowStride,
                       nextFoldPoint);
        foldPoint = nextFoldPoint;
    }
    SecondNormComputePost(dstTensor, reduceSumTempTensor, srcTensor, aSize, foldPoint, tempRowStride);
}

template <typename T_in, typename T_out>
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::LoadTensorForDtypeTIn(__ubuf__ T_in* src,
                                                                      AscendC::Reg::RegTensor<float>& dst,
                                                                      AscendC::Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T_in, float>::value) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(dst, src + offset);
    } else {
        AscendC::Reg::RegTensor<T_in> xFp16;
        LoadAlign<T_in, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(xFp16, src + offset);
        Cast<float, T_in, castTraitFp16ToFp32>(dst, xFp16, preg);
    }
}

template <typename T_in, typename T_out>
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::LoadComputeTensor(AscendC::Reg::RegTensor<TCompute>& dst,
                                                                  __ubuf__ TCompute* src)
{
    // fp32为DIST_NORM满寄存器装载；b16原生路径同为DIST_NORM（满寄存器打包VL_FP16个half，
    // 块步长VL_CMP个元素即32B对齐，镜像ascend_quant 5162修复版的装载惯用法）
    LoadAlign<TCompute, AscendC::Reg::LoadDist::DIST_NORM>(dst, (__ubuf__ TCompute*)src);
}

template <typename T_in, typename T_out>
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::StoreTensorForDtypeTOut(__ubuf__ T_out* dst,
                                                                         AscendC::Reg::RegTensor<TCompute>& src,
                                                                         AscendC::Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (NATIVE_B16) {
        // b16原生路径：计算寄存器即half，直接满寄存器打包写出，无需cast
        StoreAlign<half, AscendC::Reg::StoreDist::DIST_NORM>((__ubuf__ half*)dst + offset, src, preg);
    } else if constexpr (IsSameType<T_out, float>::value) {
        StoreAlign<T_out, AscendC::Reg::StoreDist::DIST_NORM>(dst + offset, src, preg);
    } else {
        AscendC::Reg::RegTensor<T_out> xFp16;
        Cast<T_out, float, castTraitFp32ToFp16>(xFp16, src, preg);
        StoreAlign<T_out, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + offset, xFp16, preg);
    }
}

template <typename T_in, typename T_out>
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::CopyInX(const LocalTensor<T_in>& xInUb, int64_t ubA, int64_t offset)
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
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::CopyOutY(const LocalTensor<T_out>& yOutUb, int64_t ubA, int64_t offset)
{
    DataCopyExtParams copyOutParams;
    copyOutParams.blockCount = ubA;
    copyOutParams.blockLen = tl_->r * sizeof(T_out);
    copyOutParams.srcStride = (tl_->rAligned - tl_->r) * sizeof(T_out) / BLOCK_SIZE;
    copyOutParams.dstStride = 0;
    DataCopyPad(yGm_[offset], yOutUb, copyOutParams);
}

} // namespace SoftmaxV2Ops
#endif // SOFTMAX_V2_AR_FULL_LOAD_H
