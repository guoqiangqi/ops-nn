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
 * \brief SoftmaxV2 AR 全载模板：显式使用地址寄存器(AddrReg)管理 UB 地址偏移的版本
 *
 * 相比改动前（标量算偏移）的差异只在 VF(__VEC_SCOPE__) 内的地址计算：
 *   1. 循环内不再用标量表达式（如 i * VL_FP32 + k * rAligned）计算 __ubuf__ 指针偏移；
 *   2. 改为在循环体内用 CreateAddrReg<T>(index0, stride0, index1, stride1, ...)
 *      把 for 循环轴与步长绑定到 AddrReg，再调用 LoadAlign / StoreAlign / StoreUnAlign
 *      的 AddrReg 重载完成搬运；
 *   3. 搬运的 UB 地址与标量版本完全一致，语义不变，区别只是地址增量由硬件地址寄存器维护，
 *      省掉每次迭代的标量乘加指令（标量计算在 950 上会与 vector 抢发射）。
 *
 * 约束（与 Reg 搬运接口一致）：
 *   - AddrReg 偏移量 * sizeof(T) 必须满足对应 LoadDist/StoreDist 的对齐要求
 *     （DIST_NORM / DIST_UNPACK_B16 / DIST_PACK_B32 在 256B VL 下都是 32B）；
 *     本算子 rAligned 按 blockSize/dtypeSize 对齐，rLoop 步长是 VL_FP32*sizeof(float)，
 *     两种 dtype 下都满足 32B；
 *   - AddrReg 最多 4 层循环轴、单 VF 内最多 8 个，本文件每条 VF 最多用 3 个。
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
using AscendC::Reg::AddrReg;
using AscendC::Reg::CreateAddrReg;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::Move;
using AscendC::Reg::Reduce;
using AscendC::Reg::StoreAlign;

constexpr static uint32_t DOUBLE_BUFFER = 2;
constexpr static uint32_t BLOCK_SIZE = Ops::Base::GetUbBlockSize();

template <typename T_in, typename T_out>
class SoftmaxV2AR : public SoftmaxV2OpsBase {
public:
    __aicore__ inline SoftmaxV2AR(TPipe* pipe) { pipe_ = pipe; };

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

    __aicore__ inline void CopyInX(const LocalTensor<T_in>& xInUb, int64_t ubA, int64_t offset);
    __aicore__ inline void CopyOutY(const LocalTensor<T_out>& yOutUb, int64_t ubA, int64_t offset);
    __aicore__ inline void LoadTensorForDtypeTIn(__ubuf__ T_in* src, AscendC::Reg::RegTensor<float>& dst,
                                                 AscendC::Reg::MaskReg& preg, const AddrReg& srcOffset);
    __aicore__ inline void StoreTensorForDtypeTmp(__ubuf__ float* dst, AscendC::Reg::RegTensor<float>& src,
                                                  AscendC::Reg::MaskReg& preg, const AddrReg& dstOffset);
    __aicore__ inline void StoreTensorForDtypeTOut(__ubuf__ T_out* dst, AscendC::Reg::RegTensor<float>& src,
                                                   AscendC::Reg::MaskReg& preg, const AddrReg& dstOffset);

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
    pipe_->InitBuffer(this->tmpLocalBuffer_, ubBufferSize * sizeof(float) + tl_->binaryTmpSize);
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

    LocalTensor<float> tmpLocalTensor = tmpLocalBuffer_.AllocTensor<float>();
    LocalTensor<float> binaryTmpLocalTensor = tmpLocalTensor[tl_->ubFactor * tl_->rAligned];
    LocalTensor<float> xTmpLocalTensor = tmpLocalTensor[0];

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
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::FirstNormCompute(int64_t ubA, __ubuf__ T_in* xInAddr,
                                                                  __ubuf__ float* xTmpLocalAddr)
{
    // 所有 tl_ 成员在进 VF 前落到局部变量，避免 VF 内访问成员变量
    uint32_t rAligned = static_cast<uint32_t>(tl_->rAligned);
    uint32_t ubActualR = static_cast<uint32_t>(tl_->r);
    uint16_t ubActualA = static_cast<uint16_t>(ubA);
    uint16_t rLoopCount = static_cast<uint16_t>(tl_->rLoopCount);
    uint16_t rLoopCountTmp = rLoopCount - 1;
    uint32_t tailUbBlockSize = ubActualR - VL_FP32 * rLoopCountTmp;
    // 尾块基地址固定，行偏移交给 AddrReg
    __ubuf__ T_in* xTailAddr = xInAddr + VL_FP32 * static_cast<uint32_t>(rLoopCountTmp);

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<float> vreg0;
        AscendC::Reg::RegTensor<float> vreg1;
        AscendC::Reg::RegTensor<float> vreg2;
        AscendC::Reg::RegTensor<float> vreg3;
        AscendC::Reg::RegTensor<float> vreg4;
        AscendC::Reg::RegTensor<float> vreg5;
        AscendC::Reg::RegTensor<float> vregInf;

        AscendC::Reg::MaskReg maskTail;
        AscendC::Reg::MaskReg maskAll;

        uint32_t sreg0 = tailUbBlockSize;
        uint32_t sreg1 = VL_FP32;
        maskTail = AscendC::Reg::UpdateMask<uint32_t>(sreg0);
        maskAll = AscendC::Reg::UpdateMask<uint32_t>(sreg1);
        // -inf 常向量只生成一次，行内用它恢复累加器初值
        AscendC::Reg::Duplicate(vregInf, static_cast<float>(-INFINITY), maskAll);

        for (uint16_t k = 0; k < ubActualA; k++) {
            // 1 层循环轴：行 k，步长 rAligned（element）
            AddrReg inTailOffset = CreateAddrReg<T_in>(k, rAligned);
            AscendC::Reg::Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vreg0, vregInf, maskAll);
            LoadTensorForDtypeTIn(xTailAddr, vreg1, maskTail, inTailOffset);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            AscendC::Reg::Max<float, AscendC::Reg::MaskMergeMode::MERGING>(vreg0, vreg0, vreg1, maskTail);
#else
            AscendC::Reg::Max(vreg1, vreg0, vreg1, maskTail);
            AscendC::Reg::Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vreg0, vreg1, maskTail);
#endif

            // 该循环只覆盖整数个满 VL 块，mask 恒为全掩码
            for (uint16_t i = 0; i < rLoopCountTmp; i++) {
                // 2 层循环轴：i 为最内层（步长 VL_FP32），k 为外层（步长 rAligned）
                AddrReg inOffset = CreateAddrReg<T_in>(k, rAligned, i, VL_FP32);
                LoadTensorForDtypeTIn(xInAddr, vreg1, maskAll, inOffset);
                AscendC::Reg::Max(vreg0, vreg0, vreg1, maskAll);
            }
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(vreg2, vreg0, maskAll);
            AscendC::Reg::Duplicate(vreg3, vreg2, maskAll);

            // 求sub和exp：前 rLoopCount-1 块是满 VL 块（maskAll），最后一块用 maskTail
            for (uint16_t i = 0; i < rLoopCountTmp; i++) {
                // 搬入和搬出各用一个 AddrReg：地址相同，但 element 宽度分别是 T_in 和 float
                AddrReg inOffset = CreateAddrReg<T_in>(k, rAligned, i, VL_FP32);
                AddrReg tmpOffset = CreateAddrReg<float>(k, rAligned, i, VL_FP32);
                LoadTensorForDtypeTIn(xInAddr, vreg1, maskAll, inOffset);
                AscendC::Reg::Sub(vreg4, vreg1, vreg3, maskAll);
                AscendC::Reg::Exp(vreg5, vreg4, maskAll);
                StoreTensorForDtypeTmp(xTmpLocalAddr, vreg5, maskAll, tmpOffset);
            }
            {
                // 尾块：不在 i 循环里，只能"固定基址 + 1 层行级 AddrReg"
                __ubuf__ T_in* xInTail = xInAddr + VL_FP32 * static_cast<uint32_t>(rLoopCountTmp);
                __ubuf__ float* xTmpTail = xTmpLocalAddr + VL_FP32 * static_cast<uint32_t>(rLoopCountTmp);
                AddrReg inTailOffset = CreateAddrReg<T_in>(k, rAligned);
                AddrReg tmpTailOffset = CreateAddrReg<float>(k, rAligned);
                LoadTensorForDtypeTIn(xInTail, vreg1, maskTail, inTailOffset);
                AscendC::Reg::Sub(vreg4, vreg1, vreg3, maskTail);
                AscendC::Reg::Exp(vreg5, vreg4, maskTail);
                StoreTensorForDtypeTmp(xTmpTail, vreg5, maskTail, tmpTailOffset);
            }
        }
    }
}

template <typename T_in, typename T_out>
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::SecondNormComputePost(const LocalTensor<T_out>& dstTensor,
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
    uint32_t sumStride = static_cast<uint32_t>(stride);

    if (rSize <= VL_FP32) {
        __ubuf__ T_out* dst = (__ubuf__ T_out*)dstTensor.GetPhyAddr();
        __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
        __ubuf__ float* oriSrc = (__ubuf__ float*)oriSrcTensor.GetPhyAddr();

        __VEC_SCOPE__
        {
            uint32_t count = static_cast<uint32_t>(rSize);
            AscendC::Reg::RegTensor<float> aReg, bReg, cReg, dReg;
            AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
            AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
            AscendC::Reg::MaskReg maskOri;
            for (uint16_t i = 0; i < loopTimes; ++i) {
                // 归约结果在 sum 缓存里按行连续，1 层循环轴即可
                AddrReg sumOffset = CreateAddrReg<float>(i, sumStride);
                LoadAlign(aReg, src, sumOffset);
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pMask);
                Duplicate(cReg, bReg, pFull);
                uint32_t sreg0 = static_cast<uint32_t>(oriR);
                for (uint16_t j = 0; j < rLoopCount; ++j) {
                    maskOri = AscendC::Reg::UpdateMask<float>(sreg0);
                    // 2 层循环轴：i（行，步长 oriRAligned）、j（行内 VL 块，步长 VL_FP32）
                    // AddrReg 在创建时就按 T 定了 element 宽度（b8/b16/b32），
                    // 所以 float 搬入和 T_out 搬出必须用两个不同 T 的地址寄存器。
                    AddrReg dataOffset = CreateAddrReg<float>(i, oriRAligned, j, VL_FP32);
                    AddrReg outOffset = CreateAddrReg<T_out>(i, oriRAligned, j, VL_FP32);
                    LoadAlign(dReg, oriSrc, dataOffset);
                    Div(dReg, dReg, cReg, maskOri);
                    StoreTensorForDtypeTOut(dst, dReg, maskOri, outOffset);
                }
            }
        }
    } else {
        __ubuf__ T_out* dst = (__ubuf__ T_out*)dstTensor.GetPhyAddr();
        __ubuf__ float* src0 = (__ubuf__ float*)srcTensor.GetPhyAddr();
        __ubuf__ float* src1 = (__ubuf__ float*)srcTensor.GetPhyAddr() + VL_FP32;
        __ubuf__ float* oriSrc = (__ubuf__ float*)oriSrcTensor.GetPhyAddr();

        __VEC_SCOPE__
        {
            uint32_t count = static_cast<uint32_t>(rSize - VL_FP32);
            AscendC::Reg::RegTensor<float> aReg, bReg, cReg, dReg, eReg;
            AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
            AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
            AscendC::Reg::MaskReg maskOri;
            for (uint16_t i = 0; i < loopTimes; ++i) {
                AddrReg sumOffset = CreateAddrReg<float>(i, sumStride);
                LoadAlign(aReg, src0, sumOffset);
                LoadAlign(bReg, src1, sumOffset);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                Add<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, aReg, bReg, pMask);
#else
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
#endif
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                Duplicate(dReg, bReg, pFull);
                uint32_t sreg0 = static_cast<uint32_t>(oriR);
                for (uint16_t j = 0; j < rLoopCount; ++j) {
                    maskOri = AscendC::Reg::UpdateMask<float>(sreg0);
                    AddrReg dataOffset = CreateAddrReg<float>(i, oriRAligned, j, VL_FP32);
                    AddrReg outOffset = CreateAddrReg<T_out>(i, oriRAligned, j, VL_FP32);
                    LoadAlign(eReg, oriSrc, dataOffset);
                    Div(eReg, eReg, dReg, maskOri);
                    StoreTensorForDtypeTOut(dst, eReg, maskOri, outOffset);
                }
            }
        }
    }
}

template <typename T_in, typename T_out>
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::SecondNormCompute(const LocalTensor<T_out>& dstTensor,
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
        SecondNormComputePost(dstTensor, srcTensor, srcTensor, aSize, rSize, stride);
        return;
    }

    int64_t ceilVLCount = ops::CeilDiv(static_cast<int64_t>(rSize * sizeof(float)),
                                       static_cast<int64_t>(GetVRegSize()));
    int64_t floorVLCount = ops::FloorDiv(static_cast<int64_t>(rSize * sizeof(float)),
                                         static_cast<int64_t>(GetVRegSize()));
    int64_t foldPoint = FindNearestPower2(ceilVLCount);

    uint16_t outerLoopTimes = aSize;
    uint16_t tailFoldLoopTimes = ceilVLCount - floorVLCount;
    uint32_t tailFoldElemCount = static_cast<uint32_t>(rSize - floorVLCount * VL_FP32);
    uint16_t mainFoldLoopTimes = floorVLCount - foldPoint;
    uint16_t unFoldLoopTimes = foldPoint + foldPoint - ceilVLCount;
    uint32_t outerLoopStride = stride;
    uint32_t innerLoopStride = VL_FP32;
    uint32_t outerLoopDstStride = ops::Aligned(static_cast<int64_t>(foldPoint),
                                               static_cast<int64_t>(GetUbBlockSize() / sizeof(float)));

    int64_t foldSrcBOffset = foldPoint * VL_FP32;
    int64_t tailSrcAOffset = mainFoldLoopTimes * VL_FP32;
    int64_t tailSrcBOffset = floorVLCount * VL_FP32;
    int64_t unFoldSrcOffset = (mainFoldLoopTimes + tailFoldLoopTimes) * VL_FP32;

    __ubuf__ float* dstBase = (__ubuf__ float*)reduceSumTempTensor.GetPhyAddr();
    __ubuf__ float* foldSrcA = (__ubuf__ float*)srcTensor.GetPhyAddr();
    __ubuf__ float* foldSrcB = (__ubuf__ float*)srcTensor.GetPhyAddr() + foldSrcBOffset;
    __ubuf__ float* tailSrcA = (__ubuf__ float*)srcTensor.GetPhyAddr() + tailSrcAOffset;
    __ubuf__ float* tailSrcB = (__ubuf__ float*)srcTensor.GetPhyAddr() + tailSrcBOffset;
    __ubuf__ float* unFoldSrc = (__ubuf__ float*)srcTensor.GetPhyAddr() + unFoldSrcOffset;

    // 每行搬出 foldPoint 个元素，行尾 Post 再补 (outerLoopDstStride - foldPoint)，
    // 指针就自己落到下一行行首，省掉每行的行首地址计算
    int32_t rowJump = static_cast<int32_t>(outerLoopDstStride) - static_cast<int32_t>(foldPoint);

    __VEC_SCOPE__
    {
        AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::UnalignRegForStore UReg;
        // 指针跨行连续走，行首由行尾 StoreUnAlignPost 的 postUpdateStride 推进
        __ubuf__ float* dst = dstBase;

        for (uint16_t i = 0; i < outerLoopTimes; ++i) {
            for (uint16_t j = 0; j < mainFoldLoopTimes; ++j) {
                AscendC::Reg::RegTensor<float> aReg, bReg, cReg, dReg;
                // i（行，步长 outerLoopStride）、j（行内 VL 块，步长 VL_FP32）
                AddrReg srcOffset = CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
                LoadAlign(aReg, foldSrcA, srcOffset);
                LoadAlign(bReg, foldSrcB, srcOffset);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pFull);
                AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, dReg, UReg, 1);
            }
            for (uint16_t j = 0; j < tailFoldLoopTimes; ++j) {
                uint32_t count = static_cast<uint32_t>(tailFoldElemCount);
                AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
                AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
                AddrReg srcOffset = CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
                LoadAlign(aReg, tailSrcA, srcOffset);
                LoadAlign(bReg, tailSrcB, srcOffset);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                Add<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, aReg, bReg, pMask);
#else
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
#endif
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
            }
            for (uint16_t j = 0; j < unFoldLoopTimes; ++j) {
                AscendC::Reg::RegTensor<float> aReg, bReg;
                AddrReg srcOffset = CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
                LoadAlign(aReg, unFoldSrc, srcOffset);
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
            }
            AscendC::Reg::StoreUnAlignPost((__ubuf__ float*&)dst, UReg, rowJump);
        }
    }
    SecondNormComputePost(dstTensor, reduceSumTempTensor, srcTensor, aSize, foldPoint, outerLoopDstStride);
}

template <typename T_in, typename T_out>
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::LoadTensorForDtypeTIn(__ubuf__ T_in* src,
                                                                       AscendC::Reg::RegTensor<float>& dst,
                                                                       AscendC::Reg::MaskReg& preg,
                                                                       const AddrReg& srcOffset)
{
    if constexpr (IsSameType<T_in, float>::value) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(dst, src, srcOffset);
    } else {
        AscendC::Reg::RegTensor<T_in> xFp16;
        LoadAlign<T_in, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(xFp16, src, srcOffset);
        Cast<float, T_in, castTraitFp16ToFp32>(dst, xFp16, preg);
    }
}

template <typename T_in, typename T_out>
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::StoreTensorForDtypeTmp(__ubuf__ float* dst,
                                                                        AscendC::Reg::RegTensor<float>& src,
                                                                        AscendC::Reg::MaskReg& preg,
                                                                        const AddrReg& dstOffset)
{
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_NORM>(dst, src, dstOffset, preg);
}

template <typename T_in, typename T_out>
__aicore__ inline void SoftmaxV2AR<T_in, T_out>::StoreTensorForDtypeTOut(__ubuf__ T_out* dst,
                                                                         AscendC::Reg::RegTensor<float>& src,
                                                                         AscendC::Reg::MaskReg& preg,
                                                                         const AddrReg& dstOffset)
{
    if constexpr (IsSameType<T_out, float>::value) {
        StoreAlign<T_out, AscendC::Reg::StoreDist::DIST_NORM>(dst, src, dstOffset, preg);
    } else {
        AscendC::Reg::RegTensor<T_out> xFp16;
        Cast<T_out, float, castTraitFp32ToFp16>(xFp16, src, preg);
        StoreAlign<T_out, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst, xFp16, dstOffset, preg);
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
