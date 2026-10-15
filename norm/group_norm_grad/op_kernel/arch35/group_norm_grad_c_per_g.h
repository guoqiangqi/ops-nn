
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_c_per_g.h
 * \brief c_per_g 模板 kernel：NG全载、CperG分核（stage1~stage4四段计算）
 * 代码结构/命名参考 layer_norm_grad_v3 transpose_regbase（dgamma/dbeta）模板：
 * SplitCPerGBaseInit 负责总体解析，各stage独立Init/Compute；
 * buffer采用TBufPool（各stage共享basePool区域，reset后由新pool分配）。
 * stage1: reduce HW 得 ds/db（NC分核、HW全载，两个VF覆盖HW<=VL与HW>VL）
 * stage2: NC reduce 成 NG（sum1/sum2）+ dgamma中间量（主块折叠块+UpdataCache，LastReduceSum/NlastReduceSum）
 * stage3: 计算 dx（CperG切分数据块，ng变化才重载标量并计算C2/C3，多行整块搬出）
 * stage4: NC reduce 成 C（复用 group_norm_grad_ar_reduce_common，mode1/mode2）
 */
#ifndef GROUP_NORM_GRAD_C_PER_G_H
#define GROUP_NORM_GRAD_C_PER_G_H

#pragma once

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "group_norm_grad_base.h"
#include "group_norm_grad_common.h"
#include "group_norm_grad_ar_reduce_common.h"

namespace GroupNormGrad {
using namespace AscendC;

template <typename T, typename U>
class GroupNormGradSplitCPerG : public GroupNormGradBase {
public:
    __aicore__ inline GroupNormGradSplitCPerG() : GroupNormGradBase(){};
    __aicore__ inline ~GroupNormGradSplitCPerG(){};

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR dx,
                                GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace, const c_per_g_base& baseTd,
                                const c_per_g_stage1& stage1Td, const c_per_g_stage2& stage2Td,
                                const c_per_g_stage3& stage3Td, const ra_reduce_common& stage4Td, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    // 总体
    __aicore__ inline void SplitCPerGBaseInit(const c_per_g_base& baseTd);
    // stage1
    __aicore__ inline void SplitCPerGStage1Init(const c_per_g_stage1& stage1Td);
    __aicore__ inline void SplitCPerGStage1Compute();
    __aicore__ inline void Stage1Process();
    // stage2
    __aicore__ inline void SplitCPerGStage2Init(const c_per_g_stage2& stage2Td);
    __aicore__ inline void SplitCPerGStage2Compute();
    __aicore__ inline void SplitCPerGStage2ReduceInit();
    __aicore__ inline void SplitCPerGStage2Reduce();
    __aicore__ inline void Stage2Process();
    __aicore__ inline void CopyInBlockData(int64_t cOff, uint32_t curFactor, LocalTensor<float>& dsBlk,
                                           LocalTensor<float>& dbBlk, LocalTensor<U>& gammaBlk);
    __aicore__ inline void ComputeDgammaPartial(const LocalTensor<float>& dsBlk, const LocalTensor<float>& dbBlk,
                                                const LocalTensor<float>& outBlk, uint32_t curFactor);
    __aicore__ inline void CopyOutDgammaPartial(const LocalTensor<float>& outBlk, int64_t cOff, uint32_t curFactor);
    __aicore__ inline void MulBlockByGamma(LocalTensor<float>& block, const LocalTensor<U>& gammaBlk,
                                           uint32_t curFactor);
    // stage3
    __aicore__ inline void SplitCPerGStage3Init(const c_per_g_stage3& stage3Td);
    __aicore__ inline void SplitCPerGStage3Compute();
    __aicore__ inline void ComputeDxRows(const LocalTensor<T>& dxTensor, const LocalTensor<T>& dyTensor,
                                         const LocalTensor<T>& xTensor, const LocalTensor<float>& gammaF32,
                                         uint32_t rows, uint32_t hw, uint32_t pitch, float rstdScalar, float c2,
                                         float c3);
    __aicore__ inline void CopyInRowsT(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t rows,
                                       uint32_t cols, uint32_t dstPitch);
    __aicore__ inline void Stage3Process();
    __aicore__ inline void LoadNgScalars(int64_t ng, float& meanOut, float& rstdOut, float& c2Out, float& c3Out);
    // stage4
    __aicore__ inline void SplitCPerGStage4Init(const ra_reduce_common& stage4Td);
    __aicore__ inline void Stage4Process();
    // mix模仿件：stage1 HW>VL 的乘x+二分折叠AR reduce一体VF（先乘法再reduce与c_full_load一致）
    __aicore__ inline void VFDbetaDgammaBinaryFoldCommon(const LocalTensor<T>& x, const LocalTensor<T>& dy,
                                                         const LocalTensor<float>& dbeta,
                                                         const LocalTensor<float>& dgamma,
                                                         const LocalTensor<float>& binaryTmp,
                                                         const uint32_t outputOffset, const uint32_t curCNum,
                                                         const uint32_t hw, const uint32_t binaryQuotient,
                                                         const uint32_t binaryK, const uint32_t binaryLastNum);
    // lngv3 base 复制件
    __aicore__ inline static int64_t FindNearestPower2(const int64_t value);
    __aicore__ inline static void LastReduceSumSmallR(const LocalTensor<float>& dstTensor,
                                                      const LocalTensor<float>& srcTensor, const int64_t aSize,
                                                      const int64_t rSize, const int64_t stride);
    __aicore__ inline static void LastReduceSum(const LocalTensor<float>& dstTensor,
                                                const LocalTensor<float>& srcTensor,
                                                const LocalTensor<float>& reduceSumTempTensor, const int64_t aSize,
                                                const int64_t rSize, const int64_t stride);
    __aicore__ inline static void NlastReduceSum(const LocalTensor<float>& dstTensor,
                                                 const LocalTensor<float>& srcTensor,
                                                 const LocalTensor<float>& reduceSumTempTensor, const int64_t rSize,
                                                 const int64_t aSize, const int64_t stride);
    __aicore__ inline static void UpdateCache(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                              const int64_t cacheID, const int64_t stride, const int64_t count);
    __aicore__ inline static void VectorAdd(const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor,
                                            const LocalTensor<float>& src1Tensor, const int64_t mSize,
                                            const int64_t nSize, const int64_t stride);
    __aicore__ inline static void CastToFp32From(const LocalTensor<float>& dstTensor, const LocalTensor<U>& srcTensor,
                                                 const int64_t count);
    template <typename V>
    __aicore__ inline static void CopyIn(const LocalTensor<V>& dstTensor, const GlobalTensor<V>& srcTensor,
                                         const int64_t rowSize);
    template <typename V>
    __aicore__ inline static void CopyOut(const GlobalTensor<V>& dstTensor, const LocalTensor<V>& srcTensor,
                                          const int64_t rowSize);
    __aicore__ inline void WaitMte2ToV();
    __aicore__ inline void WaitVToMte3();

private:
    TPipe* pipe_ = nullptr;
    int32_t curBlockIdx_ = 0;
    const c_per_g_stage1* stage1Td_ = nullptr;
    const c_per_g_stage2* stage2Td_ = nullptr;
    const c_per_g_stage3* stage3Td_ = nullptr;
    const ra_reduce_common* stage4Td_ = nullptr;
    // base
    int64_t N = 0;
    int64_t C = 0;
    int64_t G = 0;
    int64_t CPerG = 0;
    int64_t HxW = 1;
    int64_t NG = 0;
    int64_t allEleNum = 0;
    uint32_t ubSize = 0;
    bool dxIsRequire = true;
    bool dgammaIsRequire = true;
    bool dbetaIsRequire = true;
    // stage1
    uint32_t stage1UsedCoreNum = 0;
    uint32_t stage1PerCore = 0;
    uint32_t stage1TailCore = 0; // 尾核处理NC数量
    uint32_t stage1Factor = 0;
    uint32_t stage1HwAlign = 0;
    uint32_t stage1BinaryQuotient = 0;
    uint32_t stage1BinaryK = 0;
    uint32_t stage1BinaryLastNum = 0;
    // stage2
    uint32_t stage2UsedCoreNum = 0;
    uint32_t stage2PerCore = 0;
    uint32_t stage2TailCore = 0; // 尾核处理CperG数量
    uint32_t stage2Factor = 0;
    uint32_t stage2NGAlign = 0;
    uint32_t stage2CacheBufferCount = 0;
    uint32_t stage2RowPitch = 0; // [NG][factor]块行pitch（元素，16对齐）
    // stage3
    uint32_t stage3UsedCoreNum = 0;
    uint32_t stage3PerCore = 0;
    uint32_t stage3TailCore = 0; // 尾核处理数据块数量
    uint32_t stage3Factor = 0;
    uint32_t stage3HwAlign = 0;
    // stage4
    GroupNormGradArReduceCommon<U> arReduce_;
    // GM
    GlobalTensor<T> dyInTensorGM;
    GlobalTensor<T> xInTensorGM;
    GlobalTensor<T> dxOutTensorGM;
    GlobalTensor<U> meanInTensorGM;
    GlobalTensor<U> rstdInTensorGM;
    GlobalTensor<U> gammaInTensorGM;
    GlobalTensor<U> dgammaOutTensorGM;
    GlobalTensor<U> dbetaOutTensorGM;
    GlobalTensor<float> dbWorkspaceGM;     // wsDb[NC]
    GlobalTensor<float> dsWorkspaceGM;     // wsDs[NC]
    GlobalTensor<float> dgammaWorkspaceGM; // wsDgamma[NC]
    GlobalTensor<float> sum1PartialGM;     // [used2][NGAlign]
    GlobalTensor<float> sum2PartialGM;     // [used2][NGAlign]
    GlobalTensor<float> sum1GM;            // [NGAlign]
    GlobalTensor<float> sum2GM;            // [NGAlign]
    // buffer pool：base持有整个UB区域，各stage共用一个pool（reset后重新分配新buffer）
    ArReduceBufPool baseBufPool;
    ArReduceBufPool stageBufPool;
    // stage1 buffer
    TQue<QuePosition::VECIN, 2> inQueueDy;
    TQue<QuePosition::VECIN, 2> inQueueX;
    TQue<QuePosition::VECOUT, 2> outQueueDs;
    TQue<QuePosition::VECOUT, 2> outQueueDb;
    TBuf<TPosition::VECCALC> binaryFoldBuf;
    // stage2 buffer
    TQue<QuePosition::VECIN, 3> inQueueDs;
    TQue<QuePosition::VECIN, 3> inQueueDb;
    TQue<QuePosition::VECIN, 2> inQueueGamma;
    TQue<QuePosition::VECOUT, 2> outQueueDgamma;
    TBuf<TPosition::VECCALC> meanBuf;
    TBuf<TPosition::VECCALC> rstdBuf;
    TBuf<TPosition::VECCALC> meanUBuf;
    TBuf<TPosition::VECCALC> rstdUBuf;
    TBuf<TPosition::VECCALC> sum1CacheBuf;
    TBuf<TPosition::VECCALC> sum2CacheBuf;
    TBuf<TPosition::VECCALC> sumRoundBuf;
    TBuf<TPosition::VECCALC> reduceSumTmpBuf;
    // stage2 reduce buffer
    TQue<QuePosition::VECIN, 1> inQueueSum;
    TBuf<TPosition::VECCALC> sumOutBuf;
    TBuf<TPosition::VECCALC> sumTmpBuf;
    // stage3 buffer
    TQue<QuePosition::VECIN, 2> inQueueDy3;
    TQue<QuePosition::VECIN, 2> inQueueX3;
    TQue<QuePosition::VECOUT, 2> outQueueDx;
    TQue<QuePosition::VECIN, 1> inQueueGamma3;
    TBuf<TPosition::VECCALC> gammaF32Buf;
    // stage4 buffer（与stage1-3同模式：主类成员 + stageBufPool分配）
    TQue<QuePosition::VECIN, 2> inQueueChannel4;
    TQue<QuePosition::VECOUT, 2> calQueReduce4;
    TBuf<TPosition::VECCALC> outTbufChannel4;
    TBuf<TPosition::VECCALC> tempBuf4;
    TQue<QuePosition::VECIN, 3> inQueueChannel4M2;
    TQue<QuePosition::VECOUT, 2> outQueReduce4M2;
    TBuf<TPosition::VECCALC> allCacheBuf4M2;

    constexpr static int64_t ONE_BUFFER = 1;
    constexpr static int64_t DOUBLE_BUFFER = 2;
    constexpr static int64_t TRIPLE_BUFFER = 3;
    constexpr static uint32_t ROW_PITCH_ALIGN = 16; // stage2行pitch对齐粒度（元素）
    constexpr static int64_t CONST_ZERO = 0;
    constexpr static int64_t CONST_ONE = 1;
    constexpr static int64_t CONST_TWO = 2;
    constexpr static int64_t CONST_FOUR = 4;
    constexpr static int64_t CONST_SIXTY_THREE = 63;
};

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::WaitMte2ToV()
{
    TEventID eventIDMTE2ToV = GetTPipePtr()->FetchEventID(HardEvent::MTE2_V);
    SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
    WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::WaitVToMte3()
{
    TEventID eventIDVToMTE3 = GetTPipePtr()->FetchEventID(HardEvent::V_MTE3);
    SetFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
}

// ============================ lngv3 base 复制件 ============================
template <typename T, typename U>
__aicore__ inline int64_t GroupNormGradSplitCPerG<T, U>::FindNearestPower2(const int64_t value)
{
    if (value <= CONST_ONE) {
        return CONST_ZERO;
    } else if (value <= CONST_TWO) {
        return CONST_ONE;
    } else if (value <= CONST_FOUR) {
        return CONST_TWO;
    } else {
        const int64_t num = value - CONST_ONE;
        const int64_t pow = CONST_SIXTY_THREE - ScalarCountLeadingZero(num);
        return (CONST_ONE << pow);
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::LastReduceSumSmallR(const LocalTensor<float>& dstTensor,
                                                                          const LocalTensor<float>& srcTensor,
                                                                          const int64_t aSize, const int64_t rSize,
                                                                          const int64_t stride)
{
    // LastReduceSumSmallR（提取自LayerNormGradV3Base）
    if (aSize <= 0 || rSize <= 0 || rSize > CONST_TWO * VecLen_) {
        return;
    }
    uint16_t loopTimes = static_cast<uint16_t>(aSize);
    if (rSize <= VecLen_) {
        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
            uint32_t count = static_cast<uint32_t>(rSize);
            RegTensor<float> aReg, bReg;
            MaskReg pMask = UpdateMask<float>(count);
            UnalignRegForStore UReg;
            for (uint16_t i = 0; i < loopTimes; ++i) {
                LoadAlign(aReg, (__ubuf__ float*)src + i * stride);
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pMask);
                StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
            }
            StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
        }
    } else {
        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ float* src0 = (__ubuf__ float*)srcTensor.GetPhyAddr();
            __ubuf__ float* src1 = (__ubuf__ float*)srcTensor.GetPhyAddr() + VecLen_;
            uint32_t count = static_cast<uint32_t>(rSize - VecLen_);
            RegTensor<float> aReg, bReg, cReg;
            UnalignRegForStore UReg;
            MaskReg pMask = UpdateMask<float>(count);
            MaskReg pFull = CreateMask<float, MaskPattern::ALL>();
            for (uint16_t i = 0; i < loopTimes; ++i) {
                LoadAlign(aReg, (__ubuf__ float*)src0 + i * stride);
                LoadAlign(bReg, (__ubuf__ float*)src1 + i * stride);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
            }
            StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
        }
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::LastReduceSum(const LocalTensor<float>& dstTensor,
                                                                    const LocalTensor<float>& srcTensor,
                                                                    const LocalTensor<float>& reduceSumTempTensor,
                                                                    const int64_t aSize, const int64_t rSize,
                                                                    const int64_t stride)
{
    // LastReduceSum（提取自LayerNormGradV3Base）：dst[aSize] = 每行rSize连续元素求和，行距stride
    if (aSize <= 0 || rSize <= 0) {
        return;
    }
    if (rSize <= CONST_TWO * VecLen_) {
        LastReduceSumSmallR(dstTensor, srcTensor, aSize, rSize, stride);
        return;
    }
    int64_t ceilVLCount = CeilDiv(rSize, static_cast<int64_t>(VecLen_));
    int64_t floorVLCount = rSize / VecLen_;
    int64_t foldPoint = FindNearestPower2(ceilVLCount);

    uint16_t outerLoopTimes = static_cast<uint16_t>(aSize);
    uint16_t tailFoldLoopTimes = static_cast<uint16_t>(ceilVLCount - floorVLCount);
    uint32_t tailFoldElemCount = static_cast<uint32_t>(rSize - floorVLCount * VecLen_);
    uint16_t mainFoldLoopTimes = static_cast<uint16_t>(floorVLCount - foldPoint);
    uint16_t unFoldLoopTimes = static_cast<uint16_t>(foldPoint + foldPoint - ceilVLCount);
    uint32_t outerLoopStride = static_cast<uint32_t>(stride);
    uint32_t innerLoopStride = VecLen_;
    uint32_t outerLoopDstStride = Aligned(static_cast<int64_t>(foldPoint),
                                          static_cast<int64_t>(BLOCK_BYTES / sizeof(float)));

    int64_t foldSrcBOffset = foldPoint * VecLen_;
    int64_t tailSrcAOffset = mainFoldLoopTimes * VecLen_;
    int64_t tailSrcBOffset = floorVLCount * VecLen_;
    int64_t unFoldSrcOffset = (mainFoldLoopTimes + tailFoldLoopTimes) * VecLen_;

    __VEC_SCOPE__
    {
        __ubuf__ float* dst = (__ubuf__ float*)reduceSumTempTensor.GetPhyAddr();
        __ubuf__ float* foldSrcA = (__ubuf__ float*)srcTensor.GetPhyAddr();
        __ubuf__ float* foldSrcB = (__ubuf__ float*)srcTensor.GetPhyAddr() + foldSrcBOffset;
        __ubuf__ float* tailSrcA = (__ubuf__ float*)srcTensor.GetPhyAddr() + tailSrcAOffset;
        __ubuf__ float* tailSrcB = (__ubuf__ float*)srcTensor.GetPhyAddr() + tailSrcBOffset;
        __ubuf__ float* unFoldSrc = (__ubuf__ float*)srcTensor.GetPhyAddr() + unFoldSrcOffset;
        MaskReg pFull = CreateMask<float, MaskPattern::ALL>();
        UnalignRegForStore UReg;

        for (uint16_t i = 0; i < outerLoopTimes; ++i) {
            dst = (__ubuf__ float*)reduceSumTempTensor.GetPhyAddr() + i * outerLoopDstStride;
            for (uint16_t j = 0; j < mainFoldLoopTimes; ++j) {
                RegTensor<float> aReg, bReg, cReg, dReg;
                LoadAlign(aReg, (__ubuf__ float*)foldSrcA + i * outerLoopStride + j * innerLoopStride);
                LoadAlign(bReg, (__ubuf__ float*)foldSrcB + i * outerLoopStride + j * innerLoopStride);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pFull);
                StoreUnAlign((__ubuf__ float*&)dst, dReg, UReg, 1);
            }
            for (uint16_t j = 0; j < tailFoldLoopTimes; ++j) {
                uint32_t count = tailFoldElemCount;
                RegTensor<float> aReg, bReg, cReg;
                MaskReg pMask = UpdateMask<float>(count);
                LoadAlign(aReg, (__ubuf__ float*)tailSrcA + i * outerLoopStride + j * innerLoopStride);
                LoadAlign(bReg, (__ubuf__ float*)tailSrcB + i * outerLoopStride + j * innerLoopStride);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
            }
            for (uint16_t j = 0; j < unFoldLoopTimes; ++j) {
                RegTensor<float> aReg, bReg;
                LoadAlign(aReg, (__ubuf__ float*)unFoldSrc + i * outerLoopStride + j * innerLoopStride);
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
            }
            StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
        }
    }
    LastReduceSumSmallR(dstTensor, reduceSumTempTensor, aSize, foldPoint, outerLoopDstStride);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::NlastReduceSum(const LocalTensor<float>& dstTensor,
                                                                     const LocalTensor<float>& srcTensor,
                                                                     const LocalTensor<float>& reduceSumTempTensor,
                                                                     const int64_t rSize, const int64_t aSize,
                                                                     const int64_t stride)
{
    // NlastReduceSum（提取自LayerNormGradV3Base）：RA reduce前n轴 dst[aSize]
    uint32_t srcShape[2] = {static_cast<uint32_t>(rSize), static_cast<uint32_t>(stride)};
    bool srcInnerPad = false;
    AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(dstTensor, srcTensor, srcShape, srcInnerPad);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::UpdateCache(const LocalTensor<float>& dstTensor,
                                                                  const LocalTensor<float>& srcTensor,
                                                                  const int64_t cacheID, const int64_t stride,
                                                                  const int64_t count)
{
    // UpdateCache（提取自LayerNormGradV3Base）：cache[cacheID] = src + sum_{j<cacheID} cache[j]
    uint16_t outerLoopTimes = CeilDiv(static_cast<int64_t>(count * sizeof(float)), static_cast<int64_t>(GetVRegSize()));
    uint16_t innerLoopTimes = static_cast<uint16_t>(cacheID);
    uint32_t outerLoopStride = VecLen_;
    uint32_t innerLoopStride = static_cast<uint32_t>(stride);
    if (innerLoopTimes == 1) {
        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ float* cah = (__ubuf__ float*)dstTensor.GetPhyAddr() + cacheID * stride;
            __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
            uint32_t sreg = static_cast<uint32_t>(count);
            RegTensor<float> aReg, bReg;
            MaskReg pMask;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                pMask = UpdateMask<float>(sreg);
                LoadAlign(aReg, (__ubuf__ float*)src + i * outerLoopStride);
                LoadAlign(bReg, (__ubuf__ float*)dst + i * outerLoopStride + 0 * innerLoopStride);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                StoreAlign((__ubuf__ float*)cah + i * outerLoopStride, aReg, pMask);
            }
        }
    } else if (innerLoopTimes == CONST_TWO) {
        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ float* cah = (__ubuf__ float*)dstTensor.GetPhyAddr() + cacheID * stride;
            __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
            uint32_t sreg = static_cast<uint32_t>(count);
            RegTensor<float> aReg, bReg;
            MaskReg pMask;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                pMask = UpdateMask<float>(sreg);
                LoadAlign(aReg, (__ubuf__ float*)src + i * outerLoopStride);
                LoadAlign(bReg, (__ubuf__ float*)dst + i * outerLoopStride + 0 * innerLoopStride);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                LoadAlign(bReg, (__ubuf__ float*)dst + i * outerLoopStride + 1 * innerLoopStride);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                StoreAlign((__ubuf__ float*)cah + i * outerLoopStride, aReg, pMask);
            }
        }
    } else {
        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ float* cah = (__ubuf__ float*)dstTensor.GetPhyAddr() + cacheID * stride;
            __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
            uint32_t sreg = static_cast<uint32_t>(count);
            RegTensor<float> aReg, bReg;
            MaskReg pMask;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                pMask = UpdateMask<float>(sreg);
                LoadAlign(aReg, (__ubuf__ float*)src + i * outerLoopStride);
                for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                    LoadAlign(bReg, (__ubuf__ float*)dst + i * outerLoopStride + j * innerLoopStride);
                    Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                }
                StoreAlign((__ubuf__ float*)cah + i * outerLoopStride, aReg, pMask);
            }
        }
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::VectorAdd(const LocalTensor<float>& dstTensor,
                                                                const LocalTensor<float>& src0Tensor,
                                                                const LocalTensor<float>& src1Tensor,
                                                                const int64_t mSize, const int64_t nSize,
                                                                const int64_t stride)
{
    // VectorAdd（提取自LayerNormGradV3Base）：dst[j][i] = src0[j][i] + src1[j][i]，j为mSize行，行距stride
    if (mSize <= 0 || nSize <= 0) {
        return;
    }
    uint16_t outerLoopTimes = CeilDiv(static_cast<int64_t>(nSize * sizeof(float)), static_cast<int64_t>(GetVRegSize()));
    uint16_t innerLoopTimes = static_cast<uint16_t>(mSize);
    uint32_t outerLoopStride = VecLen_;
    uint32_t innerLoopStride = static_cast<uint32_t>(stride);
    __VEC_SCOPE__
    {
        __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
        __ubuf__ float* src0 = (__ubuf__ float*)src0Tensor.GetPhyAddr();
        __ubuf__ float* src1 = (__ubuf__ float*)src1Tensor.GetPhyAddr();
        uint32_t count = static_cast<uint32_t>(nSize);
        RegTensor<float> aReg, bReg, cReg;
        MaskReg pMask;
        for (uint16_t i = 0; i < outerLoopTimes; ++i) {
            pMask = UpdateMask<float>(count);
            for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                LoadAlign(aReg, (__ubuf__ float*)src0 + i * outerLoopStride + j * innerLoopStride);
                LoadAlign(bReg, (__ubuf__ float*)src1 + i * outerLoopStride + j * innerLoopStride);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
                StoreAlign((__ubuf__ float*)dst + i * outerLoopStride + j * innerLoopStride, aReg, pMask);
            }
        }
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::CastToFp32From(const LocalTensor<float>& dstTensor,
                                                                     const LocalTensor<U>& srcTensor,
                                                                     const int64_t count)
{
    // CastToFp32From（提取自LayerNormGradV3Base单行版本，b16 unpack cast到fp32）
    if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
        __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
        __ubuf__ U* src = (__ubuf__ U*)srcTensor.GetPhyAddr();
        uint16_t innerLoopTimes = CeilDiv(static_cast<int64_t>(count * sizeof(float)),
                                          static_cast<int64_t>(GetVRegSize()));
        __VEC_SCOPE__
        {
            RegTensor<float> fp32Reg;
            RegTensor<U> b16Reg;
            MaskReg pMask;
            uint32_t sreg = static_cast<uint32_t>(count);
            for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                pMask = UpdateMask<float>(sreg);
                LoadAlign<U, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(b16Reg, (__ubuf__ U*)src + j * VecLen_);
                Cast<float, U, castTraitB162B32>(fp32Reg, b16Reg, pMask);
                StoreAlign((__ubuf__ float*)dst + j * VecLen_, fp32Reg, pMask);
            }
        }
    }
}

template <typename T, typename U>
template <typename V>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::CopyIn(const LocalTensor<V>& dstTensor,
                                                             const GlobalTensor<V>& srcTensor, const int64_t rowSize)
{
    // CopyIn（提取自LayerNormGradV3Base）：1D连续搬入
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(rowSize * sizeof(V));
    DataCopyPadExtParams<V> padParams;
    padParams.isPad = false;
    DataCopyPad(dstTensor, srcTensor, params, padParams);
}

template <typename T, typename U>
template <typename V>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::CopyOut(const GlobalTensor<V>& dstTensor,
                                                              const LocalTensor<V>& srcTensor, const int64_t rowSize)
{
    // CopyOut（提取自LayerNormGradV3Base）：1D连续搬出
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(rowSize * sizeof(V));
    DataCopyPad(dstTensor, srcTensor, params);
}

// 行式搬入：GM连续rows行（每行cols个T）到UB，目标行pitch为dstPitch（元素，行首32B对齐）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::CopyInRowsT(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                                                  uint32_t rows, uint32_t cols, uint32_t dstPitch)
{
    DataCopyExtParams params;
    params.blockCount = rows;
    params.blockLen = cols * sizeof(T);
    params.srcStride = 0; // GM源行连续
    uint32_t blockLenAlign = (params.blockLen + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES;
    params.dstStride = (dstPitch * sizeof(T) - blockLenAlign) / BLOCK_BYTES;
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = false;
    DataCopyPad(dst, src, params, padParams);
}

// v2样式：按行计算dx（行首32B对齐，LoadOneTensorForDtypeT+broadcast gamma）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::ComputeDxRows(const LocalTensor<T>& dxTensor,
                                                                    const LocalTensor<T>& dyTensor,
                                                                    const LocalTensor<T>& xTensor,
                                                                    const LocalTensor<float>& gammaF32, uint32_t rows,
                                                                    uint32_t hw, uint32_t pitch, float rstdScalar,
                                                                    float c2, float c3)
{
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTensor.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTensor.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTensor.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((hw + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> gammaReg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t r = 0; r < static_cast<uint16_t>(rows); r++) {
            __ubuf__ T* rowDy = ubDy + r * pitch;
            __ubuf__ T* rowX = ubX + r * pitch;
            __ubuf__ T* rowDx = ubDx + r * pitch;
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, ubGamma + r);
            Muls(gammaReg, gammaReg, rstdScalar, pregAll);
            uint32_t sreg = hw;
            for (uint16_t i = 0; i < chunkCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                LoadOneTensorForDtypeT<T>(rowDy, vregDy, preg, i * VecLen_);
                LoadOneTensorForDtypeT<T>(rowX, vregX, preg, i * VecLen_);
                Muls(vregX, vregX, c2, preg);
                MulAddDst(vregX, vregDy, gammaReg, preg); // vregX = vregDy*gammaReg + vregX
                Adds(vregX, vregX, c3, preg);
                StoreOneTensorForDtypeT<T>(rowDx, vregX, preg, i * VecLen_);
            }
        }
    }
}

// ============================ 总体 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGBaseInit(const c_per_g_base& baseTd)
{
    N = baseTd.N;
    C = baseTd.C;
    G = baseTd.G;
    CPerG = baseTd.C_per_g;
    HxW = baseTd.HW;
    ubSize = static_cast<uint32_t>(baseTd.ub_size);
    dxIsRequire = (baseTd.dx_is_require != 0);
    dgammaIsRequire = (baseTd.dgamma_is_require != 0);
    dbetaIsRequire = (baseTd.dbeta_is_require != 0);
    NG = N * G;
    allEleNum = N * C * HxW;
    // base pool持有整个UB区域，供各stage pool共享
    pipe_->InitBufPool(baseBufPool, ubSize);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::Init(
    GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR dx, GM_ADDR dgamma, GM_ADDR dbeta,
    GM_ADDR workspace, const c_per_g_base& baseTd, const c_per_g_stage1& stage1Td, const c_per_g_stage2& stage2Td,
    const c_per_g_stage3& stage3Td, const ra_reduce_common& stage4Td, TPipe* pipeIn)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    pipe_ = pipeIn;
    curBlockIdx_ = GetBlockIdx();
    stage1Td_ = &stage1Td;
    stage2Td_ = &stage2Td;
    stage3Td_ = &stage3Td;
    stage4Td_ = &stage4Td;
    SplitCPerGBaseInit(baseTd);

    dyInTensorGM.SetGlobalBuffer((__gm__ T*)dy, allEleNum);
    xInTensorGM.SetGlobalBuffer((__gm__ T*)x, allEleNum);
    dxOutTensorGM.SetGlobalBuffer((__gm__ T*)dx, allEleNum);
    meanInTensorGM.SetGlobalBuffer((__gm__ U*)mean, NG);
    rstdInTensorGM.SetGlobalBuffer((__gm__ U*)rstd, NG);
    gammaInTensorGM.SetGlobalBuffer((__gm__ U*)gamma, C);
    dgammaOutTensorGM.SetGlobalBuffer((__gm__ U*)dgamma, C);
    dbetaOutTensorGM.SetGlobalBuffer((__gm__ U*)dbeta, C);
    // workspace布局（float元素）：
    // wsDs[NC] | wsDb[NC] | wsDgamma[NC] | sum1Partial[used2*NGAlign] | sum2Partial[used2*NGAlign]
    // | sum1[NGAlign] | sum2[NGAlign]
    // 派发守卫所需的各stage核数在Init即解析（Process先于各stage Init执行）
    stage1UsedCoreNum = stage1Td.stage1_used_core_num;
    stage2UsedCoreNum = stage2Td.stage2_used_core_num;
    stage2NGAlign = stage2Td.stage2_NG_align;
    stage3UsedCoreNum = stage3Td.stage3_used_core_num;
    __gm__ float* wsBase = (__gm__ float*)workspace;
    int64_t nc = N * C;
    int64_t used2Ng = static_cast<int64_t>(stage2UsedCoreNum) * stage2NGAlign;
    dsWorkspaceGM.SetGlobalBuffer(wsBase, nc);
    dbWorkspaceGM.SetGlobalBuffer(wsBase + nc, nc);
    dgammaWorkspaceGM.SetGlobalBuffer(wsBase + 2 * nc, nc);
    sum1PartialGM.SetGlobalBuffer(wsBase + 3 * nc, used2Ng);
    sum2PartialGM.SetGlobalBuffer(wsBase + 3 * nc + used2Ng, used2Ng);
    sum1GM.SetGlobalBuffer(wsBase + 3 * nc + 2 * used2Ng, stage2NGAlign);
    sum2GM.SetGlobalBuffer(wsBase + 3 * nc + 2 * used2Ng + stage2NGAlign, stage2NGAlign);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::Process()
{
    Stage1Process();
    Stage2Process();
    Stage3Process();
    Stage4Process();
}

// ============================ stage1: reduce HW 得 ds/db ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage1Init(const c_per_g_stage1& stage1Td)
{
    stage1UsedCoreNum = stage1Td.stage1_used_core_num;
    stage1PerCore = stage1Td.stage1_per_core;
    stage1TailCore = stage1Td.stage1_tail_core;
    stage1Factor = stage1Td.stage1_factor;
    stage1HwAlign = stage1Td.stage1_HW_align;
    stage1BinaryQuotient = stage1Td.stage1_binary_add_quotient;
    stage1BinaryK = stage1Td.stage1_binary_add_k;
    stage1BinaryLastNum = stage1Td.stage1_binary_add_last_num;

    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    uint32_t capElemAllocSpace = CeilAlign(stage1Factor * static_cast<uint32_t>(HxW),
                                           static_cast<uint32_t>(BLOCK_BYTES / sizeof(T))) *
                                 sizeof(T);
    stageBufPool.InitBuffer(inQueueDy, DOUBLE_BUFFER, capElemAllocSpace);
    stageBufPool.InitBuffer(inQueueX, DOUBLE_BUFFER, capElemAllocSpace);
    stageBufPool.InitBuffer(outQueueDs, DOUBLE_BUFFER, stage1Factor * sizeof(float));
    stageBufPool.InitBuffer(outQueueDb, DOUBLE_BUFFER, stage1Factor * sizeof(float));
    // HW>VLen时二分折叠临时空间：2 x CeilAlign(HW/4, fp32块对齐)
    uint32_t binaryTmpBytes = 2 *
                              CeilAlign(static_cast<uint32_t>(HxW) / 4,
                                        static_cast<uint32_t>(BLOCK_BYTES / sizeof(float))) *
                              sizeof(float);
    stageBufPool.InitBuffer(binaryFoldBuf, binaryTmpBytes);
}

// mix模仿件：乘x+二分折叠AR reduce一体（先乘法物化再折叠reduce，与c_full_load一致）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::VFDbetaDgammaBinaryFoldCommon(
    const LocalTensor<T>& x, const LocalTensor<T>& dy, const LocalTensor<float>& dbeta,
    const LocalTensor<float>& dgamma, const LocalTensor<float>& binaryTmp, const uint32_t outputOffset,
    const uint32_t curCNum, const uint32_t hw, const uint32_t binaryQuotient, const uint32_t binaryK,
    const uint32_t binaryLastNum)
{
    __ubuf__ T* ubX = (__ubuf__ T*)x.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dy.GetPhyAddr();
    __ubuf__ float* ubDbeta = (__ubuf__ float*)dbeta.GetPhyAddr();
    __ubuf__ float* ubDgamma = (__ubuf__ float*)dgamma.GetPhyAddr();
    uint32_t binaryQuotientOffset = binaryQuotient;
    uint32_t binaryAddRemainder = hw - binaryQuotient;
    uint16_t remainderLoop = CeilDiv(binaryAddRemainder, VecLen_);
    uint16_t remainderGeneral = remainderLoop == 0 ? 0 : remainderLoop - 1;
    uint16_t quotientLoop = CeilDiv(binaryQuotient, VecLen_);
    uint16_t binaryAddKLoop = binaryK;
    uint16_t binaryAddLoop = ((binaryQuotient / VecLen_) / VecLen_);
    uint32_t binaryAddLastNumLocal = binaryLastNum;
    uint32_t HxWSpaceOffset = hw / 4;
    HxWSpaceOffset = CeilAlign(HxWSpaceOffset, static_cast<uint32_t>(BLOCK_BYTES / sizeof(float)));
    LocalTensor<float> binaryDbetaTensor = binaryTmp;
    LocalTensor<float> binaryDgammaTensor = binaryTmp[HxWSpaceOffset];
    __ubuf__ T* ubXR = (__ubuf__ T*)ubX + binaryQuotientOffset;
    __ubuf__ T* ubDyR = (__ubuf__ T*)ubDy + binaryQuotientOffset;
    __ubuf__ float* ubBinaryDbeta = (__ubuf__ float*)binaryDbetaTensor.GetPhyAddr();
    __ubuf__ float* ubBinaryDgamma = (__ubuf__ float*)binaryDgammaTensor.GetPhyAddr();
    uint32_t eleNumPerC = hw;
    uint32_t sregvl = VecLen_;
    __ubuf__ T* curUbX;
    __ubuf__ T* curUbXR;
    __ubuf__ T* curUbDy;
    __ubuf__ T* curUbDyR;

    __VEC_SCOPE__
    {
        UnalignRegForLoad uSrcX;
        UnalignRegForLoad uSrcXR;
        UnalignRegForLoad uSrcDy;
        UnalignRegForLoad uSrcDyR;
        RegTensor<float> vregDbeta;
        RegTensor<float> vregDgamma;
        RegTensor<float> vregX;
        RegTensor<float> vregXQ;
        RegTensor<float> vregXR;
        RegTensor<float> vregDy;
        RegTensor<float> vregDyQ;
        RegTensor<float> vregDyR;
        RegTensor<float> tempX;
        RegTensor<float> tempDy;
        for (uint16_t cgIdx = 0; cgIdx < static_cast<uint16_t>(curCNum); cgIdx++) {
            uint32_t sreg0 = binaryAddRemainder;
            uint32_t ubOffSet = cgIdx * eleNumPerC;
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
            curUbX = ubX + ubOffSet;
            curUbXR = ubXR + ubOffSet;
            curUbDy = ubDy + ubOffSet;
            curUbDyR = ubDyR + ubOffSet;
            Duplicate(vregDbeta, 0, pregMain);
            Duplicate(vregDgamma, 0, pregMain);
            LoadUnAlignPre(uSrcX, curUbX);
            LoadUnAlignPre(uSrcXR, curUbXR);
            LoadUnAlignPre(uSrcDy, curUbDy);
            LoadUnAlignPre(uSrcDyR, curUbDyR);
            for (uint16_t i = 0; i < remainderGeneral; i++) {
                MaskReg pregLoop = UpdateMask<float>(sreg0);
                LoadUnAlignOneTensor<T>(curUbX, vregXQ, uSrcX, pregMain, sregvl);
                LoadUnAlignOneTensor<T>(curUbXR, vregXR, uSrcXR, pregLoop, sregvl);
                LoadUnAlignOneTensor<T>(curUbDy, vregDyQ, uSrcDy, pregMain, sregvl);
                LoadUnAlignOneTensor<T>(curUbDyR, vregDyR, uSrcDyR, pregLoop, sregvl);
                Mul(vregXQ, vregXQ, vregDyQ, pregMain);
                MulAddDst(vregXQ, vregXR, vregDyR, pregLoop);
                Add(tempDy, vregDyQ, vregDyR, pregLoop);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregXQ, vregXQ, pregLoop);
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregXQ, pregLoop);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDgamma + i, vregDgamma,
                                                                                   pregMerge);
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, tempDy, pregLoop);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDbeta + i, vregDbeta,
                                                                                   pregMerge);
            }
            {
                MaskReg pregLoop = UpdateMask<float>(sreg0);
                LoadUnAlignPre(uSrcX, curUbX);
                LoadUnAlignPre(uSrcXR, curUbXR);
                LoadUnAlignPre(uSrcDy, curUbDy);
                LoadUnAlignPre(uSrcDyR, curUbDyR);
                LoadUnAlignOneTensor<T>(curUbX, vregXQ, uSrcX, pregMain, sregvl);
                LoadUnAlignOneTensor<T>(curUbXR, vregXR, uSrcXR, pregLoop, sregvl);
                LoadUnAlignOneTensor<T>(curUbDy, vregDyQ, uSrcDy, pregMain, sregvl);
                LoadUnAlignOneTensor<T>(curUbDyR, vregDyR, uSrcDyR, pregLoop, sregvl);
                Mul(vregXQ, vregXQ, vregDyQ, pregMain);
                MulDstAdd(vregXR, vregDyR, vregXQ, pregLoop);
                Add(tempDy, vregDyQ, vregDyR, pregLoop);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregXQ, vregXR, pregLoop);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDyQ, tempDy, pregLoop);
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregXQ, pregMain);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDgamma + remainderGeneral,
                                                                                   vregDgamma, pregMerge);
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDyQ, pregMain);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDbeta + remainderGeneral,
                                                                                   vregDbeta, pregMerge);
            }
            LoadUnAlignPre(uSrcX, curUbX);
            LoadUnAlignPre(uSrcDy, curUbDy);
            for (uint16_t i = 0; i < static_cast<uint16_t>(quotientLoop - remainderLoop); i++) {
                LoadUnAlignOneTensor<T>(curUbX, vregX, uSrcX, pregMain, sregvl);
                LoadUnAlignOneTensor<T>(curUbDy, vregDy, uSrcDy, pregMain, sregvl);
                Mul(vregX, vregX, vregDy, pregMain);
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregX, pregMain);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDgamma + remainderLoop + i,
                                                                                   vregDgamma, pregMerge);
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDy, pregMain);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDbeta + remainderLoop + i,
                                                                                   vregDbeta, pregMerge);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            pregMain = CreateMask<float, MaskPattern::ALL>();
            uint16_t curBinaryAddLoop = binaryAddLoop;
            for (uint16_t i = 0; i < binaryAddKLoop; i++) {
                curBinaryAddLoop = curBinaryAddLoop / 2;
                for (uint16_t j = 0; j < curBinaryAddLoop; j++) {
                    LoadAlign(vregXQ, ((__ubuf__ float*)ubBinaryDgamma + j * sregvl));
                    LoadAlign(vregXR, ((__ubuf__ float*)ubBinaryDgamma + (j + curBinaryAddLoop) * sregvl));
                    Add(vregXQ, vregXQ, vregXR, pregMain);
                    StoreAlign(ubBinaryDgamma + j * sregvl, vregXQ, pregMain);
                    LoadAlign(vregDyQ, ((__ubuf__ float*)ubBinaryDbeta + j * sregvl));
                    LoadAlign(vregDyR, ((__ubuf__ float*)ubBinaryDbeta + (j + curBinaryAddLoop) * sregvl));
                    Add(vregDyQ, vregDyQ, vregDyR, pregMain);
                    StoreAlign(ubBinaryDbeta + j * sregvl, vregDyQ, pregMain);
                }
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            }
            {
                uint32_t sreg2 = binaryAddLastNumLocal;
                MaskReg pregLoop = UpdateMask<float>(sreg2);
                LoadAlign(vregDgamma, ((__ubuf__ float*)ubBinaryDgamma));
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregDgamma, pregLoop);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubDgamma + outputOffset + cgIdx,
                                                                                   vregDgamma, pregMerge);
                LoadAlign(vregDbeta, ((__ubuf__ float*)ubBinaryDbeta));
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDbeta, pregLoop);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubDbeta + outputOffset + cgIdx,
                                                                                   vregDbeta, pregMerge);
            }
        }
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage1Compute()
{
    // 先判断自己是不是尾核
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage1UsedCoreNum - 1));
    uint32_t rows = isTailCore ? stage1TailCore : stage1PerCore;
    int64_t start = static_cast<int64_t>(curBlockIdx_) * stage1PerCore;
    uint32_t iterCnt = (rows + stage1Factor - 1) / stage1Factor;
    uint32_t hw = static_cast<uint32_t>(HxW);
    LocalTensor<float> binaryTmp = binaryFoldBuf.Get<float>();
    for (uint32_t it = 0; it < iterCnt; it++) {
        uint32_t curRows = stage1Factor;
        if (rows - it * stage1Factor < stage1Factor) {
            curRows = rows - it * stage1Factor;
        }
        int64_t gmOffset = (start + static_cast<int64_t>(it) * stage1Factor) * HxW;
        // 搬入 stage1_factor x HW（dy与x，连续整块）
        LocalTensor<T> dyTensor = inQueueDy.AllocTensor<T>();
        CopyIn(dyTensor, dyInTensorGM[gmOffset], static_cast<int64_t>(curRows) * HxW);
        inQueueDy.EnQue(dyTensor);
        LocalTensor<T> xTensor = inQueueX.AllocTensor<T>();
        CopyIn(xTensor, xInTensorGM[gmOffset], static_cast<int64_t>(curRows) * HxW);
        inQueueX.EnQue(xTensor);
        dyTensor = inQueueDy.DeQue<T>();
        xTensor = inQueueX.DeQue<T>();

        LocalTensor<float> dsTensor = outQueueDs.AllocTensor<float>();
        LocalTensor<float> dbTensor = outQueueDb.AllocTensor<float>();
        // 计算dy乘x，基于AR reduce得到db和ds；两个VF覆盖全载HW的所有场景（b16搬入reg时cast到fp32）
        if (hw <= VecLen_) {
            VFComputeDbetaDs<T>(xTensor, dyTensor, dbTensor, dsTensor, hw, VecLen_, 0, static_cast<uint16_t>(curRows));
        } else {
            VFDbetaDgammaBinaryFoldCommon(xTensor, dyTensor, dbTensor, dsTensor, binaryTmp, 0, curRows, hw,
                                          stage1BinaryQuotient, stage1BinaryK, stage1BinaryLastNum);
        }
        inQueueDy.FreeTensor(dyTensor);
        inQueueX.FreeTensor(xTensor);
        outQueueDs.EnQue(dsTensor);
        outQueueDb.EnQue(dbTensor);
        dsTensor = outQueueDs.DeQue<float>();
        dbTensor = outQueueDb.DeQue<float>();
        // 把db和ds搬出到GM workspace上
        int64_t outOffset = start + static_cast<int64_t>(it) * stage1Factor;
        CopyOut<float>(dsWorkspaceGM[outOffset], dsTensor, curRows);
        CopyOut<float>(dbWorkspaceGM[outOffset], dbTensor, curRows);
        outQueueDs.FreeTensor(dsTensor);
        outQueueDb.FreeTensor(dbTensor);
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::Stage1Process()
{
    if (curBlockIdx_ < static_cast<int32_t>(stage1UsedCoreNum)) {
        SplitCPerGStage1Init(*stage1Td_);
        SplitCPerGStage1Compute();
        PipeBarrier<PIPE_MTE3>(); // 等ds/db DMA落地再跨核同步
    }
    SyncAll();
}

// ============================ stage2: NC reduce成NG + dgamma中间量 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage2Init(const c_per_g_stage2& stage2Td)
{
    stage2PerCore = stage2Td.stage2_per_core;
    stage2TailCore = stage2Td.stage2_tail_core;
    stage2Factor = stage2Td.stage2_factor;
    stage2CacheBufferCount = stage2Td.stage2_cache_buffer_count;
    stage2RowPitch = (stage2Factor + ROW_PITCH_ALIGN - 1) / ROW_PITCH_ALIGN * ROW_PITCH_ALIGN;

    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    uint32_t blkBytes = static_cast<uint32_t>(NG) * stage2RowPitch * sizeof(float);
    stageBufPool.InitBuffer(inQueueDs, TRIPLE_BUFFER, blkBytes);
    stageBufPool.InitBuffer(inQueueDb, TRIPLE_BUFFER, blkBytes);
    stageBufPool.InitBuffer(inQueueGamma, DOUBLE_BUFFER, static_cast<uint32_t>(G) * stage2RowPitch * sizeof(U));
    if (dgammaIsRequire) {
        stageBufPool.InitBuffer(outQueueDgamma, DOUBLE_BUFFER, blkBytes);
    }
    stageBufPool.InitBuffer(meanBuf, stage2NGAlign * sizeof(float));
    stageBufPool.InitBuffer(rstdBuf, stage2NGAlign * sizeof(float));
    if constexpr (!IsSameType<U, float>::value) {
        // b16先搬入中间量位置再cast写到buffer内
        stageBufPool.InitBuffer(meanUBuf, static_cast<uint32_t>(NG) * sizeof(U));
        stageBufPool.InitBuffer(rstdUBuf, static_cast<uint32_t>(NG) * sizeof(U));
    }
    if (dxIsRequire) {
        stageBufPool.InitBuffer(sum1CacheBuf, stage2CacheBufferCount * stage2NGAlign * sizeof(float));
        stageBufPool.InitBuffer(sum2CacheBuf, stage2CacheBufferCount * stage2NGAlign * sizeof(float));
        stageBufPool.InitBuffer(sumRoundBuf, stage2NGAlign * sizeof(float));
        stageBufPool.InitBuffer(reduceSumTmpBuf, static_cast<uint32_t>(NG) * stage2RowPitch * sizeof(float));
    }
    // 直接完整搬入mean rstd（NG大小）
    LocalTensor<float> meanF32 = meanBuf.Get<float>();
    LocalTensor<float> rstdF32 = rstdBuf.Get<float>();
    if constexpr (IsSameType<U, float>::value) {
        CopyIn<U>(meanF32, meanInTensorGM, NG);
        CopyIn<U>(rstdF32, rstdInTensorGM, NG);
        WaitMte2ToV();
    } else {
        LocalTensor<U> meanU = meanUBuf.Get<U>();
        LocalTensor<U> rstdU = rstdUBuf.Get<U>();
        CopyIn(meanU, meanInTensorGM, NG);
        CopyIn(rstdU, rstdInTensorGM, NG);
        WaitMte2ToV();
        CastToFp32From(meanF32, meanU, NG);
        CastToFp32From(rstdF32, rstdU, NG);
    }
    if (dxIsRequire) {
        // 清零每轮AR reduce结果（含NG对齐pad，保证跨核RA reduce正确）
        LocalTensor<float> sumRound = sumRoundBuf.Get<float>();
        __ubuf__ float* ptr = (__ubuf__ float*)sumRound.GetPhyAddr();
        uint16_t chunkCnt = static_cast<uint16_t>((stage2NGAlign + VecLen_ - 1) / VecLen_);
        __VEC_SCOPE__
        {
            RegTensor<float> zeroReg;
            MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
            Duplicate(zeroReg, 0, pregAll);
            uint32_t sreg = stage2NGAlign;
            for (uint16_t i = 0; i < chunkCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                StoreAlign(ptr + i * VecLen_, zeroReg, preg);
            }
        }
    }
}

// [NG][curFactor]块搬入：GM行pitch为CperG，UB行pitch为stage2RowPitch
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::CopyInBlockData(int64_t cOff, uint32_t curFactor,
                                                                      LocalTensor<float>& dsBlk,
                                                                      LocalTensor<float>& dbBlk,
                                                                      LocalTensor<U>& gammaBlk)
{
    DataCopyExtParams params;
    params.blockLen = curFactor * sizeof(float);
    params.srcStride = static_cast<uint32_t>((CPerG - curFactor) * sizeof(float));
    uint32_t blockLenAlign = (params.blockLen + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES;
    params.dstStride = (stage2RowPitch * sizeof(float) - blockLenAlign) / BLOCK_BYTES;
    DataCopyPadExtParams<float> padParams;
    padParams.isPad = false;
    params.blockCount = static_cast<uint32_t>(NG);
    dsBlk = inQueueDs.AllocTensor<float>();
    DataCopyPad(dsBlk, dsWorkspaceGM[cOff], params, padParams);
    inQueueDs.EnQue(dsBlk);
    dbBlk = inQueueDb.AllocTensor<float>();
    DataCopyPad(dbBlk, dbWorkspaceGM[cOff], params, padParams);
    inQueueDb.EnQue(dbBlk);
    // 主块搬入对应位置gamma（[G][curFactor]，GM行pitch为CperG；gamma仅dx求和使用）
    if (dxIsRequire) {
        DataCopyExtParams gammaParams;
        gammaParams.blockCount = static_cast<uint32_t>(G);
        gammaParams.blockLen = curFactor * sizeof(U);
        gammaParams.srcStride = static_cast<uint32_t>((CPerG - curFactor) * sizeof(U));
        uint32_t gammaLenAlign = (gammaParams.blockLen + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES;
        gammaParams.dstStride = (stage2RowPitch * sizeof(U) - gammaLenAlign) / BLOCK_BYTES;
        DataCopyPadExtParams<U> gammaPadParams;
        gammaPadParams.isPad = false;
        gammaBlk = inQueueGamma.AllocTensor<U>();
        DataCopyPad(gammaBlk, gammaInTensorGM[cOff], gammaParams, gammaPadParams);
        inQueueGamma.EnQue(gammaBlk);
        gammaBlk = inQueueGamma.DeQue<U>();
    }

    dsBlk = inQueueDs.DeQue<float>();
    dbBlk = inQueueDb.DeQue<float>();
}

// dgamma中间量：out[r][c] = (ds[r][c] - db[r][c]*mean[r]) * rstd[r]（用原始ds/db，BRC广播纯向量）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::ComputeDgammaPartial(const LocalTensor<float>& dsBlk,
                                                                           const LocalTensor<float>& dbBlk,
                                                                           const LocalTensor<float>& outBlk,
                                                                           uint32_t curFactor)
{
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlk.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlk.GetPhyAddr();
    __ubuf__ float* ubOut = (__ubuf__ float*)outBlk.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanBuf.Get<float>().GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdBuf.Get<float>().GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((curFactor + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregDs;
        RegTensor<float> vregDb;
        RegTensor<float> vregT;
        RegTensor<float> meanReg;
        RegTensor<float> rstdReg;
        for (uint16_t r = 0; r < static_cast<uint16_t>(NG); r++) {
            __ubuf__ float* rowDs = ubDs + r * stage2RowPitch;
            __ubuf__ float* rowDb = ubDb + r * stage2RowPitch;
            __ubuf__ float* rowOut = ubOut + r * stage2RowPitch;
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, ubMean + r);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + r);
            uint32_t sreg = curFactor;
            for (uint16_t i = 0; i < chunkCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                LoadAlign(vregDs, rowDs + i * VecLen_);
                LoadAlign(vregDb, rowDb + i * VecLen_);
                Mul(vregT, vregDb, meanReg, preg);
                Sub(vregT, vregDs, vregT, preg);
                Mul(vregT, vregT, rstdReg, preg);
                StoreAlign(rowOut + i * VecLen_, vregT, preg);
            }
        }
    }
}

// dgamma中间量多行搬出到GM（GM行pitch为CperG，写好stride直接多行搬出）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::CopyOutDgammaPartial(const LocalTensor<float>& outBlk,
                                                                           int64_t cOff, uint32_t curFactor)
{
    DataCopyExtParams params;
    params.blockCount = static_cast<uint32_t>(NG);
    params.blockLen = curFactor * sizeof(float);
    uint32_t blockLenAlign = (params.blockLen + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES;
    params.srcStride = (stage2RowPitch * sizeof(float) - blockLenAlign) / BLOCK_BYTES;
    params.dstStride = static_cast<uint32_t>((CPerG - curFactor) * sizeof(float));
    DataCopyPad(dgammaWorkspaceGM[cOff], outBlk, params);
}

// 块逐行乘gamma（原地）：block[r][c] *= gamma[(r%G)][c]（先物化乘法结果，reduce阶段纯求和，保持和GPU一致）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::MulBlockByGamma(LocalTensor<float>& block,
                                                                      const LocalTensor<U>& gammaBlk,
                                                                      uint32_t curFactor)
{
    __ubuf__ float* ubBlk = (__ubuf__ float*)block.GetPhyAddr();
    __ubuf__ U* ubGamma = (__ubuf__ U*)gammaBlk.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((curFactor + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vreg;
        RegTensor<float> gammaReg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(G); g++) {
            __ubuf__ U* rowGamma = ubGamma + g * stage2RowPitch;
            for (uint16_t n = 0; n < static_cast<uint16_t>(N); n++) {
                uint32_t r = static_cast<uint32_t>(n) * static_cast<uint32_t>(G) + g;
                __ubuf__ float* rowBlk = ubBlk + r * stage2RowPitch;
                uint32_t sreg = curFactor;
                for (uint16_t i = 0; i < chunkCnt; i++) {
                    MaskReg preg = UpdateMask<float>(sreg);
                    LoadOneTensorForDtypeT<U>(rowGamma, gammaReg, preg, i * VecLen_);
                    LoadAlign(vreg, rowBlk + i * VecLen_);
                    Mul(vreg, vreg, gammaReg, preg);
                    StoreAlign(rowBlk + i * VecLen_, vreg, preg);
                }
            }
        }
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage2Compute()
{
    // 先判断自己是不是尾核，然后计算相关变量
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage2UsedCoreNum - 1));
    int64_t oneCoreC = isTailCore ? static_cast<int64_t>(stage2TailCore) : static_cast<int64_t>(stage2PerCore);
    int64_t coreBaseC = static_cast<int64_t>(curBlockIdx_) * stage2PerCore;
    int64_t currentLoop = oneCoreC / stage2Factor;
    int64_t currentTail = oneCoreC % stage2Factor;
    int64_t basicBlockLoop = isTailCore ? static_cast<int64_t>(stage2Td_->stage2_tail_core_basic_block) :
                                          static_cast<int64_t>(stage2Td_->stage2_main_core_basic_block);
    int64_t resultCacheID = isTailCore ? static_cast<int64_t>(stage2Td_->stage2_tail_result_cacheid) :
                                         static_cast<int64_t>(stage2Td_->stage2_main_result_cacheid);
    int64_t mainFoldCount = currentLoop - basicBlockLoop;
    int64_t loopCnt = (basicBlockLoop != 0) ? basicBlockLoop : 1;

    LocalTensor<float> sumRound;
    LocalTensor<float> sum1Cache;
    LocalTensor<float> sum2Cache;
    LocalTensor<float> reduceSumTmp;
    if (dxIsRequire) {
        sumRound = sumRoundBuf.Get<float>();
        sum1Cache = sum1CacheBuf.Get<float>();
        sum2Cache = sum2CacheBuf.Get<float>();
        reduceSumTmp = reduceSumTmpBuf.Get<float>();
    }

    for (int64_t i = 0; i < loopCnt; i++) {
        int64_t curFactor = (currentLoop != 0) ? stage2Factor : currentTail;
        LocalTensor<float> dsMain;
        LocalTensor<float> dbMain;
        LocalTensor<U> gammaMain;
        CopyInBlockData(coreBaseC + i * stage2Factor, static_cast<uint32_t>(curFactor), dsMain, dbMain, gammaMain);
        if (dgammaIsRequire) {
            // 计算(ds - db*mean)*rstd，用原始ds/db，计算完后直接搬出GM
            LocalTensor<float> dgammaOut = outQueueDgamma.AllocTensor<float>();
            ComputeDgammaPartial(dsMain, dbMain, dgammaOut, static_cast<uint32_t>(curFactor));
            outQueueDgamma.EnQue(dgammaOut);
            dgammaOut = outQueueDgamma.DeQue<float>();
            CopyOutDgammaPartial(dgammaOut, coreBaseC + i * stage2Factor, static_cast<uint32_t>(curFactor));
            outQueueDgamma.FreeTensor(dgammaOut);
        }
        if (dxIsRequire) {
            // 计算(ds x gamma)和(db x gamma)（原地物化乘积）
            MulBlockByGamma(dsMain, gammaMain, static_cast<uint32_t>(curFactor));
            MulBlockByGamma(dbMain, gammaMain, static_cast<uint32_t>(curFactor));
        }
        // 折叠块相同方案计算，并逐元素加到主块上
        bool hasFold = (basicBlockLoop != 0) &&
                       ((i < mainFoldCount) || (i == mainFoldCount && currentTail > 0 && currentLoop != 0));
        if (hasFold) {
            int64_t foldFactor = (i < mainFoldCount) ? stage2Factor : currentTail;
            LocalTensor<float> dsFold;
            LocalTensor<float> dbFold;
            LocalTensor<U> gammaFold;
            CopyInBlockData(coreBaseC + (i + basicBlockLoop) * stage2Factor, static_cast<uint32_t>(foldFactor), dsFold,
                            dbFold, gammaFold);
            if (dgammaIsRequire) {
                LocalTensor<float> dgammaOut = outQueueDgamma.AllocTensor<float>();
                ComputeDgammaPartial(dsFold, dbFold, dgammaOut, static_cast<uint32_t>(foldFactor));
                outQueueDgamma.EnQue(dgammaOut);
                dgammaOut = outQueueDgamma.DeQue<float>();
                CopyOutDgammaPartial(dgammaOut, coreBaseC + (i + basicBlockLoop) * stage2Factor,
                                     static_cast<uint32_t>(foldFactor));
                outQueueDgamma.FreeTensor(dgammaOut);
            }
            if (dxIsRequire) {
                MulBlockByGamma(dsFold, gammaFold, static_cast<uint32_t>(foldFactor));
                MulBlockByGamma(dbFold, gammaFold, static_cast<uint32_t>(foldFactor));
                VectorAdd(dsMain, dsMain, dsFold, NG, foldFactor, stage2RowPitch);
                VectorAdd(dbMain, dbMain, dbFold, NG, foldFactor, stage2RowPitch);
            }
            inQueueDs.FreeTensor(dsFold);
            inQueueDb.FreeTensor(dbFold);
            if (dxIsRequire) {
                inQueueGamma.FreeTensor(gammaFold);
            }
        }
        if (dxIsRequire) {
            // AR reduce NG x curFactor 得NG，UpdataCache更新最新累加值
            LastReduceSum(sumRound, dsMain, reduceSumTmp, NG, curFactor, stage2RowPitch);
            UpdateCache(sum1Cache, sumRound, GetCacheId(i), stage2NGAlign, stage2NGAlign);
            LastReduceSum(sumRound, dbMain, reduceSumTmp, NG, curFactor, stage2RowPitch);
            UpdateCache(sum2Cache, sumRound, GetCacheId(i), stage2NGAlign, stage2NGAlign);
        }
        inQueueDs.FreeTensor(dsMain);
        inQueueDb.FreeTensor(dbMain);
        if (dxIsRequire) {
            inQueueGamma.FreeTensor(gammaMain);
        }
    }
    PipeBarrier<PIPE_MTE3>(); // 等dgamma partial DMA落地
    if (dxIsRequire) {
        // 搬出UpdataCache更新最新累加值到GM上
        WaitVToMte3();
        CopyOut<float>(sum1PartialGM[static_cast<int64_t>(curBlockIdx_) * stage2NGAlign],
                       sum1Cache[resultCacheID * stage2NGAlign], stage2NGAlign);
        CopyOut<float>(sum2PartialGM[static_cast<int64_t>(curBlockIdx_) * stage2NGAlign],
                       sum2Cache[resultCacheID * stage2NGAlign], stage2NGAlign);
        PipeBarrier<PIPE_MTE3>(); // 等partial DMA落地再跨核同步
    }
}

// 第二阶段：第一个核重新从GM搬入[used2][NGAlign]，多核NG RA reduce得到NG
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage2ReduceInit()
{
    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    uint32_t totalBytes = stage2UsedCoreNum * stage2NGAlign * sizeof(float);
    stageBufPool.InitBuffer(inQueueSum, ONE_BUFFER, totalBytes);
    stageBufPool.InitBuffer(sumOutBuf, stage2NGAlign * sizeof(float));
    stageBufPool.InitBuffer(sumTmpBuf, totalBytes);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage2Reduce()
{
    SplitCPerGStage2ReduceInit();
    const GlobalTensor<float>* partialGM[2] = {&sum1PartialGM, &sum2PartialGM};
    const GlobalTensor<float>* resultGM[2] = {&sum1GM, &sum2GM};
    for (uint32_t idx = 0; idx < 2; idx++) {
        LocalTensor<float> inT = inQueueSum.AllocTensor<float>();
        CopyIn(inT, *(partialGM[idx]), static_cast<int64_t>(stage2UsedCoreNum) * stage2NGAlign);
        inQueueSum.EnQue(inT);
        inT = inQueueSum.DeQue<float>();
        LocalTensor<float> dstT = sumOutBuf.Get<float>();
        LocalTensor<float> tmpT = sumTmpBuf.Get<float>();
        NlastReduceSum(dstT, inT, tmpT, stage2UsedCoreNum, stage2NGAlign, stage2NGAlign);
        inQueueSum.FreeTensor(inT);
        WaitVToMte3();
        // 结果搬运到GM上
        CopyOut<float>(*(resultGM[idx]), dstT, stage2NGAlign);
    }
    PipeBarrier<PIPE_MTE3>(); // 等sum DMA落地再跨核同步
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::Stage2Process()
{
    // 要写分支：dx或dgamma计算才走stage2完整代码，否则跳过（切分等用同一套逻辑）
    if (dxIsRequire || dgammaIsRequire) {
        if (curBlockIdx_ < static_cast<int32_t>(stage2UsedCoreNum)) {
            stageBufPool.Reset();
            SplitCPerGStage2Init(*stage2Td_);
            SplitCPerGStage2Compute();
        }
    }
    SyncAll();
    if (dxIsRequire) {
        if (curBlockIdx_ == 0) {
            stageBufPool.Reset();
            SplitCPerGStage2Reduce();
        }
    }
    SyncAll();
}

// ============================ stage3: 计算dx ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage3Init(const c_per_g_stage3& stage3Td)
{
    stage3UsedCoreNum = stage3Td.stage3_used_core_num;
    stage3PerCore = stage3Td.stage3_per_core;
    stage3TailCore = stage3Td.stage3_tail_core;
    stage3Factor = stage3Td.stage3_factor;
    stage3HwAlign = stage3Td.stage3_HW_align;

    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    // 行pitch为stage3HwAlign（行首32B对齐），buffer总大小按pitch计
    uint32_t capElemAllocSpace = CeilAlign(stage3Factor * stage3HwAlign,
                                           static_cast<uint32_t>(BLOCK_BYTES / sizeof(T))) *
                                 sizeof(T);
    stageBufPool.InitBuffer(inQueueDy3, DOUBLE_BUFFER, capElemAllocSpace);
    stageBufPool.InitBuffer(inQueueX3, DOUBLE_BUFFER, capElemAllocSpace);
    stageBufPool.InitBuffer(outQueueDx, DOUBLE_BUFFER, capElemAllocSpace);
    stageBufPool.InitBuffer(inQueueGamma3, ONE_BUFFER, stage3Factor * sizeof(U));
    stageBufPool.InitBuffer(gammaF32Buf, stage3Factor * sizeof(float));
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::LoadNgScalars(int64_t ng, float& meanOut, float& rstdOut,
                                                                    float& c2Out, float& c3Out)
{
    float meanV;
    float rstdV;
    if constexpr (IsSameType<U, bfloat16_t>::value) {
        meanV = ToFloat(meanInTensorGM.GetValue(ng));
        rstdV = ToFloat(rstdInTensorGM.GetValue(ng));
    } else if constexpr (IsSameType<U, half>::value) {
        meanV = static_cast<float>(meanInTensorGM.GetValue(ng));
        rstdV = static_cast<float>(rstdInTensorGM.GetValue(ng));
    } else {
        meanV = meanInTensorGM.GetValue(ng);
        rstdV = rstdInTensorGM.GetValue(ng);
    }
    float sum1 = sum1GM.GetValue(ng);
    float sum2 = sum2GM.GetValue(ng);
    // 参考补括号和0的方案，控制FMA
    float d = static_cast<float>(CPerG * HxW);
    float s = 1.0f / d;
    float c2 = (sum2 * meanV + (0.0f - sum1)) * rstdV * rstdV * rstdV * s;
    float c3 = (0.0f - c2) * meanV + (0.0f - sum2 * rstdV * s);
    meanOut = meanV;
    rstdOut = rstdV;
    c2Out = c2;
    c3Out = c3;
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage3Compute()
{
    // 先判断自己是不是尾核
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage3UsedCoreNum - 1));
    uint32_t tiles = isTailCore ? stage3TailCore : stage3PerCore;
    int64_t startTile = static_cast<int64_t>(curBlockIdx_) * stage3PerCore;
    int64_t blocksPerG = (CPerG + stage3Factor - 1) / stage3Factor;
    int64_t lastNg = -1;
    float rstdScalar = 0.0f;
    float c2 = 0.0f;
    float c3 = 0.0f;
    uint32_t hw = static_cast<uint32_t>(HxW);
    for (int64_t t = 0; t < static_cast<int64_t>(tiles); t++) {
        int64_t tile = startTile + t;
        int64_t ng = tile / blocksPerG;
        int64_t blkIdx = tile % blocksPerG;
        int64_t curC = stage3Factor;
        if (CPerG - blkIdx * stage3Factor < stage3Factor) {
            curC = CPerG - blkIdx * stage3Factor;
        }
        // 基于index计算是否G变化，有变化才重新搬运标量并重新计算C2 C3（元素值通过API接口获取）
        if (ng != lastNg) {
            float meanV = 0.0f;
            LoadNgScalars(ng, meanV, rstdScalar, c2, c3);
            lastNg = ng;
        }
        int64_t n = ng / G;
        int64_t g = ng % G;
        int64_t c0 = g * CPerG + blkIdx * stage3Factor;
        int64_t gmBase = (n * C + c0) * HxW;
        // 搬入stage3_factor的数据(gamma)并cast到fp32
        LocalTensor<U> gammaU = inQueueGamma3.AllocTensor<U>();
        CopyIn(gammaU, gammaInTensorGM[c0], curC);
        inQueueGamma3.EnQue(gammaU);
        gammaU = inQueueGamma3.DeQue<U>();
        LocalTensor<float> gammaF32;
        if constexpr (IsSameType<U, float>::value) {
            gammaF32 = gammaU.template ReinterpretCast<float>();
        } else {
            gammaF32 = gammaF32Buf.Get<float>();
            CastToFp32From(gammaF32, gammaU, curC);
        }
        // 搬入stage3_factor,H,W的数据(dy和x，行pitch为stage3HwAlign)
        LocalTensor<T> dyTensor = inQueueDy3.AllocTensor<T>();
        CopyInRowsT(dyTensor, dyInTensorGM[gmBase], static_cast<uint32_t>(curC), hw, stage3HwAlign);
        inQueueDy3.EnQue(dyTensor);
        LocalTensor<T> xTensor = inQueueX3.AllocTensor<T>();
        CopyInRowsT(xTensor, xInTensorGM[gmBase], static_cast<uint32_t>(curC), hw, stage3HwAlign);
        inQueueX3.EnQue(xTensor);
        dyTensor = inQueueDy3.DeQue<T>();
        xTensor = inQueueX3.DeQue<T>();
        // 按element wise+broadcast计算出dx
        LocalTensor<T> dxTensor = outQueueDx.AllocTensor<T>();
        ComputeDxRows(dxTensor, dyTensor, xTensor, gammaF32, static_cast<uint32_t>(curC), hw, stage3HwAlign, rstdScalar,
                      c2, c3);
        inQueueDy3.FreeTensor(dyTensor);
        inQueueX3.FreeTensor(xTensor);
        outQueueDx.EnQue(dxTensor);
        dxTensor = outQueueDx.DeQue<T>();
        // 搬出stage3_factor,H,W到gm（写好stride直接多行搬出：UB行pitch=Aligned(HW*T,32B)即块间srcStride=0，
        // GM行连续即dstStride=0，blockLen=HW*T字节）
        DataCopyExtParams copyParams{static_cast<uint16_t>(curC), static_cast<uint32_t>(hw * sizeof(T)),
                                     static_cast<int64_t>(0), static_cast<int64_t>(0), static_cast<uint32_t>(0)};
        DataCopyPad(dxOutTensorGM[gmBase], dxTensor, copyParams);
        outQueueDx.FreeTensor(dxTensor);
        inQueueGamma3.FreeTensor(gammaU);
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::Stage3Process()
{
    if (!dxIsRequire) {
        return;
    }
    // 实验A：隔离stage3/stage4并发（定位竞争）
    SyncAll();
    if (curBlockIdx_ >= static_cast<int32_t>(stage3UsedCoreNum)) {
        return;
    }
    SplitCPerGStage3Init(*stage3Td_);
    SplitCPerGStage3Compute();
}

// ============================ stage4: NC reduce成C（dgamma/dbeta） ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage4Init(const ra_reduce_common& stage4Td)
{
    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    arReduce_.Init(stage4Td_, C);
    if (arReduce_.GetStage4Mode() == 1) {
        // mode1 buffer（复制自InitStage2Mode1Buffer）
        uint32_t cFactorAlign = (((arReduce_.GetCFactor() * sizeof(U) + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES) /
                                sizeof(U);
        uint32_t tempSize = static_cast<uint32_t>((static_cast<int64_t>(arReduce_.GetReduceNCnt()) + 7) / 8) *
                            cFactorAlign * sizeof(float);
        stageBufPool.InitBuffer(calQueReduce4, DOUBLE_BUFFER, cFactorAlign * sizeof(U));
        stageBufPool.InitBuffer(inQueueChannel4, DOUBLE_BUFFER,
                                (arReduce_.GetReduceNCnt() + 1) * cFactorAlign * sizeof(float));
        if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
            stageBufPool.InitBuffer(outTbufChannel4, cFactorAlign * sizeof(float));
        }
        if (arReduce_.GetReduceNCnt() > 8) {
            stageBufPool.InitBuffer(tempBuf4, tempSize);
        }
    } else {
        // mode2 buffer（复制自InitStage2Mode2Buffer）
        stageBufPool.InitBuffer(inQueueChannel4M2, TRIPLE_BUFFER,
                                arReduce_.GetNFactorMode2() * arReduce_.GetCFactorMode2() * sizeof(float));
        stageBufPool.InitBuffer(outQueReduce4M2, DOUBLE_BUFFER, arReduce_.GetCFactorMode2() * sizeof(U));
        stageBufPool.InitBuffer(allCacheBuf4M2,
                                arReduce_.GetCacheBufferCount() * arReduce_.GetCFactorMode2() * sizeof(float));
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::Stage4Process()
{
    if (!dgammaIsRequire && !dbetaIsRequire) {
        return;
    }
    stageBufPool.Reset();
    SplitCPerGStage4Init(*stage4Td_);
    if (arReduce_.GetStage4Mode() == 1) {
        typename GroupNormGradArReduceCommon<U>::Stage4Mode1Buffer buf1{inQueueChannel4, calQueReduce4, outTbufChannel4,
                                                                        tempBuf4};
        if (dgammaIsRequire) {
            arReduce_.Process(dgammaWorkspaceGM, dgammaOutTensorGM, buf1);
        }
        if (dbetaIsRequire) {
            arReduce_.Process(dbWorkspaceGM, dbetaOutTensorGM, buf1);
        }
    } else {
        typename GroupNormGradArReduceCommon<U>::Stage4Mode2Buffer buf2{inQueueChannel4M2, outQueReduce4M2,
                                                                        allCacheBuf4M2};
        if (dgammaIsRequire) {
            arReduce_.Process(dgammaWorkspaceGM, dgammaOutTensorGM, buf2);
        }
        if (dbetaIsRequire) {
            arReduce_.Process(dbWorkspaceGM, dbetaOutTensorGM, buf2);
        }
    }
}
} // namespace GroupNormGrad
#endif // GROUP_NORM_GRAD_C_PER_G_H
