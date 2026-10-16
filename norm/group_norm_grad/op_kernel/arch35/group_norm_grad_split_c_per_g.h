
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_split_c_per_g.h
 * \brief split_c_per_g 模板 kernel：NG全载、CperG分核（stage1~stage4四段计算）
 * 代码结构/命名参考 layer_norm_grad_v3 transpose_regbase（dgamma/dbeta）模板：
 * Process直接呈现四个stage的分核派发与SyncAll层级；各stage Init用GET_TILING_DATA_MEMBER
 * 自加载子tilingdata，核号相关（尾核判定/GM起点offset/折叠点）全部收敛在各stage Init；
 * StageXProcess处理loop、持久化tensor申请与gm offset，切到单块数据时交给StageXCompute
 * 完整处理，VF处理Reg层级的数据；buffer采用TBufPool（各stage共享basePool区域，
 * Reset收敛在各stage Init内部）；搬入搬出统一收敛为CopyIn/CopyOut（softmax_v2样式：
 * 1D连续与2D按行两种，内部只做搬运参数配置与dtype适配）。
 * stage1: reduce HW 得 ds/db（NC分核、HW全载按行pitch对齐搬入，两个VF覆盖HW<=VL与HW>VL）
 * stage2: NC reduce 成 NG（sum1/sum2）+ dgamma中间量（主块折叠块+UpdataCache，LastReduceSum/NlastReduceSum）
 * stage3: 计算 dx（CperG切分数据块，ng变化才重载标量并计算C2/C3，多行整块搬出）
 * stage4: NC reduce 成 C（复用 group_norm_grad_nlase_reduce_common，mode1/mode2）
 */
#ifndef GROUP_NORM_GRAD_SPLIT_C_PER_G_H
#define GROUP_NORM_GRAD_SPLIT_C_PER_G_H

#pragma once

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "group_norm_grad_base.h"
#include "group_norm_grad_common.h"
#include "group_norm_grad_nlase_reduce_common.h"

namespace GroupNormGrad {
using namespace AscendC;

template <typename T, typename U>
class GroupNormGradSplitCPerG : public GroupNormGradBase {
public:
    __aicore__ inline GroupNormGradSplitCPerG() : GroupNormGradBase(){};
    __aicore__ inline ~GroupNormGradSplitCPerG(){};

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR dx,
                                GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace, GM_ADDR tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    // 总体
    __aicore__ inline void SplitCPerGBaseInit();
    // stage1
    __aicore__ inline void SplitCPerGStage1Init();
    __aicore__ inline void SplitCPerGStage1Process();
    __aicore__ inline void SplitCPerGStage1Compute(int64_t gmOffset, int64_t curRows,
                                                   const LocalTensor<float>& binaryTmp);
    // stage2
    __aicore__ inline void SplitCPerGStage2Init();
    __aicore__ inline void SplitCPerGStage2CopyInBlock(int64_t cOff, int64_t curFactor, LocalTensor<float>& dsBlk,
                                                       LocalTensor<float>& dbBlk, LocalTensor<U>& gammaBlk);
    __aicore__ inline void SplitCPerGStage2ComputeDgammaOut(int64_t cOff, int64_t curFactor,
                                                            const LocalTensor<float>& dsBlk,
                                                            const LocalTensor<float>& dbBlk);
    __aicore__ inline void SplitCPerGStage2Process();
    __aicore__ inline void SplitCPerGStage2Compute(int64_t cOff, int64_t curFactor, int64_t ubLoopIdx,
                                                   const LocalTensor<float>& sumRound,
                                                   const LocalTensor<float>& sum1Cache,
                                                   const LocalTensor<float>& sum2Cache,
                                                   const LocalTensor<float>& reduceSumTmp);
    __aicore__ inline void SplitCPerGStage2DgammaOnlyProcess();
    __aicore__ inline void SplitCPerGStage2DgammaCompute(int64_t cOff, int64_t curFactor, int64_t ubLoopIdx);
    __aicore__ inline void SplitCPerGStage2CopyOutPartial(const GlobalTensor<float>& partialGM,
                                                          const LocalTensor<float>& cacheTensor);
    __aicore__ inline void SplitCPerGStage2OneCoreInit();
    __aicore__ inline void SplitCPerGStage2OneCoreProcess();
    __aicore__ inline void SplitCPerGStage2ReduceSum(const GlobalTensor<float>& partialGM,
                                                     GlobalTensor<float>& resultGM);
    __aicore__ inline void ComputeDgammaPartial(const LocalTensor<float>& dsBlk, const LocalTensor<float>& dbBlk,
                                                const LocalTensor<float>& outBlk, uint32_t curFactor);
    __aicore__ inline void MulBlockByGamma(LocalTensor<float>& block, const LocalTensor<U>& gammaBlk,
                                           uint32_t curFactor);
    // stage3
    __aicore__ inline void SplitCPerGStage3Init();
    __aicore__ inline void SplitCPerGStage3Process();
    __aicore__ inline void SplitCPerGStage3Compute(int64_t gmBase, int64_t c0, int64_t curC, float rstdScalar, float c2,
                                                   float c3);
    __aicore__ inline void ComputeDxRows(const LocalTensor<T>& dxTensor, const LocalTensor<T>& dyTensor,
                                         const LocalTensor<T>& xTensor, const LocalTensor<float>& gammaF32,
                                         uint32_t rows, uint32_t hw, uint32_t pitch, float rstdScalar, float c2,
                                         float c3);
    __aicore__ inline void LoadNgScalars(int64_t ng, float& meanOut, float& rstdOut, float& c2Out, float& c3Out);
    // stage4
    __aicore__ inline void SplitCPerGStage4Init();
    // stage1 VF：HW<=VL场景（common的VFComputeDbetaDs增加行pitch参数的副本，不动公共头）
    __aicore__ inline static void VFComputeDbetaDsRegFullLoad(const LocalTensor<T>& x, const LocalTensor<T>& dy,
                                                              const LocalTensor<float>& dbeta,
                                                              const LocalTensor<float>& dgamma, uint32_t eleNumPerC,
                                                              uint32_t rowStride, uint32_t vecLen, uint16_t loopCount);
    // stage1 VF：HW>VL场景的乘x+二分折叠AR reduce一体（先乘法再reduce与c_full_load一致）
    __aicore__ inline void VFComputeDbetaDsUBFullLoad(const LocalTensor<T>& x, const LocalTensor<T>& dy,
                                                      const LocalTensor<float>& dbeta, const LocalTensor<float>& dgamma,
                                                      const LocalTensor<float>& binaryTmp, const uint32_t outputOffset,
                                                      const uint32_t curCNum, const uint32_t hw,
                                                      const uint32_t rowStride, const uint32_t binaryQuotient,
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
    __aicore__ inline static void CopyUB2UB(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                            const int64_t count);
    // 统一搬运（softmax_v2_base样式）：内部只配置搬运参数与适配dtype
    // 1D连续搬运：rowSize个元素
    template <typename V>
    __aicore__ inline static void CopyIn(const LocalTensor<V>& dstTensor, const GlobalTensor<V>& srcTensor,
                                         const int64_t rowSize);
    // 2D按行搬运：rowSize行 x colSize列，UB行距dstStride、GM行距srcStride（元素）
    template <typename V>
    __aicore__ inline static void CopyIn(const LocalTensor<V>& dstTensor, const GlobalTensor<V>& srcTensor,
                                         const int64_t rowSize, const int64_t colSize, const int64_t dstStride,
                                         const int64_t srcStride);
    template <typename V>
    __aicore__ inline static void CopyOut(const GlobalTensor<V>& dstTensor, const LocalTensor<V>& srcTensor,
                                          const int64_t rowSize);
    template <typename V>
    __aicore__ inline static void CopyOut(const GlobalTensor<V>& dstTensor, const LocalTensor<V>& srcTensor,
                                          const int64_t rowSize, const int64_t colSize, const int64_t dstStride,
                                          const int64_t srcStride);

private:
    TPipe* pipe_ = nullptr;
    int32_t curBlockIdx_ = 0;
    GM_ADDR tilingDataAddr_ = nullptr;
    GM_ADDR workspaceAddr_ = nullptr;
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
    // 各stage使用核数（Process派发守卫先于各stage Init执行，从base tilingdata解析）
    uint32_t stage1UsedCoreNum = 0;
    uint32_t stage2UsedCoreNum = 0;
    uint32_t stage3UsedCoreNum = 0;
    // stage1
    uint32_t stage1Factor = 0;
    uint32_t stage1HwAlign = 0; // dy/x UB行pitch（行首32B对齐）
    uint32_t stage1BinaryQuotient = 0;
    uint32_t stage1BinaryK = 0;
    uint32_t stage1BinaryLastNum = 0;
    int64_t currentStage1Loop = 0; // 本核主块数
    int64_t currentStage1Tail = 0; // 本核尾块行数
    // stage2
    uint32_t stage2Factor = 0;
    uint32_t stage2FactorAlign = 0; // [NG][factor]块行pitch（元素，32B对齐，tiling提供）
    uint32_t stage2NGAlign = 0;
    uint32_t stage2CacheBufferCount = 0;
    int64_t currentStage2Loop = 0; // 本核主块数
    int64_t currentStage2Tail = 0; // 本核尾块CperG数量
    int64_t basicBlockLoop = 0;    // 二分累加的主块轮数
    int64_t mainFoldCount = 0;     // 二分折叠块数
    int64_t resultCacheID = 0;     // 二分树最终结果所在cache层
    // stage3
    uint32_t stage3Factor = 0;
    uint32_t stage3HwAlign = 0;         // dy/x/dx UB行pitch（行首32B对齐）
    int64_t stage3BlocksPerG = 0;       // 每G的CperG数据块数
    int64_t stage3TailC = 0;            // 每G尾块的C数量
    int64_t currentStage3Loop = 0;      // 本核数据块数
    int64_t currentStage3TileStart = 0; // 本核起始数据块序号
    // stage4
    GroupNormGradNlaseReduceCommon<U> nlaseReduce_;
    // GM：全局输入输出
    GlobalTensor<T> dyInTensorGM;
    GlobalTensor<T> xInTensorGM;
    GlobalTensor<T> dxOutTensorGM;
    GlobalTensor<U> meanInTensorGM;
    GlobalTensor<U> rstdInTensorGM;
    GlobalTensor<U> gammaInTensorGM;
    GlobalTensor<U> dgammaOutTensorGM;
    GlobalTensor<U> dbetaOutTensorGM;
    // GM：共享workspace（float元素）：wsDs[NC] | wsDb[NC] | wsDgamma[NC]
    GlobalTensor<float> dbWorkspaceGM;
    GlobalTensor<float> dsWorkspaceGM;
    GlobalTensor<float> dgammaWorkspaceGM;
    // GM：stage1本核视图（Init内按核起点offset，Compute不感知核号）
    GlobalTensor<T> dyInTensorGMStage1;
    GlobalTensor<T> xInTensorGMStage1;
    GlobalTensor<float> dsWorkspaceGMStage1;
    GlobalTensor<float> dbWorkspaceGMStage1;
    // GM：stage2本核视图与sum段（[used2][NGAlign] partial + [NGAlign]结果）
    GlobalTensor<float> dsWorkspaceGMStage2;
    GlobalTensor<float> dbWorkspaceGMStage2;
    GlobalTensor<float> dgammaWorkspaceGMStage2;
    GlobalTensor<U> gammaInTensorGMStage2;
    GlobalTensor<float> sum1PartialGM;
    GlobalTensor<float> sum2PartialGM;
    GlobalTensor<float> sum1GM;
    GlobalTensor<float> sum2GM;
    // stage2常驻tensor：mean/rstd（Init经Que搬入后cast到fp32）
    LocalTensor<float> meanTensor;
    LocalTensor<float> rstdTensor;
    // buffer pool：base持有整个UB区域，各stage共用一个pool（各stage Init内reset后重新分配）
    NlaseReduceBufPool baseBufPool;
    NlaseReduceBufPool stageBufPool;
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
    TQue<QuePosition::VECIN, 1> inQueueMean;
    TQue<QuePosition::VECIN, 1> inQueueRstd;
    TBuf<TPosition::VECCALC> meanBuf;
    TBuf<TPosition::VECCALC> rstdBuf;
    TBuf<TPosition::VECCALC> sum1CacheBuf;
    TBuf<TPosition::VECCALC> sum2CacheBuf;
    TBuf<TPosition::VECCALC> sumRoundBuf;
    TBuf<TPosition::VECCALC> reduceSumTmpBuf;
    TQue<QuePosition::VECOUT, 1> outQueueSumPartial;
    // stage2 reduce buffer
    TQue<QuePosition::VECIN, 1> inQueueSum;
    TQue<QuePosition::VECOUT, 1> outQueueSum;
    TBuf<TPosition::VECCALC> sumTmpBuf;
    // stage3 buffer
    TQue<QuePosition::VECIN, 2> inQueueDy3;
    TQue<QuePosition::VECIN, 2> inQueueX3;
    TQue<QuePosition::VECOUT, 2> outQueueDx;
    TQue<QuePosition::VECIN, 1> inQueueGamma3;
    TBuf<TPosition::VECCALC> gammaF32Buf;
    // stage4 buffer（与stage1-3同模式：主类成员 + stageBufPool分配）
    TQue<QuePosition::VECIN, 2> inQueueChannel4;
    TQue<QuePosition::VECOUT, 2> outQueueReduce4;
    TBuf<TPosition::VECCALC> castTmpBuf4;
    TBuf<TPosition::VECCALC> foldTmpBuf4;
    TQue<QuePosition::VECIN, 3> inQueueChannel4M2;
    TQue<QuePosition::VECOUT, 2> outQueueReduce4M2;
    TBuf<TPosition::VECCALC> cacheBuf4M2;

    constexpr static int64_t ONE_BUFFER = 1;
    constexpr static int64_t DOUBLE_BUFFER = 2;
    constexpr static int64_t TRIPLE_BUFFER = 3;
    constexpr static int64_t CONST_ZERO = 0;
    constexpr static int64_t CONST_ONE = 1;
    constexpr static int64_t CONST_TWO = 2;
    constexpr static int64_t CONST_FOUR = 4;
    constexpr static int64_t CONST_SIXTY_THREE = 63;
};

// ============================ 统一搬运（softmax_v2_base样式） ============================
// CopyIn：1D连续搬入rowSize个元素
template <typename T, typename U>
template <typename V>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::CopyIn(const LocalTensor<V>& dstTensor,
                                                             const GlobalTensor<V>& srcTensor, const int64_t rowSize)
{
    // CopyIn
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = rowSize * sizeof(V);
    DataCopyPadExtParams<V> padParams;
    padParams.isPad = false;
    DataCopyPad(dstTensor, srcTensor, params, padParams);
}

// CopyIn：2D按行搬入rowSize行 x colSize列（GM行距srcStride、UB行距dstStride，单位元素）
template <typename T, typename U>
template <typename V>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::CopyIn(const LocalTensor<V>& dstTensor,
                                                             const GlobalTensor<V>& srcTensor, const int64_t rowSize,
                                                             const int64_t colSize, const int64_t dstStride,
                                                             const int64_t srcStride)
{
    // CopyIn
    DataCopyExtParams params;
    params.blockCount = rowSize;
    params.blockLen = colSize * sizeof(V);
    params.srcStride = srcStride * sizeof(V) - params.blockLen;
    params.dstStride = (dstStride * sizeof(V) -
                        Aligned(static_cast<int64_t>(params.blockLen), static_cast<int64_t>(BLOCK_BYTES))) /
                       BLOCK_BYTES;
    DataCopyPadExtParams<V> padParams;
    padParams.isPad = false;
    DataCopyPad(dstTensor, srcTensor, params, padParams);
}

// CopyOut：1D连续搬出rowSize个元素
template <typename T, typename U>
template <typename V>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::CopyOut(const GlobalTensor<V>& dstTensor,
                                                              const LocalTensor<V>& srcTensor, const int64_t rowSize)
{
    // CopyOut
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = rowSize * sizeof(V);
    DataCopyPad(dstTensor, srcTensor, params);
}

// CopyOut：2D按行搬出rowSize行 x colSize列（GM行距dstStride、UB行距srcStride，单位元素）
template <typename T, typename U>
template <typename V>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::CopyOut(const GlobalTensor<V>& dstTensor,
                                                              const LocalTensor<V>& srcTensor, const int64_t rowSize,
                                                              const int64_t colSize, const int64_t dstStride,
                                                              const int64_t srcStride)
{
    // CopyOut
    DataCopyExtParams params;
    params.blockCount = rowSize;
    params.blockLen = colSize * sizeof(V);
    params.dstStride = dstStride * sizeof(V) - params.blockLen;
    params.srcStride = (srcStride * sizeof(V) -
                        Aligned(static_cast<int64_t>(params.blockLen), static_cast<int64_t>(BLOCK_BYTES))) /
                       BLOCK_BYTES;
    DataCopyPad(dstTensor, srcTensor, params);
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

// CopyUB2UB（提取自LayerNormGradV3Base）：sum partial经outQue搬出前的UB内过渡
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::CopyUB2UB(const LocalTensor<float>& dstTensor,
                                                                const LocalTensor<float>& srcTensor,
                                                                const int64_t count)
{
    DataCopy(dstTensor, srcTensor,
             Aligned(static_cast<int64_t>(count), static_cast<int64_t>(BLOCK_BYTES / sizeof(float))));
}

// ============================ stage1 VF ============================
// Reg级全载：HW<=VL场景（common的VFComputeDbetaDs增加行pitch参数的副本，不动公共头）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::VFComputeDbetaDsRegFullLoad(
    const LocalTensor<T>& x, const LocalTensor<T>& dy, const LocalTensor<float>& dbeta,
    const LocalTensor<float>& dgamma, uint32_t eleNumPerC, uint32_t rowStride, uint32_t vecLen, uint16_t loopCount)
{
    __ubuf__ T* ubX = (__ubuf__ T*)x.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dy.GetPhyAddr();
    __ubuf__ float* ubDbeta = (__ubuf__ float*)dbeta.GetPhyAddr();
    __ubuf__ float* ubDgamma = (__ubuf__ float*)dgamma.GetPhyAddr();
    uint16_t repeatTimes = CeilDiv(eleNumPerC, vecLen);

    __VEC_SCOPE__
    {
        UnalignRegForLoad uSrcX;
        UnalignRegForLoad uSrcDy;
        RegTensor<float> vregDbeta;
        RegTensor<float> vregDgamma;
        RegTensor<float> tempDbeta;
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        for (uint16_t idx = 0; idx < loopCount; idx++) {
            MaskReg preg;
            uint32_t sreg = (uint32_t)eleNumPerC;
            uint32_t sregvl = (uint32_t)vecLen;
            uint32_t ubOffSet = idx * rowStride;
            MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
            __ubuf__ T* curUbX = ubX + ubOffSet;
            __ubuf__ T* curUbDy = ubDy + ubOffSet;
            Duplicate(vregDbeta, 0, pregAll);
            Duplicate(vregDgamma, 0, pregAll);
            LoadUnAlignPre(uSrcX, curUbX);
            LoadUnAlignPre(uSrcDy, curUbDy);
            for (uint16_t i = 0; i < (uint16_t)repeatTimes; ++i) {
                preg = UpdateMask<float>(sreg);
                LoadUnAlignOneTensor<T>(curUbX, vregX, uSrcX, preg, sregvl);
                LoadUnAlignOneTensor<T>(curUbDy, vregDy, uSrcDy, preg, sregvl);
                MulDstAdd(vregX, vregDy, vregDgamma, preg);
                Add(tempDbeta, vregDbeta, vregDy, preg);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDbeta, tempDbeta, preg);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDgamma, vregX, preg);
            }
            MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDbeta, pregAll);
            StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubDbeta + idx, vregDbeta, pregMerge);
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregDgamma, pregAll);
            StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubDgamma + idx, vregDgamma, pregMerge);
        }
    }
}

// UB级全载：HW>VL场景的乘x+二分折叠AR reduce一体（先乘法物化再折叠reduce，与c_full_load一致）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::VFComputeDbetaDsUBFullLoad(
    const LocalTensor<T>& x, const LocalTensor<T>& dy, const LocalTensor<float>& dbeta,
    const LocalTensor<float>& dgamma, const LocalTensor<float>& binaryTmp, const uint32_t outputOffset,
    const uint32_t curCNum, const uint32_t hw, const uint32_t rowStride, const uint32_t binaryQuotient,
    const uint32_t binaryK, const uint32_t binaryLastNum)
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
            uint32_t ubOffSet = cgIdx * rowStride;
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

// ============================ 总体 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGBaseInit()
{
    GET_TILING_DATA_MEMBER(GroupNormGradSplitCPerGTilingData, cPerGBase, baseTd, tilingDataAddr_);
    N = baseTd.N;
    stage2NGAlign = baseTd.NGAlign;
    C = baseTd.C;
    G = baseTd.G;
    CPerG = baseTd.CPerG;
    HxW = baseTd.HW;
    ubSize = static_cast<uint32_t>(baseTd.ubSize);
    dxIsRequire = (baseTd.dxIsRequire != 0);
    dgammaIsRequire = (baseTd.dgammaIsRequire != 0);
    dbetaIsRequire = (baseTd.dbetaIsRequire != 0);
    stage1UsedCoreNum = baseTd.stage1UsedCoreNum;
    stage2UsedCoreNum = baseTd.stage2UsedCoreNum;
    stage3UsedCoreNum = baseTd.stage3UsedCoreNum;
    NG = N * G;
    allEleNum = N * C * HxW;
    // base pool持有整个UB区域，供各stage pool共享
    pipe_->InitBufPool(baseBufPool, ubSize);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x,
                                                           GM_ADDR gamma, GM_ADDR dx, GM_ADDR dgamma, GM_ADDR dbeta,
                                                           GM_ADDR workspace, GM_ADDR tilingData, TPipe* pipeIn)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    pipe_ = pipeIn;
    curBlockIdx_ = GetBlockIdx();
    tilingDataAddr_ = tilingData;
    workspaceAddr_ = workspace;
    SplitCPerGBaseInit();

    dyInTensorGM.SetGlobalBuffer((__gm__ T*)dy, allEleNum);
    xInTensorGM.SetGlobalBuffer((__gm__ T*)x, allEleNum);
    dxOutTensorGM.SetGlobalBuffer((__gm__ T*)dx, allEleNum);
    meanInTensorGM.SetGlobalBuffer((__gm__ U*)mean, NG);
    rstdInTensorGM.SetGlobalBuffer((__gm__ U*)rstd, NG);
    gammaInTensorGM.SetGlobalBuffer((__gm__ U*)gamma, C);
    dgammaOutTensorGM.SetGlobalBuffer((__gm__ U*)dgamma, C);
    dbetaOutTensorGM.SetGlobalBuffer((__gm__ U*)dbeta, C);
    // workspace布局（float元素）：wsDs[NC] | wsDb[NC] | wsDgamma[NC]
    // | sum1Partial[used2*NGAlign] | sum2Partial[used2*NGAlign] | sum1[NGAlign] | sum2[NGAlign]
    // （sum段必须全核设置：stage3所在核可能未参与stage2，其LoadNgScalars也要读sum1/sum2）
    __gm__ float* wsBase = (__gm__ float*)workspaceAddr_;
    int64_t nc = N * C;
    dsWorkspaceGM.SetGlobalBuffer(wsBase, nc);
    dbWorkspaceGM.SetGlobalBuffer(wsBase + nc, nc);
    dgammaWorkspaceGM.SetGlobalBuffer(wsBase + 2 * nc, nc);
    int64_t used2Ng = static_cast<int64_t>(stage2UsedCoreNum) * stage2NGAlign;
    sum1PartialGM.SetGlobalBuffer(wsBase + 3 * nc, used2Ng);
    sum2PartialGM.SetGlobalBuffer(wsBase + 3 * nc + used2Ng, used2Ng);
    sum1GM.SetGlobalBuffer(wsBase + 3 * nc + 2 * used2Ng, stage2NGAlign);
    sum2GM.SetGlobalBuffer(wsBase + 3 * nc + 2 * used2Ng + stage2NGAlign, stage2NGAlign);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::Process()
{
    // stage1：reduce HW得ds/db（NC分核、HW全载）
    if (curBlockIdx_ < static_cast<int32_t>(stage1UsedCoreNum)) {
        SplitCPerGStage1Init();
        SplitCPerGStage1Process();
    }
    SyncAll();

    // stage2：NC reduce成NG（sum1/sum2）+ dgamma中间量
    // dx或dgamma计算才走stage2完整代码，否则跳过（切分等用同一套逻辑）；
    // SyncAll需全核参与，故置于核数判断之外（require开关为全核一致条件）
    if (dxIsRequire || dgammaIsRequire) {
        if (curBlockIdx_ < static_cast<int32_t>(stage2UsedCoreNum)) {
            SplitCPerGStage2Init();
            if (dxIsRequire) {
                SplitCPerGStage2Process();
            } else {
                SplitCPerGStage2DgammaOnlyProcess();
            }
        }
        SyncAll();
    }
    if (dxIsRequire) {
        if (curBlockIdx_ == 0) {
            SplitCPerGStage2OneCoreInit();
            SplitCPerGStage2OneCoreProcess();
        }
        SyncAll();
    }

    // stage3：计算dx（CperG切分数据块）
    if (dxIsRequire) {
        // stage3前置SyncAll（实测必要行为）：无此屏障时stage3首块搬入交付不完整（VEC_ERROR/
        // AIV error，e20与本轮A5实验两次复现）；stage2尾部SyncAll不可替代，推测其pipe drain
        // 时机差异是stage3首个MTE2搬入的必要前提，SyncAll需全核参与置于核数判断之外
        SyncAll();
        if (curBlockIdx_ < static_cast<int32_t>(stage3UsedCoreNum)) {
            SplitCPerGStage3Init();
            SplitCPerGStage3Process();
        }
    }

    // stage4：NC reduce成C（dgamma/dbeta），复用NlaseReduce（mode1/mode2）
    if (!dgammaIsRequire && !dbetaIsRequire) {
        return;
    }
    // 前置屏障：stage2/stage3的buffer/queue未释放（free/reset收敛在本stage的Init），需等
    // 全部搬出落地后才能进入pool reset，同时隔离相邻stage的MTE并发；SyncAll需全核参与
    // （require开关为全核一致条件）
    SyncAll();
    SplitCPerGStage4Init();
    if (nlaseReduce_.GetStage4Mode() == 1) {
        typename GroupNormGradNlaseReduceCommon<U>::Stage4Mode1Buffer buf1{inQueueChannel4, outQueueReduce4,
                                                                           castTmpBuf4, foldTmpBuf4};
        if (dgammaIsRequire) {
            nlaseReduce_.Process(dgammaWorkspaceGM, dgammaOutTensorGM, buf1);
        }
        if (dbetaIsRequire) {
            nlaseReduce_.Process(dbWorkspaceGM, dbetaOutTensorGM, buf1);
        }
    } else {
        typename GroupNormGradNlaseReduceCommon<U>::Stage4Mode2Buffer buf2{inQueueChannel4M2, outQueueReduce4M2,
                                                                           cacheBuf4M2};
        if (dgammaIsRequire) {
            nlaseReduce_.Process(dgammaWorkspaceGM, dgammaOutTensorGM, buf2);
        }
        if (dbetaIsRequire) {
            nlaseReduce_.Process(dbWorkspaceGM, dbetaOutTensorGM, buf2);
        }
    }
}

// ============================ stage1: reduce HW 得 ds/db ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage1Init()
{
    GET_TILING_DATA_MEMBER(GroupNormGradSplitCPerGTilingData, cPerGStage1, stage1Td, tilingDataAddr_);
    stage1Factor = stage1Td.stage1Factor;
    stage1HwAlign = stage1Td.stage1HwAlign;
    stage1BinaryQuotient = stage1Td.stage1BinaryAddQuotient;
    stage1BinaryK = stage1Td.stage1BinaryAddK;
    stage1BinaryLastNum = stage1Td.stage1BinaryAddLastNum;

    // 本核NC范围（perCore/tailCore仅此处使用，compute只感知loop/tail）
    uint32_t perCore = stage1Td.stage1PerCore;
    uint32_t tailCore = stage1Td.stage1TailCore;
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage1UsedCoreNum - 1));
    uint32_t currentStage1BlockFactor = isTailCore ? tailCore : perCore;
    currentStage1Loop = currentStage1BlockFactor / stage1Factor;
    currentStage1Tail = currentStage1BlockFactor % stage1Factor;
    // GM按本核NC起点offset，compute不感知核号
    int64_t ncOffset = static_cast<int64_t>(curBlockIdx_) * perCore;
    dyInTensorGMStage1.SetGlobalBuffer(dyInTensorGM.GetPhyAddr(ncOffset * HxW),
                                       static_cast<int64_t>(currentStage1BlockFactor) * HxW);
    xInTensorGMStage1.SetGlobalBuffer(xInTensorGM.GetPhyAddr(ncOffset * HxW),
                                      static_cast<int64_t>(currentStage1BlockFactor) * HxW);
    dsWorkspaceGMStage1.SetGlobalBuffer(dsWorkspaceGM.GetPhyAddr(ncOffset), currentStage1BlockFactor);
    dbWorkspaceGMStage1.SetGlobalBuffer(dbWorkspaceGM.GetPhyAddr(ncOffset), currentStage1BlockFactor);

    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    // dy/x单buffer字节数（按行pitch=HwAlign计，可由factor*HwAlign*sizeof(T)直接算出）
    uint32_t dyBufSize = stage1Factor * stage1HwAlign * sizeof(T);
    stageBufPool.InitBuffer(inQueueDy, DOUBLE_BUFFER, dyBufSize);
    stageBufPool.InitBuffer(inQueueX, DOUBLE_BUFFER, dyBufSize);
    stageBufPool.InitBuffer(outQueueDs, DOUBLE_BUFFER, stage1Factor * sizeof(float));
    stageBufPool.InitBuffer(outQueueDb, DOUBLE_BUFFER, stage1Factor * sizeof(float));
    stageBufPool.InitBuffer(binaryFoldBuf, stage1Td.stage1BinaryFoldSize);
}

// UB切分层：loop拆分主块/尾块并计算gm offset，单块交给Compute完整处理
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage1Process()
{
    LocalTensor<float> binaryTmp = binaryFoldBuf.Get<float>();
    int64_t loopCnt = currentStage1Loop + ((currentStage1Tail != 0) ? 1 : 0);
    for (int64_t ubLoopIdx = 0; ubLoopIdx < loopCnt; ubLoopIdx++) {
        int64_t curRows = (ubLoopIdx == currentStage1Loop && currentStage1Tail != 0) ? currentStage1Tail : stage1Factor;
        int64_t gmOffset = ubLoopIdx * stage1Factor * HxW;
        SplitCPerGStage1Compute(gmOffset, curRows, binaryTmp);
    }
}

// 单块计算：搬入stage1_factor x HW（dy与x，按行pitch=stage1HwAlign对齐搬入），
// 计算dy乘x基于AR reduce得到db和ds，再搬出到GM workspace
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage1Compute(int64_t gmOffset, int64_t curRows,
                                                                              const LocalTensor<float>& binaryTmp)
{
    uint32_t hw = static_cast<uint32_t>(HxW);
    LocalTensor<T> dyTensor = inQueueDy.AllocTensor<T>();
    CopyIn(dyTensor, dyInTensorGMStage1[gmOffset], curRows, hw, stage1HwAlign, hw);
    inQueueDy.EnQue(dyTensor);
    LocalTensor<T> xTensor = inQueueX.AllocTensor<T>();
    CopyIn(xTensor, xInTensorGMStage1[gmOffset], curRows, hw, stage1HwAlign, hw);
    inQueueX.EnQue(xTensor);
    dyTensor = inQueueDy.DeQue<T>();
    xTensor = inQueueX.DeQue<T>();

    LocalTensor<float> dsTensor = outQueueDs.AllocTensor<float>();
    LocalTensor<float> dbTensor = outQueueDb.AllocTensor<float>();
    // 计算dy乘x，基于AR reduce得到db和ds；两个VF覆盖全载HW的所有场景（b16搬入reg时cast到fp32）
    if (hw <= VecLen_) {
        VFComputeDbetaDsRegFullLoad(xTensor, dyTensor, dbTensor, dsTensor, hw, stage1HwAlign, VecLen_,
                                    static_cast<uint16_t>(curRows));
    } else {
        VFComputeDbetaDsUBFullLoad(xTensor, dyTensor, dbTensor, dsTensor, binaryTmp, 0, static_cast<uint32_t>(curRows),
                                   hw, stage1HwAlign, stage1BinaryQuotient, stage1BinaryK, stage1BinaryLastNum);
    }
    inQueueDy.FreeTensor(dyTensor);
    inQueueX.FreeTensor(xTensor);
    outQueueDs.EnQue(dsTensor);
    outQueueDb.EnQue(dbTensor);
    dsTensor = outQueueDs.DeQue<float>();
    dbTensor = outQueueDb.DeQue<float>();
    // 把db和ds搬出到GM workspace上
    int64_t outOffset = gmOffset / HxW;
    CopyOut(dsWorkspaceGMStage1[outOffset], dsTensor, curRows);
    CopyOut(dbWorkspaceGMStage1[outOffset], dbTensor, curRows);
    outQueueDs.FreeTensor(dsTensor);
    outQueueDb.FreeTensor(dbTensor);
}

// ============================ stage2: NC reduce成NG + dgamma中间量 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage2Init()
{
    GET_TILING_DATA_MEMBER(GroupNormGradSplitCPerGTilingData, cPerGStage2, stage2Td, tilingDataAddr_);
    stage2Factor = stage2Td.stage2Factor;
    stage2FactorAlign = stage2Td.stage2FactorAlign;
    stage2CacheBufferCount = stage2Td.stage2CacheBufferCount;

    // 本核CperG范围（perCore/tailCore仅此处使用，compute只感知loop/tail）
    uint32_t perCore = stage2Td.stage2PerCore;
    uint32_t tailCore = stage2Td.stage2TailCore;
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage2UsedCoreNum - 1));
    int64_t currentStage2BlockFactor = isTailCore ? static_cast<int64_t>(tailCore) : static_cast<int64_t>(perCore);
    currentStage2Loop = currentStage2BlockFactor / stage2Factor;
    currentStage2Tail = currentStage2BlockFactor % stage2Factor;
    // basicBlock: 二分累加的主块轮数; resultCacheID: 二分树最终结果所在cache层
    basicBlockLoop = isTailCore ? static_cast<int64_t>(stage2Td.stage2TailCoreBasicBlock) :
                                  static_cast<int64_t>(stage2Td.stage2MainCoreBasicBlock);
    resultCacheID = isTailCore ? static_cast<int64_t>(stage2Td.stage2TailResultCacheId) :
                                 static_cast<int64_t>(stage2Td.stage2MainResultCacheId);
    mainFoldCount = currentStage2Loop - basicBlockLoop;

    // GM按本核CperG起点offset（GM行pitch仍为CperG），compute不感知核号
    int64_t cBase = static_cast<int64_t>(curBlockIdx_) * perCore;
    int64_t wsLen = (NG - 1) * CPerG + currentStage2BlockFactor;
    dsWorkspaceGMStage2.SetGlobalBuffer(dsWorkspaceGM.GetPhyAddr(cBase), wsLen);
    dbWorkspaceGMStage2.SetGlobalBuffer(dbWorkspaceGM.GetPhyAddr(cBase), wsLen);
    dgammaWorkspaceGMStage2.SetGlobalBuffer(dgammaWorkspaceGM.GetPhyAddr(cBase), wsLen);
    gammaInTensorGMStage2.SetGlobalBuffer(gammaInTensorGM.GetPhyAddr(cBase),
                                          (G - 1) * CPerG + currentStage2BlockFactor);
    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    uint32_t blkBytes = static_cast<uint32_t>(NG) * stage2FactorAlign * sizeof(float);
    stageBufPool.InitBuffer(inQueueDs, TRIPLE_BUFFER, blkBytes);
    stageBufPool.InitBuffer(inQueueDb, TRIPLE_BUFFER, blkBytes);
    stageBufPool.InitBuffer(inQueueGamma, DOUBLE_BUFFER, static_cast<uint32_t>(G) * stage2FactorAlign * sizeof(U));
    if (dgammaIsRequire) {
        stageBufPool.InitBuffer(outQueueDgamma, DOUBLE_BUFFER, blkBytes);
    }
    stageBufPool.InitBuffer(inQueueMean, ONE_BUFFER, stage2NGAlign * sizeof(U));
    stageBufPool.InitBuffer(inQueueRstd, ONE_BUFFER, stage2NGAlign * sizeof(U));
    if constexpr (!IsSameType<U, float>::value) {
        // b16的mean/rstd cast目标
        stageBufPool.InitBuffer(meanBuf, stage2NGAlign * sizeof(float));
        stageBufPool.InitBuffer(rstdBuf, stage2NGAlign * sizeof(float));
    }
    if (dxIsRequire) {
        stageBufPool.InitBuffer(sum1CacheBuf, stage2CacheBufferCount * stage2NGAlign * sizeof(float));
        stageBufPool.InitBuffer(sum2CacheBuf, stage2CacheBufferCount * stage2NGAlign * sizeof(float));
        stageBufPool.InitBuffer(sumRoundBuf, stage2NGAlign * sizeof(float));
        stageBufPool.InitBuffer(reduceSumTmpBuf, static_cast<uint32_t>(NG) * stage2FactorAlign * sizeof(float));
        stageBufPool.InitBuffer(outQueueSumPartial, ONE_BUFFER, stage2NGAlign * sizeof(float));
    }

    // mean/rstd完整搬入（Que管理MTE2->V同步，buffer按NGAlign计以吸收32B块对齐写；b16先搬入再cast）
    LocalTensor<U> meanU = inQueueMean.AllocTensor<U>();
    CopyIn(meanU, meanInTensorGM, NG);
    inQueueMean.EnQue(meanU);
    meanU = inQueueMean.DeQue<U>();
    LocalTensor<U> rstdU = inQueueRstd.AllocTensor<U>();
    CopyIn(rstdU, rstdInTensorGM, NG);
    inQueueRstd.EnQue(rstdU);
    rstdU = inQueueRstd.DeQue<U>();
    if constexpr (IsSameType<U, float>::value) {
        meanTensor = meanU;
        rstdTensor = rstdU;
    } else {
        meanTensor = meanBuf.Get<float>();
        rstdTensor = rstdBuf.Get<float>();
        CastToFp32From(meanTensor, meanU, NG);
        CastToFp32From(rstdTensor, rstdU, NG);
    }

    if (dxIsRequire) {
        // 清零每轮AR reduce结果（含NG对齐pad；pad参与跨核RA reduce，未清零的UB残留会使RA reduce异常）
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

// [NG][curFactor]块搬入：ds/db必搬入，gamma仅dx路径搬入（统一CopyIn，UB行pitch=stage2FactorAlign）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage2CopyInBlock(int64_t cOff, int64_t curFactor,
                                                                                  LocalTensor<float>& dsBlk,
                                                                                  LocalTensor<float>& dbBlk,
                                                                                  LocalTensor<U>& gammaBlk)
{
    dsBlk = inQueueDs.AllocTensor<float>();
    CopyIn(dsBlk, dsWorkspaceGMStage2[cOff], NG, curFactor, stage2FactorAlign, CPerG);
    inQueueDs.EnQue(dsBlk);
    dbBlk = inQueueDb.AllocTensor<float>();
    CopyIn(dbBlk, dbWorkspaceGMStage2[cOff], NG, curFactor, stage2FactorAlign, CPerG);
    inQueueDb.EnQue(dbBlk);
    if (dxIsRequire) {
        gammaBlk = inQueueGamma.AllocTensor<U>();
        CopyIn(gammaBlk, gammaInTensorGMStage2[cOff], G, curFactor, stage2FactorAlign, CPerG);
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
    __ubuf__ float* ubMean = (__ubuf__ float*)meanTensor.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdTensor.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((curFactor + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregDs;
        RegTensor<float> vregDb;
        RegTensor<float> vregT;
        RegTensor<float> meanReg;
        RegTensor<float> rstdReg;
        for (uint16_t r = 0; r < static_cast<uint16_t>(NG); r++) {
            __ubuf__ float* rowDs = ubDs + r * stage2FactorAlign;
            __ubuf__ float* rowDb = ubDb + r * stage2FactorAlign;
            __ubuf__ float* rowOut = ubOut + r * stage2FactorAlign;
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

// dgamma中间量计算+搬出（dx路径内联使用，也供dgamma-only路径使用）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage2ComputeDgammaOut(int64_t cOff, int64_t curFactor,
                                                                                       const LocalTensor<float>& dsBlk,
                                                                                       const LocalTensor<float>& dbBlk)
{
    LocalTensor<float> dgammaOut = outQueueDgamma.AllocTensor<float>();
    ComputeDgammaPartial(dsBlk, dbBlk, dgammaOut, static_cast<uint32_t>(curFactor));
    outQueueDgamma.EnQue(dgammaOut);
    dgammaOut = outQueueDgamma.DeQue<float>();
    // GM行pitch为CperG，多行一次搬出
    CopyOut(dgammaWorkspaceGMStage2[cOff], dgammaOut, NG, curFactor, CPerG, stage2FactorAlign);
    outQueueDgamma.FreeTensor(dgammaOut);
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
            __ubuf__ U* rowGamma = ubGamma + g * stage2FactorAlign;
            for (uint16_t n = 0; n < static_cast<uint16_t>(N); n++) {
                uint32_t r = static_cast<uint32_t>(n) * static_cast<uint32_t>(G) + g;
                __ubuf__ float* rowBlk = ubBlk + r * stage2FactorAlign;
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

// sum partial经outQue搬出（CopyUB2UB过渡到Que tensor，EnQue/DeQue管理V->MTE3同步）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage2CopyOutPartial(
    const GlobalTensor<float>& partialGM, const LocalTensor<float>& cacheTensor)
{
    LocalTensor<float> outT = outQueueSumPartial.AllocTensor<float>();
    CopyUB2UB(outT, cacheTensor, stage2NGAlign);
    outQueueSumPartial.EnQue(outT);
    outT = outQueueSumPartial.DeQue<float>();
    CopyOut(partialGM, outT, stage2NGAlign);
    outQueueSumPartial.FreeTensor(outT);
}

// UB切分层：持久化tensor申请、loop与gm offset计算，单块（含配对折叠块）交给Compute完整处理
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage2Process()
{
    // 持久化tensor（sumRound无需预清0：UpdateCache为覆盖写，pad区不参与有效结果）
    LocalTensor<float> sumRound = sumRoundBuf.Get<float>();
    LocalTensor<float> sum1Cache = sum1CacheBuf.Get<float>();
    LocalTensor<float> sum2Cache = sum2CacheBuf.Get<float>();
    LocalTensor<float> reduceSumTmp = reduceSumTmpBuf.Get<float>();
    int64_t loopCnt = (basicBlockLoop != 0) ? basicBlockLoop : 1;
    int64_t curFactor = (currentStage2Loop != 0) ? stage2Factor : currentStage2Tail;
    for (int64_t ubLoopIdx = 0; ubLoopIdx < loopCnt; ubLoopIdx++) {
        int64_t cOff = ubLoopIdx * stage2Factor;
        SplitCPerGStage2Compute(cOff, curFactor, ubLoopIdx, sumRound, sum1Cache, sum2Cache, reduceSumTmp);
    }
    // 搬出二分树最终累加值到GM（outQue管理同步）
    int64_t partialOff = static_cast<int64_t>(curBlockIdx_) * stage2NGAlign;
    SplitCPerGStage2CopyOutPartial(sum1PartialGM[partialOff], sum1Cache[resultCacheID * stage2NGAlign]);
    SplitCPerGStage2CopyOutPartial(sum2PartialGM[partialOff], sum2Cache[resultCacheID * stage2NGAlign]);
}

// 单块计算：[NG][curFactor]主块+配对折叠块的完整处理（dgamma中间量、乘gamma、AR reduce、UpdataCache）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage2Compute(
    int64_t cOff, int64_t curFactor, int64_t ubLoopIdx, const LocalTensor<float>& sumRound,
    const LocalTensor<float>& sum1Cache, const LocalTensor<float>& sum2Cache, const LocalTensor<float>& reduceSumTmp)
{
    LocalTensor<float> dsMain;
    LocalTensor<float> dbMain;
    LocalTensor<U> gammaMain;
    SplitCPerGStage2CopyInBlock(cOff, curFactor, dsMain, dbMain, gammaMain);
    if (dgammaIsRequire) {
        // dgamma中间量：用原始ds/db先行计算搬出
        SplitCPerGStage2ComputeDgammaOut(cOff, curFactor, dsMain, dbMain);
    }
    // 计算(ds x gamma)和(db x gamma)（原地物化乘积）
    MulBlockByGamma(dsMain, gammaMain, static_cast<uint32_t>(curFactor));
    MulBlockByGamma(dbMain, gammaMain, static_cast<uint32_t>(curFactor));
    // 折叠块相同方案计算，并逐元素加到主块上
    bool hasFold = (basicBlockLoop != 0) &&
                   ((ubLoopIdx < mainFoldCount) ||
                    (ubLoopIdx == mainFoldCount && currentStage2Tail > 0 && currentStage2Loop != 0));
    if (hasFold) {
        int64_t foldFactor = (ubLoopIdx < mainFoldCount) ? stage2Factor : currentStage2Tail;
        int64_t foldCOff = (ubLoopIdx + basicBlockLoop) * stage2Factor;
        LocalTensor<float> dsFold;
        LocalTensor<float> dbFold;
        LocalTensor<U> gammaFold;
        SplitCPerGStage2CopyInBlock(foldCOff, foldFactor, dsFold, dbFold, gammaFold);
        if (dgammaIsRequire) {
            SplitCPerGStage2ComputeDgammaOut(foldCOff, foldFactor, dsFold, dbFold);
        }
        MulBlockByGamma(dsFold, gammaFold, static_cast<uint32_t>(foldFactor));
        MulBlockByGamma(dbFold, gammaFold, static_cast<uint32_t>(foldFactor));
        VectorAdd(dsMain, dsMain, dsFold, NG, foldFactor, stage2FactorAlign);
        VectorAdd(dbMain, dbMain, dbFold, NG, foldFactor, stage2FactorAlign);
        inQueueDs.FreeTensor(dsFold);
        inQueueDb.FreeTensor(dbFold);
        inQueueGamma.FreeTensor(gammaFold);
    }
    // AR reduce NG x curFactor 得NG，UpdataCache更新最新累加值
    LastReduceSum(sumRound, dsMain, reduceSumTmp, NG, curFactor, stage2FactorAlign);
    UpdateCache(sum1Cache, sumRound, GetCacheId(ubLoopIdx), stage2NGAlign, stage2NGAlign);
    LastReduceSum(sumRound, dbMain, reduceSumTmp, NG, curFactor, stage2FactorAlign);
    UpdateCache(sum2Cache, sumRound, GetCacheId(ubLoopIdx), stage2NGAlign, stage2NGAlign);
    inQueueDs.FreeTensor(dsMain);
    inQueueDb.FreeTensor(dbMain);
    inQueueGamma.FreeTensor(gammaMain);
}

// dgamma-only路径的UB切分层：loop与gm offset计算，单块交给Compute完整处理
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage2DgammaOnlyProcess()
{
    int64_t loopCnt = (basicBlockLoop != 0) ? basicBlockLoop : 1;
    int64_t curFactor = (currentStage2Loop != 0) ? stage2Factor : currentStage2Tail;
    for (int64_t ubLoopIdx = 0; ubLoopIdx < loopCnt; ubLoopIdx++) {
        int64_t cOff = ubLoopIdx * stage2Factor;
        SplitCPerGStage2DgammaCompute(cOff, curFactor, ubLoopIdx);
    }
}

// dgamma-only路径单块计算：只计算dgamma中间量并搬出（不搬gamma、不做sum累加）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage2DgammaCompute(int64_t cOff, int64_t curFactor,
                                                                                    int64_t ubLoopIdx)
{
    LocalTensor<float> dsMain;
    LocalTensor<float> dbMain;
    LocalTensor<U> gammaMain; // dgamma路径不搬gamma，仅占位
    SplitCPerGStage2CopyInBlock(cOff, curFactor, dsMain, dbMain, gammaMain);
    SplitCPerGStage2ComputeDgammaOut(cOff, curFactor, dsMain, dbMain);
    bool hasFold = (basicBlockLoop != 0) &&
                   ((ubLoopIdx < mainFoldCount) ||
                    (ubLoopIdx == mainFoldCount && currentStage2Tail > 0 && currentStage2Loop != 0));
    if (hasFold) {
        int64_t foldFactor = (ubLoopIdx < mainFoldCount) ? stage2Factor : currentStage2Tail;
        int64_t foldCOff = (ubLoopIdx + basicBlockLoop) * stage2Factor;
        LocalTensor<float> dsFold;
        LocalTensor<float> dbFold;
        LocalTensor<U> gammaFold;
        SplitCPerGStage2CopyInBlock(foldCOff, foldFactor, dsFold, dbFold, gammaFold);
        SplitCPerGStage2ComputeDgammaOut(foldCOff, foldFactor, dsFold, dbFold);
        inQueueDs.FreeTensor(dsFold);
        inQueueDb.FreeTensor(dbFold);
    }
    inQueueDs.FreeTensor(dsMain);
    inQueueDb.FreeTensor(dbMain);
}

// 第二阶段reduce的buffer：core 0搬入[used2][NGAlign]并做跨核RA reduce
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage2OneCoreInit()
{
    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    uint32_t totalBytes = stage2UsedCoreNum * stage2NGAlign * sizeof(float);
    stageBufPool.InitBuffer(inQueueSum, ONE_BUFFER, totalBytes);
    stageBufPool.InitBuffer(outQueueSum, ONE_BUFFER, stage2NGAlign * sizeof(float));
    stageBufPool.InitBuffer(sumTmpBuf, totalBytes);
}

// 单核reduce：sum1/sum2两个partial分别跨核RA reduce并写回GM
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage2OneCoreProcess()
{
    SplitCPerGStage2ReduceSum(sum1PartialGM, sum1GM);
    SplitCPerGStage2ReduceSum(sum2PartialGM, sum2GM);
}

// 单个sum的跨核RA reduce并写回GM（partial与结果GM由参数传入）
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage2ReduceSum(const GlobalTensor<float>& partialGM,
                                                                                GlobalTensor<float>& resultGM)
{
    LocalTensor<float> inT = inQueueSum.AllocTensor<float>();
    CopyIn(inT, partialGM, static_cast<int64_t>(stage2UsedCoreNum) * stage2NGAlign);
    inQueueSum.EnQue(inT);
    inT = inQueueSum.DeQue<float>();
    LocalTensor<float> dstT = outQueueSum.AllocTensor<float>();
    LocalTensor<float> tmpT = sumTmpBuf.Get<float>();
    NlastReduceSum(dstT, inT, tmpT, stage2UsedCoreNum, stage2NGAlign, stage2NGAlign);
    inQueueSum.FreeTensor(inT);
    outQueueSum.EnQue(dstT);
    dstT = outQueueSum.DeQue<float>();
    // 结果搬运到GM上
    CopyOut(resultGM, dstT, stage2NGAlign);
    outQueueSum.FreeTensor(dstT);
}

// ============================ stage3: 计算dx ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage3Init()
{
    GET_TILING_DATA_MEMBER(GroupNormGradSplitCPerGTilingData, cPerGStage3, stage3Td, tilingDataAddr_);
    stage3Factor = stage3Td.stage3Factor;
    stage3HwAlign = stage3Td.stage3HwAlign;
    // 每G的数据块数与尾块C数（compute只感知块序号与shape）
    stage3BlocksPerG = CeilDiv(CPerG, static_cast<int64_t>(stage3Factor));
    stage3TailC = CPerG % stage3Factor;

    // 本核数据块范围（perCore/tailCore仅此处使用，compute不感知核号）
    uint32_t perCore = stage3Td.stage3PerCore;
    uint32_t tailCore = stage3Td.stage3TailCore;
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage3UsedCoreNum - 1));
    currentStage3Loop = isTailCore ? static_cast<int64_t>(tailCore) : static_cast<int64_t>(perCore);
    currentStage3TileStart = static_cast<int64_t>(curBlockIdx_) * perCore;

    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    // 行pitch为stage3HwAlign（行首32B对齐），buffer大小由factor*HwAlign*sizeof(T)直接算出
    uint32_t dxBufSize = stage3Factor * stage3HwAlign * sizeof(T);
    stageBufPool.InitBuffer(inQueueDy3, DOUBLE_BUFFER, dxBufSize);
    stageBufPool.InitBuffer(inQueueX3, DOUBLE_BUFFER, dxBufSize);
    stageBufPool.InitBuffer(outQueueDx, DOUBLE_BUFFER, dxBufSize);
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

// UB切分层：loop数据块、ng变化才重载标量、计算本核GM视图offset，单块交给Compute完整处理
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage3Process()
{
    int64_t lastNg = -1;
    float rstdScalar = 0.0f;
    float c2 = 0.0f;
    float c3 = 0.0f;
    for (int64_t ubLoopIdx = 0; ubLoopIdx < currentStage3Loop; ubLoopIdx++) {
        int64_t tile = currentStage3TileStart + ubLoopIdx;
        int64_t ng = tile / stage3BlocksPerG;
        int64_t blkIdx = tile % stage3BlocksPerG;
        int64_t curC = (blkIdx == stage3BlocksPerG - 1 && stage3TailC != 0) ? stage3TailC : stage3Factor;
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
        SplitCPerGStage3Compute(gmBase, c0, curC, rstdScalar, c2, c3);
    }
}

// 单块计算：gamma搬入cast + dy/x按行pitch对齐搬入 + ComputeDxRows + dx多行整块搬出
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage3Compute(int64_t gmBase, int64_t c0, int64_t curC,
                                                                              float rstdScalar, float c2, float c3)
{
    uint32_t hw = static_cast<uint32_t>(HxW);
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
    // 搬入stage3_factor,H,W的数据(dy和x，按行pitch=stage3HwAlign对齐搬入)
    LocalTensor<T> dyTensor = inQueueDy3.AllocTensor<T>();
    CopyIn(dyTensor, dyInTensorGM[gmBase], curC, hw, stage3HwAlign, hw);
    inQueueDy3.EnQue(dyTensor);
    LocalTensor<T> xTensor = inQueueX3.AllocTensor<T>();
    CopyIn(xTensor, xInTensorGM[gmBase], curC, hw, stage3HwAlign, hw);
    inQueueX3.EnQue(xTensor);
    dyTensor = inQueueDy3.DeQue<T>();
    xTensor = inQueueX3.DeQue<T>();
    // 按element wise+broadcast计算出dx
    LocalTensor<T> dxTensor = outQueueDx.AllocTensor<T>();
    ComputeDxRows(dxTensor, dyTensor, xTensor, gammaF32, static_cast<uint32_t>(curC), hw, stage3HwAlign, rstdScalar, c2,
                  c3);
    inQueueDy3.FreeTensor(dyTensor);
    inQueueX3.FreeTensor(xTensor);
    outQueueDx.EnQue(dxTensor);
    dxTensor = outQueueDx.DeQue<T>();
    // 搬出stage3_factor,H,W到gm（多行一次搬出：UB行pitch=HwAlign即srcStride=0，GM行连续即dstStride=0）
    CopyOut(dxOutTensorGM[gmBase], dxTensor, curC, hw, hw, stage3HwAlign);
    outQueueDx.FreeTensor(dxTensor);
    inQueueGamma3.FreeTensor(gammaU);
}

// ============================ stage4: NC reduce成C（dgamma/dbeta） ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradSplitCPerG<T, U>::SplitCPerGStage4Init()
{
    GET_TILING_DATA_MEMBER(GroupNormGradSplitCPerGTilingData, raReduceCommon, stage4Td, tilingDataAddr_);
    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    nlaseReduce_.Init(&stage4Td, C);
    if (nlaseReduce_.GetStage4Mode() == 1) {
        // mode1 buffer（复制自InitStage2Mode1Buffer）
        uint32_t cFactorAlign = (((nlaseReduce_.GetCFactor() * sizeof(U) + BLOCK_BYTES - 1) / BLOCK_BYTES) *
                                 BLOCK_BYTES) /
                                sizeof(U);
        uint32_t tempSize = static_cast<uint32_t>((static_cast<int64_t>(nlaseReduce_.GetReduceNCnt()) + 7) / 8) *
                            cFactorAlign * sizeof(float);
        stageBufPool.InitBuffer(outQueueReduce4, DOUBLE_BUFFER, cFactorAlign * sizeof(U));
        stageBufPool.InitBuffer(inQueueChannel4, DOUBLE_BUFFER,
                                (nlaseReduce_.GetReduceNCnt() + 1) * cFactorAlign * sizeof(float));
        if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
            stageBufPool.InitBuffer(castTmpBuf4, cFactorAlign * sizeof(float));
        }
        if (nlaseReduce_.GetReduceNCnt() > 8) {
            stageBufPool.InitBuffer(foldTmpBuf4, tempSize);
        }
    } else {
        // mode2 buffer（复制自InitStage2Mode2Buffer）
        stageBufPool.InitBuffer(inQueueChannel4M2, TRIPLE_BUFFER,
                                nlaseReduce_.GetNFactorMode2() * nlaseReduce_.GetCFactorMode2() * sizeof(float));
        stageBufPool.InitBuffer(outQueueReduce4M2, DOUBLE_BUFFER, nlaseReduce_.GetCFactorMode2() * sizeof(U));
        stageBufPool.InitBuffer(cacheBuf4M2,
                                nlaseReduce_.GetCacheBufferCount() * nlaseReduce_.GetCFactorMode2() * sizeof(float));
    }
}
} // namespace GroupNormGrad
#endif // GROUP_NORM_GRAD_SPLIT_C_PER_G_H
