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
 * \file conv_bp_sub_func_deterministic_calculate.h
 * \brief
 */

#ifndef CONV3D_BP_FILTER_SUB_FUNC_DETERMINISTIC_CALCULATE_H
#define CONV3D_BP_FILTER_SUB_FUNC_DETERMINISTIC_CALCULATE_H
#include "conv_bp_sub_func_deterministic_common.h"

namespace ConvolutionBackpropFunc {
template <class Intf>
static __aicore__ inline bool GetIsNeedAddFlag(Intf* self, const uint64_t coreAddCnt,
                                               const uint64_t coreRelatedIndexTotal)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if (GetIsLastPieceOut(self, coreAddCnt, coreRelatedIndexTotal)) {
        return false;
    }

    uint64_t coreRelatedIndex = coreRelatedIndexTotal - self->ctx.coreStartIndexTotal_;
    // // CV 1:2, 需按cl0Pbuffer>1和等于1的场景判断提前退出条件
    bool needAddFlag = (self->ctx.tiling_->cl0Pbuffer > 1 && coreRelatedIndex < self->ctx.deterAddCoreNum_) ||
                       (self->ctx.tiling_->cl0Pbuffer == 1 && (((coreRelatedIndex <= self->ctx.deterAddCoreNum_) &&
                                                                self->ctx.subCoreInx_ >= RELATED_CORE_NUM) ||
                                                               ((coreRelatedIndex < self->ctx.deterAddCoreNum_) &&
                                                                self->ctx.subCoreInx_ < RELATED_CORE_NUM)));
    return needAddFlag;
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    // CV 1:1, 只需判断被累加核超过累加核数量
    uint64_t coreRelatedIndex = coreRelatedIndexTotal - self->ctx.coreStartIndexTotal_;
    return (coreRelatedIndex < self->ctx.deterAddCoreNum_);
#endif
}

template <class Intf>
static __aicore__ inline uint64_t GetRelatedCore(Intf* self, const uint64_t coreAddCnt)
{
    uint64_t coreIndexTotal = self->ctx.coreStartIndexTotal_ + self->ctx.deterAddCoreIndex_;
    uint64_t coreRelatedIndexTotal = 0;
    uint64_t doublecoreAddCnt = (coreAddCnt << 1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if (self->ctx.tiling_->cl0Pbuffer > 1) {
        // pingpong模式下：单次输出2个vec核
        // 首层累加: ping，奇数vec核继续累加，偶数vec核提前输出; pong，偶数vec核继续累加，奇数vec核提前输出。
        //          首层为同一个cube核对应的vec核累加
        // 非首层累加: 二叉累加向后寻找对应的计算核
        if (self->ctx.deterAddCoreIndex_ % doublecoreAddCnt == 0) {
            coreRelatedIndexTotal = coreIndexTotal + coreAddCnt;
        } else {
            coreRelatedIndexTotal = coreIndexTotal - coreAddCnt;
        }
    } else {
        // 非pingpong模式下，4个vec核同时输出
        // 按照4个核为基准，向前或者向后寻找对应的累加核
        if ((coreAddCnt == 1 && self->ctx.deterAddCoreIndex_ % doublecoreAddCnt == 0) ||
            (coreAddCnt != 1 && (self->ctx.deterAddCoreIndex_ >> 1) % coreAddCnt == 0)) {
            coreRelatedIndexTotal = coreIndexTotal + coreAddCnt;
        } else if ((coreAddCnt == 1 && self->ctx.deterAddCoreIndex_ % doublecoreAddCnt != 0) ||
                   (coreAddCnt != 1 && (self->ctx.deterAddCoreIndex_ >> 1) % coreAddCnt != 0)) {
            coreRelatedIndexTotal = coreIndexTotal - coreAddCnt;
        }
    }
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    // CV1:1无需根据cl0Pbuffer区分切块
    // 首层累加: 首层为同一个cube核对应的vec核累加
    // 非首层累加: 二叉累加向后寻找对应的计算核
    if (self->ctx.deterAddCoreIndex_ % doublecoreAddCnt == 0) {
        coreRelatedIndexTotal = coreIndexTotal + coreAddCnt;
    } else {
        coreRelatedIndexTotal = coreIndexTotal - coreAddCnt;
    }
#endif
    return coreRelatedIndexTotal;
}

template <class Intf>
static __aicore__ inline void VecAddFunc(Intf* self, const GlobalTensor<typename Intf::DstT>& userGm,
                                         const uint64_t coreAddCnt, uint64_t& coreRelatedIndexTotal,
                                         DeterMinisticShape& deterShape)
{
    auto vecMiddleBuf = self->ctx.vecBuf_.template GetWithOffset<float>(VECTOR_UB_SIZE_HALF >> FLOAT_SHIFT_SIZE,
                                                                        VECTOR_UB_SIZE_HALF);

    coreRelatedIndexTotal = GetRelatedCore(self, coreAddCnt);
    bool needAddFlag = GetIsNeedAddFlag(self, coreAddCnt, coreRelatedIndexTotal);

    DataCopyParams intriParams;
    intriParams.blockCount = 1;
    intriParams.blockLen = Ceil(deterShape.mnSize[self->ctx.subCoreInx_] * sizeof(typename Intf::DstT),
                                AscendC::ONE_BLOCK_SIZE);
    intriParams.srcStride = 0;
    intriParams.dstStride = 0;

    if (coreAddCnt == 1) { // 从CubeGm中读取数据
        uint64_t coreIndexTotal = self->ctx.coreStartIndexTotal_ + self->ctx.deterAddCoreIndex_; // 当前核的索引
        uint64_t addCoreRdGmAddr1 = coreIndexTotal * CUBE_WORKSPACE + deterShape.addrOffset[self->ctx.subCoreInx_];
        DataCopy(self->ctx.vecOutBuf_, userGm[addCoreRdGmAddr1], intriParams);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        if (GetIsLastPieceOut(self, coreAddCnt, coreRelatedIndexTotal)) {
            uint64_t addCoreRdGmAddr2 = coreIndexTotal * CUBE_WORKSPACE +
                                        deterShape.addrOffset[self->ctx.subCoreInx_ + RELATED_CORE_NUM];
            DataCopy(vecMiddleBuf, userGm[addCoreRdGmAddr2], intriParams);
        }
#endif
        if (needAddFlag) {
            uint64_t addCoreRdGmAddr2 = coreRelatedIndexTotal * CUBE_WORKSPACE +
                                        deterShape.addrOffset[self->ctx.subCoreInx_];
            DataCopy(vecMiddleBuf, userGm[addCoreRdGmAddr2], intriParams);
        }
    } else { // vec核读取数据并累加
        if (needAddFlag) {
            uint64_t addCoreRdGmAddr = GetRdGmAddr(self, coreRelatedIndexTotal, deterShape);
            PipeBarrier<PIPE_MTE2>();
            DataCopy(vecMiddleBuf, userGm[addCoreRdGmAddr], intriParams);
        }
    }

    if (needAddFlag) {
        event_t eventIdMte2ToVec = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToVec);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToVec);

        Add<float>(self->ctx.vecOutBuf_[0], self->ctx.vecOutBuf_[0], vecMiddleBuf[0],
                   deterShape.mnSize[self->ctx.subCoreInx_]);
    } else {
        // 无需累加且只需要输出数据
        event_t eventIdMte2ToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
        SetFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);
        WaitFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);
    }
}

// 确定性累加分块流水版本: 将本核/被累加核数据切成两块, 尾块的MTE2搬入、首块的Add与首块的MTE3写回三段重叠执行;
// 仅处理needAddFlag为true的常规路径, needAddFlag为false的路径(含3510直通核)仍走VecAddFunc原路径
template <class Intf>
static __aicore__ inline void VecAddFuncDoubleBuf(Intf* self, const GlobalTensor<typename Intf::DstT>& userGm,
                                                  const uint64_t coreAddCnt, const uint64_t coreRelatedIndexTotal,
                                                  const bool writePartial, DeterMinisticShape& deterShape,
                                                  const DeterAddEvent& addEvent)
{
    auto vecMiddleBuf = self->ctx.vecBuf_.template GetWithOffset<float>(VECTOR_UB_SIZE_HALF >> FLOAT_SHIFT_SIZE,
                                                                        VECTOR_UB_SIZE_HALF);
    const uint64_t mnSize = deterShape.mnSize[self->ctx.subCoreInx_];
    // 两块流水切分: 首块32B(8个float)对齐, 数据量不足16个元素时退化为单块
    constexpr uint64_t chunkAlign = AscendC::ONE_BLOCK_SIZE / sizeof(float);
    const uint64_t chunkSize = (mnSize >= (chunkAlign << 1)) ? (((mnSize >> 1) / chunkAlign) * chunkAlign) : 0;
    const uint64_t firstSize = (chunkSize == 0) ? mnSize : chunkSize;
    const uint64_t tailSize = mnSize - firstSize;

    DataCopyParams chunkParams0;
    DataCopyParams chunkParams1;
    chunkParams0.blockCount = 1;
    chunkParams1.blockCount = 1;
    chunkParams0.srcStride = 0;
    chunkParams1.srcStride = 0;
    chunkParams0.dstStride = 0;
    chunkParams1.dstStride = 0;
    chunkParams0.blockLen = Ceil(firstSize * sizeof(typename Intf::DstT), AscendC::ONE_BLOCK_SIZE);
    chunkParams1.blockLen = Ceil(tailSize * sizeof(typename Intf::DstT), AscendC::ONE_BLOCK_SIZE);

    if (coreAddCnt == 1) { // 首层: 本核与被累加核的CUBE工作区各读首块, 再预取尾块
        uint64_t coreIndexTotal = self->ctx.coreStartIndexTotal_ + self->ctx.deterAddCoreIndex_; // 当前核的索引
        uint64_t addCoreRdGmAddr1 = coreIndexTotal * CUBE_WORKSPACE + deterShape.addrOffset[self->ctx.subCoreInx_];
        uint64_t addCoreRdGmAddr2 = coreRelatedIndexTotal * CUBE_WORKSPACE +
                                    deterShape.addrOffset[self->ctx.subCoreInx_];
        DataCopy(self->ctx.vecOutBuf_, userGm[addCoreRdGmAddr1], chunkParams0);
        DataCopy(vecMiddleBuf, userGm[addCoreRdGmAddr2], chunkParams0);
        SetFlag<HardEvent::MTE2_V>(addEvent.mte2ToVec0);
        if (tailSize > 0) {
            DataCopy(self->ctx.vecOutBuf_[firstSize], userGm[addCoreRdGmAddr1 + firstSize], chunkParams1);
            DataCopy(vecMiddleBuf[firstSize], userGm[addCoreRdGmAddr2 + firstSize], chunkParams1);
        }
        SetFlag<HardEvent::MTE2_V>(addEvent.mte2ToVec1);
    } else { // 非首层: 读被累加核的部分和, 先发首块再预取尾块
        uint64_t addCoreRdGmAddr = GetRdGmAddr(self, coreRelatedIndexTotal, deterShape);
        PipeBarrier<PIPE_MTE2>();
        DataCopy(vecMiddleBuf, userGm[addCoreRdGmAddr], chunkParams0);
        SetFlag<HardEvent::MTE2_V>(addEvent.mte2ToVec0);
        if (tailSize > 0) {
            DataCopy(vecMiddleBuf[firstSize], userGm[addCoreRdGmAddr + firstSize], chunkParams1);
        }
        SetFlag<HardEvent::MTE2_V>(addEvent.mte2ToVec1);
    }

    // 分块累加: 首块Add与尾块MTE2搬入并行; 退出核在每块Add后挂V->MTE3事件, 使写回与下一块Add并行
    WaitFlag<HardEvent::MTE2_V>(addEvent.mte2ToVec0);
    Add<float>(self->ctx.vecOutBuf_[0], self->ctx.vecOutBuf_[0], vecMiddleBuf[0], firstSize);
    if (writePartial) {
        SetFlag<HardEvent::V_MTE3>(addEvent.vecToMte30);
    }
    WaitFlag<HardEvent::MTE2_V>(addEvent.mte2ToVec1);
    if (tailSize > 0) {
        Add<float>(self->ctx.vecOutBuf_[firstSize], self->ctx.vecOutBuf_[firstSize], vecMiddleBuf[firstSize], tailSize);
    }
    // tailSize==0时无尾块Add, vecToMte31的SetFlag需与WaitFlag(仅tailSize>0内执行)严格配对,
    // 避免事件带残留Set状态被ReleaseEventID回收
    if (writePartial && tailSize > 0) {
        SetFlag<HardEvent::V_MTE3>(addEvent.vecToMte31);
    }

    if (writePartial) { // 退出核: 部分和分块写回本核VEC工作区
        uint64_t cubeUserGmSize = GetBlockNum() * CUBE_WORKSPACE;
        uint64_t addCoreStGmAddr = GetStGmAddr(self, cubeUserGmSize);
        DataCopyExtParams ub2GmParams0;
        ub2GmParams0.blockCount = 1;
        ub2GmParams0.blockLen = firstSize * sizeof(typename Intf::DstT);
        ub2GmParams0.srcStride = 0;
        ub2GmParams0.dstStride = 0;
        WaitFlag<HardEvent::V_MTE3>(addEvent.vecToMte30);
        DataCopyPad<typename Intf::DstT, PaddingMode::Compact>(userGm[addCoreStGmAddr], self->ctx.vecOutBuf_,
                                                               ub2GmParams0);
        if (tailSize > 0) {
            DataCopyExtParams ub2GmParams1;
            ub2GmParams1.blockCount = 1;
            ub2GmParams1.blockLen = tailSize * sizeof(typename Intf::DstT);
            ub2GmParams1.srcStride = 0;
            ub2GmParams1.dstStride = 0;
            WaitFlag<HardEvent::V_MTE3>(addEvent.vecToMte31);
            DataCopyPad<typename Intf::DstT, PaddingMode::Compact>(userGm[addCoreStGmAddr + firstSize],
                                                                   self->ctx.vecOutBuf_[firstSize], ub2GmParams1);
        }
    }
}

template <class Intf>
static __aicore__ inline bool IsCoreNonCalc(Intf* self, const uint64_t coreAddCnt, DeterMinisticShape& deterShape)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    // 超出累加核数量，或者累加核shape为0，通知cube结束。
    // streamk场景会有一些核需要跳过，不参与确定性计算
    return coreAddCnt >= self->ctx.deterAddCoreNum_ || deterShape.mSize[self->ctx.subCoreInx_] == 0 ||
           deterShape.nSize[self->ctx.subCoreInx_] == 0 || self->ctx.isNoDeterministic_;
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    bool isLastCoreOdd = (self->ctx.deterAddCoreIndex_ == self->ctx.deterAddCoreNum_ - 1) &&
                         (self->ctx.deterAddCoreNum_ & 1) != 0;
    // 超出累加核数量，或者累加核shape为0，通知vec结束。
    // 最后一个累加奇数核不搬不算
    // streamk场景会有一些核需要跳过，不参与确定性计算
    return coreAddCnt >= self->ctx.deterAddCoreNum_ || deterShape.mSize[self->ctx.subCoreInx_] == 0 ||
           deterShape.nSize[self->ctx.subCoreInx_] == 0 || isLastCoreOdd || self->ctx.isNoDeterministic_;
#endif
}

template <class Intf>
static __aicore__ inline void VecUb2Gm(Intf* self, const GlobalTensor<typename Intf::DstT>& userGm,
                                       const uint64_t coreAddCnt, const uint64_t coreRelatedIndexTotal,
                                       DeterMinisticShape& deterShape)
{
    uint64_t cubeUserGmSize = (GetBlockNum() * CUBE_WORKSPACE); // cube输出gm总大小
    uint64_t addCoreStGmAddr = GetStGmAddr(self, cubeUserGmSize);
    DeterministicUb2Gm(self, userGm[addCoreStGmAddr], deterShape);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if (GetIsLastPieceOut(self, coreAddCnt, coreRelatedIndexTotal)) {
        uint64_t addCoreStGmAddr2 = cubeUserGmSize +
                                    ((coreRelatedIndexTotal << 1) + GetSubBlockIdx()) * QUARTER_CUBE_WORKSPACE;
        DeterministicUb2GmNoPingPong(self, userGm[addCoreStGmAddr2], deterShape);
    }
#endif
}

template <class Intf>
static __aicore__ inline void InitSubCoreInx(Intf* self)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    uint64_t isOddCore = (self->ctx.deterAddCoreIndex_ & 1) == 0 ? 0 : 1; // 标记当前核是否为奇数核
    self->ctx.subCoreInx_ = (isOddCore << 1) + GetSubBlockIdx();
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    // 奇数核负责L0C切块数据的计算，调整addCoreIndex
    self->ctx.subCoreInx_ = GetBlockIdx() % PINGPONG_NUM;
    self->ctx.deterAddCoreIndex_ = self->ctx.deterAddCoreIndex_ - (self->ctx.deterAddCoreIndex_ & 1);
#endif
}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
// 扁平直读最大累加核数: 小addNum场景树深仅1~2级, 改由根pair按固定槽位升序直读全部CUBE工作区,
// 省去中间VEC槽位的写+读与逐级全核barrier; 超过该核数后根核串行读带宽劣势放大, 仍走二叉树
constexpr uint64_t FLAT_REDUCE_CORE_NUM_MAX = 4;

// 扁平直读(仅960小addNum场景): 根pair(折叠后addIndex为0的两个物理核)各自负责subCoreInx对应MN切片,
// 按固定升序串行读全部CUBE槽位并累加后直接重排输出:
// 1、无中间VEC槽位写读与逐级BarrierVector, 960的DDR带宽(约7.5T)下每核串行读带宽充裕;
// 2、非根核无产出直接返回, 槽位覆盖时序由下一迭代VecNotifyCube的MODE2全核同步保证;
// 3、固定升序求和, run-to-run确定性保持; addNum<=2时与原树形顺序一致, 结果bit级不变
template <class Intf>
static __aicore__ inline void DeterministicAddFlat(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                                   const GlobalTensor<typename Intf::DstT>& userGm,
                                                   DeterMinisticShape& deterShape)
{
    if (IsCoreNonCalc(self, 1, deterShape)) {
        return;
    }
    if (self->ctx.deterAddCoreIndex_ != 0) {
        return;
    }

    auto vecMiddleBuf = self->ctx.vecBuf_.template GetWithOffset<float>(VECTOR_UB_SIZE_HALF >> FLOAT_SHIFT_SIZE,
                                                                        VECTOR_UB_SIZE_HALF);
    const uint64_t mnSize = deterShape.mnSize[self->ctx.subCoreInx_];
    // 分块流水: 首块32B对齐, 数据量不足2块时退化为单块, 使尾块搬入与首块Add重叠
    constexpr uint64_t chunkAlign = AscendC::ONE_BLOCK_SIZE / sizeof(typename Intf::DstT);
    const uint64_t chunkSize = (mnSize >= (chunkAlign << 1)) ? (((mnSize >> 1) / chunkAlign) * chunkAlign) : 0;
    const uint64_t firstSize = (chunkSize == 0) ? mnSize : chunkSize;
    const uint64_t tailSize = mnSize - firstSize;

    DataCopyParams chunkParams0;
    DataCopyParams chunkParams1;
    chunkParams0.blockCount = 1;
    chunkParams1.blockCount = 1;
    chunkParams0.srcStride = 0;
    chunkParams1.srcStride = 0;
    chunkParams0.dstStride = 0;
    chunkParams1.dstStride = 0;
    chunkParams0.blockLen = Ceil(firstSize * sizeof(typename Intf::DstT), AscendC::ONE_BLOCK_SIZE);
    chunkParams1.blockLen = Ceil(tailSize * sizeof(typename Intf::DstT), AscendC::ONE_BLOCK_SIZE);

    AscendC::TEventID mte2ToVec0 = GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();
    AscendC::TEventID mte2ToVec1 = GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();

    // 首槽: 直读入vecOutBuf, 无需累加
    uint64_t rdGmAddr = self->ctx.coreStartIndexTotal_ * CUBE_WORKSPACE + deterShape.addrOffset[self->ctx.subCoreInx_];
    DataCopy(self->ctx.vecOutBuf_, userGm[rdGmAddr], chunkParams0);
    if (tailSize > 0) {
        DataCopy(self->ctx.vecOutBuf_[firstSize], userGm[rdGmAddr + firstSize], chunkParams1);
    }

    // 其余槽位: 固定升序读入middleBuf并累加
    for (uint64_t slot = 1; slot < self->ctx.deterAddCoreNum_; slot++) {
        PipeBarrier<PIPE_MTE2>(); // 上一槽位Add(middleBuf)完成后再覆写middleBuf
        rdGmAddr = (self->ctx.coreStartIndexTotal_ + slot) * CUBE_WORKSPACE +
                   deterShape.addrOffset[self->ctx.subCoreInx_];
        DataCopy(vecMiddleBuf, userGm[rdGmAddr], chunkParams0);
        SetFlag<HardEvent::MTE2_V>(mte2ToVec0);
        if (tailSize > 0) {
            DataCopy(vecMiddleBuf[firstSize], userGm[rdGmAddr + firstSize], chunkParams1);
        }
        SetFlag<HardEvent::MTE2_V>(mte2ToVec1);

        WaitFlag<HardEvent::MTE2_V>(mte2ToVec0);
        Add<float>(self->ctx.vecOutBuf_[0], self->ctx.vecOutBuf_[0], vecMiddleBuf[0], firstSize);
        WaitFlag<HardEvent::MTE2_V>(mte2ToVec1);
        if (tailSize > 0) {
            Add<float>(self->ctx.vecOutBuf_[firstSize], self->ctx.vecOutBuf_[firstSize], vecMiddleBuf[firstSize],
                       tailSize);
        }
    }

    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(mte2ToVec1);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(mte2ToVec0);
    UBRearrange2Gm(self, output, deterShape);
}

// 4叉树仅对大addNum(>4)场景生效: 树深减半(log4 vs log2), 逐级全核BarrierVector与GM往返次数减半,
// 代价是L1合并核需串行读至多4个CUBE槽位, 960的DDR带宽(约7.5T)下读带宽充裕; 小addNum仍走扁平直读
constexpr uint64_t QUAD_TREE_WAY = 4;
constexpr uint64_t QUAD_TREE_CORE_NUM_THRESHOLD = 4; // 超过该累加核数启用4叉树

static __aicore__ inline bool IsQuadTreeLoopEnd(const uint64_t coreAddCnt, const uint64_t deterAddCoreNum)
{
    return (coreAddCnt << 2) >= deterAddCoreNum;
}

// 4叉树单级合并: 树节点仍为物理核pair(2片MN切片, 与二叉树一致)。
// L1(coreAddCnt==1): 自身槽位CUBE直读入vecOutBuf, 其余至多3个槽位CUBE读入middleBuf逐个累加;
// Lk(>=4): 自身结果已在vecOutBuf, 依次读各子pair的VEC槽位逐个累加(奇数尾核子节点无VEC结果,
// GetRdGmAddr自动回退CUBE槽位直读)。每份读入按32B对齐切2块流水, 尾块搬入与首块Add重叠。
template <class Intf>
static __aicore__ inline void QuadMergeLevel(Intf* self, const GlobalTensor<typename Intf::DstT>& userGm,
                                             const uint64_t coreAddCnt, DeterMinisticShape& deterShape,
                                             const bool writePartial)
{
    auto vecMiddleBuf = self->ctx.vecBuf_.template GetWithOffset<float>(VECTOR_UB_SIZE_HALF >> FLOAT_SHIFT_SIZE,
                                                                        VECTOR_UB_SIZE_HALF);
    const uint64_t mnSize = deterShape.mnSize[self->ctx.subCoreInx_];
    constexpr uint64_t chunkAlign = AscendC::ONE_BLOCK_SIZE / sizeof(typename Intf::DstT);
    const uint64_t chunkSize = (mnSize >= (chunkAlign << 1)) ? (((mnSize >> 1) / chunkAlign) * chunkAlign) : 0;
    const uint64_t firstSize = (chunkSize == 0) ? mnSize : chunkSize;
    const uint64_t tailSize = mnSize - firstSize;

    DataCopyParams chunkParams0;
    DataCopyParams chunkParams1;
    chunkParams0.blockCount = 1;
    chunkParams1.blockCount = 1;
    chunkParams0.srcStride = 0;
    chunkParams1.srcStride = 0;
    chunkParams0.dstStride = 0;
    chunkParams1.dstStride = 0;
    chunkParams0.blockLen = Ceil(firstSize * sizeof(typename Intf::DstT), AscendC::ONE_BLOCK_SIZE);
    chunkParams1.blockLen = Ceil(tailSize * sizeof(typename Intf::DstT), AscendC::ONE_BLOCK_SIZE);

    AscendC::TEventID mte2ToVec0 = GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();
    AscendC::TEventID mte2ToVec1 = GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();

    const uint64_t selfBase = self->ctx.coreStartIndexTotal_ + self->ctx.deterAddCoreIndex_;
    if (coreAddCnt == 1) { // L1: 自身槽位CUBE直读入vecOutBuf, 无需累加
        uint64_t rdGmAddr = selfBase * CUBE_WORKSPACE + deterShape.addrOffset[self->ctx.subCoreInx_];
        DataCopy(self->ctx.vecOutBuf_, userGm[rdGmAddr], chunkParams0);
        if (tailSize > 0) {
            DataCopy(self->ctx.vecOutBuf_[firstSize], userGm[rdGmAddr + firstSize], chunkParams1);
        }
    }

    // 子节点: [selfBase+coreAddCnt, selfBase+coreAddCnt*4)与组内实际核数取交
    uint64_t childEnd = selfBase + (coreAddCnt << 2);
    uint64_t groupEnd = self->ctx.coreStartIndexTotal_ + self->ctx.deterAddCoreNum_;
    childEnd = childEnd < groupEnd ? childEnd : groupEnd;
    for (uint64_t childBase = selfBase + coreAddCnt; childBase < childEnd; childBase += coreAddCnt) {
        PipeBarrier<PIPE_MTE2>(); // 上一子节点Add(middleBuf)完成后再覆写middleBuf
        uint64_t rdGmAddr = 0;
        if (coreAddCnt == 1) { // L1: 子槽位CUBE直读
            rdGmAddr = childBase * CUBE_WORKSPACE + deterShape.addrOffset[self->ctx.subCoreInx_];
        } else { // Lk: 子pair的VEC槽位(奇数尾核走CUBE)
            rdGmAddr = GetRdGmAddr(self, childBase, deterShape);
        }
        DataCopy(vecMiddleBuf, userGm[rdGmAddr], chunkParams0);
        SetFlag<HardEvent::MTE2_V>(mte2ToVec0);
        if (tailSize > 0) {
            DataCopy(vecMiddleBuf[firstSize], userGm[rdGmAddr + firstSize], chunkParams1);
        }
        SetFlag<HardEvent::MTE2_V>(mte2ToVec1);

        WaitFlag<HardEvent::MTE2_V>(mte2ToVec0);
        Add<float>(self->ctx.vecOutBuf_[0], self->ctx.vecOutBuf_[0], vecMiddleBuf[0], firstSize);
        WaitFlag<HardEvent::MTE2_V>(mte2ToVec1);
        if (tailSize > 0) {
            Add<float>(self->ctx.vecOutBuf_[firstSize], self->ctx.vecOutBuf_[firstSize], vecMiddleBuf[firstSize],
                       tailSize);
        }
    }

    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(mte2ToVec1);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(mte2ToVec0);

    if (writePartial) { // 退出核: 结果写回自身VEC槽位供上级合并核读取
        VecUb2Gm(self, userGm, coreAddCnt, selfBase, deterShape);
    }
}

// 4叉树(仅960大addNum): 每级合并4份结果, 合并核 = 折叠后addIndex % (4*coreAddCnt) == 0的pair;
// L1非合并核(folded % 4 != 0)与奇数尾核槽位由L1合并核直读CUBE覆盖, 无产出仅逐级参与barrier;
// 奇数尾核的槽位在更高层级经GetRdGmAddr的CUBE特判兜底
template <class Intf>
static __aicore__ inline void DeterministicAddQuadFunc(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                                       const GlobalTensor<typename Intf::DstT>& userGm)
{
    uint64_t coreAddCnt = 1; // 层级基数: 1, 4, 16, ...
    bool loopEndFlag = false;

    DeterMinisticShape deterShape;
    GetCutShape(self, deterShape);
    InitSubCoreInx(self);
    self->ctx.vecOutBuf_ = self->ctx.vecBuf_.template Get<typename Intf::DstT>();

    if (IsCoreNonCalc(self, coreAddCnt, deterShape) || (self->ctx.deterAddCoreIndex_ % QUAD_TREE_WAY) != 0) {
        loopEndFlag = true;
    }

    while (coreAddCnt < self->ctx.deterAddCoreNum_) {
        if (loopEndFlag) {
            if (!IsQuadTreeLoopEnd(coreAddCnt, self->ctx.deterAddCoreNum_)) {
                BarrierVector();
            }
            coreAddCnt = (coreAddCnt << 2);
            continue;
        }
        bool isFinalLevel = IsQuadTreeLoopEnd(coreAddCnt, self->ctx.deterAddCoreNum_);
        // 本级合并后下一级(4*coreAddCnt)不再担任合并核: 本级末写回VEC槽位并退出, 仅参与后续barrier
        bool isExitAfterMerge = (self->ctx.deterAddCoreIndex_ % (coreAddCnt << 4)) != 0;
        QuadMergeLevel(self, userGm, coreAddCnt, deterShape, isExitAfterMerge && !isFinalLevel);
        loopEndFlag = isExitAfterMerge;

        if (isFinalLevel) { // 达到累加迭代次数，输出到GM
            UBRearrange2Gm(self, output, deterShape);
        } else {
            BarrierVector();
        }
        coreAddCnt = (coreAddCnt << 2);
    }
}
#endif

template <class Intf>
static __aicore__ inline void DeterministicAddFunc(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                                   const GlobalTensor<typename Intf::DstT>& userGm)
{
    uint64_t coreAddCnt = 1;  // 迭代次数
    bool loopEndFlag = false; // 标记是否结束迭代

    DeterMinisticShape deterShape;
    GetCutShape(self, deterShape);
    InitSubCoreInx(self);
    self->ctx.vecOutBuf_ = self->ctx.vecBuf_.template Get<typename Intf::DstT>();

    if (IsCoreNonCalc(self, coreAddCnt, deterShape)) {
        loopEndFlag = true;
    }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    // 960小addNum场景(尾块streamK常见: addNum=core_num/streamkCnt)走扁平直读,
    // 跳过中间VEC槽位与逐级barrier; 非参与核一并直接返回
    if (self->ctx.deterAddCoreNum_ <= FLAT_REDUCE_CORE_NUM_MAX) {
        if (!loopEndFlag) {
            DeterministicAddFlat(self, output, userGm, deterShape);
        }
        return;
    }
    // 960大addNum场景走4叉树: 树深/逐级barrier/GM往返次数减半
    if (self->ctx.deterAddCoreNum_ > QUAD_TREE_CORE_NUM_THRESHOLD) {
        DeterministicAddQuadFunc(self, output, userGm);
        return;
    }
#endif

    // 分块流水事件: 每次确定性累加申请/释放一次, MTE2->V与V->MTE3各两份
    DeterAddEvent addEvent;
    addEvent.mte2ToVec0 = GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();
    addEvent.mte2ToVec1 = GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();
    addEvent.vecToMte30 = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
    addEvent.vecToMte31 = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();

    // 累加核数量小于总累加核数量时，继续累加
    while (coreAddCnt < self->ctx.deterAddCoreNum_) {
        if (loopEndFlag) {
            // 末轮barrier冗余可省: 所有核末轮之前的读请求已由上一轮barrier保证完成,
            // 末轮仅根核读VEC槽位; 后续ClearWorkspace/AIC重写CUBE工作区与根核末轮访问
            // 的区域(VEC槽位/用户输出)互不重叠, 且由VecNotifyCube中的全核barrier兜底
            if (!IsAddTreeLoopEnd(coreAddCnt, self->ctx.deterAddCoreNum_)) {
                BarrierVector();
            }
            coreAddCnt = (coreAddCnt << 1);
            continue;
        }
        uint64_t coreRelatedIndexTotal = GetRelatedCore(self, coreAddCnt); // 被累加核的索引
        bool needAddFlag = GetIsNeedAddFlag(self, coreAddCnt, coreRelatedIndexTotal);
        loopEndFlag = GetLoopEndFlag(self, coreAddCnt);
        bool isFinalLevel = IsAddTreeLoopEnd(coreAddCnt, self->ctx.deterAddCoreNum_);

        if (needAddFlag) {
            // 常规路径: 分块流水执行读入->Add->(退出核)部分和写回
            VecAddFuncDoubleBuf(self, userGm, coreAddCnt, coreRelatedIndexTotal, loopEndFlag && !isFinalLevel,
                                deterShape, addEvent);
        } else if (loopEndFlag && !isFinalLevel) {
            // 无需累加的退出核(含3510直通核): 走原路径整块搬运
            uint64_t legacyRelatedIndexTotal = 0;
            VecAddFunc(self, userGm, coreAddCnt, legacyRelatedIndexTotal, deterShape);
            VecUb2Gm(self, userGm, coreAddCnt, legacyRelatedIndexTotal, deterShape);
        }

        if (isFinalLevel) { // 达到累加迭代次数，输出到GM; 末轮无需barrier(见loopEndFlag分支注释)
            UBRearrange2Gm(self, output, deterShape);
        } else {
            BarrierVector();
        }
        coreAddCnt = (coreAddCnt << 1);
    }

    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(addEvent.vecToMte31);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(addEvent.vecToMte30);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(addEvent.mte2ToVec1);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(addEvent.mte2ToVec0);
}
} // namespace ConvolutionBackpropFunc

#endif
