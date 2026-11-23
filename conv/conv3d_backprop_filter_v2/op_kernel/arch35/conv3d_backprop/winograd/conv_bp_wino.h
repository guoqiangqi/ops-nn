/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_wino.h
 * \brief
 */

#ifndef CONV_BP_WINO_H
#define CONV_BP_WINO_H

#include "conv_bp_wino_detail.h"
#include "conv_bp_wino_inv_transform.h"

using namespace AscendC;

template <typename SrcT, typename DstT, typename TilingT>
class ConvBackpropFilterWinograd {
public:
    static constexpr bool ResidentFmap = BlockConfig::ResidentTarget<TilingT>() == BlockConfig::InputTensor::FMAP;

    // D轴配置(di/dout/kd/padF)构造时传入: kd作为基本块维度在IterateAll内按[kd, cout, cin]网格遍历,
    // 不对外暴露D轴设置接口, 本类包含完整运算逻辑
    // fmap/dy正变换staging在主循环前由RunPrePass全量写好(fmap按fmap自身n索引, kd轮次不重写),
    // 主循环AIC双边纯GM->L1装载, AIV只做逆变换
    __aicore__ inline ConvBackpropFilterWinograd(const WinoFmapFwdTransformer<SrcT, TilingT>& fmap,
                                                 const WinoDyFwdTransformer<SrcT, TilingT>& dy,
                                                 __gm__ SrcT* fmapStaging, const NK1C1K0C0::Shape<SrcT>& fmapShape,
                                                 __gm__ SrcT* dyStaging, const NK1C1K0C0::Shape<SrcT>& dyShape,
                                                 __gm__ DstT* yGm, __gm__ float* tailGm,
                                                 WinoMMAD<SrcT, TilingT>& winoMmad, uint32_t tilesH, uint32_t tilesW,
                                                 uint32_t batch, uint32_t di, uint32_t dout, uint32_t kd, uint32_t padF,
                                                 const BlockConfig::RtTiling& rtTiling)
        : tilesH_(tilesH),
          tilesW_(tilesW),
          batch_(batch),
          di_(di),
          dout_(dout),
          kd_(kd),
          padF_(padF),
          cin_(fmap.SrcC()),
          cout_(dy.SrcC()),
          fmapStaging_(fmapStaging),
          dyStaging_(dyStaging),
          fmapShape_(fmapShape),
          dyShape_(dyShape),
          dwFwd_(fmap, dy),
          dwMmad_(winoMmad, fmapStaging, fmapShape, dyStaging, dyShape),
          dwInv_(yGm, tailGm),
          rtTiling_(rtTiling)
    {}

    inline void __aicore__ Init()
    {
        if ASCEND_IS_AIV {
            dwFwd_.Init();
            dwInv_.Init();
        }
        dwMmad_.Init();
    }

    inline void __aicore__ End()
    {
        if ASCEND_IS_AIV {
            dwFwd_.End();
        }

        l0c2ubSync_.End();
        dwMmad_.End();
    }

    inline void __aicore__ IterateAll()
    {
        using namespace WinoDetail;
        // 驻留fmap就往cout方向循环,减少执行驻留带来的全局同步影响
        constexpr BlockIterDirection BasicBlockIterDir = ResidentFmap ? COUT : CIN;

        constexpr uint32_t singleShapeTileH = BlockConfig::SingleShapeTileH<TilingT>();
        // dout作为归约轴全折叠进k轴(不预切有效区间): k维为[dout, batch, CeilDiv(tileH, SingleShapeTileH)],
        // pad区k步进在IterateK内按WinoIsValidD逐点跳过
        uint32_t cuttableK = dout_ * batch_ * Ops::Base::CeilDiv(tilesH_, singleShapeTileH);

        // ================= 阶段 1: 全量预变换 =================
        // fmap/dy正变换结果一次性写入各自staging, 替代原"驻留侧覆盖轮+流式侧逐块重变换"方案:
        // 主循环不再有AIV正变换与跨核生产消费队列, 原水位/pad空转握手/切k补同步等配对约束整体消除
        if ASCEND_IS_AIV {
            dwFwd_.RunPrePass(fmapStaging_, fmapShape_, dyStaging_, dyShape_, di_ * batch_, dout_ * batch_, tilesH_,
                              tilesW_);
        }
        // staging写出可见性隔离: 所有AIC的MTE2装载必须晚于全部AIV的MTE3 staging写出
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<false>();

        // ================= 阶段 2: 基本块主轮(kd为最外层基本块维度) =================
        auto blockIter = BlockIterator<BasicBlockIterDir>::Create(cuttableK > 1, cout_, cin_, rtTiling_.singleShapeCout,
                                                                  rtTiling_.singleShapeCin, 0, kd_);

        while (blockIter.More()) {
            CoutCinRange localBlock;
            blockIter.GetLocalBlock(localBlock);

            uint32_t kdIdx = blockIter.GetLocalKdIdx();

            BatchTileKIterator<TilingT> kIter(batch_, tilesH_, tilesW_, 0, cuttableK);
            SplitKState splitKState;
            IterateK(localBlock, kIter, splitKState, kdIdx);

            blockIter.Next();
        }

        const uint32_t tailBlockCntPerKd = blockIter.GetTailBlockCnt();
        if (tailBlockCntPerKd == 0) {
            return;
        }

        // ================= 阶段 3: 尾轮切k(按kd串行分子轮) =================
        // 同一子轮内所有核kdIdx一致, 尾块累加写出仅执行一次; staging为全量预写, 子轮间无需
        // 再为staging重写做同步, 屏障仅保护tailGm槽位按(blockId,kGroup)寻址的跨kd复用
        // (快核提前进入下一子轮的槽位写会污染慢核尚未完成的聚合读); 2D(kd=1)为单子轮不加屏障
        for (uint32_t tailKdIdx = 0; tailKdIdx < kd_; tailKdIdx++) {
            auto tailIter = TailBlockSplitKIterator<BasicBlockIterDir, TilingT>(
                tailBlockCntPerKd, blockIter.GetSwizzleTopology(), cuttableK, cout_, cin_, rtTiling_.singleShapeCin,
                rtTiling_.singleShapeCout);

            CoutCinRange localBlock;
            SplitKState splitKState;
            tailIter.GetLocalBlock(localBlock, splitKState);

            BatchTileKIterator<TilingT> kIter(batch_, tilesH_, tilesW_, splitKState.kBegin, splitKState.kLength);

            IterateK<true>(localBlock, kIter, splitKState, tailKdIdx);

            if (kd_ > 1) {
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::SyncAll<false>();
            }

            if ASCEND_IS_AIV {
                dwInv_.TailInterleaveWrite(localBlock, cin_, splitKState.kGroups, splitKState.kGroupIdx,
                                           splitKState.tailBlockId, tailKdIdx, kd_);
            }

            // 聚合读+CopyOut全部完成后才允许进入下一kd子轮(其首段会覆写槽位)
            if (kd_ > 1) {
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::SyncAll<false>();
            }
        }
    }

private:
    template <bool IsTailSplitK = false>
    inline __aicore__ void IterateK(const CoutCinRange& localBlock, WinoDetail::BatchTileKIterator<TilingT>& kIter,
                                    const WinoDetail::SplitKState& splitKState, uint32_t kdIdx)
    {
        constexpr uint32_t singleShapeTileH = BlockConfig::SingleShapeTileH<TilingT>();
        constexpr uint32_t singleShapeTileW = BlockConfig::SingleShapeTileW<TilingT>();
        constexpr uint32_t ReduceKTileSegmentsLimit = 32768 / (singleShapeTileH * singleShapeTileW);
        WinoDetail::SegmentTileKIterator<TilingT> segmentKIter(ReduceKTileSegmentsLimit, kIter);

        bool firstIter = true;

        while (!segmentKIter.AllSegmentsHasDone()) {
            // 本段是否存在合法(非D轴pad区)k步进: AIC/AIV用同一WinoIsValidD谓词对同一segment
            // 迭代得到一致结论; 整段均为pad区时本段无任何MmadCompute, 需将逆变换输入清零,
            // 避免Fixpipe搬出上一段残留L0C脏写y/重复累加(尾轮则写脏tailGm槽位)
            bool segmentHasValidK = false;
            if ASCEND_IS_AIC {
                segmentHasValidK = dwMmad_.IterateK(localBlock, segmentKIter, kdIdx, di_, padF_);
            } else {
                // AIV侧正变换已在预变换阶段完成, 此处仅按与AIC相同的段边界推进迭代器并
                // 用同一谓词计算段有效性, 供TransformOutput清零判断
                while (segmentKIter.More()) {
                    segmentHasValidK = segmentHasValidK || WinoIsValidD(segmentKIter.DIdx(), kdIdx, di_, padF_);
                    segmentKIter.Next();
                }
            }

            TransformOutput<IsTailSplitK>(localBlock, splitKState, !firstIter, kdIdx, segmentHasValidK);

            segmentKIter.ResetSegmentsLimit();
            firstIter = false;
        }
    }

    template <bool IsTailSplitK>
    __aicore__ inline void TransformOutput(const CoutCinRange& localBlock, const WinoDetail::SplitKState& splitKState,
                                           bool atomicAdd, uint32_t kdIdx, bool segmentHasValidK)
    {
        // 当前ub很难同时放下正变换和逆变换的速率，所以逆变换需要停掉整个正变换，并空出整个ub来逆变换，
        constexpr uint32_t invBufSize = WinoInvBufUtil::GetInvBufTotalSizeInBytes<TilingT>();
        static_assert(invBufSize < TOTAL_UB_SIZE, "illegal buffer size");
        auto invBuf = LocalTensor<float>(TPosition::VECIN, 0, invBufSize);

        if (likely(localBlock.NotEmpty())) {
            if ASCEND_IS_AIC {
                // 整段pad区时AIC仍照常Fixpipe(维持l0c2ubSync配对), 残留内容由AIV侧清零输入覆盖;
                // 但整段无MmadCompute时需代Compute(firstK)消费FIX_M token(见ConsumeFixMWhenSegmentAllPad),
                // 否则Fixpipe尾部SetFlag<FIX_M>与Init预置形成set/set失配, FIX管道排不空导致屏障挂死
                dwMmad_.Fixpipe2UB(l0c2ubSync_, localBlock, invBuf, segmentHasValidK);
            }
            if ASCEND_IS_AIV {
                dwInv_.template TransformOutput<IsTailSplitK>(
                    l0c2ubSync_, localBlock, cin_, invBuf, splitKState.kGroupIdx, splitKState.kGroups,
                    splitKState.tailBlockId, atomicAdd, kdIdx, kd_, segmentHasValidK);
                dwInv_.BlockMTE2ByMTE3();
            }
        }
    }

    const uint32_t tilesH_;
    const uint32_t tilesW_;
    const uint32_t batch_;
    const uint32_t di_;
    const uint32_t dout_;
    const uint32_t kd_;
    const uint32_t padF_;
    const uint32_t cin_;
    const uint32_t cout_;

    __gm__ SrcT* fmapStaging_ = nullptr;
    __gm__ SrcT* dyStaging_ = nullptr;
    const NK1C1K0C0::Shape<SrcT>& fmapShape_;
    const NK1C1K0C0::Shape<SrcT>& dyShape_;
    WinoDetail::InvTransformL0C2UBSyncQueue<TilingT> l0c2ubSync_;
    const BlockConfig::RtTiling& rtTiling_;
    WinoDetail::AivFwdTransformer<SrcT, TilingT> dwFwd_;
    WinoDetail::AicMmadComputer<SrcT, TilingT> dwMmad_;
    WinoInvTransformer<DstT, TilingT> dwInv_;
};

#endif // CONV_BP_WINO_H
