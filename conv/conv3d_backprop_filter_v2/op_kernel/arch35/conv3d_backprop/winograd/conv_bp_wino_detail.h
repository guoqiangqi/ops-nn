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
 * \file conv_bp_wino_detail.h
 * \brief
 */

#ifndef CONV_BP_WINO_DETAIL_H
#define CONV_BP_WINO_DETAIL_H

#include "conv_bp_wino_mmad.h"
#include "conv_bp_wino_transform_dy.h"
#include "conv_bp_wino_transform_fmap.h"
#include "conv_bp_wino_data_blocks.h"

using namespace AscendC;

namespace WinoDetail {
static constexpr uint8_t CROSS_CORE_AIC2AIV_SEND_MMAD_DATA_FLAG = 5;
static constexpr uint8_t CROSS_CORE_AIC2AIV_RECV_MMAD_DATA_FLAG = 6;

template <typename TilingT>
using InvTransformL0C2UBSyncQueue = CVSyncQue<
    CVSyncQueConfig<PIPE_FIX, PIPE_V, PIPE_MTE3, CROSS_CORE_AIC2AIV_SEND_MMAD_DATA_FLAG,
                    CROSS_CORE_AIC2AIV_RECV_MMAD_DATA_FLAG, BlockConfig::InvTransformBufCnt<TilingT>(), true> >;

template <typename T, typename TilingT>
class AivFwdTransformer {
public:
    static constexpr uint8_t BUF_CNT = BlockConfig::SingleTransformBufCnt<TilingT>();

    __aicore__ inline AivFwdTransformer(const WinoFmapFwdTransformer<T, TilingT>& fmapFwd,
                                        const WinoDyFwdTransformer<T, TilingT>& dyFwd)
        : fmapFwd_(fmapFwd), dyFwd_(dyFwd)
    {}

    __aicore__ inline void Init()
    {
        constexpr uint32_t fwdTmpBufSize = GetFwdTmpBufSize() * sizeof(T);
        constexpr uint32_t fwdSrcBufSize = GetFwdSrcBufSize() * sizeof(T) * BUF_CNT;
        constexpr uint32_t fwdOutBufSize = GetFwdOutBufSize() * sizeof(T) * BUF_CNT;

        TBuf<TPosition::VECIN> transformFwdTmpBuf;
        TBuf<TPosition::VECIN> transformFwdSrcBuf;
        TBuf<TPosition::VECIN> transformFwdOutBuf;

        static_assert((fwdTmpBufSize + fwdSrcBufSize + fwdOutBufSize) < TOTAL_UB_SIZE, "illegal buffer size");

        TPipe* pipe = GetTPipePtr();
        pipe->InitBuffer(transformFwdTmpBuf, fwdTmpBufSize);
        pipe->InitBuffer(transformFwdSrcBuf, fwdSrcBufSize);
        pipe->InitBuffer(transformFwdOutBuf, fwdOutBufSize);
        transformFwdTmpVBuf_ = transformFwdTmpBuf.Get<T>();
        transformFwdSrcVBuf_ = transformFwdSrcBuf.Get<T>();
        transformFwdOutVBuf_ = transformFwdOutBuf.Get<T>();

        for (uint8_t i = 0; i < BUF_CNT; i++) {
            transformFwdEventFlags_[i] = TransformVFlag::AllocEventId(pipe);
            SetFlag<HardEvent::V_MTE2>(transformFwdEventFlags_[i].v2mte2);
            SetFlag<HardEvent::MTE3_V>(transformFwdEventFlags_[i].mte32v);
        }
    }

    // 全量预变换: fmap/dy正变换结果一次性写入各自staging(fmap按fmap自身n索引, N容量=di*batch
    // 覆盖全部kd偏移, kd轮次不再重写staging; dy按dy n索引, N容量=dout*batch)。
    // 主循环AIC双边均从staging做GM->L1装载, AIV只保留逆变换
    __aicore__ inline void RunPrePass(__gm__ T* fmapStagingGm, const NK1C1K0C0::Shape<T>& fmapShape,
                                      __gm__ T* dyStagingGm, const NK1C1K0C0::Shape<T>& dyShape, uint32_t fmapN,
                                      uint32_t dyN, uint32_t tilesH, uint32_t tilesW)
    {
        fmapStagingGm_.SetGlobalBuffer(fmapStagingGm);
        dyStagingGm_.SetGlobalBuffer(dyStagingGm);

        const uint32_t fmapChunks = Ops::Base::CeilDiv(fmapFwd_.SrcC(), static_cast<uint32_t>(SingleShapeTransformC));
        const uint32_t dyChunks = Ops::Base::CeilDiv(dyFwd_.SrcC(), static_cast<uint32_t>(SingleShapeTransformC));
        const uint32_t fmapTaskCnt = fmapN * fmapShape.k1 * fmapChunks;
        const uint32_t totalTaskCnt = fmapTaskCnt + dyN * dyShape.k1 * dyChunks;

        for (uint32_t task = AivCoreId(); task < totalTaskCnt; task += AivNums()) {
            if (task < fmapTaskCnt) {
                RunTask<BlockConfig::InputTensor::FMAP>(task, fmapShape, fmapChunks, tilesH, tilesW);
            } else {
                RunTask<BlockConfig::InputTensor::DY>(task - fmapTaskCnt, dyShape, dyChunks, tilesH, tilesW);
            }
        }
    }

    __aicore__ inline void End()
    {
        // 不wait看文档说状态会残留?
        for (uint8_t i = 0; i < BUF_CNT; i++) {
            WaitFlag<HardEvent::V_MTE2>(transformFwdEventFlags_[i].v2mte2);
            WaitFlag<HardEvent::MTE3_V>(transformFwdEventFlags_[i].mte32v);
        }
    }

private:
    // 任务编码: [n, k1, cChunk], k1按hStep*wSteps+wStep编码与BatchTileKIterator::TileKIdx一致,
    // 保证与主循环AIC装载读到的staging槽位一一对应
    template <BlockConfig::InputTensor TensorT>
    __aicore__ inline void RunTask(uint32_t localTask, const NK1C1K0C0::Shape<T>& shape, uint32_t cChunks,
                                   uint32_t tilesH, uint32_t tilesW)
    {
        const uint32_t perN = shape.k1 * cChunks;
        uint32_t nIdx = localTask / perN;
        uint32_t rem = localTask % perN;
        uint32_t k1Idx = rem / cChunks;
        uint32_t cIdx = (rem % cChunks) * SingleShapeTransformC;

        constexpr uint32_t singleShapeTileH = BlockConfig::SingleShapeTileH<TilingT>();
        constexpr uint32_t singleShapeTileW = BlockConfig::SingleShapeTileW<TilingT>();
        const uint32_t wSteps = Ops::Base::CeilDiv(tilesW, singleShapeTileW);
        HWBox tile = {};
        tile.hIdx = (k1Idx / wSteps) * singleShapeTileH;
        tile.wIdx = (k1Idx % wSteps) * singleShapeTileW;
        tile.hLength = Std::min(singleShapeTileH, tilesH - tile.hIdx);
        tile.wLength = Std::min(singleShapeTileW, tilesW - tile.wIdx);
        tile.elements = tile.hLength * tile.wLength;

        const uint32_t srcC = TensorT == BlockConfig::InputTensor::FMAP ? fmapFwd_.SrcC() : dyFwd_.SrcC();
        const uint32_t cLength = Std::min(static_cast<uint32_t>(SingleShapeTransformC), srcC - cIdx);

        if constexpr (TensorT == BlockConfig::InputTensor::FMAP) {
            ExecuteTask<TensorT>(tile, nIdx, k1Idx, cIdx, cLength, fmapStagingGm_, shape);
        } else {
            ExecuteTask<TensorT>(tile, nIdx, k1Idx, cIdx, cLength, dyStagingGm_, shape);
        }
    }

    template <BlockConfig::InputTensor TensorT>
    __aicore__ inline void ExecuteTask(const HWBox& tile, uint32_t nIdx, uint32_t k1Idx, uint32_t cIdx,
                                       uint32_t cLength, AscendC::GlobalTensor<T>& gm,
                                       const NK1C1K0C0::Shape<T>& shape)
    {
        constexpr uint32_t srcBufLen = GetFwdSrcBufSize();
        constexpr uint32_t outBufLen = GetFwdOutBufSize();
        LocalTensor<T> transformFwdSrcVBuf = transformFwdSrcVBuf_[bufIndex * srcBufLen];
        LocalTensor<T> transformFwdOutVBuf = transformFwdOutVBuf_[bufIndex * outBufLen];
        const TransformVFlag& eventFlag = transformFwdEventFlags_[bufIndex];

        const auto& transformer = GetTransformer<TensorT>();
        const TileBox box = transformer.CalculateSrcBox(tile, cIdx, cLength);

        WaitFlag<HardEvent::V_MTE2>(eventFlag.v2mte2);

        transformer.CopyIn(transformFwdSrcVBuf, box, nIdx);

        SetFlag<HardEvent::MTE2_V>(eventFlag.mte22v);

        WaitFlag<HardEvent::MTE2_V>(eventFlag.mte22v);
        WaitFlag<HardEvent::MTE3_V>(eventFlag.mte32v);

        transformer.Compute(transformFwdSrcVBuf, transformFwdOutVBuf, transformFwdTmpVBuf_, box);

        SetFlag<HardEvent::V_MTE2>(eventFlag.v2mte2);
        SetFlag<HardEvent::V_MTE3>(eventFlag.v2mte3);

        WaitFlag<HardEvent::V_MTE3>(eventFlag.v2mte3);

        // staging按各张量自身n索引写入(fmap侧kd偏移已吸收进n), 主循环以FmapNIdx/NIdx直接寻址
        NK1C1K0C0::CopyK0Params ckp;
        ckp.batchIdx = nIdx;
        ckp.k1Idx = k1Idx;
        transformer.SetNK1C1K0C0CopyParams(ckp, box);
        NK1C1K0C0::CopyK0UB2GM(ckp, transformFwdOutVBuf, gm, shape);

        SetFlag<HardEvent::MTE3_V>(eventFlag.mte32v);
        bufIndex = (bufIndex + 1) % BUF_CNT;
    }

    static constexpr __aicore__ inline uint32_t GetFwdTmpBufSize()
    {
        constexpr uint32_t t0 = WinoTransformDetail::GetTmpBufLength<WinoTransformDetail::FmapConfig<T, TilingT> >();
        constexpr uint32_t t1 = WinoTransformDetail::GetTmpBufLength<WinoTransformDetail::DyConfig<T, TilingT> >();
        return ConstexprMaths::Max(t0, t1);
    }

    static constexpr __aicore__ inline uint32_t GetFwdSrcBufSize()
    {
        constexpr uint32_t t0 = WinoTransformDetail::GetInputBufSize<WinoTransformDetail::FmapConfig<T, TilingT> >();
        constexpr uint32_t t1 = WinoTransformDetail::GetInputBufSize<WinoTransformDetail::DyConfig<T, TilingT> >();
        return ConstexprMaths::Max(t0, t1);
    }

    static constexpr __aicore__ inline uint32_t GetFwdOutBufSize()
    {
        constexpr uint32_t
            t0 = WinoTransformDetail::GetTransformBufSize<WinoTransformDetail::FmapConfig<T, TilingT> >();
        constexpr uint32_t t1 = WinoTransformDetail::GetTransformBufSize<WinoTransformDetail::DyConfig<T, TilingT> >();
        return ConstexprMaths::Max(t0, t1);
    }

    template <BlockConfig::InputTensor t>
    __aicore__ inline const auto& GetTransformer() const
    {
        if constexpr (t == BlockConfig::InputTensor::FMAP) {
            return fmapFwd_;
        } else if constexpr (t == BlockConfig::InputTensor::DY) {
            return dyFwd_;
        }
    }

    struct TransformVFlag {
        TEventID mte22v;
        TEventID v2mte2;
        TEventID mte32v;
        TEventID v2mte3;

        static __aicore__ inline TransformVFlag AllocEventId(TPipe* pipe)
        {
            return {pipe->AllocEventID<HardEvent::MTE2_V>(), pipe->AllocEventID<HardEvent::V_MTE2>(),
                    pipe->AllocEventID<HardEvent::MTE3_V>(), pipe->AllocEventID<HardEvent::V_MTE3>()};
        }
    };

    static constexpr uint16_t SingleShapeTransformC = BlockConfig::SingleTransformC1<TilingT>() * C0<T>();

    const WinoFmapFwdTransformer<T, TilingT>& fmapFwd_;
    const WinoDyFwdTransformer<T, TilingT>& dyFwd_;

    AscendC::GlobalTensor<T> fmapStagingGm_;
    AscendC::GlobalTensor<T> dyStagingGm_;
    LocalTensor<T> transformFwdTmpVBuf_;
    LocalTensor<T> transformFwdSrcVBuf_;
    LocalTensor<T> transformFwdOutVBuf_;
    TransformVFlag transformFwdEventFlags_[BUF_CNT];

    uint8_t bufIndex = 0;
};

template <typename T, typename TilingT>
class AicMmadComputer {
public:
    __aicore__ inline AicMmadComputer(WinoMMAD<T, TilingT>& winoMmad, __gm__ T* fmapStaging,
                                       const NK1C1K0C0::Shape<T>& fmapShape, __gm__ T* dyStaging,
                                       const NK1C1K0C0::Shape<T>& dyShape)
        : winoMmad_(winoMmad), fmapShape_(fmapShape), dyShape_(dyShape)
    {
        fmapStagingGm_.SetGlobalBuffer(fmapStaging);
        dyStagingGm_.SetGlobalBuffer(dyStaging);
    }

    inline void __aicore__ Init() { winoMmad_.Init(); }

    inline void __aicore__ End() { winoMmad_.End(); }

    // 返回值: 本段是否存在合法(非D轴pad区)k步进, 供上层对本段无有效步进时将逆变换输入清零,
    // 避免无MmadCompute时Fixpipe搬出上一段残留L0C(与AIV侧段遍历结论一致)
    __aicore__ inline bool IterateK(const CoutCinRange& blockRange, SegmentTileKIterator<TilingT>& kIter,
                                    uint32_t kdIdx, uint32_t di, uint32_t padF)
    {
        if (blockRange.NotEmpty()) {
            return RunMmad<true>(blockRange, kIter, kdIdx, di, padF);
        }
        // 闲置核仅参与段边界对齐, 不进行实际装载与计算
        return RunMmad<false>(blockRange, kIter, kdIdx, di, padF);
    }

    __aicore__ inline void Fixpipe2UB(InvTransformL0C2UBSyncQueue<TilingT>& syncQue, const CoutCinRange& localBlock,
                                      const LocalTensor<float>& invBuf, bool segmentHasValidK)
    {
        if (unlikely(!segmentHasValidK)) {
            // 整段pad区无任何MmadCompute: 代Compute(firstK)消费FIX_M token,
            // 维持FIX_M事件set/wait严格交替, 避免Fixpipe2UB尾部SetFlag<FIX_M>
            // 形成set/set失配导致SET永不退休、FIX管道排不空、屏障BAR.ALL挂死
            winoMmad_.ConsumeFixMWhenSegmentAllPad();
        }
        winoMmad_.Fixpipe2UB(syncQue, localBlock.coutLength, localBlock.cinLength, invBuf);
    }

private:
    template <bool NotIdle>
    __aicore__ inline bool RunMmad(const CoutCinRange& cRange, SegmentTileKIterator<TilingT>& iter, uint32_t kdIdx,
                                   uint32_t di, uint32_t padF)
    {
        uint32_t coutC1Idx = 0;
        uint32_t coutC1Length = 0;
        uint32_t cinC1Idx = 0;
        uint32_t cinC1Length = 0;
        bool segmentHasValidK = false;

        if constexpr (NotIdle) {
            coutC1Idx = cRange.coutIdx / C0<T>();
            coutC1Length = Ops::Base::CeilDiv(cRange.coutLength, C0<T>());
            cinC1Idx = cRange.cinIdx / C0<T>();
            cinC1Length = Ops::Base::CeilDiv(cRange.cinLength, C0<T>());
        }

        if (likely(iter.More())) {
            HWBox tiles = iter.TileBox();
            // pad区k步进与AIV侧判定一致地跳过装载与计算(staging已在预变换阶段全量写好,
            // 跳过不再需要任何空转握手来对齐跨核计数)
            bool tilesValid = WinoIsValidD(iter.DIdx(), kdIdx, di, padF);
            segmentHasValidK = tilesValid;
            // 记录各k步进载入所用的L1 pingpong位, 保证跳过后Compute仍与自身载入的buffer配对
            bool curLoadBuf = loadPingPong_;

            // ================= 阶段 1: Prologue (预载入第一轮数据) =================
            if (tilesValid) {
                LoadBothL1<NotIdle>(tiles, iter.NIdx(), iter.FmapNIdx(kdIdx, padF), iter.TileKIdx(), coutC1Idx,
                                    coutC1Length, cinC1Idx, cinC1Length, loadPingPong_);
            }

            iter.Next();
            bool firstK = true;
            // ================= 阶段 2: Steady State (计算当前轮 + 预载入下一轮) =================
            while (iter.More()) {
                // winograd每个点位需要执行16次独立的mad计算
                // 由于dav上cube的issue queue大小为16,算上wait flag
                // 如果一次最多塞入8条mad指令后就会阻塞,进而block住整个scalar
                // 即便按批一次处理4个点，那么加上一个wait flag,也最多处理12个点就block住
                // 让下一轮的mte2无法执行,导致整体串行化
                // 所以这里用预取下一轮的数据的方式来解决
                HWBox nextTiles = iter.TileBox();
                bool nextValid = WinoIsValidD(iter.DIdx(), kdIdx, di, padF);
                segmentHasValidK = segmentHasValidK || nextValid;
                bool nextLoadBuf = loadPingPong_;

                if (nextValid) {
                    LoadBothL1<NotIdle>(nextTiles, iter.NIdx(), iter.FmapNIdx(kdIdx, padF), iter.TileKIdx(), coutC1Idx,
                                        coutC1Length, cinC1Idx, cinC1Length, loadPingPong_);
                }

                if (tilesValid) {
                    MmadCompute<NotIdle>(tiles, cRange.coutLength, coutC1Length, cRange.cinLength, cinC1Length, firstK,
                                         curLoadBuf);
                    firstK = false;
                }

                tilesValid = nextValid;
                curLoadBuf = nextLoadBuf;
                tiles = nextTiles;

                iter.Next();
            }

            // ================= 阶段 3: Epilogue (计算最后一轮数据) =================
            if (tilesValid) {
                MmadCompute<NotIdle>(tiles, cRange.coutLength, coutC1Length, cRange.cinLength, cinC1Length, firstK,
                                     curLoadBuf);
            }
        }
        return segmentHasValidK;
    }

    // 双边装载: fmap/dy各自从独立staging按fmapN/dyN寻址装入同一L1 pingpong半区
    template <bool NotIdle>
    __aicore__ inline void LoadBothL1(const HWBox& tiles, uint32_t dyN, uint32_t fmapN, uint32_t k1Idx,
                                      uint32_t coutC1Idx, uint32_t coutC1Length, uint32_t cinC1Idx,
                                      uint32_t cinC1Length, bool& l1PingPongFlag)
    {
        if constexpr (NotIdle) {
            NK1C1K0C0::CopyK0Params dyParams;
            dyParams.tiles = tiles.elements;
            dyParams.batchIdx = dyN;
            dyParams.k1Idx = k1Idx;
            dyParams.c1Idx = coutC1Idx;
            dyParams.c1Length = coutC1Length;

            NK1C1K0C0::CopyK0Params fmapParams;
            fmapParams.tiles = tiles.elements;
            fmapParams.batchIdx = fmapN;
            fmapParams.k1Idx = k1Idx;
            fmapParams.c1Idx = cinC1Idx;
            fmapParams.c1Length = cinC1Length;

            winoMmad_.LoadBothL1(dyStagingGm_, dyShape_, dyParams, fmapStagingGm_, fmapShape_, fmapParams,
                                 l1PingPongFlag);

            l1PingPongFlag = !l1PingPongFlag;
        }
    }

    template <bool NotIdle>
    __aicore__ inline void MmadCompute(const HWBox& tiles, uint32_t cout, uint32_t coutC1, uint32_t cin, uint32_t cinC1,
                                       bool firstK, bool l1PingPongFlag)
    {
        if constexpr (NotIdle) {
            winoMmad_.Compute(tiles, cout, coutC1, cin, cinC1, firstK, l1PingPongFlag);
        }
    }

    WinoMMAD<T, TilingT>& winoMmad_;
    const NK1C1K0C0::Shape<T>& fmapShape_;
    const NK1C1K0C0::Shape<T>& dyShape_;
    AscendC::GlobalTensor<T> fmapStagingGm_;
    AscendC::GlobalTensor<T> dyStagingGm_;
    bool loadPingPong_ = false;
};
} // namespace WinoDetail

#endif // CONV_BP_WINO_DETAIL_H
