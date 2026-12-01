/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * FmPartload5162：smallkernel fm_partload 的 5162（ConvFix）单文件模板（processor + 入口）。
 *
 * 场景：块窗口 x 全 cin 无法与 weight 一同驻留 L1（weight 可全载，fmap 需按 cin 分块）。
 * weight 全量驻留 B1；fmap 的窗口按 cin 块流过 A1 双缓冲；bias/scale/relu 全载 L1。
 *
 * 数据流：
 *   GM --MTE2--> L1(A1: 块窗口 x cinL1 双缓冲；B1: 权重全载 + bias/scale/relu)
 *   B1 --MTE1(Load2D)--> L0B(B2) --ConvFix--> L0C(半区乒乓累加, 尾块产 OutputT)
 *   L0C --Fixpipe(V516, COLUMN_MAJOR)--> GM(NCHW)
 *
 * 装载次序（用户要求）：
 *   L1：先 B1(weight) -> A1(fmap cin 块) -> bias 全载 L1 -> scale/relu 全载 L1；
 *   L0（每 N tile）：先 L0b(B1->B2 首块) -> biasBT -> scaleFB（MTE1 顺序队列上长拷贝
 *   先发，bias/scale 短拷贝排在其后）。
 *
 * 同步：
 *   - M<->MTE1 环（id=0/1，两方向分立，镜像 full_load_5162）；
 *   - A1 双缓冲：M<->MTE2 对，FREE/READY 同 id 成环（0/1 分别对应两个半区）；
 *   - bias/scale/relu L1：MTE2_MTE1 屏障；scale/relu FB：FIX_MTE1 复用屏障；
 *   - L0C 半区：M_FIX/FIX_M。
 */
#ifndef FM_PARTLOAD_5162_H
#define FM_PARTLOAD_5162_H

#include "conv2d_small_kernel_tile_ops_5162.h"

namespace small_conv_5162 {

using small_conv::FmapRange;
using small_conv::GroupPlan;
using small_conv::LoadChannelWiseL1FullLoad;
using small_conv::LoadWeightL1Tool;
using small_conv::SetupFmapGmBatchTool;
using small_conv::SetupGmTool;
using small_conv::SpatialChunk;

// A1 双缓冲事件（M<->MTE2 对，id 按半区区分；与 M<->MTE1 对 id 空间独立）。
constexpr event_t EVT5162_FM_A1_FREE0 = static_cast<event_t>(0);
constexpr event_t EVT5162_FM_A1_FREE1 = static_cast<event_t>(1);
constexpr event_t EVT5162_FM_A1_READY0 = static_cast<event_t>(0);
constexpr event_t EVT5162_FM_A1_READY1 = static_cast<event_t>(1);
// FB(ppbuf) 复用事件（FIX_MTE1 对）：上一 tile 的 Fixpipe 读完 FB 后释放。
constexpr event_t EVT5162_FM_FB_FREE = static_cast<event_t>(0);

template <typename BlockCtx, typename TilingData, typename Scheme>
struct FmPartloadProcessor5162 {
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using BiasT = typename BlockCtx::BiasT;
    using OutputT = typename BlockCtx::OutputT;
    using Output1T = typename BlockCtx::Output1T;
    using L0cT = typename BlockCtx::L0cT;
    static constexpr uint32_t GK0 = BlockCtx::GK0;
    static constexpr uint32_t GK0Fmap = BlockCtx::GK0Fmap;

    Scheme scheme_;
    SetupGmTool<BlockCtx, TilingData> setupGm_;
    SetupFmapGmBatchTool<BlockCtx, TilingData> setupFmapGmBatch_;
    LoadWeightL1Tool<BlockCtx, TilingData> loadWeight_;
    LoadBL0Tool5162<BlockCtx> loadBl0_;
    InitConvFixParamsTool5162<BlockCtx, TilingData> initConvFix_;
    ComputeTool5162<BlockCtx, TilingData> compute_;
    LoadBiasBTTool5162<BlockCtx, TilingData> loadBiasToBt_;
    CopyOutTool5162<BlockCtx, TilingData> copyOut_;

    __aicore__ inline event_t A1FreeEv(uint32_t buf) const
    {
        return (buf == 0) ? EVT5162_FM_A1_FREE0 : EVT5162_FM_A1_FREE1;
    }
    __aicore__ inline event_t A1ReadyEv(uint32_t buf) const
    {
        return (buf == 0) ? EVT5162_FM_A1_READY0 : EVT5162_FM_A1_READY1;
    }

    // L0C 布局步长：累加态乘 int32/OutputT 字节比，尾块去因子（镜像 legacy 尾块覆盖）。
    __aicore__ inline void SetL0CStride(uint32_t curHo, uint32_t curWo, bool isLast) const
    {
        uint32_t factor = isLast ? 1u : static_cast<uint32_t>(sizeof(L0cT) / sizeof(OutputT));
        ConvStrideBitModeParams strideParams;
        strideParams.SetLoop3DstStride(curWo * factor);
        strideParams.SetLoop4DstStride(curHo * curWo * factor);
        SetConvStridePara(strideParams);
    }

    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        if (!blockCtx.active || blockCtx.actualCo == 0 || blockCtx.singleCoreBatch == 0) {
            return;
        }
        uint32_t khkw = tiling.kernelHxkernelW;
        uint32_t cinL1 = static_cast<uint32_t>(tiling.cinAInCore);
        if (cinL1 == 0 || khkw == 0) {
            return;
        }
        uint32_t cinAlignedFmap = blockCtx.cinAlignedFmap;
        uint32_t cinBlocks = static_cast<uint32_t>(CeilDiv(cinAlignedFmap, cinL1));
        uint32_t kL0 = static_cast<uint32_t>(tiling.kL0);
        if (kL0 == 0) {
            return;
        }
        uint32_t l1ResFactor = sizeof(L0cT) / sizeof(OutputT);

        bool hasBias = tiling.hasBias != 0;
        bool vecQuant = tiling.quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT);
        bool vecRelu = tiling.reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU);

        // ---- 每块 A1 缓冲容量（最大 chunk 窗口 x cinL1） ----
        uint32_t maxHi = (blockCtx.hoL0 - 1) * tiling.strideH + tiling.dilationH * (tiling.kh - 1) + 1;
        if (maxHi > static_cast<uint32_t>(tiling.hin)) {
            maxHi = static_cast<uint32_t>(tiling.hin);
        }
        uint32_t maxWi = (blockCtx.woL0 - 1) * tiling.strideW + tiling.dilationW * (tiling.kw - 1) + 1;
        if (maxWi > static_cast<uint32_t>(tiling.win)) {
            maxWi = static_cast<uint32_t>(tiling.win);
        }
        uint32_t al1Elems = maxHi * maxWi * cinL1;
        uint32_t al1BufBytes = al1Elems * sizeof(FmapT);
        uint32_t bl1Elems = blockCtx.k1Total * blockCtx.n1PerCore * GN0 * GK0;

        // ---- TPipe 分配（CO1 最先，落到统一池基址；A1 -> B1 -> bias/scale/relu -> BT） ----
        TPipe pipe;
        TBuf<TPosition::B2> bl0Buf;
        TBuf<TPosition::CO1> l0cBuf;
        TBuf<TPosition::A1> a1Buf;
        TBuf<TPosition::B1> b1Buf;
        TBuf<TPosition::B1> biasL1Buf;
        TBuf<TPosition::B1> scaleL1Buf;
        TBuf<TPosition::B1> reluL1Buf;
        TBuf<TPosition::C2> btBuf;
        pipe.InitBuffer(bl0Buf, L1B_SIZE_5162);
        pipe.InitBuffer(l0cBuf, L1C_SIZE_5162);
        pipe.InitBuffer(a1Buf, 2 * al1BufBytes);
        pipe.InitBuffer(b1Buf, bl1Elems * sizeof(WeightT));
        if (hasBias) {
            pipe.InitBuffer(biasL1Buf,
                            static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(BiasT), BT_ALIGN_5162)));
        }
        if (vecQuant) {
            pipe.InitBuffer(scaleL1Buf, static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(uint64_t), 32)));
        }
        if (vecRelu) {
            pipe.InitBuffer(reluL1Buf, static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(float), 32)));
        }
        pipe.InitBuffer(btBuf, static_cast<uint32_t>(AlignB(tiling.nL0 * sizeof(L0cT), BT_ALIGN_5162)));

        LocalTensor<WeightT> bl0 = bl0Buf.Get<WeightT>();
        LocalTensor<L0cT> wholeCl0 = l0cBuf.Get<L0cT>();
        LocalTensor<OutputT> wholeL1Res = l0cBuf.Get<OutputT>();
        LocalTensor<WeightT> bl1 = b1Buf.Get<WeightT>();
        LocalTensor<L0cT> biasBT = btBuf.Get<L0cT>();
        LocalTensor<FmapT> al1Base = a1Buf.Get<FmapT>();
        LocalTensor<BiasT> biasL1;
        if (hasBias) {
            biasL1 = biasL1Buf.Get<BiasT>();
        }
        LocalTensor<uint64_t> scaleL1;
        if (vecQuant) {
            scaleL1 = scaleL1Buf.Get<uint64_t>();
        }
        LocalTensor<float> reluL1;
        if (vecRelu) {
            reluL1 = reluL1Buf.Get<float>();
        }

        // 标量量化/激活（一次读取缓存）；无量化时 deq=1.0。
        SetFixpipePreQuantFlag(DEQ_SCALAR_ONE);
        InitScalarPostProc(tiling, ep);

        // 入口 arm：L0B 环两方向各一次；FB（若启用）初始空闲。
        SetFlag<HardEvent::M_MTE1>(EVT5162_L0B_FREE);
        SetFlag<HardEvent::M_MTE1>(EVT5162_BL0_DONE);
        if (ep != nullptr && (vecQuant || vecRelu)) {
            SetFlag<HardEvent::FIX_MTE1>(EVT5162_FM_FB_FREE);
        }

        uint32_t l1ResPp = 0;
        bool firstTile = true;
        bool anyTile = false;

        for (uint32_t groupIter = 0; groupIter < scheme_.GroupIters(blockCtx); groupIter++) {
            GroupPlan groupPlan = scheme_.GroupAt(blockCtx, tiling, groupIter);
            if (!groupPlan.valid) {
                continue;
            }
            blockCtx.actualCo = groupPlan.actualCo;
            if (blockCtx.actualCo == 0) {
                continue;
            }

            GlobalTensor<FmapT> fmapGm;
            GlobalTensor<WeightT> filterGm;
            GlobalTensor<BiasT> biasGm;
            GlobalTensor<OutputT> outputGm;
            GlobalTensor<Output1T> output1Gm;
            GlobalTensor<uint64_t> scale0Gm;
            GlobalTensor<uint64_t> scale1Gm;
            GlobalTensor<float> reluWeight0Gm;
            GlobalTensor<float> reluWeight1Gm;
            setupGm_(blockCtx, tiling, x, filter, bias, y, ep, groupIter, groupPlan.groupCoutOff,
                     groupPlan.groupChanOff, scheme_.OutBaseOff(blockCtx, tiling), fmapGm, filterGm, biasGm, outputGm,
                     output1Gm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);

            // ---- L1B：weight 全载 B1（最先，B1->B2 是关键路径） ----
            loadWeight_(blockCtx, tiling, filterGm, bl1);
            SetFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_DONE);
            WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_DONE);

            for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
                setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, fmapGm);

                typename Scheme::ChunkIter chunkIter;
                SpatialChunk chunk;
                for (bool more = scheme_.ChunkFirst(blockCtx, tiling, chunkIter, chunk); more;
                     more = scheme_.ChunkNext(blockCtx, tiling, chunkIter, chunk)) {
                    uint32_t curHo = blockCtx.hoL0;
                    if (chunkIter.hoOff + curHo > blockCtx.actualHo) {
                        curHo = blockCtx.actualHo - chunkIter.hoOff;
                    }
                    uint32_t curWo = blockCtx.woL0;
                    if (chunkIter.woOff + curWo > blockCtx.actualWo) {
                        curWo = blockCtx.actualWo - chunkIter.woOff;
                    }
                    // chunk 窗口（A1 只驻留本 chunk 窗口）的 FMatrix + 步进起点 0
                    initConvFix_.SetFMatrixWindow(ChunkRange(blockCtx, tiling, chunk, chunkIter, curHo));
                    initConvFix_.SetChunkStepPos(curHo, curWo, 0, 0, tiling);
                    uint32_t windowElems = chunk.curHi * chunk.curWi;

                    for (uint32_t nOff = 0; nOff < blockCtx.actualCo; nOff += tiling.nL0) {
                        uint32_t curN = tiling.nL0;
                        if (nOff + curN > blockCtx.actualCo) {
                            curN = blockCtx.actualCo - nOff;
                        }
                        if (!firstTile) {
                            WaitFlag<HardEvent::FIX_M>(EVT5162_FIX_M);
                        }

                        // ---- A1 双缓冲：arm 两个半区空闲，预载 cin 块 0 ----
                        SetFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE0);
                        SetFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE1);
                        WaitFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE0);
                        PrefetchFmapBlock(blockCtx, tiling, chunk, fmapGm, al1Base, 0, 0, al1Elems, cinL1);
                        SetFlag<HardEvent::MTE2_M>(EVT5162_FM_A1_READY0);

                        // ---- 首 tile：在 fmap 之后装载 bias/scale/relu 到 L1（用户次序） ----
                        if (firstTile) {
                            LoadBiasScaleReluL1(tiling, blockCtx, biasGm, scale0Gm, reluWeight0Gm, biasL1, scaleL1,
                                                reluL1, hasBias, vecQuant, vecRelu);
                            SetFlag<HardEvent::MTE2_MTE1>(EVT5162_BIAS_L1_DONE);
                            WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BIAS_L1_DONE);
                        }

                        initConvFix_.SetKernel(tiling, curN);

                        // ---- L0b 首块先发（B1 -> B2） ----
                        uint32_t blk0Aligned = (cinL1 < cinAlignedFmap) ? cinL1 : cinAlignedFmap;
                        uint32_t blk0KExtent = blk0Aligned * khkw;
                        uint32_t blk0Iters = static_cast<uint32_t>(CeilDiv(blk0KExtent, kL0));
                        uint32_t firstCurKAL0 = (kL0 < blk0KExtent) ? kL0 : blk0KExtent;
                        uint32_t firstCurK = static_cast<uint32_t>(AlignB(firstCurKAL0, GK0));
                        WaitFlag<HardEvent::M_MTE1>(EVT5162_L0B_FREE);
                        loadBl0_(blockCtx, bl0, bl1, 0, firstCurK, nOff, curN);
                        SetFlag<HardEvent::MTE1_M>(EVT5162_BL0_DONE);
                        WaitFlag<HardEvent::MTE1_M>(EVT5162_BL0_DONE);

                        // ---- biasBT ----
                        if (hasBias) {
                            SetFlag<HardEvent::M_MTE1>(EVT5162_BT_REUSE);
                            WaitFlag<HardEvent::M_MTE1>(EVT5162_BT_REUSE);
                            loadBiasToBt_(biasBT, biasL1, nOff, curN);
                        }
                        // ---- scaleFB + 每 tile FixPipe 配置 ----
                        ConfigFixPipePerTile(nOff, curN, ep, scaleL1, reluL1, vecQuant, vecRelu);

                        bool singleKWhole = (cinBlocks == 1) && (blk0Iters == 1);

                        // ---- cin 块双缓冲主循环 ----
                        for (uint32_t kl1 = 0; kl1 < cinBlocks; kl1++) {
                            uint32_t buf = kl1 & 1u;
                            uint32_t nbuf = buf ^ 1u;
                            uint32_t blockCinStart = kl1 * cinL1;
                            uint32_t curCinAligned = cinAlignedFmap - blockCinStart;
                            if (curCinAligned > cinL1) {
                                curCinAligned = cinL1;
                            }

                            WaitFlag<HardEvent::MTE2_M>(A1ReadyEv(buf));
                            if (kl1 + 1 < cinBlocks) {
                                WaitFlag<HardEvent::M_MTE2>(A1FreeEv(nbuf));
                                PrefetchFmapBlock(blockCtx, tiling, chunk, fmapGm, al1Base, nbuf, kl1 + 1, al1Elems,
                                                  cinL1);
                                SetFlag<HardEvent::MTE2_M>(A1ReadyEv(nbuf));
                            }

                            uint32_t kExtent = curCinAligned * khkw;
                            uint32_t kIters = static_cast<uint32_t>(CeilDiv(kExtent, kL0));
                            for (uint32_t kl0 = 0; kl0 < kIters; kl0++) {
                                uint32_t kOffInner = kl0 * kL0;
                                uint32_t curKAL0 = kExtent - kOffInner;
                                if (curKAL0 > kL0) {
                                    curKAL0 = kL0;
                                }
                                uint32_t curK = static_cast<uint32_t>(AlignB(curKAL0, GK0));
                                bool isLast = (kl1 == cinBlocks - 1) && (kl0 == kIters - 1);
                                bool firstK = (kl1 == 0) && (kl0 == 0);

                                // B2：首块已在 tile 起点预载，其余在此装载
                                if (!firstK) {
                                    uint32_t kOffGlobal = blockCinStart * khkw + kOffInner;
                                    WaitFlag<HardEvent::M_MTE1>(EVT5162_L0B_FREE);
                                    loadBl0_(blockCtx, bl0, bl1, kOffGlobal, curK, nOff, curN);
                                    SetFlag<HardEvent::MTE1_M>(EVT5162_BL0_DONE);
                                    WaitFlag<HardEvent::MTE1_M>(EVT5162_BL0_DONE);
                                }
                                SetL0CStride(curHo, curWo, isLast);

                                ConvFixBitModeParams convFixParams = compute_.MakeParams(hasBias, firstK, singleKWhole);
                                uint32_t processCin = curKAL0 / khkw;
                                if (isLast && processCin > 0) {
                                    uint32_t modValue = static_cast<uint32_t>(tiling.orgCi) % processCin;
                                    if (modValue > 0) {
                                        processCin = modValue;
                                    }
                                }
                                convFixParams.SetCin(static_cast<uint16_t>(processCin));
                                if (isLast) {
                                    compute_.template SetTailPostProcEx<OutputT>(tiling, convFixParams);
                                }

                                uint32_t aOff = (kOffInner / khkw) * windowElems;
                                uint32_t half = l1ResPp & 1u;
                                uint32_t preHalf = (l1ResPp + 1u) & 1u;
                                uint32_t halfOff = half * L1C_HALF_ELEMS;
                                uint32_t preOff = preHalf * L1C_HALF_ELEMS;
                                LocalTensor<FmapT> aSlice = al1Base[buf * al1Elems + aOff];
                                LocalTensor<L0cT> cl0Dst = wholeCl0[halfOff];
                                LocalTensor<L0cT> cl0Src = wholeCl0[preOff];
                                LocalTensor<OutputT> resDst = wholeL1Res[halfOff * l1ResFactor];
                                if (!isLast) {
                                    if (firstK && hasBias) {
                                        compute_.ConvFixAccum(cl0Dst, aSlice, bl0, biasBT, convFixParams);
                                    } else {
                                        compute_.ConvFixAccum(cl0Dst, aSlice, bl0, cl0Src, convFixParams);
                                    }
                                } else {
                                    if (singleKWhole) {
                                        compute_.ConvFixSingle(resDst, aSlice, bl0, biasBT, hasBias, convFixParams);
                                    } else {
                                        compute_.ConvFixFinal(resDst, aSlice, bl0, cl0Src, convFixParams);
                                    }
                                }
                                l1ResPp++;
                                SetFlag<HardEvent::M_MTE1>(EVT5162_L0B_FREE);
                                if (isLast) {
                                    SetFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
                                    WaitFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
                                }
                            }
                            // 本 cin 块 A1 半区释放（M 侧 ConvFix 已消费）
                            SetFlag<HardEvent::M_MTE2>(A1FreeEv(buf));
                        }

                        // A1 双缓冲排空（每 tile 重新 arm，成对消费）
                        WaitFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE0);
                        WaitFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE1);

                        // ---- CopyOut ----
                        anyTile = true;
                        uint32_t resHalf = (l1ResPp & 1u) ^ 1u;
                        copyOut_.template DoCopyOut<OutputT, L0cT>(
                            blockCtx, tiling, y, wholeL1Res, resHalf, L1C_HALF_ELEMS, chunk.outOff, chunk.fpMSize,
                            chunk.curMAlign, curN, chunk.fpDnNum, chunk.fpDstDnStride, nOff, groupPlan.groupCoutOff);
                        SetFlag<HardEvent::FIX_M>(EVT5162_FIX_M);

                        if (ep != nullptr && (vecQuant || vecRelu)) {
                            SetFlag<HardEvent::FIX_MTE1>(EVT5162_FM_FB_FREE);
                        }
                        firstTile = false;
                    }
                }
            }
        }

        WaitFlag<HardEvent::M_MTE1>(EVT5162_L0B_FREE);
        WaitFlag<HardEvent::M_MTE1>(EVT5162_BL0_DONE);
        if (anyTile) {
            WaitFlag<HardEvent::FIX_M>(EVT5162_FIX_M);
        }
    }

private:
    // chunk 窗口 FmapRange（A1 只驻留本 chunk 窗口；padBottom 按真实底边推算）。
    __aicore__ inline FmapRange ChunkRange(const BlockCtx& blockCtx, const TilingData& tiling,
                                           const SpatialChunk& chunk, typename Scheme::ChunkIter& it,
                                           uint32_t curHo) const
    {
        FmapRange w;
        w.curHi = chunk.curHi;
        w.padTop = chunk.padTop;
        w.hiStart = chunk.hiLoadOff;
        w.curWi = chunk.curWi;
        w.padLeft = chunk.padLeft;
        w.padRight = chunk.padRight;
        w.wiStart = chunk.wiLoadOff;
        w.orgWin = chunk.curWi;
        uint32_t hiEnd = (blockCtx.hoIdxStart + it.hoOff + curHo - 1) * tiling.strideH +
                         tiling.dilationH * (tiling.kh - 1);
        uint32_t bottom = static_cast<uint32_t>(tiling.hin) + tiling.padTop;
        w.padBottom = (hiEnd >= bottom) ? (hiEnd - bottom + 1) : 0;
        return w;
    }

    // 仅发起 GM->A1 装载（调用方负责 Wait M_MTE2 空闲 + Set MTE2_M 就绪）。
    __aicore__ inline void PrefetchFmapBlock(const BlockCtx& blockCtx, const TilingData& tiling,
                                             const SpatialChunk& chunk, const GlobalTensor<FmapT>& fmapGm,
                                             LocalTensor<FmapT>& al1Base, uint32_t buf, uint32_t blkIdx,
                                             uint32_t al1Elems, uint32_t cinL1) const
    {
        uint32_t cinOff = blkIdx * cinL1;
        uint32_t curCinOri = static_cast<uint32_t>(tiling.singleCoreCi) - cinOff;
        if (curCinOri > cinL1) {
            curCinOri = cinL1;
        }
        LocalTensor<FmapT> dst = al1Base[buf * al1Elems];
        scheme_.LoadFmapWindow(tiling, fmapGm, dst, chunk.curHi, chunk.hiLoadOff, chunk.curWi, chunk.wiLoadOff, cinOff,
                               curCinOri);
    }

    __aicore__ inline void LoadBiasScaleReluL1(const TilingData& tiling, const BlockCtx& blockCtx,
                                               const GlobalTensor<BiasT>& biasGm,
                                               const GlobalTensor<uint64_t>& scale0Gm,
                                               const GlobalTensor<float>& reluWeight0Gm, LocalTensor<BiasT>& biasL1,
                                               LocalTensor<uint64_t>& scaleL1, LocalTensor<float>& reluL1, bool hasBias,
                                               bool vecQuant, bool vecRelu) const
    {
        if (hasBias) {
            LoadChannelWiseL1FullLoad<BiasT>(biasL1, biasGm[0], blockCtx.actualCo);
        }
        if (vecQuant) {
            LoadChannelWiseL1FullLoad<uint64_t>(scaleL1, scale0Gm[0], blockCtx.actualCo);
        }
        if (vecRelu) {
            LoadChannelWiseL1FullLoad<float>(reluL1, reluWeight0Gm[0], blockCtx.actualCo);
        }
    }

    // 标量量化/激活一次读取（ExtendConv2D 场景）。
    __aicore__ inline void InitScalarPostProc(const TilingData& tiling, const ExtendParams* ep) const
    {
        if (ep == nullptr) {
            return;
        }
        if (tiling.quantMode0 == static_cast<uint8_t>(QuantModeType::SCALAR_QUANT)) {
            GlobalTensor<uint64_t> scaleGm;
            scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale0));
            SetFixpipePreQuantFlag(scaleGm.GetValue(0));
        }
        if (tiling.reluMode0 == static_cast<uint8_t>(ReluMode::SCALAR_RELU)) {
            GlobalTensor<float> reluGm;
            reluGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight0));
            FixPipeReluAlphaBitModeParams reluAlpha;
            reluAlpha.SetPreValue(static_cast<uint32_t>(reluGm.GetValue(0)));
            SetFixPipeReluAlpha(reluAlpha);
        }
    }

    // 每 N tile：scale/relu L1 -> FB（ppbuf）+ SetFixPipeConfig（带 FB 地址）。
    __aicore__ inline void ConfigFixPipePerTile(uint32_t nOff, uint32_t curN, const ExtendParams* ep,
                                                const LocalTensor<uint64_t>& scaleL1, const LocalTensor<float>& reluL1,
                                                bool vecQuant, bool vecRelu) const
    {
        if (ep == nullptr || (!vecQuant && !vecRelu)) {
            initConvFix_.SetFixPipeConfigFB(false, 0, false, 0);
            return;
        }
        uint32_t curNAlign = static_cast<uint32_t>(AlignB(curN, GN0));
        WaitFlag<HardEvent::FIX_MTE1>(EVT5162_FM_FB_FREE);
        uint64_t quantAddr = 0;
        uint64_t reluAddr = 0;
        if (vecQuant) {
            LocalTensor<uint64_t> scaleFB(TPosition::C2PIPE2GM, 0, curNAlign);
            DataCopyParams sp;
            sp.blockCount = 1;
            // PRE_QUANT 块按 128B 编址：blockLen（32B 单位）需 4 对齐（镜像 legacy LoadChannelWiseFB）
            sp.blockLen = static_cast<uint16_t>(AlignB(CeilDiv(curNAlign * sizeof(uint64_t), 32), 4));
            sp.srcStride = 0;
            sp.dstStride = 0;
            sp.postProcBufBlock = static_cast<uint8_t>(PostProcBufBlockMode::PRE_QUANT);
            DataCopy<uint64_t>(scaleFB, scaleL1[nOff], sp);
            quantAddr = CeilDiv(scaleFB.GetPhyAddr(), 128);
        }
        if (vecRelu) {
            LocalTensor<float> reluFB(TPosition::C2PIPE2GM, 0, curNAlign);
            DataCopyParams rp;
            rp.blockCount = 1;
            rp.blockLen = static_cast<uint16_t>(CeilDiv(curNAlign * sizeof(float), 32));
            rp.srcStride = 0;
            rp.dstStride = 0;
            rp.postProcBufBlock = static_cast<uint8_t>(PostProcBufBlockMode::PRE_RELU);
            DataCopy<float>(reluFB, reluL1[nOff], rp);
            reluAddr = CeilDiv(reluFB.GetPhyAddr(), 64);
        }
        initConvFix_.SetFixPipeConfigFB(vecQuant, quantAddr, vecRelu, reluAddr);
    }
};

// ---------------------------------------------------------------- 入口（单文件模板）
// host 5162 窄门（GetSmallKernelValFor5162）仅对 fmap 不全载 / weight 全载的 fm 场景下发该 key。
// 空间切分固定 HwScheme（5162 仅 HW-mode）。
template <typename FmapT, typename WeightT, typename BiasT, typename OutputT, typename Output1T, bool IsNHWCin,
          bool IsNHWCout, small_conv::ConvFormat WeightFmt, typename TilingData>
struct FmPartloadPipeline5162 {
    using Traits = SmallTraits5162<FmapT, WeightT, BiasT, OutputT, Output1T>;
    using BlockCtxT = small_conv::BlockCtx<Traits, IsNHWCin, IsNHWCout, WeightFmt>;
    using Scheme = small_conv::HwScheme<BlockCtxT, TilingData>;

    __aicore__ inline void operator()(const TilingData& tiling, GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
                                      const ExtendParams* ep) const
    {
        small_conv::BlockScheduler<BlockCtxT, TilingData, Scheme> scheduler;
        BlockCtxT blockCtx = scheduler(tiling);
        if (!blockCtx.active || blockCtx.actualCo == 0) {
            return;
        }
        FmPartloadProcessor5162<BlockCtxT, TilingData, Scheme> processor;
        processor(blockCtx, tiling, x, filter, bias, y, ep);
    }
};

} // namespace small_conv_5162

#endif // FM_PARTLOAD_5162_H
