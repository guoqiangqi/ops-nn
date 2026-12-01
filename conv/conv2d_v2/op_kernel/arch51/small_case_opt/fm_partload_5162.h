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
 *   L0（每 N tile）：LoadBL0 -> LoadBiasBT -> MOVL1_TP_PPB 三个 MTE1 拷贝连续入队，
 *   统一一次 Set/Wait<MTE1_M> 屏障覆盖；B2 半区由上一 tile 末预取（早装载），
 *   done 等待推迟到 ConvFix 前。
 *
 * 流水（每 tile）：
 *   ConvFix(N) ‖ fixpipe(N-1)（L0C 半区 pending 乒乓）‖ LoadB2(N+1)（tile 末预取，
 *   与尾 ConvFix 并行）‖ LoadA1(下一 unit)（unit 顶部预取，模式A 整 unit 复用驻留块）。
 *
 * 同步：
 *   - M<->MTE1 环（id=0/1，两方向共用，镜像 full_load_5162）；
 *   - A1 双缓冲：M<->MTE2 对，FREE/READY 同 id 成环（0/1 分别对应两个半区）；
 *   - bias/scale/relu L1：MTE2_MTE1 屏障；scale/relu FB：FIX_MTE1 复用屏障；
 *   - L0C 半区：M_FIX/FIX_M。
 */
#ifndef FM_PARTLOAD_5162_H
#define FM_PARTLOAD_5162_H

#include "conv2d_small_kernel_tile_ops_5162.h"

namespace small_conv_5162 {

using small_conv::ChunkPeek;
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

    __aicore__ inline event_t A1FreeEv(uint32_t bufferIndex) const
    {
        return (bufferIndex == 0) ? EVT5162_FM_A1_FREE0 : EVT5162_FM_A1_FREE1;
    }
    __aicore__ inline event_t A1ReadyEv(uint32_t bufferIndex) const
    {
        return (bufferIndex == 0) ? EVT5162_FM_A1_READY0 : EVT5162_FM_A1_READY1;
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

        // BT/PPB 尽量全载：整 co 装得下物理容量则一次载入、后续按 nOff 偏移复用；否则按 tile 切片。
        uint32_t btElemsFull = static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(L0cT), BT_ALIGN_5162) /
                                                     sizeof(L0cT));
        bool fullBt = hasBias && (static_cast<uint64_t>(btElemsFull) * sizeof(L0cT) <= BT_BYTES_5162);
        // PPB 2KB 均分两半：scale(PRE_QUANT) 与 relu(PRE_RELU) 各 1KB、互不覆盖，可同时全载。
        bool fullPpbScale = vecQuant &&
                            (static_cast<uint64_t>(tiling.singleCoreCo) * sizeof(uint64_t) <= PPB_HALF_BYTES_5162);
        bool fullPpbRelu = vecRelu &&
                           (static_cast<uint64_t>(tiling.singleCoreCo) * sizeof(float) <= PPB_HALF_BYTES_5162);
        // 任一半走 per-tile 覆写时，才需在每个 tile 前等上一 tile 的 FixPipe 释放 PPB。
        bool needPpbFree = (vecQuant && !fullPpbScale) || (vecRelu && !fullPpbRelu);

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

        // ---- 手工地址布局（参考 arch35 fm_partload，无 TPipe/TBuf）----
        // L1(A1/B1 共享) 偏移链：A1(双缓冲) -> B1(全载) -> bias -> scale -> relu；容量由 host 校验。
        uint32_t al1TotalBytes = 2 * al1BufBytes;
        uint32_t bl1Bytes = static_cast<uint32_t>(bl1Elems * sizeof(WeightT));
        // CO1别名避让：camodle上L0C（CO1）与L1统一池 1:1别名（CONV_TO_DST 足迹 = 每（n,k））
        //  半区 mAlign x GN0 个L0cT、双半区pingpong， A1若从池偏移0起排会被L0c写覆盖
        //  半区间距从物理地址128KB压缩为co1HalfElems，A1/B1 整体后移 2x半区跨度（mAlign x GN0 x 4B）
        //  恒为0x400倍数，保持dst的M0-tile对齐）
        // 2x半区跨度
        uint32_t co1HalfElems = static_cast<uint32_t>(AlignB(blockCtx.hoL0 * blockCtx.woL0, small_conv::GN0)) * GN0 *
                                (CeilDiv(tiling.nL0, GN0));
        uint32_t al1Off = 2 * co1HalfElems * sizeof(L0cT);
        uint32_t bl1Off = static_cast<uint32_t>(AlignB(al1Off + al1TotalBytes, ADDR_ALIGN_SIZE));
        uint32_t biasStep = hasBias ?
                                static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(BiasT), ADDR_ALIGN_SIZE)) :
                                0;
        uint32_t biasOff = static_cast<uint32_t>(AlignB(bl1Off + bl1Bytes, ADDR_ALIGN_SIZE));
        uint32_t scaleStep = vecQuant ? static_cast<uint32_t>(
                                            AlignB(tiling.singleCoreCo * sizeof(uint64_t), ADDR_ALIGN_SIZE)) :
                                        0;
        uint32_t scaleOff = static_cast<uint32_t>(AlignB(biasOff + biasStep, ADDR_ALIGN_SIZE));
        uint32_t reluOff = static_cast<uint32_t>(AlignB(scaleOff + scaleStep, ADDR_ALIGN_SIZE));

        // B2(L0B) / CO1(L0C) / BT / FB(ppbuf) 各自 TPosition 基址，偏移 0。
        LocalTensor<WeightT> bl0(TPosition::B2, 0, static_cast<uint32_t>(L1B_SIZE_5162 / sizeof(WeightT)));
        uint32_t bl0HalfElems = static_cast<uint32_t>((L1B_SIZE_5162 / 2) / sizeof(WeightT)); // B2 乒乓半区
        LocalTensor<L0cT> wholeCl0(TPosition::CO1, 0, static_cast<uint32_t>(L1C_SIZE_5162 / sizeof(L0cT)));
        LocalTensor<OutputT> wholeL1Res(TPosition::CO1, 0, static_cast<uint32_t>(L1C_SIZE_5162 / sizeof(OutputT)));
        LocalTensor<FmapT> al1Base(TPosition::A1, al1Off, static_cast<uint32_t>(2 * al1Elems));
        LocalTensor<WeightT> bl1(TPosition::B1, bl1Off, bl1Elems);
        uint32_t btElems = fullBt ?
                               btElemsFull :
                               static_cast<uint32_t>(AlignB(tiling.nL0 * sizeof(L0cT), BT_ALIGN_5162) / sizeof(L0cT));
        LocalTensor<L0cT> biasBT(TPosition::C2, 0, btElems);
        LocalTensor<BiasT> biasL1;
        if (hasBias) {
            biasL1 = LocalTensor<BiasT>(TPosition::B1, biasOff, static_cast<uint32_t>(tiling.singleCoreCo));
        }
        LocalTensor<uint64_t> scaleL1;
        if (vecQuant) {
            scaleL1 = LocalTensor<uint64_t>(TPosition::B1, scaleOff, static_cast<uint32_t>(tiling.singleCoreCo));
        }
        LocalTensor<float> reluL1;
        if (vecRelu) {
            reluL1 = LocalTensor<float>(TPosition::B1, reluOff, static_cast<uint32_t>(tiling.singleCoreCo));
        }

        // 标量量化/激活（一次读取缓存）；无量化时 deq=1.0。
        SetFixpipePreQuantFlag(DEQ_SCALAR_ONE);
        InitScalarPostProc(tiling, ep);

        // 入口 arm：B2(L0B) 两半乒乓，0/1 事件作为 B2 两半空闲环（镜像 legacy ReduceKOpenL0BPingPong）；
        // A1 两块乒乓同样在此 prime 一次（跨 tile 连续，不再每 tile 重 arm）。
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE0);
        SetFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE1);
        if (ep != nullptr && needPpbFree) {
            SetFlag<HardEvent::FIX_MTE1>(EVT5162_FM_FB_FREE);
        }

        uint32_t l0cResultTurn = 0;
        uint32_t bl0HalfTurn = 0;     // B2(L0B) 乒乓步进（跨 tile 连续，保证地址轮换）
        uint32_t al1Block0Buf = 0;    // 当前 unit 的 A1 block0 所在缓冲（0/1）
        bool al1Block0Loaded = false; // 当前 unit 的 A1 block0 是否已预取就绪
        bool firstTile = true;
        // A1FullK（cinBlocks==1）：unit=chunk 的全部 N tile 复用同一块 A1（READY 只消费一次，
        // unit 末释放），unit 间两块乒乓（unit 顶部预取下一 unit，与整个 unit 计算重叠）。
        bool a1FullK = (cinBlocks == 1);
        bool al1NextPrefetched = false; // 模式A：下一 unit 的 A1 是否已预取
        // B2 半区：tile 末（M_FIX 屏障前）预取下一 N tile 的首块（早装载，与本 tile 尾 ConvFix 并行），
        // done 等待推迟到 ConvFix 前——pong 搬运不再被 ping 的 mmad 挡住。
        bool bl0Prefetched = false;
        uint32_t bl0PrefetchedHalf = 0;

        // L0C 结果半区 2 级流水（与每 tile 的 mmad 次数无关）：每个半区维护 pending
        // （该半区是否仍有未消费的 fixpipe）。写某半区前若 pending 则等该半区 fixpipe；
        // fixpipe 后把该半区置 pending。入口 prime 两半。
        bool l0cHalfPending[2] = {true, true};
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(1));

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

            // ---- L1 装载（weight 最先；bias/scale/relu 放到 fmap 之前）----
            // B1->B2 是关键路径：weight 先发，BL1_DONE 只门控首个 LoadBL0；fmap 不参与该门控。
            loadWeight_(blockCtx, tiling, filterGm, bl1);
            SetFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_DONE);
            // bias/scale/relu 依赖链：LoadBiasBT/MOVL1_TP_PPB 只等这些 L1 装载，不等 fmap。
            if (hasBias) {
                LoadChannelWiseL1FullLoad<BiasT>(biasL1, biasGm[0], blockCtx.actualCo);
            }
            if (vecQuant) {
                LoadChannelWiseL1FullLoad<uint64_t>(scaleL1, scale0Gm[0], blockCtx.actualCo);
            }
            if (vecRelu) {
                LoadChannelWiseL1FullLoad<float>(reluL1, reluWeight0Gm[0], blockCtx.actualCo);
            }
            if (hasBias || vecQuant || vecRelu) {
                SetFlag<HardEvent::MTE2_MTE1>(EVT5162_BIAS_L1_DONE);
            }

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
                    initConvFix_.SetFMatrixWindow(tiling, ChunkRange(blockCtx, tiling, chunk, chunkIter, curHo));
                    initConvFix_.SetChunkStepPos(curHo, curWo, 0, 0, tiling);
                    uint32_t windowElems = chunk.curHi * chunk.curWi;

                    // 参考老 5162 kernel：ReduceK 仅在 `loadAL1Flag || !kAL1fullload` 时重载 A1。
                    // A1 两块乒乓：block0 由上一 tile 跨 tile 预取到 al1Block0Buf 缓冲；首个 unit 首次预载（见下）。

                    for (uint32_t nOff = 0; nOff < blockCtx.actualCo; nOff += tiling.nL0) {
                        uint32_t curN = tiling.nL0;
                        if (nOff + curN > blockCtx.actualCo) {
                            curN = blockCtx.actualCo - nOff;
                        }
                        bool firstNTile = (nOff == 0);
                        bool lastNTile = (nOff + tiling.nL0 >= blockCtx.actualCo);
                        bool hasNextN = !lastNTile;
                        ChunkPeek nextChunkPeek;
                        bool hasNextChunk = scheme_.PeekNextWindow(blockCtx, tiling, chunkIter, nextChunkPeek);
                        bool hasNextBatch = (batchIdx + 1 < blockCtx.singleCoreBatch);
                        // 模式B：下一 N tile（同 window）/ 下一 chunk / 下一 batch 的 block0 都要预取
                        bool hasNextUnit = hasNextN || hasNextChunk || hasNextBatch;
                        // 模式A：unit=chunk，N tile 内复用同一块 A1，只在 chunk/batch 间乒乓
                        bool hasNextUnitFullK = hasNextChunk || hasNextBatch;

                        // ---- A1（只发起装载；完成等待推迟，见 cin 块循环）----
                        // 模式A：unit 首 tile 装载（或沿用上一 unit 顶部发出的预取），并把下一 unit 预取
                        // 到另一块（乒乓机制不变）；unit 内全部 N tile 复用驻留块（4 mmad / 1 LoadAL1）。
                        if (a1FullK) {
                            if (firstNTile) {
                                if (!al1Block0Loaded) {
                                    WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1Block0Buf));
                                    PrefetchFmapBlock(tiling, fmapGm, al1Base, al1Block0Buf, 0, al1Elems, cinL1,
                                                      chunk.curHi, chunk.hiLoadOff, chunk.curWi, chunk.wiLoadOff);
                                    SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1Block0Buf));
                                    al1Block0Loaded = true;
                                }
                                if (hasNextUnitFullK) {
                                    uint32_t al1NextBuf = al1Block0Buf ^ 1u;
                                    WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1NextBuf));
                                    if (hasNextChunk) {
                                        PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, 0, al1Elems, cinL1,
                                                          nextChunkPeek.curHi, nextChunkPeek.hiLoadOff,
                                                          nextChunkPeek.curWi, nextChunkPeek.wiLoadOff);
                                    } else {
                                        ChunkPeek firstChunkPeek;
                                        scheme_.FirstChunkWindow(blockCtx, tiling, firstChunkPeek);
                                        setupFmapGmBatch_(tiling, x, blockCtx.batchStart + batchIdx + 1,
                                                          groupPlan.groupChanOff, fmapGm);
                                        PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, 0, al1Elems, cinL1,
                                                          firstChunkPeek.curHi, firstChunkPeek.hiLoadOff,
                                                          firstChunkPeek.curWi, firstChunkPeek.wiLoadOff);
                                        setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff,
                                                          fmapGm);
                                    }
                                    SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1NextBuf));
                                    al1NextPrefetched = true;
                                }
                            }
                        } else if (!al1Block0Loaded) {
                            // 模式B：block0 由上一 tile 末预取；首个 unit 现场装载（机制不变）
                            WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1Block0Buf));
                            PrefetchFmapBlock(tiling, fmapGm, al1Base, al1Block0Buf, 0, al1Elems, cinL1, chunk.curHi,
                                              chunk.hiLoadOff, chunk.curWi, chunk.wiLoadOff);
                            SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1Block0Buf));
                            al1Block0Loaded = true;
                        }

                        initConvFix_.SetKernel(tiling, curN);

                        // ---- L0 次序：LoadBL0 -> LoadBiasBT -> MOVL1_TP_PPB -> Set<MTE1_M> ----
                        // 三个 MTE1 拷贝连续入队后统一发一次 Set<MTE1_M>（一次屏障覆盖 B2+BT+PPB），
                        // done 等待推迟到 ConvFix 前。B2 半区：本 tile 首块已由上一 tile 末预取（早装载，
                        // 与上一 tile 尾 ConvFix 并行）或本处置载，两半乒乓。
                        uint32_t blk0Aligned = (cinL1 < cinAlignedFmap) ? cinL1 : cinAlignedFmap;
                        uint32_t blk0KExtent = blk0Aligned * khkw;
                        uint32_t blk0Iters = static_cast<uint32_t>(CeilDiv(blk0KExtent, kL0));
                        uint32_t firstCurKAL0 = (kL0 < blk0KExtent) ? kL0 : blk0KExtent;
                        uint32_t firstCurK = static_cast<uint32_t>(AlignB(firstCurKAL0, GK0));
                        uint32_t bl0CurHalf;
                        LocalTensor<WeightT> bl0CurTensor;
                        if (!bl0Prefetched) {
                            bl0CurHalf = bl0HalfTurn & 1u;
                            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(bl0CurHalf));
                            if (firstTile) {
                                WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_DONE);
                            }
                            bl0CurTensor = bl0[bl0CurHalf * bl0HalfElems];
                            loadBl0_(blockCtx, bl0CurTensor, bl1, 0, firstCurK, nOff, curN);
                            bl0HalfTurn++;
                        } else {
                            bl0CurHalf = bl0PrefetchedHalf;
                            bl0Prefetched = false;
                        }

                        // LoadBiasBT：全载则首个 tile 载一次（后续按 nOff 复用）；否则每 tile 切片（等 M 侧读完 BT）
                        LocalTensor<L0cT> biasForTile = biasBT;
                        if (firstTile && (hasBias || vecQuant || vecRelu)) {
                            // bias/scale/relu L1 落地统一在此等一次（group 头 Set）；B2 已只等 weight，不等它
                            WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BIAS_L1_DONE);
                        }
                        if (hasBias) {
                            biasForTile = LoadBiasToBTForTile(biasL1, biasBT, nOff, curN, blockCtx.actualCo, fullBt,
                                                              firstTile);
                        }
                        // MOVL1_TP_PPB：scale/relu L1 -> PPB。全载则首个 tile 拷一次 + 每 tile 设地址；
                        // 否则每 tile 切片（等 FixPipe 释放 PPB）。bias/scale 分开，各自只等各自依赖。
                        if (ep != nullptr && (vecQuant || vecRelu)) {
                            MoveL1ToPPBForTile(scaleL1, reluL1, nOff, curN, blockCtx.actualCo, vecQuant, vecRelu,
                                               fullPpbScale, fullPpbRelu, firstTile);
                        } else {
                            initConvFix_.SetFixPipeConfigFB<L0cT>(false, 0, false, 0);
                        }
                        SetFlag<HardEvent::MTE1_M>(static_cast<event_t>(bl0CurHalf));

                        bool singleKWhole = (cinBlocks == 1) && (blk0Iters == 1);

                        // ---- cin 块双缓冲主循环（A1 两块乒乓，跨 tile 连续）----
                        for (uint32_t kl1 = 0; kl1 < cinBlocks; kl1++) {
                            uint32_t al1CurBuf = (al1Block0Buf + kl1) & 1u;
                            uint32_t blockCinStart = kl1 * cinL1;
                            uint32_t curCinAligned = cinAlignedFmap - blockCinStart;
                            if (curCinAligned > cinL1) {
                                curCinAligned = cinL1;
                            }

                            // A1 就绪等待：模式A 仅 unit 首 tile 消费一次 READY（其余 N tile 复用驻留块）；
                            // 模式B 每块照旧：等本块就绪，并预取下一 cin 块 / 下一 unit 的 block0（机制不变）
                            if (!a1FullK || firstNTile) {
                                WaitFlag<HardEvent::MTE2_M>(A1ReadyEv(al1CurBuf));
                            }
                            if (!a1FullK) {
                                if (kl1 + 1 < cinBlocks) {
                                    // 预取本 tile 的下一 cin 块
                                    uint32_t al1NextBuf = (al1Block0Buf + kl1 + 1) & 1u;
                                    WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1NextBuf));
                                    PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, kl1 + 1, al1Elems, cinL1,
                                                      chunk.curHi, chunk.hiLoadOff, chunk.curWi, chunk.wiLoadOff);
                                    SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1NextBuf));
                                } else if (hasNextUnit) {
                                    // 最后一块：跨 tile 预取下一 unit 的 block0（与本块 compute 重叠）
                                    uint32_t al1NextBuf = (al1Block0Buf + cinBlocks) & 1u;
                                    WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1NextBuf));
                                    if (hasNextN) {
                                        PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, 0, al1Elems, cinL1,
                                                          chunk.curHi, chunk.hiLoadOff, chunk.curWi, chunk.wiLoadOff);
                                    } else if (hasNextChunk) {
                                        PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, 0, al1Elems, cinL1,
                                                          nextChunkPeek.curHi, nextChunkPeek.hiLoadOff,
                                                          nextChunkPeek.curWi, nextChunkPeek.wiLoadOff);
                                    } else {
                                        ChunkPeek firstChunkPeek;
                                        scheme_.FirstChunkWindow(blockCtx, tiling, firstChunkPeek);
                                        setupFmapGmBatch_(tiling, x, blockCtx.batchStart + batchIdx + 1,
                                                          groupPlan.groupChanOff, fmapGm);
                                        PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, 0, al1Elems, cinL1,
                                                          firstChunkPeek.curHi, firstChunkPeek.hiLoadOff,
                                                          firstChunkPeek.curWi, firstChunkPeek.wiLoadOff);
                                        setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff,
                                                          fmapGm);
                                    }
                                    SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1NextBuf));
                                }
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

                                // B2 两半乒乓：首块已由 tile 顶部装载（或上一 tile 末预取）；其余 kL0 步在本步
                                // 装载（与本步前的 ConvFix 并行），done 等待统一推迟到 ConvFix 前
                                LocalTensor<WeightT> bl0StepHalf;
                                uint32_t bl0UsedHalf;
                                if (firstK) {
                                    bl0UsedHalf = bl0CurHalf;
                                    bl0StepHalf = bl0[bl0CurHalf * bl0HalfElems];
                                } else {
                                    bl0UsedHalf = bl0HalfTurn & 1u;
                                    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(bl0UsedHalf));
                                    bl0StepHalf = bl0[bl0UsedHalf * bl0HalfElems];
                                    uint32_t kOffGlobal = blockCinStart * khkw + kOffInner;
                                    loadBl0_(blockCtx, bl0StepHalf, bl1, kOffGlobal, curK, nOff, curN);
                                    SetFlag<HardEvent::MTE1_M>(static_cast<event_t>(bl0UsedHalf));
                                    bl0HalfTurn++;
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

                                // 延迟等待（贴近 ConvFix 才等）：先 B2(+BT/PPB) 屏障，再 L0C 半区 pending
                                WaitFlag<HardEvent::MTE1_M>(static_cast<event_t>(bl0UsedHalf));
                                uint32_t aOff = (kOffInner / khkw) * windowElems;
                                uint32_t resultHalf = l0cResultTurn & 1u;
                                // 写该半区前：若该半区仍有未消费的 fixpipe（pending），等它 → 上一次 fixpipe 与本次
                                // mmad 并行
                                if (l0cHalfPending[resultHalf]) {
                                    WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(resultHalf));
                                    l0cHalfPending[resultHalf] = false;
                                }
                                uint32_t prevAccumHalf = (l0cResultTurn + 1u) & 1u;
                                uint32_t resultHalfOff = resultHalf * co1HalfElems;
                                uint32_t prevAccumHalfOff = prevAccumHalf * co1HalfElems;
                                LocalTensor<FmapT> aSlice = al1Base[al1CurBuf * al1Elems + aOff];
                                LocalTensor<L0cT> cl0Dst = wholeCl0[resultHalfOff];
                                LocalTensor<L0cT> cl0Src = wholeCl0[prevAccumHalfOff];
                                LocalTensor<OutputT> resDst = wholeL1Res[resultHalfOff * l1ResFactor];
                                if (!isLast) {
                                    if (firstK) {
                                        if (hasBias) {
                                            compute_.ConvFixAccum(cl0Dst, aSlice, bl0StepHalf, biasForTile,
                                                                  convFixParams);
                                        } else {
                                            // 无 bias 首步必须零初始化，不能读另一半 L0C 残留
                                            compute_.ConvFixZeroInit(cl0Dst, aSlice, bl0StepHalf, convFixParams);
                                        }
                                    } else {
                                        compute_.ConvFixAccum(cl0Dst, aSlice, bl0StepHalf, cl0Src, convFixParams);
                                    }
                                } else {
                                    if (singleKWhole) {
                                        compute_.ConvFixSingle(resDst, aSlice, bl0StepHalf, biasForTile, hasBias,
                                                               convFixParams);
                                    } else {
                                        compute_.ConvFixFinal(resDst, aSlice, bl0StepHalf, cl0Src, convFixParams);
                                    }
                                }
                                l0cResultTurn++;
                                SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(bl0UsedHalf));
                            }
                            // 本 cin 块 A1 半区释放（M 侧 ConvFix 已消费）——模式B
                            if (!a1FullK) {
                                SetFlag<HardEvent::M_MTE2>(A1FreeEv(al1CurBuf));
                            }
                        }

                        // A1 缓冲推进：模式B 每 tile 轮转 block0；模式A 仅 unit（chunk）末释放并翻转
                        // （下一 unit 的块已在本 unit 顶部预取到另一半，乒乓延续）
                        if (a1FullK) {
                            if (lastNTile) {
                                SetFlag<HardEvent::M_MTE2>(A1FreeEv(al1Block0Buf));
                                al1Block0Buf ^= 1u;
                                al1Block0Loaded = al1NextPrefetched;
                                al1NextPrefetched = false;
                            }
                        } else {
                            al1Block0Buf = (al1Block0Buf + cinBlocks) & 1u;
                            al1Block0Loaded = true;
                        }

                        // tile 末、M_FIX 屏障前：预取下一 N tile 的 B2 到另一半（早装载——pong 搬运与本
                        // tile 尾 ConvFix 并行，不再等 ping 的 mmad 结束）。Set<MTE1_M> 由下一 tile 的
                        // BT/PPB 屏障补发、Wait 由其延迟等待消费，Set/Wait 仍严格成对。
                        if (hasNextN) {
                            bl0PrefetchedHalf = bl0HalfTurn & 1u;
                            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(bl0PrefetchedHalf));
                            uint32_t nextNOff = nOff + tiling.nL0;
                            uint32_t nextCurN = tiling.nL0;
                            if (nextNOff + nextCurN > blockCtx.actualCo) {
                                nextCurN = blockCtx.actualCo - nextNOff;
                            }
                            LocalTensor<WeightT> bl0PrefetchTensor = bl0[bl0PrefetchedHalf * bl0HalfElems];
                            loadBl0_(blockCtx, bl0PrefetchTensor, bl1, 0, firstCurK, nextNOff, nextCurN);
                            bl0HalfTurn++;
                            bl0Prefetched = true;
                        }

                        // M_FIX 屏障（CopyOut 数据依赖：等本 tile 尾 ConvFix 写完 L0C）。放在 B2 预取之后
                        // 发：M 队列在此阻塞期间，MTE1 正在装下一 tile 的 B2、FIX 在跑上一 tile 的 fixpipe。
                        SetFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
                        WaitFlag<HardEvent::M_FIX>(EVT5162_M_FIX);

                        // ---- CopyOut ----
                        uint32_t resHalf = (l0cResultTurn & 1u) ^ 1u;
                        copyOut_.template DoCopyOut<OutputT, L0cT>(
                            blockCtx, tiling, y, wholeL1Res, resHalf, co1HalfElems, chunk.outOff, chunk.fpMSize,
                            chunk.curMAlign, curN, chunk.fpDnNum, chunk.fpDstDnStride, nOff, groupPlan.groupCoutOff);
                        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(resHalf));
                        if (resHalf == 0) {
                            l0cHalfPending[0] = true;
                        } else {
                            l0cHalfPending[1] = true;
                        }

                        // 仅 per-tile PPB 需在 FixPipe 读完后释放；全载 PPB 不覆写、无需释放。
                        if (ep != nullptr && needPpbFree) {
                            SetFlag<HardEvent::FIX_MTE1>(EVT5162_FM_FB_FREE);
                        }
                        firstTile = false;
                    }
                }
            }
        }

        // B2 两半乒乓 drain（与入口 prime 配对）
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        // A1 两块乒乓 drain（与入口 prime 配对）
        WaitFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE0);
        WaitFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE1);
        if (l0cHalfPending[0]) {
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        }
        if (l0cHalfPending[1]) {
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(1));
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
    // 发起一块 fmap 的 GM->A1 装载（显式窗口参数，便于跨 tile/chunk/batch 预取）。
    __aicore__ inline void PrefetchFmapBlock(const TilingData& tiling, const GlobalTensor<FmapT>& fmapGm,
                                             LocalTensor<FmapT>& al1Base, uint32_t al1CurBuf, uint32_t blkIdx,
                                             uint32_t al1Elems, uint32_t cinL1, uint32_t curHi, uint32_t hiLoadOff,
                                             uint32_t curWi, uint32_t wiLoadOff) const
    {
        uint32_t cinOff = blkIdx * cinL1;
        uint32_t curCinOri = static_cast<uint32_t>(tiling.singleCoreCi) - cinOff;
        if (curCinOri > cinL1) {
            curCinOri = cinL1;
        }
        LocalTensor<FmapT> dst = al1Base[al1CurBuf * al1Elems];
        scheme_.LoadFmapWindow(tiling, fmapGm, dst, curHi, hiLoadOff, curWi, wiLoadOff, cinOff, curCinOri);
    }

    // bias L1 -> BT。全载：首个 tile 载整 co，后续按 nOff 复用（不再覆写）；否则每 tile 载 curN 切片。
    // 只等 M 侧读完上一份 BT（BT_REUSE），不等 FixPipe；bias L1 落地由调用方统一等 BIAS_L1_DONE。
    __aicore__ inline LocalTensor<L0cT> LoadBiasToBTForTile(LocalTensor<BiasT>& biasL1, LocalTensor<L0cT>& biasBT,
                                                            uint32_t nOff, uint32_t curN, uint32_t actualCo,
                                                            bool fullBt, bool firstTile) const
    {
        if (fullBt) {
            if (firstTile) {
                loadBiasToBt_(biasBT, biasL1, 0, actualCo);
            }
            return biasBT[nOff];
        }
        SetFlag<HardEvent::M_MTE1>(EVT5162_BT_REUSE);
        WaitFlag<HardEvent::M_MTE1>(EVT5162_BT_REUSE);
        loadBiasToBt_(biasBT, biasL1, nOff, curN);
        return biasBT;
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
            // 传浮点位模式（镜像 arch35 preReluScalar0 的 reinterpret），不能用 float->uint32 截断
            float alpha = reluGm.GetValue(0);
            reluAlpha.SetPreValue(reinterpret_cast<uint32_t&>(alpha));
            SetFixPipeReluAlpha(reluAlpha);
        }
    }

    // scale/relu L1 -> PPB(FB)，并下发 SetFixPipeConfig。全载：首个 tile 整 co 拷一次、每 tile 按 nOff
    // 设地址；否则每 tile 切片（等 FixPipe 释放 PPB）。bias/scale 分开，各等各的依赖。
    __aicore__ inline void MoveL1ToPPBForTile(const LocalTensor<uint64_t>& scaleL1, const LocalTensor<float>& reluL1,
                                              uint32_t nOff, uint32_t curN, uint32_t actualCo, bool vecQuant,
                                              bool vecRelu, bool fullScale, bool fullRelu, bool firstTile) const
    {
        uint32_t curNAlign = static_cast<uint32_t>(AlignB(curN, GN0));
        // relu 半区起始（PPB 后半 1KB，按 float 元素偏移）
        // 是字节单位，与A1/B1 手工布局一致，M_FPC【7:0】 ReLU_PRE_ADDR 单位64B
        // Quant_PRE_ADDR 单位 128B 均由GetPhyAddr换算
        uint32_t reluElemOff = PPB_HALF_BYTES_5162;
        // 有 per-tile 覆写的 PPB 时，才需等上一 tile 的 FixPipe 释放 PPB
        bool needPpbFree = (vecQuant && !fullScale) || (vecRelu && !fullRelu);
        if (needPpbFree) {
            WaitFlag<HardEvent::FIX_MTE1>(EVT5162_FM_FB_FREE);
        }
        uint64_t quantAddr = 0;
        uint64_t reluAddr = 0;
        if (vecQuant) {
            if (fullScale) {
                LocalTensor<uint64_t> scalePpb(TPosition::C2PIPE2GM, 0, actualCo);
                if (firstTile) {
                    DataCopyParams sp;
                    sp.blockCount = 1;
                    sp.blockLen = static_cast<uint16_t>(AlignB(CeilDiv(actualCo * sizeof(uint64_t), 32), 4));
                    sp.srcStride = 0;
                    sp.dstStride = 0;
                    sp.postProcBufBlock = static_cast<uint8_t>(PostProcBufBlockMode::PRE_QUANT);
                    DataCopy<uint64_t>(scalePpb, scaleL1[0], sp);
                }
                LocalTensor<uint64_t> scaleTile(TPosition::C2PIPE2GM, nOff * sizeof(uint64_t), curNAlign);
                quantAddr = CeilDiv(scaleTile.GetPhyAddr(), 128);
            } else {
                LocalTensor<uint64_t> scalePpb(TPosition::C2PIPE2GM, 0, curNAlign);
                DataCopyParams sp;
                sp.blockCount = 1;
                sp.blockLen = static_cast<uint16_t>(AlignB(CeilDiv(curNAlign * sizeof(uint64_t), 32), 4));
                sp.srcStride = 0;
                sp.dstStride = 0;
                sp.postProcBufBlock = static_cast<uint8_t>(PostProcBufBlockMode::PRE_QUANT);
                DataCopy<uint64_t>(scalePpb, scaleL1[nOff], sp);
                quantAddr = CeilDiv(scalePpb.GetPhyAddr(), 128);
            }
        }
        if (vecRelu) {
            if (fullRelu) {
                LocalTensor<float> reluPpb(TPosition::C2PIPE2GM, reluElemOff, actualCo);
                if (firstTile) {
                    DataCopyParams rp;
                    rp.blockCount = 1;
                    rp.blockLen = static_cast<uint16_t>(CeilDiv(actualCo * sizeof(float), 32));
                    rp.srcStride = 0;
                    rp.dstStride = 0;
                    rp.postProcBufBlock = static_cast<uint8_t>(PostProcBufBlockMode::PRE_RELU);
                    DataCopy<float>(reluPpb, reluL1[0], rp);
                }
                LocalTensor<float> reluTile(TPosition::C2PIPE2GM, reluElemOff + nOff * sizeof(float), curNAlign);
                reluAddr = CeilDiv(reluTile.GetPhyAddr(), 64);
            } else {
                LocalTensor<float> reluPpb(TPosition::C2PIPE2GM, reluElemOff, curNAlign);
                DataCopyParams rp;
                rp.blockCount = 1;
                rp.blockLen = static_cast<uint16_t>(CeilDiv(curNAlign * sizeof(float), 32));
                rp.srcStride = 0;
                rp.dstStride = 0;
                rp.postProcBufBlock = static_cast<uint8_t>(PostProcBufBlockMode::PRE_RELU);
                DataCopy<float>(reluPpb, reluL1[nOff], rp);
                reluAddr = CeilDiv(reluPpb.GetPhyAddr(), 64);
            }
        }
        initConvFix_.SetFixPipeConfigFB<L0cT>(vecQuant, quantAddr, vecRelu, reluAddr);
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
