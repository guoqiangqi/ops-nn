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
 * WeightPartloadProcessor5162：weight 不全量驻留 L1（kBL1 < 全 K 和/或 nBL1 < co），
 * 权重按 (K block × N tile) 切片流过 B1；fmap 块窗口常驻 A1（FULL 模式）。
 * 覆盖 ResNet50 s3/4 大 co 层（权重 1MB~4.6MB）——按层数占比 43%（fp16）/32%（int8），
 * 按算力占比 ~48%（fp16 最高）。
 *
 * 数据流：
 *   GM --MTE2--> L1(A1: 块窗口常驻; B1: 权重 (kBL1×nBL1) 切片，每次一块)
 *   B1 --MTE1(Load2D)--> L0B(B2, 16KB) --ConvFix--> L0C(半区乒乓)
 *   L0C --Fixpipe(V516)--> GM(NCHW)
 *
 * 同步协议（黄区 v7：全量相邻对 flag 门控，PipeBarrier 方案废弃——实测不
 *   跨管阻塞：fixpipe 滞后 2 tile 读半区被覆写(+32)、早期 tile conv 抢跑读
 *   未装载输入(L0C 整片饱和)均为其后果。flag Wait 为管线驻留语义，MTE2->M
 *   依赖经链式驻留 Wait 成立——cube 等 fmap/切片装载的硬件链：
 *     M 队列 [Wait<BL0_DONE(1)> -> ConvFix]
 *       <- MTE1 队列 [Wait<SLICE_READY(7)> -> BL0 -> Set(1)]
 *         <- MTE2 队列 [bias/A1/切片 拷贝 -> Set(7)]
 *   - batch 头：Set+Wait<L1_LOAD_DONE(5)>（bias/A1 全部装载完成）；
 *   - tile 头：Set+Wait<FIX_M(4)>（上一个 CopyOut 读完 L0C 半区）
 *     [hasBias]：BT 双缓冲 pingpong（tile N 拷贝写/conv 读 BT[N&1]，
 *     零门控——M 管指令完成 != cube 异步读完 BT 表，双缓冲结构上无冲突）；
 *   - KBlk 头：Set+Wait<BL1_SLICE_FREE(6)>（上一个 KBlk 的 BL0 读完 B1）
 *     -> 切片装载 -> Set+Wait<BL1_SLICE_READY(7)>（切片装载完成）；
 *   - K 步头：Set+Wait<L0B_FREE(0)>（上一个 ConvFix 读完 L0B）-> BL0
 *     -> Set+Wait<BL0_DONE(1)>（BL0/BT 装载完成）-> ConvFix；
 *   - CopyOut 前：Set+Wait<M_FIX(3)>（尾块 ConvFix 写完 L0C 半区）；
 *   - 出口：Set+Wait<FIX_M(4)>（最终 CopyOut 完成后才允许内核结束）。
 *
 * L1 预算（统一池 768KB = CO1 256KB + L1 512KB）：
 *   CO1(256KB, 池基址) + A1(块窗口) + B1(权重切片) + bias ≤ 768KB
 *   权重切片 kBL1 超预算时按 K1BlkCap 裁剪（多走几个 K block）。
 */
#ifndef WEIGHT_PARTLOAD_PROCESSOR_5162_H
#define WEIGHT_PARTLOAD_PROCESSOR_5162_H

#include "../conv2d_small_kernel_tile_ops_5162.h"

namespace small_conv_5162 {

using small_conv::FmapRange;
using small_conv::GroupPlan;
using small_conv::LoadChannelWiseL1FullLoad;
using small_conv::LoadWeightBlockTool;
using small_conv::SetupFmapGmBatchTool;
using small_conv::SetupGmTool;
using small_conv::SpatialChunk;

// 权重切片参数
struct WpSliceParams5162 {
    uint32_t kBL1Eff;         // 有效 kBL1（K1BlkCap 裁剪后，GK0 的倍数）
    uint32_t kBlkCnt;         // K 方向块数 = CeilDiv(kTotal, kBL1Eff)
    uint32_t nTileStep;       // N 方向 tile 步长 = min(nL0, nBL1)
    uint32_t nBlk;            // N 方向块大小 = nBL1
    uint32_t bl1ElemPerSlice; // 单切片 B1 元素数
};

template <typename BlockCtx, typename TilingData, typename Scheme>
struct WeightPartloadProcessor5162 {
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
    LoadWeightBlockTool<BlockCtx, TilingData> loadWeightBlock_;
    small_conv::LoadBL0BlockTool<BlockCtx> loadBl0Block_; // B1 切片→B2（复用 35 系共享版）
    InitConvFixParamsTool5162<BlockCtx, TilingData> initConvFix_;
    ComputeTool5162<BlockCtx, TilingData> compute_;
    LoadBiasBTTool5162<BlockCtx, TilingData> loadBiasToBt_;
    CopyOutTool5162<BlockCtx, TilingData> copyOut_;

    // ---- 权重切片裁剪（L1 预算） ----
    // A1 + B1(单缓冲) + bias ≤ 512KB（L1 减去 CO1 256KB）。
    // kBL1 超预算时裁剪到 K1BlkCap（多走 K block），buffer 数量不降。
    __aicore__ inline uint32_t K1BlkCap(const BlockCtx& blockCtx, const TilingData& tiling, uint32_t a1Bytes) const
    {
        uint32_t k1Blk = static_cast<uint32_t>(tiling.kBL1) / GK0;
        uint32_t nTileStep = NTileStep(tiling);
        uint32_t n1Tile = static_cast<uint32_t>(AlignB(nTileStep, GN0)) / GN0;
        uint32_t sliceBytes = k1Blk * n1Tile * GN0 * GK0 * sizeof(WeightT);
        uint32_t biasBytes = tiling.hasBias ?
                                 static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(BiasT), BT_ALIGN_5162)) :
                                 0;
        uint64_t total = static_cast<uint64_t>(a1Bytes) + sliceBytes + biasBytes;
        if (total <= L1_SIZE_5162) {
            return k1Blk;
        }
        // 裁剪：B1 切片预算 = L1 - A1 - bias
        uint64_t avail = L1_SIZE_5162 - a1Bytes - biasBytes;
        uint32_t rowBytes = n1Tile * GN0 * GK0 * sizeof(WeightT);
        if (rowBytes == 0 || avail < rowBytes) {
            return 1;
        }
        uint32_t k1Cap = static_cast<uint32_t>(avail / rowBytes);
        return k1Cap < k1Blk ? (k1Cap > 0 ? k1Cap : 1) : k1Blk;
    }

    static __aicore__ inline uint32_t NTileStep(const TilingData& tiling)
    {
        return tiling.nL0 < tiling.nBL1 ? static_cast<uint32_t>(tiling.nL0) : static_cast<uint32_t>(tiling.nBL1);
    }

    static __aicore__ inline uint32_t NBlkCnt(const BlockCtx& blockCtx, const TilingData& tiling)
    {
        return static_cast<uint32_t>(CeilDiv(blockCtx.actualCo, tiling.nBL1));
    }

    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        if (!blockCtx.active || blockCtx.actualCo == 0 || blockCtx.singleCoreBatch == 0) {
            return;
        }
        FmapRange blockWindow = scheme_.ResolveBlockWindow(blockCtx, tiling);
        uint32_t windowElems = blockWindow.curHi * blockWindow.orgWin;
        uint32_t al1Elems = windowElems * blockCtx.cinAlignedFmap;
        uint32_t a1Bytes = al1Elems * sizeof(FmapT);
        if (al1Elems == 0 || blockCtx.kTotalFmap == 0) {
            return;
        }
        uint32_t l1ResFactor = sizeof(L0cT) / sizeof(OutputT);
        uint32_t kTotalCur = blockCtx.kTotalFmap;

        // ---- TPipe 分配（CO1 最先，A1/B1/bias 在后，统一池内） ----
        TPipe pipe;
        TBuf<TPosition::B2> bl0Buf;
        TBuf<TPosition::CO1> l0cBuf;
        TBuf<TPosition::A1> a1Buf;
        TBuf<TPosition::B1> b1Buf;
        TBuf<TPosition::B1> biasL1Buf;
        TBuf<TPosition::C2> btBuf;
        pipe.InitBuffer(bl0Buf, L1B_SIZE_5162);
        pipe.InitBuffer(l0cBuf, L1C_SIZE_5162);
        pipe.InitBuffer(a1Buf, a1Bytes);
        LocalTensor<FmapT> al1;
        LocalTensor<BiasT> biasL1;
        al1 = a1Buf.Get<FmapT>();
        if (tiling.hasBias) {
            pipe.InitBuffer(biasL1Buf,
                            static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(BiasT), BT_ALIGN_5162)));
            biasL1 = biasL1Buf.Get<BiasT>();
        }
        // BT 双缓冲 pingpong（v8，黄区日志定论）：M 管指令完成 != cube 异步读完
        // BT 表——挂在 ConvFix 后的 BT_REUSE Set 保护不了异步读窗口，冷启动 MTE1
        // 超前时 tile N+1 的拷贝会在 tile N cube 读完前覆写；PipeBarrier<PIPE_M>
        // 对 cube 异步无效（已验证）。双缓冲后相邻 tile 读写不同半区（tile N 的
        // 拷贝写 BT[N&1]、conv 读 BT[N&1]），结构上无冲突，BT_REUSE 门控整体删除。
        uint32_t btHalfElems = static_cast<uint32_t>(AlignB(tiling.nL0 * sizeof(L0cT), BT_ALIGN_5162)) / sizeof(L0cT);
        pipe.InitBuffer(btBuf, btHalfElems * sizeof(L0cT) * 2);
        LocalTensor<WeightT> bl0 = bl0Buf.Get<WeightT>();
        LocalTensor<L0cT> wholeCl0 = l0cBuf.Get<L0cT>();
        LocalTensor<OutputT> wholeL1Res = l0cBuf.Get<OutputT>();
        LocalTensor<L0cT> wholeBT = btBuf.Get<L0cT>();

        // ---- 权重切片参数 ----
        uint32_t k1BlkCap = K1BlkCap(blockCtx, tiling, a1Bytes);
        uint32_t kBL1Eff = k1BlkCap * GK0;
        // K 块边界必须落在 cin 通道边界（每通道占 kernelHxW 个 K 元素，aOff 的
        // (kOff/kernelHxW) 截断语义）——kBL1Eff 由 L1 预算反推、天然只对 GK0
        // 对齐，非 1x1 多块时块边界会劈开通道导致 A 窗口错位；对齐到 kernelHxW
        // 整数倍（至少 1 通道；1x1 恒满足，不影响现有用例）
        uint32_t khkw = static_cast<uint32_t>(tiling.kernelHxkernelW);
        if (khkw > 1) {
            kBL1Eff = (kBL1Eff / khkw) * khkw;
            if (kBL1Eff == 0) {
                kBL1Eff = khkw;
            }
        }
        uint32_t kBlkCnt = static_cast<uint32_t>(CeilDiv(kTotalCur, kBL1Eff));
        uint32_t nTileStep = NTileStep(tiling);
        uint32_t nBlk = static_cast<uint32_t>(tiling.nBL1);
        uint32_t nBlkCnt = NBlkCnt(blockCtx, tiling);
        uint32_t n1Tile = static_cast<uint32_t>(AlignB(nTileStep, GN0)) / GN0;
        uint32_t bl1ElemPerSlice = k1BlkCap * n1Tile * GN0 * GK0;
        pipe.InitBuffer(b1Buf, bl1ElemPerSlice * sizeof(WeightT));
        LocalTensor<WeightT> bl1 = b1Buf.Get<WeightT>();

        // 尾块 pre-quant 标度（阶段一无量化：1.0 走 identity 链路，镜像 legacy
        // ConvPreProcess 的 SetFixpipePreQuantFlag(deqScalar0) 默认路径）。
        // WP 自移植起漏调：尾块 SetPreQuantMode(DEQF16_Scalar) 使 fixpipe 的
        // int32->OutputT 转换乘 deq scalar 寄存器，未设默认 0 -> 任何累加值
        // x0 = 输出恒 0（黄区 v5 实测"ConvFix 输出恒为 0"的根因；full_load
        // 入口有此调用故不受影响）。
        SetFixpipePreQuantFlag(DEQ_SCALAR_ONE);

        // 相邻对协议无入口 arm：所有 Set 与消费它的 Wait 在标量序中相邻，
        // 管线空时（首个 tile/KBlk/K 步）Set 即时触发、Wait 即时通过。

        uint32_t l1ResPp = 0; // L0C 半区乒乓计数（每 ConvFix +1）
        uint32_t btPp = 0;    // BT 半区乒乓计数（每 tile +1）

        // L0B 奇偶环入口 arm：首个 K 步 Wait<FREE(id=1)> 需要前置 Set
        // （此后环自续——每步的 FREE Set 被隔步的 Wait 消费，无需再 arm）
        SetFlag<HardEvent::M_MTE1>(1);

        for (uint32_t groupIter = 0; groupIter < scheme_.GroupIters(blockCtx); groupIter++) {
            GroupPlan groupPlan = scheme_.GroupAt(blockCtx, tiling, groupIter);
            if (!groupPlan.valid) {
                continue;
            }
            blockCtx.actualCo = groupPlan.actualCo;
            if (blockCtx.actualCo == 0) {
                continue;
            }
            uint32_t curGroupCin = blockCtx.groupCinStep;
            if (groupPlan.groupChanOff + blockCtx.groupCinStep > static_cast<uint32_t>(tiling.cin)) {
                curGroupCin = static_cast<uint32_t>(tiling.cin) - groupPlan.groupChanOff;
            }
            if (curGroupCin < blockCtx.groupCinStep) {
                kTotalCur = static_cast<uint32_t>(AlignB(curGroupCin, GK0Fmap)) * tiling.kh * tiling.kw;
                kBlkCnt = static_cast<uint32_t>(CeilDiv(kTotalCur, kBL1Eff));
            }
            nBlkCnt = static_cast<uint32_t>(CeilDiv(blockCtx.actualCo, nBlk));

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
            uint32_t n1Total = static_cast<uint32_t>(AlignB(blockCtx.groupCoutStep, GN0)) / GN0;

            // bias GM -> L1(B1)：装载确认挂到 batch 头合并屏障 L1_LOAD_DONE(5)
            if (tiling.hasBias && blockCtx.actualCo > 0) {
                LoadChannelWiseL1FullLoad<BiasT>(biasL1, biasGm[0], blockCtx.actualCo);
            }

            // B=1 硬门限（GetSmallKernelValFor5162 强制 singleCoreBatch==1）：batchIdx 恒为 0，
            // 无需 A1 复用屏障（跨 batch/组的 A1 覆写保护由 CopyOut 前的
            // Wait<M_FIX(3)>（M 管排空）覆盖；若放开 batch 需补 M 管排空时序审查）
            for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
                setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, fmapGm);
                scheme_.LoadFmapWindow(tiling, fmapGm, al1, blockWindow.curHi, blockWindow.hiStart, blockWindow.curWi,
                                       blockWindow.wiStart, 0, curGroupCin);
                // 装载门控（v7 相邻对）：Set 挂 MTE2 管队列（bias 组头入队 + A1
                // 本处入队，全部拷贝之后触发），Wait MTE1 管驻留——后续 BT/切片/
                // BL0 物理排在 Wait 后；ConvFix 再经 Wait<BL0_DONE(1)>（M 管驻留）
                // 链式等到本 Set——fmap/bias 没落 L1 之前 cube 不可能执行
                SetFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE);
                WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE);
                initConvFix_.SetFMatrixWindow(blockWindow);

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
                    initConvFix_.SetChunkStepPos(curHo, curWo, chunkIter.hoOff, chunkIter.woOff, tiling);

                    for (uint32_t nBlkIdx = 0; nBlkIdx < nBlkCnt; nBlkIdx++) {
                        uint32_t nBlkStart = nBlkIdx * nBlk;
                        uint32_t curNBlk = blockCtx.actualCo - nBlkStart;
                        if (curNBlk > nBlk) {
                            curNBlk = nBlk;
                        }
                        // 块内 tile 递进（镜像 35 系 WP L423-444 的 canonical 循环）：
                        // 内层以块内剩余 curNBlk 为界——此前 nOff<actualCo 会让 nBlkIdx>=1
                        // 的块重复重算前面块的所有 tile（浪费且放大 CopyOut 竞态窗口）
                        for (uint32_t nTileOff = 0; nTileOff < curNBlk; nTileOff += nTileStep) {
                            uint32_t curN = curNBlk - nTileOff;
                            if (curN > nTileStep) {
                                curN = nTileStep;
                            }
                            uint32_t nOff = nBlkStart + nTileOff;
                            // 逐 tile 切片宽度（镜像 35 系 WP：n1Tile=AlignB(curN,GN0)/GN0，
                            // 尾 tile 与 curN 匹配；此前用全局 nTileStep 版）
                            uint32_t n1TileCur = static_cast<uint32_t>(AlignB(curN, GN0)) / GN0;
                            // tile 入口：等上一个 tile 的 CopyOut 读完其 L0C 半区。
                            // M↔FIX 门控对（黄区 v6 恢复，v5 PipeBarrier 实测不跨管
                            // 阻塞——fixpipe 滞后 2 tile 读到被覆写的半区）：
                            // Set 挂 FIX 管队列（上一个 CopyOut 之后，FIX 排空才触发），
                            // Wait M 管驻留——本 tile 的 ConvFix 在 M 管队列里排在它
                            // 后面，半区没读完不能覆写
                            SetFlag<HardEvent::FIX_M>(EVT5162_FIX_M);
                            WaitFlag<HardEvent::FIX_M>(EVT5162_FIX_M);
                            initConvFix_.SetKernel(tiling, curN);
                            initConvFix_.template SetFixPipeConfigForRestore<L0cT>();
                            // bias L1 -> BT（v8 双缓冲 pingpong）：本 tile 拷贝写
                            // BT[btPp&1]、conv 读同一半区——相邻 tile 半区交错，
                            // tile N+1 的拷贝与 tile N conv 的 cube 异步 BT 读无
                            // 冲突；BT_REUSE 门控删除。就绪性由 K 步
                            // Wait<BL0_DONE(1)> 链覆盖（拷贝与 BL0 同在 MTE1 队列）。
                            LocalTensor<L0cT> biasBT = wholeBT[(btPp & 1) * btHalfElems];
                            if (tiling.hasBias) {
                                loadBiasToBt_(biasBT, biasL1, nOff, curN);
                            }
                            btPp++;

                            // K-block 循环：权重切片流过 B1
                            for (uint32_t kBlk = 0; kBlk < kBlkCnt; kBlk++) {
                                uint32_t kBlkOff = kBlk * kBL1Eff;
                                uint32_t curKBlk = kTotalCur - kBlkOff;
                                if (curKBlk > kBL1Eff) {
                                    curKBlk = kBL1Eff;
                                }
                                bool isLastKBlk = (kBlk == kBlkCnt - 1);

                                // B1 覆写保护（v7 相邻对）：Set 挂 MTE1 管队列（上一个
                                // KBlk 的 BL0 全部读完 B1 后触发），Wait MTE2 管驻留——
                                // 新切片装载物理排在 Wait 后；首个 KBlk 管空即时通过
                                SetFlag<HardEvent::MTE1_MTE2>(EVT5162_BL1_SLICE_FREE);
                                WaitFlag<HardEvent::MTE1_MTE2>(EVT5162_BL1_SLICE_FREE);
                                loadWeightBlock_(blockCtx, tiling, filterGm, bl1, kBlkOff, curKBlk, nOff, n1TileCur,
                                                 n1Total);
                                // 切片装载门控（v7 相邻对）：Set 挂 MTE2 管队列（切片
                                // 拷贝之后触发），Wait MTE1 管驻留——后续 BL0 物理排在
                                // Wait 后，切片没落 B1 读不到
                                SetFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_SLICE_READY);
                                WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_SLICE_READY);

                                // K-run：BL0 装载（B1 -> B2）+ ConvFix
                                uint32_t kL0Chunk = static_cast<uint32_t>(tiling.kL0);
                                uint32_t kl0Iters = static_cast<uint32_t>(CeilDiv(curKBlk, kL0Chunk));
                                for (uint32_t kl0 = 0; kl0 < kl0Iters; kl0++) {
                                    uint32_t kOffInner = kl0 * kL0Chunk;
                                    uint32_t curKInner = kL0Chunk;
                                    uint32_t curKAL0 = kL0Chunk;
                                    if (kl0 == kl0Iters - 1) {
                                        curKAL0 = curKBlk - kOffInner;
                                        curKInner = static_cast<uint32_t>(AlignB(curKAL0, GK0));
                                    }
                                    bool isLastStep = isLastKBlk && (kl0 == kl0Iters - 1);

                                    // L0B 环（v10）：FREE 用奇偶 {0,1}（M→MTE1 跨迭代），
                                    // DONE 用固定 id 2（MTE1→M 相邻对）——两方向必须分 id：
                                    // flag 按 id 全局寻址，同一 id 被两条管的 Set 交替写入
                                    // 时相对时序不可控，DONE Wait 会误消费 FREE Set（v9 实测）
                                    event_t ringId = static_cast<event_t>(l1ResPp & 1);
                                    event_t prevId = static_cast<event_t>((l1ResPp + 1) & 1);
                                    // 等上一步 ConvFix 读完 L0B（消费上一步的 FREE Set）
                                    WaitFlag<HardEvent::M_MTE1>(prevId);
                                    loadBl0Block_(bl0, bl1, kOffInner, curKInner, n1TileCur);
                                    // BL0 装载完成，ConvFix 可执行（固定 id 2）
                                    SetFlag<HardEvent::MTE1_M>(EVT5162_BL0_DONE);
                                    WaitFlag<HardEvent::MTE1_M>(EVT5162_BL0_DONE);

                                    initConvFix_.SetL0CStridePara(curHo, curWo, isLastStep);

                                    bool firstK = (kBlk == 0) && (kl0 == 0);
                                    bool singleK = (kBlkCnt == 1) && (kl0Iters == 1);
                                    ConvFixBitModeParams convFixParams = compute_.MakeParams(tiling.hasBias != 0,
                                                                                             firstK, singleK);
                                    uint32_t processCin = curKAL0 / tiling.kernelHxkernelW;
                                    if (isLastStep && processCin > 0) {
                                        // 组尾 orgCi mod 修正（镜像 legacy arch51 ReduceK 尾块
                                        // 的 orgCi % processCinTail——conv_iterate_impl_arch51.h，
                                        // 亦同 full_load v1.1）：ci 未对齐时只算真实剩余通道，
                                        // A1 的 c0 对齐 pad 区不参与卷积
                                        uint32_t modValue = static_cast<uint32_t>(tiling.orgCi) % processCin;
                                        if (modValue > 0) {
                                            processCin = modValue;
                                        }
                                    }
                                    convFixParams.SetCin(static_cast<uint16_t>(processCin));
                                    if (isLastStep) {
                                        compute_.SetTailPostProc(convFixParams);
                                    }

                                    // A 操作数：块窗口常驻 A1，ConvFix 直读。
                                    // 组内 K 偏移 = KBlk 偏移 + 块内 K 步偏移（镜像 legacy
                                    // tempL1CinOffset = kAL0Iter*kL0/kernelHxW*currentL1Hin 与
                                    // full_load 的 (kOff/kernelHxW)*windowElems——v4 缺
                                    // kOffInner，块内第 2 步起 A1 窗口读错，黄区精度失败
                                    // 根因之一）
                                    uint32_t aOff = ((kBlkOff + kOffInner) / tiling.kernelHxkernelW) * windowElems;
                                    uint32_t half = l1ResPp & 1;
                                    uint32_t preHalf = (l1ResPp + 1) & 1;
                                    uint32_t halfOff = half * L1C_HALF_ELEMS;
                                    uint32_t preOff = preHalf * L1C_HALF_ELEMS;
                                    LocalTensor<FmapT> aSlice = al1[aOff];
                                    LocalTensor<L0cT> cl0Dst = wholeCl0[halfOff];
                                    LocalTensor<L0cT> cl0Src = wholeCl0[preOff];
                                    LocalTensor<OutputT> resDst = wholeL1Res[halfOff * l1ResFactor];
                                    if (!isLastStep) {
                                        if (firstK && tiling.hasBias) {
                                            compute_.ConvFixAccum(cl0Dst, aSlice, bl0, biasBT, convFixParams);
                                        } else {
                                            compute_.ConvFixAccum(cl0Dst, aSlice, bl0, cl0Src, convFixParams);
                                        }
                                    } else {
                                        if (singleK) {
                                            compute_.ConvFixSingle(resDst, aSlice, bl0, biasBT, tiling.hasBias != 0,
                                                                   convFixParams);
                                        } else {
                                            compute_.ConvFixFinal(resDst, aSlice, bl0, cl0Src, convFixParams);
                                        }
                                    }
                                    l1ResPp++;
                                    // L0B 释放（奇偶环 FREE Set，被隔步的 Wait 消费）
                                    SetFlag<HardEvent::M_MTE1>(ringId);
                                }
                                // （B1 释放由下个 KBlk 头的 Wait<BL1_SLICE_FREE(6)>
                                //  （MTE1 管排空）承担）
                            }

                            // CopyOut 前：等尾块 ConvFix 写完本 tile 的 L0C 半区。
                            // Set 挂 M 管队列（尾块 ConvFix 之后，M 排空才触发），
                            // Wait FIX 管驻留——本 tile 的 fixpipe 在 FIX 管队列里
                            // 排在它后面，半区没写完读不到
                            SetFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
                            WaitFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
                            // CopyOut
                            uint32_t resHalf = (l1ResPp & 1) ^ 1;
                            copyOut_.template DoCopyOut<OutputT, L0cT>(
                                blockCtx, tiling, y, wholeL1Res, resHalf, L1C_HALF_ELEMS, chunk.outOff, chunk.fpMSize,
                                chunk.curMAlign, curN, chunk.fpDnNum, chunk.fpDstDnStride, nOff,
                                groupPlan.groupCoutOff);
                            // （CopyOut 完成依赖由下个 tile 头 / 出口的 Wait<FIX_M(4)> 覆盖）
                        }
                    }
                }
            }
        }

        // 出口（v7 相邻对）：Set 挂 FIX 管队列（最后一个 CopyOut 之后），
        // Wait M 管驻留——最终 CopyOut 完成后才允许内核结束
        SetFlag<HardEvent::FIX_M>(EVT5162_FIX_M);
        WaitFlag<HardEvent::FIX_M>(EVT5162_FIX_M);
        // L0B 奇偶环出口 drain：消费最后一步的 FREE Set
        // （最后 doneId = (l1ResPp - 1) & 1 = (l1ResPp + 1) & 1）
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>((l1ResPp + 1) & 1));
    }
};

} // namespace small_conv_5162

#endif // WEIGHT_PARTLOAD_PROCESSOR_5162_H
