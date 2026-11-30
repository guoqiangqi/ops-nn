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
 * 同步协议（黄区 v5：PipeBarrier 同管屏障——5162 跨管 flag 机制不可靠，
 *   v3 环协议与 v4 相邻对协议均 double-set（Set 挂 M 管、Wait 挂 MTE1 管，
 *   两管异步竞态——黄区实测）。v5 全部同步改用标量阻塞的整管排空屏障，零事件 id：
 *   - tile 头：Set+Wait<FIX_M(4)>（上一个 CopyOut 读完 L0C——M↔FIX 门控，
 *     v6 恢复：PipeBarrier 不跨管阻塞，fixpipe 滞后会读到被覆写的半区）
 *     [hasBias]：PipeBarrier<PIPE_M>（上一个 ConvFix 读完 BT）后拷 BT；
 *   - KBlk 头：PipeBarrier<PIPE_MTE1>（上一个 KBlk 的 BL0 读完 B1）
 *     -> 切片装载 -> PipeBarrier<PIPE_MTE2>（切片装载完成）；
 *   - K 步头：PipeBarrier<PIPE_M>（上一个 ConvFix 读完 L0B）-> BL0
 *     -> PipeBarrier<PIPE_MTE1>（BL0 装载完成）-> ConvFix；
 *   - CopyOut 前：Set+Wait<M_FIX(3)>（尾块 ConvFix 写完 L0C——fixpipe 门控）；
 *   - 出口：PipeBarrier<PIPE_FIX>（最终 CopyOut 完成后才允许内核结束）。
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
        pipe.InitBuffer(btBuf, AlignB(tiling.nL0 * sizeof(L0cT), BT_ALIGN_5162));
        LocalTensor<WeightT> bl0 = bl0Buf.Get<WeightT>();
        LocalTensor<L0cT> wholeCl0 = l0cBuf.Get<L0cT>();
        LocalTensor<OutputT> wholeL1Res = l0cBuf.Get<OutputT>();
        LocalTensor<L0cT> biasBT = btBuf.Get<L0cT>();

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

        uint32_t l1ResPp = 0;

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
            // PipeBarrier<PIPE_M> 排空覆盖；若放开 batch 需补 M 管排空时序审查）
            for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
                setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, fmapGm);
                scheme_.LoadFmapWindow(tiling, fmapGm, al1, blockWindow.curHi, blockWindow.hiStart, blockWindow.curWi,
                                       blockWindow.wiStart, 0, curGroupCin);
                // 装载排空：bias（组头入队）+ A1（本处入队）全部完成
                // （MTE2 按序执行，整管排空即 L1 内 bias/A1 全部就绪）
                PipeBarrier<PIPE_MTE2>();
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
                            if (tiling.hasBias) {
                                // 排空 M 管（上一个 tile 的 ConvFix 读完 BT）后拷 BT
                                PipeBarrier<PIPE_M>();
                                loadBiasToBt_(biasBT, biasL1, nOff, curN);
                            }

                            // K-block 循环：权重切片流过 B1
                            for (uint32_t kBlk = 0; kBlk < kBlkCnt; kBlk++) {
                                uint32_t kBlkOff = kBlk * kBL1Eff;
                                uint32_t curKBlk = kTotalCur - kBlkOff;
                                if (curKBlk > kBL1Eff) {
                                    curKBlk = kBL1Eff;
                                }
                                bool isLastKBlk = (kBlk == kBlkCnt - 1);

                                // B1 权重切片装载（GM -> L1/B1）前先排空 MTE1 管
                                // （上一个 KBlk 的 BL0 全部读完 B1；首个 KBlk 管空即时通过）
                                PipeBarrier<PIPE_MTE1>();
                                loadWeightBlock_(blockCtx, tiling, filterGm, bl1, kBlkOff, curKBlk, nOff, n1TileCur,
                                                 n1Total);
                                // 切片装载完成（MTE2 排空）
                                PipeBarrier<PIPE_MTE2>();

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

                                    // BL0 装载前排空 M 管（上一个 ConvFix 读完 L0B）
                                    PipeBarrier<PIPE_M>();
                                    loadBl0Block_(bl0, bl1, kOffInner, curKInner, n1TileCur);
                                    // BL0 装载完成（MTE1 排空，本 tile 的 BT 拷贝亦随队完成）
                                    PipeBarrier<PIPE_MTE1>();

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
                                }
                                // （B1 释放由下个 KBlk 头的 PipeBarrier<PIPE_MTE1> 排空承担）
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
                            // （CopyOut 完成依赖由下个 tile 头 / 出口的 PipeBarrier<PIPE_FIX> 排空覆盖）
                        }
                    }
                }
            }
        }

        // 出口：排空 FIX 管（最后一个 CopyOut 完成后才允许内核结束）
        PipeBarrier<PIPE_FIX>();
    }
};

} // namespace small_conv_5162

#endif // WEIGHT_PARTLOAD_PROCESSOR_5162_H
