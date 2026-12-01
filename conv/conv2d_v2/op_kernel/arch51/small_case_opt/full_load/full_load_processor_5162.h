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
 * FullLoadProcessor5162：smallkernel full_load 的 5162（ConvFix）实现。
 *
 * 数据流（对照 35 系 full_load 与 5162 legacy HW-mode）：
 *   GM --MTE2--> L1(A1: 整块 fmap 窗口常驻; B1: 权重/bias)
 *   B1 --MTE1(Load2D)--> L0B(B2) --ConvFix--> L0C(半区乒乓累加, 尾块产 OutputT)
 *   L0C --Fixpipe(V516, COLUMN_MAJOR)--> GM(NCHW)
 *
 * 编排：group(恒 1 步, host 窄门保证 NORMAL) -> batch(串行, A1 重载) ->
 *       chunk(HwScheme) -> N-tile -> K 步（ConvFix 累加链）。
 *
 * 同步协议（黄区 v7：全量相邻对 flag 门控，PipeBarrier 方案废弃——实测不
 *   跨管阻塞：fixpipe 滞后 2 tile 读半区被覆写(+32)、早期 tile conv 抢跑读
 *   未装载输入(L0C 整片饱和)均为其后果。flag Wait 为管线驻留语义，MTE2->M
 *   依赖经链式驻留 Wait 成立——cube 等 fmap 装载的硬件链：
 *     M 队列 [Wait<BL0_DONE(1)> -> ConvFix]
 *       <- MTE1 队列 [Wait<L1_LOAD_DONE(5)> -> BT -> BL0 -> Set(1)]
 *         <- MTE2 队列 [bias/weight/A1 拷贝 -> Set(5)]
 *   - batch 头：Set+Wait<L1_LOAD_DONE(5)>（bias/weight/A1 全部装载完成）；
 *   - tile 头：Set+Wait<FIX_M(4)>（上一个 CopyOut 读完 L0C 半区）
 *     [hasBias]：BT 双缓冲 pingpong（tile N 拷贝写/conv 读 BT[N&1]，
 *     零门控——M 管指令完成 != cube 异步读完 BT 表，双缓冲结构上无冲突）；
 *   - K 步头：Set+Wait<L0B_FREE(0)>（上一个 ConvFix 读完 L0B）-> BL0 装载
 *     -> Set+Wait<BL0_DONE(1)>（BL0/BT 装载完成）-> ConvFix；
 *   - CopyOut 前：Set+Wait<M_FIX(3)>（尾块 ConvFix 写完 L0C 半区）；
 *   - 出口：Set+Wait<FIX_M(4)>（最终 CopyOut 完成后才允许内核结束）。
 *   （v4 同款协议——当年 full_load 带全链精度正确，WP 失败已定位为数据 bug）
 */
#ifndef FULL_LOAD_PROCESSOR_5162_H
#define FULL_LOAD_PROCESSOR_5162_H

#include "../conv2d_small_kernel_tile_ops_5162.h"

namespace small_conv_5162 {

using small_conv::FmapRange;
using small_conv::GroupPlan;
using small_conv::LoadChannelWiseL1FullLoad;
using small_conv::LoadWeightL1Tool;
using small_conv::SetupFmapGmBatchTool;
using small_conv::SetupGmTool;
using small_conv::SpatialChunk;

template <typename BlockCtx, typename TilingData, typename Scheme>
struct FullLoadProcessor5162 {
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

    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        FmapRange blockWindow = scheme_.ResolveBlockWindow(blockCtx, tiling);
        uint32_t windowElems = blockWindow.curHi * blockWindow.orgWin;
        uint32_t al1Elems = windowElems * blockCtx.cinAlignedFmap;
        uint32_t bl1Elems = blockCtx.k1Total * blockCtx.n1PerCore * GN0 * GK0;
        if (al1Elems == 0 || bl1Elems == 0 || blockCtx.kTotalFmap == 0) {
            return;
        }
        uint32_t l1ResFactor = sizeof(L0cT) / sizeof(OutputT);

        // ---- TPipe 分配（顺序/口径镜像 legacy InitBufferWithDoubleBuf：B2 -> CO1 -> A1 -> B1 -> C2） ----
        // 5162 上 A1/B1/CO1 共享统一池（L0A 虚拟 768KB = L0C 256KB + L1 512KB）：
        // l0cBuf 必须最先分配，L0C 落在池基址（legacy 的 ConvFix XD = 0x0/0x20000）；
        // 若 A1/B1 先分配，CO1 会被挤到其后（实测 0x79200），半区越出 512KB L1 界
        // （黄区寄存器对照：XD 在 0x79200/0x99200 跳变 vs legacy 0x0/0x20000）。
        TPipe pipe;
        TBuf<TPosition::B2> bl0Buf;
        TBuf<TPosition::CO1> l0cBuf;
        TBuf<TPosition::A1> a1Buf;
        TBuf<TPosition::B1> b1Buf;
        TBuf<TPosition::B1> biasL1Buf;
        TBuf<TPosition::C2> btBuf;
        pipe.InitBuffer(bl0Buf, L1B_SIZE_5162);
        pipe.InitBuffer(l0cBuf, L1C_SIZE_5162);
        pipe.InitBuffer(a1Buf, al1Elems * sizeof(FmapT));
        pipe.InitBuffer(b1Buf, bl1Elems * sizeof(WeightT));
        LocalTensor<FmapT> al1;
        LocalTensor<BiasT> biasL1;
        al1 = a1Buf.Get<FmapT>();
        if (tiling.hasBias) {
            // bias L1 按实际 dtype 尺寸 + 64B 对齐预留（覆盖 BT 拷贝的越界读；与 tiling 的
            // L1 预算口径一致——此前按 L0cT(4B) 预留是 2 倍过量，会挤占统一池预算外空间）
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
        LocalTensor<WeightT> bl1 = b1Buf.Get<WeightT>();
        LocalTensor<L0cT> wholeBT = btBuf.Get<L0cT>();
        LocalTensor<WeightT> bl0 = bl0Buf.Get<WeightT>();
        LocalTensor<L0cT> wholeCl0 = l0cBuf.Get<L0cT>();
        LocalTensor<OutputT> wholeL1Res = l0cBuf.Get<OutputT>();

        // 相邻对协议无入口 arm：所有 Set 与消费它的 Wait 在标量序中相邻，
        // 管线空时（首个 tile/K 步）Set 即时触发、Wait 即时通过。
        // 尾块 ConvFix 的 pre-quant 标度（阶段一无量化：1.0 走 identity 链路，
        // 镜像 legacy ConvPreProcess 的 SetFixpipePreQuantFlag(deqScalar0) 默认路径）
        SetFixpipePreQuantFlag(DEQ_SCALAR_ONE);

        uint32_t l1ResPp = 0; // L0C 半区乒乓计数（镜像 legacy l1ResPingPongFlag）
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
            // 尾组 clamp（NORMAL 单步时不触发，镜像 35 防御）
            uint32_t curGroupCin = blockCtx.groupCinStep;
            if (groupPlan.groupChanOff + blockCtx.groupCinStep > static_cast<uint32_t>(tiling.cin)) {
                curGroupCin = static_cast<uint32_t>(tiling.cin) - groupPlan.groupChanOff;
            }
            uint32_t kTotalCur = blockCtx.kTotalFmap;
            if (curGroupCin < blockCtx.groupCinStep) {
                kTotalCur = static_cast<uint32_t>(AlignB(curGroupCin, GK0Fmap)) * tiling.kh * tiling.kw;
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

            // bias GM -> L1(B1)（32B..64B 越界预清内含）
            // 装载确认不单独设屏障——与 weight/A1 一起挂到 batch 头合并屏障
            // L1_LOAD_DONE(5)（MTE2 按序执行，一次 Set 证明队列全部拷贝完成）
            if (tiling.hasBias && blockCtx.actualCo > 0) {
                LoadChannelWiseL1FullLoad<BiasT>(biasL1, biasGm[0], blockCtx.actualCo);
            }
            // 权重 GM -> L1(B1)（NZ 整装，重用 35 工具：DataCopy 指令无关）
            // 装载确认同样挂到 batch 头合并屏障 L1_LOAD_DONE(5)
            loadWeight_(blockCtx, tiling, filterGm, bl1);

            // B=1 硬门限（GetSmallKernelValFor5162 强制 singleCoreBatch==1）：batchIdx 恒为 0，
            // 无需 A1 复用屏障（跨 batch/组 的 A1 覆写保护由 CopyOut 前的
            // Wait<M_FIX(3)>（M 管排空）覆盖）
            for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
                setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, fmapGm);
                // 整块 fmap 窗口 GM -> L1(A1)（NCHW Dn2Nz，布局与 ConvFix A 操作数约定一致）
                scheme_.LoadFmapWindow(tiling, fmapGm, al1, blockWindow.curHi, blockWindow.hiStart, blockWindow.curWi,
                                       blockWindow.wiStart, 0, curGroupCin);
                // 装载门控（v7 相邻对）：Set 挂 MTE2 管队列（bias/weight 组头入队 +
                // A1 本处入队，全部拷贝之后触发），Wait MTE1 管驻留——后续 BT/BL0
                // 物理排在 Wait 后；ConvFix 再经 K 步内 Wait<BL0_DONE(1)>（M 管驻留）
                // 链式等到本 Set——fmap/权重没落 L1 之前 cube 不可能执行
                SetFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE);
                WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE);
                // FMatrix = 块窗口 + 边界 pad（每 batch 一次，镜像 legacy LoadAL1）
                initConvFix_.SetFMatrixWindow(blockWindow);

                typename Scheme::ChunkIter chunkIter;
                SpatialChunk chunk;
                for (bool more = scheme_.ChunkFirst(blockCtx, tiling, chunkIter, chunk); more;
                     more = scheme_.ChunkNext(blockCtx, tiling, chunkIter, chunk)) {
                    // chunk 的输出几何（HwScheme：ChunkIter 携带 hoOff/woOff）
                    uint32_t curHo = blockCtx.hoL0;
                    if (chunkIter.hoOff + curHo > blockCtx.actualHo) {
                        curHo = blockCtx.actualHo - chunkIter.hoOff;
                    }
                    uint32_t curWo = blockCtx.woL0;
                    if (chunkIter.woOff + curWo > blockCtx.actualWo) {
                        curWo = blockCtx.actualWo - chunkIter.woOff;
                    }
                    // chunk 在常驻窗口内的选窗（镜像 legacy hStartPos/wStartPos 语义）
                    initConvFix_.SetChunkStepPos(curHo, curWo, chunkIter.hoOff, chunkIter.woOff, tiling);

                    for (uint32_t nOff = 0; nOff < blockCtx.actualCo; nOff += tiling.nL0) {
                        uint32_t curN = tiling.nL0;
                        if (nOff + curN > blockCtx.actualCo) {
                            curN = blockCtx.actualCo - nOff;
                        }
                        // tile 入口：等上一个 tile 的 CopyOut 读完其 L0C 半区。
                        // M↔FIX 门控对（黄区 v6 恢复，v5 PipeBarrier 实测不跨管
                        // 阻塞——fixpipe 滞后读半区会被后续 ConvFix 覆写）：
                        // Set 挂 FIX 管队列（上一个 CopyOut 之后），Wait M 管驻留
                        SetFlag<HardEvent::FIX_M>(EVT5162_FIX_M);
                        WaitFlag<HardEvent::FIX_M>(EVT5162_FIX_M);
                        // SetConvKernel（KernelNum=curN，尾 tile 可非对齐，镜像 legacy）
                        initConvFix_.SetKernel(tiling, curN);
                        // 定点恢复配置（镜像 legacy IterateBiasScale 的 SetFixPipeConfig：
                        // shift=42 + int32 累加开 RestorationCtrl；缺失导致尾块 int32 ->
                        // OutputT 转换无数值标度、精度失败）
                        initConvFix_.template SetFixPipeConfigForRestore<L0cT>();
                        // bias L1 -> BT（v8 双缓冲 pingpong）：本 tile 拷贝写 BT[btPp&1]、
                        // conv 读同一半区——相邻 tile 半区交错，tile N+1 的拷贝与
                        // tile N conv 的 cube 异步 BT 读无冲突；BT_REUSE 门控删除。
                        // 就绪性由 K 步 Wait<BL0_DONE(1)> 链覆盖（拷贝与 BL0 同在
                        // MTE1 队列，S(1) 在其后触发）。
                        LocalTensor<L0cT> biasBT = wholeBT[(btPp & 1) * btHalfElems];
                        if (tiling.hasBias) {
                            loadBiasToBt_(biasBT, biasL1, nOff, curN);
                        }
                        btPp++;

                        uint32_t kL0Chunk = static_cast<uint32_t>(tiling.kL0);
                        uint32_t kIters = static_cast<uint32_t>(CeilDiv(kTotalCur, kL0Chunk));
                        for (uint32_t kl0 = 0; kl0 < kIters; kl0++) {
                            uint32_t kOff = kl0 * kL0Chunk;
                            bool isLast = (kl0 == kIters - 1);
                            uint32_t curKAL0 = kL0Chunk;
                            uint32_t curK = kL0Chunk;
                            if (isLast) {
                                curKAL0 = kTotalCur - kOff;
                                curK = static_cast<uint32_t>(AlignB(curKAL0, GK0));
                            }
                            // L0B 环（v10）：FREE 用奇偶 {0,1}（M→MTE1 跨迭代），
                            // DONE 用固定 id 2（MTE1→M 相邻对）——两方向必须分 id：
                            // flag 按 id 全局寻址，同一 id 被两条管的 Set 交替写入
                            // 时相对时序不可控，DONE Wait 会误消费 FREE Set（v9 实测）
                            event_t ringId = static_cast<event_t>(l1ResPp & 1);
                            event_t prevId = static_cast<event_t>((l1ResPp + 1) & 1);
                            // 等上一步 ConvFix 读完 L0B（消费上一步的 FREE Set）
                            WaitFlag<HardEvent::M_MTE1>(prevId);
                            loadBl0_(blockCtx, bl0, bl1, kOff, curK, nOff, curN);
                            // BL0 装载完成，ConvFix 可执行（固定 id 2）
                            SetFlag<HardEvent::MTE1_M>(EVT5162_BL0_DONE);
                            WaitFlag<HardEvent::MTE1_M>(EVT5162_BL0_DONE);
                            // L0C 布局 stride（尾块去 strideFactor，镜像 legacy 尾块覆盖）
                            initConvFix_.SetL0CStridePara(curHo, curWo, isLast);

                            bool firstK = (kl0 == 0);
                            bool singleK = (kIters == 1);
                            ConvFixBitModeParams convFixParams = compute_.MakeParams(tiling.hasBias != 0, firstK,
                                                                                     singleK);
                            uint32_t processCin = isLast ? curKAL0 / tiling.kernelHxkernelW :
                                                           kL0Chunk / tiling.kernelHxkernelW;
                            if (isLast && processCin > 0) {
                                // 镜像 legacy 尾块修正（ReduceOneK/ReduceK 的
                                // orgCi % processCin）：ci 未对齐时（如 [1,54,56,56]，
                                // cin 54 对齐到 64）只计算真实剩余通道，A1 的 c0 对齐
                                // pad 区不参与卷积
                                uint32_t modValue = static_cast<uint32_t>(tiling.orgCi) % processCin;
                                if (modValue > 0) {
                                    processCin = modValue;
                                }
                            }
                            convFixParams.SetCin(static_cast<uint16_t>(processCin));
                            if (isLast) {
                                compute_.SetTailPostProc(convFixParams);
                            }

                            // A 操作数：al1 的 cin 块平面偏移（镜像 legacy tempL1CinOffset =
                            // kAL0Iter * kL0/kernelHxW * currentL1Hin）
                            uint32_t aOff = (kOff / tiling.kernelHxkernelW) * windowElems;
                            uint32_t half = l1ResPp & 1;
                            uint32_t preHalf = (l1ResPp + 1) & 1;
                            uint32_t halfOff = half * L1C_HALF_ELEMS;
                            uint32_t preOff = preHalf * L1C_HALF_ELEMS;
                            LocalTensor<FmapT> aSlice = al1[aOff];
                            LocalTensor<L0cT> cl0Dst = wholeCl0[halfOff];
                            LocalTensor<L0cT> cl0Src = wholeCl0[preOff];
                            LocalTensor<OutputT> resDst = wholeL1Res[halfOff * l1ResFactor];
                            if (!isLast) {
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

                        // CopyOut 前：等尾块 ConvFix 写完本 tile 的 L0C 半区。
                        // Set 挂 M 管队列（尾块 ConvFix 之后），Wait FIX 管驻留
                        SetFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
                        WaitFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
                        // CopyOut：结果半区 fixpipe（V516, NCHW=COLUMN_MAJOR）
                        uint32_t resHalf = (l1ResPp & 1) ^ 1;
                        copyOut_.template DoCopyOut<OutputT, L0cT>(
                            blockCtx, tiling, y, wholeL1Res, resHalf, L1C_HALF_ELEMS, chunk.outOff, chunk.fpMSize,
                            chunk.curMAlign, curN, chunk.fpDnNum, chunk.fpDstDnStride, nOff, groupPlan.groupCoutOff);
                        // （CopyOut 完成依赖由下个 tile 头 / 出口的 Wait<FIX_M(4)> 覆盖）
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

#endif // FULL_LOAD_PROCESSOR_5162_H
