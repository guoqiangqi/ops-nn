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
 * 同步协议（阶段一：保守串行屏障，先保正确性）：
 *   - GM->L1 装载后 Set+Wait 相邻屏障（MTE2_MTE1 / MTE2_M）；
 *   - M<->MTE1 环（单物理 flag，id=0，两方向共用——黄区 v1.3 实测：该管线对的
 *     flag 不按 (方向,id) 寻址，跨 id 会撞车）：
 *       tile 起点 [hasBias]: Wait(0) -> BT 拷贝 -> Set(0)（排空 M 管后重 arm）
 *       K 步: Wait<M_MTE1>(0) -> BL0 装载 -> Set+Wait<MTE1_M>(0) -> ConvFix
 *             -> Set<M_MTE1>(0)（下一 K 步/tile 的 Wait 消费，跨 tile 连续）
 *     入口 arm / 出口 drain 与环配对；
 *   - L0C 半区：尾块 ConvFix 后 Set+Wait M_FIX；fixpipe 后 Set FIX_M；下一 tile 前 Wait FIX_M；
 *   - A1 重载（batch>=2）：Set+Wait M_MTE2 屏障（镜像 legacy weight-bypass 用法）。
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
        pipe.InitBuffer(btBuf, AlignB(tiling.nL0 * sizeof(L0cT), BT_ALIGN_5162));
        LocalTensor<WeightT> bl1 = b1Buf.Get<WeightT>();
        LocalTensor<L0cT> biasBT = btBuf.Get<L0cT>();
        LocalTensor<WeightT> bl0 = bl0Buf.Get<WeightT>();
        LocalTensor<L0cT> wholeCl0 = l0cBuf.Get<L0cT>();
        LocalTensor<OutputT> wholeL1Res = l0cBuf.Get<OutputT>();

        // 入口 arm（M<->MTE1 环的初始 flag；出口 drain 配对）
        SetFlag<HardEvent::M_MTE1>(EVT5162_L0_SYNC);
        // 尾块 ConvFix 的 pre-quant 标度（阶段一无量化：1.0 走 identity 链路，
        // 镜像 legacy ConvPreProcess 的 SetFixpipePreQuantFlag(deqScalar0) 默认路径）
        SetFixpipePreQuantFlag(DEQ_SCALAR_ONE);

        uint32_t l1ResPp = 0; // L0C 半区乒乓计数（镜像 legacy l1ResPingPongFlag）
        bool firstTile = true;
        uint32_t lastFixEv = 0;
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
            if (tiling.hasBias && blockCtx.actualCo > 0) {
                LoadChannelWiseL1FullLoad<BiasT>(biasL1, biasGm[0], blockCtx.actualCo);
                SetFlag<HardEvent::MTE2_MTE1>(EVT5162_BIAS_L1_DONE);
                WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BIAS_L1_DONE);
            }
            // 权重 GM -> L1(B1)（NZ 整装，重用 35 工具：DataCopy 指令无关）
            loadWeight_(blockCtx, tiling, filterGm, bl1);
            SetFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_DONE);
            WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_DONE);

            for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
                if (batchIdx > 0) {
                    // A1 复用屏障：M 侧 ConvFix 消费完旧窗口后才允许 MTE2 覆写
                    SetFlag<HardEvent::M_MTE2>(EVT5162_L1_REUSE);
                    WaitFlag<HardEvent::M_MTE2>(EVT5162_L1_REUSE);
                }
                setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, fmapGm);
                // 整块 fmap 窗口 GM -> L1(A1)（NCHW Dn2Nz，布局与 ConvFix A 操作数约定一致）
                scheme_.LoadFmapWindow(tiling, fmapGm, al1, blockWindow.curHi, blockWindow.hiStart, blockWindow.curWi,
                                       blockWindow.wiStart, 0, curGroupCin);
                SetFlag<HardEvent::MTE2_M>(EVT5162_AL1_DONE);
                WaitFlag<HardEvent::MTE2_M>(EVT5162_AL1_DONE);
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
                        // tile 入口：等上一个 tile 的 fixpipe 释放 L0C（保守串行）
                        if (!firstTile) {
                            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(lastFixEv));
                        }
                        firstTile = false;
                        anyTile = true;
                        // SetConvKernel（KernelNum=curN，尾 tile 可非对齐，镜像 legacy）
                        initConvFix_.SetKernel(tiling, curN);
                        // 定点恢复配置（镜像 legacy IterateBiasScale 的 SetFixPipeConfig：
                        // shift=42 + int32 累加开 RestorationCtrl；缺失导致尾块 int32 ->
                        // OutputT 转换无数值标度、精度失败）
                        initConvFix_.template SetFixPipeConfigForRestore<L0cT>();
                        // bias L1 -> BT（挂入 M<->MTE1 环：先 Wait 排空 M 管（前序 ConvFix
                        // 读完 BT），拷贝后 re-arm；拷贝与 K 步内 BL0 装载同在 MTE1 管排队，
                        // 由 K 步内 Set/Wait<MTE1_M>(环) 屏障覆盖就绪性）
                        if (tiling.hasBias) {
                            WaitFlag<HardEvent::M_MTE1>(EVT5162_L0_SYNC);
                            loadBiasToBt_(biasBT, biasL1, nOff, curN);
                            SetFlag<HardEvent::M_MTE1>(EVT5162_L0_SYNC);
                        }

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
                            // BL0：等 M<->MTE1 环 flag（前序 ConvFix 完成）-> B1->B2 装载
                            // -> Set/Wait<MTE1_M>(环) 屏障（覆盖 BL0 装载与 BT 拷贝）
                            WaitFlag<HardEvent::M_MTE1>(EVT5162_L0_SYNC);
                            loadBl0_(blockCtx, bl0, bl1, kOff, curK, nOff, curN);
                            SetFlag<HardEvent::MTE1_M>(EVT5162_L0_SYNC);
                            WaitFlag<HardEvent::MTE1_M>(EVT5162_L0_SYNC);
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
                            SetFlag<HardEvent::M_MTE1>(EVT5162_L0_SYNC); // 环 re-arm（M 管侧）
                            if (isLast) {
                                event_t ev = static_cast<event_t>(l1ResPp & 1);
                                SetFlag<HardEvent::M_FIX>(ev);
                                WaitFlag<HardEvent::M_FIX>(ev);
                            }
                        }

                        // CopyOut：结果半区 fixpipe（V516, NCHW=COLUMN_MAJOR）
                        // P3 修复：FIX_M 用 (l1ResPp&1)+2 避免与 M_FIX 同 id double-set
                        uint32_t resHalf = (l1ResPp & 1) ^ 1;
                        copyOut_.template DoCopyOut<OutputT, L0cT>(
                            blockCtx, tiling, y, wholeL1Res, resHalf, L1C_HALF_ELEMS, chunk.outOff, chunk.fpMSize,
                            chunk.curMAlign, curN, chunk.fpDnNum, chunk.fpDstDnStride, nOff, groupPlan.groupCoutOff);
                        lastFixEv = (l1ResPp & 1) + FIX_M_ID_OFFSET;
                        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(lastFixEv));
                    }
                }
            }
        }

        // 出口 drain（与入口 arm / 尾部 Set 配对）
        if (anyTile) {
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(lastFixEv));
        }
        WaitFlag<HardEvent::M_MTE1>(EVT5162_L0_SYNC);
    }
};

} // namespace small_conv_5162

#endif // FULL_LOAD_PROCESSOR_5162_H
