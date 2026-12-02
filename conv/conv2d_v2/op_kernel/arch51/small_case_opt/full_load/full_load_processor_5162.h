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
 *   - batch 头（v17 A1 分带）：首行 band 装载 + Set<L1_LOAD_DONE(5)>（weight/
 *     bias/band0 之后触发）；后续 band 在行 N 计算期间 MTE2 后台装载——启动段
 *     从整窗装载缩短为首带；
 *   - tile 头（v16）：原 lag-1 FIX_M 相邻对已删除（它强制 ConvFix(T) 等上一个
 *     CopyOut 完全结束，破坏 L0C 双半区乒乓——conv10 实测 9w cycle 全为 cube 空闲）；
 *     [hasBias]：BT 双缓冲 pingpong（tile N 拷贝写/conv 读 BT[N&1]，
 *     零门控——M 管指令完成 != cube 异步读完 BT 表，双缓冲结构上无冲突）；
 *   - K 步头：Set+Wait<M_MTE1(3)>（上一个 ConvFix 读完 L0B，v14 相邻对）-> BL0
 *     -> Set+Wait<BL0_DONE(2)>（BL0/BT 装载完成）；
 *   - ConvFix 前：L0C 半区 lag-2 环 Wait<FIX_M({4,6}[half])>（v16，等"读同一
 *     半区"的上上步 CopyOut 完成，前两步跳过——fixpipe(T-1) 与 ConvFix(T) 重叠）；
 *   - CopyOut 前：Set+Wait<M_FIX(3)>（尾块 ConvFix 写完 L0C 半区）；
 *   - CopyOut 后：Set<FIX_M({4,6}[half])>（挂 FIX 管队列，读完半区触发，供
 *     2 步后写同半区的 ConvFix 消费）；
 *   - 出口：消费环上悬垂 Set（也保证最终 CopyOut 完成后才允许内核结束）。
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
    // A1 分带粒度（v17.2）：首 band 固定 1 个 hoL0 行 chunk（cube 最早开工；
    // 此时 fixpipe 尚未启动、GM 独占，小事务不吃亏——conv7 实测首 band 加倍
    // 即劣化 10.5K，收益全在早开工），后续 band 各含 BAND_ROWS_PER_BAND 个
    // hoL0 行（conv10 实测 hoL0=8 → 7 band 时 MTE2 与 fixpipe 写 GM 争用、
    // 小事务暴增 mte2_busy 29K→120K；后续 2 行粒度事务数减半）。
    // 边界不等距，用显式 nextBandHoOff 追踪；末尾不完整 band 自动截断。
    static constexpr uint32_t BAND_ROWS_PER_BAND = 2;

    Scheme scheme_;
    SetupGmTool<BlockCtx, TilingData> setupGm_;
    SetupFmapGmBatchTool<BlockCtx, TilingData> setupFmapGmBatch_;
    LoadWeightL1Tool<BlockCtx, TilingData> loadWeight_;
    LoadBL0Tool5162<BlockCtx> loadBl0_;
    LoadFmapWindowBandTool5162<BlockCtx, TilingData> loadBand_;
    InitConvFixParamsTool5162<BlockCtx, TilingData> initConvFix_;
    ComputeTool5162<BlockCtx, TilingData> compute_;
    LoadBiasBTTool5162<BlockCtx, TilingData> loadBiasToBt_;
    CopyOutTool5162<BlockCtx, TilingData> copyOut_;

    // 行 band 读窗终点（窗口行坐标）：hoOff 行 chunk 的读区间
    // [hoOff*strideH, end)，end 含 dilatedKernelH 的 halo，钳到窗口高。
    __aicore__ inline uint32_t BandReadEnd(const TilingData& tiling, const FmapRange& w, uint32_t hoOff,
                                           uint32_t curHo) const
    {
        uint32_t dilatedKH = 1 + (static_cast<uint32_t>(tiling.kh) - 1) * static_cast<uint32_t>(tiling.dilationH);
        uint32_t end =
            hoOff * static_cast<uint32_t>(tiling.strideH) + (curHo - 1) * static_cast<uint32_t>(tiling.strideH) +
            dilatedKH;
        if (end > static_cast<uint32_t>(w.curHi)) {
            end = static_cast<uint32_t>(w.curHi);
        }
        return end;
    }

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
        // L0B 双缓冲（v11）：每半 L1B_SIZE/2，K 步 i 用 slot(i&1)。
        // 单槽模式（v28，host 在 smallkernel 窄门内判定 kTotal 装得进全槽时 kL0=kTotal）：
        // 单步 BL0 装载量 > 半槽时两个 slot 装不下，只用 slot 0——slot 索引固定为 0，
        // 否则 (l1ResPp&1) 跨 tile 交替会让 slot 1 的写入越出 L0B。
        // 判据与 host 的半槽收紧边界一致：装载量 ≤ 半槽时 slot 交替本身不越界。
        uint32_t bl0StepElems = static_cast<uint32_t>(tiling.kL0) *
                                static_cast<uint32_t>(AlignB(static_cast<uint32_t>(tiling.nL0), GN0));
        bool l0bSingleSlot = bl0StepElems > (L1B_SIZE_5162 / 2 / sizeof(WeightT));
        uint32_t bl0HalfElems = l0bSingleSlot ? (L1B_SIZE_5162 / sizeof(WeightT)) : (L1B_SIZE_5162 / 2 / sizeof(WeightT));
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
        // v31 量化/激活适配（镜像 legacy IterateBiasScale + InitBuffer L600-640，与 WP 同构）：
        // scale / relu weight 全载到 L1，每 tile 从 L1 搬到 PPB（C2PIPE2GM）。PPB 双缓冲
        // 按 tile 奇偶，就绪由 MTE1→FIX 门保证（见 tile 头/尾）。
        TBuf<TPosition::B1> scaleL1Buf;
        TBuf<TPosition::B1> reluL1Buf;
        TBuf<TPosition::C2PIPE2GM> scaleFbBuf;
        TBuf<TPosition::C2PIPE2GM> reluFbBuf;
        LocalTensor<uint64_t> scaleL1;
        LocalTensor<float> reluL1;
        LocalTensor<uint64_t> scaleFb;
        LocalTensor<float> reluFb;
        bool vecQuant =
            (static_cast<uint8_t>(tiling.quantMode0) == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT));
        bool vecRelu = (static_cast<uint8_t>(tiling.reluMode0) == static_cast<uint8_t>(ReluMode::VECTOR_RELU));
        uint32_t nL0AlignScale = static_cast<uint32_t>(AlignB(tiling.nL0 * sizeof(uint64_t), C0_SIZE));
        uint32_t nL0AlignRelu = static_cast<uint32_t>(AlignB(tiling.nL0 * sizeof(float), BT_ALIGN_5162));
        if (vecQuant) {
            pipe.InitBuffer(scaleL1Buf, static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(uint64_t), C0_SIZE)));
            scaleL1 = scaleL1Buf.Get<uint64_t>();
            pipe.InitBuffer(scaleFbBuf, nL0AlignScale * 2);
            scaleFb = scaleFbBuf.Get<uint64_t>();
        }
        if (vecRelu) {
            pipe.InitBuffer(reluL1Buf, static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(float), C0_SIZE)));
            reluL1 = reluL1Buf.Get<float>();
            pipe.InitBuffer(reluFbBuf, nL0AlignRelu * 2);
            reluFb = reluFbBuf.Get<float>();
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
        LocalTensor<WeightT> wholeBl0 = bl0Buf.Get<WeightT>();
        LocalTensor<L0cT> wholeCl0 = l0cBuf.Get<L0cT>();
        LocalTensor<OutputT> wholeL1Res = l0cBuf.Get<OutputT>();

        // 同步原语（v16）：M_MTE1 / BL0_DONE / M_FIX / L1_LOAD_DONE 仍为相邻对
        // （Set 与消费它的 Wait 标量序相邻，管线空时即时通过，无入口 arm）；
        // L0C 半区环为 lag-2 跨迭代（Set 在 CopyOut 后、Wait 在 2 步后的
        // ConvFix 前，前两步跳过代替 arm——镜像 legacy l1ResPingPongFlag>1）。
        // 尾块 ConvFix 的 pre-quant 标度（阶段一无量化：1.0 走 identity 链路，
        // 镜像 legacy ConvPreProcess 的 SetFixpipePreQuantFlag(deqScalar0) 默认路径）
        // v31：向量量化时 DEQF16_Vector 从 PPB 读 per-channel scale，与标量寄存器互斥
        if (!vecQuant) {
            SetFixpipePreQuantFlag(DEQ_SCALAR_ONE);
        }

        uint32_t l1ResPp = 0; // L0C 半区乒乓计数（镜像 legacy l1ResPingPongFlag）
        uint32_t btPp = 0;    // BT 半区乒乓计数（每 tile +1）
        // L0C 半区环悬垂 Set 计数（v16）：CopyOut 后 Set 时 +1、ConvFix 前 Wait 消费时 -1，
        // 出口据此 drain（每个 id 至多悬垂 1 个）
        uint32_t ringPend[2] = {0, 0};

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
            // v31：scale / relu weight GM -> L1，与 bias 同链同屏障
            if (vecQuant && blockCtx.actualCo > 0) {
                LoadChannelWiseL1FullLoad<uint64_t>(scaleL1, scale0Gm[0], blockCtx.actualCo);
            }
            if (vecRelu && blockCtx.actualCo > 0) {
                LoadChannelWiseL1FullLoad<float>(reluL1, reluWeight0Gm[0], blockCtx.actualCo);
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
                // A1 分带装载（v17）：首带 = 首行 chunk 读窗 [0, band0End)——
                // 边装边算：band N+1 在行 N 计算期间由 MTE2 后台装载（chunk 循环
                // 内 issue），启动段从"整窗装载完"缩短为"首带装载完"（conv10 实测
                // mte2 29K 全卡启动段）。整窗布局逐字节不变（C0 stride 固定
                // windowElems），FMatrix/StepPos/aOff 零改动。Set 挂 MTE2 队列
                // （weight/bias/band0 之后触发），Wait 移入 chunk 循环首 chunk 处
                // （MTE1 驻留，其后 BT/BL0 物理排队——v7 链式语义不变，粒度细化
                // 到 band；id 5 上 S→W 逐 band 交替，无双 set）。
                // 首 band 固定 1 个 hoL0 行（cube 最早开工；启动段 fixpipe 未启动、
                // GM 独占，小事务不吃亏）
                uint32_t band0Rows = blockCtx.hoL0;
                if (band0Rows > blockCtx.actualHo) {
                    band0Rows = blockCtx.actualHo;
                }
                uint32_t band0End = BandReadEnd(tiling, blockWindow, 0, band0Rows);
                loadBand_(tiling, fmapGm, al1, 0, band0End, blockWindow.orgWin, windowElems, blockWindow.hiStart,
                          blockWindow.wiStart, curGroupCin);
                SetFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE);
                // （Wait 在 chunk 循环首 chunk 处消费本 Set）
                // FMatrix = 块窗口 + 边界 pad（每 batch 一次，镜像 legacy LoadAL1）
                initConvFix_.SetFMatrixWindow(blockWindow);

                typename Scheme::ChunkIter chunkIter;
                SpatialChunk chunk;
                // A1 分带边界追踪（v17.2）：不等距——首 band 1 行、后续
                // BAND_ROWS_PER_BAND 行，显式记录下一个边界所在的 hoOff
                uint32_t nextBandHoOff = 0;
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
                    // A1 分带门控（v17.2）：hoOff 命中显式边界（首 band 1 行、后续
                    // BAND_ROWS_PER_BAND 行）——Wait 消费本 band 的 ready Set（MTE1 驻留，
                    // 其后 BT/BL0 物理排队）；同时 issue 下一 band 的装载（MTE2 后台执行，
                    // 与本 band 计算重叠）。band N+1 写区间 [bandStart, bandEnd) 与本 band
                    // 读区间 [hoOff*strideH, bandStart) 严格不相交（halo 已随本 band 装载，
                    // 每行只写一次），无读写冲突。末尾不完整 band 自动截断（预取分支
                    // 仅在本 band 完整时进入）。
                    if (chunkIter.hoOff == nextBandHoOff) {
                        WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE);
                        uint32_t curBandRows =
                            (chunkIter.hoOff == 0) ? blockCtx.hoL0 : BAND_ROWS_PER_BAND * blockCtx.hoL0;
                        uint32_t nextHoOff = chunkIter.hoOff + curBandRows;
                        if (nextHoOff < blockCtx.actualHo) {
                            uint32_t nextRows = BAND_ROWS_PER_BAND * blockCtx.hoL0;
                            if (nextHoOff + nextRows > blockCtx.actualHo) {
                                nextRows = blockCtx.actualHo - nextHoOff;
                            }
                            uint32_t bandStart = BandReadEnd(tiling, blockWindow, chunkIter.hoOff, curBandRows);
                            uint32_t bandEnd = BandReadEnd(tiling, blockWindow, nextHoOff, nextRows);
                            loadBand_(tiling, fmapGm, al1, bandStart, bandEnd - bandStart, blockWindow.orgWin,
                                      windowElems, blockWindow.hiStart, blockWindow.wiStart, curGroupCin);
                            SetFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE);
                        }
                        nextBandHoOff = nextHoOff;
                    }
                    // chunk 在常驻窗口内的选窗（镜像 legacy hStartPos/wStartPos 语义）
                    initConvFix_.SetChunkStepPos(curHo, curWo, chunkIter.hoOff, chunkIter.woOff, tiling);

                    for (uint32_t nOff = 0; nOff < blockCtx.actualCo; nOff += tiling.nL0) {
                        uint32_t curN = tiling.nL0;
                        if (nOff + curN > blockCtx.actualCo) {
                            curN = blockCtx.actualCo - nOff;
                        }
                        // tile 入口（v16）：原 lag-1 FIX_M 相邻对已删除——它强制
                        // ConvFix(T) 等上一个 CopyOut 完全结束，破坏 L0C 双半区乒乓
                        // （conv10 实测 9w cycle 全为 cube 空闲）。半区保护改为
                        // K 步内 ConvFix 前的 lag-2 半区环（见下），fixpipe(T-1)
                        // （读另一半）与 ConvFix(T) 重叠执行。
                        // SetConvKernel（KernelNum=curN，尾 tile 可非对齐，镜像 legacy）
                        initConvFix_.SetKernel(tiling, curN);
                        // v31：量化用例按 tile 设 PPB 地址（双缓冲随 btPp 奇偶），非量化走原路径
                        if (vecQuant || vecRelu) {
                            LocalTensor<uint64_t> scaleFbTile;
                            LocalTensor<float> reluFbTile;
                            if (vecQuant) {
                                scaleFbTile = scaleFb[(btPp & 1) * (nL0AlignScale / sizeof(uint64_t))];
                            }
                            if (vecRelu) {
                                reluFbTile = reluFb[(btPp & 1) * (nL0AlignRelu / sizeof(float))];
                            }
                            initConvFix_.template SetFixPipeConfigForRestore<L0cT>(scaleFbTile, reluFbTile);
                        } else {
                            initConvFix_.template SetFixPipeConfigForRestore<L0cT>();
                        }
                        // 定点恢复配置（镜像 legacy IterateBiasScale 的 SetFixPipeConfig：
                        // shift=42 + int32 累加开 RestorationCtrl；缺失导致尾块 int32 ->
                        // OutputT 转换无数值标度、精度失败）
                        // bias L1 -> BT（v8 双缓冲 pingpong）：本 tile 拷贝写 BT[btPp&1]、
                        // conv 读同一半区——相邻 tile 半区交错，tile N+1 的拷贝与
                        // tile N conv 的 cube 异步 BT 读无冲突；BT_REUSE 门控删除。
                        // 就绪性由 K 步 Wait<BL0_DONE(1)> 链覆盖（拷贝与 BL0 同在
                        // MTE1 队列，S(1) 在其后触发）。
                        LocalTensor<L0cT> biasBT = wholeBT[(btPp & 1) * btHalfElems];
                        if (tiling.hasBias) {
                            loadBiasToBt_(biasBT, biasL1, nOff, curN);
                        }
                        // v31：scale / relu L1 -> PPB，与 BT 同在 MTE1 队列。PPB 双缓冲按 btPp 奇偶。
                        if (vecQuant) {
                            LocalTensor<uint64_t> scaleFbDst = scaleFb[(btPp & 1) * (nL0AlignScale / sizeof(uint64_t))];
                            LocalTensor<uint64_t> scaleL1Src = scaleL1[nOff];
                            initConvFix_.template LoadChannelWiseFB<uint64_t>(
                                scaleFbDst, scaleL1Src, curN, PostProcBufBlockMode::PRE_QUANT);
                        }
                        if (vecRelu) {
                            LocalTensor<float> reluFbDst = reluFb[(btPp & 1) * (nL0AlignRelu / sizeof(float))];
                            LocalTensor<float> reluL1Src = reluL1[nOff];
                            initConvFix_.template LoadChannelWiseFB<float>(
                                reluFbDst, reluL1Src, curN, PostProcBufBlockMode::PRE_RELU);
                        }
                        // PPB 就绪门（v31，与 WP 同构）：Set 挂 MTE1 队列（拷贝之后），Wait 在
                        // CopyOut 前。id 复用 L0C 环 RING0（EVT5162_FIX_M_RING0=4）：L0C 环是
                        // FIX→M 方向，本门是 MTE1→FIX 方向，不冲突。
                        if (vecQuant || vecRelu) {
                            SetFlag<HardEvent::MTE1_FIX>(EVT5162_FIX_M_RING0);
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
                            // L0B 门控（v16 恢复 v14 相邻对）：Set 挂 M 管队列
                            // （上一步 ConvFix 之后，cube 完成才触发——v14 黄区
                            // 实测定论），Wait 标量阻塞后放行 BL0。
                            // 该对与 tile 尾 M_FIX 对共用 id 3（v14 验证）：M_MTE1
                            // 的 Set 等 cube 完成触发，恰保证 M_FIX Set 派发时上一个
                            // M_FIX Wait 已消费——v15 删除此对是 id3 double-set
                            // 错误打印的根因，必须保留。
                            SetFlag<HardEvent::M_MTE1>(EVT5162_M_FIX);
                            WaitFlag<HardEvent::M_MTE1>(EVT5162_M_FIX);
                            LocalTensor<WeightT> bl0 = wholeBl0[(l0bSingleSlot ? 0 : (l1ResPp & 1)) * bl0HalfElems];
                            loadBl0_(blockCtx, bl0, bl1, kOff, curK, nOff, curN);
                            // BL0 装载完成，ConvFix 可执行（固定 id 2，相邻对）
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
                                compute_.SetTailPostProc(convFixParams, vecQuant,
                                                        static_cast<uint8_t>(tiling.reluMode0));
                            }

                            // L0C 半区 lag-2 环（v16，镜像 legacy MMadTools::Mad 的
                            // l1ResPingPongFlag 门）：本步写 half(l1ResPp&1)，只需等
                            // "读同一半区"的历史 CopyOut 完成而非紧邻上一步——
                            // ConvFix(T) 与 fixpipe(T-1)（读另一半）重叠执行。
                            // 单 K：等 T-2 的 CopyOut，前两个 tile 跳过（legacy
                            // flag>1 同款）；多 K：仅本 tile 第 2 步（j==1）需等——
                            // 它写的正是上 tile CopyOut 读的半区（首 tile 跳过，镜像
                            // legacy L230-233 条件），其余步骤经标量顺序传递覆盖。
                            bool l0cGate = (kIters == 1) ? (l1ResPp > 1) : (kl0 == 1 && l1ResPp >= kIters);
                            if (l0cGate) {
                                event_t l0cRingId =
                                    (l1ResPp & 1) ? EVT5162_FIX_M_RING1 : EVT5162_FIX_M_RING0;
                                WaitFlag<HardEvent::FIX_M>(l0cRingId);
                                ringPend[l1ResPp & 1]--;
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
                        }

                        // CopyOut 前：等尾块 ConvFix 写完本 tile 的 L0C 半区。
                        // Set 挂 M 管队列（尾块 ConvFix 之后），Wait FIX 管驻留
                        SetFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
                        WaitFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
                        // PPB 就绪门（v31）：等本 tile 的 scale/relu PPB 拷贝完成
                        if (vecQuant || vecRelu) {
                            WaitFlag<HardEvent::MTE1_FIX>(EVT5162_FIX_M_RING0);
                        }
                        // CopyOut：结果半区 fixpipe（V516, NCHW=COLUMN_MAJOR）
                        uint32_t resHalf = (l1ResPp & 1) ^ 1;
                        copyOut_.template DoCopyOut<OutputT, L0cT>(
                            blockCtx, tiling, y, wholeL1Res, resHalf, L1C_HALF_ELEMS, chunk.outOff, chunk.fpMSize,
                            chunk.curMAlign, curN, chunk.fpDnNum, chunk.fpDstDnStride, nOff, groupPlan.groupCoutOff);
                        // L0C 半区环 Set（v16）：挂 FIX 管队列（fixpipe 之后），
                        // CopyOut 读完半区才触发，供 2 步后写同半区的 ConvFix 消费
                        // （镜像 legacy CopyOutToolsHWMode 尾部的 SetFlag<FIX_M>）
                        SetFlag<HardEvent::FIX_M>((resHalf & 1) ? EVT5162_FIX_M_RING1 : EVT5162_FIX_M_RING0);
                        ringPend[resHalf & 1]++;
                    }
                }
            }
        }

        // 出口（v16）：消费 L0C 半区环上的悬垂 Set（每个 id 至多 1 个）——
        // 同时保证最后一个 CopyOut 完成后才允许内核结束
        if (ringPend[0] > 0) {
            WaitFlag<HardEvent::FIX_M>(EVT5162_FIX_M_RING0);
        }
        if (ringPend[1] > 0) {
            WaitFlag<HardEvent::FIX_M>(EVT5162_FIX_M_RING1);
        }
    }
};

} // namespace small_conv_5162

#endif // FULL_LOAD_PROCESSOR_5162_H
