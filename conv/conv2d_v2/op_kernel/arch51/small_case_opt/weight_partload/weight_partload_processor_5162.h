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
 *   未装载输入(L0C 整片饱和)均为其后果。v20 曾在 batch 头改用 PipeBarrier<PIPE_MTE2>，
 *   v23 黄区 conv81 头部数据错，v24 回退——PipeBarrier 在 5162 上是否阻塞标量未确认，
 *   不作为跨管门控使用。
 *   flag Wait 为管线驻留语义，MTE2->M
 *   依赖经链式驻留 Wait 成立——cube 等 fmap/切片装载的硬件链：
 *     M 队列 [Wait<BL0_DONE(2)> -> ConvFix]
 *       <- MTE1 队列 [Wait<SLICE_READY(7)> -> BL0 -> Set(2)]
 *         <- MTE2 队列 [bias/A1/切片 拷贝 -> Set(7)]
 *   - batch 头：Set+Wait<L1_LOAD_DONE(5)>（bias/A1 全部装载完成）；
 *   - tile 头（v16）：原 lag-1 FIX_M 相邻对已删除（它强制 ConvFix(T) 等上一个
 *     CopyOut 完全结束，破坏 L0C 双半区乒乓）；
 *     [hasBias]：BT 双缓冲 pingpong（tile N 拷贝写/conv 读 BT[N&1]，
 *     零门控——M 管指令完成 != cube 异步读完 BT 表，双缓冲结构上无冲突）；
 *   - KBlk 头：Set+Wait<BL1_SLICE_FREE(6)>（上一个 KBlk 的 BL0 读完 B1）
 *     -> 切片装载 -> Set+Wait<BL1_SLICE_READY(7)>（切片装载完成）；
 *   - K 步头：Set+Wait<M_MTE1(3)>（上一步 ConvFix 读完 L0B，v14 相邻对）-> BL0
 *     -> Set+Wait<BL0_DONE(2)>（BL0/BT 装载完成）-> ConvFix；
 *   - ConvFix 前：L0C 半区 lag-2 环 Wait<FIX_M({4,0}[half])>（v16，单 K 在唯一
 *     步前、多 K 在 tile 第 2 步前，首 tile 跳过——fixpipe(T-1) 与 ConvFix(T) 重叠）；
 *   - CopyOut 前：Set+Wait<M_FIX(3)>（尾块 ConvFix 写完 L0C 半区）；
 *   - CopyOut 后：Set<FIX_M({4,0}[half])>（挂 FIX 管队列，读完半区触发）；
 *   - 出口：消费环上悬垂 Set（也保证最终 CopyOut 完成后才允许内核结束）。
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
    // A1 + B1(双缓冲，v19 切片预取) + bias ≤ 512KB（L1 减去 CO1 256KB）。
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
        // B1 双缓冲：预算按 2 份切片计
        uint64_t total = static_cast<uint64_t>(a1Bytes) + 2 * sliceBytes + biasBytes;
        if (total <= L1_SIZE_5162) {
            return k1Blk;
        }
        // 裁剪：B1 双缓冲预算 = L1 - A1 - bias
        uint64_t avail = L1_SIZE_5162 - a1Bytes - biasBytes;
        uint32_t rowBytes = n1Tile * GN0 * GK0 * sizeof(WeightT);
        if (rowBytes == 0 || avail < 2 * rowBytes) {
            return 1;
        }
        uint32_t k1Cap = static_cast<uint32_t>(avail / (2 * rowBytes));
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
        // v31 量化模式判定（从 tiling 读，镜像 legacy IterateBiasScale 的 quantMode0/reluMode0）
        bool vecQuant =
            (static_cast<uint8_t>(tiling.quantMode0) == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT));
        bool vecRelu = (static_cast<uint8_t>(tiling.reluMode0) == static_cast<uint8_t>(ReluMode::VECTOR_RELU));
        TBuf<TPosition::B2> bl0Buf;
        TBuf<TPosition::CO1> l0cBuf;
        TBuf<TPosition::A1> a1Buf;
        TBuf<TPosition::B1> b1Buf;
        TBuf<TPosition::B1> biasL1Buf;
        TBuf<TPosition::C2> btBuf;
        bool l0bSingleSlot = false;
        // L0B 双缓冲（v11）：每半 L1B_SIZE/2，K 步 i 用 slot(i&1)。
        // 单槽模式（v28，host 在 smallkernel 窄门内判定 kTotal 装得进全槽时 kL0=kTotal）：
        // 单步 BL0 装载量 > 半槽时两个 slot 装不下，只用 slot 0——否则 (l1ResPp&1) 跨步
        // 交替会让 slot 1 越界。判据与 host 的半槽收紧边界一致。
        {
            uint32_t n0Align = static_cast<uint32_t>(AlignB(static_cast<uint32_t>(tiling.nL0), GN0));
            uint32_t bl0StepElems = static_cast<uint32_t>(tiling.kL0) * n0Align;
            l0bSingleSlot = bl0StepElems > (L1B_SIZE_5162 / 2 / sizeof(WeightT));
        }
        uint32_t bl0HalfElems = l0bSingleSlot ? (L1B_SIZE_5162 / sizeof(WeightT)) : (L1B_SIZE_5162 / 2 / sizeof(WeightT));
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
        // v31 量化适配（镜像 legacy IterateBiasScale + InitBuffer L600-640）：scale / relu
        // weight 先全载到 L1（B1 位置，与 bias 同一装载链），每 tile 再从 L1 搬到 PPB
        // （C2PIPE2GM）。PPB 的读者是 fixpipe（滞后 cube ~2 tile），用双缓冲按 tile 奇偶切换，
        // 复用约束由 L0C 环的 W<FIX_M> 覆盖（PPB 和 L0C 半区在同一次 fixpipe 里被读）。
        TBuf<TPosition::B1> scaleL1Buf;
        TBuf<TPosition::B1> reluL1Buf;
        TBuf<TPosition::C2PIPE2GM> scaleFbBuf;
        TBuf<TPosition::C2PIPE2GM> reluFbBuf;
        LocalTensor<uint64_t> scaleL1;
        LocalTensor<float> reluL1;
        LocalTensor<uint64_t> scaleFb;
        LocalTensor<float> reluFb;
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
        LocalTensor<WeightT> wholeBl0 = bl0Buf.Get<WeightT>();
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
        // B1 双缓冲（v19）：KBlk k 用 bl1[(k&1)*slice]，k+1 的切片在 k 中途预取到另一半，
        // KBlk 边界不再等切片装载（conv81 实测 cube 空闲 96K，主要来自 128 个边界的
        // ~600 cycle 切片重装）。预算已在 K1BlkCap 按 2 份计入。
        pipe.InitBuffer(b1Buf, bl1ElemPerSlice * sizeof(WeightT) * 2);
        LocalTensor<WeightT> bl1 = b1Buf.Get<WeightT>();

        // 尾块 pre-quant 标度：非量化用例 1.0 走 identity 链路（镜像 legacy
        // ConvPreProcess 的 SetFixpipePreQuantFlag(deqScalar0) 默认路径）。
        // v31：向量量化时 DEQF16_Vector 从 PPB 读 per-channel scale，与标量寄存器
        // 互斥，不再设 DEQ_SCALAR_ONE（legacy 向量路径亦不设）。
        if (!vecQuant) {
            SetFixpipePreQuantFlag(DEQ_SCALAR_ONE);
        }

        // 同步原语（v16）：M_MTE1 / BL0_DONE / M_FIX / L1_LOAD_DONE / BL1_SLICE 仍为
        // 相邻对（Set 与消费它的 Wait 标量序相邻，管线空时即时通过，无入口 arm）；
        // L0C 半区环为跨迭代（Set 在 CopyOut 后、Wait 在后续 tile 的 ConvFix 前，
        // 首 tile 跳过代替 arm——镜像 legacy l1ResPingPongFlag>1）。

        uint32_t l1ResPp = 0; // L0C 半区乒乓计数（每 ConvFix +1）
        uint32_t btPp = 0;    // BT 半区乒乓计数（每 tile +1）
        // L0C 半区环悬垂 Set 计数（v16）：CopyOut 后 Set 时 +1、ConvFix 前 Wait 消费时 -1，
        // 出口据此 drain（每个 id 至多悬垂 1 个）。WP 的环 id 用 {4, 0}——6/7 被 BL1
        // 切片事件占用（full_load 用 {4, 6}）
        uint32_t ringPend[2] = {0, 0};
        constexpr event_t WP_L0C_RING0 = static_cast<event_t>(4);
        constexpr event_t WP_L0C_RING1 = static_cast<event_t>(0);
        // L0B slot lag-2 环（v30，逐字复刻 legacy ReduceKOpenL0BPingPongFor5162 的 K 步序列）：
        //   K 步 N，p = N&1：
        //     MTE1: W<FREE(p)> → BL0(slot p) → S<DONE>(p)
        //     M:    W<DONE>(p)> → ConvFix → S<FREE>(p)
        // 三事件同 id——M 管要发 S<FREE>(p)@N 必须先过 W<DONE>(p)@N，而过它要求 MTE1
        // 已发 S<DONE>(p)@N，这要求 MTE1 已过 W<FREE>(p)@N（即上一个同 id Set 已消费）。
        // 这是 legacy 不 double-set 的结构性约束；v20 把 DONE 拆到独立 id 后丢掉了它。
        // 冷启动：legacy 靠 IterateBiasScale 末尾 S<MTE1_M>(l1ResPingPongFlag&1) 的相邻对
        // 顺带引导了首个 W<FREE>（flag 按 id 共享不区分方向）；此处改用账本 l0bPend[p]>0
        // 显式跳过无 Set 可消费的 Wait，语义等价且不依赖偶然的 id 重合。
        // BL0(N) 只等 ConvFix(N-2)（同 slot），在上一步执行期间预取，cube 在 K 步间不空等
        // （conv81：sk 相邻 ConvFix 间 255 段 15855 tick 空闲，legacy 为 0）。
        //
        // id 分配的硬约束（devkit kernel_tpipe_impl.h L123-143，5162 分支）：TPipe 构造时
        // 对 M→MTE1 方向的 id 0/1/2 各发一个 SetFlag（给 matmul 宏预留），析构时再 Wait 并
        // Release。因此 kernel 期间这三个 id 的 M→MTE1 方向归框架所有——黄区流水图确认：
        // 环放 id 1 或 id 2 时，kernel 入口的 bootstrap Set 从未被消费，之后每个 S<FREE> 都
        // 叠在它上面（v18/v20/v22/v30 历次 double-set 的共同根因）。legacy 的 L0B 环用
        // kIter&1 = {0,1}，其 W<FREE> 首步无条件执行，恰好把这个 bootstrap 消费掉。
        // 其他方向（FIX_M / MTE1_M / MTE2_MTE1 / MTE1_MTE2）在 id 0/1/2 上不受影响。
        // flag 按 id 寻址不区分方向，但不同方向的 Set/Wait 只要时序上不互相误消费即可共存。
        uint32_t l0bPend[2] = {0, 0};
        // L0B 环用 {5,6}：两者 M→MTE1 方向均空闲（5 原为 L1_LOAD_DONE 的 MTE2→MTE1；
        // 6 为 BL1_SLICE_FREE 的 MTE1→MTE2，方向不同不冲突）。
        constexpr event_t WP_L0B_RING0 = static_cast<event_t>(5);
        constexpr event_t WP_L0B_RING1 = static_cast<event_t>(6);
        // WP id 预算：{5,6}=L0B 环（M→MTE1）、3=M_FIX、{0,4}=L0C 环（FIX→M）、
        // {6,7}=BL1 切片（MTE1→MTE2 / MTE2→MTE1）、5=L1_LOAD_DONE（MTE2→MTE1）、
        // {0,1,2} 的 M→MTE1 方向留给 TPipe。
        constexpr event_t EVT5162_L1_LOAD_DONE_V2 = static_cast<event_t>(5);
        // 跨 tile 切片预取状态（v25/v26）：tile T 最后一个 KBlk 中途预取 tile T+1 的 k=0
        // 切片，下个 tile 的 k=0 不再同步装载（MTE1 在 tile 头等 flag7 avg ~1019 tick，
        // conv84 64 tile ≈ 65K / conv93 ≈ 92K 的 MTE2 装载完全未被 cube 掩盖）。
        // B1 半区按 (b1Pp + kBlk) & 1 分配，b1Pp 每 tile 推进 kBlkCnt：下个 tile 的 k=0
        // 半区恒与本 tile 末块不同，预取目标就是它，kBlkCnt 任意（v25 只支持偶数 kBlkCnt）。
        // chunk 边界不预取（ChunkNext 不可预判），下个 tile 同步装载到同一公式算出的半区。
        bool prefetchNextTile = false;
        uint32_t b1Pp = 0;
        // id 预算（8 个）：2=DONE、3=M_MTE1 相邻对 + M_FIX、{0,4}=L0C 环、
        // 5=L1_LOAD_DONE、{6,7}=BL1 切片；1 空闲。
        // （v20-v22 的 L0B lag-2 环已回退到 lag-1 相邻对：M 管的 Set 无条件发，其安全性
        // 依赖 MTE1 在 M 管下一次同 parity Set 之前执行上一轮 Wait；MTE1 被切片装载
        // 等卡住时（conv84 冷启动 flag7 卡 28974 tick）前提被打破，id 1/5 double-set。
        // 且流水图显示同时在飞 ConvFix 已达 5 条，BL0 不是瓶颈。）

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
            // v31 量化：scale / relu weight GM -> L1，与 bias 同一装载链、同一屏障
            // （镜像 legacy IterateBiasScale L500-516 的 LoadChannelWiseL1，5162 单核下
            // 全载 co 个通道）
            if (vecQuant && blockCtx.actualCo > 0) {
                LoadChannelWiseL1FullLoad<uint64_t>(scaleL1, scale0Gm[0], blockCtx.actualCo);
            }
            if (vecRelu && blockCtx.actualCo > 0) {
                LoadChannelWiseL1FullLoad<float>(reluL1, reluWeight0Gm[0], blockCtx.actualCo);
            }

            // B=1 硬门限（GetSmallKernelValFor5162 强制 singleCoreBatch==1）：batchIdx 恒为 0，
            // 无需 A1 复用屏障（跨 batch/组的 A1 覆写保护由 CopyOut 前的
            // Wait<M_FIX(3)>（M 管排空）覆盖；若放开 batch 需补 M 管排空时序审查）
            for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
                setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, fmapGm);
                scheme_.LoadFmapWindow(tiling, fmapGm, al1, blockWindow.curHi, blockWindow.hiStart, blockWindow.curWi,
                                       blockWindow.wiStart, 0, curGroupCin);
                // 装载门控（v30 修正，恢复 flag）：Set 挂 MTE2 管队列（bias 组头 + A1 全部
                // 拷贝之后），Wait 挂 MTE1 管驻留——tile 头的 BT 拷贝、BL0 物理排在 Wait 后。
                // PipeBarrier<PIPE_MTE2> 不能替代：v23/v30 两次头部数据错（bias 未落 L1 即被
                // BT 拷贝读走），v29 "精度对"实为 K 步头 M_MTE1(3) 相邻对兜底所致。
                // id 复用 6 的理由见变量区注释。
                SetFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE_V2);
                WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE_V2);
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
                            // tile 入口（v16）：原 lag-1 FIX_M 相邻对已删除——它强制
                            // ConvFix(T) 等上一个 CopyOut 完全结束，破坏 L0C 双半区乒乓
                            // （full_load conv10 实测 9w cycle 全为 cube 空闲）。半区保护
                            // 改为 K 步内 ConvFix 前的 lag-2 半区环（见下）。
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
                            // bias L1 -> BT（v8 双缓冲 pingpong）：本 tile 拷贝写
                            // BT[btPp&1]、conv 读同一半区——相邻 tile 半区交错，
                            // tile N+1 的拷贝与 tile N conv 的 cube 异步 BT 读无
                            // 冲突；BT_REUSE 门控删除。就绪性由 K 步
                            // Wait<BL0_DONE(1)> 链覆盖（拷贝与 BL0 同在 MTE1 队列）。
                            LocalTensor<L0cT> biasBT = wholeBT[(btPp & 1) * btHalfElems];
                            if (tiling.hasBias) {
                                loadBiasToBt_(biasBT, biasL1, nOff, curN);
                            }
                            // v31：scale / relu L1 -> PPB，与 BT 同在 MTE1 队列、同由 W<DONE> 链覆盖就绪。
                            // PPB 双缓冲按 btPp 奇偶，fixpipe(T) 读 PPB[T&1] 时 T+1 写另一块。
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
                            // PPB 就绪门（v31）：Set 挂 MTE1 队列（PPB 拷贝之后触发），Wait 挂 FIX
                            // 队列（CopyOut 之前驻留）——fixpipe 读 PPB 前拷贝必须已完成。BT 靠
                            // W<DONE> 链就绪是因为 cube 读前要过 DONE；fixpipe 不走那条链，需
                            // 单独的 MTE1→FIX 门。id 4 与 L0C 环 RING0 共用：L0C 环是 FIX→M
                            // 方向，本门是 MTE1→FIX 方向，两方向各自 S/W 紧邻交替，时序上不互消费。
                            if (vecQuant || vecRelu) {
                                SetFlag<HardEvent::MTE1_FIX>(WP_L0C_RING0);
                            }
                            btPp++;

                            // tile 内 K 步序号（跨 KBlk 连续计数，环门控用）
                            uint32_t kStepInTile = 0;
                            // K-block 循环：权重切片流过 B1
                            for (uint32_t kBlk = 0; kBlk < kBlkCnt; kBlk++) {
                                uint32_t kBlkOff = kBlk * kBL1Eff;
                                uint32_t curKBlk = kTotalCur - kBlkOff;
                                if (curKBlk > kBL1Eff) {
                                    curKBlk = kBL1Eff;
                                }
                                bool isLastKBlk = (kBlk == kBlkCnt - 1);
                                // 本 KBlk 用的 B1 半区（双缓冲按 KBlk 奇偶交错）
                                LocalTensor<WeightT> bl1Half = bl1[((b1Pp + kBlk) & 1) * bl1ElemPerSlice];
                                // 下一个 KBlk 的 B1 半区（KBlk 内预取目标）
                                LocalTensor<WeightT> bl1Next = bl1[((b1Pp + kBlk + 1) & 1) * bl1ElemPerSlice];

                                if (kBlk == 0 && prefetchNextTile) {
                                    // 首 KBlk，切片已由上个 tile 末 KBlk 预取到 bl1Half（即
                                    // (b1Pp+0)&1 半区），只需等就绪
                                    WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_SLICE_READY);
                                    prefetchNextTile = false;
                                } else if (kBlk == 0) {
                                    // 首 KBlk：同步装载（无预取可用）。
                                    // B1 覆写保护（v7 相邻对）：Set 挂 MTE1 管队列（上个 tile
                                    // 最后一个 KBlk 的 BL0 全部读完 B1 后触发；MTE1 顺序队列保证
                                    // 此时两半区均已读完），Wait MTE2 管驻留——首个 tile 管空即时通过
                                    SetFlag<HardEvent::MTE1_MTE2>(EVT5162_BL1_SLICE_FREE);
                                    WaitFlag<HardEvent::MTE1_MTE2>(EVT5162_BL1_SLICE_FREE);
                                    loadWeightBlock_(blockCtx, tiling, filterGm, bl1Half, kBlkOff, curKBlk, nOff,
                                                     n1TileCur, n1Total);
                                    // 切片装载门控（v7 相邻对）：Set 挂 MTE2 管队列（切片
                                    // 拷贝之后触发），Wait MTE1 管驻留——后续 BL0 物理排在
                                    // Wait 后，切片没落 B1 读不到
                                    SetFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_SLICE_READY);
                                    WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_SLICE_READY);
                                } else {
                                    // 非首 KBlk：切片已在上个 KBlk 中途预取，只需等它就绪。
                                    // 消费上个 KBlk 预取点发的 Set<READY>（挂 MTE2，装载完成触发）
                                    WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_SLICE_READY);
                                }

                                // K-run：BL0 装载（B1 -> B2）+ ConvFix
                                uint32_t kL0Chunk = static_cast<uint32_t>(tiling.kL0);
                                uint32_t kl0Iters = static_cast<uint32_t>(CeilDiv(curKBlk, kL0Chunk));
                                // 单 K 判据提前到循环外（L0B 门控按它选路径，见下）。
                                // singleK 时 lag-2 环的 Set/Wait 跨 tile 配对，Set 永远领先 Wait
                                // 一个 tile——M 管领先 MTE1 时 Set 抢在 MTE1 执行 Wait 之前落到
                                // 同一 flag（conv84 黄区：32 个偶数 tile 的 id1 全部 double-set，
                                // W<FREE> 在第二次 Set 之后才 dispatch）。单 K 退回 v14 相邻对。
                                bool singleK = (kBlkCnt == 1) && (kl0Iters == 1);
                                for (uint32_t kl0 = 0; kl0 < kl0Iters; kl0++) {
                                    uint32_t kOffInner = kl0 * kL0Chunk;
                                    uint32_t curKInner = kL0Chunk;
                                    uint32_t curKAL0 = kL0Chunk;
                                    if (kl0 == kl0Iters - 1) {
                                        curKAL0 = curKBlk - kOffInner;
                                        curKInner = static_cast<uint32_t>(AlignB(curKAL0, GK0));
                                    }
                                    bool isLastStep = isLastKBlk && (kl0 == kl0Iters - 1);

                                    // 切片预取（v19）：BL0 发到一半时提前装下一个 KBlk 的切片到
                                    // B1 另一半，装载藏在剩余 kl0Iters/2 条 ConvFix 里（conv81
                                    // kl0Iters=8，预取点后还有 4 条 ≈ 1100 cycle > 切片 ~600 cycle）。
                                    // FREE 相邻对：Set 挂 MTE1（此时 MTE1 已发完 k-1 的全部 BL0，
                                    // 目标半区 bl1Next 即 k-1 所用的半区，已读完）；READY 的 Set
                                    // 挂 MTE2（装载完成触发），由下个 KBlk 开头的 Wait 消费——
                                    // id 7 上 S(预取)→W(下块头)→S(下块预取)→… 严格交替。
                                    if (kl0 == kl0Iters / 2 && !isLastKBlk) {
                                        uint32_t nextKBlkOff = (kBlk + 1) * kBL1Eff;
                                        uint32_t nextKBlk = kTotalCur - nextKBlkOff;
                                        if (nextKBlk > kBL1Eff) {
                                            nextKBlk = kBL1Eff;
                                        }
                                        SetFlag<HardEvent::MTE1_MTE2>(EVT5162_BL1_SLICE_FREE);
                                        WaitFlag<HardEvent::MTE1_MTE2>(EVT5162_BL1_SLICE_FREE);
                                        loadWeightBlock_(blockCtx, tiling, filterGm, bl1Next, nextKBlkOff, nextKBlk,
                                                         nOff, n1TileCur, n1Total);
                                        SetFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_SLICE_READY);
                                    }

                                    // 跨 tile 切片预取（v25/v26）：最后一个 KBlk 的中途，把下个 tile 的
                                    // k=0 切片装到它将读取的半区。下个 tile 的 k=0 半区 =
                                    // ((b1Pp^1) + 0) & 1，恒与本 tile 末块 (b1Pp + kBlkCnt-1) & 1 不同
                                    // （末块是本 tile 唯一或最后一个使用者，其余半区的 BL0 早已发完）。
                                    // 该半区在本 tile 内的所有 BL0 均已由 MTE1 顺序队列处理完，
                                    // 预取的 S<FREE(6)> 排在其后，触发时半区空闲。
                                    // chunk 边界不预取（下个 tile 的存在性不可预判），下个 tile 同步
                                    // 装载到同一公式算出的半区。
                                    if (kl0 == kl0Iters / 2 && isLastKBlk) {
                                        uint32_t nextNOff = 0;
                                        uint32_t nextCurN = 0;
                                        bool hasNextTile = false;
                                        if (nTileOff + nTileStep < curNBlk) {
                                            // 同 nBlk 内的下一个 tile
                                            nextNOff = nOff + nTileStep;
                                            nextCurN = curNBlk - (nTileOff + nTileStep);
                                            if (nextCurN > nTileStep) {
                                                nextCurN = nTileStep;
                                            }
                                            hasNextTile = true;
                                        } else if (nBlkIdx + 1 < nBlkCnt) {
                                            // 下一个 nBlk 的首个 tile
                                            uint32_t nextNBlkStart = (nBlkIdx + 1) * nBlk;
                                            nextNOff = nextNBlkStart;
                                            nextCurN = blockCtx.actualCo - nextNBlkStart;
                                            if (nextCurN > nTileStep) {
                                                nextCurN = nTileStep;
                                            }
                                            hasNextTile = nextCurN > 0;
                                        }
                                        if (hasNextTile) {
                                            uint32_t nextN1Tile = static_cast<uint32_t>(AlignB(nextCurN, GN0)) / GN0;
                                            uint32_t nextKBlk0 = kTotalCur > kBL1Eff ? kBL1Eff : kTotalCur;
                                            SetFlag<HardEvent::MTE1_MTE2>(EVT5162_BL1_SLICE_FREE);
                                            WaitFlag<HardEvent::MTE1_MTE2>(EVT5162_BL1_SLICE_FREE);
                                            // 目标 = 下个 tile 的 k=0 半区 = 本 tile 末块未用的半区：
                                            // (b1Pp + kBlkCnt) & 1。末块用 (b1Pp + kBlkCnt - 1) & 1，
                                            // 恒与本式不同——预取不会覆盖末块后半段 BL0 仍要读的数据
                                            // （v26 首版用 (b1Pp^1)&1，kBlkCnt 偶数时与末块同半区，
                                            // kl0Iters/2 处末块只发了一半 BL0，conv81 头部数据错）。
                                            LocalTensor<WeightT> bl1NextTile =
                                                bl1[((b1Pp + kBlkCnt) & 1) * bl1ElemPerSlice];
                                            loadWeightBlock_(blockCtx, tiling, filterGm, bl1NextTile, 0, nextKBlk0,
                                                             nextNOff, nextN1Tile, n1Total);
                                            SetFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_SLICE_READY);
                                            prefetchNextTile = true;
                                        }
                                    }

                                    // L0B 门控（v30，legacy 三事件同 id 结构）：W<FREE(p)> 挂 MTE1
                                    // 队列，消费上一步 ConvFix 后的 S<FREE>(p)（cube 读完 slot 才触发）。
                                    // 账本 l0bPend[p]>0 表示该 id 有未消费的 Set，首步无 Set 自然跳过。
                                    // 原 K 步头的 M_MTE1(3) 相邻对删除：其作用被本 Wait 替代；id 3
                                    // 只剩 tile 尾 M_FIX 对，不再依赖相邻对维持交替。
                                    // id 选择（v30 修正）：legacy 的 bl0PingPongFlag = kIter & 1，单 K 时
                                    // kIter 恒 0——所有步共用一个 id，FREE 与 DONE 在其上紧邻交替，配对
                                    // 为 lag-1（tile T 的 W<FREE> 消费 tile T-1 的 S<FREE>）。首版单 K
                                    // 按 l1ResPp 奇偶在 {1,5} 交替，S<FREE> 要隔一个 tile 才被消费，M 管
                                    // 的 W<DONE> 抢先消费了它（conv84 仅 52% 正确：偶数 tile 的 ConvFix
                                    // 读到未更新的 L0B）。多 K 时 kIter 在 tile 内交替，保持双 id 环。
                                    event_t l0bId = singleK ? WP_L0B_RING0 : ((l1ResPp & 1) ? WP_L0B_RING1 : WP_L0B_RING0);
                                    uint32_t l0bSlot = singleK ? 0 : (l1ResPp & 1);
                                    if (l0bPend[l0bSlot] > 0) {
                                        WaitFlag<HardEvent::M_MTE1>(l0bId);
                                        l0bPend[l0bSlot]--;
                                    }
                                    LocalTensor<WeightT> bl0 = wholeBl0[(l0bSingleSlot ? 0 : (l1ResPp & 1)) * bl0HalfElems];
                                    loadBl0Block_(bl0, bl1Half, kOffInner, curKInner, n1TileCur);
                                    // BL0 装载完成，ConvFix 可执行——DONE 与 FREE 同 id（legacy 结构）。
                                    // S<DONE>(p)> 挂 MTE1（BL0 后）。W<DONE>(p)> 挪到 L0C 环 Wait 之后
                                    // （见下）：M 管先等 fixpipe 读完 L0C 半区（滞后 cube ~2 tile），
                                    // 再等 DONE——保证 MTE1 有足够时间先消费上一个同 id 的 S<FREE>，
                                    // 否则 W<DONE> 会抢先消费 S<FREE>（v30 首版 conv84 精度错的原因：
                                    // 单 K 时 W<DONE>@tile T+2 排在 MTE1 的 W<FREE>@T+2 之前执行）。
                                    // legacy 的 W<FIX_M> 同样排在 W<MTE1_M> 之前。
                                    SetFlag<HardEvent::MTE1_M>(l0bId);

                                    initConvFix_.SetL0CStridePara(curHo, curWo, isLastStep);

                                    bool firstK = (kBlk == 0) && (kl0 == 0);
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
                                        compute_.SetTailPostProc(convFixParams, vecQuant,
                                                                 static_cast<uint8_t>(tiling.reluMode0));
                                    }

                                    // L0C 半区 lag-2 环（v16，镜像 legacy MMadTools::Mad 的
                                    // l1ResPingPongFlag 门）：本步写 half(l1ResPp&1)，只需等
                                    // "读同一半区"的历史 CopyOut 完成而非紧邻上一步——
                                    // ConvFix(T) 与 fixpipe(T-1)（读另一半）重叠执行。
                                    // 门控位置：单 K 在唯一步前，多 K 在 tile 第 2 步前（它写
                                    // 的正是上 tile CopyOut 读的半区；首步写另一半可重叠，
                                    // 其余步骤经标量顺序传递覆盖——镜像 legacy L230-233）。
                                    // 是否真的 Wait 直接查账本 ringPend[half]>0（该半区有
                                    // 未消费的 CopyOut Set）——单 K 是 lag-2 要跳前两个 tile、
                                    // 多 K 是 lag-1 只跳首 tile，显式 tileIdx 阈值易错（首版
                                    // 写 tileIdx>0 致 conv84 tile1 等待未 Set 的 flag），账本
                                    // 判据两者统一且不会下溢。
                                    bool l0cGateStep = singleK ? (kStepInTile == 0) : (kStepInTile == 1);
                                    if (l0cGateStep && ringPend[l1ResPp & 1] > 0) {
                                        WaitFlag<HardEvent::FIX_M>((l1ResPp & 1) ? WP_L0C_RING1 : WP_L0C_RING0);
                                        ringPend[l1ResPp & 1]--;
                                    }
                                    // W<DONE(p)> 在 L0C 环 Wait 之后（v30 修正，见 S<DONE> 处注释）
                                    WaitFlag<HardEvent::MTE1_M>(l0bId);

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
                                    kStepInTile++;
                                    // L0B slot 释放（v30）：S<FREE(p)> 挂 M 管队列（本步 ConvFix
                                    // 之后，cube 读完 slot 才触发），供后续 BL0 消费。
                                    SetFlag<HardEvent::M_MTE1>(l0bId);
                                    l0bPend[l0bSlot]++;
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
                            // PPB 就绪门（v31）：等本 tile 的 scale/relu PPB 拷贝完成（见 tile 头）
                            if (vecQuant || vecRelu) {
                                WaitFlag<HardEvent::MTE1_FIX>(WP_L0C_RING0);
                            }
                            // CopyOut
                            uint32_t resHalf = (l1ResPp & 1) ^ 1;
                            copyOut_.template DoCopyOut<OutputT, L0cT>(
                                blockCtx, tiling, y, wholeL1Res, resHalf, L1C_HALF_ELEMS, chunk.outOff, chunk.fpMSize,
                                chunk.curMAlign, curN, chunk.fpDnNum, chunk.fpDstDnStride, nOff,
                                groupPlan.groupCoutOff);
                            // L0C 半区环 Set（v16）：挂 FIX 管队列（fixpipe 之后），
                            // CopyOut 读完半区才触发，供后续写同半区的 ConvFix 消费
                            // （镜像 legacy CopyOutToolsHWMode 尾部的 SetFlag<FIX_M>）
                            SetFlag<HardEvent::FIX_M>((resHalf & 1) ? WP_L0C_RING1 : WP_L0C_RING0);
                            ringPend[resHalf & 1]++;
                            // B1 半区基准每 tile 推进 kBlkCnt（下个 tile 的 k=0 半区 = 本 tile
                            // 末块未用的半区，跨 tile 预取目标与之同步）
                            b1Pp = (b1Pp + kBlkCnt) & 1;
                        }
                    }
                }
            }
        }

        // 出口（v16）：消费 L0C 半区环上的悬垂 Set（每个 id 至多 1 个）——
        // 同时保证最后一个 CopyOut 完成后才允许内核结束
        if (ringPend[0] > 0) {
            WaitFlag<HardEvent::FIX_M>(WP_L0C_RING0);
        }
        if (ringPend[1] > 0) {
            WaitFlag<HardEvent::FIX_M>(WP_L0C_RING1);
        }
        // L0B 环出口 drain（v30）：最后两步的 S<FREE> 无 BL0 消费，按账本 drain
        // （同时保证最后两步 ConvFix 完成后才允许内核结束）
        if (l0bPend[0] > 0) {
            WaitFlag<HardEvent::M_MTE1>(WP_L0B_RING0);
        }
        if (l0bPend[1] > 0) {
            WaitFlag<HardEvent::M_MTE1>(WP_L0B_RING1);
        }
    }
};

} // namespace small_conv_5162

#endif // WEIGHT_PARTLOAD_PROCESSOR_5162_H
