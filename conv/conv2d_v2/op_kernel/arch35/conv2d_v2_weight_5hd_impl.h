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
 * \file conv2d_v2_weight_5hd_impl.h
 * \brief Weight 5HD 数据通路（9201/9202，mix_1_1，VEC_NUM=1）：
 *        [AIV] 全量 NCHW weight --MTE2--> UB(ndTensor, [cin][alignedHW] 行 32B 补齐)
 *              --TransDataTo5HD--> UB(nzTensor, [c1][alignedHW][k0] tile) --MTE3--> GM workspace 5HD 区域；
 *              全部 aivNum = blockDim 个 AIV 按 cout 轴 ceil 均分，每轮真实转换一个 kBL1 chunk。
 *        [AIC] 仅在该 chunk 的首次 BL1 装载时与 AIV 同步（Wait 就绪 / Set 回执），Nd2Nz 从 GM 5HD 区域
 *              搬运本 block 的 n 窗口到 L1 BL1；重访装载（L0 tile 间 / nBL1·mAL1·batch 重访后同 chunk）
 *              不同步——5HD 区域每个 chunk 只被 AIV 写一次且各 chunk 区域互不相交，重访时数据必然已落盘。
 *
 * 同步协议（按 chunk 同步，md 的双 eventId 双向方案）：
 *   通道 id = WEIGHT_5HD_SYNC_ID_BASE + (chunkIdx & 1)，双向复用，单通道操作严格交替：
 *     vecSet(ready) -> cubeWait(ready) -> cubeSet(receipt) -> vecWait(receipt) -> vecSet(ready) ...
 *   AIV 主循环轮数 = KB（chunk 总数）；c >= 2 的轮先 Wait 回执（信用量 2，防同 id 二次 Set 丢通知）；
 *   KB <= 2 时全程无回执。每次真实转换后做全 AIV mode-0 barrier，再通知配对 AIC。
 *
 * 布局契约：
 *   GM 5HD：addr(n, c1, r, c0) = ((n*C1total + c1)*HW + r)*k0 + c0，C1total = CeilDiv(cin, k0)；
 *   L1 BL1：addr(n, c, r, c0) = ((c/k0)*HW + r)*nBL1 + n 号 32B 块内偏移 c0（[k1=(c1,r)][cout][c0]）；
 *   UB nd： [cin 行][alignedHW]，行宽 = AlignB(HW, k0)（MTE2 Normal 模式逐块 32B 补齐）；
 *   UB nz： [c1 tile][alignedHW*k0] 连续，tile = [alignedHW][k0]，pad 行不参与 MTE3 写出。
 */

#ifndef CONV2D_V2_WEIGHT_5HD_IMPL_H
#define CONV2D_V2_WEIGHT_5HD_IMPL_H

#include "conv2d_v2_config.h"
#include "conv2d_v2_util.h"
#include "conv2d_v2_instr.h"

namespace Conv2dFunc {
using namespace AscendC;
using namespace conv;

// CV 同步（mode 2）通道基址：避开本地事件池 0-7 与框架保留段 11-14；按 chunkIdx 奇偶双向复用两个 id
constexpr uint16_t WEIGHT_5HD_SYNC_ID_BASE = 9;
// 全 AIV barrier（mode 0 全核同步）固定 id，仅 AIV 侧使用
constexpr uint16_t WEIGHT_5HD_BARRIER_ID = 8;
// TransDataTo5HD 地址列表固定长度（与 dtype 无关）
constexpr uint64_t WEIGHT_5HD_ADDR_LIST_SIZE = 16;
// TransDataTo5HD repeat 间步距（DataBlock 单位）：目的 tile 256 元素 = 16 DB
constexpr uint16_t WEIGHT_5HD_DST_REP_STRIDE = 16;

template <class Intf>
class Weight5HDProcessTools {
public:
    __aicore__ inline Weight5HDProcessTools() {}

    // ---------------- [AIC] Init 阶段 ----------------
    // 计算 chunk 总数 KB（vec 主循环轮数 = 首访回执门控 c + 2 < KB），供 BL1SyncLoad 使用
    __aicore__ inline void Weight5HDAicInit(Intf* self) { kb_ = Weight5HDCalcKB(self); }

    // ---------------- [AIV] Init 阶段（仅 Init 调用一次，SetSingleOutputShape 不重入） ----------------
    __aicore__ inline void Weight5HDVecInit(Intf* self)
    {
        const Conv2DTilingData* td = self->ctx.convTilingData;
        kb_ = Weight5HDCalcKB(self);
        hw_ = td->kernelHxkernelW;
        alignedHW_ = AlignB(hw_, Intf::k0);
        segTileNum_ = CeilDiv(static_cast<uint64_t>(td->bUbKStep), Intf::k0);
        ndSlotSize_ = static_cast<uint64_t>(td->bUbKStep) * alignedHW_; // 单 cout 单 cin 段（元素）
        nzTileElems_ = alignedHW_ * Intf::k0;                           // 单 c1 tile（元素）
        nzSlotSize_ = segTileNum_ * nzTileElems_ + (IsFp32Weight() ? nzTileElems_ : 0); // +1 scratch 供 fp32 拆分

        // N 方向分摊：launch 内全部 AIV（9201/9202 的 VEC_NUM=1，aivNum = blockDim）按 cout ceil 均分
        aivIdx_ = static_cast<uint64_t>(GetBlockIdx());
        aivNum_ = static_cast<uint64_t>(td->batchDim) * td->hoDim * td->nDim * td->groupDim * VEC_NUM;
        const uint64_t coutTotal = td->orgCo;
        singleN_ = CeilDiv(coutTotal, aivNum_);
        nBegin_ = aivIdx_ * singleN_;
        nOwn_ = (nBegin_ >= coutTotal) ? 0 : (singleN_ < (coutTotal - nBegin_) ? singleN_ : (coutTotal - nBegin_));

        // nd 整批驻留：bUbNStep 个 cout 槽位（tiling 保证 bUbNStep*bUbKStep*alignedHW*size <= ubSize/2）
        // nz 双槽 ping-pong：V 转置下一 cout 与 MTE3 写出当前 cout 重叠
        self->ctx.pipe.InitBuffer(self->ctx.ndUbBuf, static_cast<uint32_t>(static_cast<uint64_t>(td->bUbNStep) *
                                                                           ndSlotSize_ * Intf::sizeOfWeight));
        self->ctx.pipe.InitBuffer(self->ctx.nzUbBuf, static_cast<uint32_t>(2U * nzSlotSize_ * Intf::sizeOfWeight));

        // 事件：批级（nd 复用）各 1 + 槽级（nz 复用）各 2
        evV2M_ = self->ctx.pipe.FetchEventID(HardEvent::V_MTE2);
        evM2V_ = self->ctx.pipe.FetchEventID(HardEvent::MTE2_V);
        evV2M3_[0] = self->ctx.pipe.FetchEventID(HardEvent::V_MTE3);
        evV2M3_[1] = self->ctx.pipe.FetchEventID(HardEvent::V_MTE3);
        evM3V_[0] = self->ctx.pipe.FetchEventID(HardEvent::MTE3_V);
        evM3V_[1] = self->ctx.pipe.FetchEventID(HardEvent::MTE3_V);
        // 预置“槽空闲”状态，避免首轮 Wait 死等
        SetFlag<HardEvent::V_MTE2>(evV2M_);
        SetFlag<HardEvent::MTE3_V>(evM3V_[0]);
        SetFlag<HardEvent::MTE3_V>(evM3V_[1]);
    }

    // ---------------- [AIV] 主循环：轮数 = KB，每轮真实转换一个 chunk ----------------
    // 空闲核（nOwn_ == 0，ceil 均分的尾部）不走数据通路，但必须参与 mode-0 barrier 与 mode-2 通知
    // （全核同步语义）。c >= 2 的轮先等 AIC 第 c-2 次首访装载的回执（同 id 双向，信用量 2）。
    __aicore__ inline bool Weight5HDVecImpl(Intf* self)
    {
        for (uint64_t c = 0; c < kb_; c++) {
            if (c >= 2U) {
                CrossCoreWaitFlag<WEIGHT_5HD_SYNC_MODE, PIPE_MTE2>(WEIGHT_5HD_SYNC_ID_BASE + (c & 1));
            }
            if (nOwn_ > 0U) {
                Weight5HDConvertChunk(self, c);
            }
            // 全 AIV barrier：本 chunk 全部 MTE3 写出落盘后才通知 cube（到达/放行均挂 PIPE_MTE3）
            CrossCoreSetFlag<0, PIPE_MTE3>(WEIGHT_5HD_BARRIER_ID);
            CrossCoreWaitFlag<0, PIPE_MTE3>(WEIGHT_5HD_BARRIER_ID);
            CrossCoreSetFlag<WEIGHT_5HD_SYNC_MODE, PIPE_MTE3>(WEIGHT_5HD_SYNC_ID_BASE + (c & 1));
        }
        return false; // AIV 提前结束，cube 继续计算
    }

    // ---------------- [AIC] BL1 同步装载（LoadBL1BaseModule 的 5HD 分支，TQue 路径） ----------------
    // 首访装载：Wait(AIV ready) -> Nd2Nz GM5HD -> L1 -> Set(回执，仅 kBL1Iter+2 < KB 时)；
    // 重访装载：直接 Nd2Nz，不同步。EnQue 在本函数内完成。
    __aicore__ inline void BL1SyncLoad(Intf* self, uint64_t kBL1Iter, uint64_t nBL1Iter)
    {
        self->ctx.bl1 = self->ctx.queueBL1.template AllocTensor<typename Intf::WeightT>();
        if (IsFirstChunkVisit(self)) {
            CrossCoreWaitFlag<WEIGHT_5HD_SYNC_MODE, PIPE_MTE2>(WEIGHT_5HD_SYNC_ID_BASE + (kBL1Iter & 1));
            self->ctx.loadBL1Ins.LoadBL1From5HD(kBL1Iter, nBL1Iter);
            if (kBL1Iter + 2U < kb_) {
                CrossCoreSetFlag<WEIGHT_5HD_SYNC_MODE, PIPE_MTE2>(WEIGHT_5HD_SYNC_ID_BASE + (kBL1Iter & 1));
            }
        } else {
            self->ctx.loadBL1Ins.LoadBL1From5HD(kBL1Iter, nBL1Iter);
        }
        self->ctx.queueBL1.template EnQue(self->ctx.bl1);
    }

private:
    static constexpr bool IsFp32Weight() { return AscendC::IsSameType<typename Intf::WeightT, float>::value; }

    static constexpr bool IsFp8Weight()
    {
        return AscendC::IsSameType<typename Intf::WeightT, hifloat8_t>::value ||
               AscendC::IsSameType<typename Intf::WeightT, fp8_e4m3fn_t>::value;
    }

    // chunk 总数 KB = CeilDiv(AlignB(singleCoreCi, k0) * hw, kBL1)（groups=1，5HD 场景无 group-opt 改写）
    static __aicore__ inline uint64_t Weight5HDCalcKB(const Intf* self)
    {
        const Conv2DTilingData* td = self->ctx.convTilingData;
        const uint64_t totalK = AlignB(static_cast<uint64_t>(td->singleCoreCi), Intf::k0) * td->kernelHxkernelW;
        return CeilDiv(totalK, static_cast<uint64_t>(td->kBL1));
    }

    // 首访判定：处于骨架第一遍 pass（所有外层迭代器为 0）时，k-loop 内 kBL1Iter 0..KB-1 的装载即各 chunk 首访
    static __aicore__ inline bool IsFirstChunkVisit(const Intf* self)
    {
        if (self->ctx.batchIter != 0U || self->ctx.nBL1Iter != 0U) {
            return false;
        }
        if constexpr (Intf::outputOrder == static_cast<int8_t>(ConvOutputOrder::M_MODE)) {
            return self->ctx.mAL1Iter == 0U && self->ctx.mL0Iter == 0U && self->ctx.nL0Iter == 0U;
        } else {
            return self->ctx.hoAL1Iter == 0U && self->ctx.woAL1Iter == 0U && self->ctx.hoL0Iter == 0U &&
                   self->ctx.woL0Iter == 0U && self->ctx.nL0Iter == 0U;
        }
    }

    /* 单 chunk 转换：本 AIV 的 cout 份额 × chunk 的 cin 范围
     * cin 段（bUbKStep 粒度，尾段 curCin）外层 × N 批（bUbNStep 粒度，尾批 curN）内层
     */
    __aicore__ inline void Weight5HDConvertChunk(Intf* self, uint64_t chunk)
    {
        const Conv2DTilingData* td = self->ctx.convTilingData;
        const uint64_t cinPerChunk = static_cast<uint64_t>(td->kBL1) / hw_;
        const uint64_t c1PerChunk = static_cast<uint64_t>(td->kBL1) / (hw_ * Intf::k0);
        const uint64_t alignCin = AlignB(static_cast<uint64_t>(td->singleCoreCi), Intf::k0);
        const uint64_t chunkCin = cinPerChunk < (alignCin - chunk * cinPerChunk) ? cinPerChunk :
                                                                                   (alignCin - chunk * cinPerChunk);
        if (chunkCin == 0U) {
            return;
        }
        const uint64_t c1Base = chunk * c1PerChunk;
        const uint64_t ciLoops = CeilDiv(chunkCin, static_cast<uint64_t>(td->bUbKStep));
        const uint64_t nLoops = CeilDiv(nOwn_, static_cast<uint64_t>(td->bUbNStep));
        for (uint64_t ci = 0; ci < ciLoops; ci++) {
            const uint64_t curCin = (td->bUbKStep < (chunkCin - ci * td->bUbKStep)) ?
                                        td->bUbKStep :
                                        (chunkCin - ci * td->bUbKStep); // 尾段 cin（盒内 cin 尾块）
            const uint64_t curTiles = CeilDiv(curCin, Intf::k0);
            const uint64_t c1Local = c1Base + ci * (static_cast<uint64_t>(td->bUbKStep) / Intf::k0);
            for (uint64_t nl = 0; nl < nLoops; nl++) {
                const uint64_t curN = (td->bUbNStep < (nOwn_ - nl * td->bUbNStep)) ?
                                          td->bUbNStep :
                                          (nOwn_ - nl * td->bUbNStep); // 尾批 cout（盒内 N 尾块）
                const uint64_t nCur = nBegin_ + nl * td->bUbNStep;
                Weight5HDConvertBatch(self, nCur, curN, c1Local, curTiles, curCin);
            }
        }
    }

    /* 批处理：nd 整批驻留（nCnt 个 cout 槽位）+ nz 双槽流水
     * ① MTE2 批发射：逐 cout 搬入各自槽位（每块 = 一个 cin 通道的 hw 元素，Normal 模式 32B 补齐 → 行宽 alignedHW）
     * ② V + MTE3 逐 cout：TransDataTo5HD 三形态 + 整段 tile 一次写出（nz 双槽使 V/MTE3 重叠）
     */
    __aicore__ inline void Weight5HDConvertBatch(Intf* self, uint64_t nBase, uint64_t nCnt, uint64_t c1Local,
                                                 uint64_t tileCnt, uint64_t cinCnt)
    {
        const Conv2DTilingData* td = self->ctx.convTilingData;
        LocalTensor<typename Intf::WeightT> nd = self->ctx.ndUbBuf.template Get<typename Intf::WeightT>();
        LocalTensor<typename Intf::WeightT> nz = self->ctx.nzUbBuf.template Get<typename Intf::WeightT>();

        // MTE2 批发射
        WaitFlag<HardEvent::V_MTE2>(evV2M_); // 上一批 V 已全部读走 nd，才可整批复写
        for (uint64_t i = 0; i < nCnt; i++) {
            const uint64_t srcBase = (nBase + i) * td->orgCi * hw_ + c1Local * Intf::k0 * hw_;
            DataCopyExtParams copyInParams;
            copyInParams.blockCount = static_cast<uint16_t>(cinCnt); // cin 行数
            copyInParams.blockLen = static_cast<uint32_t>(hw_ * Intf::sizeOfWeight);
            copyInParams.srcStride = 0; // NCHW 内 cin 行连续（字节）
            copyInParams.dstStride = 0; // UB 行紧密 → 行宽 alignedHW（DB）
            DataCopyPadExtParams<typename Intf::WeightT> padParams{false, 0, 0, 0};
            DataCopyPad(nd[i * ndSlotSize_], self->ctx.weight5HDSrcGm[srcBase], copyInParams, padParams);
        }
        SetFlag<HardEvent::MTE2_V>(evM2V_);
        WaitFlag<HardEvent::MTE2_V>(evM2V_); // 批级：整批 MTE2 完成后 V 才启动

        // V + MTE3 逐 cout
        for (uint64_t i = 0; i < nCnt; i++) {
            const uint64_t nzSlot = i & 1U;
            WaitFlag<HardEvent::MTE3_V>(evM3V_[nzSlot]); // nz 槽已被上轮 MTE3 读空
            Weight5HDTransTile(nd[i * ndSlotSize_], nz[nzSlot * nzSlotSize_], tileCnt);
            SetFlag<HardEvent::V_MTE3>(evV2M3_[nzSlot]);
            WaitFlag<HardEvent::V_MTE3>(evV2M3_[nzSlot]);
            const uint64_t dstBase = (nBase + i) * AlignB(static_cast<uint64_t>(td->orgCi), Intf::k0) * hw_ * Intf::k0 +
                                     c1Local * hw_ * Intf::k0;
            DataCopyExtParams copyOutParams;
            copyOutParams.blockCount = static_cast<uint16_t>(tileCnt);
            copyOutParams.blockLen = static_cast<uint32_t>(hw_ * Intf::k0 * Intf::sizeOfWeight);
            copyOutParams.srcStride = (alignedHW_ - hw_) * Intf::k0 * Intf::sizeOfWeight / 32; // DB，跳 pad 行
            copyOutParams.dstStride = 0;                                                       // 字节，GM 紧凑
            DataCopyPad(self->ctx.weight5HDGM[dstBase], nz[nzSlot * nzSlotSize_], copyOutParams);
            SetFlag<HardEvent::MTE3_V>(evM3V_[nzSlot]); // nz 槽释放
        }
        SetFlag<HardEvent::V_MTE2>(evV2M_); // 本批 V 已全部读走 nd，槽位释放
    }

    /* TransDataTo5HD：nd 槽（[cinCnt 行][alignedHW]）→ nz 槽（[tileCnt][alignedHW][k0]）
     * 统一 rt = alignedHW/k0、srcRepStride = 1、dstRepStride = 16（rt == 1 时置 0）；地址列表固定 16 个。
     * fp16/bf16：每 (cout, c1) 一次调用；
     * hif8(k0=32)：每 (cout, c1) 两次调用（ch0-15 低半部 + ch16-31 高半部，srcHighHalf 恒 false）；
     * fp32(k0=8)：每 (cout, c1 对 = 16 通道) 一次调用，dstList 拆分指向相邻两个 c1 的 tile，
     *             尾单 c1 时奇数位指向槽末 scratch tile（MTE3 输出不包含）。
     */
    __aicore__ inline void Weight5HDTransTile(LocalTensor<typename Intf::WeightT> nd,
                                              LocalTensor<typename Intf::WeightT> nz, uint64_t tileCnt)
    {
        TransDataTo5HDParams transParams;
        transParams.srcHighHalf = false;
        transParams.dstHighHalf = false;
        transParams.repeatTimes = static_cast<uint16_t>(alignedHW_ / Intf::k0);
        transParams.srcRepStride = transParams.repeatTimes > 1U ? 1 : 0;
        transParams.dstRepStride = transParams.repeatTimes > 1U ? WEIGHT_5HD_DST_REP_STRIDE : 0;

        uint64_t srcList[WEIGHT_5HD_ADDR_LIST_SIZE];
        uint64_t dstList[WEIGHT_5HD_ADDR_LIST_SIZE];
        if constexpr (IsFp8Weight()) {
            // 每次调用转 16 通道，ch0-15 写 tile 低半部、ch16-31 写高半部，合成 [alignedHW][k0=32] tile
            for (uint64_t c1 = 0; c1 < tileCnt; c1++) {
                const uint64_t dstTile = c1 * nzTileElems_;
                for (uint64_t i = 0; i < WEIGHT_5HD_ADDR_LIST_SIZE; i++) {
                    dstList[i] = static_cast<uint64_t>(nz[dstTile + i * Intf::k0].GetPhyAddr());
                }
                for (uint64_t i = 0; i < WEIGHT_5HD_ADDR_LIST_SIZE; i++) {
                    srcList[i] = static_cast<uint64_t>(nd[(c1 * Intf::k0 + i) * alignedHW_].GetPhyAddr());
                }
                TransDataTo5HD<typename Intf::WeightT>(dstList, srcList, transParams);
                for (uint64_t i = 0; i < WEIGHT_5HD_ADDR_LIST_SIZE; i++) {
                    srcList[i] = static_cast<uint64_t>(
                        nd[(c1 * Intf::k0 + WEIGHT_5HD_ADDR_LIST_SIZE + i) * alignedHW_].GetPhyAddr());
                }
                transParams.dstHighHalf = true;
                TransDataTo5HD<typename Intf::WeightT>(dstList, srcList, transParams);
                transParams.dstHighHalf = false;
            }
        } else if constexpr (IsFp32Weight()) {
            // b32 单次调用输出 C0=16（2 个 conv-c1）；dstList 拆分到相邻两个 c1 的 tile
            const uint64_t c1Pairs = CeilDiv(tileCnt, 2U);
            const uint64_t scratchTile = segTileNum_ * nzTileElems_; // 槽末 scratch（尾单 c1 用）
            for (uint64_t p = 0; p < c1Pairs; p++) {
                const uint64_t c1A = p * 2U;
                const uint64_t c1B = c1A + 1U;
                for (uint64_t j = 0; j < WEIGHT_5HD_ADDR_LIST_SIZE / 2; j++) {
                    dstList[2 * j] = static_cast<uint64_t>(nz[c1A * nzTileElems_ + j * Intf::k0].GetPhyAddr());
                    dstList[2 * j + 1] = c1B < tileCnt ?
                                             static_cast<uint64_t>(nz[c1B * nzTileElems_ + j * Intf::k0].GetPhyAddr()) :
                                             static_cast<uint64_t>(nz[scratchTile + j * Intf::k0].GetPhyAddr());
                }
                for (uint64_t i = 0; i < WEIGHT_5HD_ADDR_LIST_SIZE; i++) {
                    srcList[i] = static_cast<uint64_t>(
                        nd[(p * WEIGHT_5HD_ADDR_LIST_SIZE + i) * alignedHW_].GetPhyAddr());
                }
                TransDataTo5HD<typename Intf::WeightT>(dstList, srcList, transParams);
            }
        } else {
            for (uint64_t c1 = 0; c1 < tileCnt; c1++) {
                const uint64_t dstTile = c1 * nzTileElems_;
                for (uint64_t i = 0; i < WEIGHT_5HD_ADDR_LIST_SIZE; i++) {
                    srcList[i] = static_cast<uint64_t>(nd[(c1 * Intf::k0 + i) * alignedHW_].GetPhyAddr());
                    dstList[i] = static_cast<uint64_t>(nz[dstTile + i * Intf::k0].GetPhyAddr());
                }
                TransDataTo5HD<typename Intf::WeightT>(dstList, srcList, transParams);
            }
        }
    }

private:
    static constexpr uint16_t WEIGHT_5HD_SYNC_MODE = 2;

    // 分摊与循环参数
    uint64_t aivIdx_ = 0;
    uint64_t aivNum_ = 0;
    uint64_t singleN_ = 0;
    uint64_t nBegin_ = 0;
    uint64_t nOwn_ = 0; // 本核 cout 份额（ceil 均分尾块归最后一个有效核）
    uint64_t kb_ = 0;   // chunk 总数 = vec 主循环轮数
    uint64_t hw_ = 0;
    uint64_t alignedHW_ = 0;
    uint64_t segTileNum_ = 0;
    uint64_t ndSlotSize_ = 0;
    uint64_t nzTileElems_ = 0;
    uint64_t nzSlotSize_ = 0;

    // 事件
    event_t evV2M_ = 0;          // V_MTE2：nd 批级复用
    event_t evM2V_ = 0;          // MTE2_V：MTE2 批完成
    event_t evV2M3_[2] = {0, 0}; // V_MTE3：nz 槽级
    event_t evM3V_[2] = {0, 0};  // MTE3_V：nz 槽释放
};

} // namespace Conv2dFunc

#endif // CONV2D_V2_WEIGHT_5HD_IMPL_H
