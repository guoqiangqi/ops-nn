/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_v2_weight_5hd_impl.h
 * \brief Weight 5HD 数据通路（960，M 模式 + NCDHW weight）：
 *        [AIV] GM NCDHW weight --MTE2--> UB(in 半区) --TransDataTo5HD--> 5HD tile --MTE3--> GM workspace 5HD 区域，
 *              全部 AIV 按 cout 分摊，每个 chunk 转自己的 cout 窗口 × chunk 的 K 切片；
 *        [AIC] CrossCoreWaitFlag 等本 block AIV 的本轮通知（全核 barrier 后发出 → 全 cout 已落盘），
 *              MTE1 Nd2Nz 从 GM 5HD 区域搬运本 block 的 n 窗口到 L1 BL1（FZ-3D 契约布局）。
 *
 * K 方向切分（host UB tiling 搜索出 bUbKStep = cin_split × kd_split，bUbNStep = cout_split）：
 *   chunk 按 dk 方向切、cin 完整（kBL1 = dk_sub × AlignB(cin,k0) × hw）；chunk 内 UB tile 再细分：
 *   - case1（kdSplit == 1）：切 cin（cin_split < AlignB(cin,k0)），dk 逐片；
 *   - case2（kdSplit > 1）：cin 完整，切 dk（kd_split < dk_sub）；
 *   两者互斥——“要么切 cin、要么切 dk，不同时切”。
 *
 * 搬入/转置/搬出（UB 一次放 kd_split 片）：
 *   - 源 NCDHW [n][cin][dk][hw]，搬入 srcStride=(kd-1)*hw 收拢 ci；in 半区 [cout][dk][cin][rowElems]，
 *     (n,dk) 组步长 = effCoverCnt = ceil(coverCnt/16)*16（fp32 尾组补零凑满 16 行也占位，防转置组跨组边界）；
 *   - 转置按 dtype 分档：统一"16 通道转置组"——fp16 一 c1 一组、fp32 相邻 2 c1 拼一组（b32 输出
 *     [pos][16ch] 两 c1 交织，CopyOut strided 拆开）、int8 半 c1 一调用四象限拼一个 c1；j-loop 拼行内多 DB；
 *   - 搬出分档：fp16/int8 一次 DataCopyPad（块尾 pos pad 行由 srcStride 跳过）；fp32 每 16ch 组拆 2 次
 *     strided DataCopyPad（尾组 1 真 c1 只拆 1 次）；5HD 落盘 [n][dk][c1][hw][c0] 紧凑（dk 最外层，与 FZ-3D
 *     k1 顺序 dk→c1→hw 一致），GM 无 pad 行（AIC Nd2Nz 是稠密转换，pad 行会使 k1 序列错位）。
 *
 * 循环/同步协议（V 外循环 = R = CeilDiv(kd, dk_sub)）：
 *   V 只转 R 次（每 chunk 一次，无空转轮）；C 用运行时计数器 weight5hdLoadCount，前 R 次载入同步、之后不再同步；
 *   credit = 2：V 首两次不 WaitFlag，C 后两次不 CrossCoreSetFlag（回执门控 s < R && s+2 < R）；
 *   vec 全核 barrier 用 mode-0，CV 同步用 mode-2。
 */

#ifndef CONV3D_V2_WEIGHT_5HD_IMPL_H
#define CONV3D_V2_WEIGHT_5HD_IMPL_H

#include "conv3d_v2_config.h"
#include "conv3d_v2_util.h"
#include "conv3d_v2_instr.h"
#include "../conv3d_v2_tiling_data.h"

namespace Conv3dFunc {
using namespace ConvFunc;
using namespace conv;

// mode-2 轮同步（V->C 就绪与 C->V 回执，同 id 严格 Set->Wait 交替配对，credit 2 下 pending <= 2）
constexpr uint16_t WEIGHT_5HD_SYNC_MODE = 2;
constexpr uint16_t WEIGHT_5HD_READY_ID = 9;
constexpr uint16_t WEIGHT_5HD_RECEIPT_ID = 10;
// mode-0 全 AIV barrier 固定 id（仅 AIV 侧使用）
constexpr uint16_t WEIGHT_5HD_BARRIER_ID = 8;
// 5HD 区域在 user workspace 中的偏移：TODO(3D) 由 GetUserWorkspace 偏移确定，暂取 0
constexpr uint64_t WEIGHT_5HD_WS_OFFSET = 0;

// 一个 chunk 的三步负载封装（搬入 / TransDataTo5HD / 搬出）：
// SetParams 一次算好 chunk 范围、cout 窗口、UB 切分与搬入搬出参数，循环里只按序调同步 + 三步负载。
template <class Intf>
class Weight5HDConvertTools {
public:
    __aicore__ inline Weight5HDConvertTools() {}

    __aicore__ inline void SetParams(Intf* self, uint64_t chunk)
    {
        self_ = self;
        const Ops::NN::Conv3dV2::Conv3DV2TilingDataV2* td = self_->ctx.convTilingData;
        const uint64_t hw = td->kh * td->kw;
        kd_ = td->kd;
        const uint64_t k0 = Intf::k0;
        const uint64_t dtype = Intf::sizeOfWeight;
        const uint64_t alignHwByte = AlignB(hw * dtype, 32U);
        rowElems_ = alignHwByte / dtype;

        // ---- K 方向（cin × kd）切分：chunk 按 dk 切、cin 完整；chunk 内 UB tile 再按 cin_split × kd_split 细分 ----
        // dkPerChunk_：一个 chunk 覆盖的深度片数（= kBL1 / (cin*hw)）；dkBegin_：本 chunk 深度起点；dkChunk_：实际深度片数（尾 chunk 收窄）
        // kdSplit_   ：一个 UB tile 切几个 dk 片；cinSplit_：一个 UB tile 切几个 cin 通道
        //   反解 bUbKStep = cinSplit_ × kdSplit_（基准 = 完整 cin = AlignB(cin,k0)）：kdSplit_==1 → 切 cin；>1 → 切 kd（cin 完整）
        // cinTiles_  ：chunk 内 cin 方向几个 UB tile（cin 完整，从 0 切）；kdTiles_：chunk 内 dk 方向几个 UB tile（CeilDiv 兜住尾块）
        const uint64_t cinAlign = AlignB(static_cast<uint64_t>(td->cin), static_cast<uint64_t>(k0));
        cinAlign_ = cinAlign;
        dkPerChunk_ = static_cast<uint64_t>(td->kBL1) / (cinAlign * hw);
        dkBegin_ = chunk * dkPerChunk_;
        dkChunk_ = (dkPerChunk_ < (kd_ - dkBegin_)) ? dkPerChunk_ : (kd_ - dkBegin_);
        kdSplit_ = CeilDiv(static_cast<uint64_t>(td->bUbKStep), cinAlign);
        cinSplit_ = static_cast<uint64_t>(td->bUbKStep) / kdSplit_;
        cinTiles_ = CeilDiv(cinAlign, cinSplit_);
        kdTiles_ = CeilDiv(dkChunk_, kdSplit_);

        const uint64_t aivIdx = self_->ctx.weight5hdAivIdx;
        const uint64_t aivNum = self_->ctx.weight5hdAivNum;
        const uint64_t nQuot = static_cast<uint64_t>(td->cout) / aivNum;
        const uint64_t nRem = static_cast<uint64_t>(td->cout) % aivNum;
        nBegin_ = aivIdx * nQuot + (aivIdx < nRem ? aivIdx : nRem);
        nCnt_ = nQuot + (aivIdx < nRem ? 1U : 0U);
        bUbNStep_ = td->bUbNStep;

        inTensor_ = self_->ctx.ndUbBuf.template Get<typename Intf::WeightT>();
        outTensor_ = self_->ctx.nzUbBuf.template Get<typename Intf::WeightT>();

        // 搬入：源 NCDHW 布局 [n][cin][dk][hw]，固定 dk 时相邻 cin 通道间隔 kd*hw 个元素。
        // blockLen=hw（一块 = 一个 cin 通道的一行）；blockCount 在 CopyIn 里动态设为"真实通道数 readCnt"；
        // srcStride=(kd-1)*hw 是相邻块之间的空隙（src=GM → 单位=字节）：把源上间隔 kd*hw 的离散 cin 行，收拢成 UB 里连续的 c1。
        copyInParams_.blockLen = static_cast<uint32_t>(hw * dtype);
        copyInParams_.srcStride = static_cast<int64_t>((kd_ - 1U) * hw * dtype);
        copyInParams_.dstStride = 0;
        padParams_.isPad = true;
        padParams_.rightPadding = static_cast<uint8_t>((alignHwByte - hw * dtype) / dtype);
        padParams_.paddingValue = 0;

        // 搬出（fp16/int8 档预置；fp32 档在 CopyOut 内按拆交织形态覆写）：blockLen 单位=字节。
        copyOutParams_.blockLen = static_cast<uint32_t>(hw * k0 * dtype);
        // srcStride/dstStride 均为"前一块尾 → 后一块头"的空隙，UB 侧单位=DataBlock(32B)、GM 侧单位=字节：
        // 源 UB out 半区每个 c1 tile 被 TransDataTo5HD pad 到 512B（k0*rowElems 元素），空隙 = 512B - hw*k0*dtype = pad 部分；
        // 目的 GM 5HD [n][dk][c1][hw][c0] c1 tile 紧密排列，空隙 = 0。
        copyOutParams_.srcStride = static_cast<int64_t>((rowElems_ - hw) * k0 * dtype / 32);
        copyOutParams_.dstStride = 0;

        evVToMte2_ = static_cast<event_t>(self_->ctx.pipe.FetchEventID(HardEvent::V_MTE2));
        evMte2ToV_ = static_cast<event_t>(self_->ctx.pipe.FetchEventID(HardEvent::MTE2_V));
        evVToMte3_ = static_cast<event_t>(self_->ctx.pipe.FetchEventID(HardEvent::V_MTE3));
        evMte3ToMte2_ = static_cast<event_t>(self_->ctx.pipe.FetchEventID(HardEvent::MTE3_MTE2));
    }

    // 搬入一个 UB tile（curCoutSplit 个 cout × readCnt 个真实 cin 通道 × curKdSplit 个 dk 片）到 in 半区
    // [cout][dk][cin][rowElems]。readCnt 按真实 cin 收窄（唯一保留真实口径的读取量，防 GM 越界读）；
    // 组步长按 effCoverCnt = ceil(coverCnt/16)*16 排布（fp32 尾组补零凑满 16 行的额外行也占位，
    // 下一 (n,dk) 组基址按 effCoverCnt 步进才不与补零行/下一组重叠，保证转置组不跨 (n,dk) 边界）。
    __aicore__ inline void CopyIn(uint64_t nBase, uint64_t curCoutSplit, uint64_t cinBase, uint64_t readCnt,
                                  uint64_t effCoverCnt, uint64_t curKdSplit, uint64_t kdBase)
    {
        const Ops::NN::Conv3dV2::Conv3DV2TilingDataV2* td = self_->ctx.convTilingData;
        const uint64_t hw = td->kh * td->kw;
        copyInParams_.blockCount = static_cast<uint16_t>(readCnt);
        for (uint64_t nLocal = 0; nLocal < curCoutSplit; ++nLocal) {
            const uint64_t n = nBase + nLocal;
            for (uint64_t dkLocal = 0; dkLocal < curKdSplit; ++dkLocal) {
                const uint64_t dk = kdBase + dkLocal;
                // 搬入一个 (n,dk) 片：目的地址按 effCoverCnt 步进（为补零行留位，UB 布局 [cout][dk][cin][rowElems]），
                // 源地址按真实 cin 定位 NCDHW [n][cin][dk][hw]（n*cin + cinBase 通道起点、kd_+dk 深度片、hw 行首），
                // blockCount=readCnt 只搬真实通道防 GM 越界；[readCnt,effCoverCnt) 行之后由 ZeroPadTail 补零。
                DataCopyPad(inTensor_[((nLocal * curKdSplit + dkLocal) * effCoverCnt) * rowElems_],
                            self_->ctx.weight5hdFilterGM[((n * td->cin + cinBase) * kd_ + dk) * hw],
                            copyInParams_, padParams_);
            }
        }
    }

    // 尾 tile 补零：in 半区 [readCnt, effCoverCnt) 行是上一 tile 的脏数据（VecInit 初始刷零只保第一轮，in 半区逐 tile
    // 复用），转置前必须显式刷 0——补零通道 × 0 值 fmap = 0，不影响 conv 结果。两种补零：
    // - [readCnt, coverCnt)：真实 c1 的尾通道零填充，转置后**写进 GM 尾 c1**（正是期望的零通道）；
    // - [coverCnt, effCoverCnt)：fp32 尾组凑满 16 行的"假 b 半区"行，转出全零但 CopyOut 不拆、不落 GM。
    // 统一 uint8 位平面视图（字节清零对各 float 格式均等价 0 值填充，与 VecInit 修法同理）。V pipe 指令，
    // 插在 CopyIn 的 MTE2_V Wait 之后、转置之前（与 CopyIn 写的行不重叠，V pipe 程序序保证先于转置生效）。
    __aicore__ inline void ZeroPadTail(uint64_t curCoutSplit, uint64_t readCnt, uint64_t effCoverCnt,
                                       uint64_t curKdSplit)
    {
        if (readCnt >= effCoverCnt) {
            return;
        }
        const uint64_t padRows = effCoverCnt - readCnt;   // < cinSplit_+16 ≤ UB 预算内（host 按 16 对齐后预算），仅尾 tile 有开销
        LocalTensor<uint8_t> inBytes = self_->ctx.ndUbBuf.template Get<uint8_t>();
        for (uint64_t nLocal = 0; nLocal < curCoutSplit; ++nLocal) {
            for (uint64_t dkLocal = 0; dkLocal < curKdSplit; ++dkLocal) {
                const uint64_t base = ((nLocal * curKdSplit + dkLocal) * effCoverCnt + readCnt) * rowElems_;
                Duplicate<uint8_t>(inBytes[base * Intf::sizeOfWeight], 0,
                                   padRows * rowElems_ * Intf::sizeOfWeight);
            }
        }
    }

    // 转置一个 UB tile。分档调度：
    // - 2B/4B（k0=16/8）：16 通道一组（fp16=1 c1/组，fp32=2 c1/组交织），按组批（≤255），j-loop 处理行内多 DB。
    // - 1B（k0=32）：半 c1 一调用，4m 象限 (chHalf,j,h) 拼一个 c1，同参跨 c1 批。
    // effCoverCnt = ceil(coverCnt/16)*16（fp32 尾 tile coverCnt 非 16 倍数时补零凑满；其余档 = coverCnt）：
    // in-half 每 (n,dk) 组的行步长（CopyIn/ZeroPadTail 同口径），保证 16 行转置组不跨 (n,dk) 边界。
    __aicore__ inline void TransTo5HD(uint64_t curCoutSplit, uint64_t effCoverCnt, uint64_t curKdSplit)
    {
        const uint64_t k0 = Intf::k0;
        if constexpr (Intf::sizeOfWeight != 1) {
            // 2B/4B：组数 = effCoverCnt/16，组步长 = 16×rowElems（in/out 同量纲）
            const uint64_t totalGroups = curCoutSplit * (effCoverCnt / 16U) * curKdSplit;
            uint64_t done = 0;
            while (done < totalGroups) {
                const uint64_t batch = (255U < (totalGroups - done)) ? 255U : (totalGroups - done);
                TransBatch16Ch(outTensor_[done * 16 * rowElems_], inTensor_[done * 16 * rowElems_], batch);
                done += batch;
            }
        } else {
            // 1B：每个 c1（32 通道 = 2 个 16 通道半）拆 4m 象限，同参跨 c1 批
            const uint64_t c1Cnt = effCoverCnt / k0;
            const uint64_t dbPerRow = rowElems_ / 32U;   // int8：一行占的 DB 数 m
            for (uint64_t chHalf = 0; chHalf < 2; ++chHalf) {
                for (uint64_t j = 0; j < dbPerRow; ++j) {
                    for (uint64_t h = 0; h < 2; ++h) {
                        TransBatchQuadrant(outTensor_[0], inTensor_[0], c1Cnt, chHalf, j, h);
                    }
                }
            }
        }
    }

    // 搬出一个 UB tile：把 out 半区写回 GM 5HD [n][dk][c1][hw][c0]。分档（dav_9201 实现核对：blockLen 单位=字节；
    // srcStride/dstStride 单位看操作数位置——UB 侧=DataBlock(32B) 数、GM 侧=字节；间隔=前块尾到后块头）：
    // - 2B/1B（fp16/int8）：转置产出 [c1][rowElems pos][k0 ch] 连续块，一次 DataCopyPad 搬整个 (n,dk) 片；
    // - 4B（fp32）：b32 输出 [pos][16ch] 两 c1 交织（每 64B pos 行 = c1_a 8ch + c1_b 8ch），连续性被打断，
    //   每 16ch 组拆 2 次 strided DataCopyPad（尾组 1 真 c1 只拆 1 次，假 b 半区不落 GM）。
    // 注：UB→GM 的 ExtParams 搬出只有 DataCopyPad 重载（无同名 DataCopy），原始实现即用 DataCopyPad。
    __aicore__ inline void CopyOut(uint64_t nBase, uint64_t curCoutSplit, uint64_t cinBase, uint64_t curC1Cnt,
                                   uint64_t curKdSplit, uint64_t kdBase, uint64_t effCoverCnt)
    {
        const Ops::NN::Conv3dV2::Conv3DV2TilingDataV2* td = self_->ctx.convTilingData;
        const uint64_t hw = td->kh * td->kw;
        const uint64_t k0 = Intf::k0;
        const uint64_t c1Total = CeilDiv(static_cast<uint64_t>(td->cin), k0);   // 原 cin/k0 为 floor，尾 c1 在 GM 无位置
        if constexpr (Intf::sizeOfWeight != 4) {
            // fp16/int8：源 out 半区 [cout][dk][c1][hw][c0]（每 (n,dk) 占 curC1Cnt 个 c1 tile、每 tile k0*rowElems
            // 元素），目的 GM 5HD c1 tile 紧密排列；块尾 pos pad 行被 srcStride 跳过，块背靠背。
            copyOutParams_.blockCount = static_cast<uint16_t>(curC1Cnt);
            for (uint64_t nLocal = 0; nLocal < curCoutSplit; ++nLocal) {
                const uint64_t n = nBase + nLocal;
                for (uint64_t dkLocal = 0; dkLocal < curKdSplit; ++dkLocal) {
                    const uint64_t dk = kdBase + dkLocal;
                    DataCopyPad(self_->ctx.weight5hdGM[((n * kd_ + dk) * c1Total + (cinBase / k0)) * hw * k0],
                             outTensor_[((nLocal * curKdSplit + dkLocal) * curC1Cnt) * k0 * rowElems_],
                             copyOutParams_);
                }
            }
        } else {
            // fp32：blockCount=hw（真实 pos 行，不是 rowElems——pad 行写进 GM 会破坏紧凑布局）、
            // blockLen=k0*4B=32B(1DB)、srcStride=1 DB（跳过同 pos 行的另一半 c1）、dstStride=0（GM c1 紧凑）。
            // 组基址与 TransBatch16Ch 的 flat 组序一致：每 (n,dk) 占 effCoverCnt/16 个组、每组 16*rowElems 元素；
            // c1_a 从组基址 +0 取、c1_b 从 +k0 取（pos 行内 [a 8ch | b 8ch] 交织）。
            copyOutParams_.blockCount = static_cast<uint16_t>(hw);
            copyOutParams_.blockLen = static_cast<uint32_t>(k0 * Intf::sizeOfWeight);
            copyOutParams_.srcStride = 1;
            copyOutParams_.dstStride = 0;
            const uint64_t groupsPerNd = effCoverCnt / 16U;
            for (uint64_t nLocal = 0; nLocal < curCoutSplit; ++nLocal) {
                const uint64_t n = nBase + nLocal;
                for (uint64_t dkLocal = 0; dkLocal < curKdSplit; ++dkLocal) {
                    const uint64_t dk = kdBase + dkLocal;
                    for (uint64_t g = 0; g < groupsPerNd; ++g) {
                        // 尾组只有 1 个真 c1 时（cinAlign 非 16 倍数，如 cin=72 → 9 个 c1 → 末组仅 1 个）：
                        // 假 b 半区是转出的全零，不落 GM
                        const uint64_t c1sInGroup = (2U < (curC1Cnt - g * 2U)) ? 2U : (curC1Cnt - g * 2U);
                        for (uint64_t s = 0; s < c1sInGroup; ++s) {
                            DataCopyPad(self_->ctx.weight5hdGM
                                     [((n * kd_ + dk) * c1Total + (cinBase / k0) + g * 2U + s) * hw * k0],
                                     outTensor_[((nLocal * curKdSplit + dkLocal) * groupsPerNd + g) * 16 * rowElems_
                                                + s * k0],
                                     copyOutParams_);
                        }
                    }
                }
            }
        }
    }

    // 供 ConvertChunk 循环直接读的调度量
    uint64_t kd_ = 0;
    uint64_t dkPerChunk_ = 0;  // 一个 chunk 的深度片数
    uint64_t dkBegin_ = 0;     // 本 chunk 的深度起点
    uint64_t dkChunk_ = 0;     // 本 chunk 的实际深度片数（尾 chunk 收窄）
    uint64_t cinTiles_ = 0;
    uint64_t kdTiles_ = 0;
    uint64_t cinSplit_ = 0;
    uint64_t cinAlign_ = 0;    // cin 对齐到 k0 的通道数（尾 tile 覆盖范围/补零的基准）
    uint64_t kdSplit_ = 0;
    uint64_t nBegin_ = 0;      // 本 AIV 的 cout 窗口起点
    uint64_t nCnt_ = 0;        // 本 AIV 的 cout 窗口大小
    uint64_t bUbNStep_ = 0;    // 一个 UB tile 的 cout 批数（host 搜出）
    event_t evVToMte2_ = static_cast<event_t>(0);
    event_t evMte2ToV_ = static_cast<event_t>(0);
    event_t evVToMte3_ = static_cast<event_t>(0);
    event_t evMte3ToMte2_ = static_cast<event_t>(0);

private:
    // 2B/4B 档单批：16 通道组 × 行内 m 个 DB，共 m 次调用/组（同 j 跨组批）。
    // fp16（k0=16）：1 组 = 1 c1；fp32（k0=8）：1 组 = 2 c1 交织（产出 [E pos][16 ch]，每 pos 行 = c1_a k0 ch + c1_b k0 ch）。
    // 每次 call 固定写 512B（16 DB），dstList 的 j 偏移按 512B 算；组步长 = 16×rowElems×dtype/32 DB
    //（一个组占 16 行；fp16 下 16=k0 与旧 c1 批公式巧合一致，fp32 下 k0≠16 不能用 k0 代组行数）。
    // fp32 尾组只有 1 个真 c1 时：后 k0 行由 ZeroPadTail 补零，转出全零的"b 半区"，CopyOut 只拆 1 次。
    __aicore__ inline void TransBatch16Ch(LocalTensor<typename Intf::WeightT> dstTile,
                                          LocalTensor<typename Intf::WeightT> srcTile, uint64_t batchCnt)
    {
        const uint64_t elemsPerDb = 32U / Intf::sizeOfWeight;                             // 一个 DB 的元素数
        const uint64_t dbPerRow = rowElems_ / elemsPerDb;                                  // 一行占的 DB 数 m
        const uint64_t groupStrideDb = 16U * rowElems_ * Intf::sizeOfWeight / 32U;       // 组步长（DB）：16 行/组
        for (uint64_t j = 0; j < dbPerRow; ++j) {
            TransDataTo5HDParams transDataParams;
            transDataParams.dstHighHalf = false;
            transDataParams.srcHighHalf = false;
            transDataParams.repeatTimes = static_cast<uint8_t>(batchCnt);
            transDataParams.dstRepStride = (batchCnt == 1U) ? 0 : groupStrideDb;
            transDataParams.srcRepStride = (batchCnt == 1U) ? 0 : groupStrideDb;

            uint64_t srcList[16];
            uint64_t dstList[16];
            for (uint64_t i = 0; i < 16; ++i) {
                srcList[i] = static_cast<uint64_t>(srcTile[i * rowElems_ + j * elemsPerDb].GetPhyAddr());
                dstList[i] = static_cast<uint64_t>(
                    dstTile[j * (512U / Intf::sizeOfWeight) + i * Intf::k0].GetPhyAddr());
            }
            TransDataTo5HD<typename Intf::WeightT>(dstList, srcList, transDataParams);
        }
    }

    // 1B 档象限调用：一个 c1（32 通道）拆 (chHalf, j, h) 三维象限，同参跨 c1 批。
    // chHalf 选通道半（16 通道），j 选行内 DB（pos 段 32 个），h 选 DB 内高低半部（pos 16 个）。
    // 4m 次调用/c1，结果拼出 [rowElems pos][32 ch] 连续 = GM 5HD tile 原生行序。
    // 1B 统一 uint8 位平面视图（hif8 无 TransDataTo5HD 特化；转置纯字节重排等价）。
    __aicore__ inline void TransBatchQuadrant(LocalTensor<typename Intf::WeightT> dstC1,
                                              LocalTensor<typename Intf::WeightT> srcC1Rows,
                                              uint64_t c1Cnt, uint64_t chHalf, uint64_t j, uint64_t h)
    {
        TransDataTo5HDParams transDataParams;
        transDataParams.srcHighHalf = (h == 1U);          // 读该 DB 的 pos 高半 16 个
        transDataParams.dstHighHalf = (chHalf == 1U);     // 写通道 16..31（半 DB 高半部）
        transDataParams.repeatTimes = static_cast<uint8_t>(c1Cnt);
        transDataParams.dstRepStride = (c1Cnt == 1U) ? 0 : rowElems_;   // 每 c1 = 32 行 × rowElems × 1B = rowElems DB
        transDataParams.srcRepStride = transDataParams.dstRepStride;

        uint64_t srcList[16];
        uint64_t dstList[16];
        for (uint64_t i = 0; i < 16; ++i) {
            srcList[i] = static_cast<uint64_t>(srcC1Rows[(chHalf * 16 + i) * rowElems_ + j * 32U].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(dstC1[(j * 32U + h * 16U + i) * Intf::k0].GetPhyAddr());
        }
        TransDataTo5HD<uint8_t>(dstList, srcList, transDataParams);
    }

    Intf* self_ = nullptr;
    uint64_t rowElems_ = 0;
    LocalTensor<typename Intf::WeightT> inTensor_;
    LocalTensor<typename Intf::WeightT> outTensor_;
    DataCopyExtParams copyInParams_;
    DataCopyPadExtParams<typename Intf::WeightT> padParams_;
    DataCopyExtParams copyOutParams_;
};

template <class Intf>
class Weight5HDProcessTools {
public:
    __aicore__ inline Weight5HDProcessTools() {}

    // ---------------- [AIV] 初始化 ----------------
    __aicore__ inline void Weight5HDVecInit(Intf* self)
    {
        self->ctx.singleCoreCi = self->ctx.convTilingData->singleCoreCi;
        self->ctx.singleCoreCo = self->ctx.convTilingData->singleCoreCo;

        // K 方向 R（算一次存 ctx.weight5hdChunkNum）
        Weight5HDInitKValue(self);

        const Ops::NN::Conv3dV2::Conv3DV2TilingDataV2* td = self->ctx.convTilingData;

        // 分核：满核 blockDim×VEC_NUM 个 AIV 线性均分 cout（GetBlockIdx() 0..blockDim-1 唯一，各转 cout 的 1/blockDim 段）。
        // bUbNStep 是"核内 UB tile 的 cout 批数"，与分核无关；960 1:1（VEC_NUM==1）。
        const uint64_t blockDim = static_cast<uint64_t>(td->batchDim) * static_cast<uint64_t>(td->doDim) *
                                   static_cast<uint64_t>(td->hoDim) * static_cast<uint64_t>(td->nDim) *
                                   static_cast<uint64_t>(td->groupDim);
        self->ctx.weight5hdAivNum = blockDim * VEC_NUM;
        self->ctx.weight5hdAivIdx = static_cast<uint64_t>(GetBlockIdx());

        // in/out 半区：一个 UB tile（kdSplit 片）的数据 = bUbNStep(cout) × cinSplit(通道) × kdSplit(片) × rowElems
        const uint64_t hw = td->kh * td->kw;
        const uint64_t alignHwByte = AlignB(hw * Intf::sizeOfWeight, 32U);
        const uint64_t rowElems = alignHwByte / Intf::sizeOfWeight;
        const uint64_t cinAlign = AlignB(static_cast<uint64_t>(td->cin), static_cast<uint64_t>(Intf::k0));
        const uint64_t kdSplit = CeilDiv(static_cast<uint64_t>(td->bUbKStep), cinAlign);
        const uint64_t cinSplit = static_cast<uint64_t>(td->bUbKStep) / kdSplit;
        // cinSplit 的 16 对齐有效值（fp32 尾组补零凑满 16 行也占 UB；fp16/int8 恒等）——与 host 搜索预算、
        // ConvertChunk 的 effCoverCnt 同口径；按裸 cinSplit 分配会少 8 行导致 in/out 半区越界
        const uint64_t effCinSplit = (cinSplit + 15U) / 16U * 16U;
        // UB 半区一次放 kdSplit 片：[cout][dk][cin][rowElems]，故 = bUbNStep × effCinSplit × kdSplit × rowElems
        const uint64_t ubElems = td->bUbNStep * effCinSplit * kdSplit * rowElems;
        self->ctx.pipe.InitBuffer(self->ctx.ndUbBuf, ubElems * Intf::sizeOfWeight);
        self->ctx.pipe.InitBuffer(self->ctx.nzUbBuf, ubElems * Intf::sizeOfWeight);

        // UB 刷 0：只刷输入半区（32B 超读 / pad 的垃圾列在源侧，输出半区由 TransDataTo5HD 整体覆盖）。
        // hifloat8/fp8 家族仅支持指针操作（无标量 float 语义），1 字节 dtype 统一走 uint8 位平面视图刷 0
        //（字节清零对各 float 格式均等价于 0 值填充）。
        if constexpr (Intf::sizeOfWeight == 1) {
            LocalTensor<uint8_t> inBytes = self->ctx.ndUbBuf.template Get<uint8_t>();
            Duplicate<uint8_t>(inBytes, 0, ubElems);
        } else {
            LocalTensor<typename Intf::WeightT> inTensor = self->ctx.ndUbBuf.template Get<typename Intf::WeightT>();
            Duplicate<typename Intf::WeightT>(inTensor, 0, ubElems);
        }
    }

    // ---------------- [AIV] 主循环：次数 = R ----------------
    __aicore__ inline bool Weight5HDVecImpl(Intf* self)
    {
        const uint64_t r = self->ctx.weight5hdChunkNum;
        for (uint64_t chunk = 0; chunk < r; ++chunk) {
            // credit = 2：V 首两次不等；第 chunk 轮等第 chunk-2 次装载的回执
            if (chunk >= 2U) {
                CrossCoreWaitFlag<WEIGHT_5HD_SYNC_MODE>(WEIGHT_5HD_RECEIPT_ID);
            }
            // 真实转换该 chunk（全 AIV 转换自己的 cout 窗口）
            Weight5HDConvertChunk(self, chunk);
            // mode-0 全核 barrier：等 launch 内全部 AIV 的 5HD MTE3 落盘后再通知 cube
            CrossCoreSetFlag<0, PIPE_MTE3>(WEIGHT_5HD_BARRIER_ID);
            CrossCoreWaitFlag<0>(WEIGHT_5HD_BARRIER_ID);
            // 通知本 block AIC（mode-2）
            CrossCoreSetFlag<WEIGHT_5HD_SYNC_MODE, PIPE_MTE3>(WEIGHT_5HD_READY_ID);
        }
        return false;
    }

    // ---------------- [AIC] BL1 装载同步 ----------------
    // 每次装载：前 R 次等本 block AIV 本轮通知（全核 barrier 后 Set）；之后数据已在 GM，直接读。
    __aicore__ inline void BL1WaitReady(Intf* self)
    {
        if (self->ctx.weight5hdLoadCount < self->ctx.weight5hdChunkNum) {
            CrossCoreWaitFlag<WEIGHT_5HD_SYNC_MODE, PIPE_MTE2>(WEIGHT_5HD_READY_ID);
        }
    }

    // 本次 Nd2Nz 已读出 GM 5HD 区域：条件回执（credit=2，回执门控 s < R && s+2 < R）+ 载入计数++
    __aicore__ inline void BL1ReadDone(Intf* self)
    {
        const uint64_t s = self->ctx.weight5hdLoadCount;
        if (s + 2U < self->ctx.weight5hdChunkNum) {
            CrossCoreSetFlag<WEIGHT_5HD_SYNC_MODE, PIPE_MTE2>(WEIGHT_5HD_RECEIPT_ID);
        }
        self->ctx.weight5hdLoadCount++;
    }

    // queueBL1 TQue 路径（LoadBL1BaseModule 调用）：等 AIV → Nd2Nz → 回执
    __aicore__ inline void BL1SyncLoadQueued(Intf* self, uint64_t kBL1Iter, uint64_t nBL1Iter)
    {
        self->ctx.bl1 = self->ctx.queueBL1.template AllocTensor<typename Intf::WeightT>();
        BL1WaitReady(self);
        self->ctx.loadBL1Ins.LoadBL1From5HD(kBL1Iter, nBL1Iter);
        self->ctx.queueBL1.EnQue(self->ctx.bl1);
        BL1ReadDone(self);
    }

    // ---------------- [K 方向] R 初始化（算一次存 ctx.weight5hdChunkNum）----------------
    // R = weight dk 方向 kBL1 切分的次数（chunk = cout × kBL1，按 dk 方向切、cin 完整）
    __aicore__ inline void Weight5HDInitKValue(Intf* self)
    {
        const Ops::NN::Conv3dV2::Conv3DV2TilingDataV2* td = self->ctx.convTilingData;
        // R 与 chunk 几何同口径（dkPerChunk_ = kBL1/(cinAlign×hw) 按对齐 cin 切）：totalK 必须用 cinAlign，
        // 用真实 cin 时 R 可能比实际 chunk 数少 1 → V 少转一轮 → AIC 等不到 READY 或读到未转换数据
        const uint64_t cinAlign = AlignB(static_cast<uint64_t>(td->cin), Intf::k0);
        const uint64_t totalK = cinAlign * td->kd * td->kh * td->kw;
        self->ctx.weight5hdChunkNum = CeilDiv(totalK, static_cast<uint64_t>(td->kBL1));
    }

private:
    Weight5HDConvertTools<Intf> convertTools_;

    // 转换一个 chunk（= 本核 cout 窗口 × kBL1 的 K 切片）：空核跳过，负载（搬入/转置/搬出）交给 convertTools_。
    __aicore__ inline void Weight5HDConvertChunk(Intf* self, uint64_t chunk)
    {
        convertTools_.SetParams(self, chunk);
        // 空核（cout 均摊到本核无数据）：跳过转换，只参与外层 barrier/READY/RECEIPT 同步
        if (convertTools_.nCnt_ == 0) {
            return;
        }
        const uint64_t k0 = Intf::k0;
        const uint64_t cin = self->ctx.convTilingData->cin;  // 真实 cin（仅 CopyIn 读取量用；覆盖范围一律按 cinAlign_）

        // 三层循环：cout 批（最外层，每批 bUbNStep 个 cout）→ cin 块 → kd 块。
        // 每个 UB tile = curCoutSplit 个 cout × cin 块 × kd 块（含 kdSplit 片）。
        for (uint64_t nLocal = 0; nLocal < convertTools_.nCnt_; nLocal += convertTools_.bUbNStep_) {
            // nBase：本批 cout 起点；curCoutSplit：本批实际 cout 数（尾批收窄，≤ bUbNStep_）
            const uint64_t nBase = convertTools_.nBegin_ + nLocal;
            const uint64_t curCoutSplit = (convertTools_.bUbNStep_ < (convertTools_.nCnt_ - nLocal)) ?
                                          convertTools_.bUbNStep_ : (convertTools_.nCnt_ - nLocal);

            for (uint64_t cinLocal = 0; cinLocal < convertTools_.cinTiles_; ++cinLocal) {
                // cinBase：当前 cin 块的起始通道号（cin 完整，从 0 切）。
                // coverCnt：转置/写出覆盖的通道数（按 cinAlign_ 收窄，恒为 k0 倍数——尾 tile 用补零通道补满 c1）；
                // readCnt：CopyIn 实际读取的真实通道数（唯一保留真实 cin 口径的地方，防 GM 越界读）。
                const uint64_t cinBase = cinLocal * convertTools_.cinSplit_;
                const uint64_t coverCnt = (convertTools_.cinSplit_ < (convertTools_.cinAlign_ - cinBase)) ?
                                          convertTools_.cinSplit_ : (convertTools_.cinAlign_ - cinBase);
                const uint64_t readCnt = (cinBase < cin) ? ((convertTools_.cinSplit_ < (cin - cinBase)) ?
                                         convertTools_.cinSplit_ : (cin - cinBase)) : 0;
                // effCoverCnt = ceil(coverCnt/16)*16：fp32 尾组不足 2 个 c1 时凑满 16 行（ZeroPadTail 补零、
                // 假 b 半区不落 GM）；fp16（k0=16）/int8（k0=32）下 coverCnt 本就是 16/32 倍数，恒等。
                // in-half (n,dk) 组步长、补零范围、转置组数、out-half 组定位（fp32）四者统一用该口径。
                const uint64_t effCoverCnt = (coverCnt + 15U) / 16U * 16U;
                const uint64_t curC1Cnt = coverCnt / k0;   // 真实 c1 数（coverCnt 是 k0 倍数），整除无截断

                for (uint64_t kdLocal = 0; kdLocal < convertTools_.kdTiles_; ++kdLocal) {
                    // kdBase：当前 kd 块的起始深度片号（= chunk 深度起点 + 块偏移）；curKdSplit：当前 kd 块实际深度片数（尾块收窄，≤ kdSplit_）
                    const uint64_t kdBase = convertTools_.dkBegin_ + kdLocal * convertTools_.kdSplit_;
                    const uint64_t curKdSplit = (convertTools_.kdSplit_ < (convertTools_.dkChunk_ - kdLocal * convertTools_.kdSplit_)) ?
                                                convertTools_.kdSplit_ : (convertTools_.dkChunk_ - kdLocal * convertTools_.kdSplit_);

                    // 一个 UB tile（curCoutSplit 个 cout × cin 块 × kd 块）三段流水：搬入 kdSplit 片 → 补零 → 转置 → 搬出
                    SetFlag<HardEvent::V_MTE2>(convertTools_.evVToMte2_);
                    WaitFlag<HardEvent::V_MTE2>(convertTools_.evVToMte2_);
                    convertTools_.CopyIn(nBase, curCoutSplit, cinBase, readCnt, effCoverCnt, curKdSplit, kdBase);

                    SetFlag<HardEvent::MTE2_V>(convertTools_.evMte2ToV_);
                    WaitFlag<HardEvent::MTE2_V>(convertTools_.evMte2ToV_);
                    // 尾 tile 补零（[readCnt, effCoverCnt) 行）：插在 CopyIn 完成之后、转置之前（V pipe 程序序保证）
                    convertTools_.ZeroPadTail(curCoutSplit, readCnt, effCoverCnt, curKdSplit);
                    convertTools_.TransTo5HD(curCoutSplit, effCoverCnt, curKdSplit);

                    SetFlag<HardEvent::V_MTE3>(convertTools_.evVToMte3_);
                    WaitFlag<HardEvent::V_MTE3>(convertTools_.evVToMte3_);
                    convertTools_.CopyOut(nBase, curCoutSplit, cinBase, curC1Cnt, curKdSplit, kdBase, effCoverCnt);

                    SetFlag<HardEvent::MTE3_MTE2>(convertTools_.evMte3ToMte2_);
                    WaitFlag<HardEvent::MTE3_MTE2>(convertTools_.evMte3ToMte2_);
                }
            }
        }
    }
};

} // namespace Conv3dFunc

#endif // CONV3D_V2_WEIGHT_5HD_IMPL_H