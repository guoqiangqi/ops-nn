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
 * \brief Weight 5HD 数据通路（960，NCDHW weight，M/HW 模式均可）：
 *        [AIV] GM NCDHW weight --MTE2--> UB(in 半区) --TransDataTo5HD--> 5HD 数据 --MTE3--> GM workspace 5HD 区域，
 *              全部 AIV 按 cout 分摊，每个 chunk 转自己的 cout 窗口 × chunk 的 K 切片；
 *        [AIC] CrossCoreWaitFlag 等本 block AIV 的本轮通知（全核 barrier 后发出 → 全 cout 已落盘），
 *              MTE1 Nd2Nz 从 GM 5HD 区域搬运本 block 的 n 窗口到 L1 BL1（FZ-3D 契约布局）。
 *
 * K 方向切分（host UB tiling 搜索出 bUbKStep = cinPerUbChunk × dkPerUbChunk，bUbNStep = cout 数）：
 *   chunk 按 dk 方向切、cin 完整（kBL1 = dk_sub × AlignB(cin,k0) × hw）；chunk 内按 UB chunk 再细分：
 *   - case1（dkPerUbChunk == 1）：切 cin（cinPerUbChunk < AlignB(cin,k0)），dk 逐片；
 *   - case2（dkPerUbChunk > 1）：cin 完整，切 dk（dkPerUbChunk < dk_sub）；
 *   两者互斥——“要么切 cin、要么切 dk，不同时切”。
 *
 * 搬入/转置/搬出（UB 一次放 dkPerUbChunk 片）：
 *   - 源 NCDHW [n][cin][dk][hw]，搬入 srcStride=(kd-1)*hw 收拢 ci；in 半区 [cout][dk][cin][rowElems]，
 *     (n,dk) 组步长 = effCoverCnt = ceil(coverCnt/16)*16（尾 chunk ragged 行补零占位，防转置组跨组边界）；
 *   - 转置统一 16 通道组 + repeat 遍历行内 DB（repeatTimes = m、srcRepStride = 1 DB，无 j-loop、无跨组批）：
 *     fp16 一组一 c1 单发；fp32 一组两 c1、dstList 交错路由把指令按 pos 交织的输出拆到两个连续 c1 区；
 *     int8 一组半 c1 两发（pos 低/高半），srcHighHalf = pos 半、dstHighHalf = 通道组槽位，1B 统一 uint8 位平面；
 *   - 搬出不分档：转置输出统一 [c1][rowElems pos][k0 ch] 连续布局，一次 DataCopyPad 搬整个 (n,dk)
 *     （块尾 pos pad 行由 srcStride 跳过；fp32 尾 chunk 越界零 c1 由 curC1Cnt 截断不搬）；5HD 落盘
 *     [n][dk][c1][hw][c0] 紧凑（dk 最外层，与 FZ-3D k1 顺序 dk→c1→hw 一致，GM 无 pad 行——AIC Nd2Nz
 *     是稠密转换，pad 行会使 k1 序列错位）。
 *
 * 循环/同步协议（V 外循环 = R = CeilDiv(kd, dk_sub)）：
 *   V 只转 R 次（每 chunk 一次，无空转轮）；C 用运行时计数器 weight5hdLoadCount，前 R 次载入同步、之后不再同步；
 *   credit = 2：V 首两次不 WaitFlag，C 后两次不 CrossCoreSetFlag（回执门控 s < R && s+2 < R）；
 *   vec 全核 barrier 用 mode-0，CV 同步用 mode-2（id 按 chunk 奇偶双向复用 BASE+{0,1}，READY/RECEIPT 同 id）；host
 * 满核启动（SetBlockDim(aicoreNum)），blockIdx ≥ numBlocks 的空核 AIV 照常转换并参与 barrier，但跳过与配对 AIC 的
 * mode-2 交互（无 READY 接收方/无回执）。
 */

#ifndef CONV3D_V2_WEIGHT_5HD_IMPL_H
#define CONV3D_V2_WEIGHT_5HD_IMPL_H

#include "conv3d_v2_config.h"
#include "conv3d_v2_util.h"
#include "conv3d_v2_instr.h"
#include "../conv3d_v2_tiling_data.h"
#include <type_traits>

namespace Conv3dFunc {
using namespace ConvFunc;
using namespace conv;

// mode-2 轮同步（V->C 就绪与 C->V 回执）：CV 同步通道基址，避开本地事件池 0-7 与框架保留段 11-14，
// 按 chunkIdx 奇偶双向复用两个 id（BASE+0/BASE+1，与 conv2d_v2 同款）——READY 与 RECEIPT 同 id 严格
// Set->Wait 交替配对，credit 2 下 pending <= 2；固定单 id 时 V 连续两轮的 READY Set 会在 C 消费前撞车
constexpr uint16_t WEIGHT_5HD_SYNC_MODE = 2;
constexpr uint16_t WEIGHT_5HD_SYNC_ID_BASE = 9;
// mode-0 全 AIV barrier 固定 id（仅 AIV 侧使用）
constexpr uint16_t WEIGHT_5HD_BARRIER_ID = 8;
// 5HD 转置组宽：TransDataTo5HD 每次处理 16 源通道行（host 侧 conv3d_v2_api_tiling.h 有同名常量）
constexpr uint64_t WEIGHT_5HD_TRANS_CHN = 16;
// DataBlock 32 字节：TransDataTo5HD src/dstRepStride 与 DataCopyPad stride 的计数单位
constexpr uint64_t WEIGHT_5HD_DB_BYTES = 32;

// 尾块收敛：本次实际处理量 = min(step, total - offset)；窗口越过有效范围（offset ≥ total）时收 0
__aicore__ inline uint64_t CalcTailSize(uint64_t step, uint64_t total, uint64_t offset)
{
    if (offset >= total) {
        return 0;
    }
    return step < (total - offset) ? step : (total - offset);
}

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

        // ---- K 方向（cin × kd）切分，双形态（全局 K 序 = dk→c1→hw，与 GM 5HD 布局、AIC 的 K 线性消费一致）----
        // case2（kBL1 ≥ cinAlign×hw）：chunk = 整数个 dk 片、cin 完整（dk 对齐结构）。
        // case1（kBL1 < cinAlign×hw）：chunk = 单个 dk 片内的连续 ci 段（子 d 片；pass（cinPerUbChunk）
        //   16 对齐、段内步进不劈转置组，段尾 ragged 行由 effCoverCnt 补零占位兜住）。
        // 两形态下 chunk 的 K 段在全 K 序均为连续 [chunk×kBL1, (chunk+1)×kBL1)，AIC 侧 K 线性消费无感。
        // dkPerChunk_：一个 chunk 覆盖的深度片数（case2 = kBL1/(cinAlign×hw)；case1 恒 1）；
        // dkStart_：本 chunk 深度起点；dkChunk_：实际深度片数（尾 chunk 收窄）
        // dkPerUbChunk_   ：一个 UB chunk 切几个 dk 片；cinPerUbChunk_：一个 UB chunk 切几个 cin 通道
        //   反解 bUbKStep = cinPerUbChunk_ × dkPerUbChunk_（基准 = 16 对齐的完整 cin：host 搜索的 cinSplit 一律
        //   16 对齐——fp32 下若按 k0=8 基准反解，bUbKStep 会被错误拆分）：dkPerUbChunk_==1 → 切 cin；>1 → 切 kd（cin
        //   完整）
        // ciStart_/ciSpan_：chunk 覆盖的 ci 段起点/宽度（case2 = 0/cinAlign；case1 = 段内定位/尾 chunk 收窄）
        // cinUbChunks_  ：chunk 内 ci 段方向几个 UB chunk；dkUbChunks_：chunk 内 dk 方向几个 UB chunk（CeilDiv
        // 兜住尾块）
        const uint64_t cinAlign = AlignB(static_cast<uint64_t>(td->cin), static_cast<uint64_t>(k0));
        cinAlign_ = cinAlign;
        const uint64_t transdata5hdCinAlign = AlignB(static_cast<uint64_t>(td->cin),
                                              k0 > WEIGHT_5HD_TRANS_CHN ? k0 : WEIGHT_5HD_TRANS_CHN);
        dkPerUbChunk_ = CeilDiv(static_cast<uint64_t>(td->bUbKStep), transdata5hdCinAlign);
        cinPerUbChunk_ = static_cast<uint64_t>(td->bUbKStep) / dkPerUbChunk_;
        const uint64_t rowsPerSlice = cinAlign * hw;
        if (static_cast<uint64_t>(td->kBL1) >= rowsPerSlice) {
            // case2：dk 对齐 chunk
            dkPerChunk_ = static_cast<uint64_t>(td->kBL1) / rowsPerSlice;
            dkStart_ = chunk * dkPerChunk_;
            dkChunk_ = CalcTailSize(dkPerChunk_, kd_, dkStart_);
            ciStart_ = 0;
            ciSpan_ = cinAlign;
            cinUbChunks_ = CeilDiv(cinAlign, cinPerUbChunk_);
        } else {
            // case1：子 d 片 chunk——本 chunk 的 K 段 [chunk×kBL1, ...) 反解为 (dk, ci 段)
            dkStart_ = (chunk * static_cast<uint64_t>(td->kBL1)) / rowsPerSlice;
            ciStart_ = ((chunk * static_cast<uint64_t>(td->kBL1)) % rowsPerSlice) / hw;
            const uint64_t ciSpanFull = static_cast<uint64_t>(td->kBL1) / hw;
            ciSpan_ = (ciStart_ + ciSpanFull > cinAlign) ? (cinAlign - ciStart_) : ciSpanFull; // 尾 chunk 收窄
            dkPerChunk_ = 1;
            dkChunk_ = 1;
            cinUbChunks_ = CeilDiv(ciSpan_, cinPerUbChunk_);
        }
        dkUbChunks_ = CeilDiv(dkChunk_, dkPerUbChunk_);

        const uint64_t aivIdx = self_->ctx.weight5hdAivIdx;
        const uint64_t aivNum = self_->ctx.weight5hdAivNum;
        // 分核（与 conv2d_v2 同款向上取整）：每核步长 = CeilDiv(cout, aivNum)，前面的核均分到整步长；
        // 尾部核 nStart_ 越过 cout 时 nCnt_ = 0（空核无转换负载，仅参与 barrier/通知）
        const uint64_t cout = static_cast<uint64_t>(td->cout);
        const uint64_t nStep = CeilDiv(cout, aivNum);
        nStart_ = aivIdx * nStep;
        nCnt_ = (nStart_ >= cout) ? 0 : (nStep < (cout - nStart_) ? nStep : (cout - nStart_));
        bUbNStep_ = td->bUbNStep;

        inTensor_ = self_->ctx.ndUbBuf.template Get<typename Intf::WeightT>();
        outTensor_ = self_->ctx.nzUbBuf.template Get<typename Intf::WeightT>();

        // 搬入：源 NCDHW 布局 [n][cin][dk][hw]，固定 dk 时相邻 cin 通道间隔 kd*hw 个元素。
        // blockLen=hw（一块 = 一个 cin 通道的一行）；blockCount 在 CopyIn 里动态设为"真实通道数 readCnt"；
        // srcStride=(kd-1)*hw 是相邻块之间的空隙（src=GM → 单位=字节）：把源上间隔 kd*hw 的离散 cin 行，收拢成 UB
        // 里连续的 c1。
        copyInParams_.blockLen = static_cast<uint32_t>(hw * dtype);
        copyInParams_.srcStride = static_cast<int64_t>((kd_ - 1U) * hw * dtype);
        copyInParams_.dstStride = 0;
        padParams_.isPad = true;
        padParams_.rightPadding = static_cast<uint8_t>((alignHwByte - hw * dtype) / dtype);
        padParams_.paddingValue = 0;

        // 搬出（不分档预置）：blockLen 单位=字节。
        copyOutParams_.blockLen = static_cast<uint32_t>(hw * k0 * dtype);
        // srcStride/dstStride 均为"前一块尾 → 后一块头"的空隙，UB 侧单位=DataBlock(32B)、GM 侧单位=字节：
        // 源 UB out 半区每个 c1 tile 占 k0*rowElems 元素，其中 [hw, rowElems) 是转置产出的 pos pad 行，空隙即 pad 部分；
        // 目的 GM 5HD [n][dk][c1][hw][c0] c1 tile 紧密排列，空隙 = 0。
        copyOutParams_.srcStride = static_cast<int64_t>((rowElems_ - hw) * k0 * dtype / WEIGHT_5HD_DB_BYTES);
        copyOutParams_.dstStride = 0;

        evVToMte2_ = static_cast<event_t>(self_->ctx.pipe.FetchEventID(HardEvent::V_MTE2));
        evMte2ToV_ = static_cast<event_t>(self_->ctx.pipe.FetchEventID(HardEvent::MTE2_V));
        evVToMte3_ = static_cast<event_t>(self_->ctx.pipe.FetchEventID(HardEvent::V_MTE3));
    }

    // 搬入一个 UB chunk（curCoutChunk 个 cout × readCnt 个真实 cin 通道 × curDkChunk 个 dk 片）到 in 半区
    // [cout][dk][cin][rowElems]。readCnt 按真实 cin 收窄（唯一保留真实口径的读取量，防 GM 越界读）；
    // 组步长按 effCoverCnt = ceil(coverCnt/16)*16 排布（fp32 尾组补零凑满 16 行的额外行也占位，
    // 下一 (n,dk) 组基址按 effCoverCnt 步进才不与补零行/下一组重叠，保证转置组不跨 (n,dk) 边界）。
    __aicore__ inline void CopyIn(uint64_t nBase, uint64_t curCoutChunk, uint64_t cinBase, uint64_t readCnt,
                                  uint64_t effCoverCnt, uint64_t curDkChunk, uint64_t kdBase)
    {
        const Ops::NN::Conv3dV2::Conv3DV2TilingDataV2* td = self_->ctx.convTilingData;
        const uint64_t hw = td->kh * td->kw;
        copyInParams_.blockCount = static_cast<uint16_t>(readCnt);
        for (uint64_t nLocal = 0; nLocal < curCoutChunk; ++nLocal) {
            const uint64_t n = nBase + nLocal;
            for (uint64_t dkLocal = 0; dkLocal < curDkChunk; ++dkLocal) {
                const uint64_t dk = kdBase + dkLocal;
                // 搬入一个 (n,dk) 片：目的地址按 effCoverCnt 步进（为补零行留位，UB 布局 [cout][dk][cin][rowElems]），
                // 源地址按真实 cin 定位 NCDHW [n][cin][dk][hw]（n*cin + cinBase 通道起点、kd_+dk 深度片、hw 行首），
                // blockCount=readCnt 只搬真实通道防 GM 越界；[readCnt,effCoverCnt) 行由 CopyIn 前的 ZeroUbChunk 预刷
                // 0。
                DataCopyPad(inTensor_[((nLocal * curDkChunk + dkLocal) * effCoverCnt) * rowElems_],
                            self_->ctx.bgm[((n * td->cin + cinBase) * kd_ + dk) * hw], copyInParams_, padParams_);
            }
        }
    }

    // 刷 0 本 UB chunk 的 in-half 区域 [curCoutChunk][curDkChunk][effCoverCnt][rowElems]（V pipe，CopyIn 之前）：
    // in-half 逐 chunk 复用、VecInit 不做初始刷零，每轮整块清零后真实行由 CopyIn 覆写，
    // [readCnt, effCoverCnt) 行恒为 0（残行补零的 ZeroPadTail 不再需要）。调用方在刷 0 前以
    // PipeBarrier<PIPE_V> 等上一轮转置读完 in-half（V-to-V 显式同步），刷 0 完成经 V_MTE2 事件
    // 同步后 CopyIn 才复写。hifloat8/fp8 家族仅支持指针操作（无标量 float 语义），1 字节 dtype
    // 统一走 uint8 位平面视图刷 0（字节清零对各 float 格式均等价于 0 值填充）。
    __aicore__ inline void ZeroUbChunk(uint64_t curCoutChunk, uint64_t effCoverCnt, uint64_t curDkChunk)
    {
        const uint64_t elems = curCoutChunk * curDkChunk * effCoverCnt * rowElems_;
        if constexpr (Intf::sizeOfWeight == 1) {
            LocalTensor<uint8_t> inBytes = self_->ctx.ndUbBuf.template Get<uint8_t>();
            Duplicate<uint8_t>(inBytes, 0, elems);
        } else {
            Duplicate<typename Intf::WeightT>(inTensor_, 0, elems);
        }
    }

    // 转置一个 UB chunk。分档调度：
    // - 2B/4B（k0=16/8）：16 通道一组（fp16=1 c1/组，fp32=2 c1/组交织），按组批（≤255），j-loop 处理行内多 DB。
    // - 1B（k0=32）：半 c1 一调用，4m 象限 (chHalf,j,h) 拼一个 c1，同参跨 c1 批。
    // effCoverCnt = ceil(coverCnt/16)*16（fp32 尾块 coverCnt 非 16 倍数时补零凑满；其余档 = coverCnt）：
    // in-half 每 (n,dk) 组的行步长（CopyIn 同口径），保证 16 行转置组不跨 (n,dk) 边界。
    // 转置统一 16 通道组 + repeat 遍历行内 DB：repeatTimes = m（每行 DB 数，tiling 保证 ≤255）、
    // srcRepStride = 1 DB（每 repeat 16 条源地址同时步进 1 个 DB），组循环显式（不做跨组批）。
    // 三档差异：
    // - 16bit（k0=16）：组 = 1 个 c1，1 次调用，dstRepStride = 16 DB；
    // - 32bit（k0=8）：组 = 2 个连续 c1，dstList 交错路由把指令按 pos 交织的输出 DB 拆到两个连续 c1 区，
    //   1 次调用，dstRepStride = 8 DB；
    // - 8bit（k0=32）：组 = 半个 c1，每 16 通道组 2 次调用（pos 低/高半），srcHighHalf = pos 半、
    //   dstHighHalf = 通道组槽位（组 A 低半、组 B 高半），dstRepStride = 32 DB；1B 统一 uint8 位平面。
    // out-half 布局统一 [c1][rowElems pos][k0 ch] 连续，CopyOut 整块搬不分档。
    __aicore__ inline void TransTo5HD(uint64_t curCoutChunk, uint64_t effCoverCnt, uint64_t curDkChunk)
    {
        const uint64_t k0 = Intf::k0;
        const uint64_t repeatTimes = rowElems_ / (32U / Intf::sizeOfWeight);  // m = 每行 DB 数
        const uint64_t transCntPerNd = effCoverCnt / WEIGHT_5HD_TRANS_CHN;
        // 官方语义（atlasascendc_api_07_0200）：repeatTimes==1 时源/目的有效起始位置 = 列表起始 +
        // src/dstRepStride——stride 非 0 会把读写整体偏移 stride×DB（曾致源偏 1 DB、目的偏一个组宽，
        // 每 (n,dk) 组首槽永不落盘）；repeatTimes>1 时首 repeat 落列表起始、后续 repeat 才步进 stride。
        // 故 m==1 时两 stride 必须置 0。
        const bool singleRepeat = (repeatTimes == 1U);
        const uint32_t srcStride = singleRepeat ? 0U : 1U;
        for (uint64_t nLocal = 0; nLocal < curCoutChunk; ++nLocal) {
            for (uint64_t dkLocal = 0; dkLocal < curDkChunk; ++dkLocal) {
                // in/out 半区每 (n,dk) 组同尺寸（effCoverCnt×rowElems），同一基址步进
                const uint64_t ndBase = (nLocal * curDkChunk + dkLocal) * effCoverCnt * rowElems_;
                for (uint64_t g = 0; g < transCntPerNd; ++g) {
                    const uint64_t srcBase = ndBase + g * WEIGHT_5HD_TRANS_CHN * rowElems_;   // 本组 16 通道行首（in-half）
                    TransDataTo5HDParams transParams;
                    transParams.repeatTimes = static_cast<uint8_t>(repeatTimes);
                    transParams.srcRepStride = srcStride;
                    transParams.srcHighHalf = false;
                    transParams.dstHighHalf = false;
                    uint64_t srcList[WEIGHT_5HD_TRANS_CHN];
                    uint64_t dstList[WEIGHT_5HD_TRANS_CHN];
                    for (uint64_t i = 0; i < WEIGHT_5HD_TRANS_CHN; ++i) {
                        srcList[i] = static_cast<uint64_t>(inTensor_[srcBase + i * rowElems_].GetPhyAddr());
                    }
                    if constexpr (Intf::sizeOfWeight == 4) {
                        // 32bit：16 行 = c1_a 8 通道 + c1_b 8 通道；指令输出行 k 的两个 DB = [a 8ch | b 8ch]
                        // 按 pos 交织，dstList 偶数条路由到 c1_a 的 pos 行、奇数条到 c1_b——写完即两个连续 c1 块
                        transParams.dstRepStride = singleRepeat ? 0 : 8;
                        const uint64_t c1aBase = ndBase + g * 2U * rowElems_ * k0;
                        const uint64_t c1bBase = c1aBase + rowElems_ * k0;
                        for (uint64_t i = 0; i < 8U; ++i) {
                            dstList[i * 2] = static_cast<uint64_t>(outTensor_[c1aBase + i * k0].GetPhyAddr());
                            dstList[i * 2 + 1] = static_cast<uint64_t>(outTensor_[c1bBase + i * k0].GetPhyAddr());
                        }
                        TransDataTo5HD<typename Intf::WeightT>(dstList, srcList, transParams);
                    } else if constexpr (Intf::sizeOfWeight == 1) {
                        // 8bit：组 = 半个 c1（c1 = 32 通道），2 次调用拼本组的全部 pos（低半 + 高半）；
                        // dstHighHalf = 组槽位（组 A 写目的 DB 低半、组 B 写高半），组内两次调用不变
                        transParams.dstRepStride = singleRepeat ? 0 : 32;
                        transParams.dstHighHalf = ((g & 1U) == 1U);
                        const uint64_t c1Base = ndBase + (g / 2U) * rowElems_ * k0;
                        for (uint64_t posHalf = 0; posHalf < 2U; ++posHalf) {
                            transParams.srcHighHalf = (posHalf == 1U);
                            for (uint64_t i = 0; i < WEIGHT_5HD_TRANS_CHN; ++i) {
                                dstList[i] = static_cast<uint64_t>(
                                    outTensor_[c1Base + (posHalf * WEIGHT_5HD_TRANS_CHN + i) * k0].GetPhyAddr());
                            }
                            TransDataTo5HD<uint8_t>(dstList, srcList, transParams);
                        }
                    } else {
                        // 16bit：组 = 1 个 c1，1 次调用
                        transParams.dstRepStride = singleRepeat ? 0 : 16;
                        const uint64_t c1Base = ndBase + g * rowElems_ * k0;
                        for (uint64_t i = 0; i < WEIGHT_5HD_TRANS_CHN; ++i) {
                            dstList[i] = static_cast<uint64_t>(outTensor_[c1Base + i * k0].GetPhyAddr());
                        }
                        TransDataTo5HD<typename Intf::WeightT>(dstList, srcList, transParams);
                    }
                }
            }
        }
    }

    // 搬出一个 UB chunk：把 out 半区写回 GM 5HD [n][dk][c1][hw][c0]，不分档（转置输出统一 [c1][rowElems pos][k0 ch]
    // 连续布局）。dav_9201 实现核对：blockLen 单位=字节；srcStride/dstStride 单位看操作数位置——
    // UB 侧=DataBlock(32B) 数、GM 侧=字节；间隔=前块尾到后块头。
    // 一次 DataCopyPad 搬整个 (n,dk) 片（curC1Cnt 个 c1 tile）：块尾 pos pad 行被 srcStride 跳过、块背靠背、
    // GM c1 紧凑。curC1Cnt 按真实覆盖口径（coverCnt/k0）收敛——fp32 尾 chunk 16 对齐补出的越界零 c1
    // （超出 c1Total，GM 无位置、AIC 永不读）自动截断不搬；out 半区 (n,dk) 组步长仍按 effCoverCnt
    // （ragged 尾 chunk 的 out 区域含越界零 c1 槽位，比 curC1Cnt×k0 大）。
    // 注：UB→GM 的 ExtParams 搬出只有 DataCopyPad 重载（无同名 DataCopy）。
    __aicore__ inline void CopyOut(uint64_t nBase, uint64_t curCoutChunk, uint64_t cinBase, uint64_t curC1Cnt,
                                   uint64_t curDkChunk, uint64_t kdBase, uint64_t effCoverCnt)
    {
        const Ops::NN::Conv3dV2::Conv3DV2TilingDataV2* td = self_->ctx.convTilingData;
        const uint64_t hw = td->kh * td->kw;
        const uint64_t k0 = Intf::k0;
        const uint64_t c1Total = CeilDiv(static_cast<uint64_t>(td->cin), k0); // 原 cin/k0 为 floor，尾 c1 在 GM 无位置
        copyOutParams_.blockCount = static_cast<uint16_t>(curC1Cnt);
        for (uint64_t nLocal = 0; nLocal < curCoutChunk; ++nLocal) {
            const uint64_t n = nBase + nLocal;
            for (uint64_t dkLocal = 0; dkLocal < curDkChunk; ++dkLocal) {
                const uint64_t dk = kdBase + dkLocal;
                DataCopyPad(self_->ctx.weight5HDGM[((n * kd_ + dk) * c1Total + (cinBase / k0)) * hw * k0],
                            outTensor_[((nLocal * curDkChunk + dkLocal) * effCoverCnt) * rowElems_], copyOutParams_);
            }
        }
    }

    // 供 ConvertChunk 循环直接读的调度量
    uint64_t kd_ = 0;
    uint64_t dkPerChunk_ = 0;    // 一个 chunk 的深度片数
    uint64_t dkStart_ = 0;       // 本 chunk 的深度起点
    uint64_t dkChunk_ = 0;       // 本 chunk 的实际深度片数（尾 chunk 收窄）
    uint64_t dkPerUbChunk_ = 0;  // 一个 UB chunk 的深度片数（= bUbKStep 反解）
    uint64_t cinPerUbChunk_ = 0; // 一个 UB chunk 的 cin 通道数（= bUbKStep 反解）
    uint64_t cinUbChunks_ = 0; // chunk 内 ci 段方向 UB chunk 数（case2 覆盖完整 cin，case1 覆盖 ciSpan_ 段）
    uint64_t dkUbChunks_ = 0; // chunk 内 dk 方向 UB chunk 数（CeilDiv 兜住尾块）
    uint64_t ciStart_ = 0; // 本 chunk 覆盖的 ci 段起点（case2 恒 0；case1 = K 段在 dk 片内的通道偏移）
    uint64_t ciSpan_ = 0; // 本 chunk 覆盖的 ci 段宽度（case2 = cinAlign_；case1 = 段宽，尾 chunk 收窄）
    uint64_t cinAlign_ = 0; // cin 对齐到 k0 的通道数（尾块覆盖范围/补零的基准）
    uint64_t nStart_ = 0;   // 本 AIV 的 cout 窗口起点
    uint64_t nCnt_ = 0;     // 本 AIV 的 cout 窗口大小
    uint64_t bUbNStep_ = 0; // 一个 UB chunk 的 cout 批数（host 搜出）
    event_t evVToMte2_ = static_cast<event_t>(0);
    event_t evMte2ToV_ = static_cast<event_t>(0);
    event_t evVToMte3_ = static_cast<event_t>(0);

private:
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

        // 分核：host 在 5HD 模式 SetBlockDim(aicoreNum) 满核启动，960 1:1（VEC_NUM==1）下 AIV 数 = GetBlockNum()
        // （与 conv2d_v2 的 MakeCfg 同款接口）；GetBlockIdx() 0..blockNum-1 唯一，各转 cout 的 1/aivNum 段。
        // bUbNStep 是"核内 UB chunk 的 cout 批数"，与分核无关。
        self->ctx.weight5hdAivNum = static_cast<uint64_t>(GetBlockNum());
        self->ctx.weight5hdAivIdx = static_cast<uint64_t>(GetBlockIdx());

        // in/out 半区：一个 UB chunk（dkPerUbChunk 片）的数据 = bUbNStep(cout) × cinPerUbChunk(通道) × dkPerUbChunk(片)
        // × rowElems
        const uint64_t hw = td->kh * td->kw;
        const uint64_t alignHwByte = AlignB(hw * Intf::sizeOfWeight, 32U);
        const uint64_t rowElems = alignHwByte / Intf::sizeOfWeight;
        // 反解基准 = 16 对齐的完整 cin（host 搜索的 cinSplit 一律 16 对齐；fp32 下按 k0=8 基准会错误拆分）
        const uint64_t transdata5hdCinAlign = AlignB(static_cast<uint64_t>(td->cin),
                                                     Intf::k0 > WEIGHT_5HD_TRANS_CHN ? Intf::k0
                                                                                     : WEIGHT_5HD_TRANS_CHN);
        const uint64_t dkPerUbChunk = CeilDiv(static_cast<uint64_t>(td->bUbKStep), transdata5hdCinAlign);
        const uint64_t cinPerUbChunk = static_cast<uint64_t>(td->bUbKStep) / dkPerUbChunk;
        // UB 半区一次放 dkPerUbChunk 片：[cout][dk][cin][rowElems]，故 = bUbNStep × cinPerUbChunk × dkPerUbChunk ×
        // rowElems
        // （cinPerUbChunk 恒 16 对齐；尾 chunk 的 ragged 行数由 ConvertChunk 的 effCoverCnt 收敛，不超本预算）
        const uint64_t ubElems = td->bUbNStep * cinPerUbChunk * dkPerUbChunk * rowElems;
        self->ctx.pipe.InitBuffer(self->ctx.ndUbBuf, ubElems * Intf::sizeOfWeight);
        self->ctx.pipe.InitBuffer(self->ctx.nzUbBuf, ubElems * Intf::sizeOfWeight);
    }

    __aicore__ inline void BindGm(const GlobalTensor<typename Intf::WeightT>& srcGm,
                                  const GlobalTensor<typename Intf::WeightT>& dstGm)
    {
        (void)srcGm;
        (void)dstGm;
        return;
    }

    // ---------------- [AIV] 主循环：次数 = R ----------------
    __aicore__ inline bool Weight5HDVecImpl(Intf* self)
    {
        const Ops::NN::Conv3dV2::Conv3DV2TilingDataV2* td = self->ctx.convTilingData;
        // 实核判定：本 block 在 conv 的分块结构内有计算任务（mDim 即 hoDim 的别名，两种模式同积）。
        // host 在 5HD 模式 SetBlockDim(aicoreNum) 满核启动：实核 block 的 AIV 转换自己的 cout 份额、参与
        // mode-0 全核 barrier 后向配对 AIC 发 READY；空核 block 的 AIV 仍转换份额并参与 barrier，但跳过
        // 与配对 AIC 的 mode-2 交互（不发 READY，也无 RECEIPT 可等，等了必死锁）。空核 AIC 侧由
        // BL1SyncLoad 入口门控不装载（实测 950 上空核 AIC 也会进入装载路径）。
        const uint64_t numBlocks = static_cast<uint64_t>(td->batchDim) * td->doDim * td->hoDim * td->nDim *
                                   td->groupDim;
        uint64_t aivBlock = static_cast<uint64_t>(GetBlockIdx());
        const bool isRealCore = aivBlock < numBlocks;
        for (uint64_t chunk = 0; chunk < self->ctx.weight5hdChunkNum; ++chunk) {
            // credit = 2：V 首两次不等；第 chunk 轮等第 chunk-2 次装载的回执（同奇偶复用 id，仅实核——
            // 空核无配对 AIC 装载）
            if (chunk >= 2U && isRealCore) {
                CrossCoreWaitFlag<WEIGHT_5HD_SYNC_MODE>(WEIGHT_5HD_SYNC_ID_BASE + (chunk & 1U));
            }
            // 真实转换该 chunk（空核也转换自己的 cout 份额——满核均分）
            Weight5HDConvertChunk(self, chunk);
            // mode-0 全核 barrier：等 launch 内全部 AIV 的 5HD MTE3 落盘后再通知 cube（空核必须参与）
            CrossCoreSetFlag<0, PIPE_MTE3>(WEIGHT_5HD_BARRIER_ID);
            CrossCoreWaitFlag<0>(WEIGHT_5HD_BARRIER_ID);
            // 通知本 block AIC（mode-2，按 chunk 奇偶选 id）：空核无配对 AIC 等待，不发
            if (isRealCore) {
                CrossCoreSetFlag<WEIGHT_5HD_SYNC_MODE, PIPE_MTE3>(WEIGHT_5HD_SYNC_ID_BASE + (chunk & 1U));
            }
        }
        return false;
    }

    // ---------------- [AIC] BL1 装载同步 ----------------
    // 每次装载：前 R 次等本 block AIV 本轮通知（全核 barrier 后 Set，按装载计数奇偶选 id——同步段内
    // 第 s 次装载即第 s 个 chunk）；之后数据已在 GM，直接读。
    __aicore__ inline void BL1WaitReady(Intf* self)
    {
        if (self->ctx.weight5hdLoadCount < self->ctx.weight5hdChunkNum) {
            CrossCoreWaitFlag<WEIGHT_5HD_SYNC_MODE, PIPE_MTE2>(WEIGHT_5HD_SYNC_ID_BASE +
                                                               (self->ctx.weight5hdLoadCount & 1U));
        }
    }

    // 本次 Nd2Nz 已读出 GM 5HD 区域：条件回执（credit=2，回执门控 s < R && s+2 < R；回执 id 按装载计数
    // 奇偶，被 V 侧第 s+2 个 chunk 的 Wait 消费——同奇偶）+ 载入计数++
    __aicore__ inline void BL1ReadDone(Intf* self)
    {
        if (self->ctx.weight5hdLoadCount + 2U < self->ctx.weight5hdChunkNum) {
            CrossCoreSetFlag<WEIGHT_5HD_SYNC_MODE, PIPE_MTE2>(WEIGHT_5HD_SYNC_ID_BASE +
                                                              (self->ctx.weight5hdLoadCount & 1U));
        }
        self->ctx.weight5hdLoadCount++;
    }

    // queueBL1 TQue 路径（common LoadBL1BaseModule 的 weight5HDFlag 分支调用，接口与 conv2d_v2 对齐）：
    // 等 AIV → Nd2Nz → EnQue → 回执
    __aicore__ inline void BL1SyncLoad(Intf* self, uint64_t kBL1Iter, uint64_t nBL1Iter)
    {
        // conv 空核（blockIdx ≥ numBlocks）：无计算任务、不消费 BL1——不 Alloc/不等 READY/不 EnQue，
        // 否则 EnQue 残留会挂收尾（实测 950 上空核 AIC 也会进入本函数；960 空核不应到达此处，门控为兜底）
        const Ops::NN::Conv3dV2::Conv3DV2TilingDataV2* td = self->ctx.convTilingData;
        const uint64_t numBlocks = static_cast<uint64_t>(td->batchDim) * td->doDim * td->hoDim * td->nDim *
                                   td->groupDim;
        if (static_cast<uint64_t>(GetBlockIdx()) >= numBlocks) {
            return;
        }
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
        const uint64_t cin = self->ctx.convTilingData->cin; // 真实 cin（仅 CopyIn 读取量用；覆盖范围按本 chunk 的
                                                            // ciSpan_，case2 恒 = cinAlign_）

        // 三层循环：cout 批（最外层，每批 bUbNStep 个 cout）→ dk 方向 UB chunk → cin 方向 UB chunk。
        // dk 外置：固定 (n,dk) 后连续扫 c1 块，CopyOut 目的地址在 dk 切片内连续（5HD 落盘局部性好）。
        // 单个 UB chunk 的负载 = curCoutChunk 个 cout × 一个 cin 块（effCoverCnt 通道）× 一个 dk 块（curDkChunk 片）。
        for (uint64_t nLocal = 0; nLocal < convertTools_.nCnt_; nLocal += convertTools_.bUbNStep_) {
            // nBase：本批 cout 起点；curCoutChunk：本批实际 cout 数（尾批收窄，≤ bUbNStep_）
            const uint64_t nBase = convertTools_.nStart_ + nLocal;
            const uint64_t curCoutChunk = CalcTailSize(convertTools_.bUbNStep_, convertTools_.nCnt_, nLocal);

            for (uint64_t kdLocal = 0; kdLocal < convertTools_.dkUbChunks_; ++kdLocal) {
                // kdBase：当前 dk 方向 UB chunk 的起始深度片号（= chunk 深度起点 + 块偏移）；curDkChunk：该 UB chunk
                // 实际深度片数（尾块收窄，≤ dkPerUbChunk_）
                const uint64_t kdBase = convertTools_.dkStart_ + kdLocal * convertTools_.dkPerUbChunk_;
                const uint64_t curDkChunk = CalcTailSize(convertTools_.dkPerUbChunk_, convertTools_.dkChunk_,
                                                         kdLocal * convertTools_.dkPerUbChunk_);

                for (uint64_t cinLocal = 0; cinLocal < convertTools_.cinUbChunks_; ++cinLocal) {
                    // cinBase：当前 cin 方向 UB chunk 的起始通道号（case2 从 0 切完整 cin；case1 从本 chunk
                    // 的 ci 段起点 ciStart_ 切——全局通道口径，CopyIn 源/CopyOut 目的据此定位）。
                    // coverCnt：转置/写出覆盖的通道数（按本 chunk 的 ciSpan_ 收窄，恒为 k0 倍数——尾块用补零通道补满
                    // c1）； readCnt：CopyIn 实际读取的真实通道数（唯一保留真实 cin 口径的地方，防 GM 越界读）。
                    const uint64_t cinBase = convertTools_.ciStart_ + cinLocal * convertTools_.cinPerUbChunk_;
                    const uint64_t coverCnt = CalcTailSize(convertTools_.cinPerUbChunk_, convertTools_.ciSpan_,
                                                           cinLocal * convertTools_.cinPerUbChunk_);
                    const uint64_t readCnt = CalcTailSize(convertTools_.cinPerUbChunk_, cin, cinBase);
                    // effCoverCnt = ceil(coverCnt/16)*16：fp32 尾组不足 2 个 c1 时凑满 16 行（假 b 半区全零、
                    // 不落 GM）；fp16（k0=16）/int8（k0=32）下 coverCnt 本就是 16/32 倍数，恒等。
                    // in-half (n,dk) 组步长、补零范围、转置组数、out-half 组定位（fp32）四者统一用该口径。
                    const uint64_t effCoverCnt = (coverCnt + 15U) / 16U * 16U;
                    const uint64_t curC1Cnt = coverCnt / k0; // 真实 c1 数（coverCnt 是 k0 倍数），整除无截断

                    // 一个 UB chunk（curCoutChunk 个 cout × 一个 cin 块 × 一个 dk 块）四段流水：刷 0 → 搬入 → 转置 →
                    // 搬出。 V-to-V 同步：PipeBarrier 显式等上一轮转置读完 in-half 后才刷 0 覆写； V_MTE2 事件同步后
                    // CopyIn 才复写真实行
                    PipeBarrier<PIPE_V>();
                    convertTools_.ZeroUbChunk(curCoutChunk, effCoverCnt, curDkChunk);
                    SetFlag<HardEvent::V_MTE2>(convertTools_.evVToMte2_);
                    WaitFlag<HardEvent::V_MTE2>(convertTools_.evVToMte2_);
                    convertTools_.CopyIn(nBase, curCoutChunk, cinBase, readCnt, effCoverCnt, curDkChunk, kdBase);

                    SetFlag<HardEvent::MTE2_V>(convertTools_.evMte2ToV_);
                    WaitFlag<HardEvent::MTE2_V>(convertTools_.evMte2ToV_);
                    convertTools_.TransTo5HD(curCoutChunk, effCoverCnt, curDkChunk);

                    SetFlag<HardEvent::V_MTE3>(convertTools_.evVToMte3_);
                    WaitFlag<HardEvent::V_MTE3>(convertTools_.evVToMte3_);
                    convertTools_.CopyOut(nBase, curCoutChunk, cinBase, curC1Cnt, curDkChunk, kdBase, effCoverCnt);
                }
            }
        }
    }
};

} // namespace Conv3dFunc

#endif // CONV3D_V2_WEIGHT_5HD_IMPL_H
