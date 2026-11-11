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
 * \brief Weight 5HD 数据通路（唯一实现文件，主路径与 full_mn 特化 kernel 共用）：
 *        全量 NCHW weight --MTE2--> UB(ndTensor) --TransDataTo5HD--> UB(nzTensor) --MTE3--> GM workspace
 *        5HD 区域；全部 aivNum 个 AIV 按 cout 轴 ceil 均分，KB 轮（每轮一个 kBL1 chunk）转换，
 *        每轮 mode-0 全 AIV barrier 后 mode-2 通知配对 AIC；c >= 2 的轮先等回执（双 eventId 奇偶
 *        交替、双向复用、信用量 2）。
 *
 * 结构说明：
 *  - Weight5HDVecTools<WeightT>：与宿主解耦的 AIV 转换载体（主路径与 full_mn 共用；full_mn 无法
 *    构造主路径的 Conv2dIntf，故以参数包驱动）；
 *  - Weight5HDProcessTools<Intf>：主路径包装（Conv2dIntf ctx 取参 + AIC 侧 BL1 同步装载）；
 *  - RunWeight5HDVec：full_mn 场景 AIV 入口（局部 TPipe + TBuf 构造转换载体）。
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
constexpr uint16_t WEIGHT_5HD_SYNC_MODE = 2;
// TransDataTo5HD 地址列表固定长度（与 dtype 无关）、repeat 间目的步距（DataBlock）
constexpr uint64_t WEIGHT_5HD_ADDR_LIST_SIZE = 16;
constexpr uint16_t WEIGHT_5HD_DST_REP_STRIDE = 16;

// 转换参数包（由宿主从各自 tiling 结构填充；主路径 Conv2DTilingData 与 full_mn 精简结构的
// cin/cout 同为全局未除 groups 值）
template <typename WeightT>
struct Weight5HDCfg {
    uint64_t cin = 0;          // 全局 NCHW cin（MTE2 源行距）
    uint64_t coutTotal = 0;    // 全局 cout（N 轴分摊总量）
    uint64_t hw = 0;           // kh * kw
    uint64_t kBL1 = 0;         // chunk 大小（K 元素，含 hw 维）
    uint64_t singleCoreCi = 0; // KB 计算基准（groups=1 时为全局 cin）
    uint32_t bUbNStep = 0;     // 单批 cout 数（UB 容量约束）
    uint32_t bUbKStep = 0;     // 单段 cin 数（k0 对齐）
    uint64_t aivNum = 0;       // 参与 N 分摊的 AIV 总数
    uint64_t blockDim = 0;
};

/* 与宿主解耦的 AIV 转换载体（主路径 Weight5HDProcessTools 与 full_mn RunWeight5HDVec 共用）：
 * chunk 总数 = CeilDiv(AlignB(singleCoreCi, k0) * hw, kBL1)；AIC 侧回执门控同用此公式。
 */
template <typename WeightT>
class Weight5HDVecTools {
public:
    static constexpr uint32_t K0 = static_cast<uint32_t>(C0_SIZE) / static_cast<uint32_t>(sizeof(WeightT));
    static constexpr bool IS_FP32 = AscendC::IsSameType<WeightT, float>::value;
    static constexpr bool IS_HIF8 = AscendC::IsSameType<WeightT, hifloat8_t>::value;
    using Weight5HDT = typename Conditional<IS_HIF8, uint8_t, WeightT>::type;

    __aicore__ inline Weight5HDVecTools() {}

    // chunk 总数；AIC 侧回执门控（kBL1Iter + 2 < KB）同用此公式
    static __aicore__ inline uint64_t CalcKB(const Weight5HDCfg<WeightT>& cfg)
    {
        const uint64_t totalK = AlignB(cfg.singleCoreCi, static_cast<uint64_t>(K0)) * cfg.hw;
        return CeilDiv(totalK, cfg.kBL1);
    }

    // AIV 侧初始化：N 分摊（ceil 均分）、UB 分配、事件获取与预置。仅 Init 阶段调用一次。
    __aicore__ inline void Init(const Weight5HDCfg<WeightT>& cfg, TPipe& pipe, TBuf<TPosition::VECIN>& ndUbBuf,
                                TBuf<TPosition::VECOUT>& nzUbBuf, const GlobalTensor<WeightT>& srcGm,
                                const GlobalTensor<WeightT>& dstGm)
    {
        cfg_ = cfg;
        kb_ = CalcKB(cfg);
        hw_ = cfg.hw;
        alignedHW_ = AlignB(cfg.hw, static_cast<uint64_t>(K0));
        segTileNum_ = CeilDiv(static_cast<uint64_t>(cfg.bUbKStep), static_cast<uint64_t>(K0));
        ndSlotSize_ = static_cast<uint64_t>(cfg.bUbKStep) * alignedHW_; // 单 cout 单 cin 段（元素）
        nzTileElems_ = alignedHW_ * K0;                                 // 单 c1 tile（元素）
        nzSlotSize_ = segTileNum_ * nzTileElems_;

        aivIdx_ = static_cast<uint64_t>(GetBlockIdx());
        const uint64_t coutTotal = cfg.coutTotal;
        singleN_ = CeilDiv(coutTotal, cfg.aivNum);
        nBegin_ = aivIdx_ * singleN_;
        nOwn_ = (nBegin_ >= coutTotal) ? 0 : (singleN_ < (coutTotal - nBegin_) ? singleN_ : (coutTotal - nBegin_));

        // nd 整批驻留：bUbNStep 个 cout 槽位（tiling 保证 bUbNStep*bUbKStep*alignedHW*size <= ubSize/2）
        pipe.InitBuffer(ndUbBuf, static_cast<uint32_t>(cfg.bUbNStep * ndSlotSize_ * sizeof(WeightT)));
        pipe.InitBuffer(nzUbBuf, static_cast<uint32_t>(cfg.bUbNStep * nzSlotSize_ * sizeof(WeightT)));
        ndUbBuf_ = &ndUbBuf;
        nzUbBuf_ = &nzUbBuf;
        // hif8 时指令操作数为 uint8_t，GM tensor 以位等价类型重建（宿主仍传 WeightT 版，零改动）
        srcGm_.SetGlobalBuffer(reinterpret_cast<__gm__ Weight5HDT*>(srcGm.GetPhyAddr(0)), srcGm.GetSize());
        dstGm_.SetGlobalBuffer(reinterpret_cast<__gm__ Weight5HDT*>(dstGm.GetPhyAddr(0)), dstGm.GetSize());

        evV2M_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
        evM2V_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
        evV2M3_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
        evM32M_ = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));
    }

    // 晚绑定 GM 张量：主路径的桥接（SetWeight/SetWeight5HD）发生在 conv.Init 之后，Init 时的按值
    // 捕获为空张量（地址 0）——MTE 访问即报 invalid GM address；桥接完成后由 SetWeight5HD 回填。
    // conv3d 为访问时读 ctx（晚绑定，同语义）；full_mn 的局部张量在 Init 前已就绪，不经过本接口。
    __aicore__ inline void BindGm(const GlobalTensor<WeightT>& srcGm, const GlobalTensor<WeightT>& dstGm)
    {
        srcGm_.SetGlobalBuffer(reinterpret_cast<__gm__ Weight5HDT*>(srcGm.GetPhyAddr(0)), srcGm.GetSize());
        dstGm_.SetGlobalBuffer(reinterpret_cast<__gm__ Weight5HDT*>(dstGm.GetPhyAddr(0)), dstGm.GetSize());
    }

    // AIV 主循环：轮数 = KB，每轮真实转换一个 chunk（空闲核仅参与 barrier 与通知）
    __aicore__ inline void RunVec()
    {
        for (uint64_t c = 0; c < kb_; c++) {
            if (c >= 2U) {
                CrossCoreWaitFlag<WEIGHT_5HD_SYNC_MODE, PIPE_MTE2>(WEIGHT_5HD_SYNC_ID_BASE + (c & 1));
            }
            if (nOwn_ > 0U) {
                ConvertChunk(c);
            }
            // 全 AIV barrier：本 chunk 全部 MTE3 写出落盘后才通知配对 AIC
            CrossCoreSetFlag<0, PIPE_MTE3>(WEIGHT_5HD_BARRIER_ID);
            CrossCoreWaitFlag<0, PIPE_MTE3>(WEIGHT_5HD_BARRIER_ID);
            if (aivIdx_ < cfg_.blockDim) {
                CrossCoreSetFlag<WEIGHT_5HD_SYNC_MODE, PIPE_MTE3>(WEIGHT_5HD_SYNC_ID_BASE + (c & 1));
            }
        }
    }

private:
    /* 单 chunk 转换：本 AIV 的 cout 份额 × chunk 的 cin 范围
     * cin 段（bUbKStep 粒度，尾段 curCin）外层 × N 批（bUbNStep 粒度，尾批 curN）内层
     */
    __aicore__ inline void ConvertChunk(uint64_t chunk)
    {
        const uint64_t cinPerChunk = cfg_.kBL1 / hw_;
        const uint64_t c1PerChunk = cinPerChunk / K0;
        const uint64_t alignCin = AlignB(cfg_.singleCoreCi, static_cast<uint64_t>(K0));
        const uint64_t chunkCin = cinPerChunk < (alignCin - chunk * cinPerChunk) ? cinPerChunk :
                                                                                   (alignCin - chunk * cinPerChunk);
        const uint64_t c1Base = chunk * c1PerChunk;
        const uint64_t ciLoops = CeilDiv(chunkCin, static_cast<uint64_t>(cfg_.bUbKStep));
        const uint64_t nLoops = CeilDiv(nOwn_, static_cast<uint64_t>(cfg_.bUbNStep));
        for (uint64_t nl = 0; nl < nLoops; nl++) {
            const uint64_t curN = (cfg_.bUbNStep < (nOwn_ - nl * cfg_.bUbNStep)) ?
                                      cfg_.bUbNStep :
                                      (nOwn_ - nl * cfg_.bUbNStep); // 尾批 cout（盒内 N 尾块）
            const uint64_t nBase = nBegin_ + nl * cfg_.bUbNStep;
            for (uint64_t ci = 0; ci < ciLoops; ci++) {
                const uint64_t curCin = (cfg_.bUbKStep < (chunkCin - ci * cfg_.bUbKStep)) ?
                                            cfg_.bUbKStep :
                                            (chunkCin - ci * cfg_.bUbKStep); // 尾段 cin（盒内 cin 尾块）
                const uint64_t kLocal = (c1Base + ci * (static_cast<uint64_t>(cfg_.bUbKStep) / K0)) * hw_ * K0;
                ConvertBatch(nBase, curN, kLocal, curCin);
            }
        }
    }

    /* 批处理：nd 整批驻留（nCnt 个 cout 槽位）+ nz 双槽流水
     * ① MTE2 批发射：逐 cout 搬入各自槽位（每块 = 一个 cin 通道的 hw 元素，Normal 模式 32B 补齐 → 行宽 alignedHW）
     * ② V + MTE3 逐 cout：nz 槽先 Duplicate 刷 0（兜底未写区域）→ TransDataTo5HD 三形态 + tileCnt 个 tile 一次写出
     */
    __aicore__ inline void ConvertBatch(uint64_t nBase, uint64_t nCnt, uint64_t kLocal, uint64_t cinCnt)
    {
        // hif8 不被 DataCopyPad/TransDataTo5HD 支持，指令操作数统一用位等价的 uint8_t（其余 dtype 原类型）
        LocalTensor<Weight5HDT> nd = ndUbBuf_->template Get<Weight5HDT>();
        LocalTensor<Weight5HDT> nz = nzUbBuf_->template Get<Weight5HDT>();
        uint64_t tileCnt = CeilDiv(cinCnt, static_cast<uint64_t>(K0)); // 本段 c1 tile 数

        // V-to-V 显式同步：TransDataTo5HD 在 950 上异步执行，覆写 nd/nz 前须等上一批转置读完（对齐 conv3d 已验证结构）
        PipeBarrier<PIPE_V>();
        // 槽级预刷 0（V 写 nd）；V_MTE2 握手置于刷零之后，保证刷零完成后 MTE2 才装载
        Duplicate(nd, static_cast<Weight5HDT>(0), static_cast<int32_t>(cfg_.bUbNStep * ndSlotSize_));
        SetFlag<HardEvent::V_MTE2>(evV2M_);
        WaitFlag<HardEvent::V_MTE2>(evV2M_);
        DataCopyExtParams copyInParams;
        // 装载行数收窄为真实通道数（kLocal = 通道起点 × hw_），防 cin 非 K0 对齐时末 cout 越过 NCHW 边界；
        // [readCnt, cinCnt) 的 pad 通道行由预刷 0 覆盖（对齐 conv3d 的 readCnt 模式）
        const uint64_t chStart = kLocal / hw_;
        const uint64_t cinRemain = cfg_.cin > chStart ? cfg_.cin - chStart : 0;
        const uint64_t readCnt = cinRemain < cinCnt ? cinRemain : cinCnt;
        copyInParams.blockCount = static_cast<uint16_t>(readCnt); // 真实通道行数
        copyInParams.blockLen = static_cast<uint32_t>(hw_ * sizeof(Weight5HDT));
        copyInParams.srcStride = 0; // NCHW 内 cin 行连续（字节）
        copyInParams.dstStride = 0; // UB 行紧密 → 行宽 alignedHW（DB）
        DataCopyPadExtParams<Weight5HDT> padParams{false, 0, 0, 0};
        if (readCnt > 0) {
            for (uint64_t i = 0; i < nCnt; i++) {
                uint64_t srcBase = (nBase + i) * cfg_.cin * hw_ + kLocal;
                DataCopyPad(nd[i * ndSlotSize_], srcGm_[srcBase], copyInParams, padParams);
            }
        }

        // 等 GM->UB 搬完及 UB->GM 搬完才能转换
        SetFlag<HardEvent::MTE2_V>(evM2V_);
        WaitFlag<HardEvent::MTE2_V>(evM2V_);
        for (uint64_t i = 0; i < nCnt; i++) {
            TransTile(nd[i * ndSlotSize_], nz[i * nzSlotSize_], tileCnt);
        }

        // 等 TransTile 完搬回 GM
        SetFlag<HardEvent::V_MTE3>(evV2M3_);
        WaitFlag<HardEvent::V_MTE3>(evV2M3_);
        DataCopyExtParams copyOutParams;
        copyOutParams.blockCount = static_cast<uint16_t>(tileCnt); // c1 tile 数（按 cinCnt 传会 K0 倍越界读）
        copyOutParams.blockLen = static_cast<uint32_t>(hw_ * K0 * sizeof(Weight5HDT));
        copyOutParams.srcStride = (alignedHW_ - hw_) * K0 * sizeof(Weight5HDT) / 32; // DB，跳 pad 行
        copyOutParams.dstStride = 0;
        for (uint64_t i = 0; i < nCnt; i++) {
            const uint64_t dstBase = (nBase + i) * CeilDiv(cfg_.cin, static_cast<uint64_t>(K0)) * hw_ * K0 + kLocal;
            DataCopyPad(dstGm_[dstBase], nz[i * nzSlotSize_], copyOutParams);
        }
        SetFlag<HardEvent::MTE3_MTE2>(evM32M_);
        WaitFlag<HardEvent::MTE3_MTE2>(evM32M_);
    }

    /* TransDataTo5HD：nd 槽（[cinCnt 行][alignedHW]）→ nz 槽（[tileCnt=c1 tile 数][alignedHW][k0]）
     * 统一 rt = alignedHW/k0、srcRepStride = 1、dstRepStride = 16（rt == 1 时置 0）；地址列表固定 16 个。
     * fp16/bf16：每 (cout, c1) 一次调用；
     * hif8(k0=32)：每 (cout, c1) 两次调用（ch0-15 低半部 + ch16-31 高半部，srcHighHalf 恒 false）；
     * fp32(k0=8)：每 (cout, c1 对 = 16 通道) 一次调用，dstList 拆分指向相邻两个 c1 的 tile，
     *             尾单 c1 时奇数位指向槽末 scratch tile（MTE3 输出不包含）。
     */
    __aicore__ inline void TransTile(LocalTensor<Weight5HDT> nd, LocalTensor<Weight5HDT> nz, uint64_t tileCnt)
    {
        TransDataTo5HDParams transParams;
        transParams.srcHighHalf = false;
        transParams.dstHighHalf = false;
        transParams.repeatTimes = static_cast<uint16_t>(alignedHW_ / K0);
        transParams.srcRepStride = transParams.repeatTimes > 1U ? 1 : 0;
        transParams.dstRepStride = transParams.repeatTimes > 1U ? WEIGHT_5HD_DST_REP_STRIDE : 0;

        uint64_t srcList[WEIGHT_5HD_ADDR_LIST_SIZE];
        uint64_t dstList[WEIGHT_5HD_ADDR_LIST_SIZE];
        if constexpr (IS_HIF8) {
            // TransDataTo5HD 不支持 hifloat8_t，以位等价的 uint8_t 调用（b8 模式转置为纯数据重排，位级等价；
            // srcHighHalf/dstHighHalf 官方仅支持 int8_t/uint8_t，Weight5HDT=uint8_t 后配置合法）。
            // 每次调用转 16 通道，ch0-15 写 tile 低半部、ch16-31 写高半部，合成 [alignedHW][k0=32] tile
            for (uint64_t c1 = 0; c1 < tileCnt; c1++) {
                const uint64_t dstTile = c1 * nzTileElems_;
                for (uint64_t i = 0; i < WEIGHT_5HD_ADDR_LIST_SIZE; i++) {
                    dstList[i] = static_cast<uint64_t>(nz[dstTile + i * K0].GetPhyAddr());
                    srcList[i] = static_cast<uint64_t>(nd[(c1 * K0 + i) * alignedHW_].GetPhyAddr());
                }
                TransDataTo5HD<Weight5HDT>(dstList, srcList, transParams);
                for (uint64_t i = 0; i < WEIGHT_5HD_ADDR_LIST_SIZE; i++) {
                    srcList[i] = static_cast<uint64_t>(
                        nd[(c1 * K0 + WEIGHT_5HD_ADDR_LIST_SIZE + i) * alignedHW_].GetPhyAddr());
                }
                transParams.srcHighHalf = true;
                transParams.dstHighHalf = true;
                TransDataTo5HD<Weight5HDT>(dstList, srcList, transParams);
                transParams.srcHighHalf = false;
                transParams.dstHighHalf = false;
            }
        } else if constexpr (IS_FP32) {
            // b32 单次调用输出 C0=16（2 个 conv-c1）；dstList 拆分到相邻两个 c1 的 tile
            transParams.dstRepStride = transParams.repeatTimes > 1U ? 8 : 0;
            const uint64_t c1Pairs = CeilDiv(tileCnt, 2U);
            const uint64_t scratchTile = segTileNum_ * nzTileElems_; // 槽末 scratch（尾单 c1 用）
            for (uint64_t p = 0; p < c1Pairs; p++) {
                const uint64_t c1A = p * 2U;
                const uint64_t c1B = c1A + 1U;
                for (uint64_t j = 0; j < WEIGHT_5HD_ADDR_LIST_SIZE / 2; j++) {
                    dstList[2 * j] = static_cast<uint64_t>(nz[c1A * nzTileElems_ + j * K0].GetPhyAddr());
                    dstList[2 * j + 1] = c1B < tileCnt ?
                                             static_cast<uint64_t>(nz[c1B * nzTileElems_ + j * K0].GetPhyAddr()) :
                                             static_cast<uint64_t>(nz[scratchTile + j * K0].GetPhyAddr());
                }
                for (uint64_t i = 0; i < WEIGHT_5HD_ADDR_LIST_SIZE; i++) {
                    srcList[i] = static_cast<uint64_t>(
                        nd[(p * WEIGHT_5HD_ADDR_LIST_SIZE + i) * alignedHW_].GetPhyAddr());
                }
                TransDataTo5HD<Weight5HDT>(dstList, srcList, transParams);
            }
        } else {
            for (uint64_t c1 = 0; c1 < tileCnt; c1++) {
                const uint64_t dstTile = c1 * nzTileElems_;
                for (uint64_t i = 0; i < WEIGHT_5HD_ADDR_LIST_SIZE; i++) {
                    srcList[i] = static_cast<uint64_t>(nd[(c1 * K0 + i) * alignedHW_].GetPhyAddr());
                    dstList[i] = static_cast<uint64_t>(nz[dstTile + i * K0].GetPhyAddr());
                }
                TransDataTo5HD<Weight5HDT>(dstList, srcList, transParams);
            }
        }
    }

    Weight5HDCfg<WeightT> cfg_;
    TBuf<TPosition::VECIN>* ndUbBuf_ = nullptr;
    TBuf<TPosition::VECOUT>* nzUbBuf_ = nullptr;
    GlobalTensor<Weight5HDT> srcGm_; // 指令操作数类型（hif8 → uint8_t）
    GlobalTensor<Weight5HDT> dstGm_;

    // 分摊与循环参数
    uint64_t aivIdx_ = 0;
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
    event_t evV2M_ = static_cast<event_t>(0);  // V_MTE2
    event_t evM2V_ = static_cast<event_t>(0);  // MTE2_V
    event_t evV2M3_ = static_cast<event_t>(0); // V_MTE3
    event_t evM32M_ = static_cast<event_t>(0); // MTE3_MTE2
};

template <class Intf>
class Weight5HDProcessTools {
public:
    __aicore__ inline Weight5HDProcessTools() {}

    // ---------------- [AIC] Init 阶段 ----------------
    // 计算 chunk 总数 KB（vec 主循环轮数 = 首访回执门控 c + 2 < KB），供 BL1SyncLoad 使用；首访计数清零
    __aicore__ inline void Weight5HDAicInit(Intf* self)
    {
        kb_ = MakeCfg(self).kb_;
        loadedChunkCnt_ = 0;
    }

    // 晚绑定转发：Init 时捕获的 ctx.bgm/weight5HDRootGM 为空（桥接在后），由 SetWeight5HD 回填有效地址
    __aicore__ inline void BindGm(const GlobalTensor<typename Intf::WeightT>& srcGm,
                                  const GlobalTensor<typename Intf::WeightT>& dstGm)
    {
        core_.BindGm(srcGm, dstGm);
    }

    // ---------------- [AIV] Init 阶段（仅 Init 调用一次，SetSingleOutputShape 不重入） ----------------
    __aicore__ inline void Weight5HDVecInit(Intf* self)
    {
        // 转换源复用 ctx.bgm（5HD 场景下 filterGm 在 InitBufferCommon 被覆盖为无偏移全量基址，经 SetWeight 桥接）
        core_.Init(MakeCfg(self), self->ctx.pipe, self->ctx.ndUbBuf, self->ctx.nzUbBuf, self->ctx.bgm,
                   self->ctx.weight5HDRootGM);
    }

    // ---------------- [AIV] 主循环：轮数 = KB，每轮真实转换一个 chunk ----------------
    __aicore__ inline bool Weight5HDVecImpl(Intf* self)
    {
        core_.RunVec();
        return false; // AIV 提前结束，cube 继续计算
    }

    // ---------------- [AIC] BL1 同步装载（LoadBL1BaseModule 的 5HD 分支，TQue 路径） ----------------
    // 首访判定以已装载计数为准：骨架保证每个 AIC 上 BL1SyncLoad 的前 KB 次调用 kBL1Iter 严格按
    // 0..KB-1 升序、每 chunk 恰好一次（首遍 pass 时所有外层迭代器为 0，k-loop 逐 chunk 装载），
    // 故 kBL1Iter >= loadedChunkCnt_ 即该 chunk 尚未装载过。
    // 首访装载：Wait(AIV ready) -> Nd2Nz GM5HD -> L1 -> Set(回执，仅 kBL1Iter+2 < KB 时)；
    // 重访装载：AIV 已将该 chunk 全量转换写入 workspace，直接 Nd2Nz，不同步。EnQue 在本函数内完成。
    __aicore__ inline void BL1SyncLoad(Intf* self, uint64_t kBL1Iter, uint64_t nBL1Iter)
    {
        self->ctx.bl1 = self->ctx.queueBL1.template AllocTensor<typename Intf::WeightT>();
        if (kBL1Iter >= loadedChunkCnt_) {
            CrossCoreWaitFlag<WEIGHT_5HD_SYNC_MODE, PIPE_MTE2>(WEIGHT_5HD_SYNC_ID_BASE + (kBL1Iter & 1));
            self->ctx.loadBL1Ins.LoadBL1From5HD(kBL1Iter, nBL1Iter);
            if (kBL1Iter + 2U < kb_) {
                CrossCoreSetFlag<WEIGHT_5HD_SYNC_MODE, PIPE_MTE2>(WEIGHT_5HD_SYNC_ID_BASE + (kBL1Iter & 1));
            }
            loadedChunkCnt_ = kBL1Iter + 1; // 饱和于 kb_；写成赋值可对首遍偶发跳载自校正
        } else {
            self->ctx.loadBL1Ins.LoadBL1From5HD(kBL1Iter, nBL1Iter);
        }
        self->ctx.queueBL1.template EnQue(self->ctx.bl1);
    }

private:
    // Weight5HDCfg + kb_ 的透传载体（避免 Init/Calc 分离两次计算）
    // 注意：需定义在 MakeCfg 之前——成员函数的返回类型在声明点查找，不享受 complete-class context 延迟
    struct Weight5HDCfgWrapper : public Weight5HDCfg<typename Intf::WeightT> {
        uint64_t kb_ = 0;
    };

    // 从 tiling 构造核心参数包；kb_ 顺带填充（CalcKB 与核心内同公式）
    __aicore__ inline Weight5HDCfgWrapper MakeCfg(const Intf* self)
    {
        Weight5HDCfgWrapper cfg;
        cfg.cin = self->ctx.convTilingData->cin;
        cfg.coutTotal = self->ctx.convTilingData->orgCo;
        cfg.hw = self->ctx.convTilingData->kernelHxkernelW;
        cfg.kBL1 = self->ctx.convTilingData->kBL1;
        cfg.singleCoreCi = self->ctx.convTilingData->singleCoreCi;
        cfg.bUbNStep = self->ctx.convTilingData->bUbNStep;
        cfg.bUbKStep = self->ctx.convTilingData->bUbKStep;
        cfg.aivNum = static_cast<uint64_t>(GetBlockNum());
        cfg.blockDim = static_cast<uint64_t>(self->ctx.convTilingData->batchDim * self->ctx.convTilingData->hoDim *
                                             self->ctx.convTilingData->nDim);
        cfg.kb_ = Weight5HDVecTools<typename Intf::WeightT>::CalcKB(cfg);
        return cfg;
    }

    Weight5HDVecTools<typename Intf::WeightT> core_;
    uint64_t kb_ = 0;
    uint64_t loadedChunkCnt_ = 0; // 已首访装载的 chunk 数（仅 AIC 侧 BL1SyncLoad 维护，饱和于 kb_）
};

// full_mn 特化场景 AIV 入口：局部 TPipe + TBuf 构造转换载体，执行 KB 轮全量 NCHW→5HD 转换写
// workspace。AIC 侧 pipeline 按段信用同步消费 5HD 区域（full_mn 每段装载即首访，无重访判定）。
template <typename WeightT, typename TilingData>
__aicore__ inline void RunWeight5HDVec(const TilingData& tiling, GM_ADDR filter, GM_ADDR workspace)
{
    TPipe pipe;
    TBuf<TPosition::VECIN> ndUbBuf;
    TBuf<TPosition::VECOUT> nzUbBuf;
    GlobalTensor<WeightT> srcGm;
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ WeightT*>(filter));
    GlobalTensor<WeightT> dstGm;
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ WeightT*>(workspace));

    Weight5HDCfg<WeightT> cfg;
    cfg.cin = tiling.cin;
    cfg.coutTotal = tiling.cout;
    cfg.hw = static_cast<uint64_t>(tiling.kh) * tiling.kw;
    cfg.kBL1 = tiling.kBL1;
    cfg.singleCoreCi = tiling.singleCoreCi;
    cfg.bUbNStep = tiling.bUbNStep;
    cfg.bUbKStep = tiling.bUbKStep;
    cfg.aivNum = static_cast<uint64_t>(GetBlockNum());
    cfg.blockDim = static_cast<uint64_t>(tiling.batchDim * tiling.nDim * tiling.hoDim);

    Weight5HDVecTools<WeightT> tools;
    tools.Init(cfg, pipe, ndUbBuf, nzUbBuf, srcGm, dstGm);
    tools.RunVec();
}

} // namespace Conv2dFunc

#endif // CONV2D_V2_WEIGHT_5HD_IMPL_H
