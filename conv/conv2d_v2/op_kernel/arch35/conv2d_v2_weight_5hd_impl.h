/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms of the Mulan PSL v2.
 */

/*!
 * \file conv2d_v2_weight_5hd_impl.h
 * \brief Weight 5HD 数据通路（M 模式 + NCHW weight）：
 *        [AIV] GM NCHW weight --MTE2--> UB --TransDataTo5HD--> 5HD tile --MTE3--> GM workspace 5HD 区域，
 *              全部 64 个 AIV 按 N(COUT) 方向分摊，每轮转换完整 N 的一个 kBL1 chunk；
 *        [AIC] CrossCoreWaitFlag 等本组 2 个 AIV 的本轮通知（全核 barrier 后发出 → 全 N 已落盘），
 *              MTE1 Nd2Nz 从 GM 5HD 区域搬运本 block 的 n 窗口到 L1 BL1（FZ 契约布局）。
 *
 * 同步协议（flag 方案，参考 mix12_multiround_sync，信用量 2）：
 *   AIV 统一主循环每轮 s（roundId = s&1）：循环次数 = cube BL1 装载次数 S，fullload（kBL1 ==
 *   整个 K，cube 每 nBL1 pass 单装载）由 Weight5HDIterUpdate 跳过 l12l0 层并入同一循环：
 *     [s>=2] CrossCoreWaitFlag<2>(roundId)      等 AIC 第 s-2 次装载回执（同 id 双向）
 *     chunk == nextChunk 时真实转换（否则空转，数据已在 GM），真实轮做全核 mode-0 barrier
 *     CrossCoreSetFlag<2, PIPE_MTE3>(roundId)   通知本 block AIC（两个 subblock 都 Set）
 *   AIC 每次 BL1 装载 s：
 *     CrossCoreWaitFlag<2, PIPE_MTE2>(roundId)  聚合本组 2 个 AIV 的本轮 Set
 *     Nd2Nz GM 5HD -> L1 BL1
 *     [s+2 < S] CrossCoreSetFlag<2, PIPE_MTE2>(roundId)   回执（AIC 侧 Wait/Set 统一挂
 *                                              PIPE_MTE2）：回执仅被 AIV 第 s+2 轮的 Wait 消费，
 *                                              最后两次装载不发、S < 2（fullload 单轮）全程不发，
 *                                              Set/Wait 严格 1:1 配对无残留（见 BL1ReadDone）
 *   S 由 AIC 侧 Weight5HDCalcLoopTimes 逐轮镜像骨架数出（Init / SetSingleOutputShape 阶段）；
 *   L0/L1 嵌套重访的 chunk 不再转换但仍发送通知。
 *
 * vector 只感知 kBL1：每轮通道数 = kBL1 / (kh*kw)，c1 tile 数 = kBL1 / (kh*kw*k0)。
 * 5HD 区域布局（GM workspace 用户区起始，永不覆写）：
 *   addr(n, c1, hw, c0) = ((n * C1total + c1) * HW + hw) * C0 + c0，C1total = CIN / k0。
 *
 * 调试结论（2026-09-23 ~ 09-28，详见 conv2d_v2_nchw_weight_5hd_debug_*.md）：
 *   - workspace 参数即用户区起始（OFFSET=0，E20~E23 边界探测确证）；
 *   - FmapPreload + BL1 fullload + MIX 挂死（22 日缺陷 #2），5HD 必须走 ReduceKPreload；
 *   - 回执精确配对门控（BL1ReadDone）：AIV 仅第 s+2 轮 Wait 消费第 s 次装载的回执，最后两次
 *     装载不发、S < 2 时全程不发（2026-10-09 合并 fullload 分支后由装载计数判定，取代原
 *     kBL1 < totalK 判定，消除末尾残留未配对 pending）；
 *   - 09-24 的"flag 通路失效 / barrier × 5HD 路径挂死"两次收敛均为设备环境劣化所致的伪根因
 *     （error-95 硬件异常后同步 fabric 状态污染，仅设备重启可清）；干净窗口下本协议 3/3 PASS
 *     精度 100%（09-28 验收）。硬件异常后须重启设备再归因。
 */

#ifndef CONV2D_V2_WEIGHT_5HD_IMPL_H
#define CONV2D_V2_WEIGHT_5HD_IMPL_H

#include "conv2d_v2_config.h"
#include "conv2d_v2_util.h"
#include "conv2d_v2_instr.h"

namespace Conv2dFunc {
using namespace ConvFunc;
using namespace conv;

// mode-2 轮同步（V->C 就绪与 C->V 回执，同 id 严格 Set->Wait 交替配对，信用量 2 下 pending <= 2）
// flag id 槽位规则（mix12 实测）：本地 HardEvent（FetchEventID 池 0-7）与跨核 mode-0/mode-2 共享
// 16 槽，11-14 框架保留。取 9/10 避开本地池与保留段。
constexpr uint16_t WEIGHT_5HD_SYNC_MODE = 2;
constexpr uint16_t WEIGHT_5HD_READY_ID = 9;
constexpr uint16_t WEIGHT_5HD_RECEIPT_ID = 10;
// mode-0 全 AIV barrier 固定 id（仅 AIV 侧使用；AIV 本地事件只用槽 0，取 8 避开）
constexpr uint16_t WEIGHT_5HD_BARRIER_ID = 8;
// 单次 TransDataTo5HD 的 repeatTimes 上限（按批转换，批内地址列表固定 + repStride 步进）
constexpr uint64_t WEIGHT_5HD_C1_PER_BATCH = 8;
// 5HD 区域在 workspace 中的偏移：kernel 的 workspace 参数即用户区起始（E20~E23 边界探测确证，
// 16MB 系统保留区已由 runtime 在传参时剥离），5HD 区直接从参数起始写入。
constexpr uint64_t WEIGHT_5HD_WS_OFFSET = 0;

template <class Intf>
class Weight5HDProcessTools {
public:
    __aicore__ inline Weight5HDProcessTools() {}

    // ---------------- [AIV] 初始化 ----------------
    __aicore__ inline void Weight5HDVecInit(Intf* self)
    {
        self->ctx.singleCoreCi = self->ctx.convTilingData->singleCoreCi;
        self->ctx.singleCoreCo = self->ctx.convTilingData->singleCoreCo;
        // M 模式迭代骨架所需的维度值（同 WeightUbTransVecInit）
        self->ctx.singleCoreM = self->ctx.convTilingData->singleCoreHo;
        self->ctx.mAL1 = self->ctx.convTilingData->hoL1;
        self->ctx.mL0 = self->ctx.convTilingData->hoL0;

        // 迭代骨架（复用 WeightUbTrans 已验证的装载序列推导；bUbKStep/bUbNStep 仅作模式标记，>0 即可）
        self->ctx.weightUbProcessTools.WeightUbTransInitKValue(self);
        self->ctx.weightUbProcessTools.WeightUbTransInitNValue(self);
        self->ctx.weightUbProcessTools.WeightUbTransInitIterValue(self);
        self->ctx.weightUbProcessTools.WeightUbTransCalcBL1LoadTimes(self);

        // N 方向分摊：launch 内全部 AIV（GetBlockIdx() = 0..2N-1）均分 COUT
        self->ctx.weight5hdAivIdx = static_cast<uint64_t>(GetBlockIdx());
        uint64_t blockDim = static_cast<uint64_t>(self->ctx.convTilingData->batchDim) *
                            self->ctx.convTilingData->hoDim * self->ctx.convTilingData->nDim *
                            self->ctx.convTilingData->groupDim;
        self->ctx.weight5hdAivNum = blockDim * VEC_NUM;

        // 转换 UB 缓冲（复用 ndUbBuf/nzUbBuf）：单批 WEIGHT_5HD_C1_PER_BATCH 个 c1 tile，in/out 各一块
        uint32_t ubSize = static_cast<uint32_t>(WEIGHT_5HD_C1_PER_BATCH * Intf::k0 * Intf::k0 * Intf::sizeOfWeight);
        self->ctx.pipe.InitBuffer(self->ctx.ndUbBuf, ubSize);
        self->ctx.pipe.InitBuffer(self->ctx.nzUbBuf, ubSize);

        self->ctx.weight5hdNextChunk = 0;
    }

    // ---------------- [AIV] 主循环：次数 = cube BL1 装载次数 ----------------
    // Weight5HDVecInit 已在 Init 阶段完成（含 SetSingleOutputShape 尾块重初始化后的最终值）。
    // fullload（kBL1 == 整个 K）由 Weight5HDIterUpdate 跳过 l12l0 层统一并入本循环：cube 每个
    // nBL1 pass 只装载一次，vector 首轮真实转换 + barrier，其余轮空转，每轮通知必发。
    __aicore__ inline bool Weight5HDVecImpl(Intf* self)
    {
        self->ctx.weight5hdNextChunk = 0;
        self->ctx.weightUbProcessTools.WeightUbTransIterInit(self);
        uint64_t seq = 0;
        while (Weight5HDIterUpdate(self)) {
            // 信用量 2：等 AIC 第 seq-2 次装载回执（同 id 严格交替，pending <= 1）
            if (seq >= 2U) {
                CrossCoreWaitFlag<WEIGHT_5HD_SYNC_MODE>(WEIGHT_5HD_RECEIPT_ID);
            }
        const uint64_t chunk = self->ctx.kBL1Iter;
        if (chunk == self->ctx.weight5hdNextChunk) {
                // 该 chunk 首次被需要：真实转换（全部 AIV 判定一致）
                Weight5HDConvertChunk(self, chunk);
                self->ctx.weight5hdNextChunk++;
                // 全核 barrier：本轮全部 AIV 的 5HD MTE3 写出落盘后才通知 cube（到达挂 PIPE_MTE3）
                CrossCoreSetFlag<0, PIPE_MTE3>(WEIGHT_5HD_BARRIER_ID);
                CrossCoreWaitFlag<0>(WEIGHT_5HD_BARRIER_ID);
            }
            // 空转轮（chunk 已在 GM，L0/L1 嵌套重访）：跳过转换与 barrier，通知消息必发
            CrossCoreSetFlag<WEIGHT_5HD_SYNC_MODE, PIPE_MTE3>(WEIGHT_5HD_READY_ID);
            seq++;
        }
        return false;
    }

    // ---------------- [AIC] BL1 装载同步 ----------------
    // 每次装载：等本组 2 个 AIV 的本轮通知（mode-2 聚合本组 subblock 的 Set；Set 在全核 barrier
    // 之后发出 → 该 chunk 全 N 已落盘）。Wait 挂 PIPE_MTE2：与 AIV 侧 Set 管道一致，且
    // GM→L1 Nd2Nz 走 cube MTE2 队列（dav_3510 set_mte2_nz_para，CANN 9.1.0 头文件确证），
    // 同队列保序。
    __aicore__ inline void BL1WaitReady(Intf* self)
    {
        CrossCoreWaitFlag<WEIGHT_5HD_SYNC_MODE, PIPE_MTE2>(WEIGHT_5HD_READY_ID);
    }

    // 本次 Nd2Nz 已读出 GM 5HD 区域：回执。AIV 主循环仅 seq >= 2 轮 Wait 回执（信用量 2），
    // 第 s 次装载（s = loadUB2L1Iter）的回执当且仅当 AIV 第 s+2 轮存在（s + 2 < S）才被消费：
    // 最后两次装载不发，S < 2（如 fullload 单轮）时全程不发——Set/Wait 严格 1:1 配对，无残留
    // pending。S 为主循环总轮数，由 Weight5HDCalcLoopTimes 镜像骨架数出。
    // 回执挂 PIPE_MTE2：与 Nd2Nz 同队列保序，在 Wait(9) 放行后触发（5HD 区域各 chunk 互不相交、
    // AIV 永不覆写，回执仅作信用量流控，提前触发无数据风险）。
    __aicore__ inline void BL1ReadDone(Intf* self)
    {
        const bool sendReceipt =
            static_cast<uint64_t>(self->ctx.loadUB2L1Iter) + 2 < self->ctx.weight5hdLoopTimes;
        if (sendReceipt) {
            CrossCoreSetFlag<WEIGHT_5HD_SYNC_MODE, PIPE_MTE2>(WEIGHT_5HD_RECEIPT_ID);
        }
        self->ctx.loadUB2L1Iter++;
    }

    // queueBL1 TQue 路径（LoadBL1BaseModule 调用）：等本组 2 个 AIV 的第 seq 轮通知后 Nd2Nz 到
    // 本次 Alloc 的 BL1 slot（TQue 管理 DB/单缓冲），装载后同 id 回执（PIPE_MTE2，语义见上）
    __aicore__ inline void BL1SyncLoadQueued(Intf* self, uint64_t kBL1Iter, uint64_t nBL1Iter)
    {
        self->ctx.bl1 = self->ctx.queueBL1.template AllocTensor<typename Intf::WeightT>();
        BL1WaitReady(self);
        self->ctx.loadBL1Ins.LoadBL1From5HD(kBL1Iter, nBL1Iter);
        self->ctx.queueBL1.EnQue(self->ctx.bl1);
        BL1ReadDone(self);
    }

    // ---------------- [AIC] 数出主循环总轮数 S ----------------
    // S = vector 主循环次数 = 本核 BL1 装载次数。逐轮镜像 Weight5HDVecImpl 的骨架推进（含
    // IterInit 初值、WeightUbTransUpdateNValue/UpdateLoopInner 的尾块收敛、fullload 跳过
    // l12l0 层），保证与 AIV 实际循环次数严格一致，供 BL1ReadDone 回执门控。
    // 在 Init / SetSingleOutputShape（尾块重初始化）阶段、WeightUbTransCalcBL1LoadTimes 之后
    // 调用（依赖其设置的 ddr2l1LoopKB 及 M/N/batch 方向迭代值）。
    __aicore__ inline void Weight5HDCalcLoopTimes(Intf* self)
    {
        const Conv2DTilingData* td = self->ctx.convTilingData;
        const uint64_t loopKB = self->ctx.ddr2l1LoopKB; // = maxKBL1Iter + 1，与 AIV InitKValue 同式
        const uint64_t loopN = self->ctx.ddr2l1LoopN;
        const uint64_t loopOuter =
            Intf::iterateNFirstFlag ? self->ctx.ddr2l1LoopM * self->ctx.ddr2l1LoopBatch : 1;

        // 镜像 IterInit 初值：l12l0LoopN = multiNBL1（WeightUbTransInitNValue）；
        // ddr2l1LoopTmp（NFirst 由 outerIter=0 的 UpdateLoopInner 推导，MFirst 为常数）
        uint64_t l12l0LoopN = td->multiNBL1;
        uint64_t l12l0LoopM;
        if constexpr (Intf::iterateNFirstFlag) {
            l12l0LoopM = self->ctx.maxMAL1Iter == 0 ? CeilDiv(self->ctx.mAL1Tail, self->ctx.mL0) :
                                                      self->ctx.l12l0LoopM;
        } else {
            l12l0LoopM = CeilDiv(self->ctx.singleCoreM, self->ctx.mL0) * self->ctx.ddr2l1LoopBatch;
        }
        uint64_t ddr2l1LoopInner = l12l0LoopM * l12l0LoopN;

        const bool fullLoad = Weight5HDFullLoad(self);
        uint64_t total = 0;
        bool first = true;
        uint64_t kBL1Iter = 0;
        uint64_t innerIter = 0;
        uint64_t nBL1Iter = 0;
        uint64_t outerIter = 0;
        while (true) {
            if (unlikely(first)) { // isFirstIterate：初始状态执行一次
                first = false;
                total++;
                continue;
            }

            kBL1Iter++;
            if (kBL1Iter != loopKB) {
                total++;
                continue;
            }
            kBL1Iter = 0;

            if (!fullLoad) { // fullload：l12l0 层不产生装载，跳过（与 Weight5HDIterUpdate 一致）
                innerIter++;
                if (innerIter != ddr2l1LoopInner) {
                    total++;
                    continue;
                }
                innerIter = 0;
            }

            nBL1Iter++;
            if (nBL1Iter != loopN) {
                // 镜像 WeightUbTransUpdateNValue：尾 nBL1 的 l12l0LoopN 收敛
                const uint64_t currentNBL1 =
                    nBL1Iter == self->ctx.maxNBL1Iter ? self->ctx.nBL1Tail : td->nBL1;
                l12l0LoopN = CeilDiv(currentNBL1, td->nL0);
                ddr2l1LoopInner = l12l0LoopM * l12l0LoopN;
                total++;
                continue;
            }
            nBL1Iter = 0;

            if constexpr (Intf::iterateNFirstFlag) {
                outerIter++;
                // 镜像 WeightUbTransUpdateLoopInner：尾 mAL1 的 l12l0LoopM 收敛（l12l0LoopN 维持
                // 复位前的值，与骨架行为逐位一致）
                l12l0LoopM = outerIter == self->ctx.maxMAL1Iter ?
                                 CeilDiv(self->ctx.mAL1Tail, self->ctx.mL0) : self->ctx.l12l0LoopM;
                ddr2l1LoopInner = l12l0LoopM * l12l0LoopN;
                if (outerIter != loopOuter) {
                    total++;
                    continue;
                }
            }
            break;
        }
        self->ctx.weight5hdLoopTimes = total;
    }

private:
    // BL1 fullload 判定：kBL1 覆盖整个 K。直接读 tiling（group-opt 尾块路径会覆写
    // ctx.singleCoreCi，不可靠；5HD 模式 groups==1 实际不触发，防御性保持）。
    // 两侧（AIV IterUpdate / AIC CalcLoopTimes）共用同一判定，保证循环次数一致。
    static __aicore__ inline bool Weight5HDFullLoad(const Intf* self)
    {
        return self->ctx.convTilingData->kBL1 >=
               self->ctx.convTilingData->singleCoreCi * self->ctx.convTilingData->kernelHxkernelW;
    }

    // 迭代推进：与 WeightUbTransIterUpdate 等价（bUb 步长已置整块，vecK/vecN 子循环恒为 1，
    // 去掉 vecId/pingPong 分摊门控），初始状态执行一次。fullload（kBL1 == 整个 K）时 BL1 常驻
    // L1，cube 每个 nBL1 pass 只装载一次（L0/L1 嵌套重访不重装），跳过 innerIter 层使循环
    // 次数与 cube 装载次数 1:1（kBL1Iter 恒 0，chunk 恒 0，仅首轮真实转换）。
    __aicore__ inline bool Weight5HDIterUpdate(Intf* self)
    {
        if (unlikely(self->ctx.isFirstIterate)) {
            self->ctx.isFirstIterate = false;
            return true;
        }

        self->ctx.kBL1Iter++;
        if (self->ctx.kBL1Iter != self->ctx.ddr2l1LoopKB) {
            return true;
        }
        self->ctx.kBL1Iter = 0;

        if (!Weight5HDFullLoad(self)) {
            self->ctx.innerIter++;
            if (self->ctx.innerIter != self->ctx.ddr2l1LoopInner) {
                return true;
            }
            self->ctx.innerIter = 0;
        }

        self->ctx.nBL1Iter++;
        if (self->ctx.nBL1Iter != self->ctx.ddr2l1LoopN) {
            // 进入新 nBL1 pass：尾块 l12l0LoopN / ddr2l1LoopInner 收敛
            self->ctx.weightUbProcessTools.WeightUbTransUpdateNValue(self);
            return true;
        }
        self->ctx.nBL1Iter = 0;

        if constexpr (Intf::iterateNFirstFlag) {
            self->ctx.outerIter++;
            self->ctx.weightUbProcessTools.WeightUbTransUpdateLoopInner(self);
            if (self->ctx.outerIter != self->ctx.ddr2l1LoopOuter) {
                return true;
            }
        }
        return false;
    }

    // chunk 的 c1 范围（vector 只感知 kBL1：c1PerChunk = kBL1 / (kh*kw*k0)）
    __aicore__ inline void Weight5HDChunkRange(const Intf* self, uint64_t chunk, uint64_t& c1Base,
                                               uint64_t& c1Cnt) const
    {
        const Conv2DTilingData* td = self->ctx.convTilingData;
        const uint64_t c1PerChunk = td->kBL1 / (td->kernelHxkernelW * Intf::k0);
        const uint64_t c1Total = td->cin / Intf::k0; // host 条件保证 cin % k0 == 0
        c1Base = chunk * c1PerChunk;
        c1Cnt = c1PerChunk < (c1Total - c1Base) ? c1PerChunk : (c1Total - c1Base);
    }

    // 真实转换一个 chunk：本 AIV 的 N 份额 x c1 范围，逐 (n, c1 批) 三段流水
    __aicore__ inline void Weight5HDConvertChunk(Intf* self, uint64_t chunk)
    {
        const Conv2DTilingData* td = self->ctx.convTilingData;
        const uint64_t hw = td->kernelHxkernelW;
        const uint64_t k0 = Intf::k0;
        const uint64_t cin = td->cin;
        uint64_t c1Base = 0;
        uint64_t c1Cnt = 0;
        Weight5HDChunkRange(self, chunk, c1Base, c1Cnt);

        // 本 AIV 的 N 窗口（尾数均摊）
        const uint64_t cout = td->cout;
        const uint64_t aivIdx = self->ctx.weight5hdAivIdx;
        const uint64_t aivNum = self->ctx.weight5hdAivNum;
        const uint64_t nQuot = cout / aivNum;
        const uint64_t nRem = cout % aivNum;
        const uint64_t nBegin = aivIdx * nQuot + (aivIdx < nRem ? aivIdx : nRem);
        const uint64_t nCnt = nQuot + (aivIdx < nRem ? 1U : 0U);

        LocalTensor<typename Intf::WeightT> inTensor = self->ctx.ndUbBuf.template Get<typename Intf::WeightT>();
        LocalTensor<typename Intf::WeightT> outTensor = self->ctx.nzUbBuf.template Get<typename Intf::WeightT>();

        // MTE2 32B 超读语义：blockLen=HW*sizeof(T) 向上取整到 32B，GM 块步 = blockLen（=行距），
        // UB 块步 = 32B → UB 落位 [batchCnt*16][16]；超读列转置后落入无效行，CopyOut 不写出
        DataCopyExtParams copyInParams;
        copyInParams.blockLen = static_cast<uint32_t>(hw * Intf::sizeOfWeight);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPadExtParams<typename Intf::WeightT> padParams{false, 0, 0, 0};

        // UB -> GM：TransDataTo5HD 的 tile 即 5HD [hw][c0] tile，srcStride 跳过 tile 尾 (C0-HW) 垃圾行，
        // GM 侧 dstStride=0 → tile 首尾相接（5HD 固定 n 后 c1 切片连续）
        DataCopyExtParams copyOutParams;
        copyOutParams.blockLen = static_cast<uint32_t>(hw * k0 * Intf::sizeOfWeight);
        copyOutParams.srcStride = static_cast<uint32_t>(k0 - hw);
        copyOutParams.dstStride = 0;

        for (uint64_t n = nBegin; n < nBegin + nCnt; ++n) {
            const uint64_t srcNBase = n * cin * hw;                       // NCHW: n 行基址
            const uint64_t dstNBase = n * (cin / k0) * hw * k0;           // 5HD: n 行基址
            for (uint64_t b = 0; b < c1Cnt; b += WEIGHT_5HD_C1_PER_BATCH) {
                const uint64_t batchCnt =
                    (c1Cnt - b) < WEIGHT_5HD_C1_PER_BATCH ? (c1Cnt - b) : WEIGHT_5HD_C1_PER_BATCH;
                const uint64_t c1Local = c1Base + b;

                // 等上一批 V（TransDataTo5HD）完成，MTE2 才可覆写 inTensor
                event_t eventId = static_cast<event_t>(self->ctx.pipe.FetchEventID(HardEvent::V_MTE2));
                SetFlag<HardEvent::V_MTE2>(eventId);
                WaitFlag<HardEvent::V_MTE2>(eventId);
                copyInParams.blockCount = static_cast<uint16_t>(batchCnt * k0);
                DataCopyPad(inTensor,
                            self->ctx.weight5hdFilterGM[srcNBase + c1Local * k0 * hw], copyInParams, padParams);

                // 等 MTE2 完成，V 才可读 inTensor
                eventId = static_cast<event_t>(self->ctx.pipe.FetchEventID(HardEvent::MTE2_V));
                SetFlag<HardEvent::MTE2_V>(eventId);
                WaitFlag<HardEvent::MTE2_V>(eventId);
                Weight5HDTransBatch(outTensor, inTensor, batchCnt);

                // 等 V 完成，MTE3 才可读 outTensor
                eventId = static_cast<event_t>(self->ctx.pipe.FetchEventID(HardEvent::V_MTE3));
                SetFlag<HardEvent::V_MTE3>(eventId);
                WaitFlag<HardEvent::V_MTE3>(eventId);
                copyOutParams.blockCount = static_cast<uint16_t>(batchCnt);
                DataCopyPad(self->ctx.weight5hdGM[dstNBase + c1Local * hw * k0], outTensor, copyOutParams);

                // 等 MTE3 写出落盘，下一批 V 才可覆写 outTensor
                eventId = static_cast<event_t>(self->ctx.pipe.FetchEventID(HardEvent::MTE3_MTE2));
                SetFlag<HardEvent::MTE3_MTE2>(eventId);
                WaitFlag<HardEvent::MTE3_MTE2>(eventId);
            }
        }
    }

    // 单批 TransDataTo5HD：地址列表 16 行（c0 维），repeat 间由 repStride（16 DataBlock = 256 元素）步进
    __aicore__ inline void Weight5HDTransBatch(LocalTensor<typename Intf::WeightT>& dstTile,
                                               LocalTensor<typename Intf::WeightT>& srcTile, uint64_t batchCnt)
    {
        TransDataTo5HDParams transDataParams;
        transDataParams.dstHighHalf = false;
        transDataParams.srcHighHalf = false;
        transDataParams.repeatTimes = static_cast<uint16_t>(batchCnt);
        transDataParams.dstRepStride = (batchCnt == 1U) ? 0 : 16; // 单位 DataBlock：256 元素 = 16 DB
        transDataParams.srcRepStride = (batchCnt == 1U) ? 0 : 16;

        uint64_t srcList[Intf::k0];
        uint64_t dstList[Intf::k0];
        for (uint64_t i = 0; i < Intf::k0; ++i) {
            srcList[i] = static_cast<uint64_t>(srcTile[i * Intf::k0].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(dstTile[i * Intf::k0].GetPhyAddr());
        }
        TransDataTo5HD<typename Intf::WeightT>(dstList, srcList, transDataParams);
    }
};

} // namespace Conv2dFunc

#endif // CONV2D_V2_WEIGHT_5HD_IMPL_H
