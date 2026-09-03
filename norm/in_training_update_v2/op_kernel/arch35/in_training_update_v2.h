/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file in_training_update_v2.h
 * \brief INTrainingUpdateV2 arch35（DAV_3510 RegBase AIV）Kernel。
 *
 * 迭代二交付四模板全量整合（OPTIONAL_MODE=0/1/2/3 × FLOAT16/FLOAT32）：
 *  - stats/y 两条独立任务流（DC-13：每流以 GetBlockNum() 独立计算 activeBlocks 与尾量）；
 *  - 三类运行时调度：SCH_ONE_DIM / SCH_MULTI_NDDMA / SCH_MULTI_DYNAMIC；
 *  - 逐输入 copyMode：UNUSED/LINEAR/SCALAR/NDDMA/DYNAMIC_UB_BRC；
 *  - 模式 0/2 非仿射完整操作链 d=x-mu → Muls(1)/Mul(one) → q=v+eps → Sqrt → Div →
 *    Adds(0)/Add(zero) → cast/write，禁止常量折叠单位乘/零加（DC-15）；
 *  - 模式 1/3 两遍仿射生命周期（DC-16）：第一遍 aux0=sum/aux1=square_sum/aux2=gamma，
 *    d=x-mu → a=d*gamma → q=v+eps → Sqrt → n=a/s，每个 VF chunk 的 square_sum 消费完后
 *    立即以 FP32 partial 覆盖 aux1 同一区间（只覆盖已消费区间）；整 tile 第一遍完成后
 *    aux2 才由 gamma 复用为 beta（含 dynamic 广播复用唯一 auxSrc）；第二遍 partial+beta
 *    之后才做最终 cast/write（FP16 仅此处下转一次）；
 *  - 模式 2/3 stats 历史统计更新：momentum 作用于当前统计量，aux2 依次 staging
 *    mean、variance（DESIGN §3.5）；R=1 无偏方差为 0；
 *  - 两阶段方差截断：先 GT(raw,+0) Select，再 NE(raw,raw) Select 恢复 NaN（DC-15）；
 *  - 双向完整 CastTrait（DC-17）：F16→F32 {ZERO,UNKNOWN,ZEROING,UNKNOWN}+UNPACK_B16，
 *    F32→F16 {ZERO,NO_SAT,ZEROING,CAST_RINT}+PACK_B32，显式 trait 禁止默认值。
 *
 * UB 预算（DC-18，六组基线）：x/y 双缓冲 + aux0/aux1/aux2 单缓冲复用 + reserve 4096B；
 *   OneDim: 28E+4096(F32,E=8896) / 20E+4096(F16,E=12480)；
 *   NDDMA:  28E+4096(F32,E=8896) / 20E+4096(F16,E=12416)；
 *   dynamic 另有 auxSrc(E) 并预留 Broadcast 栈头 1024B（见 tiling）：
 *   32E+4096(F32,E=7744) / 24E+4096(F16,E=10368)。workspace=0。
 *
 * ── 同核事件表（DC-19，无跨核事件、无跨调用状态）──────────────────────────
 * | 事件        | HardEvent  | Producer                          | Consumer            | 配对时机 | | eM2V        |
 * MTE2_V     | x/aux/auxSrc/reserve 的 MTE2 搬入  | V（Broadcast/VF）   | 每个搬入阶段后 Set，紧跟 Wait     | | eV2M2
 * | V_MTE2     | Broadcast 读完 auxSrc / VF 读完 aux | 下一个 MTE2 写入    | 每个 V 阶段后 Set，紧跟 Wait      | |
 * eV2M3       | V_MTE3     | VF StoreAlign（y / stats 输出）    | MTE3 DataCopyPad    | 每个计算阶段后 Set，紧跟 Wait |
 * | eM3M2       | MTE3_MTE2  | MTE3 写回 GM                       | 下一阶段的 MTE2 搬入 | 每个写回阶段后 Set，紧跟
 * Wait     |
 *
 * 执行采用 bn3_d_training_update 已验证的"逐 chunk 串行"模式：每阶段（搬入/计算/写回）
 * 之后 SetFlag 紧跟 WaitFlag，标量线程阻塞至该级流水排空后再进入下一阶段。实测在
 * ascend950 上，跨阶段延迟等待（依赖 TQue DeQue 的 V_MTE3 等待或推迟消费的 V_MTE2 标志）
 * 既出现 ~1/3 概率的 stats 数据竞争（读到后续 y 阶段 NDDMA 广播数据），也出现偶发
 * notify-wait 死锁挂起（bn3d 注释：串行化前"double-buffered + VF variant hangs on
 * ascend950"）。两遍仿射的全部阶段交接（partial 覆盖 → beta 搬入 → 第二遍）同样逐级
 * Set+Wait 排空，partial 的 V 写与第二遍的 V 读之间由 V_MTE2/MTE2_V 事件对显式分隔。
 * 事件 ID 经 GetTPipePtr()->FetchEventID() 动态获取，不预设资源数量。
 * ──────────────────────────────────────────────────────────────────────
 */
#ifndef IN_TRAINING_UPDATE_V2_ARCH35_H_
#define IN_TRAINING_UPDATE_V2_ARCH35_H_

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "in_training_update_v2_tiling_data.h"
#include "in_training_update_v2_tiling_key.h"

namespace INTrainingUpdateV2Ops {
using namespace AscendC;
// AscendC::Reg（低阶 VF API 规范命名空间），__NPU_ARCH__==3510 恒被填充（reg_compute struct_intf.h）。
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

constexpr uint32_t ITUV2_VL_FP32 = Ops::Base::GetVRegSize() / sizeof(float); // 256B / 4B = 64
constexpr uint32_t ITUV2_UB_BLOCK = Ops::Base::GetUbBlockSize();             // 32B
constexpr uint32_t ITUV2_DB_BUF = 2;                                         // x/y 双缓冲（ping-pong）
constexpr uint32_t ITUV2_RESERVE_BYTES = 4096;                               // 固定预留（标量 staging/防御）
// OneDim 标量 staging 槽位（32B 对齐，BRC_B32 分布加载要求；单位：float 元素，槽距 = ITUV2_UB_BLOCK）
constexpr uint32_t ITUV2_RSLOT_SUM = 0;
constexpr uint32_t ITUV2_RSLOT_SQSUM = ITUV2_UB_BLOCK / sizeof(float);
constexpr uint32_t ITUV2_RSLOT_GAMMA = 2 * ITUV2_UB_BLOCK / sizeof(float);
constexpr uint32_t ITUV2_RSLOT_BETA = 3 * ITUV2_UB_BLOCK / sizeof(float);
// NDDMA 5 级 loop 的维度容量（MultiCopyParams/DataCopy 模板参数，语义独立于 ITUV2_MAX_RANK）
constexpr uint32_t ITUV2_NDDMA_LOOP_LEVELS = 5;
// BroadcastTiling 数组成员容量（broadcast_utils.h）：dstShape/dstStride 为 [9]，srcStride 为 [10]
constexpr uint32_t ITUV2_BCAST_SHAPE_DIMS = 9;
constexpr uint32_t ITUV2_BCAST_SRC_STRIDE_DIMS = 10;

// 双向完整 CastTrait（DC-17，显式 trait，禁止默认 UNKNOWN trait / 字段省略）：
//   F16→F32 {ZERO,UNKNOWN,ZEROING,UNKNOWN}，配 LoadDist::DIST_UNPACK_B16；
//   F32→F16 {ZERO,NO_SAT,ZEROING,CAST_RINT}，配 StoreDist::DIST_PACK_B32。
static constexpr AscendC::Reg::CastTrait kF16ToF32 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                      AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr AscendC::Reg::CastTrait kF32ToF16 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                      AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
// 高精度除法（Reg::Div 的 precisionMode 变体，FMA 残差补偿，同仓 glu_grad/fast_gelu
// 同款）：与 spec 的 np.float32 语义对齐。默认 vdiv 在极端量级存在 1~2 ulp 误差（实测
// square_sum≈2e38 时 batch_variance 偏差 2 ulp≈2.5e30，超出精度标准 fp32 绝对误差上限
// 0.01），数学链中的 FP32 Div 显式选用该精度模式（运算顺序不变；不使用
// PRECISION_0ULP_FTZ_FALSE 完整 IEEE 包装——其内联展开触发本编译器 scbzi 立即数溢出，
// 且 --cce-long-scbz=true 已在编译命令中仍无法通过）。
static constexpr AscendC::Reg::DivSpecificMode kDivIeee = {AscendC::Reg::MaskMergeMode::ZEROING, true};

// 每块任务区间：taskCount 按 streamFormer 均分，尾量只属于第 activeBlocks-1 个有效 block（DC-13）。
__aicore__ inline void Ituv2GetStreamRange(uint64_t blockIdx, uint64_t blockNum, uint64_t taskCount,
                                           uint64_t& streamFormer, uint64_t& activeBlocks, uint64_t& start,
                                           uint64_t& count)
{
    if (taskCount == 0 || blockNum == 0) {
        streamFormer = 0;
        activeBlocks = 0;
        start = 0;
        count = 0;
        return;
    }
    if (blockNum > taskCount) {
        blockNum = taskCount;
    }
    streamFormer = (taskCount + blockNum - 1) / blockNum;
    activeBlocks = (taskCount + streamFormer - 1) / streamFormer;
    if (blockIdx >= activeBlocks) {
        start = 0;
        count = 0;
        return;
    }
    start = blockIdx * streamFormer;
    count = (blockIdx == activeBlocks - 1) ? (taskCount - (activeBlocks - 1) * streamFormer) : streamFormer;
}

// ── NaN-safe 两阶段方差截断（DC-15）───────────────────────────────────────
// raw = square_sum/R - mu*mu 之后：
//   1) GT(raw,+0) 的 mask 在 raw/+0 中 Select（有限正/Inf 取 raw，负值/-Inf/±0 归一 +0）；
//   2) NE(raw,raw) 检出 NaN 并把原始 raw Select 回来（NaN 保真）。
// 仅增加 RegTensor/MaskReg，不占 UB。
__aicore__ inline void Ituv2ClampVariance(RegTensor<float>& v, RegTensor<float>& raw, RegTensor<float>& zero,
                                          RegTensor<float>& clamped, MaskReg& active)
{
    MaskReg positiveMask;
    MaskReg nanMask;
    Compare<float, CMPMODE::GT>(positiveMask, raw, zero, active);
    Select<float>(clamped, raw, zero, positiveMask);
    Compare<float, CMPMODE::NE>(nanMask, raw, raw, active);
    Select<float>(v, raw, clamped, nanMask);
}

template <typename T_X, uint32_t OPTIONAL_MODE>
class INTrainingUpdateV2Kernel {
    static constexpr bool kAffine = (OPTIONAL_MODE == IN_TRAINING_UPDATE_V2_OPTIONAL_MODE_1 ||
                                     OPTIONAL_MODE == IN_TRAINING_UPDATE_V2_OPTIONAL_MODE_3);
    static constexpr bool kRunningState = (OPTIONAL_MODE == IN_TRAINING_UPDATE_V2_OPTIONAL_MODE_2 ||
                                           OPTIONAL_MODE == IN_TRAINING_UPDATE_V2_OPTIONAL_MODE_3);

public:
    __aicore__ inline explicit INTrainingUpdateV2Kernel(const INTrainingUpdateV2TilingData* td)
        : td_(td), blockIdx_(GetBlockIdx()), blockNum_(GetBlockNum())
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum, GM_ADDR gamma, GM_ADDR beta, GM_ADDR mean,
                                GM_ADDR variance, GM_ADDR y, GM_ADDR batchMean, GM_ADDR batchVariance)
    {
        const uint64_t yLen = td_->totalYElements;
        const uint64_t statLen = td_->statsElements;
        xGm_.SetGlobalBuffer((__gm__ T_X*)x, yLen);
        yGm_.SetGlobalBuffer((__gm__ T_X*)y, yLen);
        sumGm_.SetGlobalBuffer((__gm__ float*)sum, statLen);
        sqSumGm_.SetGlobalBuffer((__gm__ float*)squareSum, statLen);
        batchMeanGm_.SetGlobalBuffer((__gm__ float*)batchMean, statLen);
        batchVarGm_.SetGlobalBuffer((__gm__ float*)batchVariance, statLen);
        if constexpr (kAffine) {
            gammaGm_.SetGlobalBuffer((__gm__ float*)gamma, statLen);
            betaGm_.SetGlobalBuffer((__gm__ float*)beta, statLen);
        }
        if constexpr (kRunningState) {
            meanGm_.SetGlobalBuffer((__gm__ float*)mean, statLen);
            varianceGm_.SetGlobalBuffer((__gm__ float*)variance, statLen);
        }

        const uint64_t e = td_->maxElemNum;
        pipe_.InitBuffer(xBuf_[0], e * sizeof(T_X));
        pipe_.InitBuffer(xBuf_[1], e * sizeof(T_X));
        pipe_.InitBuffer(yBuf_[0], e * sizeof(T_X));
        pipe_.InitBuffer(yBuf_[1], e * sizeof(T_X));
        pipe_.InitBuffer(aux0Buf_, e * sizeof(float));
        pipe_.InitBuffer(aux1Buf_, e * sizeof(float));
        pipe_.InitBuffer(aux2Buf_, e * sizeof(float));
        if (td_->schMode == ITUV2_SCH_MULTI_DYNAMIC) {
            pipe_.InitBuffer(auxSrcBuf_, e * sizeof(float));
        }
        pipe_.InitBuffer(reserveBuf_, ITUV2_RESERVE_BYTES);
        eM2V_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
        eV2M2_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2));
        eV2M3_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
        eM3M2_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
    }

    __aicore__ inline void Process()
    {
        ProcessStats();
        ProcessY();
    }

private:
    // 串行同步原语：每阶段结束即 Set+Wait，标量线程阻塞至该级流水排空（bn3d 已验证模式）
    __aicore__ inline void SyncMte2ToV()
    {
        SetFlag<HardEvent::MTE2_V>(eM2V_);
        WaitFlag<HardEvent::MTE2_V>(eM2V_);
    }
    __aicore__ inline void SyncVToMte2()
    {
        SetFlag<HardEvent::V_MTE2>(eV2M2_);
        WaitFlag<HardEvent::V_MTE2>(eV2M2_);
    }
    __aicore__ inline void SyncVToMte3()
    {
        SetFlag<HardEvent::V_MTE3>(eV2M3_);
        WaitFlag<HardEvent::V_MTE3>(eV2M3_);
    }
    __aicore__ inline void SyncMte3ToMte2()
    {
        SetFlag<HardEvent::MTE3_MTE2>(eM3M2_);
        WaitFlag<HardEvent::MTE3_MTE2>(eM3M2_);
    }

    // ── FP16 双向转换（DC-17：显式完整 trait；FP32 路径不转换）────────────
    // 上转：UB half → RegTensor<half>(UNPACK_B16) → Cast<float,half,kF16ToF32>。
    // 加载为整 VL（64 lane）无 mask；E 为 64 元素对齐，尾 chunk 越过有效长度仍在本 Buffer 内。
    __aicore__ inline void LoadXToF32(RegTensor<float>& dst, __ubuf__ T_X* src, uint32_t offset, MaskReg& active)
    {
        if constexpr (IsSameType<T_X, float>::value) {
            LoadAlign<float, LoadDist::DIST_NORM>(dst, (__ubuf__ float*)src + offset);
        } else {
            RegTensor<half> x16;
            LoadAlign<half, LoadDist::DIST_UNPACK_B16>(x16, (__ubuf__ half*)src + offset);
            Cast<float, half, kF16ToF32>(dst, x16, active);
        }
    }
    // 下转（仅最终 y32 形成后调用一次）：Cast<half,float,kF32ToF16> → PACK_B32 store。
    __aicore__ inline void StoreYFromF32(__ubuf__ T_X* dst, RegTensor<float>& src, uint32_t offset, MaskReg& active)
    {
        if constexpr (IsSameType<T_X, float>::value) {
            StoreAlign<float, StoreDist::DIST_NORM>((__ubuf__ float*)dst + offset, src, active);
        } else {
            RegTensor<half> y16;
            Cast<half, float, kF32ToF16>(y16, src, active);
            StoreAlign<half, StoreDist::DIST_PACK_B32>((__ubuf__ half*)dst + offset, y16, active);
        }
    }

    // ─────────────────────── stats 任务流 ───────────────────────
    // 展平 N*C 上的互斥连续区间。模式 0/1：batch_mean=mu、batch_variance=无偏方差（R==1 为 0）。
    // 模式 2/3：aux2 依次 staging mean、variance，momentum 作用于当前统计量：
    //   batch_mean = mom*mu + (1-mom)*mean；batch_variance = mom*unbiased + (1-mom)*variance。
    __aicore__ inline void ProcessStats()
    {
        uint64_t streamFormer = 0;
        uint64_t activeBlocks = 0;
        uint64_t start = 0;
        uint64_t count = 0;
        Ituv2GetStreamRange(blockIdx_, blockNum_, td_->statsTaskCount, streamFormer, activeBlocks, start, count);
        if (count == 0) {
            return;
        }
        __ubuf__ float* sumUb = (__ubuf__ float*)aux0Buf_.Get<float>().GetPhyAddr();
        __ubuf__ float* sqUb = (__ubuf__ float*)aux1Buf_.Get<float>().GetPhyAddr();
        __ubuf__ float* stUb = (__ubuf__ float*)aux2Buf_.Get<float>().GetPhyAddr();
        // 输出 staging 复用 y 双缓冲槽位：[batch_mean(0..statsTile) | batch_variance(statsTile..)]；
        // 2*statsTile*4B <= E*sizeof(T_X)（Host 已按 dtype 折算 statsTile）。
        const uint64_t varOffset = td_->statsTile;
        for (uint64_t t = 0; t < count; ++t) {
            const uint64_t taskIdx = start + t;
            const uint64_t base = taskIdx * td_->statsTile;
            const uint64_t len = (taskIdx == td_->statsTaskCount - 1) ?
                                     (td_->statsElements - (td_->statsTaskCount - 1) * td_->statsTile) :
                                     td_->statsTile;
            // ---- CopyIn（MTE2）：sum/square_sum；模式 2/3 追加 mean → aux2 ----
            DataCopyExtParams inParams;
            inParams.blockCount = 1;
            inParams.blockLen = static_cast<uint32_t>(len * sizeof(float));
            inParams.srcStride = 0;
            inParams.dstStride = 0;
            const DataCopyPadExtParams<float> padParams;
            DataCopyPad(aux0Buf_.Get<float>(), sumGm_[base], inParams, padParams);
            DataCopyPad(aux1Buf_.Get<float>(), sqSumGm_[base], inParams, padParams);
            if constexpr (kRunningState) {
                DataCopyPad(aux2Buf_.Get<float>(), meanGm_[base], inParams, padParams);
            }
            SyncMte2ToV();
            // ---- Compute A（V）：mu / NaN-safe v / unbiased；模式 0/1 直接输出，
            //      模式 2/3 以 mean 更新 batch_mean，unbiased 暂存 staging 待第二段 ----
            // staging 以 float 视图获取（y 槽位字节数 E*sizeof(T_X) >= 2*statsTile*4）：
            // fp16 时 Get<float>() 复用同一底层 Buffer，避免 half→float DataCopyPad 类型不匹配。
            LocalTensor<float> stage = yBuf_[t % ITUV2_DB_BUF].Get<float>();
            __ubuf__ float* stageUb = (__ubuf__ float*)stage.GetPhyAddr();
            StatsComputeA(sumUb, sqUb, stUb, stageUb, len, varOffset);
            if constexpr (kRunningState) {
                // ---- aux2 生命周期切换：mean 已被 V 读完，MTE2 方可覆盖为 variance ----
                SyncVToMte2();
                DataCopyPad(aux2Buf_.Get<float>(), varianceGm_[base], inParams, padParams);
                SyncMte2ToV();
                // ---- Compute B（V）：batch_variance = mom*unbiased + (1-mom)*variance ----
                StatsComputeB(stUb, stageUb, len, varOffset);
            }
            SyncVToMte3();
            // ---- CopyOut（MTE3）----
            DataCopyExtParams outParams;
            outParams.blockCount = 1;
            outParams.blockLen = static_cast<uint32_t>(len * sizeof(float));
            outParams.srcStride = 0;
            outParams.dstStride = 0;
            DataCopyPad(batchMeanGm_[base], stage, outParams);
            DataCopyPad(batchVarGm_[base], stage[varOffset], outParams);
            SyncMte3ToMte2();
        }
    }

    // stats VF A：mu = sum/R；raw = square_sum/R - mu^2；两阶段截断 → v；
    // unbiased = (R==1) ? +0 : (v*R)/(R-1)。模式 2/3：bm = mom*mu + hw*mean（aux2 staging mean）。
    __aicore__ inline void StatsComputeA(__ubuf__ float* sumUb, __ubuf__ float* sqUb, __ubuf__ float* stUb,
                                         __ubuf__ float* outUb, uint64_t len, uint64_t varOffset)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> sumR;
            RegTensor<float> sqR;
            RegTensor<float> rReg;
            RegTensor<float> mu;
            RegTensor<float> t1;
            RegTensor<float> t2;
            RegTensor<float> raw;
            RegTensor<float> zero;
            RegTensor<float> clamped;
            RegTensor<float> v;
            RegTensor<float> unbiased;
            RegTensor<float> m1;
            RegTensor<float> rm1Reg;
            RegTensor<float> meanR;
            RegTensor<float> momReg;
            RegTensor<float> hwReg;
            RegTensor<float> bm;
            RegTensor<float> bmT1;
            RegTensor<float> bmT2;
            MaskReg active;
            // VF 循环归纳变量必须为 uint16_t；UpdateMask 实参为非 const 左值（单一推进者）
            const uint32_t total = static_cast<uint32_t>(len);
            const uint16_t chunkCount = static_cast<uint16_t>((total + ITUV2_VL_FP32 - 1) / ITUV2_VL_FP32);
            for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
                const uint32_t off = static_cast<uint32_t>(chunk) * ITUV2_VL_FP32;
                uint32_t remain = total - off;
                if (remain > ITUV2_VL_FP32) {
                    remain = ITUV2_VL_FP32;
                }
                active = UpdateMask<float>(remain);
                LoadAlign<float, LoadDist::DIST_NORM>(sumR, sumUb + off);
                LoadAlign<float, LoadDist::DIST_NORM>(sqR, sqUb + off);
                Duplicate(rReg, td_->rF32, active);
                AscendC::Reg::Div<float, &kDivIeee>(mu, sumR, rReg, active);
                AscendC::Reg::Div<float, &kDivIeee>(t1, sqR, rReg, active);
                Mul(t2, mu, mu, active);
                Sub(raw, t1, t2, active);
                Duplicate(zero, 0.0f, active);
                Ituv2ClampVariance(v, raw, zero, clamped, active);
                if (td_->isROne != 0) {
                    Duplicate(unbiased, 0.0f, active);
                } else {
                    Duplicate(rm1Reg, td_->rMinusOneF32, active);
                    Mul(m1, v, rReg, active);
                    AscendC::Reg::Div<float, &kDivIeee>(unbiased, m1, rm1Reg, active);
                }
                if constexpr (kRunningState) {
                    // momentum 作用于当前统计量：bm = mom*mu + (1-mom)*mean
                    LoadAlign<float, LoadDist::DIST_NORM>(meanR, stUb + off);
                    Duplicate(momReg, td_->momentumF32, active);
                    Mul(bmT1, momReg, mu, active);
                    Duplicate(hwReg, td_->historyWeightF32, active);
                    Mul(bmT2, hwReg, meanR, active);
                    Add(bm, bmT1, bmT2, active);
                    StoreAlign(outUb + off, bm, active);
                } else {
                    StoreAlign(outUb + off, mu, active);
                }
                StoreAlign(outUb + varOffset + off, unbiased, active);
            }
        }
    }

    // stats VF B（仅模式 2/3）：bv = mom*unbiased + (1-mom)*variance；
    // unbiased 从 staging 读回（A 段 StoreAlign 后已由 V_MTE2/MTE2_V 事件对排空保证可见）。
    __aicore__ inline void StatsComputeB(__ubuf__ float* stUb, __ubuf__ float* outUb, uint64_t len, uint64_t varOffset)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> unbiased;
            RegTensor<float> varR;
            RegTensor<float> momReg;
            RegTensor<float> hwReg;
            RegTensor<float> bv;
            RegTensor<float> bvT1;
            RegTensor<float> bvT2;
            MaskReg active;
            const uint32_t total = static_cast<uint32_t>(len);
            const uint16_t chunkCount = static_cast<uint16_t>((total + ITUV2_VL_FP32 - 1) / ITUV2_VL_FP32);
            for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
                const uint32_t off = static_cast<uint32_t>(chunk) * ITUV2_VL_FP32;
                uint32_t remain = total - off;
                if (remain > ITUV2_VL_FP32) {
                    remain = ITUV2_VL_FP32;
                }
                active = UpdateMask<float>(remain);
                LoadAlign<float, LoadDist::DIST_NORM>(unbiased, outUb + varOffset + off);
                LoadAlign<float, LoadDist::DIST_NORM>(varR, stUb + off);
                Duplicate(momReg, td_->momentumF32, active);
                Mul(bvT1, momReg, unbiased, active);
                Duplicate(hwReg, td_->historyWeightF32, active);
                Mul(bvT2, hwReg, varR, active);
                Add(bv, bvT1, bvT2, active);
                StoreAlign(outUb + varOffset + off, bv, active);
            }
        }
    }

    // ─────────────────────── y 任务流 ───────────────────────
    __aicore__ inline void ProcessY()
    {
        if (td_->schMode == ITUV2_SCH_ONE_DIM) {
            ProcessOneDim();
        } else {
            ProcessMultiDim();
        }
    }

    // OneDim：合轴后一维连续任务；128B 对齐 tile；scalarFlag 输入经 LoadAlign<DIST_BRC_B32> 形成
    // RegTensor，正零/正一经 Reg::Duplicate 生成，后续只用具体 TensorTensor 运算（DC-11）。
    // 模式 1/3：两遍仿射——第一遍 gamma（aux2/标量槽），partial 覆盖 aux1 已消费 chunk；
    // 整 tile 第一遍完成后才搬入 beta（复用 aux2/标量槽），第二遍 partial+beta 后最终 cast/write。
    __aicore__ inline void ProcessOneDim()
    {
        uint64_t streamFormer = 0;
        uint64_t activeBlocks = 0;
        uint64_t start = 0;
        uint64_t count = 0;
        Ituv2GetStreamRange(blockIdx_, blockNum_, td_->yTaskCount, streamFormer, activeBlocks, start, count);
        if (count == 0) {
            return;
        }
        const bool sumScalar = (td_->scalarFlag & (1U << ITUV2_INPUT_SUM)) != 0;
        const bool sqScalar = (td_->scalarFlag & (1U << ITUV2_INPUT_SQUARE_SUM)) != 0;
        const bool gammaScalar = (td_->scalarFlag & (1U << ITUV2_INPUT_GAMMA)) != 0;
        const bool betaScalar = (td_->scalarFlag & (1U << ITUV2_INPUT_BETA)) != 0;
        __ubuf__ float* reserveUb = (__ubuf__ float*)reserveBuf_.Get<float>().GetPhyAddr();
        __ubuf__ float* sumUb = (__ubuf__ float*)aux0Buf_.Get<float>().GetPhyAddr();
        __ubuf__ float* sqUb = (__ubuf__ float*)aux1Buf_.Get<float>().GetPhyAddr();
        __ubuf__ float* aux2Ub = (__ubuf__ float*)aux2Buf_.Get<float>().GetPhyAddr();
        const DataCopyPadExtParams<T_X> padParams;
        const DataCopyPadExtParams<float> padF;
        uint64_t linear = start * td_->ubFormer;
        for (uint64_t t = 0; t < count; ++t) {
            const uint64_t tileIdx = start + t;
            const uint64_t curLen = (tileIdx == td_->ubOuter - 1) ? td_->ubTail : td_->ubFormer;
            const uint32_t slot = static_cast<uint32_t>(t % ITUV2_DB_BUF);
            // ---- CopyIn（MTE2）：x + sum/square_sum（+gamma）----
            //      标量输入只搬 1 个值到 reserve 的 32B 对齐槽位
            LocalTensor<T_X> xIn = xBuf_[slot].Get<T_X>();
            DataCopyExtParams xParams;
            xParams.blockCount = 1;
            xParams.blockLen = static_cast<uint32_t>(curLen * sizeof(T_X));
            xParams.srcStride = 0;
            xParams.dstStride = 0;
            DataCopyPad(xIn, xGm_[linear], xParams, padParams);
            if (sumScalar) {
                DataCopyExtParams sParams;
                sParams.blockCount = 1;
                sParams.blockLen = sizeof(float);
                sParams.srcStride = 0;
                sParams.dstStride = 0;
                DataCopyPad(reserveBuf_.Get<float>()[ITUV2_RSLOT_SUM], sumGm_[0], sParams, padF);
            } else {
                DataCopyExtParams sParams;
                sParams.blockCount = 1;
                sParams.blockLen = static_cast<uint32_t>(curLen * sizeof(float));
                sParams.srcStride = 0;
                sParams.dstStride = 0;
                DataCopyPad(aux0Buf_.Get<float>(), sumGm_[linear], sParams, padF);
            }
            if (sqScalar) {
                DataCopyExtParams sParams;
                sParams.blockCount = 1;
                sParams.blockLen = sizeof(float);
                sParams.srcStride = 0;
                sParams.dstStride = 0;
                DataCopyPad(reserveBuf_.Get<float>()[ITUV2_RSLOT_SQSUM], sqSumGm_[0], sParams, padF);
            } else {
                DataCopyExtParams sParams;
                sParams.blockCount = 1;
                sParams.blockLen = static_cast<uint32_t>(curLen * sizeof(float));
                sParams.srcStride = 0;
                sParams.dstStride = 0;
                DataCopyPad(aux1Buf_.Get<float>(), sqSumGm_[linear], sParams, padF);
            }
            if constexpr (kAffine) {
                if (gammaScalar) {
                    DataCopyExtParams sParams;
                    sParams.blockCount = 1;
                    sParams.blockLen = sizeof(float);
                    sParams.srcStride = 0;
                    sParams.dstStride = 0;
                    DataCopyPad(reserveBuf_.Get<float>()[ITUV2_RSLOT_GAMMA], gammaGm_[0], sParams, padF);
                } else {
                    DataCopyExtParams sParams;
                    sParams.blockCount = 1;
                    sParams.blockLen = static_cast<uint32_t>(curLen * sizeof(float));
                    sParams.srcStride = 0;
                    sParams.dstStride = 0;
                    DataCopyPad(aux2Buf_.Get<float>(), gammaGm_[linear], sParams, padF);
                }
            }
            SyncMte2ToV();
            // ---- Compute（V）----
            LocalTensor<T_X> yOut = yBuf_[slot].Get<T_X>();
            if constexpr (kAffine) {
                // 第一遍：partial 覆盖 aux1 已消费 chunk（DC-16）
                OneDimComputePass1(xIn, curLen, sumScalar, sqScalar, gammaScalar, reserveUb, sumUb, sqUb, aux2Ub);
                // ---- aux2 生命周期切换：gamma 已被第一遍 V 读完，MTE2 方可覆盖为 beta ----
                SyncVToMte2();
                if (betaScalar) {
                    DataCopyExtParams sParams;
                    sParams.blockCount = 1;
                    sParams.blockLen = sizeof(float);
                    sParams.srcStride = 0;
                    sParams.dstStride = 0;
                    DataCopyPad(reserveBuf_.Get<float>()[ITUV2_RSLOT_BETA], betaGm_[0], sParams, padF);
                } else {
                    DataCopyExtParams sParams;
                    sParams.blockCount = 1;
                    sParams.blockLen = static_cast<uint32_t>(curLen * sizeof(float));
                    sParams.srcStride = 0;
                    sParams.dstStride = 0;
                    DataCopyPad(aux2Buf_.Get<float>(), betaGm_[linear], sParams, padF);
                }
                SyncMte2ToV();
                // 第二遍：partial+beta → 最终 cast/write（FP16 仅此处下转一次）
                OneDimComputePass2(yOut, curLen, betaScalar, reserveUb, sqUb, aux2Ub);
            } else {
                OneDimCompute(xIn, yOut, curLen, sumScalar, sqScalar, reserveUb, sumUb, sqUb);
            }
            SyncVToMte3();
            // ---- CopyOut（MTE3）----
            DataCopyExtParams yParams;
            yParams.blockCount = 1;
            yParams.blockLen = static_cast<uint32_t>(curLen * sizeof(T_X));
            yParams.srcStride = 0;
            yParams.dstStride = 0;
            DataCopyPad(yGm_[linear], yOut, yParams);
            SyncMte3ToMte2();
            linear += td_->ubFormer;
        }
    }

    // OneDim VF 完整链（模式 0/2，顺序与 spec 一致，禁止折叠）：
    //   d=x-mu → a=d*one(Duplicate) → q=v+eps → s=sqrt(q) → n=a/s → y32=n+zero(Duplicate) → store。
    __aicore__ inline void OneDimCompute(const LocalTensor<T_X>& xIn, const LocalTensor<T_X>& yOut, uint64_t curLen,
                                         bool sumScalar, bool sqScalar, __ubuf__ float* reserveUb,
                                         __ubuf__ float* sumUb, __ubuf__ float* sqUb)
    {
        __ubuf__ T_X* xUb = (__ubuf__ T_X*)xIn.GetPhyAddr();
        __ubuf__ T_X* yUb = (__ubuf__ T_X*)yOut.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> xF32;
            RegTensor<float> sumR;
            RegTensor<float> sqR;
            RegTensor<float> rReg;
            RegTensor<float> mu;
            RegTensor<float> t1;
            RegTensor<float> t2;
            RegTensor<float> raw;
            RegTensor<float> zero;
            RegTensor<float> one;
            RegTensor<float> clamped;
            RegTensor<float> v;
            RegTensor<float> q;
            RegTensor<float> s;
            RegTensor<float> d;
            RegTensor<float> a;
            RegTensor<float> n;
            RegTensor<float> y32;
            MaskReg active;
            const uint32_t total = static_cast<uint32_t>(curLen);
            const uint16_t chunkCount = static_cast<uint16_t>((total + ITUV2_VL_FP32 - 1) / ITUV2_VL_FP32);
            for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
                const uint32_t off = static_cast<uint32_t>(chunk) * ITUV2_VL_FP32;
                uint32_t remain = total - off;
                if (remain > ITUV2_VL_FP32) {
                    remain = ITUV2_VL_FP32;
                }
                active = UpdateMask<float>(remain);
                LoadXToF32(xF32, xUb, off, active);
                if (sumScalar) {
                    // Tensor 标量：UB 内单值经 B32 分布广播为 RegTensor（DC-11）
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(sumR, reserveUb + ITUV2_RSLOT_SUM);
                } else {
                    LoadAlign<float, LoadDist::DIST_NORM>(sumR, sumUb + off);
                }
                if (sqScalar) {
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(sqR, reserveUb + ITUV2_RSLOT_SQSUM); // 32B 对齐槽位
                } else {
                    LoadAlign<float, LoadDist::DIST_NORM>(sqR, sqUb + off);
                }
                Duplicate(rReg, td_->rF32, active);
                AscendC::Reg::Div<float, &kDivIeee>(mu, sumR, rReg, active);
                AscendC::Reg::Div<float, &kDivIeee>(t1, sqR, rReg, active);
                Mul(t2, mu, mu, active);
                Sub(raw, t1, t2, active);
                Duplicate(zero, 0.0f, active);
                Ituv2ClampVariance(v, raw, zero, clamped, active);
                Adds(q, v, td_->epsilonF32, active);
                Sqrt(s, q, active);
                Sub(d, xF32, mu, active);
                Duplicate(one, 1.0f, active); // 正一常量经 Reg::Duplicate 生成（不得省略该乘）
                Mul(a, d, one, active);
                AscendC::Reg::Div<float, &kDivIeee>(n, a, s, active);
                Add(y32, n, zero, active); // 正零常量经 Reg::Duplicate 生成（不得省略该加）
                StoreYFromF32(yUb, y32, off, active);
            }
        }
    }

    // OneDim 第一遍（模式 1/3）：d=x-mu → a=d*gamma → q=v+eps → s=sqrt(q) → n=a/s；
    // 本 chunk square_sum 已消费完毕，FP32 partial n 立即覆盖 aux1 同一区间（DC-16）。
    __aicore__ inline void OneDimComputePass1(const LocalTensor<T_X>& xIn, uint64_t curLen, bool sumScalar,
                                              bool sqScalar, bool gammaScalar, __ubuf__ float* reserveUb,
                                              __ubuf__ float* sumUb, __ubuf__ float* sqUb, __ubuf__ float* aux2Ub)
    {
        __ubuf__ T_X* xUb = (__ubuf__ T_X*)xIn.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> xF32;
            RegTensor<float> sumR;
            RegTensor<float> sqR;
            RegTensor<float> gammaR;
            RegTensor<float> rReg;
            RegTensor<float> mu;
            RegTensor<float> t1;
            RegTensor<float> t2;
            RegTensor<float> raw;
            RegTensor<float> zero;
            RegTensor<float> clamped;
            RegTensor<float> v;
            RegTensor<float> q;
            RegTensor<float> s;
            RegTensor<float> d;
            RegTensor<float> a;
            RegTensor<float> n;
            MaskReg active;
            const uint32_t total = static_cast<uint32_t>(curLen);
            const uint16_t chunkCount = static_cast<uint16_t>((total + ITUV2_VL_FP32 - 1) / ITUV2_VL_FP32);
            for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
                const uint32_t off = static_cast<uint32_t>(chunk) * ITUV2_VL_FP32;
                uint32_t remain = total - off;
                if (remain > ITUV2_VL_FP32) {
                    remain = ITUV2_VL_FP32;
                }
                active = UpdateMask<float>(remain);
                LoadXToF32(xF32, xUb, off, active);
                if (sumScalar) {
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(sumR, reserveUb + ITUV2_RSLOT_SUM);
                } else {
                    LoadAlign<float, LoadDist::DIST_NORM>(sumR, sumUb + off);
                }
                if (sqScalar) {
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(sqR, reserveUb + ITUV2_RSLOT_SQSUM);
                } else {
                    LoadAlign<float, LoadDist::DIST_NORM>(sqR, sqUb + off);
                }
                if (gammaScalar) {
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(gammaR, reserveUb + ITUV2_RSLOT_GAMMA);
                } else {
                    LoadAlign<float, LoadDist::DIST_NORM>(gammaR, aux2Ub + off);
                }
                Duplicate(rReg, td_->rF32, active);
                AscendC::Reg::Div<float, &kDivIeee>(mu, sumR, rReg, active);
                AscendC::Reg::Div<float, &kDivIeee>(t1, sqR, rReg, active);
                Mul(t2, mu, mu, active);
                Sub(raw, t1, t2, active);
                Duplicate(zero, 0.0f, active);
                Ituv2ClampVariance(v, raw, zero, clamped, active);
                Sub(d, xF32, mu, active);
                Mul(a, d, gammaR, active); // 先乘 gamma（DESIGN §3.5 两遍顺序）
                Adds(q, v, td_->epsilonF32, active);
                Sqrt(s, q, active);
                AscendC::Reg::Div<float, &kDivIeee>(n, a, s, active);
                // partial 覆盖已消费的 square_sum chunk（FP32，原位写 aux1）
                StoreAlign(sqUb + off, n, active);
            }
        }
    }

    // OneDim 第二遍（模式 1/3）：y32 = partial + beta；随后才做最终 dtype 转换与 store。
    __aicore__ inline void OneDimComputePass2(const LocalTensor<T_X>& yOut, uint64_t curLen, bool betaScalar,
                                              __ubuf__ float* reserveUb, __ubuf__ float* sqUb, __ubuf__ float* aux2Ub)
    {
        __ubuf__ T_X* yUb = (__ubuf__ T_X*)yOut.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> partial;
            RegTensor<float> betaR;
            RegTensor<float> y32;
            MaskReg active;
            const uint32_t total = static_cast<uint32_t>(curLen);
            const uint16_t chunkCount = static_cast<uint16_t>((total + ITUV2_VL_FP32 - 1) / ITUV2_VL_FP32);
            for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
                const uint32_t off = static_cast<uint32_t>(chunk) * ITUV2_VL_FP32;
                uint32_t remain = total - off;
                if (remain > ITUV2_VL_FP32) {
                    remain = ITUV2_VL_FP32;
                }
                active = UpdateMask<float>(remain);
                LoadAlign<float, LoadDist::DIST_NORM>(partial, sqUb + off);
                if (betaScalar) {
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(betaR, reserveUb + ITUV2_RSLOT_BETA);
                } else {
                    LoadAlign<float, LoadDist::DIST_NORM>(betaR, aux2Ub + off);
                }
                Add(y32, partial, betaR, active);
                StoreYFromF32(yUb, y32, off, active); // 最终 cast/write 仅在此处
            }
        }
    }

    // 多维：flat index 解码（splitTile 为最内层）→ 逐输入 CopyIn → VF → CopyOut → 进位。
    __aicore__ inline void ProcessMultiDim()
    {
        uint64_t streamFormer = 0;
        uint64_t activeBlocks = 0;
        uint64_t start = 0;
        uint64_t count = 0;
        Ituv2GetStreamRange(blockIdx_, blockNum_, td_->yTaskCount, streamFormer, activeBlocks, start, count);
        if (count == 0) {
            return;
        }
        uint64_t axesIndex[ITUV2_MAX_RANK] = {0};
        uint64_t splitTile = start % td_->ubOuter;
        uint64_t tmp = start / td_->ubOuter;
        for (int64_t i = static_cast<int64_t>(td_->ubSplitAxis) - 1; i >= 0; --i) {
            axesIndex[i] = tmp % td_->outputDims[i];
            tmp /= td_->outputDims[i];
        }
        const DataCopyPadExtParams<T_X> padParams;
        for (uint64_t t = 0; t < count; ++t) {
            const bool isTailTile = (splitTile == td_->ubOuter - 1);
            const uint64_t ubSplitSize = isTailTile ? td_->ubTail : td_->ubFormer;
            const uint64_t tileElems = ubSplitSize * td_->curProduct;
            const uint32_t slot = static_cast<uint32_t>(t % ITUV2_DB_BUF);

            uint64_t outOffset = splitTile * td_->ubFormer * td_->outputStrides[td_->ubSplitAxis];
            uint64_t gmOffset[ITUV2_AUX_NUM] = {0};
            for (uint32_t j = 0; j < ITUV2_AUX_NUM; ++j) {
                gmOffset[j] = splitTile * td_->ubFormer * td_->inputStrides[AuxSlot(j)][td_->ubSplitAxis];
            }
            for (uint32_t i = 0; i < td_->ubSplitAxis; ++i) {
                outOffset += axesIndex[i] * td_->outputStrides[i];
                for (uint32_t j = 0; j < ITUV2_AUX_NUM; ++j) {
                    gmOffset[j] += axesIndex[i] * td_->inputStrides[AuxSlot(j)][i];
                }
            }

            // ---- CopyIn（MTE2）：x 恒为连续 LINEAR；LINEAR/NDDMA 辅助输入按逐输入 copyMode
            //      （DYNAMIC 的 compact 源搬入与 Broadcast 成对推迟到 Compute 阶段）----
            LocalTensor<T_X> xIn = xBuf_[slot].Get<T_X>();
            DataCopyExtParams xParams;
            xParams.blockCount = 1;
            xParams.blockLen = static_cast<uint32_t>(tileElems * sizeof(T_X));
            xParams.srcStride = 0;
            xParams.dstStride = 0;
            DataCopyPad(xIn, xGm_[outOffset], xParams, padParams);
            CopyInAuxMultiDim(ITUV2_AUX_SUM, gmOffset[ITUV2_AUX_SUM], ubSplitSize, isTailTile);
            CopyInAuxMultiDim(ITUV2_AUX_SQUARE_SUM, gmOffset[ITUV2_AUX_SQUARE_SUM], ubSplitSize, isTailTile);
            if constexpr (kAffine) {
                CopyInAuxMultiDim(ITUV2_AUX_GAMMA, gmOffset[ITUV2_AUX_GAMMA], ubSplitSize, isTailTile);
            }
            SyncMte2ToV();
            // ---- Compute（V）：dynamic 输入逐个 [compact 搬入 → Broadcast]，串行复用唯一 auxSrc ----
            DoDynamicCopyAndBroadcast(ITUV2_AUX_SUM, gmOffset[ITUV2_AUX_SUM], isTailTile);
            DoDynamicCopyAndBroadcast(ITUV2_AUX_SQUARE_SUM, gmOffset[ITUV2_AUX_SQUARE_SUM], isTailTile);
            if constexpr (kAffine) {
                DoDynamicCopyAndBroadcast(ITUV2_AUX_GAMMA, gmOffset[ITUV2_AUX_GAMMA], isTailTile);
            }
            LocalTensor<T_X> yOut = yBuf_[slot].Get<T_X>();
            if constexpr (kAffine) {
                // 第一遍：partial 逐 chunk 覆盖 aux1 已消费区间（DC-16）
                MultiDimComputePass1(xIn, tileElems);
                // ---- aux2 生命周期切换：整 tile 第一遍完成（gamma 已被 V 读完、aux1 已全部
                //      变为 partial）后，aux2 才由 gamma 复用为 beta ----
                SyncVToMte2();
                CopyInAuxMultiDim(ITUV2_AUX_BETA, gmOffset[ITUV2_AUX_BETA], ubSplitSize, isTailTile);
                SyncMte2ToV();
                DoDynamicCopyAndBroadcast(ITUV2_AUX_BETA, gmOffset[ITUV2_AUX_BETA], isTailTile);
                // 第二遍：partial+beta → 最终 cast/write（FP16 仅此处下转一次）
                MultiDimComputePass2(yOut, tileElems);
            } else {
                MultiDimCompute(xIn, yOut, tileElems);
            }
            SyncVToMte3();
            // ---- CopyOut（MTE3）----
            DataCopyExtParams yParams;
            yParams.blockCount = 1;
            yParams.blockLen = static_cast<uint32_t>(tileElems * sizeof(T_X));
            yParams.srcStride = 0;
            yParams.dstStride = 0;
            DataCopyPad(yGm_[outOffset], yOut, yParams);
            SyncMte3ToMte2();

            // ---- flat index 进位：先推进切分轴 tile，满界后向外轴逐级进位 ----
            ++splitTile;
            if (splitTile == td_->ubOuter) {
                splitTile = 0;
                for (int64_t i = static_cast<int64_t>(td_->ubSplitAxis) - 1; i >= 0; --i) {
                    ++axesIndex[i];
                    if (axesIndex[i] < td_->outputDims[i]) {
                        break;
                    }
                    axesIndex[i] = 0;
                }
            }
        }
    }

    static __aicore__ inline uint32_t AuxSlot(uint32_t auxIdx)
    {
        // aux 数组下标 0..3 → 输入槽位 sum/square_sum/gamma/beta
        return ITUV2_INPUT_SUM + auxIdx;
    }

    __aicore__ inline LocalTensor<float> AuxBuf(uint32_t auxIdx)
    {
        switch (auxIdx) {
            case ITUV2_AUX_SUM:
                return aux0Buf_.Get<float>();
            case ITUV2_AUX_SQUARE_SUM:
                return aux1Buf_.Get<float>();
            default:
                // gamma 与 beta 串行复用 aux2（生命周期不相交，DC-16）
                return aux2Buf_.Get<float>();
        }
    }

    __aicore__ inline GlobalTensor<float>& AuxGm(uint32_t auxIdx)
    {
        switch (auxIdx) {
            case ITUV2_AUX_SUM:
                return sumGm_;
            case ITUV2_AUX_SQUARE_SUM:
                return sqSumGm_;
            case ITUV2_AUX_BETA:
                return betaGm_;
            default:
                return gammaGm_;
        }
    }

    // 逐输入 CopyIn：LINEAR=DataCopyPad；NDDMA=DataCopy<float,5,cfg> 广播轴源 stride=0（DC-10）。
    // DYNAMIC_UB 不在此搬入（compact 源与 Broadcast 成对推迟到 Compute 阶段，见
    // DoDynamicCopyAndBroadcast —— 多个 dynamic 输入串行复用唯一 auxSrc，禁止先连抄后展开）。
    __aicore__ inline void CopyInAuxMultiDim(uint32_t auxIdx, uint64_t gmOffset, uint64_t ubSplitSize, bool isTailTile)
    {
        const uint32_t mode = td_->copyMode[auxIdx];
        if (mode == ITUV2_COPY_UNUSED || mode == ITUV2_COPY_SCALAR || mode == ITUV2_COPY_DYNAMIC_UB) {
            return;
        }
        const uint64_t srcElems = isTailTile ? td_->sourceElementsTail[auxIdx] : td_->sourceElementsFormer[auxIdx];
        if (mode == ITUV2_COPY_LINEAR) {
            DataCopyExtParams params;
            params.blockCount = 1;
            params.blockLen = static_cast<uint32_t>(srcElems * sizeof(float));
            params.srcStride = 0;
            params.dstStride = 0;
            const DataCopyPadExtParams<float> padF;
            DataCopyPad(AuxBuf(auxIdx), AuxGm(auxIdx)[gmOffset], params, padF);
        } else { // ITUV2_COPY_NDDMA
            MultiCopyParams<float, ITUV2_NDDMA_LOOP_LEVELS> params;
            BuildNddmaParams(auxIdx, ubSplitSize, params);
            static constexpr NdDmaConfig cfg = {false, NdDmaConfig::unsetPad, NdDmaConfig::unsetPad, false};
            DataCopy<float, ITUV2_NDDMA_LOOP_LEVELS, cfg>(AuxBuf(auxIdx), AuxGm(auxIdx)[gmOffset], params);
        }
    }

    // NDDMA loop 数组：逻辑轴 p 从最内 shapeLen-1 到 ubSplitAxis 映射 q=shapeLen-1-p（index 0 = 最内维）；
    // loopSize[q]=tileDims、loopSrcStride[q]=inputStrides、loopDstStride[q]=连续右侧积（DC-10）。
    __aicore__ inline void BuildNddmaParams(uint32_t auxIdx, uint64_t ubSplitSize,
                                            MultiCopyParams<float, ITUV2_NDDMA_LOOP_LEVELS>& params)
    {
        const uint32_t slot = AuxSlot(auxIdx);
        for (uint32_t q = 0; q < ITUV2_NDDMA_LOOP_LEVELS; ++q) {
            params.loopInfo.loopSize[q] = 1;
            params.loopInfo.loopSrcStride[q] = 0;
            params.loopInfo.loopDstStride[q] = 0;
            params.loopInfo.loopLpSize[q] = 0;
            params.loopInfo.loopRpSize[q] = 0;
        }
        for (int64_t p = static_cast<int64_t>(td_->shapeLen) - 1; p >= static_cast<int64_t>(td_->ubSplitAxis); --p) {
            const uint32_t q = td_->shapeLen - 1 - static_cast<uint32_t>(p);
            params.loopInfo.loopSize[q] = (static_cast<uint32_t>(p) == td_->ubSplitAxis) ?
                                              static_cast<uint32_t>(ubSplitSize) :
                                              static_cast<uint32_t>(td_->outputDims[p]);
            params.loopInfo.loopSrcStride[q] = td_->inputStrides[slot][p];
        }
        uint32_t inner = 1;
        for (uint32_t q = 0; q < ITUV2_NDDMA_LOOP_LEVELS; ++q) {
            params.loopInfo.loopDstStride[q] = inner;
            inner *= params.loopInfo.loopSize[q];
        }
        params.constantValue = 0.0f;
    }

    // DYNAMIC_UB_BRC（成对执行，串行模式）：GM→compact auxSrc（MTE2）→ Set+Wait(MTE2_V) →
    // UB 内展开到目标 aux（V）→ Set+Wait(V_MTE2)（Broadcast 已读完 auxSrc，下一个 compact 源可覆盖）。
    // srcShape[i]==1 && dstShape[i]>1 的轴广播；srcInnerPad=false；auxSrc 与目标 aux 地址不重叠（DC-09）。
    __aicore__ inline void DoDynamicCopyAndBroadcast(uint32_t auxIdx, uint64_t gmOffset, bool isTailTile)
    {
        if (td_->copyMode[auxIdx] != ITUV2_COPY_DYNAMIC_UB) {
            return;
        }
        const uint64_t srcElems = isTailTile ? td_->sourceElementsTail[auxIdx] : td_->sourceElementsFormer[auxIdx];
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(srcElems * sizeof(float));
        params.srcStride = 0;
        params.dstStride = 0;
        const DataCopyPadExtParams<float> padF;
        DataCopyPad(auxSrcBuf_.Get<float>(), AuxGm(auxIdx)[gmOffset], params, padF);
        SyncMte2ToV();
        const uint32_t rank = td_->copyRank[auxIdx];
        const uint32_t* dstShape = isTailTile ? td_->dstShapeTail[auxIdx] : td_->dstShapeFormer[auxIdx];
        const uint32_t* srcShape = isTailTile ? td_->srcShapeTail[auxIdx] : td_->srcShapeFormer[auxIdx];
        BroadcastTiling btiling;
        for (uint32_t i = 0; i < ITUV2_BCAST_SHAPE_DIMS; ++i) {
            btiling.dstShape[i] = 0;
            btiling.dstStride[i] = 0;
        }
        for (uint32_t i = 0; i < ITUV2_BCAST_SRC_STRIDE_DIMS; ++i) {
            btiling.srcStride[i] = 0;
        }
        btiling.loopNum = 0;
        GetBroadcastTilingInfo<float>(rank, dstShape, srcShape, false, btiling);
        Broadcast<float>(AuxBuf(auxIdx), auxSrcBuf_.Get<float>(), dstShape, srcShape, &btiling);
        PipeBarrier<PIPE_V>();
        SyncVToMte2();
    }

    // 多维 VF 完整链（模式 0/2）：Muls(d,1.0f) / Adds(n,0.0f) 为显式标量形式（DC-15，不得折叠）。
    __aicore__ inline void MultiDimCompute(const LocalTensor<T_X>& xIn, const LocalTensor<T_X>& yOut,
                                           uint64_t tileElems)
    {
        __ubuf__ T_X* xUb = (__ubuf__ T_X*)xIn.GetPhyAddr();
        __ubuf__ T_X* yUb = (__ubuf__ T_X*)yOut.GetPhyAddr();
        __ubuf__ float* sumUb = (__ubuf__ float*)aux0Buf_.Get<float>().GetPhyAddr();
        __ubuf__ float* sqUb = (__ubuf__ float*)aux1Buf_.Get<float>().GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> xF32;
            RegTensor<float> sumR;
            RegTensor<float> sqR;
            RegTensor<float> rReg;
            RegTensor<float> mu;
            RegTensor<float> t1;
            RegTensor<float> t2;
            RegTensor<float> raw;
            RegTensor<float> zero;
            RegTensor<float> clamped;
            RegTensor<float> v;
            RegTensor<float> q;
            RegTensor<float> s;
            RegTensor<float> d;
            RegTensor<float> a;
            RegTensor<float> n;
            RegTensor<float> y32;
            MaskReg active;
            const uint32_t total = static_cast<uint32_t>(tileElems);
            const uint16_t chunkCount = static_cast<uint16_t>((total + ITUV2_VL_FP32 - 1) / ITUV2_VL_FP32);
            for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
                const uint32_t off = static_cast<uint32_t>(chunk) * ITUV2_VL_FP32;
                uint32_t remain = total - off;
                if (remain > ITUV2_VL_FP32) {
                    remain = ITUV2_VL_FP32;
                }
                active = UpdateMask<float>(remain);
                LoadXToF32(xF32, xUb, off, active);
                LoadAlign<float, LoadDist::DIST_NORM>(sumR, sumUb + off);
                LoadAlign<float, LoadDist::DIST_NORM>(sqR, sqUb + off);
                Duplicate(rReg, td_->rF32, active);
                AscendC::Reg::Div<float, &kDivIeee>(mu, sumR, rReg, active);
                AscendC::Reg::Div<float, &kDivIeee>(t1, sqR, rReg, active);
                Mul(t2, mu, mu, active);
                Sub(raw, t1, t2, active);
                Duplicate(zero, 0.0f, active);
                Ituv2ClampVariance(v, raw, zero, clamped, active);
                Adds(q, v, td_->epsilonF32, active);
                Sqrt(s, q, active);
                Sub(d, xF32, mu, active);
                Muls(a, d, 1.0f, active); // 显式单位乘，禁止常量折叠（DC-15）
                AscendC::Reg::Div<float, &kDivIeee>(n, a, s, active);
                Adds(y32, n, 0.0f, active); // 显式零加，禁止常量折叠（DC-15）
                StoreYFromF32(yUb, y32, off, active);
            }
        }
    }

    // 多维第一遍（模式 1/3）：d=x-mu → a=d*gamma → q=v+eps → s=sqrt(q) → n=a/s；
    // 每个 chunk 的 square_sum 消费完毕后，FP32 partial n 立即覆盖 aux1 同一区间（DC-16）。
    __aicore__ inline void MultiDimComputePass1(const LocalTensor<T_X>& xIn, uint64_t tileElems)
    {
        __ubuf__ T_X* xUb = (__ubuf__ T_X*)xIn.GetPhyAddr();
        __ubuf__ float* sumUb = (__ubuf__ float*)aux0Buf_.Get<float>().GetPhyAddr();
        __ubuf__ float* sqUb = (__ubuf__ float*)aux1Buf_.Get<float>().GetPhyAddr();
        __ubuf__ float* gammaUb = (__ubuf__ float*)aux2Buf_.Get<float>().GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> xF32;
            RegTensor<float> sumR;
            RegTensor<float> sqR;
            RegTensor<float> gammaR;
            RegTensor<float> rReg;
            RegTensor<float> mu;
            RegTensor<float> t1;
            RegTensor<float> t2;
            RegTensor<float> raw;
            RegTensor<float> zero;
            RegTensor<float> clamped;
            RegTensor<float> v;
            RegTensor<float> q;
            RegTensor<float> s;
            RegTensor<float> d;
            RegTensor<float> a;
            RegTensor<float> n;
            MaskReg active;
            const uint32_t total = static_cast<uint32_t>(tileElems);
            const uint16_t chunkCount = static_cast<uint16_t>((total + ITUV2_VL_FP32 - 1) / ITUV2_VL_FP32);
            for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
                const uint32_t off = static_cast<uint32_t>(chunk) * ITUV2_VL_FP32;
                uint32_t remain = total - off;
                if (remain > ITUV2_VL_FP32) {
                    remain = ITUV2_VL_FP32;
                }
                active = UpdateMask<float>(remain);
                LoadXToF32(xF32, xUb, off, active);
                LoadAlign<float, LoadDist::DIST_NORM>(sumR, sumUb + off);
                LoadAlign<float, LoadDist::DIST_NORM>(sqR, sqUb + off);
                LoadAlign<float, LoadDist::DIST_NORM>(gammaR, gammaUb + off);
                Duplicate(rReg, td_->rF32, active);
                AscendC::Reg::Div<float, &kDivIeee>(mu, sumR, rReg, active);
                AscendC::Reg::Div<float, &kDivIeee>(t1, sqR, rReg, active);
                Mul(t2, mu, mu, active);
                Sub(raw, t1, t2, active);
                Duplicate(zero, 0.0f, active);
                Ituv2ClampVariance(v, raw, zero, clamped, active);
                Sub(d, xF32, mu, active);
                Mul(a, d, gammaR, active); // 先乘 gamma（DESIGN §3.5 两遍顺序）
                Adds(q, v, td_->epsilonF32, active);
                Sqrt(s, q, active);
                AscendC::Reg::Div<float, &kDivIeee>(n, a, s, active);
                // partial 覆盖已消费的 square_sum chunk（FP32，原位写 aux1）
                StoreAlign(sqUb + off, n, active);
            }
        }
    }

    // 多维第二遍（模式 1/3）：y32 = partial + beta；随后才做最终 dtype 转换与 store。
    __aicore__ inline void MultiDimComputePass2(const LocalTensor<T_X>& yOut, uint64_t tileElems)
    {
        __ubuf__ T_X* yUb = (__ubuf__ T_X*)yOut.GetPhyAddr();
        __ubuf__ float* sqUb = (__ubuf__ float*)aux1Buf_.Get<float>().GetPhyAddr();
        __ubuf__ float* betaUb = (__ubuf__ float*)aux2Buf_.Get<float>().GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> partial;
            RegTensor<float> betaR;
            RegTensor<float> y32;
            MaskReg active;
            const uint32_t total = static_cast<uint32_t>(tileElems);
            const uint16_t chunkCount = static_cast<uint16_t>((total + ITUV2_VL_FP32 - 1) / ITUV2_VL_FP32);
            for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
                const uint32_t off = static_cast<uint32_t>(chunk) * ITUV2_VL_FP32;
                uint32_t remain = total - off;
                if (remain > ITUV2_VL_FP32) {
                    remain = ITUV2_VL_FP32;
                }
                active = UpdateMask<float>(remain);
                LoadAlign<float, LoadDist::DIST_NORM>(partial, sqUb + off);
                LoadAlign<float, LoadDist::DIST_NORM>(betaR, betaUb + off);
                Add(y32, partial, betaR, active);
                StoreYFromF32(yUb, y32, off, active); // 最终 cast/write 仅在此处
            }
        }
    }

private:
    const INTrainingUpdateV2TilingData* td_{nullptr};
    uint64_t blockIdx_{0};
    uint64_t blockNum_{1};
    int32_t eM2V_{-1};
    int32_t eV2M2_{-1};
    int32_t eV2M3_{-1};
    int32_t eM3M2_{-1};

    TPipe pipe_;
    TBuf<TPosition::VECCALC> xBuf_[2]; // x 双缓冲（ping-pong，DC-19 结构契约）
    TBuf<TPosition::VECCALC> yBuf_[2]; // y 双缓冲（ping-pong；stats 输出 staging 复用）
    TBuf<TPosition::VECCALC> aux0Buf_; // y: sum 展开；stats: sum chunk
    TBuf<TPosition::VECCALC>
        aux1Buf_; // y: square_sum 展开 → 逐 chunk 覆盖为 FP32 partial（模式 1/3）；stats: square_sum chunk
    TBuf<TPosition::VECCALC>
        aux2Buf_; // 模式 1/3 y: gamma→beta（两遍边界切换）；模式 2/3 stats: mean→variance 依次 staging
    TBuf<TPosition::VECCALC> auxSrcBuf_; // 仅 SCH_MULTI_DYNAMIC：当前动态输入的 compact 源（gamma、beta 阶段顺序复用）
    TBuf<TPosition::VECCALC> reserveBuf_; // 4096B 预留：OneDim 标量 staging（sum/sqsum/gamma/beta 32B 槽位）/ 防御空间

    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_X> yGm_;
    GlobalTensor<float> sumGm_;
    GlobalTensor<float> sqSumGm_;
    GlobalTensor<float> gammaGm_;
    GlobalTensor<float> betaGm_;
    GlobalTensor<float> meanGm_;
    GlobalTensor<float> varianceGm_;
    GlobalTensor<float> batchMeanGm_;
    GlobalTensor<float> batchVarGm_;
};
} // namespace INTrainingUpdateV2Ops

#endif // IN_TRAINING_UPDATE_V2_ARCH35_H_
