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
 * \file mlp_muon_acc.h
 * \brief MlpMuonAcc kernel 实现：Muon 优化器加速度状态流式更新（Standard / Lite）
 */
#ifndef _MLP_MUON_ACC_H_
#define _MLP_MUON_ACC_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include <type_traits>

using namespace AscendC;

namespace mlp_muon_acc_ns {

constexpr int32_t FLOAT32_PER_BLOCK = 8; // 32 bytes / 4 bytes
constexpr int32_t BF16_PER_BLOCK = 16;   // 32 bytes / 2 bytes

// ============================================================
// 流式计算 (streaming): 消除 prev_update 存储
//   状态 exp_update_diff 存 s = beta*a - (1-beta)*u  (初始 0)
//   每步: a = s + (1-beta)*u ; modified = u + alpha*a ; s = beta*a - (1-beta)*u
//   数学等价 a_t = beta*a_{t-1} + (1-beta)*(u_t - u_{t-1})
//
// 数据类型支持 (ParamT = param/update/param_out 的 GM dtype):
//   ParamT=float    : Standard fp32 (tilingKey 0) / Lite fp32-param (tilingKey 1)
//   ParamT=bfloat16 : Standard bf16 (tilingKey 2) / Lite bf16-param (tilingKey 3)
//   bf16 输入在 UB 内 Cast 成 fp32 计算, 结果再 Cast 回 bf16 输出; 计算逻辑与 fp32 完全一致。
// ============================================================

// ============================================================
// Standard Muon with acceleration (accel state 恒 fp32, streaming)
// ============================================================

template <typename ParamT>
class MlpMuonAccOp {
public:
    static constexpr bool IS_BF16 = std::is_same_v<ParamT, bfloat16_t>;
    // fp32: 4 slot * TILE * 4B * 2buf <= 192KB -> TILE<=6144, 取 5632 (留余量)
    // bf16: 4 fp32 slot + 2 bf16 暂存(param/update) -> (4*TILE + 2*TILE/2)*4B*2 = 40*TILE <=192KB -> TILE<=4915, 取
    // 4608
    static constexpr uint32_t TILE = IS_BF16 ? 4608u : 5632u;
    static constexpr uint32_t FP32_SLOTS = 4; // theta, u_t, s, tmp
    // BUF_LEN(以 float 计): bf16 额外 2 个 bf16 暂存槽(各 TILE/2 float)
    static constexpr uint32_t BUF_LEN = IS_BF16 ? (FP32_SLOTS * TILE + TILE) : (FP32_SLOTS * TILE);

    __aicore__ inline MlpMuonAccOp() {}

    __aicore__ inline void Init(GM_ADDR param, GM_ADDR update, GM_ADDR expUpdateDiff, GM_ADDR paramOut,
                                GM_ADDR workspace, const MlpMuonAccTilingData& tiling)
    {
        totalElements_ = tiling.totalElements;
        uint32_t vecCoreNum = tiling.vecCoreNum;
        betaAccel_ = tiling.betaAccel;
        oneMinusBeta_ = 1.0f - tiling.betaAccel;
        alphaAccel_ = tiling.alphaAccel;
        adjustedLr_ = tiling.adjustedLr;
        wdFactor_ = tiling.wdFactor;

        int64_t blockIdx = GetBlockIdx();

        constexpr int32_t BLK = IS_BF16 ? BF16_PER_BLOCK : FLOAT32_PER_BLOCK;
        elemPerCore_ = (totalElements_ + vecCoreNum - 1) / vecCoreNum;
        elemPerCore_ = (elemPerCore_ + BLK - 1) / BLK * BLK; // bf16 需 16 对齐(GM 基址 32B), fp32 需 8 对齐

        coreOffset_ = blockIdx * elemPerCore_;
        if (coreOffset_ >= totalElements_) {
            elemThisCore_ = 0;
            return;
        }
        elemThisCore_ = (coreOffset_ + elemPerCore_ <= totalElements_) ? elemPerCore_ : (totalElements_ - coreOffset_);

        gmParam_.SetGlobalBuffer((__gm__ ParamT*)param + coreOffset_);
        gmUpdate_.SetGlobalBuffer((__gm__ ParamT*)update + coreOffset_);
        gmExpUpdateDiff_.SetGlobalBuffer((__gm__ float*)expUpdateDiff + coreOffset_);

        pipe_.InitBuffer(ubBuf_, BUF_LEN * 2 * sizeof(float));

        evtMte2ToV_ = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_V>());
        evtVToMte3_ = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::V_MTE3>());
        evtMte3ToMte2_ = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE3_MTE2>());
    }

    __aicore__ inline void CopyIn(int64_t offset, int32_t bufIdx, int64_t count)
    {
        int32_t base = bufIdx * BUF_LEN;
        LocalTensor<float> buf = ubBuf_.Get<float>();
        // fp32 尾部按 8 对齐补 0 (rightPad<=7), bf16 按 16 对齐补 0 (rightPad<=15)
        int32_t alignedF = (count + FLOAT32_PER_BLOCK - 1) / FLOAT32_PER_BLOCK * FLOAT32_PER_BLOCK;
        uint8_t rightPadF = static_cast<uint8_t>(alignedF - count);

        if constexpr (!IS_BF16) {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> padParams{true, 0, rightPadF, 0.0f};
            DataCopyPad(buf[base + 0 * TILE], gmParam_[offset], copyParams, padParams);
            DataCopyPad(buf[base + 1 * TILE], gmUpdate_[offset], copyParams, padParams);
            DataCopyPad(buf[base + 2 * TILE], gmExpUpdateDiff_[offset], copyParams, padParams);
        } else {
            int32_t alignedB = (count + BF16_PER_BLOCK - 1) / BF16_PER_BLOCK * BF16_PER_BLOCK;
            uint8_t rightPadB = static_cast<uint8_t>(alignedB - count);
            // param/update: bf16 -> 暂存槽 stgA(slot0_bf16) / stgB(slot1_bf16)
            LocalTensor<bfloat16_t> bf16Buf = buf.ReinterpretCast<bfloat16_t>();
            int32_t stgBase = (base + FP32_SLOTS * TILE) * 2; // float offset -> bf16 offset
            DataCopyExtParams bf16CopyParams{1, static_cast<uint32_t>(count * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> bf16PadParams{true, 0, rightPadB, static_cast<bfloat16_t>(0)};
            DataCopyPad(bf16Buf[stgBase + 0 * TILE], gmParam_[offset], bf16CopyParams, bf16PadParams);
            DataCopyPad(bf16Buf[stgBase + 1 * TILE], gmUpdate_[offset], bf16CopyParams, bf16PadParams);
            // exp_update_diff (state) 恒 fp32, 直接进 slot2
            DataCopyExtParams fp32CopyParams{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> fp32PadParams{true, 0, rightPadF, 0.0f};
            DataCopyPad(buf[base + 2 * TILE], gmExpUpdateDiff_[offset], fp32CopyParams, fp32PadParams);
        }

        SetFlag<HardEvent::MTE2_V>(evtMte2ToV_);
    }

    __aicore__ inline void Compute(int32_t bufIdx, int64_t count)
    {
        int32_t base = bufIdx * BUF_LEN;
        LocalTensor<float> buf = ubBuf_.Get<float>();

        LocalTensor<float> theta = buf[base + 0 * TILE];
        LocalTensor<float> u_t = buf[base + 1 * TILE];
        LocalTensor<float> s = buf[base + 2 * TILE]; // streaming state s -> a -> s_new
        LocalTensor<float> tmp = buf[base + 3 * TILE];

        int32_t aligned = (count + FLOAT32_PER_BLOCK - 1) / FLOAT32_PER_BLOCK * FLOAT32_PER_BLOCK;

        if constexpr (IS_BF16) {
            // bf16 暂存 -> fp32 (param, update). 暂存已按 16 对齐补 0, 覆盖 [0,aligned)
            LocalTensor<bfloat16_t> bf16Buf = buf.ReinterpretCast<bfloat16_t>();
            int32_t stgBase = (base + FP32_SLOTS * TILE) * 2;
            Cast(theta, bf16Buf[stgBase + 0 * TILE], RoundMode::CAST_NONE, aligned);
            Cast(u_t, bf16Buf[stgBase + 1 * TILE], RoundMode::CAST_NONE, aligned);
        }

        // ---- fp32 计算 (与 Standard fp32 路径完全一致) ----
        // a = s + (1-beta)*u   (s slot now holds a)
        Muls(tmp, u_t, oneMinusBeta_, aligned);
        Add(s, s, tmp, aligned);
        // modified = u + alpha*a   -> tmp
        Muls(tmp, s, alphaAccel_, aligned);
        Add(tmp, u_t, tmp, aligned);
        // param = wd*theta - lr*modified
        Muls(theta, theta, wdFactor_, aligned);
        Muls(tmp, tmp, adjustedLr_, aligned);
        Sub(theta, theta, tmp, aligned); // theta = param_out (slot[0])
        // s_new = beta*a - (1-beta)*u   (s slot = output exp_update_diff)
        Muls(s, s, betaAccel_, aligned);        // s = beta*a
        Muls(tmp, u_t, oneMinusBeta_, aligned); // tmp = (1-beta)*u
        Sub(s, s, tmp, aligned);                // s = s_new (slot[2])

        if constexpr (IS_BF16) {
            // param_out fp32 -> bf16 暂存 stgA (复用 slot0_bf16)
            LocalTensor<bfloat16_t> bf16Buf = buf.ReinterpretCast<bfloat16_t>();
            int32_t stgBase = (base + FP32_SLOTS * TILE) * 2;
            Cast(bf16Buf[stgBase + 0 * TILE], theta, RoundMode::CAST_RINT, aligned);
        }

        SetFlag<HardEvent::V_MTE3>(evtVToMte3_);
    }

    __aicore__ inline void CopyOut(int64_t offset, int32_t bufIdx, int64_t count)
    {
        int32_t base = bufIdx * BUF_LEN;
        LocalTensor<float> buf = ubBuf_.Get<float>();

        if constexpr (!IS_BF16) {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
            DataCopyPad(gmParam_[offset], buf[base + 0 * TILE], copyParams);         // theta -> param
            DataCopyPad(gmExpUpdateDiff_[offset], buf[base + 2 * TILE], copyParams); // s -> exp_update_diff
        } else {
            // param: bf16 暂存 -> GM
            LocalTensor<bfloat16_t> bf16Buf = buf.ReinterpretCast<bfloat16_t>();
            int32_t stgBase = (base + FP32_SLOTS * TILE) * 2;
            DataCopyExtParams bf16CopyParams{1, static_cast<uint32_t>(count * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPad(gmParam_[offset], bf16Buf[stgBase + 0 * TILE], bf16CopyParams);
            // exp_update_diff (fp32 state) -> GM
            DataCopyExtParams fp32CopyParams{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
            DataCopyPad(gmExpUpdateDiff_[offset], buf[base + 2 * TILE], fp32CopyParams);
        }

        SetFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2_);
    }

    __aicore__ inline void Process()
    {
        if (elemThisCore_ == 0)
            return;

        uint32_t remaining = elemThisCore_;
        int32_t numTiles = (elemThisCore_ + TILE - 1) / TILE;
        int64_t offset = 0;

        uint32_t chunk0 = (remaining > TILE) ? TILE : remaining;
        CopyIn(0, 0, chunk0);

        for (int32_t i = 0; i < numTiles; i++) {
            int32_t cur = i & 1;
            int32_t nxt = 1 - cur;
            uint32_t chunk = (remaining > TILE) ? TILE : remaining;

            WaitFlag<HardEvent::MTE2_V>(evtMte2ToV_);
            Compute(cur, chunk);

            if (i > 0) {
                WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2_);
            }
            if (i + 1 < numTiles) {
                uint32_t nextRemaining = remaining - chunk;
                uint32_t nextChunk = (nextRemaining > TILE) ? TILE : nextRemaining;
                CopyIn(offset + chunk, nxt, nextChunk);
            }

            WaitFlag<HardEvent::V_MTE3>(evtVToMte3_);
            CopyOut(offset, cur, chunk);

            offset += chunk;
            remaining -= chunk;
        }
        WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2_);
    }

private:
    TPipe pipe_;
    TBuf<> ubBuf_;

    GlobalTensor<ParamT> gmParam_;
    GlobalTensor<ParamT> gmUpdate_;
    GlobalTensor<float> gmExpUpdateDiff_; // accel state 恒 fp32

    uint32_t totalElements_;
    float betaAccel_;
    float oneMinusBeta_;
    float alphaAccel_;
    float adjustedLr_;
    float wdFactor_;

    uint32_t elemPerCore_;
    uint32_t elemThisCore_;
    int64_t coreOffset_;

    event_t evtMte2ToV_ = static_cast<event_t>(0);
    event_t evtVToMte3_ = static_cast<event_t>(0);
    event_t evtMte3ToMte2_ = static_cast<event_t>(0);
};

// ============================================================
// Lite version: accel state 恒 bf16 I/O, fp32 compute (streaming)
// exp_update_diff stored as bf16 in GM (state s)
// ParamT 控制 param/update dtype (fp32 或 bf16)
// update_bf16 = bf16(update) 参与 EMA; modified 用 fp32 update + alpha*fp32(a)
// ============================================================

template <typename ParamT>
class MlpMuonAccLiteOp {
public:
    static constexpr bool IS_BF16 = std::is_same_v<ParamT, bfloat16_t>;
    // fp32-param: 5 fp32 slot + 2 bf16 slot(s_bf16, scratch) -> 6*TILE float
    // bf16-param: 5 fp32 slot + 4 bf16 slot(s_bf16, scratch, stgParam, stgUpdate) -> 7*TILE float
    static constexpr uint32_t TILE = IS_BF16 ? 3328u : 3584u;
    static constexpr uint32_t FP32_SLOTS = 5; // theta, u_t, sa, ub, tmp
    static constexpr uint32_t BF16_SLOTS = IS_BF16 ? 4u : 2u;
    static constexpr uint32_t BUF_LEN = FP32_SLOTS * TILE + BF16_SLOTS * (TILE / 2); // float

    __aicore__ inline MlpMuonAccLiteOp() {}

    __aicore__ inline void Init(GM_ADDR param, GM_ADDR update, GM_ADDR expUpdateDiff, GM_ADDR paramOut,
                                GM_ADDR workspace, const MlpMuonAccTilingData& tiling)
    {
        totalElements_ = tiling.totalElements;
        uint32_t vecCoreNum = tiling.vecCoreNum;
        betaAccel_ = tiling.betaAccel;
        // NPU torch add_(u_bf16, alpha=1-beta): alpha 标量被量化到 bf16 (探针验证 bit-exact),
        // host 预计算 bf16(1-beta); mul_(beta) 的 beta 仍 fp32
        oneMinusBeta_ = tiling.oneMinusBetaAccelBf16;
        alphaAccel_ = tiling.alphaAccel;
        wdFactor_ = tiling.wdFactor;
        lrScale_ = tiling.adjustedLr * tiling.adaptiveScale;

        int64_t blockIdx = GetBlockIdx();

        // bf16 state 恒存在, 故每核 elemPerCore_ 始终 16 对齐 (bf16 GM 基址 32B)
        elemPerCore_ = (totalElements_ + vecCoreNum - 1) / vecCoreNum;
        elemPerCore_ = (elemPerCore_ + BF16_PER_BLOCK - 1) / BF16_PER_BLOCK * BF16_PER_BLOCK;

        coreOffset_ = blockIdx * elemPerCore_;
        if (coreOffset_ >= totalElements_) {
            elemThisCore_ = 0;
            return;
        }
        elemThisCore_ = (coreOffset_ + elemPerCore_ <= totalElements_) ? elemPerCore_ : (totalElements_ - coreOffset_);

        gmParam_.SetGlobalBuffer((__gm__ ParamT*)param + coreOffset_);
        gmUpdate_.SetGlobalBuffer((__gm__ ParamT*)update + coreOffset_);
        gmExpUpdateDiff_.SetGlobalBuffer((__gm__ bfloat16_t*)expUpdateDiff + coreOffset_);

        pipe_.InitBuffer(ubBuf_, BUF_LEN * 2 * sizeof(float));

        evtMte2ToV_ = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_V>());
        evtVToMte3_ = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::V_MTE3>());
        evtMte3ToMte2_ = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE3_MTE2>());
    }

    __aicore__ inline void CopyIn(int64_t offset, int32_t bufIdx, int64_t count)
    {
        int32_t base = bufIdx * BUF_LEN;
        LocalTensor<float> buf = ubBuf_.Get<float>();
        int32_t alignedF = (count + FLOAT32_PER_BLOCK - 1) / FLOAT32_PER_BLOCK * FLOAT32_PER_BLOCK;
        uint8_t rightPadF = static_cast<uint8_t>(alignedF - count);
        int32_t alignedB = (count + BF16_PER_BLOCK - 1) / BF16_PER_BLOCK * BF16_PER_BLOCK;
        uint8_t rightPadB = static_cast<uint8_t>(alignedB - count);

        LocalTensor<bfloat16_t> bf16Buf = buf.ReinterpretCast<bfloat16_t>();
        int32_t bf16Base = (base + FP32_SLOTS * TILE) * 2; // float offset -> bf16 offset
        // bf16 槽: [0]=s_bf16(state) [1]=scratch [2]=stgParam [3]=stgUpdate (后两个仅 bf16-param)
        DataCopyExtParams bf16CopyParams{1, static_cast<uint32_t>(count * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> bf16PadParams{true, 0, rightPadB, static_cast<bfloat16_t>(0)};
        // exp_update_diff (state s) bf16 -> s_bf16
        DataCopyPad(bf16Buf[bf16Base + 0 * TILE], gmExpUpdateDiff_[offset], bf16CopyParams, bf16PadParams);

        if constexpr (!IS_BF16) {
            // param/update fp32 直接进 fp32 slot0/slot1
            DataCopyExtParams fp32CopyParams{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> fp32PadParams{true, 0, rightPadF, 0.0f};
            DataCopyPad(buf[base + 0 * TILE], gmParam_[offset], fp32CopyParams, fp32PadParams);
            DataCopyPad(buf[base + 1 * TILE], gmUpdate_[offset], fp32CopyParams, fp32PadParams);
        } else {
            // param/update bf16 -> 暂存 stgParam(bf16 slot2) / stgUpdate(bf16 slot3)
            DataCopyPad(bf16Buf[bf16Base + 2 * TILE], gmParam_[offset], bf16CopyParams, bf16PadParams);
            DataCopyPad(bf16Buf[bf16Base + 3 * TILE], gmUpdate_[offset], bf16CopyParams, bf16PadParams);
        }

        SetFlag<HardEvent::MTE2_V>(evtMte2ToV_);
    }

    __aicore__ inline void Compute(int32_t bufIdx, int64_t count)
    {
        int32_t base = bufIdx * BUF_LEN;
        LocalTensor<float> buf = ubBuf_.Get<float>();

        LocalTensor<float> theta = buf[base + 0 * TILE];
        LocalTensor<float> u_t = buf[base + 1 * TILE];
        LocalTensor<float> sa = buf[base + 2 * TILE]; // s -> a -> s_new (fp32)
        LocalTensor<float> ub = buf[base + 3 * TILE]; // fp32(bf16(u_t))
        LocalTensor<float> tmp = buf[base + 4 * TILE];

        LocalTensor<bfloat16_t> bf16Buf = buf.ReinterpretCast<bfloat16_t>();
        int32_t bf16Base = (base + FP32_SLOTS * TILE) * 2;
        LocalTensor<bfloat16_t> s_bf16 = bf16Buf[bf16Base + 0 * TILE]; // exp_update_diff in/out
        LocalTensor<bfloat16_t> scratch_bf16 = bf16Buf[bf16Base + 1 * TILE];

        int32_t aligned = (count + FLOAT32_PER_BLOCK - 1) / FLOAT32_PER_BLOCK * FLOAT32_PER_BLOCK;

        if constexpr (IS_BF16) {
            // param/update bf16 暂存 -> fp32
            Cast(theta, bf16Buf[bf16Base + 2 * TILE], RoundMode::CAST_NONE, aligned);
            Cast(u_t, bf16Buf[bf16Base + 3 * TILE], RoundMode::CAST_NONE, aligned);
        }

        // Step 1: s (bf16 state) -> fp32 (exact bf16 value)
        Cast(sa, s_bf16, RoundMode::CAST_NONE, aligned);

        // Step 2: ub = fp32(bf16(u_t))  (simulate update_bf16 = update.to(bf16))
        Cast(scratch_bf16, u_t, RoundMode::CAST_RINT, aligned);
        Cast(ub, scratch_bf16, RoundMode::CAST_NONE, aligned);

        // Step 3: a = bf16( s + bf16( bf16(1-beta)*ub ) )   (exp_update_diff.add_(update_bf16, alpha=1-beta), alpha 已
        // bf16)
        Muls(tmp, ub, oneMinusBeta_, aligned);
        Cast(scratch_bf16, tmp, RoundMode::CAST_RINT, aligned);
        Cast(tmp, scratch_bf16, RoundMode::CAST_NONE, aligned); // tmp = bf16((1-beta)*ub)
        Add(sa, sa, tmp, aligned);
        Cast(scratch_bf16, sa, RoundMode::CAST_RINT, aligned); // bf16(a)
        Cast(sa, scratch_bf16, RoundMode::CAST_NONE, aligned); // sa = fp32(bf16(a)) = a

        // Step 4: modified = u_t + alpha * a   (fp32) -> tmp
        Muls(tmp, sa, alphaAccel_, aligned);
        Add(tmp, u_t, tmp, aligned);

        // Step 5: param = wd*theta - lrScale*modified
        Muls(theta, theta, wdFactor_, aligned);
        Muls(tmp, tmp, lrScale_, aligned);
        Sub(theta, theta, tmp, aligned); // theta = param_out

        // Step 6: s_new = bf16( bf16(beta*a) - bf16( bf16(1-beta)*ub ) )
        Muls(sa, sa, betaAccel_, aligned); // sa = beta*a
        Cast(scratch_bf16, sa, RoundMode::CAST_RINT, aligned);
        Cast(sa, scratch_bf16, RoundMode::CAST_NONE, aligned); // sa = bf16(beta*a)
        Muls(ub, ub, oneMinusBeta_, aligned);                  // ub = (1-beta)*ub
        Cast(scratch_bf16, ub, RoundMode::CAST_RINT, aligned);
        Cast(ub, scratch_bf16, RoundMode::CAST_NONE, aligned); // ub = bf16((1-beta)*ub)
        Sub(sa, sa, ub, aligned);                              // sa = bf16(beta*a) - bf16((1-beta)*ub)
        Cast(s_bf16, sa, RoundMode::CAST_RINT, aligned);       // s_bf16 = bf16(s_new) -> output

        if constexpr (IS_BF16) {
            // param_out fp32 -> bf16 暂存 stgParam (复用 bf16 slot2)
            Cast(bf16Buf[bf16Base + 2 * TILE], theta, RoundMode::CAST_RINT, aligned);
        }

        SetFlag<HardEvent::V_MTE3>(evtVToMte3_);
    }

    __aicore__ inline void CopyOut(int64_t offset, int32_t bufIdx, int64_t count)
    {
        int32_t base = bufIdx * BUF_LEN;
        LocalTensor<float> buf = ubBuf_.Get<float>();

        LocalTensor<bfloat16_t> bf16Buf = buf.ReinterpretCast<bfloat16_t>();
        int32_t bf16Base = (base + FP32_SLOTS * TILE) * 2;

        if constexpr (!IS_BF16) {
            DataCopyExtParams fp32CopyParams{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
            DataCopyPad(gmParam_[offset], buf[base + 0 * TILE], fp32CopyParams); // param fp32
        } else {
            DataCopyExtParams bf16ParamCopy{1, static_cast<uint32_t>(count * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPad(gmParam_[offset], bf16Buf[bf16Base + 2 * TILE], bf16ParamCopy); // param bf16 暂存
        }

        // exp_update_diff (bf16 state, slot0)
        DataCopyExtParams bf16CopyParams{1, static_cast<uint32_t>(count * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPad(gmExpUpdateDiff_[offset], bf16Buf[bf16Base + 0 * TILE], bf16CopyParams);

        SetFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2_);
    }

    __aicore__ inline void Process()
    {
        if (elemThisCore_ == 0)
            return;

        uint32_t remaining = elemThisCore_;
        int32_t numTiles = (elemThisCore_ + TILE - 1) / TILE;
        int64_t offset = 0;

        uint32_t chunk0 = (remaining > TILE) ? TILE : remaining;
        CopyIn(0, 0, chunk0);

        for (int32_t i = 0; i < numTiles; i++) {
            int32_t cur = i & 1;
            int32_t nxt = 1 - cur;
            uint32_t chunk = (remaining > TILE) ? TILE : remaining;

            WaitFlag<HardEvent::MTE2_V>(evtMte2ToV_);
            Compute(cur, chunk);

            if (i > 0) {
                WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2_);
            }
            if (i + 1 < numTiles) {
                uint32_t nextRemaining = remaining - chunk;
                uint32_t nextChunk = (nextRemaining > TILE) ? TILE : nextRemaining;
                CopyIn(offset + chunk, nxt, nextChunk);
            }

            WaitFlag<HardEvent::V_MTE3>(evtVToMte3_);
            CopyOut(offset, cur, chunk);

            offset += chunk;
            remaining -= chunk;
        }
        WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2_);
    }

private:
    TPipe pipe_;
    TBuf<> ubBuf_;

    GlobalTensor<ParamT> gmParam_;
    GlobalTensor<ParamT> gmUpdate_;
    GlobalTensor<bfloat16_t> gmExpUpdateDiff_; // accel state 恒 bf16

    uint32_t totalElements_;
    float betaAccel_;
    float oneMinusBeta_;
    float alphaAccel_;
    float wdFactor_;
    float lrScale_; // adjustedLr * adaptiveScale, precomputed

    uint32_t elemPerCore_;
    uint32_t elemThisCore_;
    int64_t coreOffset_;

    event_t evtMte2ToV_;
    event_t evtVToMte3_;
    event_t evtMte3ToMte2_;
};

} // namespace mlp_muon_acc_ns

#endif // _MLP_MUON_ACC_H_
