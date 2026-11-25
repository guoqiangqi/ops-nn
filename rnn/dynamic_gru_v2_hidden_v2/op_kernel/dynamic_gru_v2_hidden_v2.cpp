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
 * \file dynamic_gru_v2_hidden_v2.cpp
 * \brief DynamicGRUV2HiddenV2 AscendC kernel (pure vector, FP32 compute domain).
 *
 * UB layout (fp32, per-gate padded):
 *   HP = AlignUp(H, 8); xw / gates / tmp are [tileRows][3][HP]; H sequences are [tileRows][HP].
 *   Every vector-op offset is a multiple of HP (32B aligned).
 *
 * Sync policy (explicit events, no UB->UB copies on the recurrent path):
 *   MTE2 -> V  : after every GM->UB load, before vector reads
 *   V -> S     : before GetValue() reads the previous hidden state
 *   V -> MTE3  : before writing results back to GM
 *   MTE3 -> V  : before reusing a UB buffer that was just written to GM (fp16 store temp)
 *   V -> MTE2  : before the next DMA overwrites a UB buffer still read by vector ops
 *                (wRow_ / xw_ / h0_ / bias_ / halfTmp_ reuse)
 */

#include "kernel_operator.h"
#include "dynamic_gru_v2_hidden_v2_tiling_data.h"

using namespace AscendC;

namespace {
constexpr int64_t ALIGN_FP32 = 8;  // 32B / 4
constexpr int64_t ALIGN_FP16 = 16; // 32B / 2

__aicore__ inline int64_t AlignUp(int64_t v, int64_t a)
{
    return (v + a - 1) / a * a;
}

// DataCopyExtParams.blockLen is in bytes (the legacy DataCopyParams is a block-count based interface);
// padding is expressed in elements of the element type and only widens the UB row to 32B.
// 32B-aligned rows go through plain DataCopy (BlockCount/BlockLen semantics are *32B blocks* there);
// unaligned rows use the padding interface with BlockLen in bytes.
__aicore__ inline DataCopyParams BlkRow(int64_t lenBytes)
{
    return DataCopyParams(1, static_cast<uint16_t>(lenBytes / 32), 0, 0);
}

__aicore__ inline DataCopyParams ByteRow(int64_t lenBytes)
{
    return DataCopyParams(1, static_cast<uint16_t>(lenBytes), 0, 0);
}

__aicore__ inline DataCopyPadParams PadOld(int64_t rightPaddingElems)
{
    DataCopyPadParams p;
    p.isPad = true;
    p.leftPadding = 0;
    p.rightPadding = static_cast<uint8_t>(rightPaddingElems);
    p.paddingValue = 0;
    return p;
}

template <typename U>
__aicore__ inline void CopyInRow(const LocalTensor<U>& dst, const GlobalTensor<U>& src, int64_t lenBytes,
                                 int64_t padElems)
{
    if (lenBytes % 32 == 0) {
        DataCopy(dst, src, BlkRow(lenBytes));
    } else {
        DataCopyPad(dst, src, ByteRow(lenBytes), PadOld(padElems));
    }
}

template <typename U>
__aicore__ inline void CopyOutRow(const GlobalTensor<U>& dst, const LocalTensor<U>& src, int64_t lenBytes)
{
    if (lenBytes % 32 == 0) {
        DataCopy(dst, src, BlkRow(lenBytes));
    } else {
        DataCopyPad(dst, src, ByteRow(lenBytes));
    }
}
} // namespace

template <typename T>
class DynamicGruV2HiddenV2Kernel {
public:
    __aicore__ inline DynamicGruV2HiddenV2Kernel() = default;

    __aicore__ inline void Init(GM_ADDR xWeightInput, GM_ADDR weightHidden, GM_ADDR biasHidden, GM_ADDR seqLength,
                                GM_ADDR initH, GM_ADDR y, GM_ADDR outputH, GM_ADDR update, GM_ADDR reset, GM_ADDR newG,
                                GM_ADDR hiddenNew, GM_ADDR workspace,
                                const DynamicGruV2HiddenV2TilingData* tiling)
    {
        (void)workspace;
        td_ = tiling;
        T_ = td_->timeStep;
        B_ = td_->batch;
        H_ = td_->hiddenSize;
        HP_ = AlignUp(H_, ALIGN_FP32);
        hasBias_ = td_->hasBias != 0;
        hasSeq_ = td_->hasSeq != 0;
        seqIsMask_ = td_->seqIsMask != 0;
        hasInit_ = td_->hasInit != 0;
        isTraining_ = td_->isTraining != 0;
        direction_ = td_->direction;
        tileRows_ = td_->tileRows;

        xwGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xWeightInput), T_ * B_ * 3 * H_);
        wGmF_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weightHidden), 3 * H_ * H_);
        wGmH_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weightHidden), 3 * H_ * H_);
        if (hasBias_) {
            biasGmF_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(biasHidden), 3 * H_);
            biasGmH_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(biasHidden), 3 * H_);
        }
        if (hasSeq_) {
            if (seqIsMask_) {
                seqGmH_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(seqLength), T_ * B_ * H_);
            } else {
                seqGmI_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(seqLength), B_);
            }
        }
        if (hasInit_) {
            initGmF_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initH), B_ * H_);
            initGmH_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(initH), B_ * H_);
        }
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), T_ * B_ * H_);
        ohGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outputH), T_ * B_ * H_);
        updGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(update), T_ * B_ * H_);
        rstGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(reset), T_ * B_ * H_);
        newGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(newG), T_ * B_ * H_);
        hnGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(hiddenNew), T_ * B_ * H_);

        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        int64_t rowStart = blockIdx * td_->rowsPerCore;
        if (rowStart >= B_ || td_->rowsPerCore <= 0) {
            return;
        }
        int64_t rows = td_->rowsPerCore;
        if (rowStart + rows > B_) {
            rows = B_ - rowStart;
        }
        int64_t chunks = (rows + tileRows_ - 1) / tileRows_;
        for (int64_t c = 0; c < chunks; ++c) {
            int64_t chunkStart = rowStart + c * tileRows_;
            int64_t tr = tileRows_;
            if (chunkStart + tr > rowStart + rows) {
                tr = rowStart + rows - chunkStart;
            }
            RunTile(chunkStart, tr);
        }
    }

private:
    __aicore__ inline void InitBuffers()
    {
        int64_t tr = tileRows_;
        int64_t gp = 3 * HP_;
        int64_t szXw = tr * gp * static_cast<int64_t>(sizeof(float));
        int64_t szH = tr * HP_ * static_cast<int64_t>(sizeof(float));
        int64_t szGateRow = gp * static_cast<int64_t>(sizeof(float));
        int64_t szHalf = AlignUp(gp, ALIGN_FP16) * static_cast<int64_t>(sizeof(half));

        pipe_.InitBuffer(bufXw_, szXw);
        pipe_.InitBuffer(bufGates_, szXw);
        pipe_.InitBuffer(bufTmp_, szXw);
        pipe_.InitBuffer(bufH0_, szH);
        pipe_.InitBuffer(bufH1_, szH);
        pipe_.InitBuffer(bufR_, szH);
        pipe_.InitBuffer(bufZ_, szH);
        pipe_.InitBuffer(bufN_, szH);
        pipe_.InitBuffer(bufW_, szGateRow);
        pipe_.InitBuffer(bufBias_, szGateRow);
        pipe_.InitBuffer(bufHalf_, szHalf);
        pipe_.InitBuffer(bufMask_, szH);
        pipe_.InitBuffer(bufNTmp_, szH);

        xw_ = bufXw_.Get<float>();
        gates_ = bufGates_.Get<float>();
        tmp_ = bufTmp_.Get<float>();
        h0_ = bufH0_.Get<float>();
        h1_ = bufH1_.Get<float>();
        rGate_ = bufR_.Get<float>();
        zGate_ = bufZ_.Get<float>();
        nGate_ = bufN_.Get<float>();
        wRow_ = bufW_.Get<float>();
        bias_ = bufBias_.Get<float>();
        halfTmp_ = bufHalf_.Get<half>();
        maskBuf_ = bufMask_.Get<float>();
        nTmp_ = bufNTmp_.Get<float>();
    }

    // ---- explicit cross-pipe syncs -------------------------------------------------------------
    __aicore__ inline void SyncM2toV()
    {
        event_t id = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(id);
        WaitFlag<HardEvent::MTE2_V>(id);
    }

    __aicore__ inline void SyncVtoM2()
    {
        event_t id = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(id);
        WaitFlag<HardEvent::V_MTE2>(id);
    }

    __aicore__ inline void SyncVtoS()
    {
        event_t id = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(id);
        WaitFlag<HardEvent::V_S>(id);
    }

    __aicore__ inline void SyncVtoM3()
    {
        event_t id = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(id);
        WaitFlag<HardEvent::V_MTE3>(id);
    }

    __aicore__ inline void SyncM2toS()
    {
        event_t id = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(id);
        WaitFlag<HardEvent::MTE2_S>(id);
    }

    __aicore__ inline void SyncM3toV()
    {
        event_t id = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(id);
        WaitFlag<HardEvent::MTE3_V>(id);
    }

    // ---- per-tile main loop -------------------------------------------------------------------
    __aicore__ inline void RunTile(int64_t rowStart, int64_t tr)
    {
        LoadInitialH(rowStart, tr);
        LocalTensor<float> prevH = h0_;
        LocalTensor<float> curH = h1_;

        for (int64_t i = 0; i < T_; ++i) {
            int64_t t = (direction_ == 1) ? (T_ - 1 - i) : i;
            LoadXw(t, rowStart, tr);
            ComputeHiddenGates(tr, prevH);
            ComputeGates(t, rowStart, tr, prevH, curH);
            StoreStep(t, rowStart, tr, curH);
            // swap hidden buffers: next step's prevH was produced by vector ops of this step
            LocalTensor<float> swap = prevH;
            prevH = curH;
            curH = swap;
        }
    }

    __aicore__ inline void LoadInitialH(int64_t rowStart, int64_t tr)
    {
        // h0_ is read by vector ops of the previous tile/chunk: order those reads before the next MTE2 load.
        SyncVtoM2();
        for (int64_t r = 0; r < tr; ++r) {
            if (hasInit_) {
                if constexpr (std::is_same_v<T, float>) {
                    CopyInRow(h0_[r * HP_], initGmF_[(rowStart + r) * H_], H_ * static_cast<int64_t>(sizeof(float)),
                              AlignUp(H_, ALIGN_FP32) - H_);
                } else {
                    SyncVtoM2();
                    CopyInRow(halfTmp_, initGmH_[(rowStart + r) * H_], H_ * static_cast<int64_t>(sizeof(half)),
                              AlignUp(H_, ALIGN_FP16) - H_);
                    SyncM2toV();
                    Cast(h0_[r * HP_], halfTmp_, RoundMode::CAST_NONE, static_cast<uint32_t>(HP_));
                    PipeBarrier<PIPE_V>();
                    SyncM3toV();
                }
            } else {
                Duplicate(h0_[r * HP_], 0.0f, static_cast<uint32_t>(HP_));
                PipeBarrier<PIPE_V>();
            }
        }
        SyncM2toV();
        if (hasInit_) {
            SyncM2toS();
        }
    }

    __aicore__ inline void LoadXw(int64_t t, int64_t rowStart, int64_t tr)
    {
        // xw_ is read by vector ops of the previous time step: order those reads before this MTE2 load.
        SyncVtoM2();
        for (int64_t r = 0; r < tr; ++r) {
            int64_t base = (t * B_ + rowStart + r) * 3 * H_;
            for (int64_t g = 0; g < 3; ++g) {
                CopyInRow(xw_[r * 3 * HP_ + g * HP_], xwGm_[base + g * H_],
                          H_ * static_cast<int64_t>(sizeof(float)), HP_ - H_);
            }
        }
        SyncM2toV();
    }

    // gates[r][g] = sum_k h_prev[r][k] * W[k][g]  (weight_hidden is stored as [H, 3H])
    __aicore__ inline void ComputeHiddenGates(int64_t tr, LocalTensor<float>& prevH)
    {
        for (int64_t r = 0; r < tr; ++r) {
            for (int64_t g = 0; g < 3; ++g) {
                Duplicate(gates_[r * 3 * HP_ + g * HP_], 0.0f, static_cast<uint32_t>(HP_));
            }
        }
        PipeBarrier<PIPE_V>();
        // prevH is produced by vector ops of the previous step (or by Duplicate/MTE2 on the first step):
        // one V->S sync before the scalar-read loop is enough, prevH is not modified inside it.
        SyncVtoS();

        for (int64_t k = 0; k < H_; ++k) {
            LoadWeightRow(k);
            SyncM2toV();
            for (int64_t r = 0; r < tr; ++r) {
                float hval = prevH.GetValue(static_cast<uint32_t>(r * HP_ + k));
                for (int64_t g = 0; g < 3; ++g) {
                    int64_t go = r * 3 * HP_ + g * HP_;
                    Muls(tmp_[go], wRow_[g * HP_], hval, static_cast<uint32_t>(HP_));
                    PipeBarrier<PIPE_V>();
                    Add(gates_[go], gates_[go], tmp_[go], static_cast<uint32_t>(HP_));
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        if (hasBias_) {
            LoadBias();
            SyncM2toV();
            for (int64_t r = 0; r < tr; ++r) {
                for (int64_t g = 0; g < 3; ++g) {
                    int64_t go = r * 3 * HP_ + g * HP_;
                    Add(gates_[go], gates_[go], bias_[g * HP_], static_cast<uint32_t>(HP_));
                    PipeBarrier<PIPE_V>();
                }
            }
        }
    }

    __aicore__ inline void LoadWeightRow(int64_t k)
    {
        // wRow_ is re-loaded every k iteration and read by the vector Muls of the previous k:
        // without this V->MTE2 barrier the DMA may overwrite the row while vector still reads it.
        SyncVtoM2();
        int64_t base = k * 3 * H_;
        if constexpr (std::is_same_v<T, float>) {
            for (int64_t g = 0; g < 3; ++g) {
                CopyInRow(wRow_[g * HP_], wGmF_[base + g * H_], H_ * static_cast<int64_t>(sizeof(float)),
                          HP_ - H_);
            }
        } else {
            for (int64_t g = 0; g < 3; ++g) {
                SyncVtoM2();
                CopyInRow(halfTmp_, wGmH_[base + g * H_], H_ * static_cast<int64_t>(sizeof(half)),
                          AlignUp(H_, ALIGN_FP16) - H_);
                SyncM2toV();
                Cast(wRow_[g * HP_], halfTmp_, RoundMode::CAST_NONE, static_cast<uint32_t>(HP_));
                PipeBarrier<PIPE_V>();
                SyncM3toV();
            }
        }
    }

    __aicore__ inline void LoadBias()
    {
        SyncVtoM2();
        if constexpr (std::is_same_v<T, float>) {
            for (int64_t g = 0; g < 3; ++g) {
                CopyInRow(bias_[g * HP_], biasGmF_[g * H_], H_ * static_cast<int64_t>(sizeof(float)), HP_ - H_);
            }
        } else {
            for (int64_t g = 0; g < 3; ++g) {
                SyncVtoM2();
                CopyInRow(halfTmp_, biasGmH_[g * H_], H_ * static_cast<int64_t>(sizeof(half)),
                          AlignUp(H_, ALIGN_FP16) - H_);
                SyncM2toV();
                Cast(bias_[g * HP_], halfTmp_, RoundMode::CAST_NONE, static_cast<uint32_t>(HP_));
                PipeBarrier<PIPE_V>();
                SyncM3toV();
            }
        }
    }

    __aicore__ inline void ComputeGates(int64_t t, int64_t rowStart, int64_t tr, LocalTensor<float>& prevH,
                                        LocalTensor<float>& curH)
    {
        const int64_t gz = td_->gateZ;
        const int64_t gr = td_->gateR;
        const int64_t gn = td_->gateN;
        for (int64_t r = 0; r < tr; ++r) {
            int64_t ro = r * HP_;
            int64_t gb = r * 3 * HP_;
            Add(rGate_[ro], xw_[gb + gr * HP_], gates_[gb + gr * HP_], static_cast<uint32_t>(HP_));
            PipeBarrier<PIPE_V>();
            Sigmoid(rGate_[ro], rGate_[ro], static_cast<uint32_t>(HP_));
            PipeBarrier<PIPE_V>();

            Add(zGate_[ro], xw_[gb + gz * HP_], gates_[gb + gz * HP_], static_cast<uint32_t>(HP_));
            PipeBarrier<PIPE_V>();
            Sigmoid(zGate_[ro], zGate_[ro], static_cast<uint32_t>(HP_));
            PipeBarrier<PIPE_V>();

            // hidden_new = W_hn_n h + b_n is the n-gate slice of gates_; no UB->UB copy is needed
            // (gates_ is not overwritten afterwards, and the slice feeds both the candidate and the output).
            // new = tanh(xw_n + r * hn)  (tanh writes to a separate buffer: in-place dst==src is unsafe)
            Mul(nTmp_[ro], rGate_[ro], gates_[gb + gn * HP_], static_cast<uint32_t>(HP_));
            PipeBarrier<PIPE_V>();
            Add(nTmp_[ro], nTmp_[ro], xw_[gb + gn * HP_], static_cast<uint32_t>(HP_));
            PipeBarrier<PIPE_V>();
            Tanh(nGate_[ro], nTmp_[ro], static_cast<uint32_t>(HP_));
            PipeBarrier<PIPE_V>();

            // h = n + z * (h_prev - n)
            Sub(curH[ro], prevH[ro], nGate_[ro], static_cast<uint32_t>(HP_));
            PipeBarrier<PIPE_V>();
            Mul(curH[ro], curH[ro], zGate_[ro], static_cast<uint32_t>(HP_));
            PipeBarrier<PIPE_V>();
            Add(curH[ro], curH[ro], nGate_[ro], static_cast<uint32_t>(HP_));
            PipeBarrier<PIPE_V>();
        }
        if (hasSeq_) {
            ApplyMask(t, rowStart, tr, prevH, curH);
        }
    }

    // h = (h - h_prev) * mask + h_prev ; the int32-length form is expressed as a per-row 0/1 mask so that
    // no UB->UB copy is needed (keeps the recurrent buffer written by vector ops only).
    __aicore__ inline void ApplyMask(int64_t t, int64_t rowStart, int64_t tr, LocalTensor<float>& prevH,
                                     LocalTensor<float>& curH)
    {
        for (int64_t r = 0; r < tr; ++r) {
            int64_t ro = r * HP_;
            if (seqIsMask_) {
                SyncVtoM2();
                int64_t hbase = (t * B_ + rowStart + r) * H_;
                CopyInRow(halfTmp_, seqGmH_[hbase], H_ * static_cast<int64_t>(sizeof(half)),
                          AlignUp(H_, ALIGN_FP16) - H_);
                SyncM2toV();
                Cast(maskBuf_[ro], halfTmp_, RoundMode::CAST_NONE, static_cast<uint32_t>(HP_));
                PipeBarrier<PIPE_V>();
                SyncM3toV();
                Sub(tmp_[ro], curH[ro], prevH[ro], static_cast<uint32_t>(HP_));
                PipeBarrier<PIPE_V>();
                Mul(tmp_[ro], tmp_[ro], maskBuf_[ro], static_cast<uint32_t>(HP_));
                PipeBarrier<PIPE_V>();
                Add(curH[ro], tmp_[ro], prevH[ro], static_cast<uint32_t>(HP_));
                PipeBarrier<PIPE_V>();
            } else {
                int32_t len = seqGmI_.GetValue(static_cast<uint32_t>(rowStart + r));
                float m = (t < static_cast<int64_t>(len)) ? 1.0f : 0.0f;
                Sub(tmp_[ro], curH[ro], prevH[ro], static_cast<uint32_t>(HP_));
                PipeBarrier<PIPE_V>();
                Muls(tmp_[ro], tmp_[ro], m, static_cast<uint32_t>(HP_));
                PipeBarrier<PIPE_V>();
                Add(curH[ro], tmp_[ro], prevH[ro], static_cast<uint32_t>(HP_));
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void StoreOne(GlobalTensor<T>& gm, int64_t t, int64_t rowStart, int64_t tr,
                                    LocalTensor<float>& src)
    {
        for (int64_t r = 0; r < tr; ++r) {
            int64_t base = (t * B_ + rowStart + r) * H_;
            if constexpr (std::is_same_v<T, float>) {
                CopyOutRow(gm[base], src[r * HP_], H_ * static_cast<int64_t>(sizeof(float)));
            } else {
                Cast(halfTmp_, src[r * HP_], RoundMode::CAST_RINT, static_cast<uint32_t>(H_));
                // SYNC-06: 跨 pipe 出 GM 不能用 PipeBarrier<PIPE_V>，必须显式 V->MTE3
                SyncVtoM3();
                CopyOutRow(gm[base], halfTmp_, H_ * static_cast<int64_t>(sizeof(half)));
                SyncM3toV();
            }
        }
    }

    __aicore__ inline void StoreGateSlice(GlobalTensor<T>& gm, int64_t t, int64_t rowStart, int64_t tr,
                                          int64_t gateIdx)
    {
        for (int64_t r = 0; r < tr; ++r) {
            int64_t base = (t * B_ + rowStart + r) * H_;
            LocalTensor<float> src = gates_[r * 3 * HP_ + gateIdx * HP_];
            if constexpr (std::is_same_v<T, float>) {
                CopyOutRow(gm[base], src, H_ * static_cast<int64_t>(sizeof(float)));
            } else {
                Cast(halfTmp_, src, RoundMode::CAST_RINT, static_cast<uint32_t>(H_));
                // SYNC-06: 跨 pipe 出 GM 不能用 PipeBarrier<PIPE_V>，必须显式 V->MTE3
                SyncVtoM3();
                CopyOutRow(gm[base], halfTmp_, H_ * static_cast<int64_t>(sizeof(half)));
                SyncM3toV();
            }
        }
    }

    __aicore__ inline void StoreStep(int64_t t, int64_t rowStart, int64_t tr, LocalTensor<float>& curH)
    {
        SyncVtoM3();
        StoreOne(yGm_, t, rowStart, tr, curH);
        StoreOne(ohGm_, t, rowStart, tr, curH);
        if (isTraining_) {
            SyncVtoM3();
            StoreOne(updGm_, t, rowStart, tr, zGate_);
            SyncVtoM3();
            StoreOne(rstGm_, t, rowStart, tr, rGate_);
            SyncVtoM3();
            StoreOne(newGm_, t, rowStart, tr, nGate_);
            SyncVtoM3();
            StoreGateSlice(hnGm_, t, rowStart, tr, td_->gateN);
        }
        // the stores above read UB buffers (curH / gate tensors) that the next time step overwrites:
        // order MTE3 before the following vector writes, otherwise the async copy is silently clobbered.
        SyncM3toV();
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> bufXw_, bufGates_, bufTmp_;
    TBuf<TPosition::VECCALC> bufH0_, bufH1_;
    TBuf<TPosition::VECCALC> bufR_, bufZ_, bufN_;
    TBuf<TPosition::VECCALC> bufW_, bufBias_, bufHalf_, bufMask_, bufNTmp_;

    LocalTensor<float> xw_, gates_, tmp_, h0_, h1_;
    LocalTensor<float> rGate_, zGate_, nGate_;
    LocalTensor<float> wRow_, bias_, maskBuf_, nTmp_;
    LocalTensor<half> halfTmp_;

    GlobalTensor<float> xwGm_, wGmF_, biasGmF_, initGmF_;
    GlobalTensor<half> wGmH_, biasGmH_, initGmH_, seqGmH_;
    GlobalTensor<int32_t> seqGmI_;
    GlobalTensor<T> yGm_, ohGm_, updGm_, rstGm_, newGm_, hnGm_;

    const DynamicGruV2HiddenV2TilingData* td_{nullptr};
    int64_t T_{0}, B_{0}, H_{0}, HP_{0}, tileRows_{0};
    bool hasBias_{false}, hasSeq_{false}, seqIsMask_{false}, hasInit_{false}, isTraining_{false};
    int64_t direction_{0};
};

extern "C" __global__ __aicore__ void dynamic_gru_v2_hidden_v2(GM_ADDR xWeightInput, GM_ADDR weightHidden,
                                                            GM_ADDR biasHidden, GM_ADDR seqLength, GM_ADDR initH,
                                                            GM_ADDR y, GM_ADDR outputH, GM_ADDR update, GM_ADDR reset,
                                                            GM_ADDR newG, GM_ADDR hiddenNew, GM_ADDR workspace,
                                                            GM_ADDR tiling)
{
    if (tiling == nullptr) {
        return;
    }
    REGISTER_TILING_DEFAULT(DynamicGruV2HiddenV2TilingData);
    // pure vector op: AIV only (no cube/matmul object is registered in this kernel)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA_WITH_STRUCT(DynamicGruV2HiddenV2TilingData, tilingData, tiling);
    // DTYPE_Y selects the storage instance: instance 0 = float (FP32 path), 1 = half.
    DynamicGruV2HiddenV2Kernel<DTYPE_Y> op;
    op.Init(xWeightInput, weightHidden, biasHidden, seqLength, initH, y, outputH, update, reset, newG, hiddenNew,
            workspace, &tilingData);
    op.Process();
}
