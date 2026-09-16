/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_RNN_DYNAMIC_AUGRU_OP_KERNEL_ARCH35_DYNAMIC_AUGRU_BASE_H_
#define OPS_RNN_DYNAMIC_AUGRU_OP_KERNEL_ARCH35_DYNAMIC_AUGRU_BASE_H_

#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"

namespace DynamicAUGRU {
using namespace AscendC;

constexpr uint32_t kSequenceNone = 0;
constexpr uint32_t kSequenceLength = 1;
constexpr uint32_t kSequenceMask = 2;
constexpr uint32_t kGateOrderZrh = 0;
constexpr uint32_t kFpBufferCount = 10;

constexpr MatmulConfig kMatmulConfig = GetMDLConfig(true, false, 0, false, false, false, true);

// Fuse the pointwise phase across the complete per-core batch interval.
// Projection and state buffers are written by other VF/Cube invocations.
template<typename StateT>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void SimtCubeStep(
    __gm__ volatile float* gx, __gm__ volatile float* gh, __gm__ volatile float* state,
    __gm__ half* att, __gm__ int32_t* length, __gm__ half* mask,
    __gm__ StateT* y, __gm__ StateT* oh, __gm__ StateT* oz, __gm__ StateT* oza,
    __gm__ StateT* orr, __gm__ StateT* on, __gm__ StateT* ohn,
    int64_t t, int64_t batch, int64_t hidden, int order, int mode, int64_t first, int64_t end) {
  for (int64_t j = first * hidden + Simt::GetThreadIdx(); j < end * hidden; j += 512) {
    int64_t b = j / hidden, h = j % hidden, row = b * 3 * hidden;
    int64_t xr = t * batch * 3 * hidden + row;
    int64_t zc = (order == 0 ? 0 : hidden) + h, rc = (order == 0 ? hidden : 0) + h;
    float z = 1.0F / (1.0F + Simt::Exp(-(gx[xr + zc] + gh[row + zc])));
    float r = 1.0F / (1.0F + Simt::Exp(-(gx[xr + rc] + gh[row + rc])));
    float hn = gh[row + 2 * hidden + h];
    float rn = r * hn;
    float n = Simt::Tanh(gx[xr + 2 * hidden + h] + rn);
    float za = (1.0F - static_cast<float>(att[t * batch + b])) * z;
    float prev = state[j];
    float delta = prev - n;
    float mix = za * delta;
    float next = n + mix;
    int64_t out = t * batch * hidden + j;
    if (mode == 1 && t >= length[b]) next = prev;
    if (mode == 2) {
      float difference = next - prev;
      float masked = static_cast<float>(mask[out]) * difference;
      next = prev + masked;
    }
    state[j] = next;
    StateT result = static_cast<StateT>(next);
    y[out] = result;
    oh[out] = result;
    oz[out] = static_cast<StateT>(z);
    oza[out] = static_cast<StateT>(za);
    orr[out] = static_cast<StateT>(r);
    on[out] = static_cast<StateT>(n);
    ohn[out] = static_cast<StateT>(hn);
  }
  Simt::ThreadFence();
}

template <typename StateT>
class DynamicAUGRUBase {
 public:
  TPipe pipe;
  matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, half>,
                 matmul::MatmulType<TPosition::GM, CubeFormat::ND, half>,
                 matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                 matmul::MatmulType<TPosition::GM, CubeFormat::ND, StateT>, kMatmulConfig>
      inputMM;
  matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                 matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                 matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                 matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>, kMatmulConfig>
      hiddenMM;

  __aicore__ inline DynamicAUGRUBase() = default;

  __aicore__ inline void Init(GM_ADDR x, GM_ADDR weightInput, GM_ADDR weightHidden, GM_ADDR weightAtt,
                              GM_ADDR biasInput, GM_ADDR biasHidden, GM_ADDR sequenceLength, GM_ADDR initH,
                              GM_ADDR y, GM_ADDR outputH, GM_ADDR update, GM_ADDR updateAtt, GM_ADDR reset,
                              GM_ADDR newState, GM_ADDR hiddenNew, GM_ADDR workspace,
                              const DynamicAUGRUTilingData *tilingData) {
    tilingData_ = tilingData;
    const int64_t cores = tilingData_->usedAicCoreNum;
    const int64_t core = GetBlockIdx();
    batchStart_ = tilingData_->batchSize * core / cores;
    batchEnd_ = tilingData_->batchSize * (core + 1) / cores;
    const int64_t rows = tilingData_->timeSize * tilingData_->batchSize;
    inputRowStart_ = rows * core / cores;
    inputRowCount_ = rows * (core + 1) / cores - inputRowStart_;
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x));
    weightInputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(weightInput));
    weightHiddenGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(weightHidden));
    attentionGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(weightAtt));
    if (tilingData_->hasBiasInput != 0U) {
      biasInputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateT *>(biasInput));
    }
    if (tilingData_->hasBiasHidden != 0U) {
      biasHiddenGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateT *>(biasHidden));
    }
    if (tilingData_->sequenceMode == kSequenceLength) {
      sequenceLengthGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(sequenceLength));
    } else if (tilingData_->sequenceMode == kSequenceMask) {
      sequenceMaskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(sequenceLength));
    }
    if (tilingData_->hasInitH != 0U) {
      initHGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateT *>(initH));
    }

    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateT *>(y));
    outputHGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateT *>(outputH));
    updateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateT *>(update));
    updateAttGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateT *>(updateAtt));
    resetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateT *>(reset));
    newGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateT *>(newState));
    hiddenNewGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateT *>(hiddenNew));

    inputProjectionGm_.SetGlobalBuffer(
        reinterpret_cast<__gm__ float *>(workspace + tilingData_->inputProjectionOffset));
    hiddenProjectionGm_.SetGlobalBuffer(
        reinterpret_cast<__gm__ float *>(workspace + tilingData_->hiddenProjectionOffset));
    stateFp32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspace + tilingData_->stateFp32Offset));
    weightHiddenFp32Gm_.SetGlobalBuffer(
        reinterpret_cast<__gm__ float *>(workspace + tilingData_->weightHiddenFp32Offset));
    biasHiddenFp32Gm_.SetGlobalBuffer(
        reinterpret_cast<__gm__ float *>(workspace + tilingData_->weightHiddenFp32Offset) +
        3 * tilingData_->hiddenSize * tilingData_->hiddenSize);

    const uint64_t fpBytes = static_cast<uint64_t>(kFpBufferCount) * tilingData_->tileHidden * sizeof(float);
    const uint64_t stateBytes = static_cast<uint64_t>(2) * tilingData_->tileHidden * sizeof(StateT);
    const uint64_t halfBytes = static_cast<uint64_t>(2) * tilingData_->tileHidden * sizeof(half);
    pipe.InitBuffer(fpBuffer_, fpBytes);
    pipe.InitBuffer(stateBuffer_, stateBytes);
    pipe.InitBuffer(halfBuffer_, halfBytes);
  }

  __aicore__ inline void Process() {
    ComputeInputProjection();
    SyncAll();
    InitializeState();
    // Convert invariant hidden weights/bias once, not at every time step.
    if (GetBlockIdx() == 0) {
      ConvertToFp32(weightHiddenFp32Gm_, weightHiddenGm_,
                    3 * tilingData_->hiddenSize * tilingData_->hiddenSize);
      if (tilingData_->hasBiasHidden != 0U) {
        ConvertToFp32(biasHiddenFp32Gm_, biasHiddenGm_, 3 * tilingData_->hiddenSize);
      }
    }
    SyncAll();

    for (int64_t t = 0; t < tilingData_->timeSize; ++t) {
      ComputeHiddenProjection();
      SyncAll();
      ComputeOneTimeStep(t);
      SyncAll();
    }
  }

 private:
  __aicore__ inline void ComputeInputProjection() {
    inputMM.SetTensorA(xGm_[inputRowStart_ * tilingData_->inputSize]);
    inputMM.SetTensorB(weightInputGm_);
    inputMM.SetTail(inputRowCount_, 3 * tilingData_->hiddenSize);
    if (tilingData_->hasBiasInput != 0U) {
      inputMM.SetBias(biasInputGm_);
    }
    inputMM.IterateAll(inputProjectionGm_[inputRowStart_ * 3 * tilingData_->hiddenSize], false);
    inputMM.End();
  }

  __aicore__ inline void ComputeHiddenProjection() {
    // HF32 truncates the mantissa; recurrence must retain FP32 precision.
    hiddenMM.SetHF32(false, 0);
    hiddenMM.SetTensorA(stateFp32Gm_[batchStart_ * tilingData_->hiddenSize]);
    hiddenMM.SetTensorB(weightHiddenFp32Gm_);
    hiddenMM.SetTail(batchEnd_ - batchStart_, 3 * tilingData_->hiddenSize);
    if (tilingData_->hasBiasHidden != 0U) {
      hiddenMM.SetBias(biasHiddenFp32Gm_);
    }
    hiddenMM.IterateAll(hiddenProjectionGm_[batchStart_ * 3 * tilingData_->hiddenSize], false);
    hiddenMM.End();
  }

  __aicore__ inline void InitializeState() {
    LocalTensor<float> fp = fpBuffer_.Get<float>();
    LocalTensor<float> hPrev = fp;
    LocalTensor<StateT> stateIn = stateBuffer_.Get<StateT>();
    const int64_t hidden = tilingData_->hiddenSize;
    for (int64_t b = batchStart_; b < batchEnd_; ++b) {
      for (int64_t h = 0; h < hidden; h += tilingData_->tileHidden) {
        const uint32_t count = static_cast<uint32_t>(Min(tilingData_->tileHidden, hidden - h));
        const int64_t offset = b * hidden + h;
        if (tilingData_->hasInitH == 0U) {
          Duplicate(hPrev, 0.0F, count);
        } else if constexpr (std::is_same<StateT, float>::value) {
          CopyIn(hPrev, initHGm_[offset], count);
          MTE2ToVSync();
        } else {
          CopyIn(stateIn, initHGm_[offset], count);
          MTE2ToVSync();
          Cast(hPrev, stateIn, RoundMode::CAST_NONE, count);
        }
        VToMTE3Sync();
        CopyOut(stateFp32Gm_[offset], hPrev, count);
        MTE3ToVSync();
        MTE3ToMTE2Sync();
      }
    }
  }

  template <typename T>
  __aicore__ inline void ConvertToFp32(const GlobalTensor<float> &dst,
                                       const GlobalTensor<T> &src, int64_t elements) {
    LocalTensor<float> value = fpBuffer_.Get<float>();
    LocalTensor<T> input = halfBuffer_.Get<T>();
    for (int64_t offset = 0; offset < elements; offset += tilingData_->tileHidden) {
      const uint32_t count = static_cast<uint32_t>(Min(tilingData_->tileHidden, elements - offset));
      if constexpr (std::is_same<T, float>::value) {
        CopyIn(value, src[offset], count);
        MTE2ToVSync();
      } else {
        CopyIn(input, src[offset], count);
        MTE2ToVSync();
        Cast(value, input, RoundMode::CAST_NONE, count);
      }
      VToMTE3Sync();
      CopyOut(dst[offset], value, count);
      MTE3ToVSync();
      MTE3ToMTE2Sync();
    }
  }

  __aicore__ inline void ComputeOneTimeStepSimt(int64_t timeIndex) {
    if ASCEND_IS_AIV {
      Simt::VF_CALL<SimtCubeStep<StateT>>(Simt::Dim3(512),
          const_cast<__gm__ float*>(inputProjectionGm_.GetPhyAddr()), const_cast<__gm__ float*>(hiddenProjectionGm_.GetPhyAddr()), const_cast<__gm__ float*>(stateFp32Gm_.GetPhyAddr()),
          const_cast<__gm__ half*>(attentionGm_.GetPhyAddr()),
          tilingData_->sequenceMode == kSequenceLength ?
              const_cast<__gm__ int32_t*>(sequenceLengthGm_.GetPhyAddr()) : nullptr,
          tilingData_->sequenceMode == kSequenceMask ?
              const_cast<__gm__ half*>(sequenceMaskGm_.GetPhyAddr()) : nullptr,
          const_cast<__gm__ StateT*>(yGm_.GetPhyAddr()), const_cast<__gm__ StateT*>(outputHGm_.GetPhyAddr()), const_cast<__gm__ StateT*>(updateGm_.GetPhyAddr()), const_cast<__gm__ StateT*>(updateAttGm_.GetPhyAddr()),
          const_cast<__gm__ StateT*>(resetGm_.GetPhyAddr()), const_cast<__gm__ StateT*>(newGm_.GetPhyAddr()), const_cast<__gm__ StateT*>(hiddenNewGm_.GetPhyAddr()),
          timeIndex, tilingData_->batchSize, tilingData_->hiddenSize, static_cast<int>(tilingData_->gateOrder),
          static_cast<int>(tilingData_->sequenceMode), batchStart_, batchEnd_);
    }
    PipeBarrier<PIPE_ALL>();
  }

  __aicore__ inline void ComputeOneTimeStep(int64_t timeIndex) {
    // Amortize the SIMT launch across enough independent batch rows.
    if (tilingData_->batchSize >= 128) {
      ComputeOneTimeStepSimt(timeIndex);
      return;
    }
    LocalTensor<float> fp = fpBuffer_.Get<float>();
    const int64_t stride = tilingData_->tileHidden;
    LocalTensor<float> gateX = fp;
    LocalTensor<float> hiddenNew = fp[stride];
    LocalTensor<float> hPrev = fp[2 * stride];
    LocalTensor<float> update = fp[3 * stride];
    LocalTensor<float> updateAttention = fp[4 * stride];
    LocalTensor<float> reset = fp[5 * stride];
    LocalTensor<float> candidate = fp[6 * stride];
    LocalTensor<float> tmp = fp[7 * stride];
    LocalTensor<float> result = fp[8 * stride];
    LocalTensor<float> mask = fp[9 * stride];
    LocalTensor<half> halfInOut = halfBuffer_.Get<half>();

    const int64_t hidden = tilingData_->hiddenSize;
    const int64_t gateWidth = 3 * hidden;
    const int64_t zGate = tilingData_->gateOrder == kGateOrderZrh ? 0 : 1;
    const int64_t rGate = tilingData_->gateOrder == kGateOrderZrh ? 1 : 0;
    for (int64_t b = batchStart_; b < batchEnd_; ++b) {
      const float attention = static_cast<float>(attentionGm_.GetValue(timeIndex * tilingData_->batchSize + b));
      bool batchValid = true;
      if (tilingData_->sequenceMode == kSequenceLength) {
        batchValid = timeIndex < static_cast<int64_t>(sequenceLengthGm_.GetValue(b));
      }
      for (int64_t h = 0; h < hidden; h += tilingData_->tileHidden) {
        const uint32_t count = static_cast<uint32_t>(Min(tilingData_->tileHidden, hidden - h));
        const int64_t projectionRow = (timeIndex * tilingData_->batchSize + b) * gateWidth;
        const int64_t hiddenRow = b * gateWidth;
        const int64_t stateOffset = b * hidden + h;

        LoadProjectionGate(gateX, hiddenNew, projectionRow, hiddenRow, zGate, h, count);
        Add(update, gateX, hiddenNew, count);
        PipeBarrier<PIPE_V>();
        Sigmoid(update, update, count);

        LoadProjectionGate(gateX, hiddenNew, projectionRow, hiddenRow, rGate, h, count);
        Add(reset, gateX, hiddenNew, count);
        PipeBarrier<PIPE_V>();
        Sigmoid(reset, reset, count);

        // Candidate hidden projection is retained as the hidden_new output.
        LoadProjectionGate(gateX, hiddenNew, projectionRow, hiddenRow, 2, h, count);
        Mul(tmp, reset, hiddenNew, count);
        PipeBarrier<PIPE_V>();
        Add(tmp, gateX, tmp, count);
        PipeBarrier<PIPE_V>();
        Tanh(candidate, tmp, count);

        CopyIn(hPrev, stateFp32Gm_[stateOffset], count);
        MTE2ToVSync();
        Muls(updateAttention, update, 1.0F - attention, count);
        Sub(tmp, hPrev, candidate, count);
        PipeBarrier<PIPE_V>();
        Mul(tmp, updateAttention, tmp, count);
        PipeBarrier<PIPE_V>();
        Add(result, candidate, tmp, count);

        if (tilingData_->sequenceMode == kSequenceLength && !batchValid) {
          Adds(result, hPrev, 0.0F, count);
        } else if (tilingData_->sequenceMode == kSequenceMask) {
          const int64_t maskOffset = (timeIndex * tilingData_->batchSize + b) * hidden + h;
          CopyIn(halfInOut, sequenceMaskGm_[maskOffset], count);
          MTE2ToVSync();
          Cast(mask, halfInOut, RoundMode::CAST_NONE, count);
          Sub(tmp, result, hPrev, count);
          PipeBarrier<PIPE_V>();
          Mul(tmp, tmp, mask, count);
          PipeBarrier<PIPE_V>();
          Add(result, hPrev, tmp, count);
        }

        const int64_t outputOffset = (timeIndex * tilingData_->batchSize + b) * hidden + h;
        StoreOutputs(outputOffset, stateOffset, count, result, update, updateAttention, reset, candidate,
                     hiddenNew);
      }
    }
  }

  __aicore__ inline void LoadProjectionGate(const LocalTensor<float> &gateX,
                                            const LocalTensor<float> &gateH, int64_t projectionRow,
                                            int64_t hiddenRow, int64_t gate, int64_t h,
                                            uint32_t count) {
    // gateX/gateH are reused by each gate.  Wait for the vector pipeline to
    // finish consuming the previous gate before MTE2 overwrites them.
    VToMTE2Sync();
    CopyIn(gateX, inputProjectionGm_[projectionRow + gate * tilingData_->hiddenSize + h], count);
    CopyIn(gateH, hiddenProjectionGm_[hiddenRow + gate * tilingData_->hiddenSize + h], count);
    MTE2ToVSync();
  }

  __aicore__ inline void StoreOutputs(int64_t outputOffset, int64_t stateOffset, uint32_t count,
                                      const LocalTensor<float> &result, const LocalTensor<float> &update,
                                      const LocalTensor<float> &updateAttention, const LocalTensor<float> &reset,
                                      const LocalTensor<float> &candidate, const LocalTensor<float> &hiddenNew) {
    LocalTensor<half> halfOut = halfBuffer_.Get<half>();
    VToMTE3Sync();
    // Preserve the unrounded recurrence for both output dtypes.
    CopyOut(stateFp32Gm_[stateOffset], result, count);
    if constexpr (std::is_same<StateT, float>::value) {
      CopyOut(yGm_[outputOffset], result, count);
      CopyOut(outputHGm_[outputOffset], result, count);
      CopyOut(updateGm_[outputOffset], update, count);
      CopyOut(updateAttGm_[outputOffset], updateAttention, count);
      CopyOut(resetGm_[outputOffset], reset, count);
      CopyOut(newGm_[outputOffset], candidate, count);
      CopyOut(hiddenNewGm_[outputOffset], hiddenNew, count);
      MTE3ToVSync();
    } else {
      CastAndCopy(yGm_[outputOffset], result, halfOut, count);
      CopyOut(outputHGm_[outputOffset], halfOut, count);
      MTE3ToVSync();
      CastAndCopy(updateGm_[outputOffset], update, halfOut, count);
      MTE3ToVSync();
      CastAndCopy(updateAttGm_[outputOffset], updateAttention, halfOut, count);
      MTE3ToVSync();
      CastAndCopy(resetGm_[outputOffset], reset, halfOut, count);
      MTE3ToVSync();
      CastAndCopy(newGm_[outputOffset], candidate, halfOut, count);
      MTE3ToVSync();
      CastAndCopy(hiddenNewGm_[outputOffset], hiddenNew, halfOut, count);
      MTE3ToVSync();
    }
    MTE3ToMTE2Sync();
  }

  __aicore__ inline void CastAndCopy(const GlobalTensor<half> &dst, const LocalTensor<float> &src,
                                    const LocalTensor<half> &tmp, uint32_t count) {
    Cast(tmp, src, RoundMode::CAST_RINT, count);
    VToMTE3Sync();
    CopyOut(dst, tmp, count);
  }

  template <typename T>
  __aicore__ inline void CopyIn(const LocalTensor<T> &dst, const GlobalTensor<T> &src, uint32_t count) {
    DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(dst, src, params, padParams);
  }

  template <typename T>
  __aicore__ inline void CopyOut(const GlobalTensor<T> &dst, const LocalTensor<T> &src, uint32_t count) {
    DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPad(dst, src, params);
  }

  template <typename T>
  __aicore__ inline T Min(T lhs, T rhs) const {
    return lhs < rhs ? lhs : rhs;
  }

  __aicore__ inline void VToMTE3Sync() {
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
  }

  __aicore__ inline void MTE2ToVSync() {
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventId);
    WaitFlag<HardEvent::MTE2_V>(eventId);
  }

  __aicore__ inline void VToMTE2Sync() {
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventId);
    WaitFlag<HardEvent::V_MTE2>(eventId);
  }

  __aicore__ inline void MTE3ToVSync() {
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventId);
    WaitFlag<HardEvent::MTE3_V>(eventId);
  }

  __aicore__ inline void MTE3ToMTE2Sync() {
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(eventId);
    WaitFlag<HardEvent::MTE3_MTE2>(eventId);
  }

 private:
  const DynamicAUGRUTilingData *tilingData_ = nullptr;
  int64_t batchStart_ = 0;
  int64_t batchEnd_ = 0;
  int64_t inputRowStart_ = 0;
  int64_t inputRowCount_ = 0;
  TBuf<TPosition::VECCALC> fpBuffer_;
  TBuf<TPosition::VECCALC> stateBuffer_;
  TBuf<TPosition::VECCALC> halfBuffer_;

  GlobalTensor<half> xGm_;
  GlobalTensor<half> weightInputGm_;
  GlobalTensor<half> weightHiddenGm_;
  GlobalTensor<half> attentionGm_;
  GlobalTensor<StateT> biasInputGm_;
  GlobalTensor<StateT> biasHiddenGm_;
  GlobalTensor<int32_t> sequenceLengthGm_;
  GlobalTensor<half> sequenceMaskGm_;
  GlobalTensor<StateT> initHGm_;

  GlobalTensor<StateT> yGm_;
  GlobalTensor<StateT> outputHGm_;
  GlobalTensor<StateT> updateGm_;
  GlobalTensor<StateT> updateAttGm_;
  GlobalTensor<StateT> resetGm_;
  GlobalTensor<StateT> newGm_;
  GlobalTensor<StateT> hiddenNewGm_;

  GlobalTensor<float> inputProjectionGm_;
  GlobalTensor<float> hiddenProjectionGm_;
  GlobalTensor<float> stateFp32Gm_;
  GlobalTensor<float> weightHiddenFp32Gm_;
  GlobalTensor<float> biasHiddenFp32Gm_;
};
}  // namespace DynamicAUGRU
#endif  // OPS_RNN_DYNAMIC_AUGRU_OP_KERNEL_ARCH35_DYNAMIC_AUGRU_BASE_H_
