// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// Licensed under CANN Open Software License Agreement Version 2.0.
#ifndef DYNAMIC_AUGRU_TILED_PROJECTION_H
#define DYNAMIC_AUGRU_TILED_PROJECTION_H
#include "kernel_operator.h"
#include "dynamic_augru_compensated_math.h"
#include <type_traits>

namespace DynamicAUGRU {
using namespace AscendC;
constexpr int kDotM = 16;
constexpr int kDotN = 128;
constexpr int kDotK = 64;
constexpr int kDotThreads = 512;

__simt_vf__ __aicore__ LAUNCH_BOUND(kDotThreads) inline void InitDotTile(
    __ubuf__ volatile float* acc, int rows) {
  for (int index = Simt::GetThreadIdx(); index < rows * kDotN; index += kDotThreads) {
    int j = (index / kDotN) * kDotN * 2 + index % kDotN;
    acc[j] = 0.0F;
    acc[j + kDotN] = 0.0F;
  }
}

constexpr Reg::CastTrait kDotCastHalf = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
template<bool Input, bool Paired>
__aicore__ inline void ComputeDotTileVector(
    __ubuf__ half* input, __ubuf__ float* state, __ubuf__ half* weight,
    __ubuf__ float* acc, int rows, int cols, int reduction) {
  constexpr uint16_t rowStep = Paired ? 2 : 1;
  __VEC_SCOPE__ {
    Reg::RegTensor<float> sum, correction, w, a, lo, product, residual, next, v, error, tmp;
    Reg::RegTensor<float> sum1, correction1, a1, lo1, product1, residual1, next1, v1, error1, tmp1;
    Reg::RegTensor<half> wh, ah, ah1;
    Reg::MaskReg mask = Reg::CreateMask<float>();
    // The caller supplies complete pairs; the odd row uses Paired=false.
    for (uint16_t group = 0; group < static_cast<uint16_t>(rows / rowStep); ++group) {
      uint16_t row = group * rowStep;
      for (uint16_t block = 0; block < static_cast<uint16_t>((cols + 63) / 64); ++block) {
        uint16_t col = block * 64;
        int j = row * kDotN * 2 + col;
        Reg::LoadAlign(sum, acc + j);
        Reg::LoadAlign(correction, acc + j + kDotN);
        if constexpr (Paired) {
          Reg::LoadAlign(sum1, acc + j + kDotN * 2);
          Reg::LoadAlign(correction1, acc + j + kDotN * 3);
        }
        for (uint16_t k = 0; k < static_cast<uint16_t>(reduction); ++k) {
          Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(wh, weight + k * kDotN + col);
          Reg::Cast<float, half, kDotCastHalf>(w, wh, mask);
          if constexpr (Input) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(ah, input + row * kDotK + k);
            Reg::Cast<float, half, kDotCastHalf>(a, ah, mask);
            Reg::Mul(product, a, w, mask);
          } else {
            int offset = (row * kDotK + k) * 2;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(a, state + offset);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(lo, state + offset + 1);
            Reg::Mul(product, a, w, mask);
            Reg::Neg(residual, product, mask);
            // VMULA retains the product residual: fma(a, w, -product).
            Reg::MulAddDst(residual, a, w, mask);
            Reg::Mul(tmp, lo, w, mask);
            Reg::Add(residual, residual, tmp, mask);
          }
          Reg::Add(next, sum, product, mask);
          Reg::Sub(v, next, sum, mask);
          Reg::Sub(tmp, next, v, mask);
          Reg::Sub(error, sum, tmp, mask);
          Reg::Sub(tmp, product, v, mask);
          Reg::Add(error, error, tmp, mask);
          if constexpr (!Input) Reg::Add(error, error, residual, mask);
          Reg::Add(correction, correction, error, mask);
          Reg::Copy(sum, next, mask);
          if constexpr (Paired) {
            if constexpr (Input) {
              Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(ah1, input + (row + 1) * kDotK + k);
              Reg::Cast<float, half, kDotCastHalf>(a1, ah1, mask);
              Reg::Mul(product1, a1, w, mask);
            } else {
              int offset = ((row + 1) * kDotK + k) * 2;
              Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(a1, state + offset);
              Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(lo1, state + offset + 1);
              Reg::Mul(product1, a1, w, mask);
              Reg::Neg(residual1, product1, mask);
              Reg::MulAddDst(residual1, a1, w, mask);
              Reg::Mul(tmp1, lo1, w, mask);
              Reg::Add(residual1, residual1, tmp1, mask);
            }
            Reg::Add(next1, sum1, product1, mask);
            Reg::Sub(v1, next1, sum1, mask);
            Reg::Sub(tmp1, next1, v1, mask);
            Reg::Sub(error1, sum1, tmp1, mask);
            Reg::Sub(tmp1, product1, v1, mask);
            Reg::Add(error1, error1, tmp1, mask);
            if constexpr (!Input) Reg::Add(error1, error1, residual1, mask);
            Reg::Add(correction1, correction1, error1, mask);
            Reg::Copy(sum1, next1, mask);
          }
        }
        Reg::StoreAlign(acc + j, sum, mask);
        Reg::StoreAlign(acc + j + kDotN, correction, mask);
        if constexpr (Paired) {
          Reg::StoreAlign(acc + j + kDotN * 2, sum1, mask);
          Reg::StoreAlign(acc + j + kDotN * 3, correction1, mask);
        }
      }
    }
  }
}
template<bool Input>
__aicore__ inline void ComputeDotRows(
    __ubuf__ half* input, __ubuf__ float* state, __ubuf__ half* weight,
    __ubuf__ float* acc, int rows, int cols, int reduction) {
  int pairs = rows / 2 * 2;
  if (pairs) ComputeDotTileVector<Input, true>(input, state, weight, acc, pairs, cols, reduction);
  if (rows != pairs) ComputeDotTileVector<Input, false>(input + pairs * kDotK,
      state + pairs * kDotK * 2, weight, acc + pairs * kDotN * 2, 1, cols, reduction);
}

template<typename StateT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kDotThreads) inline void StoreDotTile(
    __ubuf__ volatile float* acc, __gm__ StateT* bias, __gm__ volatile WideFloat* output,
    int rows, int cols, int64_t rowStart, int64_t colStart, int64_t width, bool hasBias) {
  int col = Simt::GetThreadIdx() % kDotN;
  if (col < cols) {
    for (int row = Simt::GetThreadIdx() / kDotN; row < rows; row += kDotThreads / kDotN) {
      int j = row * kDotN * 2 + col;
      WideFloat value = WideDotFinish({acc[j], acc[j + kDotN]});
      if (hasBias) value = WideAdd(value, {static_cast<float>(bias[colStart + col]), 0.0F});
      int64_t out = (rowStart + row) * width + colStart + col;
      output[out].hi = value.hi;
      output[out].lo = value.lo;
    }
  }
  Simt::ThreadFence();
}

// M16/N128/K64 DMA tiles reuse weights across up to 16 batch rows. The
// register-vector dot shares each weight load/conversion between two rows.
// Sum and correction occupy separate contiguous 128-column planes per row.
// Every output keeps the original K order, state low component and FMA
// residual; normalization occurs only after the final K tile. Padded column
// lanes stay within the UB allocation and are never stored to GM.
template<typename StateT>
class TiledProjection {
 public:
  __aicore__ inline void Init() {
    pipe_.InitBuffer(source_, kDotM * kDotK * 2 * sizeof(float));
    pipe_.InitBuffer(weight_, kDotK * kDotN * sizeof(half));
    pipe_.InitBuffer(accumulator_, kDotM * kDotN * 2 * sizeof(float));
  }

  template<bool Input>
  __aicore__ inline void Project(GM_ADDR source, GM_ADDR weight, GM_ADDR bias,
      __gm__ WideFloat* output, int64_t rowStart, int64_t rowEnd,
      int64_t reduction, int64_t width, bool hasBias) {
    using SourceT = typename std::conditional<Input, half, float>::type;
    constexpr int sourceComponents = Input ? 1 : 2;
    GlobalTensor<SourceT> sourceGm;
    GlobalTensor<half> weightGm;
    sourceGm.SetGlobalBuffer(reinterpret_cast<__gm__ SourceT*>(source));
    weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weight));
    auto sourceLocal = source_.Get<SourceT>();
    auto weightLocal = weight_.Get<half>();
    auto acc = reinterpret_cast<__ubuf__ volatile float*>(accumulator_.Get<float>().GetPhyAddr());
    auto input = reinterpret_cast<__ubuf__ half*>(sourceLocal.GetPhyAddr());
    auto state = reinterpret_cast<__ubuf__ float*>(sourceLocal.GetPhyAddr());
    auto weights = reinterpret_cast<__ubuf__ half*>(weightLocal.GetPhyAddr());
    for (int64_t row = rowStart; row < rowEnd; row += kDotM) {
      int m = static_cast<int>(rowEnd - row < kDotM ? rowEnd - row : kDotM);
      for (int64_t col = 0; col < width; col += kDotN) {
        int n = static_cast<int>(width - col < kDotN ? width - col : kDotN);
        Simt::VF_CALL<InitDotTile>(Simt::Dim3(kDotThreads), acc, m);
        PipeBarrier<PIPE_ALL>();
        for (int64_t k = 0; k < reduction; k += kDotK) {
          int count = static_cast<int>(reduction - k < kDotK ? reduction - k : kDotK);
          VToMte2();
          CopyTile(sourceLocal, sourceGm[(row * reduction + k) * sourceComponents],
                   m, count * sourceComponents, reduction * sourceComponents, kDotK * sourceComponents);
          CopyTile(weightLocal, weightGm[k * width + col], count, n, width, kDotN);
          Mte2ToV();
          ComputeDotRows<Input>(input, state, weights, const_cast<__ubuf__ float*>(acc), m, n, count);
          PipeBarrier<PIPE_ALL>();
        }
        Simt::VF_CALL<StoreDotTile<StateT>>(Simt::Dim3(kDotThreads), acc,
            reinterpret_cast<__gm__ StateT*>(bias), output, m, n, row, col, width, hasBias);
        PipeBarrier<PIPE_ALL>();
      }
    }
  }

 private:
  template<typename T>
  __aicore__ inline void CopyTile(LocalTensor<T> dst, GlobalTensor<T> src,
      int rows, int cols, int64_t sourceStride, int destStride) {
    uint32_t bytes = cols * sizeof(T);
    uint32_t alignedBytes = (bytes + 31U) / 32U * 32U;
    DataCopyExtParams params{static_cast<uint16_t>(rows), bytes,
        static_cast<uint32_t>(sourceStride * sizeof(T) - bytes),
        static_cast<uint32_t>((destStride * sizeof(T) - alignedBytes) / 32U), 0};
    DataCopyPadExtParams<T> padding{false, 0, 0, 0};
    DataCopyPad(dst, src, params, padding);
  }
  __aicore__ inline void Mte2ToV() {
    event_t event = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(event);
    WaitFlag<HardEvent::MTE2_V>(event);
  }
  __aicore__ inline void VToMte2() {
    event_t event = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(event);
    WaitFlag<HardEvent::V_MTE2>(event);
  }
  TPipe pipe_;
  TBuf<TPosition::VECCALC> source_, weight_, accumulator_;
};
} // namespace DynamicAUGRU
#endif
