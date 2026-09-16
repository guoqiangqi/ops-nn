// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// Licensed under CANN Open Software License Agreement Version 2.0.
#ifndef DYNAMIC_AUGRU_COMPENSATED_H
#define DYNAMIC_AUGRU_COMPENSATED_H
#include "kernel_operator.h"
#include "dynamic_augru_compensated_math.h"
#include "dynamic_augru_tiled_projection.h"

namespace DynamicAUGRU {
using namespace AscendC;
constexpr int kWideThreads = 128;
// Mutable workspace is exchanged between distinct SIMT VF invocations.
// Do not let a read-only load cache retain a previous time-step value.
__simt_callee__ __aicore__ inline WideFloat WideLoad(__gm__ volatile WideFloat* p) {
  return {p->hi, p->lo};
}
__simt_callee__ __aicore__ inline void WideStore(__gm__ volatile WideFloat* p, WideFloat v) {
  p->hi = v.hi;
  p->lo = v.lo;
}

template<typename StateT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kWideThreads) inline void WideInputProjection(
    __gm__ half* x, __gm__ half* w, __gm__ StateT* bias, __gm__ WideFloat* gx,
    int64_t time, int64_t batch, int64_t input, int64_t width, bool hasBias, int core, int cores) {
  int64_t first = batch * core / cores, count = batch * (core + 1) / cores - first;
  for (int64_t j = Simt::GetThreadIdx(); j < time * count * width; j += kWideThreads) {
    int64_t localRow = j / width, col = j % width;
    int64_t row = (localRow / count) * batch + first + localRow % count;
    WideDotAccumulator acc = {0.0F, 0.0F};
    for (int64_t k = 0; k < input; ++k) {
      // Both operands are half: each product is exactly representable in FP32.
      float p = static_cast<float>(x[row * input + k]) * static_cast<float>(w[k * width + col]);
      WideDotAdd(acc, p, 0.0F);
    }
    WideFloat s = WideDotFinish(acc);
    if (hasBias) s = WideAdd(s, {static_cast<float>(bias[col]), 0.0F});
    WideStore(gx + row * width + col, s);
  }
  Simt::ThreadFence();
}
template<typename StateT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kWideThreads) inline void WideInit(
    __gm__ StateT* init, __gm__ WideFloat* state, int64_t batch, int64_t hidden, bool hasInit, int core, int cores) {
  int64_t first = batch * core / cores * hidden, end = batch * (core + 1) / cores * hidden;
  for (int64_t j = first + Simt::GetThreadIdx(); j < end; j += kWideThreads)
    WideStore(state + j, {hasInit ? static_cast<float>(init[j]) : 0.0F, 0.0F});
  Simt::ThreadFence();
}
template<typename StateT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kWideThreads) inline void WideHiddenProjection(
    __gm__ WideFloat* state, __gm__ half* w, __gm__ StateT* bias, __gm__ WideFloat* gh,
    int64_t batch, int64_t hidden, bool hasBias, int core, int cores) {
  int64_t width = 3 * hidden;
  int64_t first = batch * core / cores * width, end = batch * (core + 1) / cores * width;
  for (int64_t j = first + Simt::GetThreadIdx(); j < end; j += kWideThreads) {
    int64_t row = j / width, col = j % width;
    WideDotAccumulator acc = {0.0F, 0.0F};
    for (int64_t k = 0; k < hidden; ++k) {
      WideDotProduct(acc, WideLoad(state + row * hidden + k), static_cast<float>(w[k * width + col]));
    }
    WideFloat s = WideDotFinish(acc);
    if (hasBias) s = WideAdd(s, {static_cast<float>(bias[col]), 0.0F});
    WideStore(gh + j, s);
  }
  Simt::ThreadFence();
}
template<typename StateT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kWideThreads) inline void WideStep(
    __gm__ WideFloat* gx, __gm__ WideFloat* gh, __gm__ WideFloat* state,
    __gm__ half* att, __gm__ int32_t* length, __gm__ half* mask,
    __gm__ StateT* y, __gm__ StateT* oh, __gm__ StateT* oz, __gm__ StateT* oza,
    __gm__ StateT* orr, __gm__ StateT* on, __gm__ StateT* ohn,
    int64_t t, int64_t batch, int64_t hidden, int order, int mode, int core, int cores) {
  int64_t first = batch * core / cores * hidden, end = batch * (core + 1) / cores * hidden;
  for (int64_t j = first + Simt::GetThreadIdx(); j < end; j += kWideThreads) {
    int64_t b = j / hidden, h = j % hidden, row = b * 3 * hidden;
    int64_t xr = t * batch * 3 * hidden + row;
    int64_t zc = (order == 0 ? 0 : hidden) + h, rc = (order == 0 ? hidden : 0) + h;
    WideFloat z = WideSigmoid(WideAdd(WideLoad(gx + xr + zc), WideLoad(gh + row + zc)));
    WideFloat r = WideSigmoid(WideAdd(WideLoad(gx + xr + rc), WideLoad(gh + row + rc)));
    WideFloat hn = WideLoad(gh + row + 2 * hidden + h);
    WideFloat n = WideTanh(WideAdd(WideLoad(gx + xr + 2 * hidden + h), WideMul(r, hn)));
    WideFloat za = WideMul(WideSub({1.0F, 0.0F}, {static_cast<float>(att[t * batch + b]), 0.0F}), z);
    WideFloat prev = WideLoad(state + j);
    WideFloat next = WideAdd(n, WideMul(za, WideSub(prev, n)));
    int64_t out = t * batch * hidden + j;
    if (mode == 1 && t >= length[b]) next = prev;
    if (mode == 2) next = WideAdd(prev, WideMul({static_cast<float>(mask[out]), 0.0F}, WideSub(next, prev)));
    WideStore(state + j, next);
    y[out] = static_cast<StateT>(next.hi + next.lo);
    oh[out] = y[out];
    oz[out] = static_cast<StateT>(z.hi + z.lo);
    oza[out] = static_cast<StateT>(za.hi + za.lo);
    orr[out] = static_cast<StateT>(r.hi + r.lo);
    on[out] = static_cast<StateT>(n.hi + n.lo);
    ohn[out] = static_cast<StateT>(hn.hi + hn.lo);
  }
  Simt::ThreadFence();
}

template<typename StateT>
__aicore__ inline void RunCompensated(
    GM_ADDR x, GM_ADDR wi, GM_ADDR wh, GM_ADDR att, GM_ADDR bi, GM_ADDR bh, GM_ADDR seq, GM_ADDR init,
    GM_ADDR y, GM_ADDR oh, GM_ADDR z, GM_ADDR za, GM_ADDR r, GM_ADDR n, GM_ADDR hn,
    GM_ADDR workspace, const DynamicAUGRUTilingData* d) {
  int core = GetBlockIdx(), cores = d->usedAicCoreNum;
  // Every phase owns the same complete batch interval. Mutable state never
  // migrates between cores; only intra-core VF completion is required.
  auto gx = reinterpret_cast<__gm__ WideFloat*>(workspace + d->inputProjectionOffset);
  auto gh = reinterpret_cast<__gm__ WideFloat*>(workspace + d->hiddenProjectionOffset);
  auto state = reinterpret_cast<__gm__ WideFloat*>(workspace + d->stateFp32Offset);
  // Larger strides retain the GM path instead of truncating DMA parameters.
  const bool useDma = d->inputSize <= 2147483647LL && d->hiddenSize <= 536870911LL;
  TiledProjection<StateT> projection;
  if ASCEND_IS_AIV {
    if (useDma) {
      projection.Init();
      for (int64_t t = 0; t < d->timeSize; ++t) {
        projection.template Project<true>(x, wi, bi, gx,
            t * d->batchSize + d->batchSize * core / cores,
            t * d->batchSize + d->batchSize * (core + 1) / cores,
            d->inputSize, 3 * d->hiddenSize, d->hasBiasInput != 0);
      }
    } else {
      Simt::VF_CALL<WideInputProjection<StateT>>(Simt::Dim3(kWideThreads),
          (__gm__ half*)x, (__gm__ half*)wi, (__gm__ StateT*)bi, gx,
          d->timeSize, d->batchSize, d->inputSize, 3 * d->hiddenSize, d->hasBiasInput != 0, core, cores);
    }
    Simt::VF_CALL<WideInit<StateT>>(Simt::Dim3(kWideThreads), (__gm__ StateT*)init, state,
        d->batchSize, d->hiddenSize, d->hasInitH != 0, core, cores);
  }
  PipeBarrier<PIPE_ALL>();
  for (int64_t t = 0; t < d->timeSize; ++t) {
    if ASCEND_IS_AIV {
      if (useDma) {
        projection.template Project<false>(reinterpret_cast<GM_ADDR>(state), wh, bh, gh,
            d->batchSize * core / cores, d->batchSize * (core + 1) / cores,
            d->hiddenSize, 3 * d->hiddenSize, d->hasBiasHidden != 0);
      } else {
        Simt::VF_CALL<WideHiddenProjection<StateT>>(Simt::Dim3(kWideThreads), state,
            (__gm__ half*)wh, (__gm__ StateT*)bh, gh, d->batchSize, d->hiddenSize,
            d->hasBiasHidden != 0, core, cores);
      }
    }
    PipeBarrier<PIPE_ALL>();
    if ASCEND_IS_AIV {
      Simt::VF_CALL<WideStep<StateT>>(Simt::Dim3(kWideThreads), gx, gh, state,
          (__gm__ half*)att, (__gm__ int32_t*)seq, (__gm__ half*)seq,
          (__gm__ StateT*)y, (__gm__ StateT*)oh, (__gm__ StateT*)z, (__gm__ StateT*)za,
          (__gm__ StateT*)r, (__gm__ StateT*)n, (__gm__ StateT*)hn,
          t, d->batchSize, d->hiddenSize, (int)d->gateOrder, (int)d->sequenceMode, core, cores);
    }
    PipeBarrier<PIPE_ALL>();
  }
}
} // namespace DynamicAUGRU
#endif
