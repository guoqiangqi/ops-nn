// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Synchronous Host model: queue ownership, slot bounds, NZ indexing and exact
// integer arithmetic. It does not model hardware timing or FP16/BF16 rounding.
#pragma once
#include <algorithm>
#include <array>
#include <deque>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>
#define __aicore__
#define __gm__
#define ASC_DEVKIT_MAJOR 9
using GM_ADDR = uint8_t*;
struct half {
    uint16_t bits;
};
struct bfloat16_t {
    uint16_t bits;
};
namespace AscendC {
enum class TPosition { A1, B1, A2, B2, CO1 };
enum class CacheMode { CACHE_MODE_DISABLE };
enum class CO2Layout { ROW_MAJOR };
enum class QuantMode_t { F322F16, F322BF16 };
constexpr int CFG_ROW_MAJOR = 0, PIPE_ALL = 0, PIPE_M = 1;
template <class A, class B>
using IsSameType = std::is_same<A, B>;
inline uint32_t block, batchCount, mDim, kDim, nDim, blockCount;
inline bool numeric;
inline std::vector<std::vector<uint64_t>> trace;
inline std::array<uint64_t, 5> used{};
inline std::array<std::vector<int32_t>, 5> memory;
inline std::vector<uint8_t> outputWritten;
constexpr uint64_t gmA = 0x100000000ULL, gmB = 0x200000000ULL, gmC = 0x300000000ULL;
inline void Check(bool ok, const char* msg)
{
    if (!ok)
        throw std::runtime_error(msg);
}
inline uint32_t Al(uint32_t x) { return (x + 15) / 16 * 16; }
inline void Log(std::initializer_list<uint64_t> row) { trace.emplace_back(row); }
inline uint32_t GetBlockIdx() { return block; }
inline uint32_t GetBlockNum() { return blockCount; }
inline void SetMMRowMajor() { Log({0}); }
template <int P>
void PipeBarrier()
{
    Log({1, P});
}
inline unsigned Mem(TPosition p) { return p == TPosition::B1 ? 0 : unsigned(p); }
inline uint64_t Allocate(TPosition p, uint64_t bytes)
{
    auto index = Mem(p);
    const uint64_t limit = p == TPosition::A1 || p == TPosition::B1 ? 524288 : p == TPosition::CO1 ? 262144 : 65536;
    uint64_t base = used[index];
    used[index] += bytes;
    Check(used[index] <= limit, "physical local memory overflow");
    return base;
}
template <class T>
struct LocalTensor {
    TPosition pos;
    uint64_t offset, end;
    LocalTensor operator[](uint64_t i) const { return {pos, offset + i * sizeof(T), end}; }
};
template <class T>
void Bounds(LocalTensor<T> t, uint64_t elems)
{
    Check(t.offset + elems * sizeof(T) <= t.end, "local slot overflow");
}
template <class T>
int32_t& Value(LocalTensor<T> t, uint64_t i)
{
    Bounds(t, i + 1);
    return memory[Mem(t.pos)][t.offset / sizeof(T) + i];
}
template <class T>
struct GlobalTensor {
    uint64_t addr = 0;
    void SetGlobalBuffer(T* ptr) { addr = reinterpret_cast<uintptr_t>(ptr); }
    GlobalTensor operator[](uint64_t i) const { return {addr + i * sizeof(T)}; }
    void SetL2CacheHint(CacheMode) { Log({2, addr}); }
};
struct QueueState {
    TPosition pos;
    uint64_t base, bytes;
    uint32_t next = 0;
    std::vector<int> states;
    std::deque<uint32_t> ready;
};
inline std::vector<std::shared_ptr<QueueState>> queues;
template <TPosition P, int N>
struct TQue {
    std::shared_ptr<QueueState> state;
    void Init(uint32_t slots, uint64_t bytes)
    {
        Check(slots > 0 && slots <= N, "queue slot count");
        state = std::make_shared<QueueState>();
        state->pos = P;
        state->base = Allocate(P, slots * bytes);
        state->bytes = bytes;
        state->states.resize(slots);
        queues.push_back(state);
        Log({3, unsigned(P), slots, bytes});
    }
    template <class T>
    LocalTensor<T> AllocTensor()
    {
        auto& s = *state;
        uint32_t slot = s.next++ % s.states.size();
        Check(s.states[slot] == 0, "queue reused a live slot");
        s.states[slot] = 1;
        Log({4, unsigned(P), slot});
        return {P, s.base + slot * s.bytes, s.base + (slot + 1) * s.bytes};
    }
    template <class T>
    uint32_t Slot(LocalTensor<T> t)
    {
        Check(t.pos == P && t.offset >= state->base && (t.offset - state->base) % state->bytes == 0,
              "foreign queue tensor");
        uint32_t slot = (t.offset - state->base) / state->bytes;
        Check(slot < state->states.size(), "queue slot index");
        return slot;
    }
    template <class T>
    void EnQue(LocalTensor<T> t)
    {
        auto slot = Slot(t);
        Check(state->states[slot] == 1, "enqueue without allocation");
        state->states[slot] = 2;
        state->ready.push_back(slot);
        Log({5, unsigned(P), slot});
    }
    template <class T>
    LocalTensor<T> DeQue()
    {
        Check(!state->ready.empty(), "dequeue without producer");
        auto slot = state->ready.front();
        state->ready.pop_front();
        Check(state->states[slot] == 2, "dequeue ownership");
        state->states[slot] = 3;
        Log({6, unsigned(P), slot});
        return {P, state->base + slot * state->bytes, state->base + (slot + 1) * state->bytes};
    }
    template <class T>
    void FreeTensor(LocalTensor<T> t)
    {
        auto slot = Slot(t);
        Check(state->states[slot] == 3, "free without dequeue/double free");
        state->states[slot] = 0;
        Log({7, unsigned(P), slot});
    }
};
template <TPosition P>
struct TBuf {
    uint64_t base, bytes;
    void Init(uint64_t size)
    {
        bytes = size;
        base = Allocate(P, size);
        Log({8, unsigned(P), size});
    }
    template <class T>
    LocalTensor<T> Get()
    {
        return {P, base, base + bytes};
    }
};
struct TPipe {
    template <TPosition P, int N>
    void InitBuffer(TQue<P, N>& q, uint32_t slots, uint64_t bytes)
    {
        q.Init(slots, bytes);
    }
    template <TPosition P>
    void InitBuffer(TBuf<P>& b, uint64_t bytes)
    {
        b.Init(bytes);
    }
};
struct Nd2NzParams {
    uint32_t ndNum = 0, nValue = 0, dValue = 0, srcDValue = 0, dstNzC0Stride = 0, dstNzNStride = 0;
};
struct LoadData2DParamsV2 {
    uint32_t mStep = 0, kStep = 0, srcStride = 0, dstStride = 0;
    bool ifTranspose = false;
};
struct MmadParams {
    uint32_t m = 0, n = 0, k = 0, unitFlag = 0;
    bool disableGemv = false, cmatrixInitVal = false, cmatrixSource = false;
};
template <CO2Layout>
struct FixpipeParamsArch3510 {
    uint32_t mSize = 0, nSize = 0, srcStride = 0, dstStride = 0, unitFlag = 0;
    QuantMode_t quantPre = QuantMode_t::F322F16;
};
// Exact small integers avoid confusing address/coverage checks with rounding.
inline int32_t Input(bool a, uint64_t i) { return int32_t((i * (a ? 7 : 11) + i / (a ? kDim : nDim)) % 5) - 2; }
template <class T>
void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, const Nd2NzParams& p)
{
    Check(p.ndNum == 1 && p.nValue && p.dValue && p.dstNzNStride == 1, "invalid ND2NZ");
    bool a = src.addr < gmB;
    uint64_t first = (src.addr - (a ? gmA : gmB)) / sizeof(T);
    uint64_t total = uint64_t(batchCount) * kDim * (a ? mDim : nDim);
    Check(first + uint64_t(p.nValue - 1) * p.srcDValue + p.dValue <= total, "input GM overflow");
    Bounds(dst, uint64_t(Al(p.dValue) / 16 - 1) * p.dstNzC0Stride * 16 + Al(p.nValue) * 16);
    if (numeric)
        for (uint32_t row = 0; row < Al(p.nValue); ++row)
            for (uint32_t col = 0; col < Al(p.dValue); ++col) {
                uint64_t nz = uint64_t(col / 16) * p.dstNzC0Stride * 16 + row * 16 + col % 16;
                Value(dst,
                      nz) = row < p.nValue && col < p.dValue ? Input(a, first + uint64_t(row) * p.srcDValue + col) : 0;
            }
    Log({9, unsigned(dst.pos), dst.offset, src.addr, p.nValue, p.dValue, p.srcDValue, p.dstNzC0Stride});
}
template <class T>
void LoadData(LocalTensor<T> dst, LocalTensor<T> src, const LoadData2DParamsV2& p)
{
    Check(p.mStep && p.kStep, "empty LoadData");
    Bounds(dst, uint64_t(p.mStep) * p.kStep * 256);
    Bounds(src, uint64_t(p.kStep - 1) * p.srcStride * 256 + p.mStep * 256);
    // Store logical row-major tiles; transpose controls the Cube operand role.
    if (numeric)
        for (uint32_t r = 0; r < p.mStep * 16; ++r)
            for (uint32_t c = 0; c < p.kStep * 16; ++c) {
                Value(dst, uint64_t(r) * p.kStep * 16 + c) = Value(
                    src, uint64_t(c / 16) * p.srcStride * 256 + r * 16 + c % 16);
            }
    Log({10, unsigned(dst.pos), dst.offset, src.offset, p.mStep, p.kStep, p.srcStride, p.dstStride, p.ifTranspose});
}
template <class T>
void Mmad(LocalTensor<float> c, LocalTensor<T> a, LocalTensor<T> b, const MmadParams& p)
{
    Check(p.m && p.n && p.k && p.disableGemv && !p.cmatrixSource && (p.unitFlag == 2 || p.unitFlag == 3), "MMAD flags");
    Bounds(a, Al(p.m) * Al(p.k));
    Bounds(b, Al(p.k) * Al(p.n));
    Bounds(c, Al(p.m) * Al(p.n));
    if (numeric)
        for (uint32_t m = 0; m < p.m; ++m)
            for (uint32_t n = 0; n < p.n; ++n) {
                int32_t sum = p.cmatrixInitVal ? 0 : Value(c, m * Al(p.n) + n);
                for (uint32_t k = 0; k < p.k; ++k)
                    sum += Value(a, m * Al(p.k) + k) * Value(b, k * Al(p.n) + n);
                Value(c, m * Al(p.n) + n) = sum;
            }
    Log({11, c.offset, a.offset, b.offset, p.m, p.n, p.k, p.cmatrixInitVal, p.unitFlag});
}
template <class T, class U, int>
void Fixpipe(GlobalTensor<T> dst, LocalTensor<U> src, const FixpipeParamsArch3510<CO2Layout::ROW_MAJOR>& p)
{
    Check(p.unitFlag == 3 && p.mSize && p.nSize && p.srcStride == Al(p.mSize) && p.dstStride == nDim, "Fixpipe params");
    Bounds(src, Al(p.mSize) * Al(p.nSize));
    uint64_t first = (dst.addr - gmC) / sizeof(T);
    Check(first + uint64_t(p.mSize - 1) * p.dstStride + p.nSize <= uint64_t(batchCount) * mDim * nDim,
          "output GM overflow");
    for (uint32_t m = 0; m < p.mSize; ++m)
        for (uint32_t n = 0; n < p.nSize; ++n) {
            uint64_t index = first + uint64_t(m) * p.dstStride + n;
            uint32_t batch = index / (uint64_t(mDim) * nDim), row = (index / nDim) % mDim, col = index % nDim;
            Check(batch >= uint64_t(batchCount) * block / blockCount &&
                      batch < uint64_t(batchCount) * (block + 1) / blockCount,
                  "core wrote outside owned batch interval");
            // Only allocate coverage for this core's interval, independent of total B.
            uint64_t localIndex = index - uint64_t(batchCount) * block / blockCount * mDim * nDim;
            Check(outputWritten.at(localIndex)++ == 0, "output written twice");
            if (numeric) {
                int32_t expected = 0;
                for (uint32_t k = 0; k < kDim; ++k)
                    expected += Input(true, (uint64_t(batch) * mDim + row) * kDim + k) *
                                Input(false, (uint64_t(batch) * kDim + k) * nDim + col);
                Check(Value(src, m * Al(p.nSize) + n) == expected, "numerical/indexing mismatch");
            }
        }
    Log({12, dst.addr, src.offset, p.mSize, p.nSize, p.srcStride, p.dstStride, unsigned(p.quantPre), p.unitFlag});
}
inline void Reset(uint32_t batch, uint32_t m, uint32_t k, uint32_t n, uint32_t core, uint32_t blocks, bool numbers)
{
    batchCount = batch;
    mDim = m;
    kDim = k;
    nDim = n;
    block = core;
    blockCount = blocks;
    numeric = numbers;
    trace.clear();
    used = {};
    queues.clear();
    for (auto& mem : memory)
        mem.assign(524288 / 2, 0);
    uint64_t count = core < blocks ? uint64_t(batch) * (core + 1) / blocks - uint64_t(batch) * core / blocks : 0;
    outputWritten.assign(count * m * n, 0);
}
inline void Drained()
{
    for (auto q : queues)
        for (int s : q->states)
            Check(s == 0, "queue has live tensor at exit");
    for (uint8_t v : outputWritten)
        Check(v == 1, "output coverage gap");
}
} // namespace AscendC
