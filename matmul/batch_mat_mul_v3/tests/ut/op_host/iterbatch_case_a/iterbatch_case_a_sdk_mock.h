// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Host-only call trace/bounds model; does not emulate Ascend instructions or timing.
#pragma once
#include <array>
#include <cstdint>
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
enum class L2CacheMode : uint32_t {
    L2_CACHE_DEFAULT = 0,
    A_L2_CACHE_DISABLE = 1,
    B_L2_CACHE_DISABLE = 2,
    ALL_L2_CACHE_DISABLE = 3
};
struct BatchMatMulV3IterBatchBasicTilingData {
    uint32_t m = 1, n = 1, k = 1, b = 1, iterBatchL1 = 1, iterBatchL0 = 1, mmadParam = 0, baseM = 16, baseN = 16,
             baseK = 16;
    uint32_t innerBatch = 0, batchX3 = 1, needNdDma = 0;
    L2CacheMode l2CacheDisable = L2CacheMode::L2_CACHE_DEFAULT;
};
static_assert(sizeof(BatchMatMulV3IterBatchBasicTilingData) == 56, "ABI");
namespace AscendC {
constexpr uint64_t TOTAL_L1_SIZE = 524288, TOTAL_L0A_SIZE = 65536, TOTAL_L0B_SIZE = 65536, TOTAL_L0C_SIZE = 262144;
enum class TPosition { A1, A2, B2, CO1 };
enum class HardEvent { MTE2_MTE1, M_MTE1, MTE1_M, FIX_M, M_FIX };
enum class CacheMode { CACHE_MODE_DISABLE };
enum class CO2Layout { ROW_MAJOR };
enum class QuantMode_t { F322F16, F322BF16 };
constexpr int CFG_ROW_MAJOR = 0, PIPE_ALL = 0;
template <class A, class B>
using IsSameType = std::is_same<A, B>;
inline uint32_t block = 0, blocks = 32;
inline std::vector<std::vector<uint64_t>> trace;
inline std::array<std::array<int, 2>, 5> flags{};
inline uint64_t gmA = 0x10000000, gmB = 0x20000000, gmC = 0x30000000, sizeA = 0, sizeB = 0, sizeC = 0;
inline void Check(bool ok, const char* msg)
{
    if (!ok)
        throw std::runtime_error(msg);
}
inline uint64_t Al(uint64_t x) { return (x + 15) / 16 * 16; }
inline void Log(std::initializer_list<uint64_t> row) { trace.emplace_back(row); }
inline uint32_t GetBlockIdx() { return block; }
inline uint32_t GetBlockNum() { return blocks; }
inline void SetMMRowMajor() { Log({0}); }
template <HardEvent E>
inline void SetFlag(unsigned id)
{
    Check(id < 2 && flags[unsigned(E)][id] == 0, "event set twice");
    flags[unsigned(E)][id] = 1;
    Log({1, unsigned(E), id});
}
template <HardEvent E>
inline void WaitFlag(unsigned id)
{
    Check(id < 2 && flags[unsigned(E)][id] == 1, "event wait without producer");
    flags[unsigned(E)][id] = 0;
    Log({2, unsigned(E), id});
}
template <int>
inline void PipeBarrier()
{
    Log({3});
}
template <class T>
struct GlobalTensor {
    uint64_t addr = 0;
    void SetGlobalBuffer(T* p) { addr = reinterpret_cast<uintptr_t>(p); }
    GlobalTensor operator[](uint64_t i) const { return {addr + i * sizeof(T)}; }
    void SetL2CacheHint(CacheMode) { Log({4, addr}); }
};
template <class T>
struct LocalTensor {
    TPosition pos;
    uint64_t offset, capacity;
    LocalTensor(TPosition p, uint64_t o, uint64_t c) : pos(p), offset(o), capacity(c) {}
    LocalTensor operator[](uint64_t i) const { return {pos, offset + i * sizeof(T), capacity}; }
};
template <class T>
void LocalBounds(const LocalTensor<T>& t, uint64_t bytes)
{
    Check(t.offset + bytes <= t.capacity, "local buffer overflow");
}
inline void GlobalBounds(uint64_t addr, uint64_t bytes)
{
    Check((addr >= gmA && addr + bytes <= gmA + sizeA) || (addr >= gmB && addr + bytes <= gmB + sizeB) ||
              (addr >= gmC && addr + bytes <= gmC + sizeC),
          "GM overflow");
}
struct Nd2NzParams {
    uint64_t ndNum = 0, nValue = 0, dValue = 0, srcNdMatrixStride = 0, srcDValue = 0, dstNzC0Stride = 0,
             dstNzNStride = 0, dstNzMatrixStride = 0;
};
struct LoadData2DParamsV2 {
    uint64_t mStartPosition = 0, kStartPosition = 0, mStep = 0, kStep = 0, srcStride = 0, dstStride = 0;
    bool ifTranspose = false;
};
struct MmadParams {
    uint64_t m = 0, n = 0, k = 0;
    bool disableGemv = false, cmatrixInitVal = false, cmatrixSource = false;
    uint64_t unitFlag = 0;
};
template <CO2Layout>
struct FixpipeParamsArch3510 {
    uint64_t mSize = 0, nSize = 0, srcStride = 0, dstStride = 0;
    QuantMode_t quantPre = QuantMode_t::F322F16;
    uint64_t unitFlag = 0;
};
template <class T>
void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, const Nd2NzParams& p)
{
    Check(p.ndNum == 1 && p.nValue && p.dValue, "invalid ND2NZ");
    LocalBounds(dst, ((Al(p.dValue) / 16 - 1) * p.dstNzC0Stride * 16 + Al(p.nValue) * 16) * sizeof(T));
    GlobalBounds(src.addr, ((p.nValue - 1) * p.srcDValue + p.dValue) * sizeof(T));
    Log({5, unsigned(dst.pos), dst.offset, src.addr, p.ndNum, p.nValue, p.dValue, p.srcDValue, p.dstNzC0Stride,
         p.dstNzNStride});
}
template <class T>
void LoadData(LocalTensor<T> dst, LocalTensor<T> src, const LoadData2DParamsV2& p)
{
    Check(p.mStep && p.kStep, "empty LoadData");
    LocalBounds(dst, p.mStep * p.kStep * 256 * sizeof(T));
    LocalBounds(src, ((p.kStep - 1) * p.srcStride + p.mStep) * 256 * sizeof(T));
    Log({6, unsigned(dst.pos), dst.offset, src.offset, p.mStep, p.kStep, p.srcStride, p.dstStride, p.ifTranspose});
}
template <class T>
void Mmad(LocalTensor<float> c, LocalTensor<T> a, LocalTensor<T> b, const MmadParams& p)
{
    Check(p.m && p.n && p.k && p.disableGemv && !p.cmatrixSource && p.unitFlag == 0, "invalid MMAD");
    LocalBounds(a, Al(p.m) * Al(p.k) * sizeof(T));
    LocalBounds(b, Al(p.n) * Al(p.k) * sizeof(T));
    LocalBounds(c, Al(p.m) * Al(p.n) * 4);
    Log({7, c.offset, a.offset, b.offset, p.m, p.n, p.k, p.cmatrixInitVal, p.unitFlag});
}
template <class T, class U, int>
void Fixpipe(GlobalTensor<T> dst, LocalTensor<U> src, const FixpipeParamsArch3510<CO2Layout::ROW_MAJOR>& p)
{
    LocalBounds(src, Al(p.mSize) * Al(p.nSize) * sizeof(U));
    GlobalBounds(dst.addr, ((p.mSize - 1) * p.dstStride + p.nSize) * sizeof(T));
    Log({8, dst.addr, src.offset, p.mSize, p.nSize, p.srcStride, p.dstStride, unsigned(p.quantPre), p.unitFlag});
}
inline void Reset(uint32_t b, uint32_t m, uint32_t k, uint32_t n, uint32_t core)
{
    block = core;
    blocks = 32;
    trace.clear();
    flags = {};
    sizeA = uint64_t(b) * m * k * 2;
    sizeB = uint64_t(b) * k * n * 2;
    sizeC = uint64_t(b) * m * n * 2;
}
inline void Drained()
{
    for (auto row : flags)
        for (int v : row)
            Check(v == 0, "event not drained");
}
} // namespace AscendC
