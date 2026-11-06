#!/usr/bin/env python3
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
"""Host-side checks for the real int16 workspace SIMT helper.

Run from the index_put_v2 operator directory:

    python3 tests/ut/op_kernel/test_int16_workspace_simt.py

The test compiles the real op_kernel/arch35/index.h with serial CPU stubs and
runs ConvertInt16Workspace / IndexPutAddInt16ViaUint32 directly.  It verifies:

  * continuous mapping physical == logical;
  * strided mapping p = phi(q) for rank 1..4, including holes and large strides;
  * uint16 zero-extension of int16 self/value bit patterns;
  * uint32 accumulation wrap and low-16-bit write-back (mod 2**16);
  * grid-stride boundaries and empty tensors.

This is a host-side supplement only.  It cannot prove NPU cache visibility,
atomic ordering or inter-core SyncAll behaviour; those require device tests.
"""

import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[3]  # index_put_v2/
ARCH35 = ROOT.parent / "index" / "op_kernel" / "arch35"

STUBS = {
    "kernel_operator.h": r"""
#pragma once
#include <cstdint>
#include <cstddef>
#define __aicore__
#define __simt_callee__
#define __simt_vf__
#define __gm__
#define __ubuf__
#define LAUNCH_BOUND(x)
#define __launch_bounds__(x)
using GM_ADDR = uint8_t*;
namespace AscendC {
enum class TPosition { VECCALC };
enum class HardEvent { V_S };
using event_t = int32_t;
template <TPosition pos> struct TBuf {
    void* GetPhyAddr() { return nullptr; }
    template <typename T> struct Tensor { T* GetPhyAddr() { return nullptr; } };
    template <typename T> Tensor<T> Get() { return {}; }
};
struct TPipe {
    template <typename T> void InitBuffer(T&, uint32_t) {}
    int32_t FetchEventID(HardEvent) { return 0; }
};
template <typename T> struct GlobalTensor {
    void SetGlobalBuffer(T*, uint64_t) {}
    T* GetPhyAddr() { return nullptr; }
    T operator()(int64_t) const { return T{}; }
};
template <typename T> struct LocalTensor {
    T* GetPhyAddr() { return nullptr; }
    void SetValue(int64_t, T) {}
};
enum class MemDsbT { UB };
template <MemDsbT m> void DataSyncBarrier() {}
template <HardEvent e> void SetFlag(event_t) {}
template <HardEvent e> void WaitFlag(event_t) {}
inline void GetUintDivMagicAndShift(uint64_t&, uint64_t&, uint64_t) {}
namespace Simt {
template <typename T, typename M, typename S> T UintDiv(T v, M, S) { return v; }
}
}
inline uint32_t GetBlockIdx() { return 0; }
inline uint32_t GetBlockNum() { return 1; }
struct dim3 { uint32_t x; explicit dim3(uint32_t v) : x(v) {} };
inline dim3 blockIdx(0), threadIdx(0), blockDim(1);
template <auto Function, typename... Args> void asc_vf_call(dim3 dims, Args... args) {
    blockDim = dims;
    for (uint32_t t = 0; t < dims.x; ++t) { threadIdx.x = t; Function(args...); }
}
inline void asc_threadfence() {}
inline void asc_atomic_add(uint32_t* p, uint32_t v) { *p += v; }
inline void asc_atomic_add(int32_t* p, int32_t v) { *p += (uint32_t)v; }
inline void asc_atomic_add(uint16_t* p, uint16_t v) { *p = (uint16_t)(*p + v); }
inline void asc_atomic_add(int16_t* p, int16_t v) { *p = (int16_t)((uint16_t)*p + (uint16_t)v); }
using half = unsigned short;
using bfloat16_t = unsigned short;
""",
    "op_kernel/platform_util.h": "#pragma once\n",
    "simt_api/asc_simt.h": "#pragma once\n",
    "simt_api/device_atomic_functions.h": "#pragma once\n",
    "simt_api/device_sync_functions.h": "#pragma once\n",
    "simt_api/asc_fp16.h": "#pragma once\n",
    "simt_api/asc_bf16.h": "#pragma once\n",
    "kernel_tiling/kernel_tiling.h": "#pragma once\n",
}

CPP = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "index.h"

using namespace Index;

namespace {

constexpr uint32_t THREADS = 512;

int failures = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            ++failures;                                                              \
        }                                                                            \
    } while (0)

template <bool INIT, bool STRIDED>
void RunConvert(uint16_t* self, uint32_t* ws, uint64_t length, uint32_t blockNums,
                const uint64_t* view, uint32_t rank)
{
    for (uint32_t block = 0; block < blockNums; ++block) {
        asc_vf_call<ConvertInt16Workspace<INIT, STRIDED>>(
            dim3{THREADS}, reinterpret_cast<volatile uint16_t*>(self),
            reinterpret_cast<volatile uint32_t*>(ws), length, block, blockNums,
            reinterpret_cast<const uint64_t*>(view), rank);
    }
}

uint64_t Phi(uint64_t logical, const uint64_t* view, uint32_t rank)
{
    uint64_t physical = 0;
    uint64_t remaining = logical;
    for (uint32_t dim = rank; dim > 0; --dim) {
        const uint64_t size = view[dim - 1];
        physical += (remaining % size) * view[INT16_WORKSPACE_MAX_RANK + dim - 1];
        remaining /= size;
    }
    return physical;
}

void TestContinuousRoundTrip()
{
    constexpr uint64_t N = 1025;
    std::vector<int16_t> self(N);
    std::vector<uint32_t> ws(N + 8, 0xA5A5A5A5u);
    std::vector<int16_t> out(N);
    for (uint64_t i = 0; i < N; ++i) {
        self[i] = static_cast<int16_t>((i * 37u + 40000u) & 0xFFFFu);
    }
    RunConvert<true, false>(reinterpret_cast<uint16_t*>(self.data()), ws.data(), N, 3, nullptr, 0);
    for (uint64_t i = 0; i < N; ++i) {
        CHECK(ws[i] == static_cast<uint32_t>(static_cast<uint16_t>(self[i])));
    }
    for (uint64_t i = N; i < N + 8; ++i) {
        CHECK(ws[i] == 0xA5A5A5A5u);
    }
    for (uint64_t i = 0; i < N; ++i) {
        ws[i] = static_cast<uint32_t>(static_cast<uint16_t>(self[i])) + 0x12340000u;
    }
    RunConvert<false, false>(reinterpret_cast<uint16_t*>(out.data()), ws.data(), N, 3, nullptr, 0);
    for (uint64_t i = 0; i < N; ++i) {
        CHECK(static_cast<uint16_t>(out[i]) == static_cast<uint16_t>(self[i]));
    }
}

void TestStridedRank2()
{
    constexpr uint64_t D0 = 3, D1 = 5;
    constexpr uint64_t S0 = 7, S1 = 2;
    constexpr uint64_t LOGICAL = D0 * D1;
    constexpr uint64_t PHYSICAL = 1 + (D0 - 1) * S0 + (D1 - 1) * S1;  // 23
    uint64_t view[INT16_WORKSPACE_MAX_RANK * 2] = {0};
    view[0] = D0; view[1] = D1;
    view[INT16_WORKSPACE_MAX_RANK + 0] = S0;
    view[INT16_WORKSPACE_MAX_RANK + 1] = S1;

    std::vector<int16_t> self(PHYSICAL, 0x5A5A);
    std::vector<uint32_t> ws(PHYSICAL, 0xDEADBEEFu);
    std::vector<uint16_t> expectedPhysical;
    for (uint64_t q = 0; q < LOGICAL; ++q) {
        const uint64_t p = Phi(q, view, 2);
        self[p] = static_cast<int16_t>((q * 991u + 1234u) & 0xFFFFu);
        expectedPhysical.push_back(static_cast<uint16_t>(self[p]));
    }
    RunConvert<true, true>(reinterpret_cast<uint16_t*>(self.data()), ws.data(), LOGICAL, 2, view, 2);
    for (uint64_t q = 0; q < LOGICAL; ++q) {
        const uint64_t p = Phi(q, view, 2);
        CHECK(ws[p] == static_cast<uint32_t>(expectedPhysical[q]));
    }
    // Holes must stay untouched.
    for (uint64_t p = 0; p < PHYSICAL; ++p) {
        bool isHole = true;
        for (uint64_t q = 0; q < LOGICAL; ++q) {
            if (Phi(q, view, 2) == p) { isHole = false; break; }
        }
        if (isHole) CHECK(ws[p] == 0xDEADBEEFu);
    }
    // C only writes valid positions; holes in self stay 0x5A5A.
    RunConvert<false, true>(reinterpret_cast<uint16_t*>(self.data()), ws.data(), LOGICAL, 2, view, 2);
    for (uint64_t p = 0; p < PHYSICAL; ++p) {
        bool isHole = true;
        for (uint64_t q = 0; q < LOGICAL; ++q) {
            if (Phi(q, view, 2) == p) { isHole = false; break; }
        }
        if (isHole) CHECK(static_cast<uint16_t>(self[p]) == 0x5A5A);
    }
}

void TestStridedRank3And4()
{
    {
        constexpr uint64_t D[3] = {2, 3, 2};
        constexpr uint64_t S[3] = {11, 3, 1};
        constexpr uint64_t LOGICAL = D[0] * D[1] * D[2];
        uint64_t view[INT16_WORKSPACE_MAX_RANK * 2] = {0};
        for (int i = 0; i < 3; ++i) {
            view[i] = D[i];
            view[INT16_WORKSPACE_MAX_RANK + i] = S[i];
        }
        const uint64_t PHYSICAL = 1 + (D[0] - 1) * S[0] + (D[1] - 1) * S[1] + (D[2] - 1) * S[2];
        std::vector<uint16_t> self(PHYSICAL, 0x1111);
        std::vector<uint32_t> ws(PHYSICAL, 0x22222222u);
        for (uint64_t q = 0; q < LOGICAL; ++q) self[Phi(q, view, 3)] = static_cast<uint16_t>(q * 7 + 3);
        RunConvert<true, true>(self.data(), ws.data(), LOGICAL, 3, view, 3);
        for (uint64_t q = 0; q < LOGICAL; ++q) CHECK(ws[Phi(q, view, 3)] == self[Phi(q, view, 3)]);
    }
    {
        constexpr uint64_t D[4] = {2, 2, 2, 3};
        constexpr uint64_t S[4] = {19, 7, 3, 1};
        constexpr uint64_t LOGICAL = D[0] * D[1] * D[2] * D[3];
        uint64_t view[INT16_WORKSPACE_MAX_RANK * 2] = {0};
        for (int i = 0; i < 4; ++i) {
            view[i] = D[i];
            view[INT16_WORKSPACE_MAX_RANK + i] = S[i];
        }
        const uint64_t PHYSICAL =
            1 + (D[0] - 1) * S[0] + (D[1] - 1) * S[1] + (D[2] - 1) * S[2] + (D[3] - 1) * S[3];
        std::vector<uint16_t> self(PHYSICAL, 0x3333);
        std::vector<uint32_t> ws(PHYSICAL, 0x44444444u);
        for (uint64_t q = 0; q < LOGICAL; ++q) self[Phi(q, view, 4)] = static_cast<uint16_t>(q * 13 + 5);
        RunConvert<true, true>(self.data(), ws.data(), LOGICAL, 4, view, 4);
        for (uint64_t q = 0; q < LOGICAL; ++q) CHECK(ws[Phi(q, view, 4)] == self[Phi(q, view, 4)]);
    }
}

void TestAtomicWrap()
{
    // 65538 * (-1) == -2 (mod 65536) -> 65534
    {
        alignas(4) uint32_t ws[1] = {0};
        int16_t values[1] = {-1};
        IndexPutAddInt16ViaUint32 op;
        for (int i = 0; i < 65538; ++i) {
            op(reinterpret_cast<volatile int16_t*>(ws), values, 0, 0);
        }
        uint16_t out = 0;
        RunConvert<false, false>(&out, ws, 1, 1, nullptr, 0);
        CHECK(out == 65534);
    }
    // 131077 * 32767 == 32763 (mod 65536)
    {
        alignas(4) uint32_t ws[1] = {0};
        int16_t values[1] = {32767};
        IndexPutAddInt16ViaUint32 op;
        for (int i = 0; i < 131077; ++i) {
            op(reinterpret_cast<volatile int16_t*>(ws), values, 0, 0);
        }
        uint16_t out = 0;
        RunConvert<false, false>(&out, ws, 1, 1, nullptr, 0);
        CHECK(out == 32763);
    }
    // self(-32768) + (-1) == 32767 (mod 2**16)
    {
        int16_t self[1] = {static_cast<int16_t>(0x8000)};
        uint32_t ws[1] = {0};
        int16_t values[1] = {-1};
        RunConvert<true, false>(reinterpret_cast<uint16_t*>(self), ws, 1, 1, nullptr, 0);
        IndexPutAddInt16ViaUint32 op;
        op(reinterpret_cast<volatile int16_t*>(ws), values, 0, 0);
        int16_t out = 0;
        RunConvert<false, false>(reinterpret_cast<uint16_t*>(&out), ws, 1, 1, nullptr, 0);
        CHECK(static_cast<uint16_t>(out) == 0x7FFFu);
    }
}

void TestBoundaries()
{
    const uint64_t lengths[] = {0, 1, 2, 511, 512, 513, 1023, 1024, 1025};
    const uint32_t blocks[] = {1, 2, 4, 7};
    for (uint64_t n : lengths) {
        for (uint32_t b : blocks) {
            std::vector<int16_t> self(n + 4, 0x6B6B);
            std::vector<uint32_t> ws(n + 4, 0xCCCCCCCCu);
            std::vector<int16_t> out(n + 4, 0x7C7C);
            for (uint64_t i = 0; i < n; ++i) self[i] = static_cast<int16_t>(i * 17 + 1);
            RunConvert<true, false>(reinterpret_cast<uint16_t*>(self.data()), ws.data(), n, b, nullptr, 0);
            for (uint64_t i = 0; i < n; ++i) {
                CHECK(ws[i] == static_cast<uint32_t>(static_cast<uint16_t>(self[i])));
            }
            RunConvert<false, false>(reinterpret_cast<uint16_t*>(out.data()), ws.data(), n, b, nullptr, 0);
            for (uint64_t i = 0; i < n; ++i) {
                CHECK(static_cast<uint16_t>(out[i]) == static_cast<uint16_t>(self[i]));
            }
            for (uint64_t i = n; i < n + 4; ++i) {
                CHECK(ws[i] == 0xCCCCCCCCu);
                CHECK(static_cast<uint16_t>(out[i]) == 0x7C7Cu);
            }
        }
    }
}

}  // namespace

int main()
{
    TestContinuousRoundTrip();
    TestStridedRank2();
    TestStridedRank3And4();
    TestAtomicWrap();
    TestBoundaries();
    if (failures != 0) {
        std::printf("%d host-side int16 workspace check(s) failed\n", failures);
        return 1;
    }
    std::printf("all host-side int16 workspace checks passed\n");
    return 0;
}
"""


class Int16WorkspaceSimtHostTest(unittest.TestCase):
    def test_helper_mapping_and_wrap(self):
        with tempfile.TemporaryDirectory(
            prefix="index-put-v2-int16-simt-"
        ) as directory:
            build_dir = Path(directory)
            for relative, content in STUBS.items():
                path = build_dir / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(textwrap.dedent(content))
            source = build_dir / "int16_workspace_cases.cpp"
            source.write_text(CPP)
            executable = build_dir / "int16_workspace_cases"
            command = shlex.split(os.environ.get("CXX", "g++")) + [
                "-std=c++17",
                "-O1",
                "-g",
                "-Wall",
                "-Wextra",
                "-Wno-attributes",
                "-Wno-unknown-pragmas",
                "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all",
                "-I" + str(build_dir),
                "-I" + str(ARCH35),
                str(source),
                "-o",
                str(executable),
            ]
            subprocess.run(command, check=True, timeout=180)
            result = subprocess.run(
                [str(executable)],
                check=True,
                timeout=120,
                capture_output=True,
                text=True,
            )
            self.assertIn("all host-side int16 workspace checks passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
