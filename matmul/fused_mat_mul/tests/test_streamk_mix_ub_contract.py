#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU contracts for real StreamK Mix bodies, not device arithmetic or queue timing."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


CMCT = Path(__file__).resolve().parents[2] / "common/cmct"


def cpp_block(source, marker):
    start = source.index(marker)
    opening = source.index("{", start)
    depth = 1
    for end in range(opening + 1, len(source)):
        depth += (source[end] == "{") - (source[end] == "}")
        if depth == 0:
            return source[start : end + 1]
    raise AssertionError(f"unterminated C++ block: {marker}")


MOCKS = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <tuple>
#include <type_traits>
#define __aicore__
#define __host_aicore__
#define __gm__
#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #__VA_ARGS__); std::exit(1); } } while (false)
using GM_ADDR = unsigned char*;
template<class... T> using Shape = std::tuple<T...>;
template<class... T> using Coord = Shape<T...>;
template<size_t I, class T> auto Get(T const& t) { return std::get<I>(t); }
enum { MNK_M, MNK_N, MNK_K, MNK_B };
enum { PIPE_V, PIPE_MTE3 };
struct Half { uint16_t bits; };
struct BFloat16 { uint16_t bits; };
static_assert(sizeof(Half) == 2 && sizeof(BFloat16) == 2);
struct AddPolicy { static constexpr bool enableAdd = true, enableMul = false; };
struct MulPolicy { static constexpr bool enableAdd = false, enableMul = true; };
struct Stats {
    int traps = 0, views = 0, loads = 0, stores = 0, waits = 0, releases = 0;
    int constructors = 0, producers = 0, shapeQueries = 0;
    uint64_t storeBytes = 0;
    std::string events;
} stats;
bool isAiv = true;
#define ASCEND_IS_AIV (isAiv)
namespace AscendC {
namespace Std { using std::min; }
template<class A, class B> using IsSameType = std::is_same<A, B>;
inline uint64_t TOTAL_UB_SIZE = 0;
inline int subIdx = 0;
inline int64_t lateUb = -1;
inline int GetSubBlockIdx() {
    // Simulate a UB failure after CanRunTile, without changing the production body.
    if (lateUb >= 0) TOTAL_UB_SIZE = static_cast<uint64_t>(lateUb);
    return subIdx;
}
inline void Trap() { ++stats.traps; stats.events += 'T'; }
template<class T> constexpr int AuxGetC0Size() { return 32 / sizeof(T); }
enum class TPosition { VECIN };
enum class HardEvent { MTE2_V, MTE3_MTE2, V_MTE3 };
enum class RoundMode { CAST_NONE, CAST_RINT };
template<HardEvent> void SetFlag(uint16_t) {}
template<HardEvent> void WaitFlag(uint16_t) {}
template<int> void PipeBarrier() {}
template<int Mode, int Pipe> void CrossCoreWaitFlag(uint16_t flag) {
    CHECK(Mode == 4 && Pipe == PIPE_V && flag == 8);
    ++stats.waits; stats.events += 'W';
}
template<int Mode, int Pipe> void CrossCoreSetFlag(uint16_t flag) {
    CHECK(Mode == 4 && Pipe == PIPE_MTE3 && flag == 5);
    ++stats.releases; stats.events += 'R';
}
template<class T> struct LocalTensor {
    uint64_t offset = 0, limit = 0;
    LocalTensor() = default;
    LocalTensor(uint64_t p, uint64_t end) : offset(p), limit(end) {}
    LocalTensor(TPosition, uint64_t p, uint64_t count) : offset(p), limit(p + count * sizeof(T)) {}
    void CheckBytes(uint64_t bytes) const { CHECK(offset <= limit && bytes <= limit - offset); }
    void Check(uint64_t count) const { CHECK(offset <= limit && count <= (limit - offset) / sizeof(T)); }
    LocalTensor operator[](uint64_t i) const {
        ++stats.views; Check(i); return {offset + i * sizeof(T), limit};
    }
    template<class U> LocalTensor<U> ReinterpretCast() const {
        ++stats.views; CHECK(offset % alignof(U) == 0); return {offset, limit};
    }
};
template<class T> struct GlobalTensor {
    void SetGlobalBuffer(T*) {}
    GlobalTensor operator[](int64_t i) const { CHECK(i >= 0); ++stats.views; return {}; }
};
struct DataCopyExtParams { uint16_t blockCount; uint32_t blockLen, srcStride, dstStride, reserved; };
template<class T> struct DataCopyPadExtParams { bool pad; uint8_t left, right; T value; };
template<class T> void DataCopyPad(LocalTensor<T> dst, GlobalTensor<T>, DataCopyExtParams p,
                                  DataCopyPadExtParams<T>) {
    uint64_t rowBytes = (p.blockLen + 31UL) / 32 * 32;
    dst.CheckBytes(p.blockCount * rowBytes + (p.blockCount - 1) * p.dstStride * 32UL);
    ++stats.loads; stats.events += 'L';
}
template<class T> void DataCopyPad(GlobalTensor<T>, LocalTensor<T> src, DataCopyExtParams p) {
    uint64_t rowBytes = (p.blockLen + 31UL) / 32 * 32;
    src.CheckBytes(p.blockCount * rowBytes + (p.blockCount - 1) * p.srcStride * 32UL);
    ++stats.stores; stats.storeBytes += p.blockCount * p.blockLen; stats.events += 'S';
}
template<class D, class S> void Cast(LocalTensor<D> dst, LocalTensor<S> src, RoundMode, uint32_t n) {
    dst.Check(n); src.Check(n);
}
template<class T> void Add(LocalTensor<T> dst, LocalTensor<T> a, LocalTensor<T> b, uint32_t n) {
    dst.Check(n); a.Check(n); b.Check(n);
}
template<class T> void Mul(LocalTensor<T> dst, LocalTensor<T> a, LocalTensor<T> b, uint32_t n) {
    Add(dst, a, b, n);
}
}
using Tile = Shape<int64_t, int64_t, int64_t, int64_t>;
struct Scheduler {
    Tile shape;
    int totalMNTileNumInDP_;
    Tile GetSingleCoreShape(int i) { CHECK(i == 0); ++stats.shapeQueries; return shape; }
};
struct Mmad {
    Mmad() { ++stats.constructors; stats.events += 'C'; }
    void operator()() { ++stats.producers; stats.events += 'P'; }
};
struct FailedEpilogue {
    static bool CanRunTile(Tile const&) { return true; }
    bool RunTile(Tile const&, Tile const&, int, int) { AscendC::Trap(); return false; }
};
"""

CASES = r"""
template<class Out, class Mm, class Policy> void CheckContracts(std::string const& mode) {
    using E = Cmct::Gemm::Block::BlockEpilogueStreamKMixFusion<Out, Mm, Policy>;
    constexpr bool fp32 = std::is_same_v<Mm, float>;
    using namespace AscendC;
    // Fixed byte budgets are independent oracles for the production admission helper.
    for (auto [m, n, budget] : {
            std::tuple{256, 256, fp32 ? 132608 : 68096},
            std::tuple{255, 17, fp32 ? 16576 : 8512},
            std::tuple{255, 16, fp32 ? 8288 : 4256},
            std::tuple{1, 17, fp32 ? 320 : 384}}) {
        Tile shape{m, n, 0, 0};
        TOTAL_UB_SIZE = budget;
        CHECK(E::CanRunTile(shape));
        TOTAL_UB_SIZE = budget - 1;
        CHECK(!E::CanRunTile(shape));
        if (mode == "footprint") continue;
        for (int sub : {0, 1}) {
            stats = {}; subIdx = sub; lateUb = -1; isAiv = true; TOTAL_UB_SIZE = budget;
            E op;
            op.Init({}, shape, 1, 1, 1, 1);
            if (mode == "run_tile") CHECK(op.RunTile({}, shape, 1, 0));
            else Protocol(op, shape);
            CHECK(stats.traps == 0);
            CHECK(stats.storeBytes == static_cast<uint64_t>((sub ? m / 2 : (m + 1) / 2) * n * sizeof(Out)));
            if (m == 1 && sub == 1) {
                CHECK(stats.views == 0 && stats.loads == 0 && stats.stores == 0);
                if (mode == "protocol") CHECK(stats.events == "CWR");
            } else {
                CHECK(stats.stores > 0 && stats.loads == stats.stores);
                if (mode == "protocol") {
                    CHECK(stats.events.find('W') < stats.events.find('S'));
                    CHECK(stats.events.back() == 'R' && stats.events[stats.events.size() - 2] == 'S');
                }
            }
            if (mode == "protocol") CHECK(stats.waits == 1 && stats.releases == 1);
            else {
                stats = {}; TOTAL_UB_SIZE = budget - 1;
                CHECK(!op.RunTile({}, shape, 1, 0));
                CHECK(stats.traps == 1 && stats.views == 0 && stats.loads == 0 && stats.stores == 0);
            }
        }
        if (mode != "protocol") continue;
        for (bool role : {false, true}) {
            isAiv = role; stats = {}; TOTAL_UB_SIZE = budget - 1;
            E op;
            Protocol(op, shape);
            CHECK(stats.traps == int(role) && stats.shapeQueries == 1);
            CHECK(stats.constructors == 0 && stats.producers == 0 && stats.views == 0);
            CHECK(stats.loads == 0 && stats.stores == 0 && stats.waits == 0 && stats.releases == 0);
            stats = {};
            Protocol(op, shape, 0); // Pure SK must not consult a nonexistent DP tile.
            CHECK(stats.traps == 0 && stats.shapeQueries == 0 && stats.constructors == 1);
            CHECK(stats.producers == int(!role) && stats.waits == 0 && stats.releases == 0);
        }
        isAiv = false; stats = {}; TOTAL_UB_SIZE = budget;
        E op;
        Protocol(op, shape);
        CHECK(stats.events == "CP" && stats.producers == 1);
    }
    isAiv = true; lateUb = -1;
    if (mode == "protocol") {
        for (int64_t afterCheck : {int64_t{0}, int64_t{fp32 ? 132607 : 68095}}) {
            stats = {}; TOTAL_UB_SIZE = fp32 ? 132608 : 68096; lateUb = afterCheck;
            E op;
            op.Init({}, {256, 256, 0, 0}, 1, 1, 1, 1);
            Protocol(op, {256, 256, 0, 0});
            CHECK(stats.events == "CWT" && stats.traps == 1 && stats.releases == 0);
            CHECK(stats.views == 0 && stats.loads == 0 && stats.stores == 0);
        }
        lateUb = -1; stats = {};
        FailedEpilogue failed;
        Protocol(failed, {1, 17, 0, 0});
        CHECK(stats.events == "CWT" && stats.releases == 0);
        return;
    }
    constexpr int64_t max = std::numeric_limits<int64_t>::max();
    for (Tile shape : {Tile{max, 1, 0, 0}, Tile{max, 256, 0, 0},
                       Tile{1, max, 0, 0}, Tile{max, max, 0, 0}}) {
        stats = {}; TOTAL_UB_SIZE = 132608;
        CHECK(!E::CanRunTile(shape));
        if (mode == "run_tile") {
            E op;
            CHECK(!op.RunTile({}, shape, 1, 0));
            CHECK(stats.traps == 1 && stats.views == 0 && stats.loads == 0 && stats.stores == 0);
        }
    }
    for (Tile shape : {Tile{0, 17, 0, 0}, Tile{1, 0, 0, 0}, Tile{0, 0, 0, 0}}) {
        stats = {}; TOTAL_UB_SIZE = 0;
        CHECK(E::CanRunTile(shape));
        E op;
        CHECK(op.RunTile({}, shape, 1, 0));
        CHECK(stats.traps == 0 && stats.views == 0 && stats.loads == 0 && stats.stores == 0);
    }
}
int main(int argc, char** argv) {
    CHECK(argc == 2);
    std::string mode = argv[1];
    CHECK(mode == "footprint" || mode == "run_tile" || mode == "protocol");
    CheckContracts<Half, float, AddPolicy>(mode);
    CheckContracts<Half, float, MulPolicy>(mode);
    CheckContracts<Half, Half, AddPolicy>(mode);
    CheckContracts<Half, Half, MulPolicy>(mode);
    CheckContracts<BFloat16, float, AddPolicy>(mode);
    CheckContracts<BFloat16, float, MulPolicy>(mode);
    CheckContracts<BFloat16, BFloat16, AddPolicy>(mode);
    CheckContracts<BFloat16, BFloat16, MulPolicy>(mode);
}
"""


class StreamKMixUbContractTest(unittest.TestCase):
    def test_compiled_production_contract(self):
        compiler = os.environ.get("STREAMK_CXX") or next(
            (
                path
                for name in ("c++", "g++", "clang++", "zig")
                if (path := shutil.which(name))
            ),
            None,
        )
        if not compiler:
            self.skipTest(
                "requires a C++17 compiler; set STREAMK_CXX (bare zig is supported)"
            )
        command = [compiler]
        if Path(compiler).stem.lower() == "zig":
            command.append("c++")

        header = (CMCT / "epilogue/block_epilogue_streamk_mix_fusion.h").read_text(
            encoding="utf-8"
        )
        header = header[header.index("namespace Cmct {") :]
        utils = (CMCT / "utils/common_utils.h").read_text(encoding="utf-8")
        align = cpp_block(utils, "__aicore__ inline uint64_t Align(")
        ceil_align = cpp_block(utils, "__host_aicore__ inline int64_t CeilAlign(")
        kernel = (CMCT / "kernel/kernel_matmul_mix_streamk.h").read_text(
            encoding="utf-8"
        )
        run = cpp_block(kernel, "__aicore__ inline void Run(Params const& params)")
        preflight = cpp_block(run, "if (bs.totalMNTileNumInDP_ > 0")
        guard_end = run.index(preflight) + len(preflight)
        self.assertLess(run.index("BlockSchedulerOp bs("), run.index(preflight))
        for marker in (
            "BlockMmadOp blockMmadOp;",
            "AscendC::SetHF32Mode(",
            "AscendC::SetHF32TransMode(",
            "SetMMLayoutTransform(",
            "AscendC::CrossCore",
            "blockMmadOp.template",
        ):
            self.assertGreater(run.index(marker), guard_end, marker)
        self.assertNotRegex(
            run[: run.index(preflight)],
            r"\b(?:DataCopy\w*|(?:CrossCore)?(?:Set|Wait)Flag)\s*[<(]",
        )
        consumer = cpp_block(
            run[run.index("auto blockOffset =") :], "if ASCEND_IS_AIV {"
        )
        self.assertRegex(
            consumer,
            r"if \(!epilogueOp\.RunTile\(coord, blkShape, 1, cOffset\)\)\s*\{\s*return;\s*\}",
        )
        self.assertEqual(consumer.count("CrossCoreSetFlag"), 1)
        self.assertLess(
            consumer.index("if (!epilogueOp.RunTile"),
            consumer.index("CrossCoreSetFlag"),
        )

        protocol = (
            """
template<class BlockEpilogue>
void Protocol(BlockEpilogue& epilogueOp, Tile blkShape, int dpCount = 1) {
    Scheduler bs{blkShape, dpCount};
"""
            + preflight
            + """
    Mmad blockMmadOp;
    if (!isAiv) { blockMmadOp(); return; }
    if (!dpCount) return;
    constexpr int AIC_SYNC_AIV_MODE_4 = 4, AIC_SYNC_AIV_FLAG = 8, AIV_SYNC_AIC_FLAG = 5;
    constexpr int COUNT_ID_MAX = 15, COUNT_FLAG = 3;
    int count = 0, countId = 0, cOffset = 0;
    Tile coord{};
    bool isSk = false;
    for (int once = 0; once < 1; ++once) {
"""
            + consumer
            + "\n    }\n}\n"
        )
        code = (
            MOCKS
            + "\nnamespace Cmct { namespace Gemm {\n"
            + align
            + ceil_align
            + "\n}}\n"
            + header
            + protocol
            + CASES
        )
        with tempfile.TemporaryDirectory(prefix="streamk-mix-ub-") as tmp:
            binary = Path(tmp) / ("contract.exe" if os.name == "nt" else "contract")
            result = subprocess.run(
                command + ["-std=c++17", "-O0", "-x", "c++", "-", "-o", str(binary)],
                input=code,
                text=True,
                capture_output=True,
                timeout=180,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            for case in ("footprint", "run_tile", "protocol"):
                with self.subTest(case=case):
                    result = subprocess.run(
                        [str(binary), case], text=True, capture_output=True, timeout=30
                    )
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )


if __name__ == "__main__":
    unittest.main()
