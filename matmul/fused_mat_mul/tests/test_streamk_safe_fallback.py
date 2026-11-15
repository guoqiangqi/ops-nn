#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
HOST = (
    ROOT
    / "fused_mat_mul/op_host/op_tiling/arch35/fused_mat_mul_basic_streamk_tiling.cpp"
)


def method(source, name):
    start = source.index(name)
    start = source.rfind("\n", 0, start) + 1
    opening = source.index("{", start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


PREFIX = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <set>
#include <string>
#include <type_traits>
namespace ge {
enum graphStatus { GRAPH_SUCCESS, GRAPH_FAILED };
enum DataType { DT_FLOAT, DT_FLOAT16, DT_BF16 };
int GetSizeByDataType(DataType type) {
    switch (type) {
        case DT_FLOAT: return 4;
        case DT_FLOAT16:
        case DT_BF16: return 2;
    }
    return 0;
}
}
enum class NpuArch { DAV_3510, DAV_9201 };
constexpr uint64_t BASIC_BLOCK_SIZE_256 = 256, DATA_SIZE_FP32 = 4, ATTR_OP_TYPE_IDX = 3;
constexpr uint64_t ATTR_INNER_PRECISE_IDX = 4;
constexpr int64_t INNER_PRECISE_HIGH_PRECISION = 0, INNER_PRECISE_HIGH_PERFORMANCE = 1;
struct Attrs {
    std::string op;
    int64_t innerPrecise = INNER_PRECISE_HIGH_PRECISION;
    bool hasInnerPrecise = true;
    mutable uint64_t precisionReads = 0;
    template<class T> const T* GetAttrPointer(uint64_t index) const {
        if constexpr (std::is_same_v<T, char>) {
            return index == ATTR_OP_TYPE_IDX ? op.c_str() : nullptr;
        } else if constexpr (std::is_same_v<T, int64_t>) {
            if (index == ATTR_INNER_PRECISE_IDX) {
                ++precisionReads;
                return hasInnerPrecise ? &innerPrecise : nullptr;
            }
        }
        return nullptr;
    }
};
struct Context {
    Attrs attrs;
    bool hasAttrs = true;
    mutable uint64_t attrReads = 0;
    const Attrs* GetAttrs() const {
        ++attrReads;
        return hasAttrs ? &attrs : nullptr;
    }
};
bool IsAddMulOpType(const std::string& op) { return op == "add" || op == "mul"; }
bool IsGeluOpType(const std::string& op) { return op == "gelu_erf" || op == "gelu_tanh"; }
const std::set<std::string> FusedOpTypeSupportStreamK = {"relu", "16cast32", "add", "mul",
                                                     "gelu_erf", "gelu_tanh"};
bool IsFusedMatMulBmmShape(Context*) { return true; }
#define OPS_CHECK_NULL_WITH_CONTEXT(context, ptr) if (!(ptr)) return false
#define OP_LOGD(name, ...) ((void)(name))
struct BatchInfo { uint64_t batchC = 1; };
struct Args {
    uint64_t mValue = 0, nValue = 0, kValue = 0;
    ge::DataType cType = ge::DT_FLOAT;
    bool hasBias = false;
    const char* opName = "ut";
    BatchInfo batchInfoStore{};
    BatchInfo* batchInfo = &batchInfoStore;
};
struct TailInfo { uint64_t kCnt = 1; };
struct Info { uint64_t baseM, baseN, usedCoreNum, singleCoreK; TailInfo tailInfo; };
struct Compile { NpuArch npuArch; uint64_t aicNum, ubSize, btSize; };
class MatMulV3BasicStreamKTiling {
public:
    Context* context_;
    Args args_{};
    Info runInfo_{};
    Compile compileInfo_{};
    bool basicApi_ = false;
    ge::graphStatus parentStatus = ge::GRAPH_SUCCESS;
    bool IsCapable() { return true; }
    ge::graphStatus DoOpTiling() { return parentStatus; }
    ge::graphStatus AdjustOpTiling() {
        if (args_.hasBias) runInfo_.baseN = std::min(std::max(compileInfo_.btSize, uint64_t(256)), runInfo_.baseN);
        return parentStatus;
    }
};
class FusedMatMulStreamKTiling : public MatMulV3BasicStreamKTiling {
public:
    bool isSplitK_ = false;
    bool IsCapable();
    ge::graphStatus DoOpTiling();
    ge::graphStatus AdjustOpTiling() { return ge::GRAPH_SUCCESS; }
};
class BatchMatMulV3BasicStreamKTiling {
public:
    Context* context_;
    Args args_{};
    Info runInfo_{};
    Compile compileInfo_{};
    BatchInfo* batchInfo_{nullptr};
    ge::graphStatus parentStatus = ge::GRAPH_SUCCESS;
    bool IsCapable() { return true; }
    ge::graphStatus DoOpTiling() { return parentStatus; }
    ge::graphStatus AdjustOpTiling() {
        if (args_.hasBias) runInfo_.baseN = std::min(std::max(compileInfo_.btSize, uint64_t(256)), runInfo_.baseN);
        return parentStatus;
    }
};
class FusedMatMulBatchStreamKTiling : public BatchMatMulV3BasicStreamKTiling {
public:
    bool useMixStreamK_ = false;
    bool IsCapable();
    bool CanUseMixStreamK() const;
    ge::graphStatus DoOpTiling();
    ge::graphStatus AdjustOpTiling();
};
"""

SUFFIX = r"""
int main() {
    Context ctx;
    BatchInfo info2;
    info2.batchC = 2;

    // Single-matrix Add/Mul keeps the upstream contract: no Mix admission, pure SK only.
    for (const auto* op : {"add", "mul"}) {
        ctx.attrs.op = op;
        for (auto type : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
            FusedMatMulStreamKTiling t;
            t.context_ = &ctx;
            t.compileInfo_ = {NpuArch::DAV_3510, 32, 253952, 256};
            t.args_ = {256, 16 * 256, 8192, type};
            t.args_.batchInfo = &t.args_.batchInfoStore;
            t.runInfo_ = {256, 256, 32, 4096};
            // 1x16 MN tiles stay under aicNum/2, so pure SK is accepted.
            assert(t.IsCapable());
            assert(t.DoOpTiling() == ge::GRAPH_SUCCESS);
            // A rejected geometry must be filtered before tiling, not after.
            t.args_.nValue = 64 * 256;
            assert(!t.IsCapable());
            t.args_.nValue = 16 * 256;
            t.args_.batchInfoStore.batchC = 2;
            assert(!t.IsCapable()); // single-matrix route rejects batch > 1
            t.args_.batchInfoStore.batchC = 1;
            ctx.attrs.op = "relu";
            assert(t.IsCapable());
            ctx.attrs.op = op;
        }
        ctx.attrs.op = "gelu_erf";
        {
            FusedMatMulStreamKTiling g;
            g.context_ = &ctx;
            g.compileInfo_ = {NpuArch::DAV_3510, 32, 253952, 256};
            g.args_ = {256, 64 * 256, 8192, ge::DT_FLOAT};
            g.args_.batchInfo = &g.args_.batchInfoStore;
            g.runInfo_ = {256, 256, 32, 4096};
            assert(!g.IsCapable()); // GELU is also pure-SK limited
        }
        ctx.attrs.op = op;
    }

    // Batch admission: relu/add/mul reachable, other fused op types rejected.
    FusedMatMulBatchStreamKTiling batch;
    batch.context_ = &ctx;
    for (const auto* op : {"relu", "add", "mul"}) {
        ctx.attrs.op = op;
        assert(batch.IsCapable());
    }
    for (const auto* op : {"gelu_erf", "16cast32"}) {
        ctx.attrs.op = op;
        assert(!batch.IsCapable());
    }

    // Batch Mix admission: batch=2, M=N=256, K=4096 with 2 K slices is admitted.
    FusedMatMulBatchStreamKTiling m;
    m.context_ = &ctx;
    ctx.attrs.op = "add";
    m.batchInfo_ = &info2;
    m.compileInfo_ = {NpuArch::DAV_3510, 32, 253952, 256};
    m.args_ = {256, 256, 4096, ge::DT_BF16};
    m.args_.batchInfo = &info2;
    m.runInfo_ = {256, 256, 32, 2048};
    m.runInfo_.tailInfo.kCnt = 1;
    assert(m.CanUseMixStreamK());
    m.runInfo_.tailInfo.kCnt = 2;
    assert(m.CanUseMixStreamK());
    // FP32 output keeps the inherited path.
    m.args_.cType = ge::DT_FLOAT;
    assert(!m.CanUseMixStreamK());
    m.args_.cType = ge::DT_BF16;
    // A tile larger than the fixed 256x256 slot cannot use the Mix workspace.
    m.runInfo_.baseN = 512;
    assert(!m.CanUseMixStreamK());
    m.runInfo_.baseN = 256;
    // A full DP wave (zero MN remainder) leaves no SK task to reduce.
    m.args_.nValue = 32 * 256;
    assert(!m.CanUseMixStreamK());
    m.args_.nValue = 256;
    // Slots are tail tiles x K slices x batch: all 32 AIC slots are the ceiling.
    m.runInfo_.tailInfo.kCnt = 17;
    assert(!m.CanUseMixStreamK());
    m.runInfo_.tailInfo.kCnt = 16;
    assert(m.CanUseMixStreamK());
    m.runInfo_.tailInfo.kCnt = 2;
    info2.batchC = 32;
    assert(!m.CanUseMixStreamK());
    info2.batchC = 2;
    // The reducer must hold one FP32 tile per K slice plus staging in UB.
    m.compileInfo_.ubSize = 1;
    assert(!m.CanUseMixStreamK());
    m.compileInfo_.ubSize = 253952;
    // Only DAV_3510 runs the 1:2 shared-UB Mix protocol.
    m.compileInfo_.npuArch = NpuArch::DAV_9201;
    assert(!m.CanUseMixStreamK());

    // A rejected Add/Mul must fail tiling so the registry retries, because the kernel
    // selects the Mix implementation from the output dtype alone.
    m.compileInfo_.npuArch = NpuArch::DAV_3510;
    m.runInfo_.baseN = 512;
    assert(m.DoOpTiling() == ge::GRAPH_SUCCESS);
    assert(!m.useMixStreamK_);
    assert(m.AdjustOpTiling() == ge::GRAPH_FAILED);
    assert(!m.useMixStreamK_);
    m.runInfo_.baseN = 256;
    assert(m.DoOpTiling() == ge::GRAPH_SUCCESS);
    assert(m.useMixStreamK_);
    assert(m.AdjustOpTiling() == ge::GRAPH_SUCCESS);
    assert(m.useMixStreamK_);
    // FP32 output never uses the Mix slots, so it keeps the inherited behaviour.
    m.args_.cType = ge::DT_FLOAT;
    assert(m.AdjustOpTiling() == ge::GRAPH_SUCCESS);
    assert(!m.useMixStreamK_);
    // relu keeps the inherited Tensor path untouched.
    m.args_.cType = ge::DT_BF16;
    ctx.attrs.op = "relu";
    assert(m.AdjustOpTiling() == ge::GRAPH_SUCCESS);
    assert(!m.useMixStreamK_);

    for (const auto* op : {"add", "mul"}) {
        ctx.attrs.op = op;
        for (auto type : {ge::DT_FLOAT16, ge::DT_BF16}) {
            FusedMatMulBatchStreamKTiling dp;
            dp.context_ = &ctx;
            dp.batchInfo_ = &info2;
            dp.args_ = {256, 33 * 256, 65536, type};
            dp.args_.batchInfo = &info2;
            dp.runInfo_ = {256, 256, 32, 32768};
            dp.runInfo_.tailInfo.kCnt = 2;
            dp.compileInfo_ = {NpuArch::DAV_3510, 32, 132608, 256};

            // 33 MN tiles contain a DP wave and one SK tail tile. High precision
            // needs 128 * 256 * 4 MM bytes plus one 256 * 6 scratch row.
            ctx.attrs.innerPrecise = INNER_PRECISE_HIGH_PRECISION;
            assert(dp.CanUseMixStreamK());
            dp.compileInfo_.ubSize = 132607;
            assert(!dp.CanUseMixStreamK());
            dp.compileInfo_.ubSize = 131072;
            assert(!dp.CanUseMixStreamK());
            // The unchanged SK admission bound passes at 131072, with no DP wave.
            dp.args_.nValue = 256;
            assert(dp.CanUseMixStreamK());
            dp.compileInfo_.ubSize = 131071;
            assert(!dp.CanUseMixStreamK());
            dp.args_.nValue = 33 * 256;
            dp.compileInfo_.ubSize = 131072;
            ctx.attrs.innerPrecise = INNER_PRECISE_HIGH_PERFORMANCE;
            assert(dp.CanUseMixStreamK()); // 128 * 256 * 2 + 256 * 10 fits.

            // Unsupported precision values reject DP, but pure SK never reads attrs.
            for (int64_t precision : {INNER_PRECISE_HIGH_PRECISION,
                                      INNER_PRECISE_HIGH_PERFORMANCE, int64_t(-1), int64_t(2)}) {
                ctx.attrs.innerPrecise = precision;
                dp.args_.nValue = 33 * 256;
                dp.compileInfo_.ubSize = 253952;
                uint64_t precisionReads = ctx.attrs.precisionReads;
                assert(dp.CanUseMixStreamK() == (precision == INNER_PRECISE_HIGH_PRECISION ||
                                                precision == INNER_PRECISE_HIGH_PERFORMANCE));
                assert(ctx.attrs.precisionReads == precisionReads + 1);
                dp.args_.nValue = 256;
                dp.compileInfo_.ubSize = 131072;
                uint64_t attrReads = ctx.attrReads;
                precisionReads = ctx.attrs.precisionReads;
                assert(dp.CanUseMixStreamK());
                assert(ctx.attrReads == attrReads);
                assert(ctx.attrs.precisionReads == precisionReads);
            }

            // Missing precision pointer, null attrs, and null context reject DP only.
            for (int missing : {0, 1, 2}) {
                ctx.attrs.hasInnerPrecise = missing != 0;
                ctx.hasAttrs = missing != 1;
                dp.context_ = missing == 2 ? nullptr : &ctx;
                dp.args_.nValue = 33 * 256;
                dp.compileInfo_.ubSize = 253952;
                assert(!dp.CanUseMixStreamK());
                dp.args_.nValue = 256;
                dp.compileInfo_.ubSize = 131072;
                uint64_t attrReads = ctx.attrReads;
                uint64_t precisionReads = ctx.attrs.precisionReads;
                assert(dp.CanUseMixStreamK());
                assert(ctx.attrReads == attrReads);
                assert(ctx.attrs.precisionReads == precisionReads);
            }
            ctx.attrs.hasInnerPrecise = true;
            ctx.hasAttrs = true;
            dp.context_ = &ctx;

            // Odd M rounds up per AIV; N=17 pads to 32 elements. kCnt=16 keeps
            // the SK bound at 4896, below every DP boundary checked here.
            dp.args_.nValue = 33 * 17;
            dp.runInfo_ = {255, 17, 32, 4096};
            dp.runInfo_.tailInfo.kCnt = 16;
            for (int64_t precision : {INNER_PRECISE_HIGH_PRECISION, INNER_PRECISE_HIGH_PERFORMANCE}) {
                ctx.attrs.innerPrecise = precision;
                for (uint64_t actualM : {255, 159}) {
                    dp.args_.mValue = actualM;
                    // M=159 is smaller than baseM: resident rows must use min(M, baseM).
                    uint64_t required = precision == INNER_PRECISE_HIGH_PRECISION ?
                        (actualM == 255 ? 16576 : 10432) : (actualM == 255 ? 8512 : 5440);
                    dp.compileInfo_.ubSize = required;
                    assert(dp.CanUseMixStreamK());
                    dp.compileInfo_.ubSize = required - 1;
                    assert(!dp.CanUseMixStreamK());
                }
            }

            // Parent bias adjustment clamps baseN from 512 to 256. Admission must
            // use that final geometry, not the rejected result cached by DoOpTiling.
            ctx.attrs.innerPrecise = INNER_PRECISE_HIGH_PRECISION;
            dp.args_ = {256, 33 * 256, 65536, type};
            dp.args_.batchInfo = &info2;
            dp.args_.hasBias = true;
            dp.runInfo_ = {256, 512, 32, 32768};
            dp.runInfo_.tailInfo.kCnt = 2;
            dp.compileInfo_.ubSize = 132608;
            assert(dp.DoOpTiling() == ge::GRAPH_SUCCESS);
            assert(!dp.useMixStreamK_);
            assert(dp.runInfo_.baseN == 512);
            assert(dp.AdjustOpTiling() == ge::GRAPH_SUCCESS);
            assert(dp.runInfo_.baseN == 256);
            assert(dp.useMixStreamK_);

            // A previously admitted tile must fail if its final UB budget shrinks.
            dp.compileInfo_.ubSize = 132607;
            assert(dp.AdjustOpTiling() == ge::GRAPH_FAILED);
            assert(!dp.useMixStreamK_);

            // Parent failure returns before reading attrs or updating admission,
            // even when the cached result disagrees with the new UB geometry.
            dp.compileInfo_.ubSize = 132608;
            assert(dp.DoOpTiling() == ge::GRAPH_SUCCESS);
            assert(dp.useMixStreamK_);
            dp.parentStatus = ge::GRAPH_FAILED;
            dp.compileInfo_.ubSize = 132607;
            uint64_t attrReads = ctx.attrReads;
            uint64_t precisionReads = ctx.attrs.precisionReads;
            assert(dp.AdjustOpTiling() == ge::GRAPH_FAILED);
            assert(dp.useMixStreamK_);
            assert(ctx.attrReads == attrReads);
            assert(ctx.attrs.precisionReads == precisionReads);
            assert(dp.DoOpTiling() == ge::GRAPH_FAILED);
            assert(dp.useMixStreamK_);
            assert(ctx.attrReads == attrReads);
            assert(ctx.attrs.precisionReads == precisionReads);

            dp.parentStatus = ge::GRAPH_SUCCESS;
            assert(dp.AdjustOpTiling() == ge::GRAPH_FAILED);
            assert(!dp.useMixStreamK_);
        }
    }
}
"""


class StreamKSafeFallbackTest(unittest.TestCase):
    def test_actual_host_methods(self):
        compiler = (
            os.environ.get("STREAMK_CXX")
            or shutil.which("c++")
            or shutil.which("g++")
            or shutil.which("clang++")
        )
        if not compiler:
            self.skipTest("set STREAMK_CXX to a C++ compiler")
        command = [compiler]
        if Path(compiler).stem.lower() == "zig":
            command.append("c++")
        source = HOST.read_text(encoding="utf-8")
        methods = "\n".join(
            method(source, name)
            for name in (
                "FusedMatMulStreamKTiling::DoOpTiling()",
                "FusedMatMulStreamKTiling::IsCapable()",
                "FusedMatMulBatchStreamKTiling::IsCapable()",
                "FusedMatMulBatchStreamKTiling::DoOpTiling()",
                "FusedMatMulBatchStreamKTiling::CanUseMixStreamK() const",
                "FusedMatMulBatchStreamKTiling::AdjustOpTiling()",
            )
        )
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            cpp = Path(temp) / "fallback.cpp"
            exe = Path(temp) / ("fallback.exe" if os.name == "nt" else "fallback")
            cpp.write_text(PREFIX + methods + SUFFIX, encoding="utf-8")
            subprocess.run(
                command + ["-std=c++17", str(cpp), "-o", str(exe)], check=True
            )
            subprocess.run([str(exe)], check=True)

    def test_registry_and_lifecycle_retry_before_publishing(self):
        lifecycle = (
            ROOT / "mat_mul_v3/op_host/op_tiling/arch35/matmul_base_tiling.h"
        ).read_text(encoding="utf-8")
        registry = (
            ROOT / "mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
        ).read_text(encoding="utf-8")
        self.assertLess(
            lifecycle.index("ret = DoOpTiling()"),
            lifecycle.index("ret = AdjustOpTiling()"),
        )
        self.assertLess(
            lifecycle.index("ret = AdjustOpTiling()"),
            lifecycle.index("ret = PostTiling()"),
        )
        self.assertIn("if (status == ge::GRAPH_SUCCESS)", registry)
        self.assertIn('"Ignore general op tiling priority=%d"', registry)

    def test_dp_prefix_matches_scheduler(self):
        scheduler = (
            ROOT / "mat_mul_v3/op_kernel/arch35/block_scheduler_streamk.h"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "totalMNTileNumInDP_ = mTileNum_ * nTileNum_ - tailMNTileNum", scheduler
        )
        for cores in (1, 7, 28, 32):
            for tiles in range(1, 4 * cores + 1):
                self.assertEqual(tiles >= cores, tiles - tiles % cores > 0)


if __name__ == "__main__":
    unittest.main()
