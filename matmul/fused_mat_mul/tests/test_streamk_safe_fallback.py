#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# See LICENSE in the root of the software repository for the full text of the License.

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
HOST = ROOT / "fused_mat_mul/op_host/op_tiling/arch35/fused_mat_mul_basic_streamk_tiling.cpp"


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


PREFIX = r'''
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <string>
namespace ge { enum graphStatus { GRAPH_SUCCESS, GRAPH_FAILED }; enum DataType { DT_FLOAT, DT_FLOAT16, DT_BF16 }; }
enum class NpuArch { DAV_3510, DAV_9201 };
constexpr uint64_t BASIC_BLOCK_SIZE_256 = 256, DATA_SIZE_FP32 = 4, ATTR_OP_TYPE_IDX = 3;
struct Attrs {
    std::string op;
    template<class T> const T* GetAttrPointer(uint64_t) const { return reinterpret_cast<const T*>(op.c_str()); }
};
struct Context { Attrs attrs; const Attrs* GetAttrs() const { return &attrs; } };
bool IsAddMulOpType(const std::string& op) { return op == "add" || op == "mul"; }
bool IsFusedMatMulBmmShape(Context*) { return true; }
#define OPS_CHECK_NULL_WITH_CONTEXT(context, ptr) if (!(ptr)) return false
struct Args { uint64_t mValue, nValue, kValue; ge::DataType cType; bool hasBias = false; };
struct TailInfo { uint64_t kCnt = 1; };
struct BatchInfo { uint64_t batchC = 1; };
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
    ge::graphStatus DoOpTiling() { return parentStatus; }
    ge::graphStatus AdjustOpTiling() {
        if (args_.hasBias) runInfo_.baseN = std::min(std::max(compileInfo_.btSize, uint64_t(256)), runInfo_.baseN);
        return parentStatus;
    }
};
class FusedMatMulStreamKTiling : public MatMulV3BasicStreamKTiling {
public:
    bool useMixStreamK_ = false;
    ge::graphStatus DoOpTiling();
    ge::graphStatus AdjustOpTiling();
};
class BatchMatMulV3BasicStreamKTiling {
public:
    Context* context_;
    Args args_{};
    Info runInfo_{};
    Compile compileInfo_{};
    BatchInfo* batchInfo_{nullptr};
    bool IsCapable() { return true; }
};
class FusedMatMulBatchStreamKTiling : public BatchMatMulV3BasicStreamKTiling {
public:
    bool useMixStreamK_ = false;
    bool IsCapable();
    bool CanUseMixStreamK() const;
};
'''

SUFFIX = r'''
int main() {
    Context ctx;
    for (const auto* op : {"add", "mul"}) {
        ctx.attrs.op = op;
        for (auto type : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
            FusedMatMulStreamKTiling t;
            t.context_ = &ctx;
            t.compileInfo_ = {NpuArch::DAV_3510, 32, 253952, 256};
            t.args_ = {256, 16 * 256, 8192, type};
            t.runInfo_ = {256, 256, 32, 4096};
            assert(t.DoOpTiling() == ge::GRAPH_SUCCESS);
            // Pure SK is runnable for FP32 through the inherited path and for A16 only
            // through the Mix kernel, whose partial slots are reserved by this admission.
            assert(t.AdjustOpTiling() == ge::GRAPH_SUCCESS);
            assert(t.useMixStreamK_ == (type != ge::DT_FLOAT));

            t.args_.nValue = 17 * 256;
            assert(t.DoOpTiling() == ge::GRAPH_SUCCESS);
            assert(t.AdjustOpTiling() == ge::GRAPH_FAILED); // SK tasks exceed one wave
            t.args_.nValue = 32 * 256;
            assert(t.DoOpTiling() == ge::GRAPH_SUCCESS);
            assert(t.AdjustOpTiling() == ge::GRAPH_FAILED); // exact full DP wave
            t.compileInfo_.ubSize = 253952;
            t.args_.nValue = 33 * 256;
            assert(t.DoOpTiling() == ge::GRAPH_SUCCESS);
            assert(t.AdjustOpTiling() == (type == ge::DT_FLOAT ? ge::GRAPH_FAILED : ge::GRAPH_SUCCESS));
            assert(t.useMixStreamK_ == (type != ge::DT_FLOAT));
        }        FusedMatMulStreamKTiling t;
        t.context_ = &ctx;
        t.compileInfo_ = {NpuArch::DAV_3510, 32, 100, 256}; // insufficient Mix UB
        t.args_ = {256, 33 * 256, 8192, ge::DT_FLOAT16};
        t.runInfo_ = {256, 256, 32, 4096};
        assert(t.DoOpTiling() == ge::GRAPH_SUCCESS && !t.useMixStreamK_);
        assert(t.AdjustOpTiling() == ge::GRAPH_FAILED);
        t.compileInfo_.ubSize = 253952;
        t.compileInfo_.npuArch = NpuArch::DAV_9201;
        assert(t.DoOpTiling() == ge::GRAPH_SUCCESS && !t.useMixStreamK_);
        assert(t.AdjustOpTiling() == ge::GRAPH_FAILED);
        t.compileInfo_.npuArch = NpuArch::DAV_3510;
        t.args_.nValue = 28 * 256;
        t.runInfo_.usedCoreNum = 28; // do not compare with physical 32 cores
        assert(t.DoOpTiling() == ge::GRAPH_SUCCESS && !t.useMixStreamK_);
        assert(t.AdjustOpTiling() == ge::GRAPH_FAILED);
        t.runInfo_.usedCoreNum = 32;
        t.args_.nValue = 33 * 256 + 1; // non-aligned A16 cannot use Mix
        assert(t.DoOpTiling() == ge::GRAPH_SUCCESS && !t.useMixStreamK_);
        assert(t.AdjustOpTiling() == ge::GRAPH_FAILED);

        // 2 K slices require 64 * 256 * (2 * 4 + 6) bytes for the SK reducer.
        t.args_.nValue = 33 * 256;
        t.compileInfo_.ubSize = 229375;
        assert(t.DoOpTiling() == ge::GRAPH_SUCCESS && !t.useMixStreamK_);
        assert(t.AdjustOpTiling() == ge::GRAPH_FAILED);
        t.compileInfo_.ubSize = 229376;
        assert(t.DoOpTiling() == ge::GRAPH_SUCCESS && t.useMixStreamK_ && t.basicApi_);
        assert(t.AdjustOpTiling() == ge::GRAPH_SUCCESS);

        FusedMatMulStreamKTiling adjusted;
        adjusted.context_ = &ctx;
        adjusted.compileInfo_ = {NpuArch::DAV_3510, 32, 253952, 256};
        auto& a = adjusted;
        a.args_ = {256, 32 * 256, 8192, ge::DT_FLOAT, true};
        a.runInfo_ = {256, 512, 32, 4096}; // parent adjustment halves baseN
        assert(a.DoOpTiling() == ge::GRAPH_SUCCESS);
        assert(a.AdjustOpTiling() == ge::GRAPH_FAILED);
        assert(a.runInfo_.baseN == 256);
        int registryAttempts = 1;
        if (a.AdjustOpTiling() != ge::GRAPH_SUCCESS) ++registryAttempts;
        assert(registryAttempts == 2);
        a.runInfo_.usedCoreNum = 0;
        assert(a.AdjustOpTiling() == ge::GRAPH_FAILED);
        a.parentStatus = ge::GRAPH_FAILED;
        assert(a.DoOpTiling() == ge::GRAPH_FAILED);
        assert(a.AdjustOpTiling() == ge::GRAPH_FAILED);
    }
    FusedMatMulStreamKTiling other;
    other.context_ = &ctx;
    ctx.attrs.op = "relu";
    other.runInfo_ = {256, 256, 32, 4096};
    other.args_ = {256, 64 * 256, 8192, ge::DT_FLOAT};
    assert(other.AdjustOpTiling() == ge::GRAPH_SUCCESS);
    FusedMatMulBatchStreamKTiling batch;
    batch.context_ = &ctx;
    assert(batch.IsCapable());
    // relu and add/mul are admissible; other fused op types are not.
    for (const auto* op : {"relu", "add", "mul"}) {
        ctx.attrs.op = op;
        assert(batch.IsCapable());
    }
    for (const auto* op : {"gelu_erf", "16cast32"}) {
        ctx.attrs.op = op;
        assert(!batch.IsCapable());
    }

    // Batch Mix admission: the UT shape batch=2, M=N=256, K=4096, 2 K slices must be admitted.
    BatchInfo info2;
    info2.batchC = 2;
    FusedMatMulBatchStreamKTiling m;
    m.context_ = &ctx;
    ctx.attrs.op = "add";
    m.batchInfo_ = &info2;
    m.compileInfo_ = {NpuArch::DAV_3510, 32, 253952, 256};
    m.args_ = {256, 256, 4096, ge::DT_BF16};
    m.runInfo_ = {256, 256, 32, 2048};
    m.runInfo_.tailInfo.kCnt = 1; // one SK partial per task
    assert(m.CanUseMixStreamK());
    // Two K slices still fit: 2 tasks x 2 slices = 4 slots out of 32.
    m.runInfo_.tailInfo.kCnt = 2;
    assert(m.CanUseMixStreamK());
    // FP32 output keeps the inherited path.
    m.args_.cType = ge::DT_FLOAT;
    assert(!m.CanUseMixStreamK());
    m.args_.cType = ge::DT_BF16;
    // A tile that is not exactly 256x256 breaks the producer/reducer slot stride agreement.
    m.runInfo_.baseN = 512;
    assert(!m.CanUseMixStreamK());
    m.runInfo_.baseN = 256;
    m.runInfo_.baseN = 128;
    assert(!m.CanUseMixStreamK());
    m.runInfo_.baseN = 256;
    m.runInfo_.baseM = 128;
    assert(!m.CanUseMixStreamK());
    m.runInfo_.baseM = 256;
    // A full DP wave (zero MN remainder) leaves no SK task to reduce.
    m.args_.nValue = 32 * 256; // 32 tiles over 32 AIC
    assert(!m.CanUseMixStreamK());
    m.args_.nValue = 256;
    // Slots are tail tiles x K slices x batch: all 32 AIC slots are the ceiling.
    m.runInfo_.tailInfo.kCnt = 17;
    assert(!m.CanUseMixStreamK());
    m.runInfo_.tailInfo.kCnt = 16;
    assert(m.CanUseMixStreamK());
    m.runInfo_.tailInfo.kCnt = 2;
    info2.batchC = 32;
    assert(m.CanUseMixStreamK() == false);
    info2.batchC = 2;
    // The reducer must hold one FP32 tile per K slice plus staging in UB.
    m.compileInfo_.ubSize = 1;
    assert(!m.CanUseMixStreamK());
    m.compileInfo_.ubSize = 253952;
    // Only DAV_3510 runs the 1:2 shared-UB Mix protocol.
    m.compileInfo_.npuArch = NpuArch::DAV_9201;
    assert(!m.CanUseMixStreamK());
}
'''


class StreamKSafeFallbackTest(unittest.TestCase):
    def test_actual_host_methods(self):
        compiler = os.environ.get("STREAMK_CXX") or shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("set STREAMK_CXX to a C++ compiler")
        command = [compiler]
        if Path(compiler).stem.lower() == "zig":
            command.append("c++")
        source = HOST.read_text(encoding="utf-8")
        methods = "\n".join(method(source, name) for name in (
            "FusedMatMulStreamKTiling::DoOpTiling()",
            "FusedMatMulStreamKTiling::AdjustOpTiling()",
            "FusedMatMulBatchStreamKTiling::IsCapable()",
            "FusedMatMulBatchStreamKTiling::CanUseMixStreamK() const",
        ))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            cpp = Path(temp) / "fallback.cpp"
            exe = Path(temp) / ("fallback.exe" if os.name == "nt" else "fallback")
            cpp.write_text(PREFIX + methods + SUFFIX, encoding="utf-8")
            subprocess.run(command + ["-std=c++17", str(cpp), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)

    def test_registry_and_lifecycle_retry_before_publishing(self):
        lifecycle = (ROOT / "mat_mul_v3/op_host/op_tiling/arch35/matmul_base_tiling.h").read_text(encoding="utf-8")
        registry = (ROOT / "mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h").read_text(encoding="utf-8")
        self.assertLess(lifecycle.index("ret = DoOpTiling()"), lifecycle.index("ret = AdjustOpTiling()"))
        self.assertLess(lifecycle.index("ret = AdjustOpTiling()"), lifecycle.index("ret = PostTiling()"))
        self.assertIn("if (status == ge::GRAPH_SUCCESS)", registry)
        self.assertIn('"Ignore general op tiling priority=%d"', registry)

    def test_dp_prefix_matches_scheduler(self):
        scheduler = (ROOT / "mat_mul_v3/op_kernel/arch35/block_scheduler_streamk.h").read_text(encoding="utf-8")
        self.assertIn("totalMNTileNumInDP_ = mTileNum_ * nTileNum_ - tailMNTileNum", scheduler)
        for cores in (1, 7, 28, 32):
            for tiles in range(1, 4 * cores + 1):
                self.assertEqual(tiles >= cores, tiles - tiles % cores > 0)


if __name__ == "__main__":
    unittest.main()
