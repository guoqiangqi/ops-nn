#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software under CANN Open Software License Agreement Version 2.0.
# See LICENSE in the root of this repository. This software is provided AS IS,
# without warranties, including merchantability or fitness for a particular purpose.
"""Compile the production DMA helpers with a CPU transport mock, without CANN.

This validates byte/UB layouts and view ownership, not NPU cache or event timing.
Run: python3 index/index_put_v2/tests/ut/op_kernel/test_int16_workspace_dma.py
"""

import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]

PREAMBLE = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <vector>
#define __simt_callee__
#define __simt_vf__
#define __aicore__
#define __gm__
#define __ubuf__
#define LAUNCH_BOUND(x)
using GM_ADDR = uint8_t*;
struct dim3 { unsigned x; };
static dim3 threadIdx{0}, blockDim{1};
template <auto Func, typename... Args> void asc_vf_call(dim3 threads, Args... args)
{
    blockDim = threads;
    for (threadIdx.x = 0; threadIdx.x < threads.x; ++threadIdx.x) Func(args...);
}
inline void asc_atomic_add(uint32_t* dst, uint32_t value) { *dst += value; }
namespace AscendC {
enum class TPosition { VECIN, VECOUT };
enum class HardEvent { MTE2_V, V_MTE3, MTE3_S };
using event_t = unsigned;
static unsigned eventSets[3] = {}, eventWaits[3] = {};
template <HardEvent E> void SetFlag(event_t) { ++eventSets[static_cast<unsigned>(E)]; }
template <HardEvent E> void WaitFlag(event_t)
{
    const auto i = static_cast<unsigned>(E);
    assert(eventSets[i] > eventWaits[i]); ++eventWaits[i];
}
template <typename T> struct LocalTensor {
    T* data;
    size_t bytes;
    void* GetPhyAddr() const { return data; }
};
template <typename T> struct GlobalTensor {
    T* data = nullptr;
    void SetGlobalBuffer(T* p) { data = p; }
};
template <TPosition Pos> struct TBuf {
    std::unique_ptr<void, decltype(&std::free)> data{nullptr, &std::free};
    size_t bytes = 0;
    template <typename T> LocalTensor<T> Get() { return {static_cast<T*>(data.get()), bytes}; }
};
struct TPipe {
    template <TPosition Pos> void InitBuffer(TBuf<Pos>& buf, size_t bytes)
    {
        buf.bytes = bytes; buf.data.reset(std::aligned_alloc(32, (bytes + 31) / 32 * 32));
        assert(buf.data); std::memset(buf.data.get(), 0xcc, bytes);
    }
    event_t FetchEventID(HardEvent e) { return static_cast<event_t>(e); }
};
struct DataCopyExtParams { uint16_t blockCount; uint32_t blockLen; int64_t srcStride, dstStride; uint32_t rsv; };
template <typename T> struct DataCopyPadExtParams { bool isPad; uint8_t left, right; T value; };
template <typename T> void DataCopyPad(LocalTensor<T> dst, GlobalTensor<T> src,
                                     DataCopyExtParams p, DataCopyPadExtParams<T>)
{
    const size_t ubPitch = (p.blockLen + 31) / 32 * 32 + p.dstStride * 32;
    for (size_t j = 0; j < p.blockCount; ++j) {
        assert(j * ubPitch + p.blockLen <= dst.bytes);
        std::memcpy(reinterpret_cast<uint8_t*>(dst.data) + j * ubPitch,
                    reinterpret_cast<uint8_t*>(src.data) + j * (p.blockLen + p.srcStride), p.blockLen);
    }
}
template <typename T> void DataCopyPad(GlobalTensor<T> dst, LocalTensor<T> src, DataCopyExtParams p)
{
    const size_t ubPitch = (p.blockLen + 31) / 32 * 32 + p.srcStride * 32;
    for (size_t j = 0; j < p.blockCount; ++j) {
        assert(j * ubPitch + p.blockLen <= src.bytes);
        std::memcpy(reinterpret_cast<uint8_t*>(dst.data) + j * (p.blockLen + p.dstStride),
                    reinterpret_cast<uint8_t*>(src.data) + j * ubPitch, p.blockLen);
    }
}
} // namespace AscendC
namespace Index {
using namespace AscendC;
"""
WRAPPER = r"""
// Test the actual contiguous member implementation, with only its unrelated kernel fields omitted.
template <typename T, typename F, typename P, typename T2> class KernelIndex {
public:
    uint64_t inputLength_;
    uint32_t blockId_, blockNums_;
    TPipe pipe;
    Int16WorkspaceDma int16WorkspaceDma_;
    KernelIndex(uint64_t n, uint32_t id, uint32_t blocks) : inputLength_(n), blockId_(id), blockNums_(blocks)
    { int16WorkspaceDma_.Init(pipe); }
    template <bool INIT_WORKSPACE> void ProcessInt16WorkspaceDma(GM_ADDR self, GM_ADDR ws);
};
"""
CASES = r"""
} // namespace Index
using namespace Index;
static std::mt19937 rng(11281);
static unsigned cases = 0;
static void Verify(std::vector<int64_t> shape, std::vector<int64_t> strides, unsigned cores, bool contiguous)
{
    uint64_t size = 1, span = 1;
    for (size_t d = 0; d < shape.size(); ++d) {
        size *= shape[d]; span += (shape[d] - 1) * strides[d];
    }
    std::set<uint64_t> valid;
    for (uint64_t q = 0; q < size; ++q) {
        uint64_t rem = q, offset = 0;
        for (size_t d = shape.size(); d-- > 0;) {
            offset += (rem % shape[d]) * strides[d]; rem /= shape[d];
        }
        assert(valid.insert(offset).second);
    }
    std::vector<uint16_t> storage(span + 2), golden;
    for (auto& x : storage) x = static_cast<uint16_t>(rng());
    golden = storage;
    std::vector<uint32_t> ws(span + 2, 0xa5a5a5a5);
    // An offset view: the first int16 is 2B aligned, but not 4B aligned.
    GM_ADDR self = reinterpret_cast<GM_ADDR>(storage.data() + 1);
    GM_ADDR workspace = reinterpret_cast<GM_ADDR>(ws.data() + 1);
    Int16WorkspaceView view;
    view.Init(shape.data(), strides.data(), shape.size(), size);
    std::set<uint64_t> visited;
    std::vector<std::unique_ptr<KernelIndex<int16_t, IndexPutAddInt16ViaUint32, int64_t, uint64_t>>> ops;
    std::vector<std::unique_ptr<Int16WorkspaceDma>> copies;
    TPipe pipe;
    for (unsigned c = 0; c < cores; ++c) {
        if (contiguous) {
            ops.emplace_back(new KernelIndex<int16_t, IndexPutAddInt16ViaUint32, int64_t, uint64_t>(size, c, cores));
            ops.back()->ProcessInt16WorkspaceDma<true>(self, workspace);
        } else {
            copies.emplace_back(new Int16WorkspaceDma); copies.back()->Init(pipe);
            for (uint64_t t = c; t < view.TileCount(); t += cores) {
                uint64_t p; uint32_t n; view.Tile(t, p, n);
                for (unsigned j = 0; j < n; ++j) assert(visited.insert(p + j * view.Stride()).second);
                copies.back()->Copy<true>(self, workspace, p, n, view.Stride());
            }
        }
    }
    if (!contiguous) assert(visited == valid);
    for (auto p : valid) assert(ws[p + 1] == golden[p + 1]);
    // Phase B uses the production functor. The independent golden keeps exact signed sums.
    std::vector<int16_t> values(2000);
    std::vector<uint64_t> targets(valid.begin(), valid.end());
    std::vector<int64_t> sums(span, 0);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<int16_t>(rng());
        auto p = targets[rng() % targets.size()];
        IndexPutAddInt16ViaUint32{}(reinterpret_cast<int16_t*>(workspace), values.data(), i, p);
        sums[p] += values[i];
    }
    // Force uint32 wrap for every case at one repeated destination.
    int16_t minusOne = -1;
    for (unsigned k = 0; k < 65538; ++k)
        IndexPutAddInt16ViaUint32{}(reinterpret_cast<int16_t*>(workspace), &minusOne, 0, targets[0]);
    sums[targets[0]] -= 65538;
    for (auto p : valid) golden[p + 1] = static_cast<uint16_t>(static_cast<int64_t>(golden[p + 1]) + sums[p]);
    for (unsigned c = 0; c < cores; ++c) {
        if (contiguous) ops[c]->ProcessInt16WorkspaceDma<false>(self, workspace);
        else for (uint64_t t = c; t < view.TileCount(); t += cores) {
            uint64_t p; uint32_t n; view.Tile(t, p, n);
            copies[c]->Copy<false>(self, workspace, p, n, view.Stride());
        }
    }
    assert(storage == golden); // includes all view holes and both allocation guards
    for (uint64_t p = 0; p < span; ++p) if (!valid.count(p)) assert(ws[p + 1] == 0xa5a5a5a5);
    assert(ws.front() == 0xa5a5a5a5 && ws.back() == 0xa5a5a5a5);
    ++cases;
}
int main()
{
    for (unsigned cores : {1, 2, 7, 56}) {
        for (int64_t n : {1, 17, 127, 128, 129, 4095, 4096, 4097, 8193}) Verify({n}, {1}, cores, true);
        for (int64_t n : {1, 255, 256, 257}) Verify({2, n}, {2 * n + 5, 2}, cores, false);
        Verify({4, 3}, {1, 7}, cores, false);
        Verify({2, 3, 4}, {41, 11, 2}, cores, false);
        Verify({2, 2, 2, 3}, {61, 29, 13, 3}, cores, false);
        Verify({3, 4, 5}, {1, 3, 12}, cores, false); // physically dense transpose, axes must merge
        Verify({1, 1}, {100000, 0}, cores, false);
    }
    int64_t shape[1] = {2}, stride[1] = {(int64_t(1) << 40) + 7};
    Int16WorkspaceView huge; huge.Init(shape, stride, 1, 2);
    assert(huge.TileCount() == 2 && Int16WorkspaceDma::TileElements(stride[0]) == 1);
    uint64_t p; uint32_t n; huge.Tile(1, p, n); assert(p == uint64_t(stride[0]) && n == 1);
    for (unsigned i = 0; i < 3; ++i) assert(eventSets[i] == eventWaits[i] && eventSets[i] > 0);
    std::cout << "PASS: " << cases
              << " actual-helper cases, offset views/holes/tails/u32 wrap, 64-bit stride, paired events\n";
}
"""


HOST_MOCK = r"""
namespace ge { enum graphStatus { GRAPH_SUCCESS, GRAPH_FAILED }; enum DataType { DT_INT16, DT_FLOAT }; }
namespace gert {
struct Shape {
    std::vector<int64_t> dims;
    Shape(std::initializer_list<int64_t> values) : dims(values) {}
    size_t GetDimNum() const { return dims.size(); }
    int64_t GetDim(size_t i) const { return dims[i]; }
    int64_t operator[](size_t i) const { return dims[i]; }
};
using Stride = Shape;
}
namespace Ops { namespace Base {
template <typename T> T CeilAlign(T n, T k) { return (n / k + (n % k != 0)) * k; }
} }
#define OP_CHECK_IF(condition, log, action) do { if (condition) { action; } } while (false)
#define OP_CHECK_NULL_WITH_CONTEXT(ctx, p) do { if (!(p)) return ge::GRAPH_FAILED; } while (false)
namespace optiling {
using namespace Index;
constexpr uint64_t GM_ALIGN_BYTES = 128;
struct InputDesc { ge::DataType dtype = ge::DT_INT16; ge::DataType GetDataType() const { return dtype; } };
struct Context {
    size_t ws = 0;
    InputDesc input;
    size_t* GetWorkspaceSizes(int) { return &ws; }
    InputDesc* GetInputDesc(int) { return &input; }
};
struct IndexSimtTiling {
    Context* context_;
    bool isIndexPut_ = true, accumulateMode_ = true;
    uint64_t inputLength_ = 17, outputLength_ = 1;
    static constexpr size_t ASCENDC_TOOLS_WORKSPACE = 16 * 1024 * 1024;
    static constexpr uint64_t DTYPE_SIZE_B32 = 4;
    ge::graphStatus GetWorkspaceSize();
};
struct IndexNonContinuousTiling {
    Context* context_;
    bool isIndexPut_ = true;
    uint32_t isAccumulate = 1;
    ge::DataType xDtype_ = ge::DT_INT16;
    uint64_t inputLength_ = 6, outputLength_ = 1, workspaceInputLength_ = 13;
    static constexpr size_t ASCENDC_TOOLS_WORKSPACE = 16 * 1024 * 1024;
    static constexpr uint64_t DTYPE_SIZE_B32 = 4;
    ge::graphStatus GetWorkspaceSize();
    ge::graphStatus CalcWorkspaceLength(const gert::Shape&, const gert::Stride&, uint64_t&);
    bool IsOffsetOverlength(const gert::Shape&, const gert::Stride&) const;
};
"""

HOST_TESTS = r"""
} // namespace optiling
static void VerifyHostTiling()
{
    using namespace optiling;
    Context ctx;
    IndexSimtTiling simt{&ctx};
    assert(simt.GetWorkspaceSize() == ge::GRAPH_SUCCESS && ctx.ws == 128);
    simt.inputLength_ = 8192;
    assert(simt.GetWorkspaceSize() == ge::GRAPH_SUCCESS && ctx.ws == 32768);
    simt.outputLength_ = 0;
    assert(simt.GetWorkspaceSize() == ge::GRAPH_SUCCESS && ctx.ws == 0);
    simt.outputLength_ = 1; simt.inputLength_ = 0;
    assert(simt.GetWorkspaceSize() == ge::GRAPH_SUCCESS && ctx.ws == 0);
    simt.inputLength_ = UINT64_MAX;
    assert(simt.GetWorkspaceSize() == ge::GRAPH_FAILED);
    simt.accumulateMode_ = false;
    assert(simt.GetWorkspaceSize() == ge::GRAPH_SUCCESS && ctx.ws == 16 * 1024 * 1024);
    IndexNonContinuousTiling noncon{&ctx};
    uint64_t span;
    assert(noncon.CalcWorkspaceLength({2, 3}, {8, 2}, span) == ge::GRAPH_SUCCESS && span == 13);
    noncon.workspaceInputLength_ = span;
    assert(noncon.GetWorkspaceSize() == ge::GRAPH_SUCCESS && ctx.ws == 128);
    noncon.workspaceInputLength_ = UINT64_MAX;
    assert(noncon.GetWorkspaceSize() == ge::GRAPH_FAILED);
    noncon.outputLength_ = 0;
    assert(noncon.GetWorkspaceSize() == ge::GRAPH_SUCCESS && ctx.ws == 0);
    assert(noncon.CalcWorkspaceLength({}, {}, span) == ge::GRAPH_SUCCESS && span == 1);
    assert(noncon.CalcWorkspaceLength({4, 0}, {INT64_MAX, 1}, span) == ge::GRAPH_SUCCESS && span == 0);
    assert(noncon.CalcWorkspaceLength({4}, {INT64_MAX}, span) == ge::GRAPH_FAILED);
    assert(noncon.CalcWorkspaceLength({2}, {-1}, span) == ge::GRAPH_FAILED);
    assert(!noncon.IsOffsetOverlength({2}, {UINT32_MAX}));
    assert(noncon.IsOffsetOverlength({2}, {int64_t(UINT32_MAX) + 1}));
    assert(noncon.IsOffsetOverlength({2, 2}, {UINT32_MAX, 1}));
    assert(noncon.IsOffsetOverlength({INT64_MAX}, {INT64_MAX}));
    std::cout << "PASS: production host workspace/span/physical-offset helpers, empty and overflow boundaries\n";
}
"""


def main():
    index = (REPO / "index/index/op_kernel/arch35/index.h").read_text()
    noncon = (REPO / "index/index/op_kernel/arch35/index_no_continuous.h").read_text()
    tiling = (REPO / "index/index/op_kernel/arch35/index_tiling_data.h").read_text()
    constants = tiling.split("namespace Index {", 1)[1].split("struct IndexSimtTilingData", 1)[0]
    helper = index[
        index.index("constexpr uint32_t INT16_WORKSPACE_THREAD_NUM") : index.index("/*\noccasion 1:")
    ]
    kernel_template = "template <typename T, typename F, typename P, typename T2>\n"
    view = noncon[
        noncon.index("class Int16WorkspaceView") : noncon.index(kernel_template + "class KernelIndexNoContiguous")
    ]
    marker = (
        kernel_template
        + "template <bool INIT_WORKSPACE>\n"
        + "__aicore__ inline void KernelIndex<T, F, P, T2>::ProcessInt16WorkspaceDma"
    )
    method = index[
        index.index(marker) : index.index(
            kernel_template + "__aicore__ inline void KernelIndex<T, F, P, T2>::Process()"
        )
    ]
    host_functions = ""
    host_dir = REPO / "index/index/op_host/arch35"
    for filename, markers in [
        ("index_tiling_arch35.cpp", ["ge::graphStatus IndexSimtTiling::GetWorkspaceSize()"]),
        ("index_tiling_no_continuous.cpp", [
            "ge::graphStatus IndexNonContinuousTiling::GetWorkspaceSize()",
            "ge::graphStatus IndexNonContinuousTiling::CalcWorkspaceLength",
            "bool IndexNonContinuousTiling::IsOffsetOverlength",
        ]),
    ]:
        text = (host_dir / filename).read_text()
        for marker in markers:
            start = text.index(marker)
            host_functions += text[start : text.index("\n}\n", start) + 3]
    cases = CASES.replace("int main()\n{", "int main()\n{\n    VerifyHostTiling();")
    source = (
        PREAMBLE + constants + helper + "constexpr uint32_t NOCON_DIM_NUMS_FOUR = 4;\n"
        + view + WRAPPER + method + "} // namespace Index\n"
        + HOST_MOCK + host_functions + HOST_TESTS + "namespace Index {\n" + cases
    )
    with tempfile.TemporaryDirectory(prefix="indexput-int16-") as tmp:
        work = Path(tmp)
        (work / "test.cpp").write_text(source)
        (work / "Makefile").write_text(
            "test: test.cpp\n"
            "\t$(CXX) -std=c++17 -O1 -g -Wall -Wextra -Werror "
            "-fsanitize=address,undefined -fno-omit-frame-pointer $< -o $@\n"
        )
        subprocess.run(["make", "-j4", "test"], cwd=work, check=True)
        subprocess.run([str(work / "test")], cwd=work, check=True)


if __name__ == "__main__":
    main()
