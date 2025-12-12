/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <algorithm>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cstring>
#include <set>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"
#include "../../../op_kernel/log_softmax_grad_tiling_data.h"
#include "../../../op_kernel/log_softmax_grad.cpp"

// The kernel is a templated __global__ and is only ever instantiated explicitly
// (here, via the template-dispatch Lambda below). The build also compiles the
// kernel cpp as kernelFile, but ASCENDC_TPL_SEL only emits Tiling metadata
// (no concrete instantiation), so the single concrete instance comes from this TU.
// This mirrors experimental/activation/gelu_grad_v2 (a CPU-emu kernel UT that
// includes the kernel cpp and calls ::gelu_grad_v2<...> directly).

using namespace std;
using namespace AscendC;

// LogSoftmaxGrad template modes (must match op_kernel/log_softmax_grad_tiling_key.h).
constexpr uint32_t kNoNeedReduce = 0;
constexpr uint32_t kReduceTail = 1;
constexpr uint32_t kReduceMid = 2;

// ---------------------------------------------------------------------------
// Faithful, self-contained port of the host tiling (op_host/log_softmax_grad_tiling.cpp)
// used by the kernel UT. We do NOT call the real host tiling function (which would pull
// in the registry / pkg_inc machinery); instead we reproduce the exact arithmetic with
// fixed platform constants (ubSize / coreNum). In single-core CPU-emulation
// (block_dim = 1) only the tiling *structure* matters: as long as the tiled loops
// cover every element exactly once and the buffers fit the emulated UB, the kernel
// produces the correct result. The golden (gen_data.py) reduces over the kernel's
// mergedDim1 exactly the way the kernel does, so the comparison is always consistent.
// ---------------------------------------------------------------------------
namespace {
constexpr uint64_t K_BLOCK_SIZE = 32;                          // Byte
constexpr uint64_t K_FP32_ELEMS_PER_BLOCK = K_BLOCK_SIZE / sizeof(float);  // 8
constexpr uint32_t K_MAX_REPEAT_TIME = 255;
constexpr uint64_t K_TRANS_MIN_SIZE = 16 * K_FP32_ELEMS_PER_BLOCK;  // 128
constexpr uint64_t K_BUF_NUM = 2;
constexpr uint64_t K_NO_REDUCE_BUF_NUM = 3 * K_BUF_NUM;       // 6
constexpr uint64_t K_REDUCE_BUF_NUM = 3 * K_BUF_NUM + 1;       // 7
constexpr uint64_t K_REDUCE_MID_NODB_BUF_NUM = 3;
constexpr uint64_t K_REDUCE_TAIL_NODB_BUF_NUM = 4;
constexpr uint64_t K_BPE_4 = 4;
constexpr uint64_t K_UB_SIZE = 64 * 1024;  // 64KB, conservative vs the emulated UB
constexpr uint64_t K_CORE_NUM = 1;          // single-core CPU-emulation

uint64_t CeilDiv(uint64_t a, uint64_t b) { return (a + b - 1) / b; }
uint64_t CeilAlign(uint64_t a, uint64_t b) { return CeilDiv(a, b) * b; }
uint64_t FloorAlign(uint64_t a, uint64_t b) { return (a / b) * b; }

uint64_t GetSingleBufElems(uint64_t bufNum) {
    uint64_t bufElems = FloorAlign(K_UB_SIZE / bufNum, K_BLOCK_SIZE) / K_BPE_4;
    return bufElems;
}

// Host "merge dims": dims before the reduce axis -> mergedDim0, the (contiguous)
// reduce axes -> mergedDim1, dims after -> mergedDim2.
void MergeDims(const std::vector<int64_t>& shape, const std::vector<int64_t>& axis,
                uint64_t& m0, uint64_t& m1, uint64_t& m2) {
    int64_t dimNum = static_cast<int64_t>(shape.size());
    std::set<int64_t> axes;
    for (int64_t a : axis) {
        int64_t v = a >= 0 ? a : dimNum + a;
        axes.insert(v);
    }
    int64_t axisStart = *axes.begin();
    int64_t axisEnd = *axes.rbegin() + 1;
    m0 = m1 = m2 = 1;
    for (int64_t i = 0; i < axisStart; ++i) {
        m0 *= static_cast<uint64_t>(shape[i]);
    }
    for (int64_t i = axisStart; i < axisEnd; ++i) {
        m1 *= static_cast<uint64_t>(shape[i]);
    }
    for (int64_t i = axisEnd; i < dimNum; ++i) {
        m2 *= static_cast<uint64_t>(shape[i]);
    }
}

// Fill LogSoftmaxGradTilingData + tiling key by reproducing the host tiling math
// (op_host/log_softmax_grad_tiling.cpp) with fixed platform constants. The golden
// is computed independently by gen_data.py over the *original* shape/axis, so we do
// NOT need the merged dims here -- only the tiling struct that drives the kernel's
// loop structure and the tiling key that selects the template instantiation.
void ComputeTiling(const std::vector<int64_t>& shape, const std::vector<int64_t>& axis,
                   LogSoftmaxGradTilingData& td, uint64_t& tilingKey) {
    uint64_t m0 = 0, m1 = 0, m2 = 0;
    MergeDims(shape, axis, m0, m1, m2);

    uint32_t schMode = 0;
    bool isSmall = false;
    bool isContiguous = false;

    if (m1 == 1) {
        schMode = kNoNeedReduce;
        td.singleBufElems = GetSingleBufElems(K_NO_REDUCE_BUF_NUM);
        td.mergedDim0 = m0;
        td.mergedDim1 = m1;
        td.mergedDim2 = m2;
        td.totalElems = m0 * m2;
        td.dim0Tile = 0;
        td.dim0LoopTime = 0;
        td.dim0Remained = 0;
        td.dim1Tile = 0;
        td.dim1LoopTime = 0;
        td.dim1Remained = 0;
        td.dim2Tile = 0;
        td.dim2LoopTime = 0;
        td.dim2Remained = 0;
    } else if (m2 == 1) {
        schMode = kReduceTail;
        // REDUCE_TAIL remap: reduce axis -> mergedDim2, pre-reduce -> mergedDim1, drop -> 1.
        uint64_t rM1 = m1;  // reduce axis length
        uint64_t rM0 = m0;  // pre-reduce length
        td.mergedDim0 = 1;
        td.mergedDim1 = rM0;
        td.mergedDim2 = rM1;
        uint64_t elemsPerBlock = K_FP32_ELEMS_PER_BLOCK;
        td.singleBufElems = GetSingleBufElems(K_REDUCE_TAIL_NODB_BUF_NUM);
        uint64_t m2Align = CeilAlign(rM1, elemsPerBlock);
        if (m2Align <= td.singleBufElems) {
            isSmall = true;
            td.dim2Tile = rM1;
            td.dim2LoopTime = 1;
            td.dim2Remained = 0;
            td.dim1Tile = CeilDiv(rM0, K_CORE_NUM);
            uint64_t dim1Max = td.singleBufElems / rM1;
            if (rM1 % K_FP32_ELEMS_PER_BLOCK == 0) {
                isContiguous = true;
                td.dim1Tile = std::min(td.dim1Tile, dim1Max);
            } else {
                if (dim1Max >= K_TRANS_MIN_SIZE && rM1 <= K_MAX_REPEAT_TIME) {
                    isContiguous = true;
                    td.dim1Tile = std::min(td.dim1Tile, FloorAlign(dim1Max, K_TRANS_MIN_SIZE));
                } else {
                    td.dim1Tile = std::min(td.dim1Tile, td.singleBufElems / m2Align);
                }
            }
            td.dim1Tile = std::min(td.dim1Tile, rM0);
            td.dim1LoopTime = rM0 / td.dim1Tile;
            td.dim1Remained = rM0 - td.dim1LoopTime * td.dim1Tile;
        } else {
            isContiguous = true;
            td.singleBufElems = GetSingleBufElems(K_REDUCE_BUF_NUM);
            td.dim2Tile = td.singleBufElems;
            td.dim2LoopTime = rM1 / td.dim2Tile;
            td.dim2Remained = rM1 - td.dim2LoopTime * td.dim2Tile;
            td.dim1Tile = 1;
            td.dim1LoopTime = rM0;
            td.dim1Remained = 0;
        }
        td.dim0Tile = 0;
        td.dim0LoopTime = 0;
        td.dim0Remained = 0;
        td.totalElems = 0;
    } else {
        schMode = kReduceMid;
        td.mergedDim0 = m0;
        td.mergedDim1 = m1;
        td.mergedDim2 = m2;
        uint64_t elemsPerBlock = K_FP32_ELEMS_PER_BLOCK;
        uint64_t m2Align = CeilAlign(m2, elemsPerBlock);
        td.singleBufElems = GetSingleBufElems(K_REDUCE_MID_NODB_BUF_NUM);
        td.dim2Tile = td.singleBufElems / m1;
        if (td.dim2Tile >= elemsPerBlock) {
            isSmall = true;
            td.dim1Tile = m1;
            td.dim1LoopTime = 1;
            td.dim1Remained = 0;
            td.dim2Tile = FloorAlign(td.dim2Tile, elemsPerBlock);
            uint64_t dim2SliceCount = CeilDiv(K_CORE_NUM, m0);
            uint64_t dim2TempTile = CeilAlign(CeilDiv(m2Align, dim2SliceCount), elemsPerBlock);
            td.dim2Tile = std::min(td.dim2Tile, dim2TempTile);
            td.dim2Tile = std::min(td.dim2Tile, m2);
            td.dim2LoopTime = m2 / td.dim2Tile;
            td.dim2Remained = m2 - td.dim2LoopTime * td.dim2Tile;
        } else {
            td.singleBufElems = GetSingleBufElems(K_REDUCE_BUF_NUM);
            td.dim2Tile = std::min(elemsPerBlock, m2);
            td.dim2LoopTime = m2 / td.dim2Tile;
            td.dim2Remained = m2 - td.dim2LoopTime * td.dim2Tile;
            td.dim1Tile = td.singleBufElems / elemsPerBlock;
            td.dim1Tile = std::min(td.dim1Tile, m1);
            td.dim1LoopTime = m1 / td.dim1Tile;
            td.dim1Remained = m1 - td.dim1LoopTime * td.dim1Tile;
        }
        if (td.dim2Tile == m2 && m2 % K_FP32_ELEMS_PER_BLOCK == 0) {
            isContiguous = true;
        }
        uint64_t needCoreNum = m0 * (td.dim2LoopTime + (td.dim2Remained ? 1u : 0u));
        if (td.dim1Tile == m1 && td.dim2Tile == m2 && (m1 * m2Align) < td.singleBufElems) {
            td.dim0Tile = std::min(CeilDiv(m0, K_CORE_NUM), td.singleBufElems / (m1 * m2Align));
            td.dim0Tile = std::min(td.dim0Tile, m0);
            td.dim0LoopTime = m0 / td.dim0Tile;
            td.dim0Remained = m0 - td.dim0LoopTime * td.dim0Tile;
            needCoreNum = td.dim0LoopTime + (td.dim0Remained ? 1u : 0u);
        } else {
            td.dim0Tile = 0;
            td.dim0LoopTime = 0;
            td.dim0Remained = 0;
        }
        td.totalElems = 0;
    }

    tilingKey = (static_cast<uint64_t>(schMode) & 0xFF) | (isSmall ? 1u : 0u) << 8 |
                (isContiguous ? 1u : 0u) << 9;
}
}  // namespace

// File-scope selections consumed by the non-capturing dispatch entry below.
// ICPU_RUN_KF only accepts a NON-capturing callable, so we cannot capture the
// tiling key's decoded flags inside a Lambda; instead we stash them here and the
// free function DispatchKernelFunc reads them.
namespace {
uint32_t gSchMode = 0;
bool gIsSmall = false;
bool gIsContiguous = false;
}  // namespace

// Dispatch to the matching template instantiation by decoding the tiling key
// (schMode / isSmall / isContiguous) -- the same selection ASCENDC_TPL_SEL would
// make at runtime. ICPU_RUN_KF accepts a NON-capturing callable, so we keep the
// decoded flags in file-scope globals and wrap the dispatch in a non-capturing
// lambda inside RunCase (mirroring experimental/activation/gelu_grad_v2, the
// reference template-kernel UT which uses a lambda + explicit instantiation).


class LogSoftmaxGradKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "LogSoftmaxGradKernelTest SetUp\n" << endl; }
    static void TearDownTestCase()
    {
        cout << "LogSoftmaxGradKernelTest TearDown" << endl;
        kernel_ut::CleanGeneratedBinFiles("./log_softmax_grad_data");
    }

    void RunCase(const std::vector<int64_t>& shape, const std::vector<int64_t>& axis)
    {
        // 1) Build the tiling data + key with the self-contained port above. The golden is
        //    generated by gen_data.py from the *original* shape/axis, so the data layout and
        //    the reduction axis always match what the kernel sees in GM (the tiling only drives
        //    the kernel's loop structure, not the math).
        LogSoftmaxGradTilingData td;
        uint64_t tilingKey = 0;
        ComputeTiling(shape, axis, td, tilingKey);

        uint64_t total = 1;
        for (int64_t s : shape) {
            total *= static_cast<uint64_t>(s);
        }
        ASSERT_TRUE(total > 0u);

        // 2) Prepare test data via the public kernel_ut framework (mirrors glu/flat_quant).
        kernel_ut::SetupTestEnvironment(
            "experimental/activation/log_softmax_grad/tests/ut/op_kernel/log_softmax_grad_data",
            "log_softmax_grad_data");
        std::string shapeStr;
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i) shapeStr += ",";
            shapeStr += std::to_string(shape[i]);
        }
        std::string axisStr;
        for (size_t i = 0; i < axis.size(); ++i) {
            if (i) axisStr += ",";
            axisStr += std::to_string(axis[i]);
        }
        std::vector<std::string> genArgs = {shapeStr, axisStr, "float32"};
        ASSERT_TRUE(kernel_ut::RunGenData("./log_softmax_grad_data", genArgs));

        // Pad GM buffers to a block multiple so the kernel's block-aligned GM<->UB DataCopy
        // never reads/writes past the allocation for small trailing chunks.
        constexpr uint64_t kBlockElems = K_FP32_ELEMS_PER_BLOCK;
        uint64_t allocElems = ((total + kBlockElems - 1) / kBlockElems + 1) * kBlockElems;
        size_t byteSize = allocElems * sizeof(float);

        uint8_t* dy = (uint8_t*)AscendC::GmAlloc(byteSize);   // input grad (dy)
        uint8_t* x = (uint8_t*)AscendC::GmAlloc(byteSize);    // forward log_softmax output (x)
        uint8_t* z = (uint8_t*)AscendC::GmAlloc(byteSize);    // output grad (z)
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(LogSoftmaxGradTilingData));

        size_t inputByteSize = total * sizeof(float);
        std::string path = kernel_ut::GetTestWorkDir();
        ASSERT_TRUE(ReadFile(path + "/log_softmax_grad_data/input_dy.bin", inputByteSize, dy, inputByteSize));
        ASSERT_TRUE(ReadFile(path + "/log_softmax_grad_data/input_x.bin", inputByteSize, x, inputByteSize));
        std::memcpy(tiling, &td, sizeof(LogSoftmaxGradTilingData));

        // 3) Run the kernel. We dispatch to the matching template instantiation by
        //    decoding the tiling key (schMode / isSmall / isContiguous) -- the same
        //    selection ASCENDC_TPL_SEL would make at runtime. ICPU_RUN_KF accepts a
        //    NON-capturing callable, so the decoded flags live in file-scope globals
        //    and the dispatch is wrapped in a non-capturing lambda (mirroring
        //    experimental/activation/gelu_grad_v2, the reference template-kernel UT).
        gSchMode = static_cast<uint32_t>(tilingKey & 0xFF);
        gIsSmall = (tilingKey >> 8) & 0x1;
        gIsContiguous = (tilingKey >> 9) & 0x1;

        auto LogSoftmaxGradKernel = [](GM_ADDR dy_, GM_ADDR x_, GM_ADDR z_, GM_ADDR workspace_,
                                        GM_ADDR tiling_) {
            if (gSchMode == kNoNeedReduce) {
                // no reduce axis: pure element-wise, packed data -> contiguous copy path.
                ::log_softmax_grad<kNoNeedReduce, false, true>(dy_, x_, z_, workspace_, tiling_);
            } else if (gSchMode == kReduceTail) {
                if (gIsSmall) {
                    if (gIsContiguous) {
                        ::log_softmax_grad<kReduceTail, true, true>(dy_, x_, z_, workspace_, tiling_);
                    } else {
                        ::log_softmax_grad<kReduceTail, true, false>(dy_, x_, z_, workspace_, tiling_);
                    }
                } else {
                    if (gIsContiguous) {
                        ::log_softmax_grad<kReduceTail, false, true>(dy_, x_, z_, workspace_, tiling_);
                    } else {
                        ::log_softmax_grad<kReduceTail, false, false>(dy_, x_, z_, workspace_, tiling_);
                    }
                }
            } else {  // kReduceMid
                if (gIsSmall) {
                    if (gIsContiguous) {
                        ::log_softmax_grad<kReduceMid, true, true>(dy_, x_, z_, workspace_, tiling_);
                    } else {
                        ::log_softmax_grad<kReduceMid, true, false>(dy_, x_, z_, workspace_, tiling_);
                    }
                } else {
                    if (gIsContiguous) {
                        ::log_softmax_grad<kReduceMid, false, true>(dy_, x_, z_, workspace_, tiling_);
                    } else {
                        ::log_softmax_grad<kReduceMid, false, false>(dy_, x_, z_, workspace_, tiling_);
                    }
                }
            }
        };

        // Single-core CPU-emulation: ICPU_RUN_KF forks one process per block and the
        // emulated GM buffers are not shared across the forked processes, so multi-core
        // reductions would corrupt results. block_dim = 1 lets the single core process
        // the whole tiling range (standard pattern for these CPU-emu kernel UTs).
        uint32_t blockDim = 1;
        ICPU_SET_TILING_KEY(static_cast<uint32_t>(tilingKey));
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(LogSoftmaxGradKernel, blockDim, dy, x, z, workspace, tiling);

        // 4) Write the kernel output and compare against the golden via the public framework.
        ASSERT_TRUE(WriteFile(path + "/log_softmax_grad_data/output.bin", z, inputByteSize));
        EXPECT_TRUE(kernel_ut::RunCompareData("./log_softmax_grad_data", {"float32"}));

        AscendC::GmFree(dy);
        AscendC::GmFree(x);
        AscendC::GmFree(z);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
    }
};

// NO_NEED_REDUCE: reduce axis has size 1 (reduction is an identity).
TEST_F(LogSoftmaxGradKernelTest, test_case_no_need_reduce_3d)
{
    RunCase({3, 1, 7}, {-2});
}

TEST_F(LogSoftmaxGradKernelTest, test_case_no_need_reduce_2d)
{
    RunCase({5, 1}, {1});
}

TEST_F(LogSoftmaxGradKernelTest, test_case_no_need_reduce_4d)
{
    RunCase({2, 1, 1, 8}, {-3});
}

// REDUCE_TAIL: reduce axis is the last dimension.
TEST_F(LogSoftmaxGradKernelTest, test_case_reduce_tail_small)
{
    RunCase({2, 16}, {-1});
}

TEST_F(LogSoftmaxGradKernelTest, test_case_reduce_tail_large)
{
    RunCase({3, 1000}, {-1});
}

TEST_F(LogSoftmaxGradKernelTest, test_case_reduce_tail_3d)
{
    RunCase({4, 8, 1}, {-2});
}

// REDUCE_MID: reduce axis is in the middle.
TEST_F(LogSoftmaxGradKernelTest, test_case_reduce_mid)
{
    RunCase({2, 16, 8}, {-2});
}

TEST_F(LogSoftmaxGradKernelTest, test_case_reduce_mid_small)
{
    RunCase({3, 4, 8}, {1});
}

TEST_F(LogSoftmaxGradKernelTest, test_case_reduce_mid_4d)
{
    RunCase({2, 3, 4, 8}, {1});
}

TEST_F(LogSoftmaxGradKernelTest, test_case_reduce_mid_1d_mid)
{
    RunCase({1, 8, 16}, {1});
}
