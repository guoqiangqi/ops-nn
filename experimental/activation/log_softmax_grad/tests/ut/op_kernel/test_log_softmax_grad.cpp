/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#include <iostream>
#include <string>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "any_value.h"
#include "ut_string_utils.h"
#include "tiling_case_executor.h"
#include "../../../op_kernel/log_softmax_grad_tiling_data.h"
#include "../../../op_kernel/log_softmax_grad.cpp"

using namespace std;
using namespace gert;
using namespace ge;
using namespace Ops::NN;

// LogSoftmaxGrad template modes (must match op_kernel/log_softmax_grad_tiling_key.h).
constexpr uint32_t kNoNeedReduce = 0;
constexpr uint32_t kReduceTail = 1;
constexpr uint32_t kReduceMid = 2;

// TilingKey layout (see ASCENDC_TPL_UINT_DECL/BOOL_DECL in log_softmax_grad_tiling_key.h):
//   bits [0,8)  = SCH_MOD    (UI_LIST {0,1,2})
//   bit  8      = IS_SMALL
//   bit  9      = IS_CONTIGUOUS
inline void DecodeTilingKey(uint64_t key, uint32_t& schMode, bool& isSmall, bool& isContiguous)
{
    schMode = static_cast<uint32_t>(key & 0xFF);
    isSmall = static_cast<bool>((key >> 8) & 0x1);
    isContiguous = static_cast<bool>((key >> 9) & 0x1);
}

namespace {
// golden: grad_x = dy - softmax(x) * sum_axis(dy), reduce over the reduce axis.
// The kernel computes z = dy - exp(x) * sum(dy); this equals the true log_softmax
// gradient only when x is the (normalized) log_softmax output, i.e. exp(x) sums to 1
// over the reduce axis (PyTorch log_softmax_backward contract). We therefore normalize
// x = log_softmax(z) in place so the test exercises the real op semantics and the golden
// matches the kernel exactly. mergedDim0/1/2 come from the TilingData produced by the
// real host tiling function.
void ComputeGolden(const std::vector<float>& dy, const std::vector<float>& x, uint64_t m0, uint64_t m1, uint64_t m2,
                   std::vector<float>& golden)
{
    uint64_t total = m0 * m1 * m2;
    golden.resize(total);
    for (uint64_t i0 = 0; i0 < m0; ++i0) {
        for (uint64_t i2 = 0; i2 < m2; ++i2) {
            double sumExp = 0.0;
            double sumDy = 0.0;
            for (uint64_t i1 = 0; i1 < m1; ++i1) {
                uint64_t idx = ((i0 * m1) + i1) * m2 + i2;
                sumExp += std::exp(static_cast<double>(x[idx]));
                sumDy += static_cast<double>(dy[idx]);
            }
            for (uint64_t i1 = 0; i1 < m1; ++i1) {
                uint64_t idx = ((i0 * m1) + i1) * m2 + i2;
                double softmaxX = std::exp(static_cast<double>(x[idx])) / sumExp;
                golden[idx] = static_cast<float>(dy[idx] - softmaxX * sumDy);
            }
        }
    }
}

// In-place normalize x to log_softmax(z) over the reduce axis so that exp(x) sums to 1.
void NormalizeX(std::vector<float>& x, uint64_t m0, uint64_t m1, uint64_t m2)
{
    for (uint64_t i0 = 0; i0 < m0; ++i0) {
        for (uint64_t i2 = 0; i2 < m2; ++i2) {
            double maxv = -1e300;
            for (uint64_t i1 = 0; i1 < m1; ++i1) {
                uint64_t idx = ((i0 * m1) + i1) * m2 + i2;
                if (static_cast<double>(x[idx]) > maxv) {
                    maxv = static_cast<double>(x[idx]);
                }
            }
            double sumExp = 0.0;
            for (uint64_t i1 = 0; i1 < m1; ++i1) {
                uint64_t idx = ((i0 * m1) + i1) * m2 + i2;
                sumExp += std::exp(static_cast<double>(x[idx]) - maxv);
            }
            double lse = maxv + std::log(sumExp);
            for (uint64_t i1 = 0; i1 < m1; ++i1) {
                uint64_t idx = ((i0 * m1) + i1) * m2 + i2;
                x[idx] = static_cast<float>(static_cast<double>(x[idx]) - lse);
            }
        }
    }
}
}  // namespace

class LogSoftmaxGradKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "LogSoftmaxGradKernelTest SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "LogSoftmaxGradKernelTest TearDown\n" << endl; }

    void RunCase(const std::vector<int64_t>& shape, const std::vector<int64_t>& axis, uint32_t seed)
    {
        // 1) Generate the real TilingData via the registered host tiling function (ExecuteTiling),
        //    following the op_kernel UT convention used by e.g. mish/gelu_grad_v2.
        TilingContextPara tilingContextPara(
            "LogSoftmaxGrad",
            {
                {ut_str::MakeStorageShape(shape), ge::DT_FLOAT, ge::FORMAT_ND},  // input_dy
                {ut_str::MakeStorageShape(shape), ge::DT_FLOAT, ge::FORMAT_ND},  // input_x
            },
            {
                {ut_str::MakeStorageShape(shape), ge::DT_FLOAT, ge::FORMAT_ND},  // output_z
            },
            {TilingContextPara::OpAttr("axis", AnyValue::CreateFrom<std::vector<int64_t>>(axis))},
            nullptr,
            24,        // coreNum
            262144,    // ubSize (default CPU-emulation UB pool)
            4096);
        TilingInfo tilingInfo;
        ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));

        uint32_t schMode = 0;
        bool isSmall = false;
        bool isContiguous = false;
        DecodeTilingKey(static_cast<uint64_t>(tilingInfo.tilingKey), schMode, isSmall, isContiguous);

        const LogSoftmaxGradTilingData* td =
            reinterpret_cast<const LogSoftmaxGradTilingData*>(tilingInfo.tilingData.get());
        uint64_t m0 = td->mergedDim0;
        uint64_t m1 = td->mergedDim1;
        uint64_t m2 = td->mergedDim2;
        uint64_t total = m0 * m1 * m2;

        // Pad GM buffers to a block multiple (+1 extra block) so the kernel's block-aligned
        // GM<->UB DataCopy never reads/writes past the allocation for small trailing chunks.
        constexpr uint64_t kBlockElems = 8;  // BLOCK_SIZE / sizeof(float) for float
        uint64_t allocElems = ((total + kBlockElems - 1) / kBlockElems + 1) * kBlockElems;
        size_t byteSize = allocElems * sizeof(float);

        uint8_t* dy = (uint8_t*)AscendC::GmAlloc(byteSize);
        uint8_t* x = (uint8_t*)AscendC::GmAlloc(byteSize);
        uint8_t* z = (uint8_t*)AscendC::GmAlloc(byteSize);
        size_t wsSize = tilingInfo.workspaceSizes.empty() ? (1024 * 1024 * 16) : tilingInfo.workspaceSizes[0];
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(wsSize);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingInfo.tilingDataSize);

        float* dyF = reinterpret_cast<float*>(dy);
        float* xF = reinterpret_cast<float*>(x);
        std::mt19937 gen(seed);
        std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
        for (uint64_t i = 0; i < total; ++i) {
            dyF[i] = dist(gen);
            xF[i] = dist(gen);
        }

        std::memcpy(tiling, tilingInfo.tilingData.get(), tilingInfo.tilingDataSize);

        // Normalize x = log_softmax(z) so the kernel output matches the true log_softmax grad.
        std::vector<float> dyVec(dyF, dyF + total);
        std::vector<float> xVec(xF, xF + total);
        NormalizeX(xVec, m0, m1, m2);
        for (uint64_t i = 0; i < total; ++i) {
            xF[i] = xVec[i];
        }

        std::vector<float> golden;
        ComputeGolden(dyVec, xVec, m0, m1, m2, golden);

        // 2) Dispatch to the registered template instantiation by decoding the tiling key.
        //    This mirrors ASCENDC_TPL_SEL registration in op_kernel/log_softmax_grad.cpp.
        auto KernelFunc = [schMode, isSmall, isContiguous](GM_ADDR dy_, GM_ADDR x_, GM_ADDR z_, GM_ADDR ws_,
                                                           GM_ADDR tl_) {
            if (schMode == kNoNeedReduce) {
                ::log_softmax_grad<kNoNeedReduce, false, false>(dy_, x_, z_, ws_, tl_);
            } else if (schMode == kReduceTail) {
                if (isSmall) {
                    if (isContiguous) {
                        ::log_softmax_grad<kReduceTail, true, true>(dy_, x_, z_, ws_, tl_);
                    } else {
                        ::log_softmax_grad<kReduceTail, true, false>(dy_, x_, z_, ws_, tl_);
                    }
                } else {
                    if (isContiguous) {
                        ::log_softmax_grad<kReduceTail, false, true>(dy_, x_, z_, ws_, tl_);
                    } else {
                        ::log_softmax_grad<kReduceTail, false, false>(dy_, x_, z_, ws_, tl_);
                    }
                }
            } else {  // kReduceMid
                if (isSmall) {
                    if (isContiguous) {
                        ::log_softmax_grad<kReduceMid, true, true>(dy_, x_, z_, ws_, tl_);
                    } else {
                        ::log_softmax_grad<kReduceMid, true, false>(dy_, x_, z_, ws_, tl_);
                    }
                } else {
                    if (isContiguous) {
                        ::log_softmax_grad<kReduceMid, false, true>(dy_, x_, z_, ws_, tl_);
                    } else {
                        ::log_softmax_grad<kReduceMid, false, false>(dy_, x_, z_, ws_, tl_);
                    }
                }
            }
        };

        // Run single-core in CPU-emulation: ICPU_RUN_KF forks one process per block, and the
        // emulated GM buffers are not shared across the forked processes, so multi-core reductions
        // would corrupt results. block_dim=1 makes the single core process the whole tiling range
        // (standard pattern for these CPU-emu kernel UTs, e.g. gelu_grad_v2).
        uint32_t blockDim = 1;
        ICPU_SET_TILING_KEY(static_cast<uint32_t>(tilingInfo.tilingKey));
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(KernelFunc, blockDim, dy, x, z, workspace, tiling);

        float* zF = reinterpret_cast<float*>(z);
        uint64_t failCount = 0;
        for (uint64_t i = 0; i < total; ++i) {
            float diff = std::fabs(zF[i] - golden[i]);
            if (diff > 1e-2f + 5e-3f * std::fabs(golden[i])) {
                if (failCount < 10) {
                    cout << "  mismatch at " << i << ": got=" << zF[i] << " golden=" << golden[i] << endl;
                }
                ++failCount;
            }
        }
        EXPECT_EQ(failCount, 0u);

        AscendC::GmFree(dy);
        AscendC::GmFree(x);
        AscendC::GmFree(z);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
    }
};

TEST_F(LogSoftmaxGradKernelTest, test_case_no_need_reduce_3d)
{
    RunCase({3, 1, 7}, {-2}, 1u);
}

TEST_F(LogSoftmaxGradKernelTest, test_case_no_need_reduce_2d)
{
    RunCase({5, 1}, {1}, 2u);
}

TEST_F(LogSoftmaxGradKernelTest, test_case_no_need_reduce_4d)
{
    RunCase({2, 1, 1, 8}, {-3}, 3u);
}

TEST_F(LogSoftmaxGradKernelTest, test_case_reduce_tail_small)
{
    RunCase({2, 16}, {-1}, 4u);
}

TEST_F(LogSoftmaxGradKernelTest, test_case_reduce_tail_large)
{
    RunCase({3, 1000}, {-1}, 5u);
}

TEST_F(LogSoftmaxGradKernelTest, test_case_reduce_tail_3d)
{
    RunCase({4, 8, 1}, {-2}, 6u);
}

TEST_F(LogSoftmaxGradKernelTest, test_case_reduce_mid)
{
    RunCase({2, 16, 8}, {-2}, 7u);
}

TEST_F(LogSoftmaxGradKernelTest, test_case_reduce_mid_small)
{
    RunCase({3, 4, 4}, {1}, 8u);
}

TEST_F(LogSoftmaxGradKernelTest, test_case_reduce_mid_4d)
{
    RunCase({2, 3, 4, 5}, {1}, 9u);
}

TEST_F(LogSoftmaxGradKernelTest, test_case_reduce_mid_1d_mid)
{
    RunCase({1, 8, 16}, {1}, 10u);
}
