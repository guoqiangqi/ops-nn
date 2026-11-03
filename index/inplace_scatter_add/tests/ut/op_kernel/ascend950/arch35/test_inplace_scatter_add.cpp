/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "tikicpulib.h"

// CPU debug 将 __simt_vf__ 展开为空，设备编译期隐式可见的 __asc_simt_vf 名字需在此显式引入，
// kernel 内的非限定 asc_atomic_add 调用才能在本编译单元解析（对设备构建无影响，本文件仅 UT 编译）。
#include "simt_api/device_atomic_functions.h"
using __asc_simt_vf::asc_atomic_add;

#include "../../../../../op_kernel/arch35/inplace_scatter_add_simt.h"

using namespace std;

namespace {

// kernel 入口仅做 tiling 解包后转发，此处直接驱动 arch35 Process 覆盖 kernel 主逻辑
template <typename T, typename IDX_T>
void InplaceScatterAddKernel(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR tiling)
{
    const InplaceScatterAddTilingData* tilingData = reinterpret_cast<const InplaceScatterAddTilingData*>(tiling);
    NsInplaceScatterAdd::Process<T, IDX_T>(var, indices, updates, tilingData);
}

// 端到端用例：数据取小整数，和恒 < 2^24，fp32 整数累加精确，与原子加法次序无关；
// 期望值 = var 初值 + Σ_{k: 0 <= indices[k] < M} updates[k][n]（无效 index 被 kernel 跳过）。
// blockLength 传给 Process 的 tiling 原样落位；> 2^32 的 blockLength 用于把路由压到 64 位变体
// （remain 会被 N/K 收缩到实际数据量，小规模即可走到 64 位路径）。
void RunScatterAddCase(int64_t m, int64_t n, int64_t k, uint64_t blockLength, uint64_t splitAxis, uint32_t blockDim,
                       const vector<int32_t>& indicesIn)
{
    using T = DTYPE_VAR;
    using IDX_T = DTYPE_INDICES;
    const size_t varNum = static_cast<size_t>(m) * static_cast<size_t>(n);
    const size_t idxNum = static_cast<size_t>(k);
    const size_t updNum = static_cast<size_t>(k) * static_cast<size_t>(n);

    auto* var = static_cast<T*>(AscendC::GmAlloc(max(varNum, size_t(1)) * sizeof(T)));
    auto* indices = static_cast<IDX_T*>(AscendC::GmAlloc(max(idxNum, size_t(1)) * sizeof(IDX_T)));
    auto* updates = static_cast<T*>(AscendC::GmAlloc(max(updNum, size_t(1)) * sizeof(T)));
    auto* tiling = static_cast<InplaceScatterAddTilingData*>(AscendC::GmAlloc(sizeof(InplaceScatterAddTilingData)));
    ASSERT_NE(var, nullptr);
    ASSERT_NE(indices, nullptr);
    ASSERT_NE(updates, nullptr);
    ASSERT_NE(tiling, nullptr);

    vector<T> expected(varNum);
    for (size_t i = 0; i < varNum; ++i) {
        var[i] = static_cast<T>(i % 8 + 1);
        expected[i] = var[i];
    }
    for (int64_t idx = 0; idx < k; ++idx) {
        indices[idx] = static_cast<IDX_T>(indicesIn[static_cast<size_t>(idx)]);
        for (int64_t col = 0; col < n; ++col) {
            updates[idx * n + col] = static_cast<T>((idx + col) % 5 + 1);
        }
        if (indicesIn[static_cast<size_t>(idx)] >= 0 && indicesIn[static_cast<size_t>(idx)] < m) {
            for (int64_t col = 0; col < n; ++col) {
                expected[static_cast<size_t>(indicesIn[static_cast<size_t>(idx)]) * n + col] += updates[idx * n + col];
            }
        }
    }

    tiling->M = static_cast<uint64_t>(m);
    tiling->N = static_cast<uint64_t>(n);
    tiling->K = static_cast<uint64_t>(k);
    tiling->blockLength = blockLength;
    tiling->splitAxis = splitAxis;

    auto kernel = [](GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR tiling) {
        InplaceScatterAddKernel<T, IDX_T>(var, indices, updates, tiling);
    };
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, blockDim, reinterpret_cast<GM_ADDR>(var), reinterpret_cast<GM_ADDR>(indices),
                reinterpret_cast<GM_ADDR>(updates), reinterpret_cast<GM_ADDR>(tiling));

    for (size_t i = 0; i < varNum; ++i) {
        EXPECT_EQ(var[i], expected[i]) << "element " << i;
    }
    AscendC::GmFree(var);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(tiling);
}

} // namespace

class inplace_scatter_add_arch35_test : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

// N-split 32 位路径：多核分片、尾核 remain 收缩（core2 remain=2）、重复索引
TEST_F(inplace_scatter_add_arch35_test, nsplit_32bit_route) { RunScatterAddCase(4, 10, 3, 4, 0, 3, {1, 3, 1}); }

// K-split 32 位路径：尾核 remain 收缩（core2 remain=1）
TEST_F(inplace_scatter_add_arch35_test, ksplit_32bit_route)
{
    RunScatterAddCase(3, 4, 9, 4, 1, 3, {0, 2, 1, 0, 2, 2, 1, 0, 2});
}

// 64 位变体路由可达性：blockLength 超 uint32 域使 canUse32Bit=false，remain 收缩后数据量小规模
TEST_F(inplace_scatter_add_arch35_test, nsplit_64bit_route)
{
    RunScatterAddCase(4, 10, 3, UINT64_C(0x100000000), 0, 1, {1, 3, 2});
}

TEST_F(inplace_scatter_add_arch35_test, ksplit_64bit_route)
{
    RunScatterAddCase(3, 4, 9, UINT64_C(0x100000000), 1, 1, {0, 2, 1, 0, 2, 2, 1, 0, 2});
}

// 无效 index（负值 / >=M）被跳过
TEST_F(inplace_scatter_add_arch35_test, invalid_index_skipped) { RunScatterAddCase(2, 4, 4, 4, 0, 1, {0, -1, 7, 1}); }

// K=0 早退：var 保持初值
TEST_F(inplace_scatter_add_arch35_test, zero_k_early_return) { RunScatterAddCase(3, 4, 0, 4, 0, 1, {}); }

// 路由守卫谓词单测：数据级构造不可行（totalElements > 2^32 需 >17GB updates 且 CPU 模拟需数十亿次迭代），
// 故以谓词直接覆盖两类失败模式：乘积回绕（totalElements > UINT32_MAX）与 UintDiv 回绕域
// （totalElements 越过 2^(32-shift)*divisor，乘积本身仍在 uint32 域内）。
TEST_F(inplace_scatter_add_arch35_test, can_use_32bit_loop_guard)
{
    uint32_t magic = 0;
    uint32_t shift = 0;
    // d=3（非 2 的幂，shift=2）：UintDiv 首错点 3*2^30=3221225472
    AscendC::GetUintDivMagicAndShift<uint32_t>(magic, shift, 3);
    EXPECT_EQ(shift, 2U);
    EXPECT_TRUE(NsInplaceScatterAdd::CanUse32BitLoop(UINT64_C(3) * (UINT64_C(1) << 30), 3, shift));
    EXPECT_FALSE(NsInplaceScatterAdd::CanUse32BitLoop(UINT64_C(3) * (UINT64_C(1) << 30) + 3, 3, shift));
    // d=4（2 的幂，shift=2）：阈值为 2^32，uint32 域内无额外限制，仅乘积回绕判 false
    AscendC::GetUintDivMagicAndShift<uint32_t>(magic, shift, 4);
    EXPECT_EQ(shift, 2U);
    EXPECT_TRUE(NsInplaceScatterAdd::CanUse32BitLoop(UINT32_MAX, 4, shift));
    EXPECT_FALSE(NsInplaceScatterAdd::CanUse32BitLoop(UINT64_C(0x100000000), 4, shift));
    // d=1200000000（shift=31）：UintDiv 首错点 2*1200000000=2400000000
    AscendC::GetUintDivMagicAndShift<uint32_t>(magic, shift, 1200000000U);
    EXPECT_EQ(shift, 31U);
    EXPECT_TRUE(NsInplaceScatterAdd::CanUse32BitLoop(UINT64_C(2400000000), 1200000000U, shift));
    EXPECT_FALSE(NsInplaceScatterAdd::CanUse32BitLoop(UINT64_C(2400000001), 1200000000U, shift));
    // divisor > 2^31 非 2 的幂（shift==32）：uint32 被移 32 位为越界移位（行为未定义），任意规模一律走 64 位
    EXPECT_FALSE(NsInplaceScatterAdd::CanUse32BitLoop(1, UINT64_C(4294967295), 32U));
}
