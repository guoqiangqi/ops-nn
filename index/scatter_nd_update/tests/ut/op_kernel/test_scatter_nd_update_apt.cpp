/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_scatter_nd_update_fast.cpp
 * \brief ScatterNdUpdate arch35 小 shape fast path（tilingKey 300）内核功能 UT
 *
 * 通过 tikicpulib（ICPU_RUN_KF）在 CPU 仿真上执行真实 kernel：
 *  - 入口级用例：ICPU_SET_TILING_KEY(300) 走 scatter_nd_update 真实入口的 fast 分支（fp32/int64，
 *    与 ScatterNdUpdate_Result.xlsx 用例画像一致）；
 *  - 直调级用例：RunFastKernel<T, IDX_T> 直接实例化 ScatterNdUpdateFastCompute 覆盖其余 dtype 组合；
 *  - 覆盖 afterAxis=1（xlsx 画像）/ 2 的幂（移位路径）/ 非 2 的幂（除法路径）、尾块、单核、
 *    负索引与越界索引跳过、重复目标非确定覆盖（集合成员校验）。
 */

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <set>
#include <vector>

#include "gtest/gtest.h"
#include "tikicpulib.h"

// kernel TU（build/tbe/ascendc 下拷贝的 scatter_nd_update_apt.cpp）由 UT 框架单独编译并提供
// 入口定义，这里仅声明，避免重复定义；fast 头为纯模板，直调包装按需实例化
extern "C" __global__ __aicore__ void scatter_nd_update(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                        GM_ADDR varRef, GM_ADDR workspace, GM_ADDR tiling);
#include "../../../op_kernel/arch35/scatter_nd_update_fast.h"

using namespace std;

namespace {
constexpr uint32_t UT_CORE_NUM = 40;          // 与 host tiling 的 AIV 核数对齐
constexpr uint32_t UT_MIN_ELEMS_PER_CORE = 128; // 镜像 FAST_MIN_ELEMS_PER_CORE

// 镜像 ScatterNdUpdateTiling::DoFastOpTiling 的 host 侧计算，保证 tiling 与真实 host 一致
void BuildFastHeader(ScatterNdUpdateFastHeader* hdr, uint64_t updateElems, uint32_t afterAxis, uint32_t varRows)
{
    uint64_t need = (updateElems + UT_MIN_ELEMS_PER_CORE - 1) / UT_MIN_ELEMS_PER_CORE;
    hdr->blockDim = static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(need, 1UL), UT_CORE_NUM));
    hdr->updateElems = static_cast<uint32_t>(updateElems);
    hdr->afterAxis = afterAxis;
    hdr->varRows = varRows;
    hdr->divShift = 0;
    hdr->divPow2 = 0;
    uint32_t axis = afterAxis;
    if (axis != 0U && (axis & (axis - 1U)) == 0U) {
        uint32_t shift = 0;
        while (axis > 1U) {
            axis >>= 1U;
            shift++;
        }
        hdr->divShift = shift;
        hdr->divPow2 = 1;
    }
    hdr->reserved[0] = 0;
    hdr->reserved[1] = 0;
}

enum IndexMode {
    IDX_ALL_VALID,   // 全部落在 [0, varRows)
    IDX_MIXED,       // 混入负索引与越界索引
    IDX_DUPLICATED,  // 存在重复目标（非确定覆盖，集合成员校验）
};

struct FastCaseParams {
    uint32_t rows;        // 索引行数（indicesAxis）
    uint32_t afterAxis;   // 索引后连续内层长度
    uint32_t varRows;     // var 首维行数
    IndexMode mode;
    uint32_t seed;
};

// 生成 indices：ALL_VALID 全有效；MIXED 掺入 -1 与 varRows（越界）；DUPLICATED 限定小范围制造重复
template <typename IDX_T>
std::vector<IDX_T> GenIndices(const FastCaseParams& p, std::mt19937& rng)
{
    std::vector<IDX_T> idx(p.rows);
    if (p.mode == IDX_ALL_VALID) {
        std::uniform_int_distribution<int64_t> dist(0, static_cast<int64_t>(p.varRows) - 1);
        for (uint32_t r = 0; r < p.rows; r++) {
            idx[r] = static_cast<IDX_T>(dist(rng));
        }
    } else if (p.mode == IDX_MIXED) {
        // 每 7 个掺 1 个非法：轮转 -1 / varRows（越界）/ INT 最小值
        std::uniform_int_distribution<int64_t> dist(0, static_cast<int64_t>(p.varRows) - 1);
        for (uint32_t r = 0; r < p.rows; r++) {
            idx[r] = static_cast<IDX_T>(dist(rng));
        }
        const int64_t badVals[3] = {-1, static_cast<int64_t>(p.varRows), -2147483647LL};
        for (uint32_t r = 3; r < p.rows; r += 7) {
            idx[r] = static_cast<IDX_T>(badVals[(r / 7) % 3]);
        }
    } else { // IDX_DUPLICATED
        std::uniform_int_distribution<int64_t> dist(0, static_cast<int64_t>(std::min<uint32_t>(p.varRows, 8)) - 1);
        for (uint32_t r = 0; r < p.rows; r++) {
            idx[r] = static_cast<IDX_T>(dist(rng));
        }
    }
    return idx;
}
} // namespace

// 直调包装：覆盖入口 TU 之外的 dtype 组合（fp16/int32、fp16/int64、fp32/int32）
template <typename T, typename IDX_T>
__global__ __aicore__ void RunFastKernel(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR varRef,
                                         GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ScatterNdUpdate::ScatterNdUpdateFastCompute<T, IDX_T>(varRef, indices, updates, tiling);
}

namespace {
// 通用驱动：构造数据与 tiling，经 invoker 在 ICPU 仿真上执行真实 kernel，与 host golden 逐元素比对。
// useEntry=true 时走 scatter_nd_update 真实入口 + tilingKey 300（验证派发）；否则走 RunFastKernel 直调。
template <typename T, typename IDX_T>
void RunFastAndVerify(const string& tag, const FastCaseParams& p, bool useEntry)
{
    const uint64_t updateElems = static_cast<uint64_t>(p.rows) * p.afterAxis;
    const uint64_t varElems = static_cast<uint64_t>(p.varRows) * p.afterAxis;
    const size_t tBytes = sizeof(T);
    const size_t iBytes = sizeof(IDX_T);

    std::mt19937 rng(p.seed);
    const std::vector<IDX_T> indices = GenIndices<IDX_T>(p, rng);
    std::vector<T> updates(updateElems);
    for (uint64_t g = 0; g < updateElems; g++) {
        updates[g] = static_cast<T>(static_cast<float>((g % 977u) + 1u) * 0.5f);
    }
    std::vector<T> varRef(varElems);
    for (uint64_t i = 0; i < varElems; i++) {
        varRef[i] = static_cast<T>(-1.0f); // 哨兵：未被更新覆盖的位置必须保持
    }

    // host golden：合法索引写 updates，非法跳过；重复目标记录候选集合
    std::vector<T> golden = varRef;
    std::vector<std::set<float>> candidates(varElems);
    bool hasDup = false;
    for (uint32_t r = 0; r < p.rows; r++) {
        const IDX_T idx = indices[r];
        if (idx < 0 || static_cast<uint64_t>(idx) >= static_cast<uint64_t>(p.varRows)) {
            continue;
        }
        for (uint32_t c = 0; c < p.afterAxis; c++) {
            const uint64_t dst = static_cast<uint64_t>(idx) * p.afterAxis + c;
            const uint64_t g = static_cast<uint64_t>(r) * p.afterAxis + c;
            if (!candidates[dst].empty()) {
                hasDup = true;
            }
            candidates[dst].insert(static_cast<float>(updates[g]));
            golden[dst] = updates[g]; // 重复时仅作参考值（非确定），校验走集合
        }
    }

    uint8_t* varGM = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(varElems * tBytes));
    uint8_t* idxGM = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(p.rows * iBytes));
    uint8_t* updGM = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(updateElems * tBytes));
    uint8_t* refGM = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(varElems * tBytes));
    uint8_t* wsGM = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(16 * 1024 * 1024));
    uint8_t* tilGM = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(ScatterNdUpdateFastHeader)));
    ASSERT_NE(varGM, nullptr);
    ASSERT_NE(idxGM, nullptr);
    ASSERT_NE(updGM, nullptr);
    ASSERT_NE(refGM, nullptr);
    ASSERT_NE(wsGM, nullptr);
    ASSERT_NE(tilGM, nullptr);

    memcpy(idxGM, indices.data(), p.rows * iBytes);
    memcpy(updGM, updates.data(), updateElems * tBytes);
    memcpy(refGM, varRef.data(), varElems * tBytes);
    memcpy(varGM, varRef.data(), varElems * tBytes); // var 仅为入口参数占位，fast 路径不读

    auto* hdr = reinterpret_cast<ScatterNdUpdateFastHeader*>(tilGM);
    BuildFastHeader(hdr, updateElems, p.afterAxis, p.varRows);

    ICPU_SET_TILING_KEY(SCATTER_ND_UPDATE_FAST_TILING_KEY);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    if (useEntry) {
        auto inv = [](GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR varRef, GM_ADDR workspace,
                      GM_ADDR tiling) {
            ::scatter_nd_update(var, indices, updates, varRef, workspace, tiling);
        };
        ICPU_RUN_KF(inv, hdr->blockDim, varGM, idxGM, updGM, refGM, wsGM, tilGM);
    } else {
        auto inv = [](GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR varRef, GM_ADDR workspace,
                      GM_ADDR tiling) {
            ::RunFastKernel<T, IDX_T>(var, indices, updates, varRef, workspace, tiling);
        };
        ICPU_RUN_KF(inv, hdr->blockDim, varGM, idxGM, updGM, refGM, wsGM, tilGM);
    }

    const T* out = reinterpret_cast<const T*>(refGM);
    uint64_t mismatches = 0;
    for (uint64_t i = 0; i < varElems; i++) {
        const float got = static_cast<float>(out[i]);
        const float want = static_cast<float>(golden[i]);
        if (hasDup && !candidates[i].empty()) {
            // 重复目标：非确定覆盖，结果必须是某个候选更新值
            if (candidates[i].find(got) == candidates[i].end()) {
                mismatches++;
            }
        } else if (got != want) {
            mismatches++;
        }
        if (mismatches > 0 && mismatches <= 3) {
            ADD_FAILURE() << tag << " mismatch @var[" << i << "]: got=" << got << " want=" << want;
        }
    }
    EXPECT_EQ(mismatches, 0U) << tag << " total mismatches";

    AscendC::GmFree(varGM);
    AscendC::GmFree(idxGM);
    AscendC::GmFree(updGM);
    AscendC::GmFree(refGM);
    AscendC::GmFree(wsGM);
    AscendC::GmFree(tilGM);
}
} // namespace

class scatter_nd_update_fast_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "scatter_nd_update_fast_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "scatter_nd_update_fast_test TearDown" << endl; }
};

// ---- 入口级：真实 scatter_nd_update 入口 + tilingKey 300（与用例集画像一致的 fp32/int64） ----
TEST_F(scatter_nd_update_fast_test, entry_fp32_int64_min_case_n384_axis1)
{
    FastCaseParams p{384u, 1u, 4096u, IDX_ALL_VALID, 1000u};
    RunFastAndVerify<float, int64_t>("entry_n384", p, true);
}

TEST_F(scatter_nd_update_fast_test, entry_fp32_int64_multi_core_n5000_axis1)
{
    FastCaseParams p{5000u, 1u, 8192u, IDX_ALL_VALID, 1001u};
    RunFastAndVerify<float, int64_t>("entry_n5000", p, true);
}

TEST_F(scatter_nd_update_fast_test, entry_fp32_int64_tail_block_n300_axis1)
{
    // 300 元素 -> ceil(300/128)=3 核，尾核仅 44 元素，覆盖尾块路径
    FastCaseParams p{300u, 1u, 1024u, IDX_ALL_VALID, 1002u};
    RunFastAndVerify<float, int64_t>("entry_n300_tail", p, true);
}

TEST_F(scatter_nd_update_fast_test, entry_fp32_int64_single_core_n100_axis1)
{
    // 100 元素 -> 1 核；线程取 min 64
    FastCaseParams p{100u, 1u, 256u, IDX_ALL_VALID, 1003u};
    RunFastAndVerify<float, int64_t>("entry_n100_single", p, true);
}

TEST_F(scatter_nd_update_fast_test, entry_fp32_int64_mixed_invalid_axis1)
{
    // 混入负索引/越界索引：非法索引必须被跳过，varRef 原值保持
    FastCaseParams p{1024u, 1u, 2048u, IDX_MIXED, 1004u};
    RunFastAndVerify<float, int64_t>("entry_mixed", p, true);
}

TEST_F(scatter_nd_update_fast_test, entry_fp32_int64_axis8_pow2)
{
    // afterAxis=8（2 的幂 -> divShift 路径），var [64, 8]
    FastCaseParams p{16u, 8u, 64u, IDX_ALL_VALID, 1005u};
    RunFastAndVerify<float, int64_t>("entry_axis8", p, true);
}

TEST_F(scatter_nd_update_fast_test, entry_fp32_int64_axis6_non_pow2)
{
    // afterAxis=6（非 2 的幂 -> 通用除法路径），var [32, 6]
    FastCaseParams p{24u, 6u, 32u, IDX_ALL_VALID, 1006u};
    RunFastAndVerify<float, int64_t>("entry_axis6", p, true);
}

TEST_F(scatter_nd_update_fast_test, entry_fp32_int64_duplicates)
{
    // 重复目标：非确定覆盖语义（与原 SIMT 路径一致），按候选集合校验
    FastCaseParams p{512u, 1u, 8u, IDX_DUPLICATED, 1007u};
    RunFastAndVerify<float, int64_t>("entry_dup", p, true);
}

// ---- 直调级：其余 dtype 组合 ----
TEST_F(scatter_nd_update_fast_test, direct_fp16_int32_axis1)
{
    FastCaseParams p{640u, 1u, 1024u, IDX_ALL_VALID, 2000u};
    RunFastAndVerify<half, int32_t>("direct_fp16_i32", p, false);
}

TEST_F(scatter_nd_update_fast_test, direct_fp16_int64_axis4)
{
    FastCaseParams p{48u, 4u, 128u, IDX_MIXED, 2001u};
    RunFastAndVerify<half, int64_t>("direct_fp16_i64_axis4", p, false);
}

TEST_F(scatter_nd_update_fast_test, direct_fp32_int32_axis1)
{
    FastCaseParams p{1000u, 1u, 2048u, IDX_ALL_VALID, 2002u};
    RunFastAndVerify<float, int32_t>("direct_fp32_i32", p, false);
}

TEST_F(scatter_nd_update_fast_test, direct_fp32_int64_axis6_duplicates)
{
    FastCaseParams p{64u, 6u, 8u, IDX_DUPLICATED, 2003u};
    RunFastAndVerify<float, int64_t>("direct_dup_axis6", p, false);
}
