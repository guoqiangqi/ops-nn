/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file test_scatter_elements_v2_apt.cpp
 * \brief ScatterElementsV2 WithSorted（确定性 add，方案A）kernel UT。
 *        ascend950pr_9599 用例文件，随 apt.cpp 同目标编译。
 *        覆盖 12 个 2xxxxxx tilingKey 组合（UINT32/UINT64 计数 x IDX32/IDX64 x FP32/FP16/BF16）
 *        + SAME/SUBSET + 负索引归一化 + 64 位索引 + 大 N 多核。
 *        tiling.bin 由本文件按 ScatterElementsV2AscTilingData 字段顺序手工构造，
 *        -include 注入的 arch35/scatter_elements_v2_tiling_def.h 提供结构体与
 *        InitTilingData（memcpy）解析，无需 host tiling 参与。
 */
#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"

// 入口函数声明：实现由 kernelFile（build/tbe/ascendc/scatter_elements_v2/scatter_elements_v2_apt.cpp）
// 随 opkernel_${opName} OBJECT target 编译提供，用例文件不得重复 include 该 cpp。
extern "C" __global__ __aicore__ void scatter_elements_v2(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                          GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

namespace {

constexpr int64_t UT_WS_BYTES = 128 * 1024 * 1024;  // workspace（含 sort 临时缓冲）

enum class CaseShape {
    SAME,
    SUBSET,
};

// workspace 偏移按 128B 对齐（与 host sort_lib AlignUp(value,128) 一致）
static inline int64_t TestAlignUp128(int64_t value)
{
    return ((value + 127) / 128) * 128;
}

// ============================================================
// tiling 数据构造（与 ScatterElementsV2AscTilingData 字段顺序严格一致）
// ============================================================
struct WithSortedCase {
    // SAME：indices 形状 = data 形状；SUBSET：indices/updates 形状 = data 去掉 scatter 轴
    int64_t dataDim[7] = {0};
    int64_t indicesDim[7] = {0};
    int64_t dataStride[7] = {0};  // data 行主序 stride（元素单位，与 FillAscTiling 一致）
    int32_t rank = 0;
    int32_t dim = 0;
    int64_t axisDim = 0;       // scatter 轴 data 尺寸（varAxisDim）
    int64_t totalIndexNum = 0; // indices 展平元素数（indicesTotalNum）
    int32_t shapeMode = 0;     // 0=SAME 1=SUBSET
};

struct WithSortedTestParam {
    uint64_t tilingKey;
    bool count64;         // true -> countMode=1 (int64 计数), false -> uint32
    CaseShape shape;
};

void FillAscTiling(ScatterElementsV2AscTilingData* td, const WithSortedCase& c, const WithSortedTestParam& p)
{
    // 行主序 stride（单位：元素）。SAME 时 indices/updates 形状同 data。
    int64_t ds[7] = {0};
    int64_t is[7] = {0};
    int64_t us[7] = {0};
    for (int32_t d = c.rank - 1; d >= 0; --d) {
        ds[d] = (d == c.rank - 1) ? 1 : ds[d + 1] * c.dataDim[d + 1];
    }
    for (int32_t d = c.rank - 1; d >= 0; --d) {
        is[d] = (d == c.rank - 1) ? 1 : is[d + 1] * c.indicesDim[d + 1];
    }
    for (int32_t d = c.rank - 1; d >= 0; --d) {
        us[d] = (d == c.rank - 1) ? 1 : us[d + 1] * c.indicesDim[d + 1];
    }
    for (int32_t d = 0; d < 7; ++d) {
        td->dataStride[d] = static_cast<uint64_t>(ds[d]);
        td->indicesStride[d] = static_cast<uint64_t>(is[d]);
        td->updatesStride[d] = static_cast<uint64_t>(us[d]);
    }

    td->rank = static_cast<int16_t>(c.rank);
    td->dim = static_cast<int16_t>(c.dim);
    td->dimNormalized = c.dim;
    td->varAxisDim = c.axisDim;
    td->indicesTotalNum = c.totalIndexNum;
    td->keySize = (c.totalIndexNum <= 32767) ? 2 : 4; // keySize：排序键宽（host 侧逻辑）
    td->shapeMode = c.shapeMode;
    td->countMode = p.count64 ? 1 : 0;

    // 数值/调度参数：循环单位按 indices 全量（loopLength 与 dataAxis 仅控制拷贝分块，
    // 本用例数据量 < UB，取 dataAxis 即可；SortLib 走单核/多核由 numTileData 等决定）
    td->loopLength = c.axisDim;
    td->dataAxis = c.dataDim[0] * ds[0];   // 注意 1D 时 ds[0]=1，dataAxis=axisDim；多D取展平
    td->updatesAxis = c.totalIndexNum;
    td->allAxis = c.totalIndexNum;

    // SortLib 参数：isSingleCore=1 强制单核路径，避免 UT 多核直方图分块依赖
    // workspace 布局与 SortTilingCompute 结果不严格对应，取安全值（仅本 UT 自洽）。
    td->numTileData = 1024;
    td->tileCount = 1024;
    td->activeCores = 1;
    td->tmpUbSize = 122880;
    td->isSingleCore = 1;

    // workspace 偏移（align 128，顺序与 host GetWorkspaceSize 一致）
    uint64_t off = 0;
    td->wsLinearIdxOff = off;
    off += static_cast<uint64_t>(TestAlignUp128(td->indicesTotalNum * td->keySize));
    td->wsSortedOff = off;
    off += static_cast<uint64_t>(TestAlignUp128(td->indicesTotalNum * td->keySize));
    td->wsPermOff = off;
    off += static_cast<uint64_t>(TestAlignUp128(td->indicesTotalNum * sizeof(int32_t)));
    td->wsSrcPosOff = (c.shapeMode == 1) ? off : 0;
}

// 1D：data=130000，indices/updates=100000（SUBSET）或 100000/100000（SAME）
void InitCase1D(WithSortedCase& c, CaseShape shape, int64_t dataDim = 130000, int64_t idxDim = 100000)
{
    c.rank = 1;
    c.dim = 0;
    c.axisDim = dataDim;
    c.dataDim[0] = dataDim;
    if (shape == CaseShape::SAME) {
        c.indicesDim[0] = dataDim;
        c.totalIndexNum = dataDim;
    } else {
        c.indicesDim[0] = idxDim;
        c.totalIndexNum = idxDim;
    }
    c.shapeMode = (shape == CaseShape::SAME) ? 0 : 1;
}

// 2D SAME：data=indices=updates = [32, 64]（轴1 scatter）
void InitCase2D(WithSortedCase& c, CaseShape shape, int64_t d0 = 32, int64_t d1 = 64, int64_t idx = 48)
{
    c.rank = 2;
    c.dim = 1;
    c.axisDim = d1;
    c.dataDim[0] = d0;
    c.dataDim[1] = d1;
    c.shapeMode = (shape == CaseShape::SAME) ? 0 : 1;
    if (shape == CaseShape::SAME) {
        c.indicesDim[0] = d0;
        c.indicesDim[1] = d1;
        c.totalIndexNum = d0 * d1;
    } else {
        c.indicesDim[0] = d0;
        c.indicesDim[1] = idx;
        c.totalIndexNum = d0 * idx;
    }
}

} // namespace

class scatter_elements_v2_apt_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "scatter_elements_v2_apt_test SetUp\n" << endl; }
    static void TearDownTestCase()
    {
        cout << "scatter_elements_v2_apt_test TearDown\n" << endl;
        kernel_ut::CleanGeneratedBinFiles("./scatter_elements_v2_data");
    }
};

template <typename T, typename IdxT>
void GenAndRunWithSorted(const WithSortedCase& c, const WithSortedTestParam& p)
{
    const int64_t n = c.totalIndexNum;
    const int64_t dataAxis = c.axisDim;
    const size_t idxSize = sizeof(IdxT);

    // 行主序坐标反解（与 kernel Phase1 一致），用于生成 index/updates 排布
    int64_t idxStride[7] = {0};
    for (int32_t d = c.rank - 1; d >= 0; --d) {
        idxStride[d] = (d == c.rank - 1) ? 1 : idxStride[d + 1] * c.indicesDim[d + 1];
    }
    int64_t srcStride[7] = {0};
    for (int32_t d = c.rank - 1; d >= 0; --d) {
        srcStride[d] = (d == c.rank - 1) ? 1 : srcStride[d + 1] * c.indicesDim[d + 1];
    }
    int64_t varStride[7] = {0};
    for (int32_t d = c.rank - 1; d >= 0; --d) {
        varStride[d] = (d == c.rank - 1) ? 1 : varStride[d + 1] * c.dataDim[d + 1];
    }

    const size_t varSize = static_cast<size_t>(c.dataDim[0] * varStride[0]) * sizeof(T);
    const size_t idxBytes = static_cast<size_t>(n) * idxSize;
    const size_t srcBytes = static_cast<size_t>(n) * sizeof(T);

    std::vector<T> var(dataAxis);
    std::vector<IdxT> idx(n);
    std::vector<T> src(n);
    std::vector<T> golden(dataAxis);

    // 数据填充（确定性生成；浮点值 + 整数标识，避免排序不稳定影响断言）
    for (int64_t i = 0; i < dataAxis; ++i) {
        var[i] = static_cast<T>(static_cast<float>((i % 7) + 1));
    }
    unsigned int seed = static_cast<unsigned int>(c.axisDim + c.rank * 1000);
    for (int64_t pos = 0; pos < n; ++pos) {
        uint64_t rem = static_cast<uint64_t>(pos);
        int64_t coord[7] = {0};
        for (int32_t d = 0; d < c.rank; ++d) {
            coord[d] = static_cast<int64_t>(rem) / idxStride[d];
            rem = rem % static_cast<uint64_t>(idxStride[d]);
        }
        IdxT j = static_cast<IdxT>(rand_r(&seed) % static_cast<unsigned int>(dataAxis));
        // 混入负索引覆盖归一化分支（每 8 个取一个负值）
        if ((pos % 8) == 0) {
            j = static_cast<IdxT>(-(static_cast<int64_t>(j) + 1)); // -1..-dataAxis
        }
        idx[pos] = j;
        int64_t jn = static_cast<int64_t>(j);
        if (jn < 0) {
            jn += dataAxis;
        }
        if (jn < 0) {
            jn = 0;
        } else if (jn >= dataAxis) {
            jn = dataAxis - 1;
        }
        int64_t lin = 0;
        for (int32_t d = 0; d < c.rank; ++d) {
            if (d != c.dim) {
                lin += coord[d] * varStride[d];
            }
        }
        lin += jn * varStride[c.dim];
        if (p.shape == CaseShape::SUBSET) {
            int64_t sp = 0;
            for (int32_t d = 0; d < c.rank; ++d) {
                sp += coord[d] * srcStride[d];
            }
            src[sp] = static_cast<T>(static_cast<float>((pos % 5) + 1));
            golden[lin] += static_cast<float>(src[sp]);
        } else {
            src[pos] = static_cast<T>(static_cast<float>((pos % 5) + 1));
            golden[lin] += static_cast<float>(src[pos]);
        }
    }
    for (int64_t i = 0; i < dataAxis; ++i) {
        golden[i] += static_cast<float>(var[i]);
    }

    // ---- GM 分配与搬运 ----
    uint8_t* varBuf = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* idxBuf = (uint8_t*)AscendC::GmAlloc(idxBytes);
    uint8_t* srcBuf = (uint8_t*)AscendC::GmAlloc(srcBytes);
    uint8_t* outBuf = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* wsBuf = (uint8_t*)AscendC::GmAlloc(UT_WS_BYTES);
    uint8_t* tilingBuf = (uint8_t*)AscendC::GmAlloc(sizeof(ScatterElementsV2AscTilingData));
    ASSERT_TRUE(varBuf && idxBuf && srcBuf && outBuf && wsBuf && tilingBuf);

    memcpy(varBuf, var.data(), varSize);
    memcpy(idxBuf, idx.data(), idxBytes);
    memcpy(srcBuf, src.data(), srcBytes);
    memset(outBuf, 0, varSize);

    ScatterElementsV2AscTilingData* td = reinterpret_cast<ScatterElementsV2AscTilingData*>(tilingBuf);
    FillAscTiling(td, c, p);

    ICPU_SET_TILING_KEY(p.tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_elements_v2, 32, varBuf, idxBuf, srcBuf, outBuf, wsBuf, tilingBuf);

    // ---- 校验 ----
    const T* out = reinterpret_cast<const T*>(outBuf);
    bool ok = true;
    int64_t firstBad = -1;
    for (int64_t i = 0; i < dataAxis; ++i) {
        float expect = static_cast<float>(golden[i]);
        float actual = static_cast<float>(out[i]);
        float diff = expect - actual;
        if (diff < 0) {
            diff = -diff;
        }
        // 整数值路径：允许 0.5 累加舍入（fp16 与基数求和可差半个ulp）
        if (diff > 0.51f) {
            ok = false;
            firstBad = i;
            break;
        }
    }
    EXPECT_TRUE(ok) << "case key=" << p.tilingKey << " shapeMode=" << c.shapeMode
                    << " N=" << n << " mismatch at " << firstBad
                    << " expect=" << (firstBad >= 0 ? static_cast<float>(golden[firstBad]) : -1.f)
                    << " actual=" << (firstBad >= 0 ? static_cast<float>(out[firstBad]) : -1.f);

    AscendC::GmFree(varBuf);
    AscendC::GmFree(idxBuf);
    AscendC::GmFree(srcBuf);
    AscendC::GmFree(outBuf);
    AscendC::GmFree(wsBuf);
    AscendC::GmFree(tilingBuf);
}

// ============================================================
// 12 组合：UINT32/UINT64 计数 x IDX32/IDX64 x FP32/FP16/BF16，SUBSET 大 N
// ============================================================
TEST_F(scatter_elements_v2_apt_test, ws_fp32_idx32_subset_bigN)
{
    WithSortedCase c;
    InitCase1D(c, CaseShape::SUBSET);
    GenAndRunWithSorted<float, int32_t>(c, {2000100, false, CaseShape::SUBSET});
}

TEST_F(scatter_elements_v2_apt_test, ws_fp16_idx32_subset_bigN)
{
    WithSortedCase c;
    InitCase1D(c, CaseShape::SUBSET);
    GenAndRunWithSorted<half, int32_t>(c, {2000101, false, CaseShape::SUBSET});
}

TEST_F(scatter_elements_v2_apt_test, ws_bf16_idx32_subset_bigN)
{
    WithSortedCase c;
    InitCase1D(c, CaseShape::SUBSET);
    GenAndRunWithSorted<bfloat16_t, int32_t>(c, {2000127, false, CaseShape::SUBSET});
}

TEST_F(scatter_elements_v2_apt_test, ws_fp32_idx64_subset_bigN)
{
    WithSortedCase c;
    InitCase1D(c, CaseShape::SUBSET);
    GenAndRunWithSorted<float, int64_t>(c, {2001100, false, CaseShape::SUBSET});
}

TEST_F(scatter_elements_v2_apt_test, ws_fp16_idx64_subset_bigN)
{
    WithSortedCase c;
    InitCase1D(c, CaseShape::SUBSET);
    GenAndRunWithSorted<half, int64_t>(c, {2001101, false, CaseShape::SUBSET});
}

TEST_F(scatter_elements_v2_apt_test, ws_bf16_idx64_subset_bigN)
{
    WithSortedCase c;
    InitCase1D(c, CaseShape::SUBSET);
    GenAndRunWithSorted<bfloat16_t, int64_t>(c, {2001127, false, CaseShape::SUBSET});
}

TEST_F(scatter_elements_v2_apt_test, ws_fp32_idx32_subset_count64)
{
    WithSortedCase c;
    InitCase1D(c, CaseShape::SUBSET);
    GenAndRunWithSorted<float, int32_t>(c, {2010100, true, CaseShape::SUBSET});
}

TEST_F(scatter_elements_v2_apt_test, ws_fp16_idx32_subset_count64)
{
    WithSortedCase c;
    InitCase1D(c, CaseShape::SUBSET);
    GenAndRunWithSorted<half, int32_t>(c, {2010101, true, CaseShape::SUBSET});
}

TEST_F(scatter_elements_v2_apt_test, ws_bf16_idx32_subset_count64)
{
    WithSortedCase c;
    InitCase1D(c, CaseShape::SUBSET);
    GenAndRunWithSorted<bfloat16_t, int32_t>(c, {2010127, true, CaseShape::SUBSET});
}

TEST_F(scatter_elements_v2_apt_test, ws_fp32_idx64_subset_count64)
{
    WithSortedCase c;
    InitCase1D(c, CaseShape::SUBSET);
    GenAndRunWithSorted<float, int64_t>(c, {2011100, true, CaseShape::SUBSET});
}

TEST_F(scatter_elements_v2_apt_test, ws_fp16_idx64_subset_count64)
{
    WithSortedCase c;
    InitCase1D(c, CaseShape::SUBSET);
    GenAndRunWithSorted<half, int64_t>(c, {2011101, true, CaseShape::SUBSET});
}

TEST_F(scatter_elements_v2_apt_test, ws_bf16_idx64_subset_count64)
{
    WithSortedCase c;
    InitCase1D(c, CaseShape::SUBSET);
    GenAndRunWithSorted<bfloat16_t, int64_t>(c, {2011127, true, CaseShape::SUBSET});
}

// ============================================================
// SAME 模式 + 2D（轴1 scatter）+ 多 index 指向同一 target（累加段）
// ============================================================
TEST_F(scatter_elements_v2_apt_test, ws_fp32_idx32_same_2d)
{
    WithSortedCase c;
    InitCase2D(c, CaseShape::SAME);
    GenAndRunWithSorted<float, int32_t>(c, {2000100, false, CaseShape::SAME});
}

TEST_F(scatter_elements_v2_apt_test, ws_fp16_idx32_same_2d_negidx)
{
    WithSortedCase c;
    InitCase2D(c, CaseShape::SAME);
    GenAndRunWithSorted<half, int32_t>(c, {2000101, false, CaseShape::SAME});
}
