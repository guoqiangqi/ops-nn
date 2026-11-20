/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif
#include "../../../op_kernel/scatter_update.cpp"
#include "../../../op_kernel/scatter_update_tiling_data.h"
#include <cstdint>

using namespace std;

namespace {
// 形状构造照搬已合入主干的官方 ST 基准 index/scatter/tests/st/atk_aclnnInplaceScatterUpdate.json：
// data {1,7,1,7} 四维，indices {1} 一维（索引值 0），updates {1,7,1,7} 与 data 维度数量和大小一致，axis=-2
// axis=-2 即第 2 维（大小为 1），flatten 后：pre = 1*7 = 7，axis = 1，post = 7
constexpr uint32_t DATA_PRE = 7;
constexpr uint32_t DATA_AXIS = 1;
constexpr uint32_t DATA_POST = 7;
constexpr uint32_t IDX_LEN = 1;
constexpr int64_t INDEX_VALUE = 0;
constexpr uint32_t TOTAL = DATA_PRE * DATA_AXIS * DATA_POST; // 49
constexpr uint32_t UPDATES_TOTAL = DATA_PRE * IDX_LEN * DATA_POST;
constexpr float SENTINEL = -123456.0f; // 哨兵魔数，验证无越界写

void FillTiling(ScatterUpdateTilingData* tiling, uint32_t usedCores)
{
    tiling->dataPreDim = DATA_PRE;
    tiling->dataAxisDim = DATA_AXIS;
    tiling->dataPostDim = DATA_POST;
    tiling->idxLen = IDX_LEN;
    tiling->usedCores = usedCores;
    tiling->tileSize = DATA_POST;
}

void InitInputs(float* dataHost, float* updatesHost, int64_t* indicesHost, int64_t indexValue)
{
    for (uint32_t i = 0; i < TOTAL; ++i) {
        dataHost[i] = float(i);
    }
    for (uint32_t i = 0; i < UPDATES_TOTAL; ++i) {
        updatesHost[i] = float(i) + 100.0f; // 与 data 初值不同，out==data 会立刻暴露
    }
    indicesHost[0] = indexValue;
}

// 期望输出：updates 命中行 = updates 值；updates 未覆盖的输出元素 = 原 data 值
void CheckOutput(const float* outHost, const float* dataHost, const float* updatesHost, const char* what)
{
    for (uint32_t pre = 0; pre < DATA_PRE; ++pre) {
        for (uint32_t axis = 0; axis < DATA_AXIS; ++axis) {
            for (uint32_t post = 0; post < DATA_POST; ++post) {
                uint32_t outOffset = ((pre * DATA_AXIS) + axis) * DATA_POST + post;
                uint32_t updOffset = pre * IDX_LEN * DATA_POST + post;
                float expect = (axis == INDEX_VALUE) ? updatesHost[updOffset] : dataHost[outOffset];
                EXPECT_EQ(outHost[outOffset], expect) << what << " pre=" << pre << " post=" << post;
            }
        }
    }
}
} // namespace

class scatter_update_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "scatter_update_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "scatter_update_test TearDown\n" << endl; }
};

// 单核功能用例：updates 49 元素按 pre 区分；断言命中行 = updates、其余 = 原 data
TEST_F(scatter_update_test, test_copy_then_scatter)
{
    size_t dataByteSize = TOTAL * sizeof(float);
    size_t tiling_data_size = sizeof(ScatterUpdateTilingData);
    uint32_t blockDim = 1;

    uint8_t* data = (uint8_t*)AscendC::GmAlloc(dataByteSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(IDX_LEN * sizeof(int64_t));
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(UPDATES_TOTAL * sizeof(float));
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(dataByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    ScatterUpdateTilingData* tilingDatafromBin = reinterpret_cast<ScatterUpdateTilingData*>(tiling);
    FillTiling(tilingDatafromBin, blockDim);

    float* dataHost = reinterpret_cast<float*>(data);
    float* updatesHost = reinterpret_cast<float*>(updates);
    int64_t* indicesHost = reinterpret_cast<int64_t*>(indices);
    InitInputs(dataHost, updatesHost, indicesHost, INDEX_VALUE);

    auto scatterUpdateKernel = [](GM_ADDR d, GM_ADDR idx, GM_ADDR upd, GM_ADDR o, GM_ADDR ws, GM_ADDR t) {
        ::scatter_update(d, idx, upd, o, ws, t);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatterUpdateKernel, blockDim, data, indices, updates, out, workspace, tiling);

    CheckOutput(reinterpret_cast<float*>(out), dataHost, updatesHost, "single-core");

    AscendC::GmFree(data);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(out);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// 多核回归：blockDim>1，CopyAll 按 tile 分核、Scatter 按 updates 行分核，owner 不同；
// SyncAll 保证阶段依赖，断言任意核间时序下 out 都不被未更新内容覆盖
TEST_F(scatter_update_test, test_multicore_copy_then_scatter)
{
    size_t dataByteSize = TOTAL * sizeof(float);
    size_t tiling_data_size = sizeof(ScatterUpdateTilingData);
    uint32_t blockDim = 4; // >1，跨 owner 映射

    uint8_t* data = (uint8_t*)AscendC::GmAlloc(dataByteSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(IDX_LEN * sizeof(int64_t));
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(UPDATES_TOTAL * sizeof(float));
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(dataByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    ScatterUpdateTilingData* tilingDatafromBin = reinterpret_cast<ScatterUpdateTilingData*>(tiling);
    FillTiling(tilingDatafromBin, blockDim);

    float* dataHost = reinterpret_cast<float*>(data);
    float* updatesHost = reinterpret_cast<float*>(updates);
    int64_t* indicesHost = reinterpret_cast<int64_t*>(indices);
    InitInputs(dataHost, updatesHost, indicesHost, INDEX_VALUE);

    auto scatterUpdateKernel = [](GM_ADDR d, GM_ADDR idx, GM_ADDR upd, GM_ADDR o, GM_ADDR ws, GM_ADDR t) {
        ::scatter_update(d, idx, upd, o, ws, t);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatterUpdateKernel, blockDim, data, indices, updates, out, workspace, tiling);

    CheckOutput(reinterpret_cast<float*>(out), dataHost, updatesHost, "multicore");

    AscendC::GmFree(data);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(out);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// 越界边界用例：indices 越界（== axisDim 与 < -axisDim）时必须零写入；
// out 两侧放哨兵，验证无越界写破坏相邻内存
TEST_F(scatter_update_test, test_oob_index_zero_write)
{
    size_t dataByteSize = TOTAL * sizeof(float);
    size_t tiling_data_size = sizeof(ScatterUpdateTilingData);
    constexpr uint32_t SENTINEL_NUM = 8; // out 两侧各 8 个 float 哨兵
    uint32_t blockDim = 1;

    uint8_t* data = (uint8_t*)AscendC::GmAlloc(dataByteSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(IDX_LEN * sizeof(int64_t));
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(UPDATES_TOTAL * sizeof(float));
    // out 前后各留哨兵区
    uint8_t* outBuf = (uint8_t*)AscendC::GmAlloc((TOTAL + 2 * SENTINEL_NUM) * sizeof(float));
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    ScatterUpdateTilingData* tilingDatafromBin = reinterpret_cast<ScatterUpdateTilingData*>(tiling);
    FillTiling(tilingDatafromBin, blockDim);

    float* dataHost = reinterpret_cast<float*>(data);
    float* updatesHost = reinterpret_cast<float*>(updates);
    int64_t* indicesHost = reinterpret_cast<int64_t*>(indices);
    InitInputs(dataHost, updatesHost, indicesHost, INDEX_VALUE);

    float* outHost = reinterpret_cast<float*>(outBuf);
    float* outRegion = outHost + SENTINEL_NUM; // 实际 out 起始
    for (uint32_t i = 0; i < SENTINEL_NUM; ++i) {
        outHost[i] = SENTINEL;                        // 前哨兵
        outHost[SENTINEL_NUM + TOTAL + i] = SENTINEL; // 后哨兵
    }
    // 越界索引：DATA_AXIS=1，越界值 1（== axisDim）；先跑正向越界
    indicesHost[0] = static_cast<int64_t>(DATA_AXIS);

    auto scatterUpdateKernel = [](GM_ADDR d, GM_ADDR idx, GM_ADDR upd, GM_ADDR o, GM_ADDR ws, GM_ADDR t) {
        ::scatter_update(d, idx, upd, o, ws, t);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatterUpdateKernel, blockDim, data, indices, updates, reinterpret_cast<uint8_t*>(outRegion), workspace,
                tiling);

    // 零写入：out 与原 data 相同，哨兵原样
    for (uint32_t i = 0; i < TOTAL; ++i) {
        EXPECT_EQ(outRegion[i], dataHost[i]) << "oob+ i=" << i;
    }
    for (uint32_t i = 0; i < SENTINEL_NUM; ++i) {
        EXPECT_EQ(outHost[i], SENTINEL) << "front sentinel " << i;
        EXPECT_EQ(outHost[SENTINEL_NUM + TOTAL + i], SENTINEL) << "back sentinel " << i;
    }

    // 负向越界：idx < -axisDim，同样零写入
    indicesHost[0] = -static_cast<int64_t>(DATA_AXIS) - 1;
    ICPU_RUN_KF(scatterUpdateKernel, blockDim, data, indices, updates, reinterpret_cast<uint8_t*>(outRegion), workspace,
                tiling);
    for (uint32_t i = 0; i < TOTAL; ++i) {
        EXPECT_EQ(outRegion[i], dataHost[i]) << "oob- i=" << i;
    }
    for (uint32_t i = 0; i < SENTINEL_NUM; ++i) {
        EXPECT_EQ(outHost[i], SENTINEL) << "front sentinel " << i;
        EXPECT_EQ(outHost[SENTINEL_NUM + TOTAL + i], SENTINEL) << "back sentinel " << i;
    }

    AscendC::GmFree(data);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(outBuf);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
