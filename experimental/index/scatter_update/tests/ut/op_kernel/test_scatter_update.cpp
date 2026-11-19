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
// 形状构造照搬 aclnnInplaceScatterUpdate examples 的用例：
// data {1,1,2,8} 四维，indices {1} 一维，updates {1,1,1,8} 与 data 同维数、axis 维大小等于 indices 长度
constexpr uint32_t DATA_PRE = 1;
constexpr uint32_t DATA_AXIS = 2;
constexpr uint32_t DATA_POST = 8;
constexpr uint32_t IDX_LEN = 1;
constexpr int64_t INDEX_VALUE = 1; // data 的 axis=2 维上第 1 行被 updates 替换

void FillTiling(ScatterUpdateTilingData* tiling, uint32_t schMode)
{
    tiling->dataPreDim = DATA_PRE;
    tiling->dataAxisDim = DATA_AXIS;
    tiling->dataPostDim = DATA_POST;
    tiling->idxLen = IDX_LEN;
    tiling->usedCores = 1;
    tiling->tileSize = DATA_POST;
    tiling->schMode = schMode;
}
} // namespace

class scatter_update_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "scatter_update_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "scatter_update_test TearDown\n" << endl; }
};

// 双模式各跑一个用例：data 的 axis 维上被 indices 命中的行替换为 updates 行，其余行保持 data 原值
TEST_F(scatter_update_test, test_mode_0)
{
    constexpr uint32_t TOTAL = DATA_PRE * DATA_AXIS * DATA_POST;
    size_t dataByteSize = TOTAL * sizeof(float);
    size_t tiling_data_size = sizeof(ScatterUpdateTilingData);
    uint32_t blockDim = 1;

    uint8_t* data = (uint8_t*)AscendC::GmAlloc(dataByteSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(IDX_LEN * sizeof(int64_t));
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(IDX_LEN * DATA_POST * sizeof(float));
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(dataByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    ScatterUpdateTilingData* tilingDatafromBin = reinterpret_cast<ScatterUpdateTilingData*>(tiling);
    FillTiling(tilingDatafromBin, 0);

    float* dataHost = reinterpret_cast<float*>(data);
    float* updatesHost = reinterpret_cast<float*>(updates);
    int64_t* indicesHost = reinterpret_cast<int64_t*>(indices);
    for (uint32_t i = 0; i < TOTAL; ++i) {
        dataHost[i] = float(i);
    }
    for (uint32_t i = 0; i < IDX_LEN * DATA_POST; ++i) {
        updatesHost[i] = float(i) + 100.0f;
    }
    indicesHost[0] = INDEX_VALUE;

    auto scatterUpdateKernel = [](GM_ADDR d, GM_ADDR idx, GM_ADDR upd, GM_ADDR o, GM_ADDR ws, GM_ADDR t) {
        ::scatter_update(d, idx, upd, o, ws, t);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatterUpdateKernel, blockDim, data, indices, updates, out, workspace, tiling);

    // 校验：axis 维上被 indices 命中的行 = updates 行，未命中行 = data 行
    float* outHost = reinterpret_cast<float*>(out);
    for (uint32_t pre = 0; pre < DATA_PRE; ++pre) {
        for (uint32_t axis = 0; axis < DATA_AXIS; ++axis) {
            bool hit = (axis == INDEX_VALUE);
            for (uint32_t post = 0; post < DATA_POST; ++post) {
                uint32_t dataOffset = ((pre * DATA_AXIS) + axis) * DATA_POST + post;
                uint32_t expect;
                if (hit) {
                    // updates[pre, 0, post]
                    expect = float(pre * IDX_LEN * DATA_POST + post) + 100.0f;
                } else {
                    expect = float(dataOffset);
                }
                EXPECT_EQ(outHost[dataOffset], expect)
                    << "pre=" << pre << " axis=" << axis << " post=" << post;
            }
        }
    }

    AscendC::GmFree(data);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(out);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(scatter_update_test, test_mode_1)
{
    constexpr uint32_t TOTAL = DATA_PRE * DATA_AXIS * DATA_POST;
    size_t dataByteSize = TOTAL * sizeof(float);
    size_t tiling_data_size = sizeof(ScatterUpdateTilingData);
    uint32_t blockDim = 1;

    uint8_t* data = (uint8_t*)AscendC::GmAlloc(dataByteSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(IDX_LEN * sizeof(int64_t));
    uint8_t* updates = (uint8_t*)AscendC::GmAlloc(IDX_LEN * DATA_POST * sizeof(float));
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(dataByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    ScatterUpdateTilingData* tilingDatafromBin = reinterpret_cast<ScatterUpdateTilingData*>(tiling);
    FillTiling(tilingDatafromBin, 1);

    float* dataHost = reinterpret_cast<float*>(data);
    float* updatesHost = reinterpret_cast<float*>(updates);
    int64_t* indicesHost = reinterpret_cast<int64_t*>(indices);
    for (uint32_t i = 0; i < TOTAL; ++i) {
        dataHost[i] = float(i);
    }
    for (uint32_t i = 0; i < IDX_LEN * DATA_POST; ++i) {
        updatesHost[i] = float(i) + 100.0f;
    }
    indicesHost[0] = INDEX_VALUE;

    auto scatterUpdateKernel = [](GM_ADDR d, GM_ADDR idx, GM_ADDR upd, GM_ADDR o, GM_ADDR ws, GM_ADDR t) {
        ::scatter_update(d, idx, upd, o, ws, t);
    };

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatterUpdateKernel, blockDim, data, indices, updates, out, workspace, tiling);

    float* outHost = reinterpret_cast<float*>(out);
    for (uint32_t pre = 0; pre < DATA_PRE; ++pre) {
        for (uint32_t axis = 0; axis < DATA_AXIS; ++axis) {
            bool hit = (axis == INDEX_VALUE);
            for (uint32_t post = 0; post < DATA_POST; ++post) {
                uint32_t dataOffset = ((pre * DATA_AXIS) + axis) * DATA_POST + post;
                uint32_t expect;
                if (hit) {
                    expect = float(pre * IDX_LEN * DATA_POST + post) + 100.0f;
                } else {
                    expect = float(dataOffset);
                }
                EXPECT_EQ(outHost[dataOffset], expect)
                    << "pre=" << pre << " axis=" << axis << " post=" << post;
            }
        }
    }

    AscendC::GmFree(data);
    AscendC::GmFree(indices);
    AscendC::GmFree(updates);
    AscendC::GmFree(out);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
