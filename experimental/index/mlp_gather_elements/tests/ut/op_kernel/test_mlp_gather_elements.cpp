/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_mlp_gather_elements.cpp
 * \brief MlpGatherElements kernel UT（x86 CPU 仿真，last-dim gather 路径，tilingKey=2）
 *
 * kernel 入口使用 DTYPE_X 宏，UT 编译时通过 -DDTYPE_X=bfloat16_t 指定（见 tests/ut/op_kernel/CMakeLists.txt）。
 * 对 tilingKey=2，bfloat16_t 与 half 都会实例化 MlpGatherElementsLastDim<half, int32_t>，且 gather 只搬运
 * 2 字节数据，因此本用例用 16bit 位模式作为 x/y 数据，按位精确比对。
 */
#include <unistd.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <iostream>

#include "gtest/gtest.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "mlp_gather_elements_tiling_def.h"
#endif

using namespace std;

extern "C" __global__ __aicore__ void mlp_gather_elements(GM_ADDR x, GM_ADDR index, GM_ADDR y, GM_ADDR workspace,
                                                          GM_ADDR tiling);

namespace {
// 与 op_host/arch22 中 last-dim tiling 保持一致的常量
constexpr uint32_t kUbSize = 180 * 1024 - 10 * 1024; // MAX_UB - RESERVED_UB
constexpr uint32_t kBlockSizeT = 32;
constexpr uint32_t kDoubleTime = 2;
constexpr uint32_t kInt32Dsize = 4;
constexpr uint32_t kInt64Dsize = 8;
constexpr uint32_t kXBytes = 2; // bf16/fp16

inline uint32_t CeilDivU32(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
inline uint32_t CeilAlignU32(uint32_t a, uint32_t b) { return CeilDivU32(a, b) * b; }

// 二维 [M, N] x、[M, K] index，沿最后一维 gather。字段公式对齐 op_host MlpGatherElementsLastDimTiling。
struct GatherTestParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t coreNum;
    std::vector<int32_t> index; // M*K，取值区间 [-N, N)
};
} // namespace

class mlp_gather_elements_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "mlp_gather_elements_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "mlp_gather_elements_test TearDown\n" << endl; }

    static void RunTest(const GatherTestParams& params)
    {
        const uint32_t M = params.M;
        const uint32_t N = params.N;
        const uint32_t K = params.K;
        const uint32_t coreNum = params.coreNum;

        // 对齐尺寸（x 为 2 字节，index 按 8 字节参与 UB 计算，与 host GetDSize 一致）
        const uint32_t xAlignSize = CeilAlignU32(N * kXBytes, kBlockSizeT);
        const uint32_t yAlignSize = CeilAlignU32(K * kXBytes, kBlockSizeT);
        const uint32_t indexAlignSize = CeilAlignU32(K * kInt64Dsize, kBlockSizeT * kDoubleTime);
        const uint32_t perGroupSize = xAlignSize + indexAlignSize + yAlignSize;
        const uint32_t eachCalcLines = kUbSize / perGroupSize;
        const uint32_t xBufferSize = xAlignSize * eachCalcLines;
        const uint32_t indexBufferSize = indexAlignSize * eachCalcLines;
        const uint32_t yBufferSize = yAlignSize * eachCalcLines;

        const uint32_t needUsedCore = std::min(M, coreNum);
        const uint32_t formerCoreRowNum = M / needUsedCore;
        const uint32_t formerCoreNum = M % needUsedCore;

        const size_t xBytes = static_cast<size_t>(M) * N * kXBytes + 64;
        const size_t idxBytes = static_cast<size_t>(M) * K * sizeof(int32_t) + 64;
        const size_t yBytes = static_cast<size_t>(M) * K * kXBytes + 64;
        const size_t wsBytes = 16 * 1024 * 1024 + 4096;

        uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(xBytes);
        uint8_t* idxGM = (uint8_t*)AscendC::GmAlloc(idxBytes);
        uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(yBytes);
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(wsBytes);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(MlpGatherElementsTilingData));

        ASSERT_NE(xGM, nullptr);
        ASSERT_NE(idxGM, nullptr);
        ASSERT_NE(yGM, nullptr);
        ASSERT_NE(workspace, nullptr);
        ASSERT_NE(tiling, nullptr);

        memset(xGM, 0, xBytes);
        memset(idxGM, 0, idxBytes);
        memset(yGM, 0, yBytes);
        memset(workspace, 0, wsBytes);
        memset(tiling, 0, sizeof(MlpGatherElementsTilingData));

        // host 数据：x 用可区分的 16bit 模式，gather 只搬运位模式
        vector<uint16_t> xData(static_cast<size_t>(M) * N);
        for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t j = 0; j < N; ++j) {
                xData[static_cast<size_t>(i) * N + j] = static_cast<uint16_t>((i * N + j + 1) & 0xFFFF);
            }
        }
        vector<int32_t> indexData = params.index;
        ASSERT_EQ(indexData.size(), static_cast<size_t>(M) * K);
        memcpy(xGM, xData.data(), static_cast<size_t>(M) * N * kXBytes);
        memcpy(idxGM, indexData.data(), static_cast<size_t>(M) * K * sizeof(int32_t));

        // 填 tiling（仅 last-dim 字段；布局与 op_host/arch22 镜像一致）
        MlpGatherElementsTilingData* td = reinterpret_cast<MlpGatherElementsTilingData*>(tiling);
        td->lastDimTiling.dimNum = 2;
        td->lastDimTiling.xShape[0] = M;
        td->lastDimTiling.xShape[1] = N;
        td->lastDimTiling.indexShape[0] = M;
        td->lastDimTiling.indexShape[1] = K;
        td->lastDimTiling.xStrideArray[0] = N;
        td->lastDimTiling.xStrideArray[1] = 1;
        td->lastDimTiling.indexStrideArray[0] = K;
        td->lastDimTiling.indexStrideArray[1] = 1;
        td->lastDimTiling.specialDataMove = 0;
        td->lastDimTiling.xSliceNum = 0;
        td->lastDimTiling.indexSliceNum = 0;
        td->lastDimTiling.reservedXSize = 0;
        td->lastDimTiling.reservedIndexSize = 0;
        td->lastDimTiling.indexAxisSizeEqualOne = 0;
        td->lastDimTiling.scalarMode = 0;
        td->lastDimTiling.formerCoreRowNum = formerCoreRowNum;
        td->lastDimTiling.formerCoreNum = formerCoreNum;
        td->lastDimTiling.eachCalculationLines = eachCalcLines;
        td->lastDimTiling.xBufferSize = xBufferSize;
        td->lastDimTiling.indexBufferSize = indexBufferSize;
        td->lastDimTiling.yBufferSize = yBufferSize;
        td->lastDimTiling.maskBufferSize = 0;
        td->lastDimTiling.scalarModeLength = 0;
        td->lastDimTiling.dataMoveUBStride = 0;

        ICPU_SET_TILING_KEY(2);
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(mlp_gather_elements, needUsedCore, xGM, idxGM, yGM, workspace, tiling);

        // golden：y[i][j] = x[i][norm(index[i][j])]，norm 将负索引按模 N 归一
        vector<uint16_t> golden(static_cast<size_t>(M) * K, 0);
        for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t j = 0; j < K; ++j) {
                int32_t v = indexData[static_cast<size_t>(i) * K + j];
                if (v < 0) {
                    v += static_cast<int32_t>(N);
                }
                golden[static_cast<size_t>(i) * K + j] = xData[static_cast<size_t>(i) * N + static_cast<size_t>(v)];
            }
        }

        vector<uint16_t> result(static_cast<size_t>(M) * K, 0);
        memcpy(result.data(), yGM, static_cast<size_t>(M) * K * kXBytes);
        for (size_t i = 0; i < result.size(); ++i) {
            EXPECT_EQ(result[i], golden[i]) << "y index: " << i;
        }

        AscendC::GmFree(tiling);
        AscendC::GmFree(workspace);
        AscendC::GmFree(yGM);
        AscendC::GmFree(idxGM);
        AscendC::GmFree(xGM);
    }

    static std::vector<int32_t> MakeIndex(uint32_t M, uint32_t K, uint32_t N, int mode)
    {
        std::vector<int32_t> idx(static_cast<size_t>(M) * K);
        for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t j = 0; j < K; ++j) {
                uint32_t pos = static_cast<uint32_t>(i * 7 + j * 5 + mode);
                int32_t v = static_cast<int32_t>(pos % N);
                // mode==3 时交错注入负索引，覆盖 DoNegativeIndices 路径
                if (mode == 3 && ((i + j) % 4 == 0)) {
                    v = -static_cast<int32_t>((pos % N) + 1);
                    if (v < -static_cast<int32_t>(N)) {
                        v = -static_cast<int32_t>(N);
                    }
                }
                idx[static_cast<size_t>(i) * K + j] = v;
            }
        }
        return idx;
    }
};

// 单核，单行
TEST_F(mlp_gather_elements_test, mlp_gather_elements_last_dim_single_core)
{
    GatherTestParams params;
    params.M = 1;
    params.N = 32;
    params.K = 16;
    params.coreNum = 1;
    params.index = MakeIndex(params.M, params.K, params.N, 0);
    RunTest(params);
}

// 多核，行数被核数整除
TEST_F(mlp_gather_elements_test, mlp_gather_elements_last_dim_multi_core)
{
    GatherTestParams params;
    params.M = 4;
    params.N = 32;
    params.K = 16;
    params.coreNum = 2;
    params.index = MakeIndex(params.M, params.K, params.N, 1);
    RunTest(params);
}

// 多核，行数不能被核数整除（former/tail 分核）
TEST_F(mlp_gather_elements_test, mlp_gather_elements_last_dim_multi_core_tail)
{
    GatherTestParams params;
    params.M = 5;
    params.N = 32;
    params.K = 16;
    params.coreNum = 2;
    params.index = MakeIndex(params.M, params.K, params.N, 2);
    RunTest(params);
}

// 含负索引，覆盖负索引按模 N 归一
TEST_F(mlp_gather_elements_test, mlp_gather_elements_last_dim_negative_index)
{
    GatherTestParams params;
    params.M = 3;
    params.N = 64;
    params.K = 16;
    params.coreNum = 1;
    params.index = MakeIndex(params.M, params.K, params.N, 3);
    RunTest(params);
}
