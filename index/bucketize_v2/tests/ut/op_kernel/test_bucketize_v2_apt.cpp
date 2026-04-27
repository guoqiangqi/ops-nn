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
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cstring>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "../../../op_kernel/bucketize_v2_apt.cpp"
#include "../../../op_kernel/arch35/bucketize_v2_struct.h"

using namespace std;

class bucketize_v2_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "bucketize_v2_test SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "bucketize_v2_test TearDown" << endl;
    }

    template <typename X_T, typename B_T, typename Y_T, bool RIGHT>
    void RunKernelAndCheck(const vector<X_T>& xData, const vector<B_T>& boundData,
                           const vector<Y_T>& expected, const string& caseDesc)
    {
        uint32_t dataLen = static_cast<uint32_t>(xData.size());
        size_t inputByteSize = dataLen * sizeof(X_T);
        size_t boundByteSize = boundData.size() * sizeof(B_T);
        size_t outputByteSize = dataLen * sizeof(Y_T);

        uint8_t* xBuf = (uint8_t*)AscendC::GmAlloc(inputByteSize);
        uint8_t* boundBuf = (uint8_t*)AscendC::GmAlloc(boundByteSize);
        uint8_t* yBuf = (uint8_t*)AscendC::GmAlloc(outputByteSize);
        memset(yBuf, 0xFF, outputByteSize);

        memcpy(xBuf, xData.data(), inputByteSize);
        memcpy(boundBuf, boundData.data(), boundByteSize);

        size_t workspaceSize = 16 * 1024 * 1024;
        size_t tilingDataSize = sizeof(BucketizeV2FullLoadTilingData);
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

        uint64_t tilingKey = (RIGHT ? 1 : 0) * 4 + 1;
        uint32_t blockDim = 1;

        BucketizeV2FullLoadTilingData* td = reinterpret_cast<BucketizeV2FullLoadTilingData*>(tiling);
        td->usedCoreNum = 1;
        td->blockFactor = dataLen;
        td->blockTail = dataLen;
        td->ubFactor = dataLen;
        td->boundBufSize = boundByteSize;
        td->inUbSize = dataLen * sizeof(X_T) * 2;
        td->outUbSize = dataLen * sizeof(Y_T) * 2;
        td->boundSize = static_cast<uint32_t>(boundData.size());
        td->maxIter = static_cast<uint16_t>(boundData.size());

        ICPU_SET_TILING_KEY(tilingKey);
        AscendC::SetKernelMode(KernelMode::AIV_MODE);

        auto KernelFn = [](GM_ADDR x, GM_ADDR boundaries, GM_ADDR y,
                           GM_ADDR workspace, GM_ADDR tiling) {
            ::bucketize_v2<1, RIGHT>(x, boundaries, y, workspace, tiling);
        };
        ICPU_RUN_KF(KernelFn, blockDim, xBuf, boundBuf, yBuf, workspace, tiling);

        Y_T* yArr = reinterpret_cast<Y_T*>(yBuf);
        vector<Y_T> actual(yArr, yArr + dataLen);

        bool pass = (actual == expected);
        if (!pass) {
            cout << "  FAILED: " << caseDesc << endl;
            for (uint32_t i = 0; i < dataLen; i++) {
                cout << "    [" << i << "] expected=" << expected[i]
                     << " actual=" << actual[i];
                if (actual[i] != expected[i]) cout << "  <-- DIFF";
                cout << endl;
            }
        } else {
            cout << "  PASSED: " << caseDesc << endl;
        }

        AscendC::GmFree((void*)xBuf);
        AscendC::GmFree((void*)boundBuf);
        AscendC::GmFree((void*)yBuf);
        AscendC::GmFree((void*)workspace);
        AscendC::GmFree((void*)tiling);

        ASSERT_TRUE(pass) << caseDesc;
    }
};

// ==========================================================
// int32 边界值测试 (boundaries=[0,10,100,200])
// ==========================================================

TEST_F(bucketize_v2_test, test_int32_boundary_right_false)
{
    vector<int32_t> x        = {-5, 50, 150, 10, 5, 100};
    vector<int32_t> boundaries = {0, 10, 100, 200};

    // bisect_left: first boundaries[i] >= x
    vector<int32_t> expected = {0, 2, 3, 1, 1, 2};

    RunKernelAndCheck<int32_t, int32_t, int32_t, false>(
        x, boundaries, expected, "int32 boundary right=false");
}

TEST_F(bucketize_v2_test, test_int32_boundary_right_true)
{
    vector<int32_t> x        = {-5, 50, 150, 10, 5, 100};
    vector<int32_t> boundaries = {0, 10, 100, 200};

    // bisect_right: first boundaries[i] > x
    vector<int32_t> expected = {0, 2, 3, 2, 1, 3};

    RunKernelAndCheck<int32_t, int32_t, int32_t, true>(
        x, boundaries, expected, "int32 boundary right=true");
}

// ==========================================================
// int32 全部小于边界 / 全部大于边界 测试
// ==========================================================

TEST_F(bucketize_v2_test, test_int32_all_less_than_boundary)
{
    vector<int32_t> x         = {-100, -50, -1};
    vector<int32_t> boundaries = {0, 10, 100};

    // 所有 x < b₀ → 输出 0 (right=false, left open: x <= b₀ → yes)
    vector<int32_t> expected_false = {0, 0, 0};
    RunKernelAndCheck<int32_t, int32_t, int32_t, false>(
        x, boundaries, expected_false, "int32 all-less right=false");

    // 所有 x < b₀ → 输出 0 (right=true, left closed: x < b₀ → yes)
    vector<int32_t> expected_true = {0, 0, 0};
    RunKernelAndCheck<int32_t, int32_t, int32_t, true>(
        x, boundaries, expected_true, "int32 all-less right=true");
}

TEST_F(bucketize_v2_test, test_int32_all_greater_than_boundary)
{
    vector<int32_t> x         = {200, 500, 999};
    vector<int32_t> boundaries = {0, 10, 100};

    // 所有 x > b₂ → 输出 3 (len(boundaries))
    vector<int32_t> expected_false = {3, 3, 3};
    RunKernelAndCheck<int32_t, int32_t, int32_t, false>(
        x, boundaries, expected_false, "int32 all-greater right=false");

    vector<int32_t> expected_true = {3, 3, 3};
    RunKernelAndCheck<int32_t, int32_t, int32_t, true>(
        x, boundaries, expected_true, "int32 all-greater right=true");
}

// ==========================================================
// int32 精确等于边界值测试 (验证 right 语义核心差异)
// ==========================================================

TEST_F(bucketize_v2_test, test_int32_exact_boundary_match)
{
    vector<int32_t> x         = {0, 10, 100};
    vector<int32_t> boundaries = {0, 10, 100};

    // right=false (左开右闭): b₀=0 < x=0 不成立 → 首个满足 bᵢ₋₁ < x ≤ bᵢ 的是 i=0 (x ≤ 0)
    // 实际: x ≤ b₀ → 输出 0, x=10 → 1 < 10 ≤ 10 → 输出 1, x=100 → 10 < 100 ≤ 100 → 输出 2
    // Wait, let me re-check.
    // right=false: b[i-1] < x <= b[i]
    // For x=0: no b[-1], so condition is x <= b[0] → 0 <= 0 → true → index 0
    // For x=10: b[0]=0 < 10 <= b[1]=10 → true → index 1
    // For x=100: b[1]=10 < 100 <= b[2]=100 → true → index 2
    vector<int32_t> expected_false = {0, 1, 2};
    RunKernelAndCheck<int32_t, int32_t, int32_t, false>(
        x, boundaries, expected_false, "int32 exact-match right=false");

    // right=true (左闭右开): b[i-1] <= x < b[i]
    // For x=0: b[0]=0 <= 0 < b[1]=10 → true → index 1
    // For x=10: b[1]=10 <= 10 < b[2]=100 → true → index 2
    // For x=100: b[2]=100 <= 100 < (none) → since x ≥ b₂ and no b₃, output=3=len(boundaries)
    vector<int32_t> expected_true = {1, 2, 3};
    RunKernelAndCheck<int32_t, int32_t, int32_t, true>(
        x, boundaries, expected_true, "int32 exact-match right=true");
}

// ==========================================================
// fp32 随机数据测试 (保持与 gen_data.py case0/case1 一致)
// ==========================================================

TEST_F(bucketize_v2_test, test_fp32_right_false)
{
    system("cp -r ../../../../index/bucketize_v2/tests/ut/op_kernel/bucketize_v2_data ./");
    system("chmod -R 755 ./bucketize_v2_data/");
    system("cd ./bucketize_v2_data/ && rm -rf ./*bin");
    system("cd ./bucketize_v2_data/ && python3 gen_data.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    size_t inputByteSize = 2048 * sizeof(float);
    size_t outputByteSize = 2048 * sizeof(int32_t);
    size_t boundByteSize = 512 * sizeof(float);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* boundaries = (uint8_t*)AscendC::GmAlloc(boundByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);

    ReadFile(path + "/bucketize_v2_data/input_x.bin", inputByteSize, x, inputByteSize);
    ReadFile(path + "/bucketize_v2_data/input_boundaries.bin", boundByteSize, boundaries, boundByteSize);

    uint64_t tilingKey = 1;
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingDataSize = sizeof(BucketizeV2FullLoadTilingData);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    BucketizeV2FullLoadTilingData* td = reinterpret_cast<BucketizeV2FullLoadTilingData*>(tiling);
    td->usedCoreNum = 1;
    td->blockFactor = 2048;
    td->blockTail = 2048;
    td->ubFactor = 15648;
    td->boundBufSize = 2048;
    td->inUbSize = 62720;
    td->outUbSize = 62976;
    td->boundSize = 512;
    td->maxIter = 10;

    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR x, GM_ADDR boundaries, GM_ADDR y,
                       GM_ADDR workspace, GM_ADDR tiling) {
        ::bucketize_v2<1, false>(x, boundaries, y, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, 1, x, boundaries, y, workspace, tiling);

    WriteFile(path + "/bucketize_v2_data/res_output.bin", y, outputByteSize);

    int ret = system(("cd " + path + "/bucketize_v2_data && python3 compare_data.py int32").c_str());
    cout << "compare exit = " << ret << endl;
    ASSERT_EQ(ret, 0);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)boundaries);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    free(path_);
}

TEST_F(bucketize_v2_test, test_fp32_right_true)
{
    system("cp -r ../../../../index/bucketize_v2/tests/ut/op_kernel/bucketize_v2_data ./");
    system("chmod -R 755 ./bucketize_v2_data/");
    system("cd ./bucketize_v2_data/ && rm -rf ./*bin");
    system("cd ./bucketize_v2_data/ && python3 gen_data.py case1");

    char* path_ = get_current_dir_name();
    string path(path_);

    size_t inputByteSize = 2048 * sizeof(float);
    size_t outputByteSize = 2048 * sizeof(int32_t);
    size_t boundByteSize = 512 * sizeof(float);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* boundaries = (uint8_t*)AscendC::GmAlloc(boundByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);

    ReadFile(path + "/bucketize_v2_data/input_x.bin", inputByteSize, x, inputByteSize);
    ReadFile(path + "/bucketize_v2_data/input_boundaries.bin", boundByteSize, boundaries, boundByteSize);

    uint64_t tilingKey = 5;
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingDataSize = sizeof(BucketizeV2FullLoadTilingData);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    BucketizeV2FullLoadTilingData* td = reinterpret_cast<BucketizeV2FullLoadTilingData*>(tiling);
    td->usedCoreNum = 1;
    td->blockFactor = 2048;
    td->blockTail = 2048;
    td->ubFactor = 15648;
    td->boundBufSize = 2048;
    td->inUbSize = 62720;
    td->outUbSize = 62976;
    td->boundSize = 512;
    td->maxIter = 10;

    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR x, GM_ADDR boundaries, GM_ADDR y,
                       GM_ADDR workspace, GM_ADDR tiling) {
        ::bucketize_v2<1, true>(x, boundaries, y, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, 1, x, boundaries, y, workspace, tiling);

    WriteFile(path + "/bucketize_v2_data/res_output.bin", y, outputByteSize);

    int ret = system(("cd " + path + "/bucketize_v2_data && python3 compare_data.py int32").c_str());
    cout << "compare exit = " << ret << endl;
    ASSERT_EQ(ret, 0);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)boundaries);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    free(path_);
}
