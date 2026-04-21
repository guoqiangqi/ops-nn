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
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <vector>

#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "adaptive_avg_pool2d_tiling_def.h"

#define __CCE_AICORE__ 220
#include "../../../op_kernel/adaptive_avg_pool2d_apt.cpp"

using namespace std;
using namespace AdaptiveAvgPool2dOp;

using KernelFunc = void (*)(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

__global__ __aicore__ void adaptive_avg_pool2d_big_kernel_ut(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    adaptive_avg_pool2d<TPL_BIG_KERNEL, TPL_INT32_UINT32>(x, y, workspace, tiling);
}

__global__ __aicore__ void adaptive_avg_pool2d_big_kernel_multi_copy_ut(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    adaptive_avg_pool2d<TPL_BIG_KERNEL_MULTI_COPY, TPL_INT32_UINT32>(x, y, workspace, tiling);
}

namespace {
constexpr int64_t kCoreNum = 64;
constexpr int64_t kUbSize = 245760;
constexpr int64_t kUbBlockBytes = 32;
constexpr int64_t kVRegBytes = 256;
constexpr int64_t kBufferNum = 2;
constexpr int64_t kFp16Bytes = 2;
constexpr int64_t kFp32Bytes = 4;
constexpr int64_t kUbMaxIndicesUseCount = 1024;
constexpr int64_t kStoreAddSize = 1024;
constexpr int64_t kMetadataSingleBufferBytes = 256;
constexpr uint64_t kBigKernelTilingKey = 1;
constexpr uint64_t kBigKernelMultiCopyTilingKey = 3;

inline int64_t CeilDiv(int64_t dividend, int64_t divisor)
{
    return (dividend + divisor - 1) / divisor;
}

inline int64_t CeilAlign(int64_t value, int64_t align)
{
    return CeilDiv(value, align) * align;
}

inline int64_t FloorAlign(int64_t value, int64_t align)
{
    return (value / align) * align;
}

inline int64_t GetShapeSize(const vector<int64_t> &shape)
{
    return std::accumulate(shape.begin(), shape.end(), 1LL, std::multiplies<int64_t>());
}

void PrintShape(const string &name, const vector<int64_t> &shape)
{
    cout << "[UT][SHAPE] " << name << "=[";
    for (size_t i = 0; i < shape.size(); ++i) {
        cout << shape[i];
        if (i + 1 < shape.size()) {
            cout << ", ";
        }
    }
    cout << "]" << endl;
}

void PrintTilingSummary(const AdaptivePool2dBigKernelTilingData &tiling)
{
    cout << "[UT][TILING][BIG_KERNEL] "
         << "nc=" << tiling.nc
         << ", hInDim=" << tiling.hInDim
         << ", wInDim=" << tiling.wInDim
         << ", hOutDim=" << tiling.hOutDim
         << ", wOutDim=" << tiling.wOutDim
         << ", blockFactor=" << tiling.blockFactor
         << ", blockTail=" << tiling.blockTail
         << ", totalIdx=" << tiling.totalIdx
         << ", coreNums=" << tiling.coreNums
         << ", maxCount=" << tiling.maxCount
         << ", batchCount=" << tiling.batchCount << endl;
}

void PrintTilingSummary(const AdaptivePool2dBigKernelMultiCopyTilingData &tiling)
{
    cout << "[UT][TILING][BIG_KERNEL_MULTI_COPY] "
         << "nc=" << tiling.nc
         << ", hInDim=" << tiling.hInDim
         << ", wInDim=" << tiling.wInDim
         << ", hOutDim=" << tiling.hOutDim
         << ", wOutDim=" << tiling.wOutDim
         << ", ncInner=" << tiling.ncInner
         << ", ncOuter=" << tiling.ncOuter
         << ", ncTail=" << tiling.ncTail
         << ", hInner=" << tiling.hInner
         << ", hOuter=" << tiling.hOuter
         << ", hTail=" << tiling.hTail
         << ", wInner=" << tiling.wInner
         << ", wOuter=" << tiling.wOuter
         << ", wTail=" << tiling.wTail
         << ", totalBaseBlockNum=" << tiling.totalBaseBlockNum
         << ", normalCoreProcessNum=" << tiling.normalCoreProcessNum
         << ", usedCoreNum=" << tiling.usedCoreNum
         << ", tailCoreProcessNum=" << tiling.tailCoreProcessNum
         << ", inputBufferBytes=" << tiling.inputBufferBytes
         << ", outputBufferBytes=" << tiling.outputBufferBytes
         << ", metadataBufferBytes=" << tiling.metadataBufferBytes << endl;
}

AdaptivePool2dBigKernelTilingData BuildBigKernelTiling(
    const array<int64_t, 4> &inputShape, const array<int64_t, 2> &outputSize)
{
    AdaptivePool2dBigKernelTilingData tiling = {};
    tiling.nc = inputShape[0] * inputShape[1];
    tiling.hInDim = inputShape[2];
    tiling.wInDim = inputShape[3];
    tiling.hOutDim = outputSize[0];
    tiling.wOutDim = outputSize[1];
    tiling.totalIdx = tiling.nc * tiling.hOutDim * tiling.wOutDim;
    tiling.blockFactor = tiling.totalIdx / kCoreNum;
    tiling.blockTail = tiling.totalIdx % kCoreNum;
    tiling.coreNums = tiling.blockFactor == 0 ? tiling.totalIdx : kCoreNum;

    const int64_t ubAvailable = kUbSize - kFp16Bytes * kUbMaxIndicesUseCount - kFp32Bytes * kStoreAddSize;
    const int64_t defaultMaxSize = FloorAlign(ubAvailable / kBufferNum, kVRegBytes);
    tiling.maxCount = defaultMaxSize / kFp32Bytes;
    const int64_t kernelMaxH = CeilDiv(tiling.hInDim, tiling.hOutDim);
    const int64_t kernelMaxW = CeilDiv(tiling.wInDim, tiling.wOutDim);
    tiling.batchCount = tiling.maxCount / (kernelMaxH * kernelMaxW);
    return tiling;
}

AdaptivePool2dBigKernelMultiCopyTilingData BuildMultiCopyTiling(
    const array<int64_t, 4> &inputShape, const array<int64_t, 2> &outputSize,
    int64_t ncInner, int64_t hInner, int64_t wInner)
{
    AdaptivePool2dBigKernelMultiCopyTilingData tiling = {};
    const int64_t nc = inputShape[0] * inputShape[1];
    const int64_t hIn = inputShape[2];
    const int64_t wIn = inputShape[3];
    const int64_t hOut = outputSize[0];
    const int64_t wOut = outputSize[1];
    const int64_t kernelMaxH = CeilDiv(hIn, hOut);
    const int64_t kernelMaxW = CeilDiv(wIn, wOut);

    tiling.nc = nc;
    tiling.hInDim = hIn;
    tiling.wInDim = wIn;
    tiling.hOutDim = hOut;
    tiling.wOutDim = wOut;
    tiling.ncInner = ncInner;
    tiling.hInner = hInner;
    tiling.wInner = wInner;
    tiling.ncOuter = CeilDiv(nc, ncInner);
    tiling.hOuter = CeilDiv(hOut, hInner);
    tiling.wOuter = CeilDiv(wOut, wInner);
    tiling.ncTail = (nc % ncInner) == 0 ? ncInner : (nc % ncInner);
    tiling.hTail = (hOut % hInner) == 0 ? hInner : (hOut % hInner);
    tiling.wTail = (wOut % wInner) == 0 ? wInner : (wOut % wInner);
    tiling.totalBaseBlockNum = tiling.ncOuter * tiling.hOuter * tiling.wOuter;
    tiling.normalCoreProcessNum = CeilDiv(tiling.totalBaseBlockNum, kCoreNum);
    tiling.usedCoreNum = CeilDiv(tiling.totalBaseBlockNum, tiling.normalCoreProcessNum);
    tiling.tailCoreProcessNum =
        tiling.totalBaseBlockNum - tiling.normalCoreProcessNum * (tiling.usedCoreNum - 1);

    const int64_t wAlignedBytes = CeilAlign(wInner * kernelMaxW * kFp16Bytes, kUbBlockBytes);
    tiling.inputBufferBytes = CeilAlign(ncInner * hInner * kernelMaxH * wAlignedBytes, kUbBlockBytes);
    tiling.outputBufferBytes = CeilAlign(ncInner * hInner * wInner * kFp16Bytes, kUbBlockBytes);
    tiling.metadataBufferBytes = kMetadataSingleBufferBytes;
    return tiling;
}

template <typename TilingType, KernelFunc kernelFunc>
void ExecuteTestCase(const vector<int64_t> &inputShape,
    const vector<int64_t> &outputShape,
    const string &caseName,
    uint64_t tilingKey,
    const TilingType &tilingConfig)
{
    cout << "[UT][START] case=" << caseName << endl;
    PrintShape("input", inputShape);
    PrintShape("output", outputShape);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    const size_t inputByteSize = static_cast<size_t>(GetShapeSize(inputShape) * kFp16Bytes);
    const size_t outputByteSize = static_cast<size_t>(GetShapeSize(outputShape) * kFp16Bytes);
    const size_t tilingSize = sizeof(TilingType);
    const size_t workspaceSize = 32;
    const size_t alignedInputByteSize = static_cast<size_t>(CeilAlign(inputByteSize, kUbBlockBytes));
    const size_t alignedOutputByteSize = static_cast<size_t>(CeilAlign(outputByteSize, kUbBlockBytes));

    cout << "[UT][ALLOC] inputBytes=" << inputByteSize
         << ", outputBytes=" << outputByteSize
         << ", alignedInputBytes=" << alignedInputByteSize
         << ", alignedOutputBytes=" << alignedOutputByteSize
         << ", workspaceBytes=" << workspaceSize
         << ", tilingBytes=" << tilingSize << endl;

    uint8_t *input = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(alignedInputByteSize));
    uint8_t *out = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(alignedOutputByteSize));
    uint8_t *workspace = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(workspaceSize));
    uint8_t *tiling = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(tilingSize));

    ASSERT_NE(input, nullptr);
    ASSERT_NE(out, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    std::memset(input, 0, alignedInputByteSize);
    std::memset(out, 0, alignedOutputByteSize);
    std::memset(workspace, 0, workspaceSize);

    char *cwd = get_current_dir_name();
    ASSERT_NE(cwd, nullptr);
    string path = string(cwd) + "/adaptive_avg_pool_data/";
    cout << "[UT][PATH] workDir=" << cwd << endl;
    cout << "[UT][PATH] dataDir=" << path << endl;

    cout << "[UT][STEP] prepare data directory" << endl;
    ASSERT_EQ(system("rm -rf ./adaptive_avg_pool_data"), 0);
    ASSERT_EQ(system("cp -r ../../../../pooling/adaptive_avg_pool2d/tests/ut/op_kernel/adaptive_avg_pool_data ./"), 0);
    ASSERT_EQ(system("chmod -R 755 ./adaptive_avg_pool_data/"), 0);

    string cmd = "cd ./adaptive_avg_pool_data/ && python3 gen_data.py " + caseName;
    cout << "[UT][CMD] " << cmd << endl;
    ASSERT_EQ(system(cmd.c_str()), 0);

    size_t inputFileSize = inputByteSize;
    cout << "[UT][STEP] load input.bin bytes=" << inputFileSize << endl;
    ASSERT_TRUE(ReadFile(path + "input.bin", inputFileSize, input, inputByteSize));

    TilingType *tilingDataPtr = reinterpret_cast<TilingType *>(tiling);
    *tilingDataPtr = tilingConfig;
    PrintTilingSummary(tilingConfig);

    uint32_t blockDim = 64;
    if constexpr (std::is_same_v<TilingType, AdaptivePool2dBigKernelMultiCopyTilingData>) {
        blockDim = static_cast<uint32_t>(tilingConfig.usedCoreNum);
    } else {
        blockDim = static_cast<uint32_t>(tilingConfig.coreNums);
    }

    cout << "[UT][RUN] tilingKey=" << tilingKey << ", blockDim=" << blockDim << endl;
    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(kernelFunc, blockDim, input, out, workspace, tiling);
    cout << "[UT][STEP] kernel run finished" << endl;

    cout << "[UT][STEP] write output to " << path << "cce_cpu_y.bin" << endl;
    ASSERT_TRUE(WriteFile(path + "cce_cpu_y.bin", out, outputByteSize));
    cmd = "cd ./adaptive_avg_pool_data/ && python3 compare_data.py cce_cpu_y.bin y_golden.bin";
    cout << "[UT][CMD] " << cmd << endl;
    ASSERT_EQ(system(cmd.c_str()), 0) << caseName;
    cout << "[UT][PASS] case=" << caseName << endl;

    free(cwd);
    AscendC::GmFree(input);
    AscendC::GmFree(out);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
} // namespace

class AdaptiveAvgPool2dKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "AdaptiveAvgPool2dKernelTest SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "AdaptiveAvgPool2dKernelTest TearDown" << endl;
    }
};

TEST_F(AdaptiveAvgPool2dKernelTest, test_big_kernel_original_template)
{
    const array<int64_t, 4> inputShape = {1, 1, 512, 512};
    const array<int64_t, 2> outputSize = {1, 1};
    const auto tiling = BuildBigKernelTiling(inputShape, outputSize);
    ExecuteTestCase<AdaptivePool2dBigKernelTilingData, adaptive_avg_pool2d_big_kernel_ut>(
        {1, 1, 512, 512},
        {1, 1, 1, 1},
        "test_big_kernel_original_template",
        kBigKernelTilingKey,
        tiling);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_big_kernel_multi_copy_kernel_tail)
{
    const array<int64_t, 4> inputShape = {1, 33, 64, 64};
    const array<int64_t, 2> outputSize = {4, 4};
    const auto tiling = BuildMultiCopyTiling(inputShape, outputSize, 1, 2, 4);
    ExecuteTestCase<AdaptivePool2dBigKernelMultiCopyTilingData, adaptive_avg_pool2d_big_kernel_multi_copy_ut>(
        {1, 33, 64, 64},
        {1, 33, 4, 4},
        "test_big_kernel_multi_copy_kernel_tail",
        kBigKernelMultiCopyTilingKey,
        tiling);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_big_kernel_multi_copy_w_tail)
{
    const array<int64_t, 4> inputShape = {1, 1, 64, 2048};
    const array<int64_t, 2> outputSize = {2, 65};
    const auto tiling = BuildMultiCopyTiling(inputShape, outputSize, 1, 1, 2);
    ExecuteTestCase<AdaptivePool2dBigKernelMultiCopyTilingData, adaptive_avg_pool2d_big_kernel_multi_copy_ut>(
        {1, 1, 64, 2048},
        {1, 1, 2, 65},
        "test_big_kernel_multi_copy_w_tail",
        kBigKernelMultiCopyTilingKey,
        tiling);
}

TEST_F(AdaptiveAvgPool2dKernelTest, test_big_kernel_multi_copy_core_tail)
{
    const array<int64_t, 4> inputShape = {1, 65, 64, 64};
    const array<int64_t, 2> outputSize = {4, 4};
    const auto tiling = BuildMultiCopyTiling(inputShape, outputSize, 1, 4, 4);
    ExecuteTestCase<AdaptivePool2dBigKernelMultiCopyTilingData, adaptive_avg_pool2d_big_kernel_multi_copy_ut>(
        {1, 65, 64, 64},
        {1, 65, 4, 4},
        "test_big_kernel_multi_copy_core_tail",
        kBigKernelMultiCopyTilingKey,
        tiling);
}
