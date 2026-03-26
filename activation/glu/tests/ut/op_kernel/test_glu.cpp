/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_glu.cpp
 * \brief GLU算子Kernel侧单元测试（迭代一：FP16核心路径；迭代二：FP32+BF16）
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "glu_tiling_def.h"
#include "data_utils.h"

using namespace std;

extern "C" __global__ __aicore__ void glu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class glu_test : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        cout << "glu_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "glu_test TearDown\n" << endl;
    }
};

// 迭代一：FP16 核心路径测试
// 测试场景：基础 shape [2, 4, 6], dim=1（拆分中间维度）
TEST_F(glu_test, test_glu_fp16_basic_shape)
{
    // 输入 shape: [2, 4, 6] -> 输出 shape: [2, 2, 6]
    // dim=1 表示沿第1维度拆分，将 4 拆分为 2+2
    size_t inputByteSize = 2 * 4 * 6 * sizeof(half);
    size_t outputByteSize = 2 * 2 * 6 * sizeof(half);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024 + 40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;

    // 生成测试数据
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 2 4 6 1 float16");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingDatafromBin = reinterpret_cast<GluTilingData*>(tiling);

    // 设置 TilingData 参数（迭代一：FP16 核心路径）
    tilingDatafromBin->totalLength = 2 * 2 * 6;      // 输出元素个数
    tilingDatafromBin->tileLength = 1;                // 每个核处理1个元素
    tilingDatafromBin->dim = 1;                       // 拆分维度
    tilingDatafromBin->splitOffset = 2;                // a和b部分的偏移量（4/2=2）
    tilingDatafromBin->aOffset = 0;                   // a部分起始偏移
    tilingDatafromBin->bOffset = 2 * 6 * sizeof(half); // b部分起始偏移（2 * 6 * 2 = 24字节）
    tilingDatafromBin->outerStride = 6;                // dim维度外部的步长
    tilingDatafromBin->innerStride = 1;                // dim维度内部的步长
    tilingDatafromBin->dataTypeSize = sizeof(half);     // FP16数据类型大小

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);

    // 设置 TilingKey（迭代一：仅 FP16）
    ICPU_SET_TILING_KEY(1);  // TILINGKEY_FP16 = 1
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    // 验证结果
    system("cd ./glu_data/ && python3 compare_data.py 'float16'");
    free(path_);
}

// 迭代一：FP16 核心路径测试
// 测试场景：负数 dim（dim=-2，等价于 dim=1）
TEST_F(glu_test, test_glu_fp16_negative_dim)
{
    // 输入 shape: [2, 4, 6] -> 输出 shape: [2, 2, 6]
    // dim=-2 表示沿倒数第2维度拆分（即第1维度）
    size_t inputByteSize = 2 * 4 * 6 * sizeof(half);
    size_t outputByteSize = 2 * 2 * 6 * sizeof(half);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024 + 40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;

    // 生成测试数据
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 2 4 6 1 float16");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingDatafromBin = reinterpret_cast<GluTilingData*>(tiling);

    // 设置 TilingData 参数（迭代一：FP16 核心路径）
    tilingDatafromBin->totalLength = 2 * 2 * 6;      // 输出元素个数
    tilingDatafromBin->tileLength = 1;                // 每个核处理1个元素
    tilingDatafromBin->dim = 1;                       // 拆分维度（已转换为正数）
    tilingDatafromBin->splitOffset = 2;                // a和b部分的偏移量（4/2=2）
    tilingDatafromBin->aOffset = 0;                   // a部分起始偏移
    tilingDatafromBin->bOffset = 2 * 6 * sizeof(half); // b部分起始偏移
    tilingDatafromBin->outerStride = 6;                // dim维度外部的步长
    tilingDatafromBin->innerStride = 1;                // dim维度内部的步长
    tilingDatafromBin->dataTypeSize = sizeof(half);     // FP16数据类型大小

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);

    // 设置 TilingKey（迭代一：仅 FP16）
    ICPU_SET_TILING_KEY(1);  // TILINGKEY_FP16 = 1
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    // 验证结果
    system("cd ./glu_data/ && python3 compare_data.py 'float16'");
    free(path_);
}

// 迭代一：FP16 核心路径测试
// 测试场景：不同维度拆分（dim=0，拆分第0维度）
TEST_F(glu_test, test_glu_fp16_dim0)
{
    // 输入 shape: [4, 2, 6] -> 输出 shape: [2, 2, 6]
    // dim=0 表示沿第0维度拆分，将 4 拆分为 2+2
    size_t inputByteSize = 4 * 2 * 6 * sizeof(half);
    size_t outputByteSize = 2 * 2 * 6 * sizeof(half);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024 + 40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;

    // 生成测试数据
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 4 2 6 1 float16");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingDatafromBin = reinterpret_cast<GluTilingData*>(tiling);

    // 设置 TilingData 参数（迭代一：FP16 核心路径）
    tilingDatafromBin->totalLength = 2 * 2 * 6;      // 输出元素个数
    tilingDatafromBin->tileLength = 1;                // 每个核处理1个元素
    tilingDatafromBin->dim = 0;                       // 拆分维度
    tilingDatafromBin->splitOffset = 2;                // a和b部分的偏移量（4/2=2）
    tilingDatafromBin->aOffset = 0;                   // a部分起始偏移
    tilingDatafromBin->bOffset = 2 * 2 * 6 * sizeof(half); // b部分起始偏移（2 * 2 * 6 * 2 = 48字节）
    tilingDatafromBin->outerStride = 1;                // dim维度外部的步长
    tilingDatafromBin->innerStride = 2 * 6;            // dim维度内部的步长
    tilingDatafromBin->dataTypeSize = sizeof(half);     // FP16数据类型大小

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);

    // 设置 TilingKey（迭代一：仅 FP16）
    ICPU_SET_TILING_KEY(1);  // TILINGKEY_FP16 = 1
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    // 验证结果
    system("cd ./glu_data/ && python3 compare_data.py 'float16'");
    free(path_);
}

// 迭代一：FP16 核心路径测试
// 测试场景：1维张量
TEST_F(glu_test, test_glu_fp16_1d_tensor)
{
    // 输入 shape: [6] -> 输出 shape: [3]
    // dim=0 表示沿第0维度拆分，将 6 拆分为 3+3
    size_t inputByteSize = 6 * sizeof(half);
    size_t outputByteSize = 3 * sizeof(half);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024 + 40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;

    // 生成测试数据
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 6 1 1 1 float16");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingDatafromBin = reinterpret_cast<GluTilingData*>(tiling);

    // 设置 TilingData 参数（迭代一：FP16 核心路径）
    tilingDatafromBin->totalLength = 3;               // 输出元素个数
    tilingDatafromBin->tileLength = 1;                // 每个核处理1个元素
    tilingDatafromBin->dim = 0;                       // 拆分维度
    tilingDatafromBin->splitOffset = 3;                // a和b部分的偏移量（6/2=3）
    tilingDatafromBin->aOffset = 0;                   // a部分起始偏移
    tilingDatafromBin->bOffset = 3 * sizeof(half);     // b部分起始偏移（3 * 2 = 6字节）
    tilingDatafromBin->outerStride = 1;                // dim维度外部的步长
    tilingDatafromBin->innerStride = 1;                // dim维度内部的步长
    tilingDatafromBin->dataTypeSize = sizeof(half);     // FP16数据类型大小

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);

    // 设置 TilingKey（迭代一：仅 FP16）
    ICPU_SET_TILING_KEY(1);  // TILINGKEY_FP16 = 1
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    // 验证结果
    system("cd ./glu_data/ && python3 compare_data.py 'float16'");
    free(path_);
}

// 迭代二：FP32 核心路径测试
// 测试场景：基础 shape [2, 4, 6], dim=1（拆分中间维度）
TEST_F(glu_test, test_glu_fp32_basic_shape)
{
    // 输入 shape: [2, 4, 6] -> 输出 shape: [2, 2, 6]
    // dim=1 表示沿第1维度拆分，将 4 拆分为 2+2
    size_t inputByteSize = 2 * 4 * 6 * sizeof(float);
    size_t outputByteSize = 2 * 2 * 6 * sizeof(float);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024 + 40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;

    // 生成测试数据
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 2 4 6 1 float32");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingDatafromBin = reinterpret_cast<GluTilingData*>(tiling);

    // 设置 TilingData 参数（迭代二：FP32 核心路径）
    tilingDatafromBin->totalLength = 2 * 2 * 6;      // 输出元素个数
    tilingDatafromBin->tileLength = 1;                // 每个核处理1个元素
    tilingDatafromBin->dim = 1;                       // 拆分维度
    tilingDatafromBin->splitOffset = 2;                // a和b部分的偏移量（4/2=2）
    tilingDatafromBin->aOffset = 0;                   // a部分起始偏移
    tilingDatafromBin->bOffset = 2 * 6 * sizeof(float); // b部分起始偏移（2 * 6 * 4 = 48字节）
    tilingDatafromBin->outerStride = 6;                // dim维度外部的步长
    tilingDatafromBin->innerStride = 1;                // dim维度内部的步长
    tilingDatafromBin->dataTypeSize = sizeof(float);    // FP32数据类型大小

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);

    // 设置 TilingKey（迭代二：FP32）
    ICPU_SET_TILING_KEY(2);  // TILINGKEY_FP32 = 2
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    // 验证结果
    system("cd ./glu_data/ && python3 compare_data.py 'float32'");
    free(path_);
}

// 迭代二：FP32 核心路径测试
// 测试场景：负数 dim（dim=-2，等价于 dim=1）
TEST_F(glu_test, test_glu_fp32_negative_dim)
{
    // 输入 shape: [2, 4, 6] -> 输出 shape: [2, 2, 6]
    // dim=-2 表示沿倒数第2维度拆分（即第1维度）
    size_t inputByteSize = 2 * 4 * 6 * sizeof(float);
    size_t outputByteSize = 2 * 2 * 6 * sizeof(float);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024 + 40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;

    // 生成测试数据
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 2 4 6 1 float32");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingDatafromBin = reinterpret_cast<GluTilingData*>(tiling);

    // 设置 TilingData 参数（迭代二：FP32 核心路径）
    tilingDatafromBin->totalLength = 2 * 2 * 6;      // 输出元素个数
    tilingDatafromBin->tileLength = 1;                // 每个核处理1个元素
    tilingDatafromBin->dim = 1;                       // 拆分维度（已转换为正数）
    tilingDatafromBin->splitOffset = 2;                // a和b部分的偏移量（4/2=2）
    tilingDatafromBin->aOffset = 0;                   // a部分起始偏移
    tilingDatafromBin->bOffset = 2 * 6 * sizeof(float); // b部分起始偏移
    tilingDatafromBin->outerStride = 6;                // dim维度外部的步长
    tilingDatafromBin->innerStride = 1;                // dim维度内部的步长
    tilingDatafromBin->dataTypeSize = sizeof(float);    // FP32数据类型大小

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);

    // 设置 TilingKey（迭代二：FP32）
    ICPU_SET_TILING_KEY(2);  // TILINGKEY_FP32 = 2
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    // 验证结果
    system("cd ./glu_data/ && python3 compare_data.py 'float32'");
    free(path_);
}

// 迭代二：FP32 核心路径测试
// 测试场景：1维张量
TEST_F(glu_test, test_glu_fp32_1d_tensor)
{
    // 输入 shape: [6] -> 输出 shape: [3]
    // dim=0 表示沿第0维度拆分，将 6 拆分为 3+3
    size_t inputByteSize = 6 * sizeof(float);
    size_t outputByteSize = 3 * sizeof(float);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024 + 40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;

    // 生成测试数据
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 6 1 1 1 float32");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingDatafromBin = reinterpret_cast<GluTilingData*>(tiling);

    // 设置 TilingData 参数（迭代二：FP32 核心路径）
    tilingDatafromBin->totalLength = 3;               // 输出元素个数
    tilingDatafromBin->tileLength = 1;                // 每个核处理1个元素
    tilingDatafromBin->dim = 0;                       // 拆分维度
    tilingDatafromBin->splitOffset = 3;                // a和b部分的偏移量（6/2=3）
    tilingDatafromBin->aOffset = 0;                   // a部分起始偏移
    tilingDatafromBin->bOffset = 3 * sizeof(float);    // b部分起始偏移（3 * 4 = 12字节）
    tilingDatafromBin->outerStride = 1;                // dim维度外部的步长
    tilingDatafromBin->innerStride = 1;                // dim维度内部的步长
    tilingDatafromBin->dataTypeSize = sizeof(float);    // FP32数据类型大小

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);

    // 设置 TilingKey（迭代二：FP32）
    ICPU_SET_TILING_KEY(2);  // TILINGKEY_FP32 = 2
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    // 验证结果
    system("cd ./glu_data/ && python3 compare_data.py 'float32'");
    free(path_);
}

// 迭代二：BF16 核心路径测试
// 测试场景：基础 shape [2, 4, 6], dim=1（拆分中间维度）
TEST_F(glu_test, test_glu_bf16_basic_shape)
{
    // 输入 shape: [2, 4, 6] -> 输出 shape: [2, 2, 6]
    // dim=1 表示沿第1维度拆分，将 4 拆分为 2+2
    size_t inputByteSize = 2 * 4 * 6 * sizeof(bfloat16_t);
    size_t outputByteSize = 2 * 2 * 6 * sizeof(bfloat16_t);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024 + 40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;

    // 生成测试数据
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 2 4 6 1 bfloat16");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingDatafromBin = reinterpret_cast<GluTilingData*>(tiling);

    // 设置 TilingData 参数（迭代二：BF16 核心路径）
    tilingDatafromBin->totalLength = 2 * 2 * 6;      // 输出元素个数
    tilingDatafromBin->tileLength = 1;                // 每个核处理1个元素
    tilingDatafromBin->dim = 1;                       // 拆分维度
    tilingDatafromBin->splitOffset = 2;                // a和b部分的偏移量（4/2=2）
    tilingDatafromBin->aOffset = 0;                   // a部分起始偏移
    tilingDatafromBin->bOffset = 2 * 6 * sizeof(bfloat16_t); // b部分起始偏移（2 * 6 * 2 = 24字节）
    tilingDatafromBin->outerStride = 6;                // dim维度外部的步长
    tilingDatafromBin->innerStride = 1;                // dim维度内部的步长
    tilingDatafromBin->dataTypeSize = sizeof(bfloat16_t); // BF16数据类型大小

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);

    // 设置 TilingKey（迭代二：BF16）
    ICPU_SET_TILING_KEY(3);  // TILINGKEY_BF16 = 3
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    // 验证结果
    system("cd ./glu_data/ && python3 compare_data.py 'bfloat16'");
    free(path_);
}

// 迭代二：BF16 核心路径测试
// 测试场景：负数 dim（dim=-2，等价于 dim=1）
TEST_F(glu_test, test_glu_bf16_negative_dim)
{
    // 输入 shape: [2, 4, 6] -> 输出 shape: [2, 2, 6]
    // dim=-2 表示沿倒数第2维度拆分（即第1维度）
    size_t inputByteSize = 2 * 4 * 6 * sizeof(bfloat16_t);
    size_t outputByteSize = 2 * 2 * 6 * sizeof(bfloat16_t);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024 + 40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;

    // 生成测试数据
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 2 4 6 1 bfloat16");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingDatafromBin = reinterpret_cast<GluTilingData*>(tiling);

    // 设置 TilingData 参数（迭代二：BF16 核心路径）
    tilingDatafromBin->totalLength = 2 * 2 * 6;      // 输出元素个数
    tilingDatafromBin->tileLength = 1;                // 每个核处理1个元素
    tilingDatafromBin->dim = 1;                       // 拆分维度（已转换为正数）
    tilingDatafromBin->splitOffset = 2;                // a和b部分的偏移量（4/2=2）
    tilingDatafromBin->aOffset = 0;                   // a部分起始偏移
    tilingDatafromBin->bOffset = 2 * 6 * sizeof(bfloat16_t); // b部分起始偏移
    tilingDatafromBin->outerStride = 6;                // dim维度外部的步长
    tilingDatafromBin->innerStride = 1;                // dim维度内部的步长
    tilingDatafromBin->dataTypeSize = sizeof(bfloat16_t); // BF16数据类型大小

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);

    // 设置 TilingKey（迭代二：BF16）
    ICPU_SET_TILING_KEY(3);  // TILINGKEY_BF16 = 3
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    // 验证结果
    system("cd ./glu_data/ && python3 compare_data.py 'bfloat16'");
    free(path_);
}

// 迭代二：BF16 核心路径测试
// 测试场景：1维张量
TEST_F(glu_test, test_glu_bf16_1d_tensor)
{
    // 输入 shape: [6] -> 输出 shape: [3]
    // dim=0 表示沿第0维度拆分，将 6 拆分为 3+3
    size_t inputByteSize = 6 * sizeof(bfloat16_t);
    size_t outputByteSize = 3 * sizeof(bfloat16_t);
    size_t tiling_data_size = sizeof(GluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(6*1024*1024 + 40*32*4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 40;

    // 生成测试数据
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 6 1 1 1 bfloat16");

    char* path_ = get_current_dir_name();
    string path(path_);

    GluTilingData* tilingDatafromBin = reinterpret_cast<GluTilingData*>(tiling);

    // 设置 TilingData 参数（迭代二：BF16 核心路径）
    tilingDatafromBin->totalLength = 3;               // 输出元素个数
    tilingDatafromBin->tileLength = 1;                // 每个核处理1个元素
    tilingDatafromBin->dim = 0;                       // 拆分维度
    tilingDatafromBin->splitOffset = 3;                // a和b部分的偏移量（6/2=3）
    tilingDatafromBin->aOffset = 0;                   // a部分起始偏移
    tilingDatafromBin->bOffset = 3 * sizeof(bfloat16_t); // b部分起始偏移（3 * 2 = 6字节）
    tilingDatafromBin->outerStride = 1;                // dim维度外部的步长
    tilingDatafromBin->innerStride = 1;                // dim维度内部的步长
    tilingDatafromBin->dataTypeSize = sizeof(bfloat16_t); // BF16数据类型大小

    ReadFile(path + "/glu_data/input_x.bin", inputByteSize, x, inputByteSize);

    // 设置 TilingKey（迭代二：BF16）
    ICPU_SET_TILING_KEY(3);  // TILINGKEY_BF16 = 3
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(glu, blockDim, x, y, workspace, (uint8_t*)(tilingDatafromBin));
    WriteFile(path + "/glu_data/output.bin", y, outputByteSize);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    // 验证结果
    system("cd ./glu_data/ && python3 compare_data.py 'bfloat16'");
    free(path_);
}
