/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include <cmath>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "dequant_swiglu_quant_tiling_def.h"
#include "data_utils.h"

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void dequant_swiglu_quant(GM_ADDR xGM, GM_ADDR weightSscaleGM,
                                                           GM_ADDR activationScaleGM, GM_ADDR biasGM,
                                                           GM_ADDR quantScaleGM, GM_ADDR quantOffsetGM,
                                                           GM_ADDR groupIndex, GM_ADDR topkweightGM,
                                                           GM_ADDR yGM, GM_ADDR scaleGM,
                                                           GM_ADDR workspace, GM_ADDR tiling);

class dequant_swiglu_quant_test : public testing::Test {
 protected:
  static void SetUpTestCase() {
    cout << "dequant_swiglu_quant_test SetUp\n" << endl;
  }
  static void TearDownTestCase() {
    cout << "dequant_swiglu_quant_test TearDown\n" << endl;
  }
};

// case1: 4608, 2048 with groupnum
// case2: 8, 2304
// case3: 128, 256
TEST_F(dequant_swiglu_quant_test, test_dequant_swiglu_quant_1)
{
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t xweightScaleize = 1 * inDimy * sizeof(int32_t);
    size_t activationScaleSize = inDimx * 1 * sizeof(int32_t);
    size_t biasSize = 0;
    size_t quantScaleSize = 1 * (inDimy / 2) * sizeof(half);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = 1 * sizeof(int64_t);


    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(xweightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(inDimx * (inDimy / 2) * sizeof(int8_t));
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(inDimx * 1 * sizeof(int32_t));

    uint64_t tilingKey = 0;
    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_1");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_1");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", xweightScaleize, weightScale, xweightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, quantOffset, groupIndex, nullptr,
                y, scale,
                workspace, tiling);

    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    // AscendC::GmFree((void *)bias);
    AscendC::GmFree((void *)quantScale);
    // AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);

    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_dequant_swiglu_quant_2)
{
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(bfloat16_t);
    size_t xweightScaleize = 1 * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * 1 * sizeof(float);
    size_t biasSize = 0;
    size_t quantScaleSize = 1 * (inDimy / 2) * sizeof(float);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = 1 * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);


    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(xweightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint64_t tilingKey = 100000000;
    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_2");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_2");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", xweightScaleize, weightScale, xweightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, quantOffset, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);

    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    // AscendC::GmFree((void *)bias);
    AscendC::GmFree((void *)quantScale);
    // AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);

    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_dequant_swiglu_quant_3)
{
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(bfloat16_t);
    size_t xweightScaleize = 1 * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * 1 * sizeof(float);
    size_t biasSize = 0;
    size_t quantScaleSize = 1 * (inDimy / 2) * sizeof(bfloat16_t);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = 1 * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);


    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(xweightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint64_t tilingKey = 100000200;
    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_3");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_3");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", xweightScaleize, weightScale, xweightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, quantOffset, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);

    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    // AscendC::GmFree((void *)bias);
    AscendC::GmFree((void *)quantScale);
    // AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);

    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_dequant_swiglu_quant_4)
{
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(bfloat16_t);
    size_t xweightScaleize = 1 * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * 1 * sizeof(float);
    size_t biasSize = 0;
    size_t quantScaleSize = 1 * (inDimy / 2) * sizeof(half);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = 1 * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);


    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(xweightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint64_t tilingKey = 100000100;
    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_4");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_4");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", xweightScaleize, weightScale, xweightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, quantOffset, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);

    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    // AscendC::GmFree((void *)bias);
    AscendC::GmFree((void *)quantScale);
    // AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);

    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_activationScale_None_dynamic)
{
    size_t groupNum = 1;
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t weightScaleize = groupNum * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * sizeof(int32_t);
    size_t biasSize = 0;
    size_t quantScaleSize = groupNum * (inDimy / 2) * sizeof(float);
    size_t quantOffsetSize = groupNum * (inDimy / 2) * sizeof(float);
    size_t groupIndexSize = groupNum * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);


    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(weightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_5");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_5");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", weightScaleize, weightScale, weightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);
    ICPU_SET_TILING_KEY(100000000);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, quantOffset, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);
    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    AscendC::GmFree((void *)quantScale);
    AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_activationScale_None_static)
{
    size_t groupNum = 1;
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t weightScaleize = groupNum * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * sizeof(int32_t);
    size_t biasSize = 0;
    size_t quantScaleSize = groupNum * (inDimy / 2) * sizeof(float);
    size_t quantOffsetSize = groupNum * (inDimy / 2) * sizeof(float);
    size_t groupIndexSize = groupNum * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);


    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(weightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_6");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_6");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", weightScaleize, weightScale, weightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);
    ICPU_SET_TILING_KEY(100000000);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, quantOffset, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);
    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    AscendC::GmFree((void *)quantScale);
    AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_activationScale_None_static_quantIsOne)
{
    size_t groupNum = 1;
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t weightScaleize = groupNum * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * sizeof(int32_t);
    size_t biasSize = 0;
    size_t quantScaleSize = groupNum * (inDimy / 2) * sizeof(float);
    size_t quantOffsetSize = groupNum * sizeof(float);
    size_t groupIndexSize = groupNum * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);


    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(weightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_7");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_7");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", weightScaleize, weightScale, weightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);
    ICPU_SET_TILING_KEY(100000000);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, quantOffset, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);
    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    AscendC::GmFree((void *)quantScale);
    AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_fp16) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int16_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 1;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(10000);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_bf16) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int16_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 1;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(10001);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_bf16_2) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int16_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(10002);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_fp16_2) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int16_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(10003);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_StaticBiasInt32) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(10004);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_StaticBiasInt32_2) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(10005);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_StaticBiasFloat_0) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(10006);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_StaticBiasFloat_1) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(10007);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_StaticBiasFloat_2) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(10008);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_StaticBiasFloat_3) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(10009);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_StaticBiasFloat_4) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(10010);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_StaticBiasFloat_5) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(10011);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_DynamicBiasInt32_31) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(30001);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_DynamicBiasInt32_32) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(30002);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_DynamicBiasInt32_33) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(30003);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_DynamicBiasInt32_34) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(30004);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_DynamicBiasInt32_35) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(30005);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_DynamicBiasInt32_36) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(30006);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_DynamicBiasInt32_36_perf) {
    size_t inputByteSize = 64 * 1536 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1536 * 2 * sizeof(int32_t);
    size_t input3ByteSize = 64 * sizeof(int32_t);
    size_t input4ByteSize = 1536 * sizeof(int32_t);
    size_t outputByteSize = 64 * 1536 * sizeof(int8_t);
    size_t output2ByteSize = 64 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x3 = (uint8_t*)AscendC::GmAlloc(input3ByteSize);
    uint8_t* x4 = (uint8_t*)AscendC::GmAlloc(input4ByteSize);

    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 24;

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 64;
    tilingDatafromBin->colLen = 1536;
    tilingDatafromBin->baseRowLen = 1;
    tilingDatafromBin->baseColLen = 1536;
    tilingDatafromBin->activateLeft = 0;

    ICPU_SET_TILING_KEY(30013);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, x2, x3, nullptr, x4, nullptr, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x2);
    AscendC::GmFree(x3);
    AscendC::GmFree(x4);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_DynamicBiasInt32_37) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(30007);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_DynamicBiasInt32_38) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(30008);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_DynamicBiasInt32_39) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(30009);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_DynamicBiasInt32_310) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(30010);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_DynamicBiasInt32_311) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(30011);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_case_DynamicBiasInt32_312) {
    size_t inputByteSize = 256 * 640 * 2 * sizeof(int32_t);
    size_t input2ByteSize = 1 * sizeof(int32_t);
    size_t outputByteSize = 256 * 640 * sizeof(int8_t);
    size_t output2ByteSize = 256 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(SwiGluTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(input2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(output2ByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 14;
    // system("cp -r ../../../../../../../ops/built-in/tests/ut/fast_op_test/rms_norm/rms_norm_data ./");
    // system("chmod -R 755 ./rms_norm_data/");
    // system("cd ./rms_norm_data/ && rm -rf ./*bin");
    // system("cd ./rms_norm_data/ && python3 gen_data.py 1 80 2560 float16");
    // system("cd ./rms_norm_data/ && python3 gen_tiling.py case0");

    char* path_ = get_current_dir_name();
    string path(path_);

    SwiGluTilingData* tilingDatafromBin = reinterpret_cast<SwiGluTilingData*>(tiling);

    tilingDatafromBin->is32BAligned = 1;
    tilingDatafromBin->isDoubleBuffer = 0;
    tilingDatafromBin->rowLen = 256;
    tilingDatafromBin->colLen = 320;
    tilingDatafromBin->baseRowLen = 38;
    tilingDatafromBin->baseColLen = 256;
    tilingDatafromBin->activateLeft = 0;

    // ReadFile(path + "/rms_norm_data/input_x.bin", inputByteSize, x, inputByteSize);
    ICPU_SET_TILING_KEY(30012);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim, x, nullptr, nullptr, nullptr, x1, x2, nullptr, nullptr,
                y, y1,
                workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(y1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_x_int32_bias_int32_qs_f32)
{
    size_t groupNum = 1;
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t weightScaleize = groupNum * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * 1 * sizeof(int32_t);
    size_t biasSize = groupNum * inDimy * sizeof(int32_t);
    size_t quantScaleSize = groupNum * (inDimy / 2) * sizeof(float);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = groupNum * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);

    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(weightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_8");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_bias_and_swiglugate");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", weightScaleize, weightScale, weightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_bias.bin", biasSize, bias, biasSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);
    ICPU_SET_TILING_KEY(100003000);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, nullptr, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);
    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    AscendC::GmFree((void *)quantScale);
    AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_x_int32_bias_int32_qs_f16)
{
    size_t groupNum = 1;
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t weightScaleize = groupNum * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * 1 * sizeof(int32_t);
    size_t biasSize = groupNum * inDimy * sizeof(int32_t);
    size_t quantScaleSize = groupNum * (inDimy / 2) * sizeof(half);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = groupNum * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);

    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(weightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_9");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_bias_and_swiglugate");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", weightScaleize, weightScale, weightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_bias.bin", biasSize, bias, biasSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);
    ICPU_SET_TILING_KEY(100003100);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, nullptr, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);
    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    AscendC::GmFree((void *)quantScale);
    AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_x_int32_bias_int32_qs_bf16)
{
    size_t groupNum = 1;
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t weightScaleize = groupNum * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * 1 * sizeof(int32_t);
    size_t biasSize = groupNum * inDimy * sizeof(int32_t);
    size_t quantScaleSize = groupNum * (inDimy / 2) * sizeof(half);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = groupNum * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);

    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(weightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_10");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_bias_and_swiglugate");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", weightScaleize, weightScale, weightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_bias.bin", biasSize, bias, biasSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);
    ICPU_SET_TILING_KEY(100003200);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, nullptr, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);
    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    AscendC::GmFree((void *)quantScale);
    AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_x_int32_bias_f32_qs_f32)
{
    size_t groupNum = 1;
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t weightScaleize = groupNum * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * 1 * sizeof(int32_t);
    size_t biasSize = groupNum * inDimy * sizeof(float);
    size_t quantScaleSize = groupNum * (inDimy / 2) * sizeof(float);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = groupNum * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);

    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(weightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_11");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_bias_and_swiglugate");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", weightScaleize, weightScale, weightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_bias.bin", biasSize, bias, biasSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);
    ICPU_SET_TILING_KEY(100002000);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, nullptr, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);
    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    AscendC::GmFree((void *)quantScale);
    AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_x_int32_bias_f32_qs_f16)
{
    size_t groupNum = 1;
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t weightScaleize = groupNum * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * 1 * sizeof(int32_t);
    size_t biasSize = groupNum * inDimy * sizeof(float);
    size_t quantScaleSize = groupNum * (inDimy / 2) * sizeof(half);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = groupNum * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);

    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(weightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_12");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_bias_and_swiglugate");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", weightScaleize, weightScale, weightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_bias.bin", biasSize, bias, biasSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);
    ICPU_SET_TILING_KEY(100002100);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, nullptr, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);
    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    AscendC::GmFree((void *)quantScale);
    AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_x_int32_bias_f32_qs_bf16)
{
    size_t groupNum = 1;
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t weightScaleize = groupNum * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * 1 * sizeof(int32_t);
    size_t biasSize = groupNum * inDimy * sizeof(float);
    size_t quantScaleSize = groupNum * (inDimy / 2) * sizeof(half);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = groupNum * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);

    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(weightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_13");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_bias_and_swiglugate");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", weightScaleize, weightScale, weightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_bias.bin", biasSize, bias, biasSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);
    ICPU_SET_TILING_KEY(100002200);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, nullptr, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);
    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    AscendC::GmFree((void *)quantScale);
    AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_x_int32_bias_f16_qs_f32)
{
    size_t groupNum = 1;
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t weightScaleize = groupNum * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * 1 * sizeof(int32_t);
    size_t biasSize = groupNum * inDimy * sizeof(half);
    size_t quantScaleSize = groupNum * (inDimy / 2) * sizeof(float);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = groupNum * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);

    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(weightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_14");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_bias_and_swiglugate");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", weightScaleize, weightScale, weightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_bias.bin", biasSize, bias, biasSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);
    ICPU_SET_TILING_KEY(100001000);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, nullptr, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);
    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    AscendC::GmFree((void *)quantScale);
    AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_x_int32_bias_f16_qs_f16)
{
    size_t groupNum = 1;
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t weightScaleize = groupNum * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * 1 * sizeof(int32_t);
    size_t biasSize = groupNum * inDimy * sizeof(half);
    size_t quantScaleSize = groupNum * (inDimy / 2) * sizeof(half);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = groupNum * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);

    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(weightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_15");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_bias_and_swiglugate");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", weightScaleize, weightScale, weightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_bias.bin", biasSize, bias, biasSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);
    ICPU_SET_TILING_KEY(100001100);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, nullptr, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);
    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    AscendC::GmFree((void *)quantScale);
    AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_x_int32_bias_f16_qs_bf16)
{
    size_t groupNum = 1;
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t weightScaleize = groupNum * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * 1 * sizeof(int32_t);
    size_t biasSize = groupNum * inDimy * sizeof(half);
    size_t quantScaleSize = groupNum * (inDimy / 2) * sizeof(half);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = groupNum * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);

    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(weightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_16");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_bias_and_swiglugate");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", weightScaleize, weightScale, weightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_bias.bin", biasSize, bias, biasSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);
    ICPU_SET_TILING_KEY(100001200);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, nullptr, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);
    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    AscendC::GmFree((void *)quantScale);
    AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_x_int32_bias_bf16_qs_f32)
{
    size_t groupNum = 1;
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t weightScaleize = groupNum * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * 1 * sizeof(int32_t);
    size_t biasSize = groupNum * inDimy * sizeof(half);
    size_t quantScaleSize = groupNum * (inDimy / 2) * sizeof(float);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = groupNum * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);

    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(weightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_17");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_bias_and_swiglugate");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", weightScaleize, weightScale, weightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_bias.bin", biasSize, bias, biasSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);
    ICPU_SET_TILING_KEY(100000000);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, nullptr, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);
    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    AscendC::GmFree((void *)quantScale);
    AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_x_int32_bias_bf16_qs_f16)
{
    size_t groupNum = 1;
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t weightScaleize = groupNum * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * 1 * sizeof(int32_t);
    size_t biasSize = groupNum * inDimy * sizeof(half);
    size_t quantScaleSize = groupNum * (inDimy / 2) * sizeof(half);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = groupNum * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);

    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(weightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_18");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_bias_and_swiglugate");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", weightScaleize, weightScale, weightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_bias.bin", biasSize, bias, biasSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);
    ICPU_SET_TILING_KEY(100000100);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, nullptr, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);
    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    AscendC::GmFree((void *)quantScale);
    AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_x_int32_bias_bf16_qs_bf16)
{
    size_t groupNum = 1;
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t weightScaleize = groupNum * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * 1 * sizeof(int32_t);
    size_t biasSize = groupNum * inDimy * sizeof(half);
    size_t quantScaleSize = groupNum * (inDimy / 2) * sizeof(half);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = groupNum * sizeof(int64_t);
    size_t ySize = inDimx * (inDimy / 2) * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(int32_t);

    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(weightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_19");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_bias_and_swiglugate");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", weightScaleize, weightScale, weightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_bias.bin", biasSize, bias, biasSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);
    ICPU_SET_TILING_KEY(100000200);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, nullptr, groupIndex, nullptr,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);
    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    AscendC::GmFree((void *)quantScale);
    AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
    free(path_);
}

TEST_F(dequant_swiglu_quant_test, test_dequant_swiglu_quant_more_expert_fewer_token)
{
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t xweightScaleize = 32 * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * 1 * sizeof(float);
    size_t biasSize = 32 * inDimy * sizeof(bfloat16_t);
    size_t quantScaleSize = 32 * (inDimy / 2) * sizeof(float);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = 32 * sizeof(int64_t);


    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(xweightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(inDimx * (inDimy / 2) * sizeof(int8_t));
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(inDimx * 1 * sizeof(int32_t));

    uint64_t tilingKey = 0;
    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_20");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_tiling.py test_dequant_swiglu_quant_more_expert_fewer_tokens");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", xweightScaleize, weightScale, xweightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_bias.bin", biasSize, bias, biasSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/tiling.bin", tilingDataSize, tiling, tilingDataSize);

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, quantOffset, groupIndex, nullptr,
                y, scale,
                workspace, tiling);

    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    AscendC::GmFree((void *)bias);
    AscendC::GmFree((void *)quantScale);
    // AscendC::GmFree((void *)quantOffset);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);

    free(path_);
}


// swiglu_mode == 2 with topkweight enabled: kernel applies a per-row topkweight
// multiply on the SwiGLU output (broadcast along H) before quant.
//
// This case is built to actually *verify* that multiply:
//   * non-degenerate gate (clampLimit=7.0, gluAlpha=1.702, gluBias=1.0) so the
//     SwiGLU output is not identically zero;
//   * controlled, mixed-sign, non-unit-magnitude topkweight (gen_data.py);
//   * dynamic quant (quantMode=1, needSmoothScale=0) so:
//       - the output `scale[row] = rowmax(|swiglu*topkweight|)/127` is *linear*
//         in |topkweight[row]|  -> catches a removed/wrong-magnitude multiply;
//       - the int8 `y` flips sign on negative-topkweight rows -> catches a
//         removed/wrong-sign multiply.
//   * golden y/scale are produced by gen_data.py (do_golden_mode2) and compared
//     here. If the topkweight multiply is dropped or written wrong, the scale
//     check fails on every non-unit row and y fails on every negative row.
//
// The tiling is built directly as a struct here (not via gen_tiling.py) because
// gen_tiling.py packs every field as int64, which cannot represent the float
// fields (clampLimit/gluAlpha/gluBias) -> a non-zero clampLimit is required for
// this test to be meaningful.
TEST_F(dequant_swiglu_quant_test, test_dequant_swiglu_quant_topkweight_mode2)
{
    size_t inDimx = 128;
    size_t inDimy = 2048;
    size_t outDimy = inDimy / 2;
    size_t xSize = inDimx * inDimy * sizeof(int32_t);
    size_t xweightScaleize = 1 * inDimy * sizeof(float);
    size_t activationScaleSize = inDimx * 1 * sizeof(float);
    size_t biasSize = 0;
    size_t quantScaleSize = 1 * (inDimy / 2) * sizeof(float);
    size_t quantOffsetSize = 0;
    size_t groupIndexSize = 1 * sizeof(int64_t);
    size_t topkWeightSize = inDimx * 1 * sizeof(float);
    size_t ySize = inDimx * outDimy * sizeof(int8_t);
    size_t scaleSize = inDimx * 1 * sizeof(float);

    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weightScale = (uint8_t *)AscendC::GmAlloc(xweightScaleize);
    uint8_t *activationScale = (uint8_t *)AscendC::GmAlloc(activationScaleSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantScaleSize);
    uint8_t *quantOffset = (uint8_t *)AscendC::GmAlloc(quantOffsetSize);
    uint8_t *groupIndex = (uint8_t *)AscendC::GmAlloc(groupIndexSize);
    uint8_t *topkWeight = (uint8_t *)AscendC::GmAlloc(topkWeightSize);

    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *scale = (uint8_t *)AscendC::GmAlloc(scaleSize);

    uint64_t tilingKey = 100000000;
    uint32_t blockDim = 24;
    size_t workspaceFileSize = 32;
    size_t tilingDataSize = sizeof(DequantSwigluQuantBaseTilingData);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingDataSize);

    system("cp -r ../../../../quant/dequant_swiglu_quant/tests/ut/op_kernel/dequant_swiglu_quant_data ./");
    system("chmod -R 755 ./dequant_swiglu_quant_data/");
    system("cd ./dequant_swiglu_quant_data/ && rm -rf ./*bin");
    system("cd ./dequant_swiglu_quant_data/ && python3 gen_data.py test_dequant_swiglu_quant_topkweight");

    char * path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/dequant_swiglu_quant_data/input_x.bin", xSize, x, xSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_weight.bin", xweightScaleize, weightScale, xweightScaleize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_act_scale.bin", activationScaleSize, activationScale, activationScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_quant_scale.bin", quantScaleSize, quantScale, quantScaleSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_group_index.bin", groupIndexSize, groupIndex, groupIndexSize);
    ReadFile(path + "/dequant_swiglu_quant_data/input_topkweight.bin", topkWeightSize, topkWeight, topkWeightSize);

    // Build a non-degenerate mode2 + topkweight tiling directly (real float fields).
    DequantSwigluQuantBaseTilingData *td = reinterpret_cast<DequantSwigluQuantBaseTilingData *>(tiling);
    td->inDimx = static_cast<int64_t>(inDimx);
    td->inDimy = static_cast<int64_t>(inDimy);
    td->outDimy = static_cast<int64_t>(outDimy);
    td->UbFactorDimx = 4;
    td->UbFactorDimy = static_cast<int64_t>(outDimy);
    td->usedCoreNum = 32;
    td->maxCoreNum = 32;
    td->inGroupNum = 1;
    td->quantMode = 1;          // dynamic
    td->actRight = 0;
    td->quantScaleDtype = 0;    // fp32 (tilingKey 100000000 -> QS_FP32)
    td->groupIndexDtype = 8;
    td->needSmoothScale = 0;    // no smooth quant_scale -> golden = swiglu*topkweight
    td->speGroupType = 0;
    td->activationScaleIsEmpty = 0;
    td->quantIsOne = 0;
    td->swigluMode = 2;         // mode2 (the only mode where topkweight applies)
    td->clampLimit = 7.0f;      // non-degenerate: SwiGLU output is not identically 0
    td->gluAlpha = 1.702f;
    td->gluBias = 1.0f;
    td->hasTopkWeight = 1;

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(dequant_swiglu_quant, blockDim,
                x, weightScale, activationScale, bias, quantScale, quantOffset, groupIndex, topkWeight,
                y, scale,
                workspace, tiling);
    WriteFile(path + "/dequant_swiglu_quant_data/output_y.bin", y, ySize);
    WriteFile(path + "/dequant_swiglu_quant_data/output_scale.bin", scale, scaleSize);

    // ---- golden comparison: this is what makes the topkweight multiply verified ----
    std::vector<int8_t> goldenY(inDimx * outDimy);
    std::vector<float> goldenScale(inDimx);
    ReadFile(path + "/dequant_swiglu_quant_data/golden_y.bin", goldenY.size() * sizeof(int8_t),
             goldenY.data(), goldenY.size() * sizeof(int8_t));
    ReadFile(path + "/dequant_swiglu_quant_data/golden_scale.bin", goldenScale.size() * sizeof(float),
             goldenScale.data(), goldenScale.size() * sizeof(float));

    const int8_t *yPtr = reinterpret_cast<const int8_t *>(y);
    const float *scalePtr = reinterpret_cast<const float *>(scale);

    // scale: linear in |topkweight[row]|; a removed/wrong multiply makes >=20% rel error.
    size_t scaleBad = 0;
    for (size_t i = 0; i < inDimx; ++i) {
        float ref = goldenScale[i];
        float diff = std::fabs(scalePtr[i] - ref);
        float tol = 1e-2f * std::fabs(ref) + 1e-6f;
        if (diff > tol) {
            ++scaleBad;
        }
    }
    EXPECT_EQ(scaleBad, 0u) << "topkweight scale mismatch on " << scaleBad
                            << " rows (per-row scale must scale with |topkweight|)";

    // y: equal up to int8 rounding (allow off-by-one). A removed/wrong-sign multiply
    // flips y on the negative-topkweight rows (~37% of rows), far above this budget.
    size_t total = inDimx * outDimy;
    size_t yBad = 0;
    for (size_t i = 0; i < total; ++i) {
        if (std::abs(static_cast<int>(yPtr[i]) - static_cast<int>(goldenY[i])) > 1) {
            ++yBad;
        }
    }
    EXPECT_LE(yBad, total / 200) << "topkweight y mismatch on " << yBad << "/" << total
                                 << " elements (sign of topkweight not applied?)";

    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)weightScale);
    AscendC::GmFree((void *)activationScale);
    AscendC::GmFree((void *)quantScale);
    AscendC::GmFree((void *)groupIndex);
    AscendC::GmFree((void *)topkWeight);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)scale);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);

    free(path_);
}
