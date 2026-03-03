/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

/*!
 * \file test_lp_loss.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
// lp_loss 不再提供独立 tiling 头文件，测试内联编译期信息定义。
#include "../../../op_kernel/lp_loss_tiling_data.h"
#include "../../../op_kernel/lp_loss.cpp"

class LpLossTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "lp_loss_test SetUp" << std::endl;
        const std::string cmd = "cp -rf " + dataPath + " ./";
        system(cmd.c_str());
        system("chmod -R 755 ./lp_loss_data/");
    }
    static void TearDownTestCase()
    {
        std::cout << "lp_loss_test TearDown" << std::endl;
    }

private:
    const static std::string rootPath;
    const static std::string dataPath;
};

const std::string LpLossTest::rootPath = "../../../../experimental/";
const std::string LpLossTest::dataPath = rootPath + "math/lp_loss/tests/ut/op_kernel/lp_loss_data";

template <typename T1, typename T2>
inline T1 CeilAlign(T1 a, T2 b)
{
    return (a + b - 1) / b * b;
}

TEST_F(LpLossTest, test_case_float32_1)
{
    // 生成数据
    system("cd ./lp_loss_data/ && python3 gen_data.py '(256, 32)' 'float32'");
    
    uint32_t dataCount = 256 * 32;
    size_t inputByteSize = dataCount * sizeof(float);
    
    std::string fileNamePredict = "./lp_loss_data/float32_input1_predict.bin";
    std::string fileNameLabel = "./lp_loss_data/float32_input2_label.bin";

    uint8_t* predict = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    uint8_t* label = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    
    ReadFile(fileNamePredict, inputByteSize, predict, inputByteSize);
    ReadFile(fileNameLabel, inputByteSize, label, inputByteSize);

    size_t outputByteSize = dataCount * sizeof(float);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));

    uint8_t* workspace = nullptr;

    // 手动构造 tiling 数据（参考 real_div 样例）
    LpLossTilingData tilingData = {};
    tilingData.totalNum = dataCount;
    tilingData.coreNum = 1;
    tilingData.smallCoreDataNum = dataCount;
    tilingData.bigCoreDataNum = dataCount;
    tilingData.finalBigTileNum = 1;
    tilingData.finalSmallTileNum = 1;
    tilingData.tileDataNum = dataCount;
    tilingData.smallTailDataNum = dataCount;
    tilingData.bigTailDataNum = dataCount;
    tilingData.tailBlockNum = 0;
    tilingData.reduction = 0; // element-wise
    tilingData.bufferNum = 1;

    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(LPLOSS_TPL_SCH_MODE_1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    auto func = lp_loss<LPLOSS_TPL_SCH_MODE_1>;
    ICPU_RUN_KF(func, blockDim, predict, label, output, workspace, (uint8_t*)(&tilingData));

    std::string fileNameOut = "./lp_loss_data/float32_output_y.bin";
    WriteFile(fileNameOut, output, outputByteSize);

    AscendC::GmFree((void*)predict);
    AscendC::GmFree((void*)label);
    AscendC::GmFree((void*)output);
    if(workspace) AscendC::GmFree((void*)workspace);

    system("cd ./lp_loss_data/ && python3 compare_data.py 'float32'");
}