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
#include "tiling_case_executor.h"
// lp_loss 不再提供独立 tiling 头文件，测试内联编译期信息定义。
#include "../../../op_kernel/lp_loss_tiling_data.h"

using namespace std;

struct LpLossCompileInfo {
    int32_t totalCoreNum = 0;
    int64_t ubSize = 0;
    bool isRegbase = false;
};

// 声明 Kernel 入口
extern "C" __global__ __aicore__ void lp_loss(GM_ADDR predict, GM_ADDR label, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling);

class LpLossTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "lp_loss_test SetUp" << std::endl;
        const string cmd = "cp -rf " + dataPath + " ./";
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

const std::string LpLossTest::rootPath = "../../../../";
const std::string LpLossTest::dataPath = rootPath + "custom_op/lp_loss/tests/ut/op_kernel/lp_loss_data"; 

template <typename T1, typename T2>
inline T1 CeilAlign(T1 a, T2 b)
{
    return (a + b - 1) / b * b;
}

TEST_F(LpLossTest, test_case_float32_1)
{
    optiling::LpLossCompileInfo compileInfo = {64, 262144, false};
    gert::TilingContextPara tilingContextPara(
        "LpLoss",
        {
            {{{256, 32}, {256, 32}}, ge::DT_FLOAT, ge::FORMAT_ND}, // predict
            {{{256, 32}, {256, 32}}, ge::DT_FLOAT, ge::FORMAT_ND}, // label
        },
        {
            {{{256, 32}, {256, 32}}, ge::DT_FLOAT, ge::FORMAT_ND}, // output
        },
        &compileInfo);
    
    TilingInfo tilingInfo;
    auto tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_EQ(tilingRet, true);

    // [关键修正] 手动覆盖 TilingData 中的 reduction 属性
    // 因为 UT 环境未传递 attributes，Tiling 默认设为 mean(1)
    // 但 gen_data.py 生成的是 element-wise 的向量结果，所以这里强制改为 none(0)
    if (tilingInfo.tilingDataSize >= sizeof(LpLossTilingData)) {
        LpLossTilingData* data = (LpLossTilingData*)tilingInfo.tilingData.get();
        data->reduction = 0; // Force "none"
        // totalNum 应该已经在 Tiling 中正确设置，无需修改
    }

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
    if (tilingInfo.workspaceSizes.size() > 0 && tilingInfo.workspaceSizes[0] > 0) {
        workspace = (uint8_t*)AscendC::GmAlloc(tilingInfo.workspaceSizes[0]);
    }
    
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingInfo.tilingDataSize);
    std::memcpy(tiling, tilingInfo.tilingData.get(), tilingInfo.tilingDataSize);
    
    ICPU_SET_TILING_KEY(tilingInfo.tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF(lp_loss, tilingInfo.blockNum, predict, label, output, workspace, tiling);

    std::string fileNameOut = "./lp_loss_data/float32_output_y.bin";
    WriteFile(fileNameOut, output, outputByteSize);

    AscendC::GmFree((void*)predict);
    AscendC::GmFree((void*)label);
    AscendC::GmFree((void*)output);
    if(workspace) AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./lp_loss_data/ && python3 compare_data.py 'float32'");
}