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
#include <cstring>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

#include "../../../op_kernel/l1_loss_grad.cpp"

using namespace std;

class L1LossGradTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "L1LossGradTest SetUp" << std::endl;
        const string cmd = "cp -rf " + dataPath + " ./";
        system(cmd.c_str());
        system("chmod -R 755 ./l1_loss_grad_data/");
    }

    static void TearDownTestCase() {
        std::cout << "L1LossGradTest TearDown" << std::endl;
    }

private:
    const static std::string rootPath;
    const static std::string dataPath;
};

const std::string L1LossGradTest::rootPath = "../../../../experimental/";
const std::string L1LossGradTest::dataPath = rootPath + "math/l1_loss_grad/tests/ut/op_kernel/l1_loss_grad_data";

template <typename T1, typename T2>
inline T1 CeilAlign(T1 a, T2 b)
{
    return (a + b - 1) / b * b;
}

static void RunL1LossGradCase(const std::string &dtype, uint32_t dataCount, const std::string &reduction,
                              uint64_t dtypeId, size_t typeSize)
{
    system("pwd");
    system("ls -la l1_loss_grad_data 2>/dev/null || echo 'l1_loss_grad_data not found'");

    size_t totalSize = dataCount * typeSize;

    std::string cmd = "cd ./l1_loss_grad_data && python3 gen_data.py '(" + std::to_string(dataCount) + ",)' '" +
                      dtype + "' '" + reduction + "'";
    int ret = system(cmd.c_str());
    ASSERT_EQ(ret, 0);

    L1LossGradTilingData tilingData;
    tilingData.smallCoreDataNum = dataCount;
    tilingData.bigCoreDataNum = dataCount;
    tilingData.finalBigTileNum = 1;
    tilingData.finalSmallTileNum = 1;
    tilingData.tileDataNum = dataCount;
    tilingData.smallTailDataNum = dataCount;
    tilingData.bigTailDataNum = dataCount;
    tilingData.tailBlockNum = 1;
    tilingData.scaleValue = (reduction == "mean") ? (1.0f / static_cast<float>(dataCount)) : 1.0f;
    tilingData.dtype = dtypeId;

    uint8_t* grads = (uint8_t*)AscendC::GmAlloc(CeilAlign(totalSize, 32));
    uint8_t* predict = (uint8_t*)AscendC::GmAlloc(CeilAlign(totalSize, 32));
    uint8_t* label = (uint8_t*)AscendC::GmAlloc(CeilAlign(totalSize, 32));
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(totalSize, 32));
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(L1LossGradTilingData));

    size_t fileSize = 0;
    ReadFile("./l1_loss_grad_data/" + dtype + "_grads.bin", fileSize, grads, totalSize);
    ReadFile("./l1_loss_grad_data/" + dtype + "_predict.bin", fileSize, predict, totalSize);
    ReadFile("./l1_loss_grad_data/" + dtype + "_label.bin", fileSize, label, totalSize);

    std::memcpy(tiling, &tilingData, sizeof(L1LossGradTilingData));

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto func = l1_loss_grad;
    ICPU_RUN_KF(func, 1, grads, predict, label, y, workspace, tiling);

    WriteFile("./l1_loss_grad_data/" + dtype + "_output_kernel.bin", y, totalSize);

    cmd = "cd ./l1_loss_grad_data && python3 compare_data.py '" + dtype + "'";
    ret = system(cmd.c_str());
    ASSERT_EQ(ret, 0);

    AscendC::GmFree((void*)grads);
    AscendC::GmFree((void*)predict);
    AscendC::GmFree((void*)label);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

TEST_F(L1LossGradTest, test_float32_mean_64)
{
    RunL1LossGradCase("float32", 64, "mean", 0, sizeof(float));
}

TEST_F(L1LossGradTest, test_float16_mean_64)
{
    RunL1LossGradCase("float16", 64, "mean", 1, sizeof(half));
}

TEST_F(L1LossGradTest, test_bfloat16_mean_64)
{
    RunL1LossGradCase("bfloat16", 64, "mean", 2, sizeof(uint16_t));
}