/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Pei Haobo<@xiaopei-1>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif
#include "../../../op_kernel/huber_loss_grad.cpp"
#include "../../../op_kernel/huber_loss_grad_tiling_data.h"
#include <cstdint>

using namespace std;

class huber_loss_grad_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "huber_loss_grad_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "huber_loss_grad_test TearDown\n" << endl;
    }
};

TEST_F(huber_loss_grad_test, test_case_0)
{
    size_t predictionsByteSize = 32 * 4 * 4 * 4 * sizeof(float);
    size_t targetsByteSize = 32 * 4 * 4 * 4 * sizeof(float);
    size_t gradOutputByteSize = 32 * 4 * 4 * 4 * sizeof(float);
    size_t tiling_data_size = sizeof(HuberLossGradTilingData);
    uint32_t numBlocks = 8;

    uint8_t* predictions = (uint8_t*)AscendC::GmAlloc(predictionsByteSize);
    uint8_t* targets = (uint8_t*)AscendC::GmAlloc(targetsByteSize);
    uint8_t* grad_output = (uint8_t*)AscendC::GmAlloc(gradOutputByteSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    HuberLossGradTilingData* tilingDatafromBin = reinterpret_cast<HuberLossGradTilingData*>(tiling);

    uint32_t totalNum = 32 * 4 * 4 * 4;
    tilingDatafromBin->inputNum = totalNum;
    tilingDatafromBin->tileDataNum = 256;
    tilingDatafromBin->bigCoreDataNum = totalNum / numBlocks;
    tilingDatafromBin->smallCoreDataNum = totalNum / numBlocks;
    tilingDatafromBin->tailBlockNum = 0;
    tilingDatafromBin->finalBigTileNum = (tilingDatafromBin->bigCoreDataNum + tilingDatafromBin->tileDataNum - 1) / tilingDatafromBin->tileDataNum;
    tilingDatafromBin->finalSmallTileNum = tilingDatafromBin->finalBigTileNum;
    tilingDatafromBin->bigTailDataNum = tilingDatafromBin->tileDataNum;
    tilingDatafromBin->smallTailDataNum = tilingDatafromBin->tileDataNum;
    tilingDatafromBin->delta = 1.0f;

    auto HuberLossGradKernel = [](GM_ADDR predictions, GM_ADDR targets, GM_ADDR grad_output, GM_ADDR workspace, GM_ADDR tiling) {
        ::huber_loss_grad<0>(predictions, targets, grad_output, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(HuberLossGradKernel,
        numBlocks,
        predictions,
        targets,
        grad_output,
        workspace,
        (uint8_t *)(tilingDatafromBin));

    AscendC::GmFree(predictions);
    AscendC::GmFree(targets);
    AscendC::GmFree(grad_output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}
