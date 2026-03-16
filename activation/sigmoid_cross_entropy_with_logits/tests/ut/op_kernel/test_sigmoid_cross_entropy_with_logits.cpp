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
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif
#include "../../../op_kernel/sigmoid_cross_entropy_with_logits.cpp"
#include "../../../op_kernel/sigmoid_cross_entropy_with_logits_tiling_data.h"
#include <cstdint>

using namespace std;

class sigmoid_xent_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "sigmoid_xent_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "sigmoid_xent_test TearDown\n" << endl;
    }
};

TEST_F(sigmoid_xent_test, test_case_0)
{
    // 简单场景：totalElements = 16
    size_t elems = 16;
    size_t byteSize = elems * sizeof(float);
    size_t tiling_data_size = sizeof(SigmoidCrossEntropyWithLogitsTilingData);
    uint32_t blockDim = 1;

    float* logits = (float*)AscendC::GmAlloc(byteSize);
    float* labels = (float*)AscendC::GmAlloc(byteSize);
    float* loss = (float*)AscendC::GmAlloc(byteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 4);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    for (int i = 0; i < (int)elems; ++i) {
        logits[i] = static_cast<float>(i) - 8.0f; // some negative and positive values
        labels[i] = (i % 2 == 0) ? 1.0f : 0.0f;
        loss[i] = 0.0f;
    }

    SigmoidCrossEntropyWithLogitsTilingData* tilingDatafromBin = reinterpret_cast<SigmoidCrossEntropyWithLogitsTilingData*>(tiling);
    tilingDatafromBin->totalElements = elems;
    tilingDatafromBin->tileNum = 1;
    tilingDatafromBin->tileDataNum = static_cast<uint32_t>(elems);
    tilingDatafromBin->reduction = 0; // none

    auto SigmoidKernel = [](GM_ADDR logits, GM_ADDR labels, GM_ADDR loss, GM_ADDR workspace, GM_ADDR tiling) {
        ::sigmoid_cross_entropy_with_logits<0>(logits, labels, loss, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(SigmoidKernel,
        blockDim,
        (GM_ADDR)logits,
        (GM_ADDR)labels,
        (GM_ADDR)loss,
        (GM_ADDR)workspace,
        (GM_ADDR)(tilingDatafromBin));

    // 打印输出，便于调试
    for (int i = 0; i < (int)elems; ++i) {
        printf("loss[%d]=%.6f\n", i, loss[i]);
    }

    AscendC::GmFree(logits);
    AscendC::GmFree(labels);
    AscendC::GmFree(loss);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
