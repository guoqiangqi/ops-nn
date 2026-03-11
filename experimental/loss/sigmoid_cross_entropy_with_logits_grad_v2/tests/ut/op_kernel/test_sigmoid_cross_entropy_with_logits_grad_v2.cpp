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
 * \file test_sigmoid_cross_entropy_with_logits_grad_v2.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cstring>
#include <memory>
#include "gtest/gtest.h"
#include "data_utils.h"
#include "../op_host/sigmoid_cross_entropy_with_logits_grad_v2_tiling.h"
#define SIGMOID_CE_GRAD_V2_UT 1
#include "../../../op_kernel/sigmoid_cross_entropy_with_logits_grad_v2.cpp"
#include "tikicpulib.h"

#ifdef DT_FLOAT
#undef DT_FLOAT
#endif
#ifdef FORMAT_ND
#undef FORMAT_ND
#endif

#include "tiling_context_faker.h"

struct TilingInfo {
    int64_t tilingKey = -1;
    std::vector<int64_t> workspaceSizes;
    std::unique_ptr<uint8_t[]> tilingData;
    size_t tilingDataSize = 0;
    size_t blockNum = 0;
};

bool ExecuteTiling(const gert::TilingContextPara& tilingContextPara, ::TilingInfo& tilingInfo);

class SigmoidCEGradV2Test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "sigmoid_ce_grad_v2_test SetUp" << std::endl;
        const std::string cmd = "cp -rf " + dataPath + " ./";
        system(cmd.c_str());
        system("chmod -R 755 ./sigmoid_cross_entropy_with_logits_grad_v2_data/");
    }
    static void TearDownTestCase()
    {
        std::cout << "sigmoid_ce_grad_v2_test TearDown" << std::endl;
    }

private:
    const static std::string rootPath;
    const static std::string dataPath;
};

const std::string SigmoidCEGradV2Test::rootPath = "../../../../experimental/";
const std::string SigmoidCEGradV2Test::dataPath =
    rootPath + "math/sigmoid_cross_entropy_with_logits_grad_v2/tests/ut/op_kernel/"
               "sigmoid_cross_entropy_with_logits_grad_v2_data";

template <typename T1, typename T2>
inline T1 CeilAlign(T1 a, T2 b)
{
    return (a + b - 1) / b * b;
}

TEST_F(SigmoidCEGradV2Test, test_case_float32_no_weight)
{
    optiling::SigmoidGradV2CompileInfo compileInfo = {64, 262144, false};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"reduction", Ops::Math::AnyValue::CreateFrom<std::string>("none")}
    };
    gert::TilingContextPara tilingContextPara(
        "SigmoidCrossEntropyWithLogitsGradV2",
        {
            {{{64, 64}, {64, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{64, 64}, {64, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{64, 64}, {64, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{64, 64}, {64, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        attrs,
        &compileInfo);
    ::TilingInfo tilingInfo;
    auto tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_EQ(tilingRet, true);

    system("cd ./sigmoid_cross_entropy_with_logits_grad_v2_data/ && python3 gen_data.py '(64, 64)' 'float32' 'none' 'none' 'none'");
    uint32_t dataCount = 64 * 64;
    size_t inputByteSize = dataCount * sizeof(float);
    size_t outputByteSize = dataCount * sizeof(float);

    std::string fileName = "./sigmoid_cross_entropy_with_logits_grad_v2_data/float32_predict.bin";
    uint8_t* predict = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    ReadFile(fileName, inputByteSize, predict, inputByteSize);
    fileName = "./sigmoid_cross_entropy_with_logits_grad_v2_data/float32_target.bin";
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    ReadFile(fileName, inputByteSize, target, inputByteSize);
    fileName = "./sigmoid_cross_entropy_with_logits_grad_v2_data/float32_dout.bin";
    uint8_t* dout = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    ReadFile(fileName, inputByteSize, dout, inputByteSize);

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(tilingInfo.workspaceSizes[0]);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingInfo.tilingDataSize);
    std::memcpy(tiling, tilingInfo.tilingData.get(), tilingInfo.tilingDataSize);
    ICPU_SET_TILING_KEY(tilingInfo.tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(sigmoid_cross_entropy_with_logits_grad_v2,
        tilingInfo.blockNum,
        predict,
        target,
        dout,
        nullptr,
        nullptr,
        grad,
        workspace,
        tiling);

    fileName = "./sigmoid_cross_entropy_with_logits_grad_v2_data/float32_output_sigmoid_cross_entropy_with_logits_grad_v2.bin";
    WriteFile(fileName, grad, outputByteSize);

    AscendC::GmFree((void*)(predict));
    AscendC::GmFree((void*)(target));
    AscendC::GmFree((void*)(dout));
    AscendC::GmFree((void*)(grad));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./sigmoid_cross_entropy_with_logits_grad_v2_data/ && python3 compare_data.py 'float32'");
}

TEST_F(SigmoidCEGradV2Test, test_case_float32_with_weight_pos_weight_scalar)
{
    optiling::SigmoidGradV2CompileInfo compileInfo = {64, 262144, false};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"reduction", Ops::Math::AnyValue::CreateFrom<std::string>("mean")}
    };
    gert::TilingContextPara tilingContextPara(
        "SigmoidCrossEntropyWithLogitsGradV2",
        {
            {{{64, 64}, {64, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{64, 64}, {64, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{64, 64}, {64, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{64, 64}, {64, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        attrs,
        &compileInfo);
    ::TilingInfo tilingInfo;
    auto tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_EQ(tilingRet, true);

    system("cd ./sigmoid_cross_entropy_with_logits_grad_v2_data/ && python3 gen_data.py '(64, 64)' 'float32' '(64,)' '(1,)' 'mean'");
    uint32_t dataCount = 64 * 64;
    size_t inputByteSize = dataCount * sizeof(float);
    size_t outputByteSize = dataCount * sizeof(float);
    size_t weightByteSize = 64 * sizeof(float);
    size_t posWeightByteSize = sizeof(float);

    std::string fileName = "./sigmoid_cross_entropy_with_logits_grad_v2_data/float32_predict.bin";
    uint8_t* predict = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    ReadFile(fileName, inputByteSize, predict, inputByteSize);
    fileName = "./sigmoid_cross_entropy_with_logits_grad_v2_data/float32_target.bin";
    uint8_t* target = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    ReadFile(fileName, inputByteSize, target, inputByteSize);
    fileName = "./sigmoid_cross_entropy_with_logits_grad_v2_data/float32_dout.bin";
    uint8_t* dout = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    ReadFile(fileName, inputByteSize, dout, inputByteSize);
    fileName = "./sigmoid_cross_entropy_with_logits_grad_v2_data/float32_weight.bin";
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(CeilAlign(weightByteSize, 32));
    ReadFile(fileName, weightByteSize, weight, weightByteSize);
    fileName = "./sigmoid_cross_entropy_with_logits_grad_v2_data/float32_pos_weight.bin";
    uint8_t* posWeight = (uint8_t*)AscendC::GmAlloc(CeilAlign(posWeightByteSize, 32));
    ReadFile(fileName, posWeightByteSize, posWeight, posWeightByteSize);

    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(tilingInfo.workspaceSizes[0]);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingInfo.tilingDataSize);
    std::memcpy(tiling, tilingInfo.tilingData.get(), tilingInfo.tilingDataSize);
    ICPU_SET_TILING_KEY(tilingInfo.tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(sigmoid_cross_entropy_with_logits_grad_v2,
        tilingInfo.blockNum,
        predict,
        target,
        dout,
        weight,
        posWeight,
        grad,
        workspace,
        tiling);

    fileName = "./sigmoid_cross_entropy_with_logits_grad_v2_data/float32_output_sigmoid_cross_entropy_with_logits_grad_v2.bin";
    WriteFile(fileName, grad, outputByteSize);

    AscendC::GmFree((void*)(predict));
    AscendC::GmFree((void*)(target));
    AscendC::GmFree((void*)(dout));
    AscendC::GmFree((void*)(weight));
    AscendC::GmFree((void*)(posWeight));
    AscendC::GmFree((void*)(grad));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./sigmoid_cross_entropy_with_logits_grad_v2_data/ && python3 compare_data.py 'float32'");
}
