/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../test_quant_batch_matmul_v3_utils.h"
#include "arch35/quant_batch_matmul_v3_tiling_data.h"

using namespace std;

#define PARAM_LIST_DEF GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR offset,\
                       GM_ADDR bias, GM_ADDR perTokenScale, GM_ADDR y,\
                       GM_ADDR workspace, GM_ADDR tiling

#define PARAM_LIST x1, x2, scale, offset, bias, perTokenScale, y, workspace, tiling

template <int TPL_ATRANS, int TPL_BTRANS, int TPL_BIASMODE, int TPL_KERNELTYPE>
__global__ __aicore__ void quant_batch_matmul_v3(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR offset, GM_ADDR bias, GM_ADDR pertokenScale, GM_ADDR y,
    GM_ADDR workSpace, GM_ADDR tiling);

using QuantBatchMatmulAptFunc = void (*)(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR);

static std::unordered_map<uint64_t, QuantBatchMatmulAptFunc> funcMapApt =
    {{260UL, quant_batch_matmul_v3<0, 1, 0, 1>}};

class qbmm_test : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        cout << "qbmm_test SetUp\n" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "qbmm_test TearDown\n" << endl;

    }
};

TEST_F(qbmm_test, test_case_)
{
    auto casesParams910_95 = QuantBatchMatmulV3TestUtils::GetParams("Ascend910_95", "quant_batch_matmul_v3");
    for (auto& param : casesParams910_95) {
        std::function<void(PARAM_LIST_DEF)> func = [&param](PARAM_LIST_DEF){
            auto key = param.tilingKey;
            auto it = funcMapApt.find(key);
            if (it != funcMapApt.end()) {
                it->second(PARAM_LIST);
            } else {
                throw std::runtime_error("Unsupported tilingKey.");
            }
        };
        auto M = param.m;
        auto K = param.k;
        auto N = param.n;
        auto batchA = param.batchA;
        auto batchB = param.batchB;
        auto batchC = param.batchC;
        auto biasFlag = param.biasFlag;
        auto offsetFlag = param.offsetFlag;
        auto pertokenFlag = param.pertokenFlag;
        auto blockDim = param.blockDim;
        size_t shape_x1 = batchA * M * K * sizeof(int8_t);
        size_t shape_x2 = batchB * K * N * sizeof(int8_t);
        size_t shape_scale = N * sizeof(uint64_t);
        size_t shape_y = batchC * M * N * sizeof(uint32_t);
        size_t tiling_data_size = sizeof(DequantBmm::QuantBatchMatmulV3TilingDataParams);
        size_t workspace_size = 16 * 1024 * 1024 + 50 * 1024 * 1024;
        uint8_t *x1 = (uint8_t *)AscendC::GmAlloc(shape_x1);
        uint8_t *x2 = (uint8_t *)AscendC::GmAlloc(shape_x2);
        uint8_t *scale = (uint8_t *)AscendC::GmAlloc(shape_scale);
        uint8_t *y = (uint8_t *)AscendC::GmAlloc(shape_y);
        uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspace_size);
        uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tiling_data_size);
        uint8_t *bias = nullptr;
        uint8_t *offset = nullptr;
        uint8_t *pertokenScale = nullptr;
        
        memset(x1, 1, shape_x1);
        memset(x2, 1, shape_x2);
        memset(scale, 1, shape_scale);
        memset(y, 0, shape_y);
        memset(workspace, 0, workspace_size);

        std::vector<std::string> tilingDataStr;
        QuantBatchMatmulV3TestUtils::SplitStr2Vec(param.tilingData, " ", tilingDataStr);
        std::vector<int32_t> tilingDataInt;
        tilingDataInt.reserve(tilingDataStr.size());
        for (auto &tilingValue : tilingDataStr) {
            tilingDataInt.push_back(atoi(tilingValue.c_str()));
        }
        ASSERT_EQ(tilingDataInt.size() * sizeof(int32_t), tiling_data_size);
        memcpy(tiling, tilingDataInt.data(), tiling_data_size);
        AscendC::SetKernelMode(KernelMode::MIX_MODE);

        ICPU_RUN_KF(func, std::min(QuantBatchMatmulV3TestUtils::MAX_BLOCK_DIM, param.blockDim), x1, x2, scale, offset, bias, pertokenScale, y, workspace, tiling);
        AscendC::GmFree((void *)x1);
        AscendC::GmFree((void *)x2);
        AscendC::GmFree((void *)scale);
        if (biasFlag) AscendC::GmFree((void *)bias);
        if (pertokenFlag) AscendC::GmFree((void *)pertokenScale);
        if (offsetFlag) AscendC::GmFree((void *)offset);
        AscendC::GmFree((void *)y);
        AscendC::GmFree((void *)workspace);
        AscendC::GmFree((void *)tiling);
    }
}