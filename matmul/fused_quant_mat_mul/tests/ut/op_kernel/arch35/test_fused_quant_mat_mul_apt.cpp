/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#include "../test_fused_quant_mat_mul_utils.h"
#include "../../../../../quant_batch_matmul_v3/op_kernel/arch35/quant_batch_matmul_v3_tiling_data.h"

using namespace std;

#define PARAM_LIST_DEF                                                                                         \
    GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR x2Scale, GM_ADDR yScale, GM_ADDR x1Offset, \
        GM_ADDR x2Offset, GM_ADDR yOffset, GM_ADDR x2Table, GM_ADDR x3, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling

#define PARAM_LIST \
    x1, x2, bias, x1_scale, x2Scale, yScale, x1Offset, x2Offset, yOffset, x2Table, x3, y, workSpace, tiling

template <int TPL_ATRANS, int TPL_BTRANS, int TPL_BIASMODE, int TPL_KERNELTYPE, int TPL_OPTYPE>
__global__ __aicore__ void fused_quant_mat_mul(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR x2Scale, GM_ADDR yScale, GM_ADDR x1Offset,
    GM_ADDR x2Offset, GM_ADDR yOffset, GM_ADDR x2Table, GM_ADDR x3, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling);

using FusedQuantMatMulAptFunc = void (*)(
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
    GM_ADDR);

static std::unordered_map<uint64_t, FusedQuantMatMulAptFunc> funcMapApt = {
    {4352UL, fused_quant_mat_mul<0, 0, 0, 1, 1>}, // relu al1全载
    {4096UL, fused_quant_mat_mul<0, 0, 0, 0, 1>}, // relu asw
    {8192UL, fused_quant_mat_mul<0, 0, 0, 0, 2>}  // swiglu
};

class fqmm_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "fqmm_test SetUp\n" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "fqmm_test TearDown\n" << endl;
    }
};

TEST_F(fqmm_test, test_case_1)
{
    auto casesParams = FusedQuantMatMulTestUtils::GetParams("MC62CM12AA", "fused_quant_mat_mul_relu");
    for (auto& param : casesParams) {
        std::function<void(PARAM_LIST_DEF)> func = [&param](PARAM_LIST_DEF) {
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
        auto yOffsetFlag = param.yOffsetFlag;
        auto x1ScaleFlag = param.x1ScaleFlag;
        auto biasFlag = param.biasFlag;
        auto x3Flag = param.x3Flag;
        auto fusedOpType = param.fusedOpType;
        auto blockDim = param.blockDim;
        size_t shape_x1 = batchA * M * K * sizeof(int8_t);
        size_t shape_x2 = batchB * K * N * sizeof(int8_t);
        size_t shape_x2_scale = N * sizeof(uint64_t);
        size_t shape_y = batchC * M * N * sizeof(uint32_t);
        size_t tiling_data_size = sizeof(DequantBmm::QuantBatchMatmulV3TilingDataParams);
        if (fusedOpType == "swiglu"){
            tiling_data_size = sizeof(FusedQuantMatmulSwigluTilingData);
        }
        size_t workspace_size = 16 * 1024 * 1024 + 50 * 1024 * 1024;
        uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(shape_x1);
        uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(shape_x2);
        uint8_t* x2_scale = (uint8_t*)AscendC::GmAlloc(shape_x2_scale);
        uint8_t* y = (uint8_t*)AscendC::GmAlloc(shape_y);
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspace_size);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
        uint8_t* bias = nullptr;
        uint8_t* yOffset = nullptr;
        uint8_t* x1_scale = nullptr;

        uint8_t* x3 = nullptr;
        if(x3Flag && fusedOpType == "swiglu") {
            size_t shape_x3 = N * sizeof(float);
            x3 = (uint8_t*)AscendC::GmAlloc(shape_x3);
            memset(x3, 1, shape_x3);
        }
        memset(x1, 1, shape_x1);
        memset(x2, 1, shape_x2);
        memset(x2_scale, 1, shape_x2_scale);
        memset(y, 0, shape_y);
        memset(workspace, 0, workspace_size);

        std::vector<std::string> tilingDataStr;
        FusedQuantMatMulTestUtils::SplitStr2Vec(param.tilingData, " ", tilingDataStr);
        std::vector<int32_t> tilingDataInt;
        tilingDataInt.reserve(tilingDataStr.size());
        for (auto& tilingValue : tilingDataStr) {
            tilingDataInt.push_back(atoi(tilingValue.c_str()));
        }
        ASSERT_EQ(tilingDataInt.size() * sizeof(int32_t), tiling_data_size);
        memcpy(tiling, tilingDataInt.data(), tiling_data_size);
        AscendC::SetKernelMode(KernelMode::MIX_MODE);

        ICPU_RUN_KF(
            func, std::min(FusedQuantMatMulTestUtils::MAX_BLOCK_DIM, param.blockDim), x1, x2, bias, x1_scale, x2_scale,
            nullptr, nullptr, nullptr, yOffset, nullptr, x3, y, workspace, tiling);
        AscendC::GmFree((void*)x1);
        AscendC::GmFree((void*)x2);
        AscendC::GmFree((void*)x2_scale);
        if (biasFlag)
            AscendC::GmFree((void*)bias);
        if (x1ScaleFlag)
            AscendC::GmFree((void*)x1_scale);
        if (yOffsetFlag)
            AscendC::GmFree((void*)yOffset);
        if (x3Flag)
            AscendC::GmFree((void*)x3);
        AscendC::GmFree((void*)y);
        AscendC::GmFree((void*)workspace);
        AscendC::GmFree((void*)tiling);
    }
}


TEST_F(fqmm_test, test_case_2)
{
    auto casesParams = FusedQuantMatMulTestUtils::GetParams("MC62CM12AA", "fused_quant_mat_mul_swiglu");
    for (auto& param : casesParams) {
        std::function<void(PARAM_LIST_DEF)> func = [&param](PARAM_LIST_DEF) {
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
        auto yOffsetFlag = param.yOffsetFlag;
        auto x1ScaleFlag = param.x1ScaleFlag;
        auto biasFlag = param.biasFlag;
        auto x3Flag = param.x3Flag;
        auto fusedOpType = param.fusedOpType;
        auto blockDim = param.blockDim;
        size_t shape_x1 = batchA * M * K * sizeof(int8_t);
        size_t shape_x2 = batchB * K * N * sizeof(int8_t) / 2;
        size_t shape_x2_scale = 2 * N * sizeof(uint64_t);
        size_t shape_y = batchC * M * N * sizeof(int8_t);
        size_t tiling_data_size = sizeof(DequantBmm::QuantBatchMatmulV3TilingDataParams);
        if (fusedOpType == "swiglu"){
            tiling_data_size = sizeof(FusedQuantMatmulSwigluTilingData);
        }
        size_t workspace_size = 16 * 1024 * 1024 + 50 * 1024 * 1024;
        uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(shape_x1);
        uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(shape_x2);
        uint8_t* x2_scale = (uint8_t*)AscendC::GmAlloc(shape_x2_scale);
        uint8_t* y = (uint8_t*)AscendC::GmAlloc(shape_y);
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspace_size);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
        uint8_t* bias = nullptr;
        uint8_t* yOffset = nullptr;
        uint8_t* x1_scale = nullptr;

        uint8_t* x3 = nullptr;
        if(x3Flag && fusedOpType == "swiglu") {
            size_t shape_x3 = N * sizeof(float);
            x3 = (uint8_t*)AscendC::GmAlloc(shape_x3);
            memset(x3, 1, shape_x3);
        }
        memset(x1, 1, shape_x1);
        memset(x2, 1, shape_x2);
        memset(x2_scale, 1, shape_x2_scale);
        memset(y, 0, shape_y);
        memset(workspace, 0, workspace_size);

        std::vector<std::string> tilingDataStr;
        FusedQuantMatMulTestUtils::SplitStr2Vec(param.tilingData, " ", tilingDataStr);
        std::vector<int32_t> tilingDataInt;
        tilingDataInt.reserve(tilingDataStr.size());
        for (auto& tilingValue : tilingDataStr) {
            tilingDataInt.push_back(atoi(tilingValue.c_str()));
        }
        ASSERT_EQ(tilingDataInt.size() * sizeof(int32_t), tiling_data_size);
        memcpy(tiling, tilingDataInt.data(), tiling_data_size);
        AscendC::SetKernelMode(KernelMode::MIX_MODE);

        ICPU_RUN_KF(
            func, std::min(FusedQuantMatMulTestUtils::MAX_BLOCK_DIM, param.blockDim), x1, x2, bias, x1_scale, x2_scale,
            nullptr, nullptr, nullptr, yOffset, nullptr, x3, y, workspace, tiling);
        AscendC::GmFree((void*)x1);
        AscendC::GmFree((void*)x2);
        AscendC::GmFree((void*)x2_scale);
        if (biasFlag)
            AscendC::GmFree((void*)bias);
        if (x1ScaleFlag)
            AscendC::GmFree((void*)x1_scale);
        if (yOffsetFlag)
            AscendC::GmFree((void*)yOffset);
        if (x3Flag)
            AscendC::GmFree((void*)x3);
        AscendC::GmFree((void*)y);
        AscendC::GmFree((void*)workspace);
        AscendC::GmFree((void*)tiling);
    }
}