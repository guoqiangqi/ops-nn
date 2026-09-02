/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file test_geir_rnn_gen_mask_v2.cpp
 * @brief RnnGenMaskV2 GE IR调用验证：构图执行并与CPU golden结果全量比对
 */

#include <iostream>
#include <fstream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include "assert.h"

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "../../op_graph/rnn_gen_mask_v2_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

uint32_t GetDataTypeSize(DataType dt)
{
    if (dt == ge::DT_FLOAT || dt == ge::DT_INT32 || dt == ge::DT_UINT32) {
        return 4;
    }
    if (dt == ge::DT_FLOAT16 || dt == ge::DT_INT16 || dt == ge::DT_UINT16) {
        return 2;
    }
    return 1;
}

int32_t GenInt32Data(vector<int64_t> shapes, const vector<int32_t>& values, Tensor& tensor, TensorDesc& desc,
                     DataType dtype)
{
    desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (size_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    size_t dataLen = size * GetDataTypeSize(dtype);
    uint8_t* pData = new (std::nothrow) uint8_t[dataLen];
    for (size_t i = 0; i < size; i++) {
        int32_t v = (i < values.size()) ? values[i] : 0;
        memcpy(pData + i * sizeof(int32_t), &v, sizeof(int32_t));
    }
    tensor = Tensor(desc, pData, dataLen);
    return SUCCESS;
}

int32_t GenOnesData(vector<int64_t> shapes, Tensor& tensor, TensorDesc& desc, DataType dtype)
{
    desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (size_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    size_t dataLen = size * GetDataTypeSize(dtype);
    uint8_t* pData = new (std::nothrow) uint8_t[dataLen];
    for (size_t i = 0; i < size; i++) {
        if (dtype == ge::DT_FLOAT) {
            float v = 1.0f;
            memcpy(pData + i * sizeof(float), &v, sizeof(float));
        } else {
            uint16_t v = 0x3C00; // half 1.0
            memcpy(pData + i * sizeof(uint16_t), &v, sizeof(uint16_t));
        }
    }
    tensor = Tensor(desc, pData, dataLen);
    return SUCCESS;
}

#include <chrono>

// 构图并执行一个用例，全量比对golden
int32_t RunCase(DataType dtype, int64_t t, int64_t b, int64_t inputSize, int64_t hidden,
                const vector<int32_t>& seqLength, const string& caseName, double* avgMs = nullptr)
{
    printf("==== %s: T=%lld, B=%lld, H=%lld, dtype=%d ====\n", caseName.c_str(), t, b, hidden, (int)dtype);
    const char* graphName = "e2e_verify_geir_rnn_gen_mask_v2";
    Graph graph(graphName);
    std::vector<ge::Tensor> input;

    auto op1 = op::RnnGenMaskV2("op1");

    // 输入1: seq_length [B]，携带真实序列长度
    vector<int64_t> seqLenShape = {b};
    auto seqLenData = op::Data("seq_len_data");
    TensorDesc seqLenDesc = TensorDesc(ge::Shape(seqLenShape), FORMAT_ND, DT_INT32);
    Tensor seqLenTensor;
    GenInt32Data(seqLenShape, seqLength, seqLenTensor, seqLenDesc, DT_INT32);
    seqLenData.update_input_desc_x(seqLenDesc);
    seqLenData.update_output_desc_y(seqLenDesc);
    input.push_back(seqLenTensor);
    graph.AddOp(seqLenData);
    op1.set_input_seq_length(seqLenData);

    // 输入2: x [T, B, I]，仅用于推导T/B与dtype
    vector<int64_t> xShape = {t, b, inputSize};
    auto xData = op::Data("x_data");
    TensorDesc xDesc = TensorDesc(ge::Shape(xShape), FORMAT_ND, dtype);
    Tensor xTensor;
    GenOnesData(xShape, xTensor, xDesc, dtype);
    xData.update_input_desc_x(xDesc);
    xData.update_output_desc_y(xDesc);
    input.push_back(xTensor);
    graph.AddOp(xData);
    op1.set_input_x(xData);

    // 输出: seq_mask [T, B, H]
    vector<int64_t> outShape = {t, b, hidden};
    TensorDesc outDesc = TensorDesc(ge::Shape(outShape), FORMAT_ND, dtype);
    op1.update_output_desc_seq_mask(outDesc);
    op1.set_attr_hidden_size(hidden);

    graph.SetInputs({seqLenData, xData}).SetOutputs({op1});

    std::map<AscendString, AscendString> buildOptions = {};
    ge::Session* session = new Session(buildOptions);
    if (session == nullptr) {
        printf("%s - ERROR: Create session failed\n", GetTime().c_str());
        return FAILED;
    }
    uint32_t graphId = 0;
    Status ret = session->AddGraph(graphId, graph, buildOptions);
    if (ret != SUCCESS) {
        printf("%s - ERROR: Add graph failed\n", GetTime().c_str());
        delete session;
        return FAILED;
    }

    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graphId, input, output);
    if (ret != SUCCESS) {
        printf("%s - ERROR: Run graph failed\n", GetTime().c_str());
        ge::AscendString errorMsg = ge::GEGetErrorMsgV2();
        std::string errorStr(errorMsg.GetString());
        std::cout << "Error message: " << errorStr << std::endl;
        delete session;
        return FAILED;
    }
    if (avgMs != nullptr) {
        // 性能测量：再跑iter次取平均
        constexpr int32_t iterCount = 10;
        auto startTime = std::chrono::high_resolution_clock::now();
        for (int32_t i = 0; i < iterCount; i++) {
            std::vector<ge::Tensor> tmpOutput;
            (void)session->RunGraph(graphId, input, tmpOutput);
        }
        auto endTime = std::chrono::high_resolution_clock::now();
        *avgMs = std::chrono::duration<double, std::milli>(endTime - startTime).count() / iterCount;
    }
    delete session;

    if (output.empty()) {
        printf("%s - ERROR: output empty\n", GetTime().c_str());
        return FAILED;
    }
    int64_t outShapeSize = output[0].GetTensorDesc().GetShape().GetShapeSize();
    printf("output shape size = %lld, dtype = %d\n", outShapeSize, (int)output[0].GetTensorDesc().GetDataType());
    if (outShapeSize != t * b * hidden) {
        printf("%s - ERROR: output shape size mismatch\n", caseName.c_str());
        return FAILED;
    }

    // golden全量比对: seq_mask[t,b,h] = (t < seq_length[b]) ? 1 : 0
    const uint8_t* outData = output[0].GetData();
    size_t elemSize = GetDataTypeSize(dtype);
    int64_t diffCnt = 0;
    for (int64_t idx = 0; idx < outShapeSize; idx++) {
        int64_t timeStep = idx / (b * hidden);
        int64_t batch = (idx / hidden) % b;
        float expect = (timeStep < seqLength[batch]) ? 1.0f : 0.0f;
        float got = 0.0f;
        if (dtype == ge::DT_FLOAT) {
            float v;
            memcpy(&v, outData + idx * sizeof(float), sizeof(float));
            got = v;
        } else {
            uint16_t v;
            memcpy(&v, outData + idx * sizeof(uint16_t), sizeof(uint16_t));
            got = (v == 0x3C00) ? 1.0f : 0.0f;
        }
        if (got != expect) {
            if (diffCnt < 8) {
                printf("  mismatch idx=%lld t=%lld b=%lld got=%f expect=%f\n", idx, timeStep, batch, got, expect);
            }
            diffCnt++;
        }
    }
    if (diffCnt == 0) {
        printf("%s PASSED: all %lld elements correct.\n", caseName.c_str(), outShapeSize);
        return SUCCESS;
    }
    printf("%s FAILED: %lld elements mismatched.\n", caseName.c_str(), diffCnt);
    return FAILED;
}

int main(int argc, char* argv[])
{
    printf("%s - INFO: Start to initialize ge\n", GetTime().c_str());
    std::map<AscendString, AscendString> globalOptions = {
        {"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}, {"ge.jit_compile", "0"}};
    Status ret = ge::GEInitialize(globalOptions);
    if (ret != SUCCESS) {
        printf("%s - ERROR: Initialize ge failed\n", GetTime().c_str());
        return FAILED;
    }

    int32_t finalRet = SUCCESS;

    // case1: fp32, H=128走BRCB策略(B=16为8的倍数), seq_length含0/T/中间值
    vector<int32_t> seqLen1 = {100, 64, 32, 1, 99, 50, 7, 33, 16, 48, 2, 88, 71, 5, 29, 60};
    if (RunCase(DT_FLOAT, 100, 16, 32, 128, seqLen1, "fp32_brcb") != SUCCESS) {
        finalRet = FAILED;
    }

    // case2: fp32, H=1024超BRCB上限走DUP策略, B非8的倍数
    vector<int32_t> seqLen2 = {16, 0, 7, 1, 15, 8, 3, 12, 5};
    if (RunCase(DT_FLOAT, 16, 9, 32, 1024, seqLen2, "fp32_dup") != SUCCESS) {
        finalRet = FAILED;
    }

    // case3: fp16, H=64走BRCB策略, B=8
    vector<int32_t> seqLen3 = {33, 20, 5, 1, 0, 33, 16, 8};
    if (RunCase(DT_FLOAT16, 33, 8, 16, 64, seqLen3, "fp16_brcb") != SUCCESS) {
        finalRet = FAILED;
    }

    // case4: fp16, H=2048走DUP策略
    vector<int32_t> seqLen4 = {0, 8, 1, 7};
    if (RunCase(DT_FLOAT16, 8, 4, 64, 2048, seqLen4, "fp16_dup") != SUCCESS) {
        finalRet = FAILED;
    }

    // case5: BRCB形状但T=15不足半数核，验证tiling退化为DUP满核（性能对比用例，1.7MB输出）
    vector<int32_t> seqLenDegrade(224);
    for (int32_t i = 0; i < 224; i++) {
        seqLenDegrade[i] = (i * 7) % 16;
    }
    double msDegrade = 0.0;
    if (RunCase(DT_FLOAT, 15, 224, 32, 128, seqLenDegrade, "fp32_t15_degrade", &msDegrade) != SUCCESS) {
        finalRet = FAILED;
    }

    // 性能测量：差分法估算kernel写带宽（消除固定host开销）
    // sizeA: T=256, B=128, H=512 -> 16.8M elems (67MB fp32)
    // sizeB: T=1024, B=512, H=1024 -> 537M elems (2.1GB fp32)
    if (finalRet == SUCCESS) {
        double msA = 0.0;
        double msB = 0.0;
        vector<int32_t> seqLenA(128);
        for (int32_t i = 0; i < 128; i++) {
            seqLenA[i] = (i * 3) % 257;
        }
        vector<int32_t> seqLenB(512);
        for (int32_t i = 0; i < 512; i++) {
            seqLenB[i] = (i * 7) % 1025;
        }
        (void)RunCase(DT_FLOAT, 256, 128, 64, 512, seqLenA, "perf_small", &msA);
        (void)RunCase(DT_FLOAT, 1024, 512, 64, 1024, seqLenB, "perf_large", &msB);
        // 注意：该时间为整图端到端（含输入H2D拷贝等host开销），kernel纯执行时间请用msprof采集
        printf("perf: small(67MB) avg %.1f ms/graph, large(2.1GB) avg %.1f ms/graph (end-to-end)\n", msA, msB);
        printf("perf: t15_degrade(1.7MB) avg %.2f ms/graph (end-to-end)\n", msDegrade);
    }

    if (finalRet == SUCCESS) {
        printf("All test cases PASSED.\n");
    } else {
        printf("Some test cases FAILED.\n");
    }

    ge::GEFinalize();
    return finalRet;
}
