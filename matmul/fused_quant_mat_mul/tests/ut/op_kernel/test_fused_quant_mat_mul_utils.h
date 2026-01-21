/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TEST_FUSED_QUANT_MAT_MUL_UTILS_H
#define TEST_FUSED_QUANT_MAT_MUL_UTILS_H

#include <iostream>
#include <string>
#include <vector>
#include <fstream>
#include <limits.h>
#include <tuple>
#include <functional>

#ifdef __CCE_KT_TEST__
#include "fused_quant_mat_mul_tiling_def.h"
#include "tikicpulib.h"
#include "gtest/gtest.h"
#include "fused_quant_mat_mul_apt.cpp"
#endif

using namespace std;

struct FusedQuantMatMulTestParam {
    std::string socVersion;
    std::string caseName;
    std::string kernelUtTarget;
    std::string prefix;
    int64_t x1Dim;
    int64_t x2Dim;
    int64_t yDim;
    int64_t batchA;
    int64_t batchB;
    int64_t batchC;
    int64_t m;
    int64_t k;
    int64_t n;
    bool yOffsetFlag;
    bool x1ScaleFlag;
    bool biasFlag;
    bool x3Flag;
    std::string fusedOpType;
    bool transA;
    bool transB;
    size_t quantMode;
    bool fmapNz;
    bool weightNz;
    bool result;
    uint32_t blockDim;
    uint64_t tilingKey;
    std::string tilingData;
};

class FusedQuantMatMulTestUtils {
public:
    static constexpr uint32_t MAX_BLOCK_DIM = 4;
    static void SplitStr2Vec(const string &input, const string &delimiter, vector<string> &output)
    {
        auto delimiterLen = delimiter.size();
        std::string::size_type currPos = 0;
        std::string::size_type nextPos = input.find(delimiter, currPos);
        while (nextPos != std::string::npos) {
            output.emplace_back(input.substr(currPos, nextPos - currPos));
            currPos = nextPos + delimiterLen;
            nextPos = input.find(delimiter, currPos);
        }

        if (currPos < input.size()) {
            output.emplace_back(input.substr(currPos));
        }
    }

    static std::string GetExeDirPath()
    {
        std::string exe_path("./");
        char path[PATH_MAX];
        ssize_t n = readlink("/proc/self/exe", path, sizeof(path));
        if (n > 0) {
            path[n] = '\0';
            exe_path.assign(path);
            auto pos = exe_path.find_last_of('/');
            if (pos != std::string::npos) {
                exe_path.erase(pos + 1);
            } else {
                exe_path.assign("./");
            }
        }

        return exe_path;
    }

    static vector<FusedQuantMatMulTestParam> GetParams(const string &socVersion, const string &testSuite)
    {
        std::vector<FusedQuantMatMulTestParam> params;
        std::string rootPath(GetExeDirPath() + "../../../../");
        std::string casePath(rootPath + "matmul/fused_quant_mat_mul/tests/ut/op_kernel/test_fused_quant_mat_mul.csv");
        std::ifstream csvData(casePath, std::ios::in);
        if (!csvData.is_open()) {
            std::cout << "cannot open case file " << casePath << ", maybe not exist" << std::endl;
            return params;
        }

        std::string line;
        while (std::getline(csvData, line)) {
            std::vector<std::string> testParam;
            SplitStr2Vec(line, ",", testParam);

            FusedQuantMatMulTestParam param;
            size_t idx = 0UL;
            param.socVersion = testParam[idx++];
            param.caseName = testParam[idx++];
            param.kernelUtTarget = testParam[idx++];
            if (param.socVersion != socVersion || param.kernelUtTarget != testSuite) {
                continue;
            }

            param.prefix = testParam[idx++];
            idx++;  // skip coreNum
            param.x1Dim = stol(testParam[idx++]);
            param.x2Dim = stol(testParam[idx++]);
            param.yDim = stol(testParam[idx++]);
            param.batchA = stol(testParam[idx++]);
            param.batchB = stol(testParam[idx++]);
            param.batchC = stol(testParam[idx++]);
            param.m = stol(testParam[idx++]);
            param.k = stol(testParam[idx++]);
            param.n = stol(testParam[idx++]);
            param.yOffsetFlag = stol(testParam[idx++]);
            param.x1ScaleFlag = stol(testParam[idx++]);
            param.biasFlag = stol(testParam[idx++]);
            param.x3Flag = stol(testParam[idx++]);
            param.fusedOpType = testParam[idx++].c_str();
            param.transA = stol(testParam[idx++]);
            param.transB = stol(testParam[idx++]);
            param.quantMode = stol(testParam[idx++]);
            idx++;  // skip x1Dtype
            idx++;  // skip x2Dtype
            idx++;  // skip scaleDtype
            idx++;  // skip perTokenScaleDtype
            idx++;  // skip biasDtype
            idx++;  // skip yDtype
            param.fmapNz = testParam[idx++] == "NZ";
            param.weightNz = testParam[idx++] == "NZ";
            param.result = (strcasecmp(testParam[idx++].c_str(), "true") == 0);
            param.blockDim = stol(testParam[idx++]);
            param.tilingKey = stol(testParam[idx++]);
            param.tilingData = testParam[idx++];
            params.push_back(param);
        }

        return params;
    }
};

#endif