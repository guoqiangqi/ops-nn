/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_embedding.cpp
 * \brief
 */
#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <limits>
#include <float.h>
#include "gtest/gtest.h"
#include "embedding_tiling_def.h"
#include "tikicpulib.h"
#include "data_utils.h"

#include <cstdint>

using namespace std;
extern "C" __global__ __aicore__ void embedding(
    GM_ADDR x, GM_ADDR indices, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class embedding_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "embedding_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "embedding_test TearDown\n" << endl;
    }
};

inline static int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shapeSize = 1;
    for(auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

void ExcuteTestCase(const std::vector<int64_t> &paramsShape, const std::vector<int64_t> &indicesShape, const std::vector<int64_t> &yShape, const std::string &params_Type,
                    const std::string &indices_Type, int64_t params_bytes, int64_t indices_bytes, const std::string &caseName, const int64_t& tilingKey, int16_t needCoreNum,
                    int16_t threadNum, int32_t gatherDimSize, int32_t innerSize, int32_t perCoreElements, int32_t lastCoreElements)
{
    uint32_t blockNum = 32;
    size_t paramsFileSize = GetShapeSize(paramsShape) * sizeof(params_bytes);
    size_t indicesFileSize = GetShapeSize(indicesShape) * sizeof(indices_bytes);
    size_t yFileSize = GetShapeSize(yShape) * sizeof(params_bytes);
    size_t workspaceFileSize = 16*1024*1024;
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);

    size_t tilingSize = sizeof(EmbeddingTilingDataSimtTwoDim);

    uint8_t *params = (uint8_t *)AscendC::GmAlloc((paramsFileSize + 31)/32*32);
    uint8_t *indices = (uint8_t *)AscendC::GmAlloc((indicesFileSize + 31)/32*32);
    uint8_t *y = (uint8_t *)AscendC::GmAlloc((yFileSize + 31)/32*32);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingSize);

    system("cp -r ../../../../index/embedding/tests/ut/op_kernel/embedding_data ./");
    system("chmod -R 755 ./embedding_data/");
    system("cd ./embedding_data/ && rm -rf ./*bin");
    std::string cmd = "cd ./embedding_data/ && python3 gen_data.py " + caseName + " " + params_Type + " " + indices_Type;
    system(cmd.c_str());
    cmd = "cd ./embedding_data/ && python3 gen_tiling.py " + caseName;
    system(cmd.c_str());
    std::string curPath = get_current_dir_name();
    string path(curPath);
    ReadFile(path + "/embedding_data/params.bin", paramsFileSize, params, paramsFileSize);
    ReadFile(path + "/embedding_data/indices.bin", indicesFileSize, indices, indicesFileSize);

    memset_s(workspace, 16*1024*1024, 0, 16*1024*1024);
    EmbeddingTilingDataSimtTwoDim* tilingDataEmbedding = reinterpret_cast<EmbeddingTilingDataSimtTwoDim*>(tiling);
    tilingDataEmbedding->needCoreNum = needCoreNum;
    tilingDataEmbedding->threadNum = threadNum;
    tilingDataEmbedding->gatherDimSize = gatherDimSize;
    tilingDataEmbedding->innerSize = innerSize;
    tilingDataEmbedding->perCoreElements = perCoreElements;
    tilingDataEmbedding->lastCoreElements = lastCoreElements;

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(embedding, blockNum, params, indices, y, workspace, tiling);
    WriteFile(path + "/embedding_data/cce_cpu_y.bin", y, yFileSize);
    cmd = "cmp " + path + "/embedding_data/cce_cpu_y.bin " + path + "/embedding_data/y_golden.bin";

    AscendC::GmFree((void *)params);
    AscendC::GmFree((void *)indices);
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)tiling);
}

TEST_F(embedding_test, test_case_asc_001) {
    std::vector<int64_t> paramsShape = {7, 8};
    std::vector<int64_t> indicesShape = {450};
    std::vector<int64_t> yShape = {450, 8};
    std::string caseName = "case1";
    ExcuteTestCase(paramsShape, indicesShape, yShape, "float32", "int32", 4, 4, caseName, 2000000008, 15, 128, 7, 4, 128, 8);
}

TEST_F(embedding_test, test_case_asc_002) {
    std::vector<int64_t> paramsShape = {2, 18};
    std::vector<int64_t> indicesShape = {130};
    std::vector<int64_t> yShape = {130, 18};
    std::string caseName = "case2";
    ExcuteTestCase(paramsShape, indicesShape, yShape, "int8", "int64", 1, 8, caseName, 2000000002, 10, 128, 2, 9, 128, 18);
}

TEST_F(embedding_test, test_case_asc_003) {
    std::vector<int64_t> paramsShape = {11, 69};
    std::vector<int64_t> indicesShape = {800};
    std::vector<int64_t> yShape = {800, 69};
    std::string caseName = "case3";
    ExcuteTestCase(paramsShape, indicesShape, yShape, "float32", "int32", 4, 4, caseName, 2000000004, 54, 1024, 11, 69, 1024, 928);
}
TEST_F(embedding_test, test_case_asc_004) {
    std::vector<int64_t> paramsShape = {12, 69};
    std::vector<int64_t> indicesShape = {780};
    std::vector<int64_t> yShape = {780, 69};
    std::string caseName = "case4";
    ExcuteTestCase(paramsShape, indicesShape, yShape, "int8", "int32", 1, 4, caseName, 2000000001, 53, 1024, 12, 69, 1024, 572);
}