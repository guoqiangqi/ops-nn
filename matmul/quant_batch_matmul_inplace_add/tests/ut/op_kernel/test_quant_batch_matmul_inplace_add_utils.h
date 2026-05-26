/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TEST_QUANT_BATCH_MATMUL_INPLACE_ADD_UTILS_H
#define TEST_QUANT_BATCH_MATMUL_INPLACE_ADD_UTILS_H

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "quant_batch_matmul_inplace_add_tiling_def.h"
#include "../../../../quant_batch_matmul_v3/op_kernel/arch35/quant_batch_matmul_v3_tiling_data.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#endif

struct QbmmiaKernelTestParam {
    std::string socVersion;
    std::string caseName;
    std::string kernelUtDir;
    uint32_t m;
    uint32_t k;
    uint32_t n;
    uint32_t numBlocks;
    bool isMx;
    uint32_t tilingTplType;
    std::string tilingData;
};

struct QbmmiaKernelCase {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t blockDim;
    bool isMx;
    const char *tilingData;
};

class QbmmiaKernelTestUtils {
public:
    static constexpr uint32_t MAX_NUM_BLOCKS = 4U;
    static constexpr uint32_t BASIC_QUANT_MODE_PERTENSOR = 1U;
    static constexpr uint32_t BASIC_QUANT_MODE_MX_PERGROUP = 8U;

    static void SplitStr2Vec(const std::string &input, const std::string &delimiter, std::vector<std::string> &output)
    {
        const auto delimiterLen = delimiter.size();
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
        std::string exePath("./");
        char path[PATH_MAX];
        const ssize_t n = readlink("/proc/self/exe", path, sizeof(path));
        if (n > 0) {
            path[n] = '\0';
            exePath.assign(path);
            const auto pos = exePath.find_last_of('/');
            if (pos != std::string::npos) {
                exePath.erase(pos + 1);
            } else {
                exePath.assign("./");
            }
        }
        return exePath;
    }

    static std::vector<QbmmiaKernelTestParam> GetParams(const std::string &socVersion, const std::string &kernelUtDir)
    {
        std::vector<QbmmiaKernelTestParam> params;
        const std::string rootPath(GetExeDirPath() + "../../../../");
        const std::string casePath(
            rootPath + "matmul/quant_batch_matmul_inplace_add/tests/ut/op_kernel/test_quant_batch_matmul_inplace_add.csv");
        std::ifstream csvData(casePath, std::ios::in);
        if (!csvData.is_open()) {
            std::cout << "cannot open case file " << casePath << ", maybe not exist" << std::endl;
            return params;
        }

        std::string line;
        bool skipHeader = true;
        while (std::getline(csvData, line)) {
            if (skipHeader) {
                skipHeader = false;
                continue;
            }
            if (line.empty()) {
                continue;
            }

            std::vector<std::string> cols;
            SplitStr2Vec(line, ",", cols);
            if (cols.size() < 10UL) {
                continue;
            }

            size_t idx = 0UL;
            QbmmiaKernelTestParam param;
            param.socVersion = cols[idx++];
            param.caseName = cols[idx++];
            param.kernelUtDir = cols[idx++];
            if (param.socVersion != socVersion || param.kernelUtDir != kernelUtDir) {
                continue;
            }
            param.m = static_cast<uint32_t>(std::stoul(cols[idx++]));
            param.k = static_cast<uint32_t>(std::stoul(cols[idx++]));
            param.n = static_cast<uint32_t>(std::stoul(cols[idx++]));
            param.numBlocks = static_cast<uint32_t>(std::stoul(cols[idx++]));
            param.isMx = (std::stoul(cols[idx++]) != 0UL);
            param.tilingTplType = static_cast<uint32_t>(std::stoul(cols[idx++]));
            param.tilingData = cols[idx++];
            params.push_back(param);
        }
        return params;
    }

    static QbmmiaKernelCase ToKernelCase(const QbmmiaKernelTestParam &param)
    {
        return QbmmiaKernelCase{param.m, param.n, param.k, param.numBlocks, param.isMx, param.tilingData.c_str()};
    }

    static void ConvertV3TilingToQbmmia(const DequantBmm::QuantBatchMatmulV3TilingDataParams &src,
                                        QMMIA::QuantBatchMatmulInplaceAddTilingData &dst, bool isMx)
    {
        dst.params.batchA = src.params.batchA;
        dst.params.batchB = src.params.batchB;
        dst.params.batchC = src.params.batchC;
        dst.params.batchA1 = src.params.batchA1;
        dst.params.batchA2 = src.params.batchA2;
        dst.params.batchA3 = src.params.batchA3;
        dst.params.batchA4 = src.params.batchA4;
        dst.params.batchB1 = src.params.batchB1;
        dst.params.batchB2 = src.params.batchB2;
        dst.params.batchB3 = src.params.batchB3;
        dst.params.batchB4 = src.params.batchB4;
        dst.params.batchC1 = src.params.batchC1;
        dst.params.batchC2 = src.params.batchC2;
        dst.params.batchC3 = src.params.batchC3;
        dst.params.batchC4 = src.params.batchC4;
        dst.params.x1QuantMode = isMx ? BASIC_QUANT_MODE_MX_PERGROUP : BASIC_QUANT_MODE_PERTENSOR;
        dst.params.x2QuantMode = isMx ? BASIC_QUANT_MODE_MX_PERGROUP : BASIC_QUANT_MODE_PERTENSOR;
        dst.params.biasThreeDim = src.params.biasThreeDim;
        dst.params.biasDtype = src.params.biasDtype;
        dst.params.groupSizeM = src.params.groupSizeM;
        dst.params.groupSizeN = src.params.groupSizeN;
        dst.params.groupSizeK = isMx ? 32U : src.params.groupSizeK;

        dst.matmulTiling.m = static_cast<uint32_t>(src.matmulTiling.M);
        dst.matmulTiling.n = static_cast<uint32_t>(src.matmulTiling.N);
        dst.matmulTiling.k = static_cast<uint32_t>(src.matmulTiling.Ka);
        dst.matmulTiling.baseM = static_cast<uint32_t>(src.matmulTiling.baseM);
        dst.matmulTiling.baseN = static_cast<uint32_t>(src.matmulTiling.baseN);
        dst.matmulTiling.baseK = static_cast<uint32_t>(src.matmulTiling.baseK);
        dst.matmulTiling.scaleKL1 = static_cast<uint32_t>(src.matmulTiling.singleCoreK);
        dst.matmulTiling.stepKa = static_cast<uint16_t>(src.matmulTiling.stepKa);
        dst.matmulTiling.stepKb = static_cast<uint16_t>(src.matmulTiling.stepKb);
        dst.matmulTiling.scaleFactorA = 1;
        dst.matmulTiling.scaleFactorB = 1;
        dst.matmulTiling.nBufferNum = 2;
        dst.matmulTiling.isBias = static_cast<uint8_t>(src.matmulTiling.isBias);
        dst.matmulTiling.dbL0C = static_cast<uint8_t>(src.matmulTiling.dbL0C);
        dst.matmulTiling.reserved = 0;

        dst.adaptiveSlidingWin.mTailTile = src.adaptiveSlidingWin.mTailTile;
        dst.adaptiveSlidingWin.nTailTile = src.adaptiveSlidingWin.nTailTile;
        dst.adaptiveSlidingWin.mBaseTailSplitCnt = src.adaptiveSlidingWin.mBaseTailSplitCnt;
        dst.adaptiveSlidingWin.nBaseTailSplitCnt = src.adaptiveSlidingWin.nBaseTailSplitCnt;
        dst.adaptiveSlidingWin.mTailMain = src.adaptiveSlidingWin.mTailMain;
        dst.adaptiveSlidingWin.nTailMain = src.adaptiveSlidingWin.nTailMain;
    }

    static void FillQbmmiaTiling(QMMIA::QuantBatchMatmulInplaceAddTilingData &tilingData, const QbmmiaKernelCase &param)
    {
        if (param.tilingData == nullptr) {
            return;
        }

        std::vector<std::string> tilingDataStrVec;
        SplitStr2Vec(std::string(param.tilingData), " ", tilingDataStrVec);
        std::vector<int32_t> tilingDataInt;
        tilingDataInt.reserve(tilingDataStrVec.size());
        for (const auto &tilingValue : tilingDataStrVec) {
            tilingDataInt.push_back(static_cast<int32_t>(std::atoi(tilingValue.c_str())));
        }

        const size_t qbmmiaTilingSize = sizeof(QMMIA::QuantBatchMatmulInplaceAddTilingData);
        const size_t v3TilingSize = sizeof(DequantBmm::QuantBatchMatmulV3TilingDataParams);
        const size_t tilingBytes = tilingDataInt.size() * sizeof(int32_t);
        if (tilingBytes == qbmmiaTilingSize) {
            std::memcpy(&tilingData, tilingDataInt.data(), qbmmiaTilingSize);
            if (param.isMx) {
                tilingData.params.x1QuantMode = BASIC_QUANT_MODE_MX_PERGROUP;
                tilingData.params.x2QuantMode = BASIC_QUANT_MODE_MX_PERGROUP;
                tilingData.params.groupSizeK = 32U;
            }
            return;
        }

        ASSERT_EQ(tilingBytes, v3TilingSize);
        DequantBmm::QuantBatchMatmulV3TilingDataParams v3TilingData{};
        std::memcpy(&v3TilingData, tilingDataInt.data(), v3TilingSize);
        ConvertV3TilingToQbmmia(v3TilingData, tilingData, param.isMx);
    }

    static size_t GetMxScaleSize(uint32_t outerSize, uint32_t k)
    {
        constexpr uint32_t mxfpBaseK = 64;
        constexpr uint32_t mxfpScaleLastDim = 2;
        return ((k + mxfpBaseK - 1) / mxfpBaseK) * outerSize * mxfpScaleLastDim * sizeof(uint8_t);
    }

    template <typename KernelFunc>
    static void RunQbmmiaKernelCase(const QbmmiaKernelCase &param, KernelFunc kernelFunc)
    {
        AscendC::SetKernelMode(KernelMode::MIX_MODE);

        const size_t x1Size = static_cast<size_t>(param.m) * param.k * sizeof(DTYPE_X1);
        const size_t x2Size = static_cast<size_t>(param.k) * param.n * sizeof(DTYPE_X2);
        const size_t x1ScaleSize = param.isMx ? GetMxScaleSize(param.m, param.k) : sizeof(float);
        const size_t x2ScaleSize = param.isMx ? GetMxScaleSize(param.n, param.k) : sizeof(float);
        const size_t ySize = static_cast<size_t>(param.m) * param.n * sizeof(DTYPE_Y);
        constexpr size_t workspaceSize = 32UL * 1024UL * 1024UL;
        const size_t tilingSize = sizeof(QMMIA::QuantBatchMatmulInplaceAddTilingData);

        uint8_t *x1 = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(x1Size));
        uint8_t *x2 = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(x2Size));
        uint8_t *x2Scale = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(x2ScaleSize));
        uint8_t *yIn = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(ySize));
        uint8_t *x1Scale = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(x1ScaleSize));
        uint8_t *y = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(ySize));
        uint8_t *workspace = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(workspaceSize));
        uint8_t *tiling = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(tilingSize));

        ASSERT_NE(x1, nullptr);
        ASSERT_NE(x2, nullptr);
        ASSERT_NE(x2Scale, nullptr);
        ASSERT_NE(yIn, nullptr);
        ASSERT_NE(x1Scale, nullptr);
        ASSERT_NE(y, nullptr);
        ASSERT_NE(workspace, nullptr);
        ASSERT_NE(tiling, nullptr);

        std::memset(x1, 0, x1Size);
        std::memset(x2, 0, x2Size);
        std::memset(x2Scale, param.isMx ? 0 : 0x3F, x2ScaleSize);
        std::memset(yIn, 0, ySize);
        std::memset(x1Scale, param.isMx ? 0 : 0x3F, x1ScaleSize);
        std::memset(y, 0, ySize);
        std::memset(workspace, 0, workspaceSize);
        std::memset(tiling, 0, tilingSize);
        if (!param.isMx) {
            *reinterpret_cast<float *>(x1Scale) = 1.0F;
            *reinterpret_cast<float *>(x2Scale) = 1.0F;
        }

        auto *tilingData = reinterpret_cast<QMMIA::QuantBatchMatmulInplaceAddTilingData *>(tiling);
        FillQbmmiaTiling(*tilingData, param);

        const uint32_t blockDim = std::min(MAX_NUM_BLOCKS, param.blockDim);
        ICPU_RUN_KF(kernelFunc, blockDim, x1, x2, x2Scale, yIn, x1Scale, y, workspace, tiling);

        AscendC::GmFree(x1);
        AscendC::GmFree(x2);
        AscendC::GmFree(x2Scale);
        AscendC::GmFree(yIn);
        AscendC::GmFree(x1Scale);
        AscendC::GmFree(y);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
    }
};

#endif
