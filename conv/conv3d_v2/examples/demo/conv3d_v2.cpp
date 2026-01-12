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
 * \file conv3d_v2.cpp
 * \brief
 */

#include <fstream>
#include <iostream>
#include <cstring>
#include <string>
#include "data_utils.h"
#include "tiling/platform/platform_ascendc.h"
#include "acl/acl.h"
#include "graph/types.h"
#include "conv3d_v2_tiling_data.h"
#include "conv_template_utils.h"
#include "conv_base_blockdim_decision.h"
#include "conv3d_v2_api_tiling.h"
#include "conv3d_v2_base_tiling_template_tilingkey.h"
#include "conv3d_v2_kernel.h"
#include "conv_api_tiling_util.h"

#define DEMO_RET_FAIL       (-1)
#define DEMO_RET_SUC        (0)
#define INVALID_VAL         (-1)
#define INVALID_CHAR        ('\0')
#define FMAP_SHAPE_LEN      (5)
#define WEIGHT_SHAPE_LEN    (5)
#define PAD_SHAPE_LEN       (6)
#define STRIDE_SHAPE_LEN    (3)
#define DILATION_SHAPE_LEN  (3)
#define OUT_SHAPE_LEN       (5)

typedef struct {
    std::string caseName;
    std::string opType;
    std::string inDtype;
    std::string format;
    std::vector<int32_t> fmapShape;
    std::vector<int32_t> weightShape;
    std::vector<int32_t> pads;
    std::vector<int32_t> strides;
    std::vector<int32_t> dilations;
    int32_t dtypeNum;  // sizeof(inDtype)
    int32_t bias;      // 0 or 1
    int32_t groups;
    std::vector<int32_t> outShape; // [N, C_out, D_out, H_out, W_out]
} TestCase;

static uint32_t g_blockDim = 1; //

std::string Trim(const std::string& s) 
{
    size_t start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) {
        return "";
    }
    size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

// Parse "[a,b,c]" -> vector<int>{a,b,c}
std::vector<int32_t> ParseList(const std::string& s, int32_t expected_size = -1) 
{
    std::string clean = Trim(s);
    std::vector<int> res;

    if (clean.empty() || clean.size() < 2 || clean.front() != '[' || clean.back() != ']') {
        std::cerr << "Invalid list format: '" << s << "'\n";
        return res;
    }

    std::string nums = clean.substr(1, clean.size() - 2);
    if (nums.empty()) return res;

    std::stringstream ss(nums);
    std::string token;
    while (std::getline(ss, token, ',')) {
        token = Trim(token);
        res.push_back(std::stoi(token));
    }

    if (expected_size > 0 && static_cast<int>(res.size()) != expected_size) {
        std::cerr << "Expected " << expected_size << " elements, got " << res.size()
                  << " in: " << s << "\n";
    }

    return res;
}

std::vector<std::string> ParseCSVFields(const std::string& line) 
{
    std::vector<std::string> fields;
    std::string field;
    size_t i = 0;
    bool in_quotes = false;

    while (i < line.length()) {
        char c = line[i];

        if (c == '"' && !in_quotes) {
            // 进入引号区域
            in_quotes = true;
            ++i;
        } else if (c == '"' && in_quotes) {
            // 检查是否为转义双引号（"" → "）
            if (i + 1 < line.length() && line[i + 1] == '"') {
                field += '"';   // 添加一个 "
                i += 2;         // 跳过两个 "
            } else {
                // 结束引号
                in_quotes = false;
                ++i;
            }
        } else if (c == ',' && !in_quotes) {
            // 遇到分隔符且不在引号内：保存当前字段，开始新字段
            fields.push_back(field);
            field.clear();
            ++i;
        } else {
            // 普通字符：直接加入当前字段
            field += c;
            ++i;
        }
    }
    // 添加最后一个字段（即使为空）
    fields.push_back(field);
    return fields;
}

static void GetDTypeNum(TestCase& testcase)
{
    if (testcase.inDtype == "float16" || testcase.inDtype == "bfloat16") {
        testcase.dtypeNum = 2;
    } else {
        testcase.dtypeNum = 4;
    }
    return;
}

static int32_t ParseCSV(const std::string& filename, TestCase& testcase, int targetLine) 
{
    std::ifstream file(filename);
    if (!file.is_open()) return DEMO_RET_FAIL;

    std::string line;
    int32_t lineNum = 0;

    std::getline(file, line); // skip header
    ++lineNum;

    while (lineNum < targetLine + 1) {
        if (!std::getline(file, line)) {
            std::cout << "CSV has fewer lines than requested line " << targetLine << "\n";
            return DEMO_RET_FAIL;
        }
        ++lineNum;
    }
    if (line.empty()) {
        std::cout << "Line " << targetLine << " is empty\n";
        return DEMO_RET_FAIL;
    }
    auto fields = ParseCSVFields(line);
    if (fields.size() < 11) {
        std::cout << "Line " << lineNum << ": expected 11 fields, got " << fields.size() << "\n";
        return DEMO_RET_FAIL;
    }

    testcase.caseName   = Trim(fields[0]);
    testcase.opType     = Trim(fields[1]);
    testcase.inDtype    = Trim(fields[2]);
    testcase.format     = Trim(fields[3]);
    testcase.fmapShape  = ParseList(fields[4], FMAP_SHAPE_LEN);
    testcase.weightShape= ParseList(fields[5], WEIGHT_SHAPE_LEN);
    testcase.pads       = ParseList(fields[6], PAD_SHAPE_LEN);
    testcase.strides    = ParseList(fields[7], STRIDE_SHAPE_LEN);
    testcase.dilations  = ParseList(fields[8], DILATION_SHAPE_LEN);
    testcase.bias       = std::stoi(Trim(fields[9]));
    testcase.groups     = std::stoi(Trim(fields[10]));
    testcase.outShape   = ParseList(fields[11], OUT_SHAPE_LEN);
    GetDTypeNum(testcase);
    return DEMO_RET_SUC;
}

static int32_t InitConvBase(TestCase& testcase, 
    optiling::conv_ops_tiling::ConvAscendcShapesInfo& shapeInfo, 
    optiling::conv_ops_tiling::ConvAscendcDescInfo& descInfo, 
    optiling::conv_ops_tiling::ConvAscendcTilingFlag& flagInfo)
{
    shapeInfo.batch  = static_cast<uint64_t>(testcase.fmapShape[0]);
    shapeInfo.ci     = static_cast<uint64_t>(testcase.fmapShape[1]);
    shapeInfo.di     = static_cast<uint64_t>(testcase.fmapShape[2]);
    shapeInfo.hi     = static_cast<uint64_t>(testcase.fmapShape[3]);
    shapeInfo.wi     = static_cast<uint64_t>(testcase.fmapShape[4]);
    shapeInfo.kd     = static_cast<uint64_t>(testcase.weightShape[2]);
    shapeInfo.kh     = static_cast<uint64_t>(testcase.weightShape[3]);
    shapeInfo.kw     = static_cast<uint64_t>(testcase.weightShape[4]);
    shapeInfo.co     = static_cast<uint64_t>(testcase.outShape[1]);
    shapeInfo.dout     = static_cast<uint64_t>(testcase.outShape[2]);
    shapeInfo.ho     = static_cast<uint64_t>(testcase.outShape[3]);
    shapeInfo.wo     = static_cast<uint64_t>(testcase.outShape[4]);

    if (testcase.inDtype == "float16") {
        descInfo.weightDtype    = ge::DataType::DT_FLOAT16;
        descInfo.fMapDtype      = ge::DataType::DT_FLOAT16;
        descInfo.biasDtype      = ge::DataType::DT_FLOAT16;
        descInfo.outDtype       = ge::DataType::DT_FLOAT16;
        descInfo.out1Dtype      = ge::DataType::DT_FLOAT16;
    } else if (testcase.inDtype == "float") {
        descInfo.weightDtype    = ge::DataType::DT_FLOAT;
        descInfo.fMapDtype      = ge::DataType::DT_FLOAT;
        descInfo.biasDtype      = ge::DataType::DT_FLOAT;
        descInfo.outDtype       = ge::DataType::DT_FLOAT;
        descInfo.out1Dtype      = ge::DataType::DT_FLOAT;
    } else if (testcase.inDtype == "bfloat16") {
        descInfo.weightDtype    = ge::DataType::DT_BF16;
        descInfo.fMapDtype      = ge::DataType::DT_BF16;
        descInfo.biasDtype      = ge::DataType::DT_BF16;
        descInfo.outDtype       = ge::DataType::DT_BF16;
        descInfo.out1Dtype      = ge::DataType::DT_BF16;
    } else {
        return INVALID_VAL;
    }

    if (testcase.format == "NCDHW") {
        descInfo.weightFormat   = ge::FORMAT_NCDHW;
        descInfo.fMapFormat     = ge::FORMAT_NCDHW;
        descInfo.biasFormat     = ge::FORMAT_NCDHW;
        descInfo.outFormat      = ge::FORMAT_NCDHW;
        descInfo.out1Format     = ge::FORMAT_NCDHW;
        descInfo.quantScaleFormat = ge::FORMAT_NCDHW;
    } else {
        return INVALID_VAL;
    }

    descInfo.quantScaleDtype = ge::DataType::DT_INT64;
    flagInfo.hasBias        = static_cast<bool>(testcase.bias);
    flagInfo.quantFlag      = false;
    flagInfo.extendConvFlag = false;
    flagInfo.enableC04Flag  = false;
    flagInfo.mSplitModeFlag = false;
    flagInfo.convGroupType  = optiling::conv_ops_tiling::ConvGroupType::NORMAL_CONV;
    flagInfo.mBasicBlockFlag = false;
    flagInfo.useTilingRepo  = false;
    flagInfo.useTilingCache = false;

    return DEMO_RET_SUC;
}

static int32_t InitPlatformInfo(optiling::conv_ops_tiling::ConvAscendcPlatformInfo& platformInfo)
{
    platform_ascendc::PlatformAscendC* ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (ascendcPlatform == nullptr) {
        return DEMO_RET_FAIL;
    }

    platformInfo.aicoreNum = ascendcPlatform->GetCoreNumAic();
    g_blockDim = platformInfo.aicoreNum;
    uint64_t size {};
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L1, size);
    platformInfo.l1Size = size;
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, size);
    platformInfo.l0aSize = size;
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, size);
    platformInfo.l0bSize = size;
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, size);
    platformInfo.l0cSize = size;
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, size);
    platformInfo.ubSize = size;
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::BT, size);
    platformInfo.btSize = size;
    uint64_t bwSize = 0;
    ascendcPlatform->GetCoreMemBw(platform_ascendc::CoreMemType::L2, bwSize);
    platformInfo.l2Rate = bwSize;
    platformInfo.socVersion = "ASCEND910_95";

    return DEMO_RET_SUC;
}

static int32_t InitAttrInfo(TestCase& testcase,
    optiling::conv_ops_tiling::ConvAscendcAttrInfo& attrInfo)
{
    attrInfo.dilationD  = testcase.dilations[0];
    attrInfo.dilationH  = testcase.dilations[1];
    attrInfo.dilationW  = testcase.dilations[2];
    attrInfo.strideD    = testcase.strides[0];
    attrInfo.strideH    = testcase.strides[1];
    attrInfo.strideW    = testcase.strides[2];
    attrInfo.padHead    = testcase.pads[0];
    attrInfo.padTail    = testcase.pads[1];
    attrInfo.padTop     = testcase.pads[2];
    attrInfo.padBottom  = testcase.pads[3];
    attrInfo.padLeft    = testcase.pads[4];
    attrInfo.padRight   = testcase.pads[5];
    attrInfo.hf32Mode   = 0;
    attrInfo.offsetx    = 0;
    attrInfo.groups     = 1;
    attrInfo.roundMode  = 0;
    attrInfo.dualOutput = 0;
    return DEMO_RET_SUC;
}

static int32_t InitNodeInfo(optiling::conv_ops_tiling::ConvAscendcNodeInfo& nodeInfo)
{
    nodeInfo.nodeName = "conv3d_v2";
    nodeInfo.nodeType = "conv3d_v2";
    
    return DEMO_RET_SUC;
}

static void InitConv3dRunInfo(TestCase testcase, 
    Ops::NN::Conv3dV2::Conv3DRunInfo& conv3dRunInfo,
    optiling::conv_ops_tiling::ConvAscendcTilingInfo& tilingInfo)
{
    conv3dRunInfo.batch     = static_cast<uint32_t>(testcase.fmapShape[0]);
    conv3dRunInfo.cin       = static_cast<uint32_t>(testcase.fmapShape[1]);
    conv3dRunInfo.din       = static_cast<uint32_t>(testcase.fmapShape[2]);
    conv3dRunInfo.hin       = static_cast<uint32_t>(testcase.fmapShape[3]);
    conv3dRunInfo.win       = static_cast<uint32_t>(testcase.fmapShape[4]);
    conv3dRunInfo.cout      = static_cast<uint32_t>(testcase.weightShape[0]);
    conv3dRunInfo.kd        = static_cast<uint32_t>(testcase.weightShape[2]);
    conv3dRunInfo.kh        = static_cast<uint32_t>(testcase.weightShape[3]);
    conv3dRunInfo.kw        = static_cast<uint32_t>(testcase.weightShape[4]);
    conv3dRunInfo.dout      = static_cast<uint32_t>(testcase.outShape[2]); // ouput
    conv3dRunInfo.hout      = static_cast<uint32_t>(testcase.outShape[3]);
    conv3dRunInfo.wout      = static_cast<uint32_t>(testcase.outShape[4]);
    conv3dRunInfo.batchDim  = tilingInfo.blockDimRes.batchDim;
    conv3dRunInfo.doDim     = tilingInfo.blockDimRes.doDim;
    conv3dRunInfo.mDim      = tilingInfo.blockDimRes.mDim;
    conv3dRunInfo.wDim      = tilingInfo.blockDimRes.woDim;
    conv3dRunInfo.nDim      = tilingInfo.blockDimRes.nDim;
    conv3dRunInfo.groupDim  = tilingInfo.blockDimRes.groupDim;
    conv3dRunInfo.hoDim     = tilingInfo.blockDimRes.hoDim;
    conv3dRunInfo.strideD   = static_cast<uint32_t>(testcase.strides[0]);
    conv3dRunInfo.strideH   = static_cast<uint32_t>(testcase.strides[1]);
    conv3dRunInfo.strideW   = static_cast<uint32_t>(testcase.strides[2]);
    conv3dRunInfo.dilationD = static_cast<uint32_t>(testcase.dilations[0]);
    conv3dRunInfo.dilationH = static_cast<uint32_t>(testcase.dilations[1]);
    conv3dRunInfo.dilationW = static_cast<uint32_t>(testcase.dilations[2]);
    conv3dRunInfo.padHead   = static_cast<uint32_t>(testcase.pads[0]);
    conv3dRunInfo.padTail   = static_cast<uint32_t>(testcase.pads[1]);
    conv3dRunInfo.padTop    = static_cast<uint32_t>(testcase.pads[2]);
    conv3dRunInfo.padBottom = static_cast<uint32_t>(testcase.pads[3]);
    conv3dRunInfo.padLeft   = static_cast<uint32_t>(testcase.pads[4]);
    conv3dRunInfo.padRight  = static_cast<uint32_t>(testcase.pads[5]);
    conv3dRunInfo.groups    = 1;
    conv3dRunInfo.enlarge   = 1;
    conv3dRunInfo.cinOpt    = static_cast<uint32_t>(testcase.fmapShape[1]); // GROUP场景下
    conv3dRunInfo.coutOpt   = static_cast<uint32_t>(testcase.weightShape[0]);
    conv3dRunInfo.groupOpt  = 1;
    conv3dRunInfo.hasBias   = static_cast<uint8_t>(testcase.bias);
    if (tilingInfo.flagInfo.mSplitModeFlag) {
        conv3dRunInfo.hoDim = static_cast<uint32_t>(tilingInfo.blockDimRes.mDim);
    } else {
        conv3dRunInfo.hoDim = static_cast<uint32_t>(tilingInfo.blockDimRes.hoDim);
    }
}

static void InitTilingData(TestCase& testcase, Ops::NN::Conv3dV2::Conv3DV2TilingData& tilingData,
    optiling::conv_ops_tiling::ConvAscendcTilingInfo& tilingInfo)
{
    InitConv3dRunInfo(testcase, tilingData.conv3dRunInfo, tilingInfo);
}

static int32_t DecisionBlockDim(optiling::conv_ops_tiling::ConvBaseDeci& convBaseDeci,
    optiling::conv_ops_tiling::BlockDimRes& blockDimRes)
{
    return convBaseDeci.BlockDimDecision(blockDimRes);
}

int32_t main(int argc, char* argv[])
{
    const std::string fileName = "./example_case.csv";
    TestCase testcase;
    int targetLine = std::stoi(argv[1]);
    ParseCSV(fileName, testcase, targetLine);

    CHECK_ACL(aclInit(nullptr));
    aclrtContext context {};
    int32_t deviceId = 0;
    CHECK_ACL(aclrtSetDevice(deviceId));
    CHECK_ACL(aclrtCreateContext(&context, deviceId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));
    
    // read fmap
    uint8_t* inputFMapHost      = nullptr;
    uint8_t *inputFMapDevice    = nullptr;
    size_t inputFMapSize = testcase.fmapShape[0] * testcase.fmapShape[1] * testcase.fmapShape[2] *
        testcase.fmapShape[3] * testcase.fmapShape[4] * testcase.dtypeNum; // N*C*D*H*W*sizeof(int16_t)
    CHECK_ACL(aclrtMallocHost((void **)(&inputFMapHost), inputFMapSize));
    CHECK_ACL(aclrtMalloc((void **)&inputFMapDevice, inputFMapSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ReadFile("./input/fmap_gm.bin", inputFMapSize, inputFMapHost, inputFMapSize);
    CHECK_ACL(aclrtMemcpy(inputFMapDevice, inputFMapSize, inputFMapHost, inputFMapSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // read weight
    uint8_t* inputWHost      = nullptr;
    uint8_t *inputWDevice    = nullptr;
    size_t inputWSize = testcase.weightShape[0] * testcase.weightShape[1] * testcase.weightShape[2] *
        testcase.weightShape[3] * testcase.weightShape[4] * testcase.dtypeNum; // N*C*D*H*W*sizeof(int16_t)
    CHECK_ACL(aclrtMallocHost((void **)(&inputWHost), inputWSize));
    CHECK_ACL(aclrtMalloc((void **)&inputWDevice, inputWSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ReadFile("./input/weight_gm.bin", inputWSize, inputWHost, inputWSize);
    CHECK_ACL(aclrtMemcpy(inputWDevice, inputWSize, inputWHost, inputWSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // read bias
    uint8_t* inputBiasHost      = nullptr;
    uint8_t *inputBiasDevice    = nullptr;
    if (testcase.bias) {
        size_t inputBiasSize = testcase.weightShape[0] * testcase.dtypeNum;
        CHECK_ACL(aclrtMallocHost((void **)(&inputBiasHost), inputBiasSize));
        CHECK_ACL(aclrtMalloc((void **)&inputBiasDevice, inputBiasSize, ACL_MEM_MALLOC_HUGE_FIRST));
        ReadFile("./input/bias_gm.bin", inputBiasSize, inputBiasHost, inputBiasSize);
        CHECK_ACL(aclrtMemcpy(inputBiasDevice, inputBiasSize, inputBiasHost, inputBiasSize, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    // aclrtMalloc output
    uint8_t* outputHost      = nullptr;
    uint8_t *outputDevice    = nullptr;
    size_t outputSize = testcase.outShape[0] * testcase.outShape[1] * testcase.outShape[2] * 
        testcase.outShape[3] * testcase.outShape[4] * testcase.dtypeNum; 
    CHECK_ACL(aclrtMallocHost((void **)(&outputHost), outputSize));
    CHECK_ACL(aclrtMalloc((void **)&outputDevice, outputSize, ACL_MEM_MALLOC_HUGE_FIRST));

    uint64_t workspaceSize = 16 * 1024 * 1024; // MIN_WORKSPACE_SIZE
    uint8_t *workspaceDevice;
    CHECK_ACL(aclrtMalloc((void **)&workspaceDevice, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // get tiling
    optiling::conv_ops_tiling::ConvBaseDeci convBaseDeci {};
    optiling::conv_ops_tiling::ConvAscendcTilingInfo tilingInfo {};
    CHECK_ACL(InitConvBase(testcase, tilingInfo.shapeInfo, tilingInfo.descInfo, tilingInfo.flagInfo));
    CHECK_ACL(InitAttrInfo(testcase, tilingInfo.attrInfo));
    CHECK_ACL(InitPlatformInfo(tilingInfo.platformInfo));
    CHECK_ACL(InitNodeInfo(tilingInfo.nodeInfo));
    CHECK_ACL(convBaseDeci.GetBlockDimInfo(tilingInfo));

    // Init tilingData
    Ops::NN::Conv3dV2::Conv3DV2TilingData tilingData;
    InitTilingData(testcase, tilingData, tilingInfo);

    conv_tiling::PlatformInfo platform;
    platform.socVersion = platform_ascendc::SocVersion::ASCEND910_95;
    platform.l1Size = tilingInfo.platformInfo.l1Size;
    platform.l0ASize = tilingInfo.platformInfo.l0aSize;
    platform.l0BSize = tilingInfo.platformInfo.l0bSize;
    platform.l0CSize = tilingInfo.platformInfo.l0cSize;
    platform.ubSize = tilingInfo.platformInfo.ubSize;
    platform.btSize = tilingInfo.platformInfo.btSize;
    conv_tiling::Conv3dTiling conv3dApiTiling(platform);
    conv3dApiTiling.GetTilingData(tilingInfo.attrInfo, tilingInfo.descInfo, tilingInfo.flagInfo, tilingInfo.shapeInfo, tilingInfo.convOpsConstParams, tilingInfo.blockDimRes, tilingData);
    
    optiling::conv_ops_tiling::ConvTilingKeyPara tilingKeyPara {};
    optiling::conv_ops_tiling::Conv3dV2BaseTilingKey tilingKey {tilingData, tilingInfo.flagInfo, 
        tilingInfo.descInfo, tilingInfo.shapeInfo, tilingInfo.blockDimRes, tilingInfo.convOpsConstParams};
    tilingKey.GetTemplateTilingKey(tilingKeyPara);

    Conv3dv2Template(inputFMapDevice, inputWDevice, inputBiasDevice, nullptr, nullptr, nullptr,
        outputDevice, workspaceDevice, tilingData,
        static_cast<int8_t>(tilingKeyPara.fmpTiling), static_cast<int8_t>(tilingKeyPara.weightTiling), 
        static_cast<int8_t>(tilingKeyPara.l1PingPong), static_cast<int8_t>(tilingKeyPara.l0PingPong), 
        static_cast<int8_t>(tilingKeyPara.outputOrder), static_cast<int8_t>(tilingKeyPara.iterOrder), 
        testcase.inDtype, g_blockDim, stream);
    CHECK_ACL(aclrtMemcpy(outputHost, outputSize, outputDevice, outputSize, ACL_MEMCPY_DEVICE_TO_HOST));
    WriteFile("./output/result.bin", outputHost, outputSize);
    CHECK_ACL(aclrtFreeHost(inputFMapHost));
    CHECK_ACL(aclrtFree(inputFMapDevice));
    CHECK_ACL(aclrtFreeHost(inputWHost));
    CHECK_ACL(aclrtFree(inputWDevice));
    CHECK_ACL(aclrtFreeHost(outputHost));
    CHECK_ACL(aclrtFree(outputDevice));
    return 0;
}