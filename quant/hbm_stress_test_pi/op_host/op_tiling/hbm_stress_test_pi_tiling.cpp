/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <vector>
#include <sstream>
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "hbm_stress_test_pi_tiling.h"
#include "error_util.h"

namespace {
constexpr int MARCH_LA_RW_SHAPE_TIMES = 34;
constexpr int MARCH_RAW_RW_SHAPE_TIMES = 35;
constexpr int MARCH_G_RW_SHAPE_TIMES = 33;
constexpr int MARCH_C_RW_SHAPE_TIMES = 36;
constexpr int MARCH_SL_RW_SHAPE_TIMES = 32;
constexpr int MARCH_SS_RW_SHAPE_TIMES = 35;
constexpr int MARCH_SSE_RW_SHAPE_TIMES = 40;
constexpr int MARCH_SSI_RW_SHAPE_TIMES = 100;
constexpr int MARCH_Y_RW_SHAPE_TIMES = 80;
constexpr int MARCH_WW_1_RW_SHAPE_TIMES = 3;
constexpr int MARCH_WR_RW_SHAPE_TIMES = 3;
constexpr int MSCAN_RW_SHAPE_TIMES = 40;
constexpr int MARCH_LR_RW_SHAPE_TIMES = 30;
constexpr int MARCH_SR_RW_SHAPE_TIMES = 30;
constexpr int MARCH_U_RW_SHAPE_TIMES = 30;

constexpr uint64_t WORK_SPACE_SIZE = 16 * 1024 * 1024;

// host定义的多个attr的下标
constexpr int MODE_COUNT_IDX = 0;
constexpr int JUMP_TYPE_IDX = 1;
constexpr int MTE_TIME_IDX = 2;
constexpr int NOP_TIME_IDX = 3;
constexpr int DURATION_IDX = 4;

// HBM_STRESS_MODE_LIST数组索引下标
enum HbmStressModeIndex : int {
    MARCH_LA = 0,
    MARCH_RAW,
    MARCH_G,
    MARCH_C,
    MARCH_SL,
    MARCH_SS,
    MARCH_SSE,
    MARCH_SSI,
    MARCH_Y,
    MARCH_WW_1,
    MARCH_WR,
    MSCAN,
    MARCH_LR,
    MARCH_SR,
    MARCH_U
};

// modeStrVec: 压测源语数组
// rwShapeTimes: 源语数组循环执行次数
struct HbmStressMode {
    std::string modeName;
    std::vector<std::string> modeStrVec;
    int rwShapeTimes;
};
struct HbmStressTestPiCompileInfo {};
const std::vector<HbmStressMode> HBM_STRESS_MODE_LIST = {
    {"MARCH_LA",
     {"w00", "r00w10w00w10r00", "r00w00w10w00r00", "r01w11w01w11r01", "r01w01w11w01r01", "r01"},
     MARCH_LA_RW_SHAPE_TIMES},
    {"MARCH_RAW",
     {"w00", "r00w00r00r00w10r00", "r00w10r00r00w00r00", "r01w01r01r01w11r01", "r01w11r01r01w01r01", "r01"},
     MARCH_RAW_RW_SHAPE_TIMES},
    {"MARCH_G",
     {"w00", "r00w10r00w00r00w10", "r00w00w10", "r01w01w11w01", "r01w11w01", "r01w11r01", "r01w01r01"},
     MARCH_G_RW_SHAPE_TIMES},
    {"MARCH_C", {"w00", "r00w10", "r00", "r00w00", "r00", "r01w11", "r01", "r01w01", "r01"}, MARCH_C_RW_SHAPE_TIMES},
    {"MARCH_SL",
     {"w00", "r00r00w10w10r00r00w00w00r00w10", "r00r00w00w00r00r00w10w10r00w00", "r01r01w11w11r01r01w01w01r01w11",
      "r01r01w01w01r01r01w11w11r01w01", "r01"},
     MARCH_SL_RW_SHAPE_TIMES},
    {"MARCH_SS",
     {"w00", "r00r00w00r00w10", "r00r00w10r00w00", "r01r01w01r01w11", "r01r01w11r01w01", "r01"},
     MARCH_SS_RW_SHAPE_TIMES},
    {"MARCH_SSE",
     {"w00", "r00w00r00w10r00", "r00w10r00w00r00", "r01w01r01w11r01", "r01w11r01w01r01", "r01"},
     MARCH_SSE_RW_SHAPE_TIMES},
    {"MARCH_SSI",
     {"w00", "r00w00r00r00w10w10r00", "r00w10r00r00w00w00r00", "r01w01r01r01w11w11r01", "r01w11r01r01w01w01r01", "r01"},
     MARCH_SSI_RW_SHAPE_TIMES},
    {"MARCH_Y",
     {"w00", "w00r00w10w10r00", "w10r00w00w00r00", "r01w01w11w11r01", "r01w11w01w01r01", "r01"},
     MARCH_Y_RW_SHAPE_TIMES},
    {"MARCH_WW_1",
     {"w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00w00w10w00",
      "r00w10w00w10r00",
      "r00",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01w11w01w11",
      "r01w01w11w01r01",
      "r01"},
     MARCH_WW_1_RW_SHAPE_TIMES},
    {"MARCH_WR",
     {"w00",
      "r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00"
      "r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10"
      "r00w00r00"
      "w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00"
      "w00r00w10"
      "r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00"
      "r00w10r00"
      "w00r00w10r00w00r00w10r00w00r00w10r00w00r00w10r00w00r00w00r00w10r00",
      "r00",
      "r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01"
      "r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11"
      "r01w01r01"
      "w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01"
      "w01r01w11"
      "r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01"
      "r01w11r01"
      "w01r01w11r01w01r01w11r01w01r01w11r01w01r01w11r01w01r01w01r01w11r01",
      "r01"},
     MARCH_WR_RW_SHAPE_TIMES},
    {"MSCAN", {"w00", "r00", "w10", "r00"}, MSCAN_RW_SHAPE_TIMES},
    {"MARCH_LR", {"w01", "r01w11", "r00w00r00w10", "r00w00", "r00w10r00w00", "r01"}, MARCH_LR_RW_SHAPE_TIMES},
    {"MARCH_SR", {"w00", "r00w10r00w00", "r00r00", "r00w10", "r01w01r01w11", "r01r01"}, MARCH_SR_RW_SHAPE_TIMES},
    {"MARCH_U", {"w00", "r00w10r00w00", "r00w10", "r01w01r01w11", "r01w01", "r01"}, MARCH_U_RW_SHAPE_TIMES}};

constexpr int SINGLE_MODE_LEN = 3;

// 对stress mode进行组合，目前组合三种，分别对应不同码型
// 第一种码型组合对应defaultStressCode
// 第二种码型组合对应typecalStressCode
// 第三种码型组合对应randomStressCode
// 数组中的元素为HBM_STRESS_MODE_LIST数组的下标
const std::vector<std::vector<HbmStressModeIndex>> HBM_STRESS_MODE_COMBINATION = {
    {MARCH_RAW, MARCH_G, MARCH_SS, MARCH_SSE, MARCH_SSI},
    {MARCH_LA, MARCH_RAW, MARCH_G, MARCH_C, MARCH_SL, MARCH_SS, MARCH_SSE, MARCH_SSI, MARCH_Y, MARCH_WW_1, MARCH_WR,
     MSCAN},
    {MARCH_LA, MARCH_RAW, MARCH_G, MARCH_C, MARCH_SL, MARCH_SS, MARCH_SSE, MARCH_SSI, MARCH_Y, MARCH_WW_1},
};
} // namespace

// 压测源语最小子集及对应int8_t值：
// w00 0 (0 + n * 8)
// w01 1 (1 + n * 8)
// w10 2 (2 + n * 8)
// w11 3 (3 + n * 8)
// r00 4 (4 + n * 8)
// r01 5 (5 + n * 8)
static void DoTransitionForModeNum(std::string modeStr, int modeNumIdx, int modeNumInModeStr,
                                   std::vector<int8_t>& modesNumVec)
{
    std::string modeStrPart = modeStr.substr(static_cast<std::string::size_type>(modeNumIdx * SINGLE_MODE_LEN),
                                             static_cast<std::string::size_type>(SINGLE_MODE_LEN));
    int modeNumPart = 0;
    const int biConversionNum = 2;
    const int numsFor3DigBiNum = 8;
    for (char c : modeStrPart) {
        if (c == '0' || c == 'w') {
            modeNumPart *= biConversionNum;
        } else {
            modeNumPart = modeNumPart * biConversionNum + 1;
        }
    }
    if (modeNumIdx < modeNumInModeStr - 1) {
        modeNumPart += numsFor3DigBiNum;
    }
    modesNumVec.emplace_back(modeNumPart);
}

// 对压测源语，按最小子集w00 w01 w10 w11 r00 r01进行分割，并转换为int8值
static void GetModesNumVec(const std::vector<std::string>& modeStrVec, std::vector<int8_t>& modesNumVec,
                           std::vector<int>& modeLenList)
{
    int modeLen = 0;
    for (std::string modeStr : modeStrVec) {
        int modeNumInModeStr = modeStr.size() / SINGLE_MODE_LEN;
        modeLen += modeNumInModeStr;
        for (int modeNumIdx = 0; modeNumIdx < modeNumInModeStr; modeNumIdx++) {
            DoTransitionForModeNum(modeStr, modeNumIdx, modeNumInModeStr, modesNumVec);
        }
    }
    modeLenList.push_back(modeLen);
}

static void CombinateMode(std::vector<int8_t>& modesNumVec, std::vector<int>& modeLenList,
                          std::vector<int>& rwShapeTimesList, const std::vector<HbmStressModeIndex>& stressModesIndex)
{
    for (auto& stressModeIndex : stressModesIndex) {
        std::vector<std::string> modeStrVec = HBM_STRESS_MODE_LIST[stressModeIndex].modeStrVec;
        GetModesNumVec(modeStrVec, modesNumVec, modeLenList);
        rwShapeTimesList.push_back(HBM_STRESS_MODE_LIST[stressModeIndex].rwShapeTimes);
    }
}

static ge::graphStatus CheckInputParam(const int16_t jumpType, const int64_t mteTime, const int64_t nopTime,
                                       const int64_t duration, const int64_t modeCount)
{
    // 地址跳跃压测目前只支持三种： normal, half jump, butterfly jump
    const int16_t maxJumpType = 2;
    if (jumpType < 0 || jumpType > maxJumpType) {
        return ge::GRAPH_FAILED;
    }

    const int64_t defaultMteTime = 10;
    const int64_t defaultNopTime = 10;
    if (mteTime != defaultMteTime || nopTime != defaultNopTime) {
        return ge::GRAPH_FAILED;
    }

    // duration，即HBM压测时间范围为60~604800
    const int64_t minDuration = 0;
    const int64_t maxDuration = 604800;
    if (duration < minDuration || duration > maxDuration) {
        return ge::GRAPH_FAILED;
    }

    // 目前压测算子只有三种组合，如表HBM_STRESS_MODE_COMBINATION所示
    const int64_t maxModeCount = 2;
    if (modeCount > maxModeCount || modeCount < 0) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

namespace optiling {
static ge::graphStatus InitTiling(gert::TilingContext* context)
{
    HbmStressTestPiTilingData tiling;
    int64_t inputSize = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    int64_t outputSize = context->GetOutputShape(0)->GetOriginShape().GetShapeSize();

    auto workspaces = context->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = WORK_SPACE_SIZE;

    // 初始化参数
    const int16_t jumpType = *(context->GetAttrs()->GetInt(JUMP_TYPE_IDX));
    const int64_t mteTime = *(context->GetAttrs()->GetInt(MTE_TIME_IDX));
    const int64_t nopTime = *(context->GetAttrs()->GetInt(NOP_TIME_IDX));
    const int64_t duration = *(context->GetAttrs()->GetInt(DURATION_IDX));
    const int64_t modeCount = *(context->GetAttrs()->GetInt(MODE_COUNT_IDX));
    if (CheckInputParam(jumpType, mteTime, nopTime, duration, modeCount) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    std::vector<HbmStressModeIndex> stressModesIndex = HBM_STRESS_MODE_COMBINATION[modeCount];
    // 存储源语转换的int8值
    std::vector<int8_t> modesNumVec;
    // 此处将多个stress mode的源语压缩成一个数组存储，在kernel侧，需要对模型进行分割（每个模型对应的rwShapeTimes不同）
    // 所以此处定一个数组，存储每个模型源语的长度，用于kernel侧进行分割
    std::vector<int> modeLenList;
    // 每个模型对应的rwShapeTimes值
    std::vector<int> rwShapeTimesList;

    // 1. 根据传入的modeCount在HBM_STRESS_MODE_COMBINATION数组中找到stress mode组合的索引
    // 2. 遍历stress mode组合的索引，找到对应的stress mode组合，
    //    然后将每个stress mode的源语转换为int8的值，存储在modesNumVec中
    CombinateMode(modesNumVec, modeLenList, rwShapeTimesList, stressModesIndex);

    int8_t modesNum[MAX_CODE_NUM_ARR_LEN] = {-1};
    int modesLen[MAX_COMBINATION_MODE_LEN] = {-1};
    int modesRwShapeTimes[MAX_COMBINATION_MODE_LEN] = {-1};

    // vector转换为数组，通过tiling传递到kernel
    for (size_t idx = 0; idx < MAX_CODE_NUM_ARR_LEN; idx++) {
        if (idx == modesNumVec.size()) {
            modesNum[idx] = static_cast<int8_t>(-1);
            break;
        }
        modesNum[idx] = modesNumVec[idx];
        if ((idx < modeLenList.size()) && (idx < MAX_COMBINATION_MODE_LEN)) {
            modesLen[idx] = modeLenList[idx];
        }

        if ((idx < rwShapeTimesList.size()) && (idx < MAX_COMBINATION_MODE_LEN)) {
            modesRwShapeTimes[idx] = rwShapeTimesList[idx];
        }
    }

    // 使用AIVector数量作block dim，拉起所有aiv
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto aivNum = ascendcPlatform.GetCoreNumAiv();
    context->SetBlockDim(aivNum);

    // 设置tiling中相关变量的值和存放区域
    tiling.set_inputSize(inputSize);
    tiling.set_outputSize(outputSize);
    tiling.set_modesRwShapeTimes(modesRwShapeTimes); // modesRwShapeTimes:压测模型循环执行次数
    tiling.set_modesLen(modesLen);                   // modesLen:每个压测模型源语的长度
    tiling.set_modesNum(modesNum);                   // modesNum:源语数组
    tiling.set_jumpType(jumpType);
    tiling.set_mteTime(mteTime);
    tiling.set_nopTime(nopTime);
    tiling.set_duration(duration);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (context->GetAttrs()->GetInt(MODE_COUNT_IDX) == nullptr ||
        context->GetAttrs()->GetInt(JUMP_TYPE_IDX) == nullptr || context->GetAttrs()->GetInt(MTE_TIME_IDX) == nullptr ||
        context->GetAttrs()->GetInt(NOP_TIME_IDX) == nullptr || context->GetAttrs()->GetInt(DURATION_IDX) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    return InitTiling(context);
}

ge::graphStatus TilingPrepareForHbmStressTestPi(gert::TilingParseContext* context) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(HbmStressTestPi)
    .Tiling(TilingFunc)
    .TilingParse<HbmStressTestPiCompileInfo>(TilingPrepareForHbmStressTestPi); // 向框架注册入口函数
} // namespace optiling
