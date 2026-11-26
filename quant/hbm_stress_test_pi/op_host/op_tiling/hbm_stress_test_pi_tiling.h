/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __HBM_STRESS_TEST_PI_TILING_H__
#define __HBM_STRESS_TEST_PI_TILING_H__

#include <cstdint>
#include "register/tilingdata_base.h"

// 定义tilingdata类
// inputSize：input向量大小
// outputSize：output向量大小
// modesRwShapeTimes：压测模型循环执行次数
// modesLen：每个压测模型源语的长度
// modesNum：源语数组
// jumpType：跳跃压测类型
// mteTime：mte时间
// nopTime：nop时间
// duration：压测总时长
namespace optiling {

constexpr int MAX_CODE_NUM_ARR_LEN = 1024;
constexpr int MAX_COMBINATION_MODE_LEN = 15;
constexpr int MAX_MODE_LEN = 512;

BEGIN_TILING_DATA_DEF(HbmStressTestPiTilingData)
TILING_DATA_FIELD_DEF(int64_t, inputSize);
TILING_DATA_FIELD_DEF(int64_t, outputSize);
TILING_DATA_FIELD_DEF_ARR(int32_t, MAX_COMBINATION_MODE_LEN, modesRwShapeTimes);
TILING_DATA_FIELD_DEF_ARR(int32_t, MAX_COMBINATION_MODE_LEN, modesLen);
TILING_DATA_FIELD_DEF_ARR(int8_t, MAX_CODE_NUM_ARR_LEN, modesNum);
TILING_DATA_FIELD_DEF(int16_t, jumpType);
TILING_DATA_FIELD_DEF(int64_t, mteTime);
TILING_DATA_FIELD_DEF(int64_t, nopTime);
TILING_DATA_FIELD_DEF(int64_t, duration);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(HbmStressTestPi, HbmStressTestPiTilingData)

struct HbmStressTestPiCompileInfo {
    int64_t ub_size;
    int64_t core_num;
    bool isVectorHistV2Support{false};
};
} // namespace optiling

#endif // __HBM_STRESS_TEST_PI_TILING_H__
