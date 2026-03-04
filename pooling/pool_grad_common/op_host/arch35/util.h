/**
 * Copyright (c) 20265 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file util.h
 * \brief
 */

#ifndef POOL_GRAD_COMMON_UTIL_H
#define POOL_GRAD_COMMON_UTIL_H

static const gert::Shape g_vec_1_shape = {1};
constexpr int64_t MAX_INT32 = 2147483647;
static constexpr int64_t DIGIT_TWO = 2;
static constexpr size_t WS_SYS_SIZE = static_cast<size_t>(16 * 1024 * 1024);

struct PoolGradInputInfoCommon {
    int64_t hPad{0};
    int64_t wPad{0};
    int64_t hStride{1};
    int64_t wStride{1};
    int64_t hKernel{1};
    int64_t wKernel{1};
    int64_t hDilation{1};
    int64_t wDilation{1};
    int64_t nX{1};
    int64_t cX{1};
    int64_t hX{1};
    int64_t wX{1};
    int64_t nGrad{1};
    int64_t cGrad{1};
    int64_t hGrad{1};
    int64_t wGrad{1};
    bool ceilMode{false};
    int64_t gradShapeSize{0};
    ge::DataType inputDtype{ge::DataType::DT_FLOAT};
    ge::DataType indexDtype{ge::DataType::DT_INT32};
    int64_t isInt32Meet{1};
    ge::Format inputFormat{ge::Format::FORMAT_NHWC};
};

static inline bool IsGreaterThanInt32MaxNHWC(const PoolGradInputInfoCommon& inputData)
{
    int64_t planeSize = inputData.hX * inputData.wX * inputData.cX;
    return planeSize > static_cast<int64_t>(INT32_MAX);
}

static inline bool IsGreaterThanInt32MaxNCHW(const PoolGradInputInfoCommon& inputData)
{
    int64_t planeSize = inputData.hX * inputData.wX
    return planeSize > static_cast<int64_t>(INT32_MAX);
}

static bool IsInvalidPaddingMode(std::string padMode)
{
    const std::set<std::string> supportedPadModeList = {"SAME", "VALID"};
    bool padModeInValid = (supportedPadModeList.count(padMode) == 0);
    return padModeInValid;
}

static bool IsInvalidPaddingModeWithCalculated(std::string padMode)
{
    const std::set<std::string> supportedPadModeList = {"SAME", "VALID", "CALCULATED"};
    bool padModeInValid = (supportedPadModeList.count(padMode) == 0);
    return padModeInValid;
}
#endif