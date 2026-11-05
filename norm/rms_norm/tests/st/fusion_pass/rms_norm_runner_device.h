/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef RMS_NORM_RUNNER_DEVICE_H_
#define RMS_NORM_RUNNER_DEVICE_H_
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

inline std::string RmsNormTestDevice()
{
    const char* value = std::getenv("RMSNORM_TEST_DEVICE");
    const std::string device = value == nullptr ? "0" : value;
    if (device.empty() || !std::all_of(device.begin(), device.end(), [](char c) { return c >= '0' && c <= '9'; }) ||
        std::stoull(device) > static_cast<unsigned long long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("RMSNORM_TEST_DEVICE must be a nonnegative device index");
    }
    return device;
}
#endif
