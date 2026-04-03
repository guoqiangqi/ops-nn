/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_INC_ADAPTER_ERROR_MANAGER_PUB_H
#define HCCL_INC_ADAPTER_ERROR_MANAGER_PUB_H

#include <string>
#include <vector>

constexpr char HCCL_RPT_CODE[] = "EI9999";  // 每个组件有固定的标识号码
using ErrContextPub = struct Context_Pub {
    uint64_t work_stream_id;
    std::string first_stage;
    std::string second_stage;
    std::string log_header;
};

ErrContextPub hrtErrMGetErrorContextPub(void);
void hrtErrMSetErrorContextPub(ErrContextPub errorContextPub);

//以下方法不直接使用只在宏定义中使用
__attribute__((weak)) void RptInputErr(std::string error_code, std::vector<std::string> key,
    std::vector<std::string> value);

__attribute__((weak)) void RptEnvErr(std::string error_code, std::vector<std::string> key,
    std::vector<std::string> value);

__attribute__((weak)) void RptInnerErrPrt(const char *fmt, ...);

__attribute__((weak)) void RptCallErr(const char *fmt, ...);

__attribute__((weak)) void RptCallErrPrt(const char *fmt, ...);

#define RPT_INPUT_ERR(result, error_code, key, value) do { \
    if (UNLIKELY(result) && RptInputErr != nullptr) {     \
        RptInputErr(error_code, key, value);          \
    }                                                       \
} while (0)

#define RPT_ENV_ERR(result, error_code, key, value) do { \
    if (UNLIKELY(result) && RptEnvErr != nullptr) {                               \
        RptEnvErr(error_code, key, value);        \
    }                                                    \
} while (0)

#define RPT_INNER_ERR_PRT(fmt, ...) do { \
    if (RptInnerErrPrt != nullptr) {                               \
        RptInnerErrPrt(fmt, ##__VA_ARGS__);         \
    }                                                    \
} while (0)

#define RPT_CALL_ERR(result, fmt, ...) do { \
    if (UNLIKELY(result) && RptCallErr != nullptr) {                               \
        RptCallErr(fmt, ##__VA_ARGS__);         \
    }                                                    \
} while (0)

#define RPT_CALL_ERR_PRT(fmt, ...) do { \
    if (RptCallErrPrt != nullptr) {                               \
        RptCallErrPrt(fmt, ##__VA_ARGS__);         \
    }                                                    \
} while (0)

#endif
