/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file error_util.h
 * \brief
 */
#ifndef COMMON_INC_ERROR_UTIL_H_
#define COMMON_INC_ERROR_UTIL_H_

#include "log/error_code.h"
#include "log/log.h"
#include "graph/operator.h"

#define CUBE_INNER_ERR_REPORT(opName, errMsg, ...)                                                            \
do {                                                                                                          \
    OP_LOGE_WITHOUT_REPORT(opName, errMsg, ##__VA_ARGS__);                                                    \
    REPORT_INNER_ERR_MSG("E69999", "op[%s], " errMsg, Ops::Base::GetSafeStr(Ops::Base::GetOpInfo(opName)),    \
                         ##__VA_ARGS__);                                                                      \
} while (0)

#define OP_TILING_CHECK(cond, log_func, expr) \
    do {                                      \
        if (cond) {                           \
            log_func;                         \
            expr;                             \
        }                                     \
    } while (0)

// TODO: 后面的定义在整改完毕后全部删除
#define OPS_LOG_D(OPS_DESC, fmt, ...)                            \
    dlog_debug(0, "[%s]" fmt, __func__, ##__VA_ARGS__)
#define OPS_LOG_I(OPS_DESC, fmt, ...)                            \
    dlog_info(0, "[%s]" fmt, __func__, ##__VA_ARGS__)
#define OPS_LOG_W(OPS_DESC, fmt, ...)                            \
    dlog_warn(0, "[%s]" fmt, __func__, ##__VA_ARGS__)
#define OPS_LOG_E(OPS_DESC, fmt, ...)                            \
    dlog_error(0, "[%s]" fmt, __func__, ##__VA_ARGS__)
#define OPS_LOG_EVENT(OPS_DESC, fmt, ...)                        \
    dlog_event(0, "[%s]" fmt, __func__, ##__VA_ARGS__)

#define OPS_ERR_IF(COND, LOG_FUNC, EXPR) \
    if (__builtin_expect(COND, 0)) {     \
        LOG_FUNC;                        \
        EXPR;                            \
    }

#define OPS_CHECK_NULL_WITH_CONTEXT OP_CHECK_NULL_WITH_CONTEXT
#define OPS_REPORT_VECTOR_INNER_ERR(OPS_DESC, ...) OPS_LOG_E(OPS_DESC, ##__VA_ARGS__)
#define OPS_REPORT_CUBE_INNER_ERR(OPS_DESC, ...) OPS_LOG_E(OPS_DESC, ##__VA_ARGS__)
#endif  // COMMON_INC_ERROR_UTIL_H_
