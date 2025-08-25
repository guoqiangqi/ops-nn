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
    do {                                                                                                      \
        OP_LOGE_WITHOUT_REPORT(opName, errMsg, ##__VA_ARGS__);                                                \
        REPORT_INNER_ERR_MSG(                                                                                 \
            "E69999", "op[%s], " errMsg, Ops::Base::GetSafeStr(Ops::Base::GetOpInfo(opName)), ##__VA_ARGS__); \
    } while (0)

#define VECTOR_INNER_ERR_REPORT_TILIING(opName, errMsg, ...)                                                  \
    do {                                                                                                      \
        OP_LOGE_WITHOUT_REPORT(opName, errMsg, ##__VA_ARGS__);                                                \
        REPORT_INNER_ERR_MSG(                                                                                 \
            "E89999", "op[%s], " errMsg, Ops::Base::GetSafeStr(Ops::Base::GetOpInfo(opName)), ##__VA_ARGS__); \
    } while (0)

#define OP_TILING_CHECK(cond, log_func, expr) \
    do {                                      \
        if (cond) {                           \
            log_func;                         \
            expr;                             \
        }                                     \
    } while (0)

// TODO: 后面的定义在整改完毕后全部删除
#define OPS_LOG_D(OPS_DESC, fmt, ...) dlog_debug(0, "[%s]" fmt, __func__, ##__VA_ARGS__)
#define OPS_LOG_I(OPS_DESC, fmt, ...) dlog_info(0, "[%s]" fmt, __func__, ##__VA_ARGS__)
#define OPS_LOG_W(OPS_DESC, fmt, ...) dlog_warn(0, "[%s]" fmt, __func__, ##__VA_ARGS__)
#define OPS_LOG_E(OPS_DESC, fmt, ...) dlog_error(0, "[%s]" fmt, __func__, ##__VA_ARGS__)
#define OPS_LOG_EVENT(OPS_DESC, fmt, ...) dlog_event(0, "[%s]" fmt, __func__, ##__VA_ARGS__)

#define OPS_ERR_IF(COND, LOG_FUNC, EXPR) \
    if (__builtin_expect(COND, 0)) {     \
        LOG_FUNC;                        \
        EXPR;                            \
    }

#define OPS_CHECK_NULL_WITH_CONTEXT OP_CHECK_NULL_WITH_CONTEXT
#define OPS_REPORT_VECTOR_INNER_ERR(OPS_DESC, ...) OPS_LOG_E(OPS_DESC, ##__VA_ARGS__)
#define OPS_REPORT_CUBE_INNER_ERR(OPS_DESC, ...) OPS_LOG_E(OPS_DESC, ##__VA_ARGS__)

#define OP_LOGE_IF(condition, returnValue, opName, fmt, ...)                                                     \
    static_assert(std::is_same<bool, std::decay<decltype(condition)>::type>::value, "condition should be bool"); \
    do {                                                                                                         \
        if (unlikely(condition)) {                                                                               \
            OP_LOGE(opName, fmt, ##__VA_ARGS__);                                                                 \
            return returnValue;                                                                                  \
        }                                                                                                        \
    } while (0)

LOG_FUNC_VISIBILITY int32_t AlogCheckDebugLevel(uint32_t moduleId, int32_t level) __attribute((weak));

constexpr const int OP_MAX_LOG_SIZE = 16000;
constexpr const int OP_MSG_HEADER_LEN = 200;
// print very long log. long line will be split to multipile lines
#define OP_LOG_FULL(level, opname, format, ...)                                                              \
    do {                                                                                                     \
        if (0 == AlogCheckDebugLevel(OP, level)) {                                                           \
            break;                                                                                           \
        }                                                                                                    \
        char msgbufxyz[OP_MAX_LOG_SIZE];                                                                     \
        size_t msgmaxlen = (MSG_LENGTH - OP_MSG_HEADER_LEN);                                                 \
        int rettmp = snprintf_s(msgbufxyz, sizeof(msgbufxyz), sizeof(msgbufxyz) - 1, format, ##__VA_ARGS__); \
        if (rettmp == -1) {                                                                                  \
            msgbufxyz[sizeof(msgbufxyz) - 1] = '\0';                                                         \
        }                                                                                                    \
        size_t msglength = std::strlen(msgbufxyz);                                                           \
        if (msglength < msgmaxlen) {                                                                         \
            OpLogSub(OP, level, opname, "%s", msgbufxyz);                                                    \
            break;                                                                                           \
        }                                                                                                    \
        char* msgchunkbegin = msgbufxyz;                                                                     \
        char* msgchunkend = nullptr;                                                                         \
        while (msgchunkbegin < msgbufxyz + msglength) {                                                      \
            if (msgchunkbegin[0] == '\n') {                                                                  \
                OpLogSub(OP, level, opname, "");                                                             \
                msgchunkbegin += 1;                                                                          \
                continue;                                                                                    \
            }                                                                                                \
            msgchunkend = std::strchr(msgchunkbegin, '\n');                                                  \
            if (msgchunkend == nullptr) {                                                                    \
                msgchunkend = msgchunkbegin + std::strlen(msgchunkbegin);                                    \
            }                                                                                                \
            while (msgchunkend > msgchunkbegin) {                                                            \
                std::string msgchunk(                                                                        \
                    msgchunkbegin, std::min(msgmaxlen, static_cast<size_t>(msgchunkend - msgchunkbegin)));   \
                OpLogSub(OP, level, opname, "%s", msgchunk.c_str());                                         \
                msgchunkbegin += msgchunk.size();                                                            \
            }                                                                                                \
            msgchunkbegin += 1;                                                                              \
        }                                                                                                    \
    } while (0)

#define OP_LOGI_IF_RETURN(condition, returnValue, opName, fmt, ...)                                              \
    static_assert(std::is_same<bool, std::decay<decltype(condition)>::type>::value, "condition should be bool"); \
    do {                                                                                                         \
        if (unlikely(condition)) {                                                                               \
            OP_LOGI(opName, fmt, ##__VA_ARGS__);                                                                 \
            return returnValue;                                                                                  \
        }                                                                                                        \
    } while (0)
#endif // COMMON_INC_ERROR_UTIL_H_
