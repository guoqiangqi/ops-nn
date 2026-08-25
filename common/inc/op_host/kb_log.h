/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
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
#ifndef RUNTIME_KB_COMMON_UTILS_KB_LOG_H_
#define RUNTIME_KB_COMMON_UTILS_KB_LOG_H_
#include "alog_pub.h"
#include <limits.h>
#include <unistd.h>
#include <sys/syscall.h>

constexpr int32_t TUNE_MODULE = static_cast<int32_t>(TUNE);

#define OPPROTO_SUBMOD_NAME "OP_PROTO"
namespace RuntimeKb {
static inline uint64_t GetTid() {
  return static_cast<uint64_t>(syscall(__NR_gettid));
}
}
#define CANNKB_LOGD(format, ...)                                                                   \
  do {                                                                                              \
    if (AlogCheckDebugLevel(TUNE_MODULE, DLOG_DEBUG) == 1) {                                        \
                AlogRecord(TUNE_MODULE, DLOG_TYPE_DEBUG, DLOG_DEBUG,                                \
                    "[%s:%d][%s][Tid:%lu]" format "\n",                                              \
                    __FILE__, __LINE__, "CANNKB",                                                   \
                    RuntimeKb::GetTid(), ##__VA_ARGS__);                                                     \
            }                                                                                       \
  } while (0)

#define CANNKB_LOGI(format, ...)                                                                  \
  do {                                                                                            \
    if (AlogCheckDebugLevel(TUNE_MODULE, DLOG_INFO) == 1) {                                        \
                AlogRecord(TUNE_MODULE, DLOG_TYPE_DEBUG, DLOG_INFO,                                \
                    "[%s:%d][%s][Tid:%lu]" format "\n",                                              \
                    __FILE__, __LINE__, "CANNKB",                                                   \
                    RuntimeKb::GetTid(), ##__VA_ARGS__);                                                     \
            }                                                                                       \
  } while (0)

#define CANNKB_LOGW(format, ...)                                                                  \
  do {                                                                                            \
    if (AlogCheckDebugLevel(TUNE_MODULE, DLOG_WARN) == 1) {                                        \
                AlogRecord(TUNE_MODULE, DLOG_TYPE_DEBUG, DLOG_WARN,                                \
                    "[%s:%d][%s][Tid:%lu]" format "\n",                                              \
                    __FILE__, __LINE__, "CANNKB",                                                   \
                    RuntimeKb::GetTid(), ##__VA_ARGS__);                                                     \
            }                                                                                       \
  } while (0)

#define CANNKB_LOGE(format, ...)                                                                   \
  do {                                                                                             \
    if (AlogCheckDebugLevel(TUNE_MODULE, DLOG_ERROR) == 1) {                                        \
                AlogRecord(TUNE_MODULE, DLOG_TYPE_DEBUG, DLOG_ERROR,                                \
                    "[%s:%d][%s][Tid:%lu]" format "\n",                                              \
                    __FILE__, __LINE__, "CANNKB",                                                   \
                    RuntimeKb::GetTid(), ##__VA_ARGS__);                                                     \
            }                                                                                       \
  } while (0)

#define CANNKB_LOGEVENT(format, ...)                                                               \
  do {                                                                                             \
    if (AlogCheckDebugLevel(TUNE_MODULE, DLOG_INFO) == 1) {                                        \
                AlogRecord(TUNE_MODULE, DLOG_TYPE_DEBUG, DLOG_INFO,                                \
                    "[%s:%d][%s][Tid:%lu]" format "\n",                                              \
                    __FILE__, __LINE__, "CANNKB",                                                   \
                    RuntimeKb::GetTid(), ##__VA_ARGS__);                                                     \
            }                                                                                       \
  } while (0)
#endif
