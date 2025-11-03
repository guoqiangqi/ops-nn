/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file op_util.h
 * \brief
 */
#ifndef COMMON_INC_LOG_H
#define COMMON_INC_LOG_H

#include <sys/syscall.h>
#include <cstdint>
#include <unistd.h>
#include "log_weak.h"

namespace aicpu {
inline int64_t GetTid()
{
  thread_local static int64_t tid = syscall(__NR_gettid);
  return tid;
}
}

#define KERNEL_LOG_DEBUG(fmt, ...)                                                    \
  do {                                                                                \
    if ((&CheckLogLevel != nullptr) && (&DlogRecord != nullptr)) {                    \
      dlog_debug(AICPU, "[%s:%d][%s][tid:%ld]" fmt, __FILE__, __LINE__, __func__,     \
                 aicpu::GetTid(), ##__VA_ARGS__);                                     \
    }                                                                                 \
  } while (0)

#define KERNEL_LOG_INFO(fmt, ...)                                                     \
  do {                                                                                \
    if ((&CheckLogLevel != nullptr) && (&DlogRecord != nullptr)) {                    \
      dlog_info(AICPU, "[%s:%d][%s][tid:%ld]" fmt, __FILE__, __LINE__, __func__,      \
                aicpu::GetTid(), ##__VA_ARGS__);                                      \
    }                                                                                 \
  } while (0)

#define KERNEL_LOG_WARN(fmt, ...)                                                     \
  do {                                                                                \
    if ((&CheckLogLevel != nullptr) && (&DlogRecord != nullptr)) {                    \
      dlog_warn(AICPU, "[%s:%d][%s][tid:%ld]" fmt, __FILE__, __LINE__, __func__,      \
                aicpu::GetTid(), ##__VA_ARGS__);                                      \
    }                                                                                 \
  } while (0)

#define KERNEL_LOG_ERROR(fmt, ...)                                                    \
  do {                                                                                \
    if (&DlogRecord != nullptr) {                                                     \
      dlog_error(AICPU, "[%s:%d][%s][tid:%ld]" fmt, __FILE__, __LINE__, __func__,     \
                 aicpu::GetTid(), ##__VA_ARGS__);                                     \
    }                                                                                 \
  } while (0)

#define KERNEL_LOG_EVENT(fmt, ...)                                                    \
  do {                                                                                \
    if ((&CheckLogLevel != nullptr) && (&DlogRecord != nullptr)) {                    \
      dlog_info(static_cast<int32_t>(static_cast<uint32_t>(AICPU) |                   \
                static_cast<uint32_t>(RUN_LOG_MASK)), "[%s:%d][%s][tid:%ld]" fmt,     \
                __FILE__, __LINE__, __func__, aicpu::GetTid(), ##__VA_ARGS__);        \
    }                                                                                 \
  } while (0)
#endif

#define KERNEL_CHECK_NULLPTR_VOID(value, logText...) \
  if (value == nullptr) {                            \
    KERNEL_LOG_ERROR(logText);                       \
    return;                                          \
  }

#define KERNEL_CHECK_FALSE(condition, errorCode, logText...)  \
  if (!(condition)) {                                         \
    KERNEL_LOG_ERROR(logText);                                \
    return errorCode;                                         \
  }

#define KERNEL_CHECK_NULLPTR(value, errorCode, logText...) \
  if (value == nullptr) {                                  \
    KERNEL_LOG_ERROR(logText);                             \
    return errorCode;                                      \
  }

#define KERNEL_CHECK_ASSIGN_64S_MULTI(A, B, result, errorCode)            \
  if ((A) != 0 && (B) != 0 && ((INT64_MAX) / (A)) <= (B)) {               \
    KERNEL_LOG_ERROR("Integer reversed multiA: %llu * multiB: %llu", (A), \
                     (B));                                                \
    return errorCode;                                                     \
  }                                                                       \
  (result) = ((A) * (B));

#endif  // COMMON_INC_LOG_H
