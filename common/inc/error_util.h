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
 * \file error_util.h
 * \brief
 */
#ifndef COMMON_INC_ERROR_UTIL_H_
#define COMMON_INC_ERROR_UTIL_H_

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

#define OPS_LOG_D(OPS_DESC, fmt, ...) \
    D_OP_LOGD(Ops::Base::GetSafeStr(Ops::Base::GetOpInfo(OPS_DESC)), fmt, ##__VA_ARGS__)
#define OPS_LOG_I(OPS_DESC, fmt, ...) \
    D_OP_LOGI(Ops::Base::GetSafeStr(Ops::Base::GetOpInfo(OPS_DESC)), fmt, ##__VA_ARGS__)
#define OPS_LOG_W(OPS_DESC, fmt, ...) \
    D_OP_LOGW(Ops::Base::GetSafeStr(Ops::Base::GetOpInfo(OPS_DESC)), fmt, ##__VA_ARGS__)
#define OPS_LOG_E(OPS_DESC, fmt, ...) \
    D_OP_LOGE(Ops::Base::GetSafeStr(Ops::Base::GetOpInfo(OPS_DESC)), fmt, ##__VA_ARGS__)

#define OPS_ERR_IF(COND, LOG_FUNC, EXPR) \
    if (__builtin_expect(COND, 0)) {     \
        LOG_FUNC;                        \
        EXPR;                            \
    }

template <typename T>
std::string Shape2String(const T& shape) {
    std::ostringstream oss;
    oss << "[";
    if (shape.GetDimNum() > 0) {
        for (size_t i = 0; i < shape.GetDimNum() - 1; ++i) {
            oss << shape.GetDim(i) << ", ";
        }
        oss << shape.GetDim(shape.GetDimNum() - 1);
    }
    oss << "]";
    return oss.str();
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

#define OP_LOGW_IF(condition, opName, fmt, ...)                                                                \
  static_assert(std::is_same<bool, std::decay<decltype(condition)>::type>::value, "condition should be bool"); \
  do {                                                                                                         \
    if (unlikely(condition)) {                                                                                 \
      OP_LOGW(opName, fmt, ##__VA_ARGS__);                                                                     \
    }                                                                                                          \
  } while (0)

#define OP_LOGI_IF_RETURN(condition, returnValue, opName, fmt, ...)                                              \
    static_assert(std::is_same<bool, std::decay<decltype(condition)>::type>::value, "condition should be bool"); \
    do {                                                                                                         \
        if (unlikely(condition)) {                                                                               \
            OP_LOGI(opName, fmt, ##__VA_ARGS__);                                                                 \
            return returnValue;                                                                                  \
        }                                                                                                        \
    } while (0)

/**
 * EZ0035: Internal error - nullptr
 * opName:string - Operator name
 * objectName:string - Object name
 * context:string - Context information
 * errMessage: Internal pointer [objectName] is null. Context: [context].
 */
#define OP_LOGE_FOR_INTERNAL_NULLPTR_ERROR(opName, objectName, context)              \
    do {                                                                              \
        std::string _safe_opName_(opName);                                            \
        std::string _safe_objectName_(objectName);                                    \
        std::string _safe_context_(context);                                          \
        OP_LOGE_WITHOUT_REPORT(                                                       \
            _safe_opName_.c_str(),                                                    \
            "Internal pointer [%s] is null. Context: %s.",                            \
            _safe_objectName_.c_str(), _safe_context_.c_str());                      \
        const std::vector<const char*> msgKey = {"object_name", "context"};          \
        const std::vector<const char*> msgvalue = {                                   \
            _safe_objectName_.c_str(), _safe_context_.c_str()};                      \
        REPORT_PREDEFINED_ERR_MSG("EZ0035", msgKey, msgvalue);                        \
    } while (0)

/**
 * EZ0036: Internal error - memory allocation
 * opName:string - Operator name
 * objectName:string - Object name
 * errMessage: Failed to allocate memory for [objectName] in operator [opName].
 */
#define OP_LOGE_FOR_INTERNAL_MEMORY_ALLOCATION_ERROR(opName, objectName)             \
    do {                                                                              \
        std::string _safe_opName_(opName);                                            \
        std::string _safe_objectName_(objectName);                                    \
        OP_LOGE_WITHOUT_REPORT(                                                       \
            _safe_opName_.c_str(),                                                    \
            "Failed to allocate memory for %s in operator %s.",                        \
            _safe_objectName_.c_str(), _safe_opName_.c_str());                        \
        const std::vector<const char*> msgKey = {"object_name", "op_name"};          \
        const std::vector<const char*> msgvalue = {                                   \
            _safe_objectName_.c_str(), _safe_opName_.c_str()};                       \
        REPORT_PREDEFINED_ERR_MSG("EZ0036", msgKey, msgvalue);                        \
    } while (0)

/**
 * EZ0037: Internal error - tiling
 * opName:string - Operator name
 * reason:string - Reason for the error
 * errMessage: Tiling calculation failed in operator [opName]. Reason: [reason].
 */
#define OP_LOGE_FOR_INTERNAL_TILING_ERROR(opName, reason)                            \
    do {                                                                              \
        std::string _safe_opName_(opName);                                            \
        std::string _safe_reason_(reason);                                            \
        OP_LOGE_WITHOUT_REPORT(                                                       \
            _safe_opName_.c_str(),                                                    \
            "Tiling calculation failed in operator %s. Reason: %s.",                  \
            _safe_opName_.c_str(), _safe_reason_.c_str());                            \
        const std::vector<const char*> msgKey = {"op_name", "reason"};                \
        const std::vector<const char*> msgvalue = {                                   \
            _safe_opName_.c_str(), _safe_reason_.c_str()};                            \
        REPORT_PREDEFINED_ERR_MSG("EZ0037", msgKey, msgvalue);                        \
    } while (0)

/**
 * EZ0038: Internal error - type mapping
 * opName:string - Operator name
 * reason:string - Reason for the error
 * errMessage: Type mapping failed in operator [opName]. Reason: [reason].
 */
#define OP_LOGE_FOR_INTERNAL_TYPE_MAPPING_ERROR(opName, reason)                      \
    do {                                                                              \
        std::string _safe_opName_(opName);                                            \
        std::string _safe_reason_(reason);                                            \
        OP_LOGE_WITHOUT_REPORT(                                                       \
            _safe_opName_.c_str(),                                                    \
            "Type mapping failed in operator %s. Reason: %s.",                        \
            _safe_opName_.c_str(), _safe_reason_.c_str());                            \
        const std::vector<const char*> msgKey = {"op_name", "reason"};                \
        const std::vector<const char*> msgvalue = {                                   \
            _safe_opName_.c_str(), _safe_reason_.c_str()};                            \
        REPORT_PREDEFINED_ERR_MSG("EZ0038", msgKey, msgvalue);                        \
    } while (0)

/**
 * EZ0039: Internal error - memory operation
 * opName:string - Operator name
 * operation:string - Operation name
 * reason:string - Reason for the error
 * errMessage: Memory operation [operation] failed in operator [opName]. Reason: [reason].
 */
#define OP_LOGE_FOR_INTERNAL_MEMORY_OPERATION_ERROR(opName, operation, reason)       \
    do {                                                                              \
        std::string _safe_opName_(opName);                                            \
        std::string _safe_operation_(operation);                                      \
        std::string _safe_reason_(reason);                                            \
        OP_LOGE_WITHOUT_REPORT(                                                       \
            _safe_opName_.c_str(),                                                    \
            "Memory operation [%s] failed in operator %s. Reason: %s.",               \
            _safe_operation_.c_str(), _safe_opName_.c_str(), _safe_reason_.c_str());  \
        const std::vector<const char*> msgKey = {"operation", "op_name", "reason"};   \
        const std::vector<const char*> msgvalue = {                                   \
            _safe_operation_.c_str(), _safe_opName_.c_str(), _safe_reason_.c_str()};  \
        REPORT_PREDEFINED_ERR_MSG("EZ0039", msgKey, msgvalue);                        \
    } while (0)

/**
 * EZ0040: Internal error - registry
 * opName:string - Operator name
 * reason:string - Reason for the error
 * errMessage: Registry error in operator [opName]. Reason: [reason].
 */
#define OP_LOGE_FOR_INTERNAL_REGISTRY_ERROR(opName, reason)                          \
    do {                                                                              \
        std::string _safe_opName_(opName);                                            \
        std::string _safe_reason_(reason);                                            \
        OP_LOGE_WITHOUT_REPORT(                                                       \
            _safe_opName_.c_str(),                                                    \
            "Registry error in operator %s. Reason: %s.",                             \
            _safe_opName_.c_str(), _safe_reason_.c_str());                            \
        const std::vector<const char*> msgKey = {"op_name", "reason"};                \
        const std::vector<const char*> msgvalue = {                                   \
            _safe_opName_.c_str(), _safe_reason_.c_str()};                            \
        REPORT_PREDEFINED_ERR_MSG("EZ0040", msgKey, msgvalue);                        \
    } while (0)

/**
 * EZ0041: Internal error - context
 * opName:string - Operator name
 * reason:string - Reason for the error
 * errMessage: Context error in operator [opName]. Reason: [reason].
 */
#define OP_LOGE_FOR_INTERNAL_CONTEXT_ERROR(opName, reason)                           \
    do {                                                                              \
        std::string _safe_opName_(opName);                                            \
        std::string _safe_reason_(reason);                                            \
        OP_LOGE_WITHOUT_REPORT(                                                       \
            _safe_opName_.c_str(),                                                    \
            "Context error in operator %s. Reason: %s.",                              \
            _safe_opName_.c_str(), _safe_reason_.c_str());                            \
        const std::vector<const char*> msgKey = {"op_name", "reason"};                \
        const std::vector<const char*> msgvalue = {                                   \
            _safe_opName_.c_str(), _safe_reason_.c_str()};                            \
        REPORT_PREDEFINED_ERR_MSG("EZ0041", msgKey, msgvalue);                        \
    } while (0)

/**
 * EZ0042: Internal error - function failed
 * opName:string - Operator name
 * functionName:string - Function name
 * reason:string - Reason for the error
 * errMessage: Function [functionName] execution failed in operator [opName]. Reason: [reason].
 */
#define OP_LOGE_FOR_INTERNAL_FUNCTION_FAILED(opName, functionName, reason)           \
    do {                                                                              \
        std::string _safe_opName_(opName);                                            \
        std::string _safe_functionName_(functionName);                                \
        std::string _safe_reason_(reason);                                            \
        OP_LOGE_WITHOUT_REPORT(                                                       \
            _safe_opName_.c_str(),                                                    \
            "Function [%s] execution failed in operator %s. Reason: %s.",             \
            _safe_functionName_.c_str(), _safe_opName_.c_str(), _safe_reason_.c_str());\
        const std::vector<const char*> msgKey = {"function_name", "op_name", "reason"};\
        const std::vector<const char*> msgvalue = {                                   \
            _safe_functionName_.c_str(), _safe_opName_.c_str(), _safe_reason_.c_str()};\
        REPORT_PREDEFINED_ERR_MSG("EZ0042", msgKey, msgvalue);                        \
    } while (0)

/**
 * EZ0043: Internal error - platform
 * opName:string - Operator name
 * reason:string - Reason for the error
 * errMessage: Platform error in operator [opName]. Reason: [reason].
 */
#define OP_LOGE_FOR_INTERNAL_PLATFORM_ERROR(opName, reason)                          \
    do {                                                                              \
        std::string _safe_opName_(opName);                                            \
        std::string _safe_reason_(reason);                                            \
        OP_LOGE_WITHOUT_REPORT(                                                       \
            _safe_opName_.c_str(),                                                    \
            "Platform error in operator %s. Reason: %s.",                             \
            _safe_opName_.c_str(), _safe_reason_.c_str());                            \
        const std::vector<const char*> msgKey = {"op_name", "reason"};                \
        const std::vector<const char*> msgvalue = {                                   \
            _safe_opName_.c_str(), _safe_reason_.c_str()};                            \
        REPORT_PREDEFINED_ERR_MSG("EZ0043", msgKey, msgvalue);                        \
    } while (0)

#endif  // COMMON_INC_ERROR_UTIL_H_
