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
 * EZ0009: Parameter shape error (single parameter, with reason)
 * opName:string - Operator name
 * paramName:string - Parameter name
 * incorrectShape:string - Actual incorrect shape, format like "[1,128]"
 * reason:string - Reason for the error
 * errMessage: Parameter [paramName] of operator [opName] has incorrect shape [incorrectShape]. Reason: [reason].
 */
#define OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, paramName, incorrectShape, reason)                            \
    do {                                                                                                            \
        std::string _safe_opName_(opName);                                                                          \
        std::string _safe_paramName_(paramName);                                                                    \
        std::string _safe_incorrectShape_(incorrectShape);                                                          \
        std::string _safe_reason_(reason);                                                                          \
        OP_LOGE_WITHOUT_REPORT(                                                                                     \
            _safe_opName_.c_str(), "Parameter %s of operator %s has incorrect shape [%s]. Reason: %s.",             \
            _safe_paramName_.c_str(), _safe_opName_.c_str(), _safe_incorrectShape_.c_str(), _safe_reason_.c_str()); \
        const std::vector<const char*> msgKey = {"param_name", "op_name", "incorrect_shape", "reason"};             \
        const std::vector<const char*> msgvalue = {                                                                 \
            _safe_paramName_.c_str(), _safe_opName_.c_str(), _safe_incorrectShape_.c_str(), _safe_reason_.c_str()}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0009", msgKey, msgvalue);                                                      \
    } while (0)

/**
 * EZ0010: Parameters shape error (multiple parameters, with reason)
 * opName:string - Operator name
 * paramNames:string - Parameter names
 * incorrectShapes:string - Actual incorrect shapes
 * reason:string - Reason for the error
 * errMessage: Parameters [paramNames] of operator [opName] have incorrect shapes [incorrectShapes]. Reason: [reason].
 */
#define OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName, paramNames, incorrectShapes, reason)                           \
    do {                                                                                                              \
        std::string _safe_opName_(opName);                                                                            \
        std::string _safe_paramNames_(paramNames);                                                                    \
        std::string _safe_incorrectShapes_(incorrectShapes);                                                          \
        std::string _safe_reason_(reason);                                                                            \
        OP_LOGE_WITHOUT_REPORT(                                                                                       \
            _safe_opName_.c_str(), "Parameters %s of operator %s have incorrect shapes %s. Reason: %s.",              \
            _safe_paramNames_.c_str(), _safe_opName_.c_str(), _safe_incorrectShapes_.c_str(), _safe_reason_.c_str()); \
        const std::vector<const char*> msgKey = {"param_names", "op_name", "incorrect_shapes", "reason"};             \
        const std::vector<const char*> msgvalue = {                                                                   \
            _safe_paramNames_.c_str(), _safe_opName_.c_str(), _safe_incorrectShapes_.c_str(), _safe_reason_.c_str()}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0010", msgKey, msgvalue);                                                        \
    } while (0)

/**
 * EZ0011: Parameter shape dim error (single parameter, with correct dim)
 * opName:string - Operator name
 * paramName:string - Parameter name
 * incorrectDim:string - Actual dimension, format like "2D" or "3D"
 * correctDim:string - Expected dimension, format like "4D"
 * errMessage: Parameter [paramName] of operator [opName] has incorrect shape dim [incorrectDim]. The correct one should
 * be [correctDim].
 */
#define OP_LOGE_FOR_INVALID_SHAPEDIM(opName, paramName, incorrectDim, correctDim)                                     \
    do {                                                                                                              \
        std::string _safe_opName_(opName);                                                                            \
        std::string _safe_paramName_(paramName);                                                                      \
        std::string _safe_incorrectDim_(incorrectDim);                                                                \
        std::string _safe_correctDim_(correctDim);                                                                    \
        OP_LOGE_WITHOUT_REPORT(                                                                                       \
            _safe_opName_.c_str(),                                                                                    \
            "Parameter %s of operator %s has incorrect shape dim %s. The correct one should be %s.",                  \
            _safe_paramName_.c_str(), _safe_opName_.c_str(), _safe_incorrectDim_.c_str(), _safe_correctDim_.c_str()); \
        const std::vector<const char*> msgKey = {"param_name", "op_name", "incorrect_dim", "correct_dim"};            \
        const std::vector<const char*> msgvalue = {                                                                   \
            _safe_paramName_.c_str(), _safe_opName_.c_str(), _safe_incorrectDim_.c_str(), _safe_correctDim_.c_str()}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0011", msgKey, msgvalue);                                                        \
    } while (0)

/**
 * EZ0016: Parameters shape size error (multiple parameters, with reason)
 * opName:string - Operator name
 * paramNames:string - Parameter names
 * incorrectSizes:string - Actual incorrect sizes
 * reason:string - Reason for the error
 * errMessage: Parameters [paramNames] of operator [opName] have incorrect shape sizes [incorrectSizes]. Reason:
 * [reason].
 */
#define OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(opName, paramNames, incorrectSizes, reason)                       \
    do {                                                                                                             \
        std::string _safe_opName_(opName);                                                                           \
        std::string _safe_paramNames_(paramNames);                                                                   \
        std::string _safe_incorrectSizes_(incorrectSizes);                                                           \
        std::string _safe_reason_(reason);                                                                           \
        OP_LOGE_WITHOUT_REPORT(                                                                                      \
            _safe_opName_.c_str(), "Parameters %s of operator %s have incorrect shape sizes %s. Reason: %s.",        \
            _safe_paramNames_.c_str(), _safe_opName_.c_str(), _safe_incorrectSizes_.c_str(), _safe_reason_.c_str()); \
        const std::vector<const char*> msgKey = {"param_names", "op_name", "incorrect_sizes", "reason"};             \
        const std::vector<const char*> msgvalue = {                                                                  \
            _safe_paramNames_.c_str(), _safe_opName_.c_str(), _safe_incorrectSizes_.c_str(), _safe_reason_.c_str()}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0016", msgKey, msgvalue);                                                       \
    } while (0)

/**
 * EZ0017: Parameter format error (single parameter, with correct format)
 * opName:string - Operator name
 * paramName:string - Parameter name
 * incorrectFormat:string - Actual format (e.g., "NHWC")
 * correctFormat:string - Expected format (e.g., "NCHW")
 * errMessage: Parameter [paramName] of operator [opName] has incorrect format [incorrectFormat]. The correct one should
 * be [correctFormat].
 */
#define OP_LOGE_FOR_INVALID_FORMAT(opName, paramName, incorrectFormat, correctFormat)                            \
    do {                                                                                                         \
        std::string _safe_opName_(opName);                                                                       \
        std::string _safe_paramName_(paramName);                                                                 \
        std::string _safe_incorrectFormat_(incorrectFormat);                                                     \
        std::string _safe_correctFormat_(correctFormat);                                                         \
        OP_LOGE_WITHOUT_REPORT(                                                                                  \
            _safe_opName_.c_str(),                                                                               \
            "Parameter %s of operator %s has incorrect format %s. The correct one should be %s.",                \
            _safe_paramName_.c_str(), _safe_opName_.c_str(), _safe_incorrectFormat_.c_str(),                     \
            _safe_correctFormat_.c_str());                                                                       \
        const std::vector<const char*> msgKey = {"param_name", "op_name", "incorrect_format", "correct_format"}; \
        const std::vector<const char*> msgvalue = {                                                              \
            _safe_paramName_.c_str(), _safe_opName_.c_str(), _safe_incorrectFormat_.c_str(),                     \
            _safe_correctFormat_.c_str()};                                                                       \
        REPORT_PREDEFINED_ERR_MSG("EZ0017", msgKey, msgvalue);                                                   \
    } while (0)

/**
 * EZ0018: Parameters format error (multiple parameters, with reason)
 * opName:string - Operator name
 * paramNames:string - Parameter names
 * incorrectFormats:string - Actual incorrect formats
 * reason:string - Reason for the error
 * errMessage: Parameters [paramNames] of operator [opName] have incorrect formats [incorrectFormats]. Reason: [reason].
 */
#define OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(opName, paramNames, incorrectFormats, reason)                          \
    do {                                                                                                               \
        std::string _safe_opName_(opName);                                                                             \
        std::string _safe_paramNames_(paramNames);                                                                     \
        std::string _safe_incorrectFormats_(incorrectFormats);                                                         \
        std::string _safe_reason_(reason);                                                                             \
        OP_LOGE_WITHOUT_REPORT(                                                                                        \
            _safe_opName_.c_str(), "Parameters %s of operator %s have incorrect formats %s. Reason: %s.",              \
            _safe_paramNames_.c_str(), _safe_opName_.c_str(), _safe_incorrectFormats_.c_str(), _safe_reason_.c_str()); \
        const std::vector<const char*> msgKey = {"param_names", "op_name", "incorrect_formats", "reason"};             \
        const std::vector<const char*> msgvalue = {                                                                    \
            _safe_paramNames_.c_str(), _safe_opName_.c_str(), _safe_incorrectFormats_.c_str(), _safe_reason_.c_str()}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0018", msgKey, msgvalue);                                                         \
    } while (0)

/**
 * EZ0019: Parameter dtype error (single parameter, with correct dtype)
 * opName:string - Operator name
 * paramName:string - Parameter name
 * incorrectDtype:string - Actual data type (e.g., "INT32")
 * correctDtype:string - Expected data type (e.g., "FLOAT16")
 * errMessage: Parameter [paramName] of operator [opName] has incorrect dtype [incorrectDtype]. The correct one should
 * be [correctDtype].
 */
#define OP_LOGE_FOR_INVALID_DTYPE(opName, paramName, incorrectDtype, correctDtype)                             \
    do {                                                                                                       \
        std::string _safe_opName_(opName);                                                                     \
        std::string _safe_paramName_(paramName);                                                               \
        std::string _safe_incorrectDtype_(incorrectDtype);                                                     \
        std::string _safe_correctDtype_(correctDtype);                                                         \
        OP_LOGE_WITHOUT_REPORT(                                                                                \
            _safe_opName_.c_str(),                                                                             \
            "Parameter %s of operator %s has incorrect dtype %s. The correct one should be %s.",               \
            _safe_paramName_.c_str(), _safe_opName_.c_str(), _safe_incorrectDtype_.c_str(),                    \
            _safe_correctDtype_.c_str());                                                                      \
        const std::vector<const char*> msgKey = {"param_name", "op_name", "incorrect_dtype", "correct_dtype"}; \
        const std::vector<const char*> msgvalue = {                                                            \
            _safe_paramName_.c_str(), _safe_opName_.c_str(), _safe_incorrectDtype_.c_str(),                    \
            _safe_correctDtype_.c_str()};                                                                      \
        REPORT_PREDEFINED_ERR_MSG("EZ0019", msgKey, msgvalue);                                                 \
    } while (0)

/**
 * EZ0020: Parameter dtype error (single parameter, with reason)
 * opName:string - Operator name
 * paramName:string - Parameter name
 * incorrectDtype:string - Actual incorrect data type
 * reason:string - Reason for the error
 * errMessage: Parameter [paramName] of operator [opName] has incorrect dtype [incorrectDtype]. Reason: [reason].
 */
#define OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName, paramName, incorrectDtype, reason)                            \
    do {                                                                                                            \
        std::string _safe_opName_(opName);                                                                          \
        std::string _safe_paramName_(paramName);                                                                    \
        std::string _safe_incorrectDtype_(incorrectDtype);                                                          \
        std::string _safe_reason_(reason);                                                                          \
        OP_LOGE_WITHOUT_REPORT(                                                                                     \
            _safe_opName_.c_str(), "Parameter %s of operator %s has incorrect dtype %s. Reason: %s.",               \
            _safe_paramName_.c_str(), _safe_opName_.c_str(), _safe_incorrectDtype_.c_str(), _safe_reason_.c_str()); \
        const std::vector<const char*> msgKey = {"param_name", "op_name", "incorrect_dtype", "reason"};             \
        const std::vector<const char*> msgvalue = {                                                                 \
            _safe_paramName_.c_str(), _safe_opName_.c_str(), _safe_incorrectDtype_.c_str(), _safe_reason_.c_str()}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0020", msgKey, msgvalue);                                                      \
    } while (0)

/**
 * EZ0021: Parameters dtype error (multiple parameters, with reason)
 * opName:string - Operator name
 * paramNames:string - Parameter names
 * incorrectDtypes:string - Actual incorrect data types
 * reason:string - Reason for the error
 * errMessage: Parameters [paramNames] of operator [opName] have incorrect dtypes [incorrectDtypes]. Reason: [reason].
 */
#define OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(opName, paramNames, incorrectDtypes, reason)                           \
    do {                                                                                                              \
        std::string _safe_opName_(opName);                                                                            \
        std::string _safe_paramNames_(paramNames);                                                                    \
        std::string _safe_incorrectDtypes_(incorrectDtypes);                                                          \
        std::string _safe_reason_(reason);                                                                            \
        OP_LOGE_WITHOUT_REPORT(                                                                                       \
            _safe_opName_.c_str(), "Parameters %s of operator %s have incorrect dtypes %s. Reason: %s.",              \
            _safe_paramNames_.c_str(), _safe_opName_.c_str(), _safe_incorrectDtypes_.c_str(), _safe_reason_.c_str()); \
        const std::vector<const char*> msgKey = {"param_names", "op_name", "incorrect_dtypes", "reason"};             \
        const std::vector<const char*> msgvalue = {                                                                   \
            _safe_paramNames_.c_str(), _safe_opName_.c_str(), _safe_incorrectDtypes_.c_str(), _safe_reason_.c_str()}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0021", msgKey, msgvalue);                                                        \
    } while (0)

/**
 * EZ0024: Parameter value error (single parameter, with correct value)
 * opName:string - Operator name
 * paramName:string - Parameter name
 * incorrectValue:string - Actual incorrect value
 * correctValue:string - Expected correct value
 * errMessage: Parameter [paramName] of operator [opName] has incorrect value [incorrectValue]. The correct one should
 * be [correctValue].
 */
#define OP_LOGE_FOR_INVALID_VALUE(opName, paramName, incorrectValue, correctValue)                             \
    do {                                                                                                       \
        std::string _safe_opName_(opName);                                                                     \
        std::string _safe_paramName_(paramName);                                                               \
        std::string _safe_incorrectValue_(incorrectValue);                                                     \
        std::string _safe_correctValue_(correctValue);                                                         \
        OP_LOGE_WITHOUT_REPORT(                                                                                \
            _safe_opName_.c_str(),                                                                             \
            "Parameter %s of operator %s has incorrect value %s. The correct one should be %s.",               \
            _safe_paramName_.c_str(), _safe_opName_.c_str(), _safe_incorrectValue_.c_str(),                    \
            _safe_correctValue_.c_str());                                                                      \
        const std::vector<const char*> msgKey = {"param_name", "op_name", "incorrect_value", "correct_value"}; \
        const std::vector<const char*> msgvalue = {                                                            \
            _safe_paramName_.c_str(), _safe_opName_.c_str(), _safe_incorrectValue_.c_str(),                    \
            _safe_correctValue_.c_str()};                                                                      \
        REPORT_PREDEFINED_ERR_MSG("EZ0024", msgKey, msgvalue);                                                 \
    } while (0)

/**
 * EZ0026: Parameter value error (single parameter, with reason)
 * opName:string - Operator name
 * paramName:string - Parameter name
 * incorrectValue:string - Actual incorrect value
 * reason:string - Reason for the error
 * errMessage: Parameter [paramName] of operator [opName] has incorrect value [incorrectValue]. Reason: [reason].
 */
#define OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, paramName, incorrectValue, reason)                            \
    do {                                                                                                            \
        std::string _safe_opName_(opName);                                                                          \
        std::string _safe_paramName_(paramName);                                                                    \
        std::string _safe_incorrectValue_(incorrectValue);                                                          \
        std::string _safe_reason_(reason);                                                                          \
        OP_LOGE_WITHOUT_REPORT(                                                                                     \
            _safe_opName_.c_str(), "Parameter %s of operator %s has incorrect value %s. Reason: %s.",               \
            _safe_paramName_.c_str(), _safe_opName_.c_str(), _safe_incorrectValue_.c_str(), _safe_reason_.c_str()); \
        const std::vector<const char*> msgKey = {"param_name", "op_name", "incorrect_value", "reason"};             \
        const std::vector<const char*> msgvalue = {                                                                 \
            _safe_paramName_.c_str(), _safe_opName_.c_str(), _safe_incorrectValue_.c_str(), _safe_reason_.c_str()}; \
        REPORT_PREDEFINED_ERR_MSG("EZ0026", msgKey, msgvalue);                                                      \
    } while (0)

/**
 * EZ0028: Parameter stride error
 * opName:string - Operator name
 * paramName:string - Parameter name
 * incorrectStride:string - Actual stride (e.g., "[1,1,1,1]")
 * correctStride:string - Expected stride (e.g., "[1,1,1,1]")
 * errMessage: Parameter [paramName] of operator [opName] has incorrect stride [incorrectStride],
 *             it should be [correctStride].
 */
#define OP_LOGE_FOR_INVALID_STRIDE(opName, paramName, incorrectStride, correctStride)                            \
    do {                                                                                                         \
        std::string _safe_opName_(opName);                                                                       \
        std::string _safe_paramName_(paramName);                                                                 \
        std::string _safe_incorrectStride_(incorrectStride);                                                     \
        std::string _safe_correctStride_(correctStride);                                                         \
        OP_LOGE_WITHOUT_REPORT(                                                                                  \
            _safe_opName_.c_str(), "Parameter %s of operator %s has incorrect stride %s, it should be %s.",      \
            _safe_paramName_.c_str(), _safe_opName_.c_str(), _safe_incorrectStride_.c_str(),                     \
            _safe_correctStride_.c_str());                                                                       \
        const std::vector<const char*> msgKey = {"param_name", "op_name", "incorrect_stride", "correct_stride"}; \
        const std::vector<const char*> msgvalue = {_safe_paramName_.c_str(), _safe_opName_.c_str(),              \
            _safe_incorrectStride_.c_str(), _safe_correctStride_.c_str()};                                       \
        REPORT_PREDEFINED_ERR_MSG("EZ0028", msgKey, msgvalue);                                                   \
    } while (0)

#endif  // COMMON_INC_ERROR_UTIL_H_