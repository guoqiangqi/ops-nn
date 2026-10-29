/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_param_error_ez1001.h
 * \brief Remap OP_LOGE_FOR_INVALID_* (EZ0008+) to EZ1001 for CANN 9.3 ErrorManager registry.
 *
 * CANN 9.3 error_code.json registers EZ0001-EZ0007 and EZ1001, but not EZ0008+.
 * REPORT_PREDEFINED_ERR_MSG("EZ00xx") for unregistered codes yields empty / E69999 reports
 * and breaks negative error-code UTs. Include this header after log/log.h.
 */
#ifndef COMMON_INC_CONV_PARAM_ERROR_EZ1001_H_
#define COMMON_INC_CONV_PARAM_ERROR_EZ1001_H_

#include <string>
#include <vector>

#ifndef REPORT_PREDEFINED_ERR_MSG
#include "base/err_msg.h"
#endif

#define OPS_NN_REPORT_EZ1001_MSG(msgExpr)                                                   \
    do {                                                                                    \
        const std::string _ops_nn_ez1001_msg_ = (msgExpr);                                  \
        const std::vector<const char*> _ops_nn_ez1001_keys = {"message"};                   \
        const std::vector<const char*> _ops_nn_ez1001_vals = {_ops_nn_ez1001_msg_.c_str()}; \
        REPORT_PREDEFINED_ERR_MSG("EZ1001", _ops_nn_ez1001_keys, _ops_nn_ez1001_vals);      \
    } while (0)

#define OPS_NN_LOGE_AND_EZ1001(entityName, msgExpr)                \
    do {                                                           \
        const std::string _ops_nn_entity_(entityName);             \
        const std::string _ops_nn_msg_ = (msgExpr);                \
        OP_LOGE_WITHOUT_REPORT(_ops_nn_entity_.c_str(), "%s",      \
                               _ops_nn_msg_.c_str());              \
        OPS_NN_REPORT_EZ1001_MSG(_ops_nn_msg_);                    \
    } while (0)

#undef OP_LOGE_FOR_INVALID_SHAPE
#define OP_LOGE_FOR_INVALID_SHAPE(entityName, paramName, incorrectShape, correctShape)                            \
    OPS_NN_LOGE_AND_EZ1001(                                                                                        \
        entityName,                                                                                                \
        std::string("Parameter ") + (paramName) + " of " + (entityName) + " has incorrect shape " +               \
            (incorrectShape) + ". It should be " + (correctShape) + ".")

#undef OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON
#define OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(entityName, paramName, incorrectShape, reason)                       \
    OPS_NN_LOGE_AND_EZ1001(                                                                                        \
        entityName,                                                                                                \
        std::string("Parameter ") + (paramName) + " of " + (entityName) + " has incorrect shape " +               \
            (incorrectShape) + ". Reason: " + (reason) + ".")

#undef OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON
#define OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(entityName, paramNames, incorrectShapes, reason)                     \
    OPS_NN_LOGE_AND_EZ1001(                                                                                        \
        entityName,                                                                                                \
        std::string("Parameters ") + (paramNames) + " of " + (entityName) + " have incorrect shapes " +           \
            (incorrectShapes) + ". Reason: " + (reason) + ".")

#undef OP_LOGE_FOR_INVALID_SHAPEDIM
#define OP_LOGE_FOR_INVALID_SHAPEDIM(entityName, paramName, incorrectDim, correctDim)                               \
    OPS_NN_LOGE_AND_EZ1001(                                                                                        \
        entityName,                                                                                                \
        std::string("Parameter ") + (paramName) + " of " + (entityName) + " has incorrect dim " + (incorrectDim) + \
            ". It should be " + (correctDim) + ".")

#undef OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON
#define OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(entityName, paramName, incorrectDim, reason)                       \
    OPS_NN_LOGE_AND_EZ1001(                                                                                        \
        entityName,                                                                                                \
        std::string("Parameter ") + (paramName) + " of " + (entityName) + " has incorrect dim " + (incorrectDim) + \
            ". Reason: " + (reason) + ".")

#undef OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON
#define OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(entityName, paramName, incorrectSize, reason)                     \
    OPS_NN_LOGE_AND_EZ1001(                                                                                        \
        entityName,                                                                                                \
        std::string("Parameter ") + (paramName) + " of " + (entityName) + " has incorrect size " +                \
            (incorrectSize) + ". Reason: " + (reason) + ".")

#undef OP_LOGE_FOR_INVALID_FORMAT
#define OP_LOGE_FOR_INVALID_FORMAT(entityName, paramName, incorrectFormat, correctFormat)                           \
    OPS_NN_LOGE_AND_EZ1001(                                                                                        \
        entityName,                                                                                                \
        std::string("Parameter ") + (paramName) + " of " + (entityName) + " has incorrect format " +              \
            (incorrectFormat) + ". It should be " + (correctFormat) + ".")

#undef OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON
#define OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(entityName, paramNames, incorrectFormats, reason)                    \
    OPS_NN_LOGE_AND_EZ1001(                                                                                        \
        entityName,                                                                                                \
        std::string("Parameters ") + (paramNames) + " of " + (entityName) + " have incorrect formats " +          \
            (incorrectFormats) + ". Reason: " + (reason) + ".")

#undef OP_LOGE_FOR_INVALID_DTYPE
#define OP_LOGE_FOR_INVALID_DTYPE(entityName, paramName, incorrectDtype, correctDtype)                              \
    OPS_NN_LOGE_AND_EZ1001(                                                                                        \
        entityName,                                                                                                \
        std::string("Parameter ") + (paramName) + " of " + (entityName) + " has incorrect dtype " +               \
            (incorrectDtype) + ". It should be " + (correctDtype) + ".")

#undef OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON
#define OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(entityName, paramName, incorrectDtype, reason)                         \
    OPS_NN_LOGE_AND_EZ1001(                                                                                        \
        entityName,                                                                                                \
        std::string("Parameter ") + (paramName) + " of " + (entityName) + " has incorrect dtype " +               \
            (incorrectDtype) + ". Reason: " + (reason) + ".")

#undef OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON
#define OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(entityName, paramNames, incorrectDtypes, reason)                       \
    OPS_NN_LOGE_AND_EZ1001(                                                                                        \
        entityName,                                                                                                \
        std::string("Parameters ") + (paramNames) + " of " + (entityName) + " have incorrect dtypes " +           \
            (incorrectDtypes) + ". Reason: " + (reason) + ".")

#undef OP_LOGE_FOR_INVALID_VALUE
#define OP_LOGE_FOR_INVALID_VALUE(entityName, paramName, incorrectValue, correctValue)                              \
    OPS_NN_LOGE_AND_EZ1001(                                                                                        \
        entityName,                                                                                                \
        std::string("Parameter ") + (paramName) + " of " + (entityName) + " has incorrect value " +               \
            (incorrectValue) + ". It should be " + (correctValue) + ".")

#undef OP_LOGE_FOR_INVALID_LISTSIZE
#define OP_LOGE_FOR_INVALID_LISTSIZE(entityName, paramName, incorrectSize, correctSize)                             \
    OPS_NN_LOGE_AND_EZ1001(                                                                                        \
        entityName,                                                                                                \
        std::string("Parameter ") + (paramName) + " of " + (entityName) + " has incorrect element nums " +        \
            (incorrectSize) + ". It should be " + (correctSize) + ".")

#undef OP_LOGE_FOR_INVALID_VALUE_WITH_REASON
#define OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(entityName, paramName, incorrectValue, reason)                         \
    OPS_NN_LOGE_AND_EZ1001(                                                                                        \
        entityName,                                                                                                \
        std::string("Parameter ") + (paramName) + " of " + (entityName) + " has incorrect value " +               \
            (incorrectValue) + ". Reason: " + (reason) + ".")

#undef OP_LOGE_FOR_INVALID_VALUES_WITH_REASON
#define OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(entityName, paramNames, incorrectValues, reason)                       \
    OPS_NN_LOGE_AND_EZ1001(                                                                                        \
        entityName,                                                                                                \
        std::string("Parameters ") + (paramNames) + " of " + (entityName) + " have incorrect values " +           \
            (incorrectValues) + ". Reason: " + (reason) + ".")

#undef OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON
#define OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(entityName, paramName, reason)                                      \
    OPS_NN_LOGE_AND_EZ1001(entityName,                                                                              \
                           std::string("Parameter ") + (paramName) + " of " + (entityName) +                       \
                               " is invalid. Reason: " + (reason) + ".")

#endif // COMMON_INC_CONV_PARAM_ERROR_EZ1001_H_
