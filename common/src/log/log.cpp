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
 * \file log.cpp
 * \brief
 */

#include <string>
#include <vector>
#include "op_common/log/log.h"
#include <graph/utils/type_utils.h>

namespace Ops {
namespace NN {
std::string ToString(ge::DataType type)
{
    return ge::TypeUtils::DataTypeToSerialString(type);
}

/*
 * @brief: get format string from enum
 * @param [in] format: enum format
 * @return string: format string
 */
std::string ToString(ge::Format format)
{
    return ge::TypeUtils::FormatToSerialString(format);
}

static std::vector<int64_t> ToVector(const gert::Shape& shape)
{
    size_t shapeSize = shape.GetDimNum();
    std::vector<int64_t> shapeVec(shapeSize, 0);

    for (size_t i = 0; i < shapeSize; i++) {
        shapeVec[i] = shape.GetDim(i);
    }
    return shapeVec;
}

template <typename T>
static std::string ToString(const std::vector<T>& v)
{
    std::ostringstream oss;
    oss << "[";
    if (v.size() > 0) {
        for (size_t i = 0; i < v.size() - 1; ++i) {
            oss << v[i] << ", ";
        }
        oss << v[v.size() - 1];
    }
    oss << "]";
    return oss.str();
}

std::string ToString(const std::vector<const gert::Shape*>& v)
{
    std::ostringstream oss;
    oss << "[";
    if (v.size() > 0) {
        for (size_t i = 0; i < v.size() - 1; ++i) {
            oss << ToString(ToVector(*v[i])) << ", ";
        }
        oss << ToString(ToVector(*v[v.size() - 1]));
    }
    oss << "]";
    return oss.str();
}

std::string ToString(const gert::Shape& shape)
{
    return ToString(ToVector(shape));
}

#ifdef BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG

const static std::string g_msg = R"(
{
  "error_info_list": [
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Shape",
      "ErrCode": "EZ0008",
      "ErrMessage": "OP %s's parameter %s has incorrect shape [%s], it should be [%s].",
      "Arglist": "op_name, param_name, incorrect_shape, correct_shape",
      "suggestion": {
        "Possible Cause": "Parameter tensor shape does not match expected shape.",
        "Solution": "Check whether the shape of input/output tensor is correct."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Shape",
      "ErrCode": "EZ0009",
      "ErrMessage": "OP %s's parameter %s has incorrect shape [%s]. Reason: %s.",
      "Arglist": "op_name, param_name, incorrect_shape, reason",
      "suggestion": {
        "Possible Cause": "Parameter tensor shape validation failed.",
        "Solution": "Check whether the shape of input/output tensor is correct."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Shape",
      "ErrCode": "EZ0010",
      "ErrMessage": "OP %s's parameters %s have incorrect shapes %s. Reason: %s.",
      "Arglist": "op_name, param_names, incorrect_shapes, reason",
      "suggestion": {
        "Possible Cause": "Multiple parameter tensors have shape validation failures.",
        "Solution": "Check whether the shapes of input/output tensors meet the requirements."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Format",
      "ErrCode": "EZ0017",
      "ErrMessage": "OP %s's parameters %s have incorrect formats %s. Reason: %s.",
      "Arglist": "op_name, param_names, incorrect_formats, reason",
      "suggestion": {
        "Possible Cause": "Multiple parameter tensors have format validation failures.",
        "Solution": "Check whether the formats of input/output tensors meet the conditions."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Dtype",
      "ErrCode": "EZ0019",
      "ErrMessage": "OP %s's parameter %s has incorrect dtype %s. Reason: %s.",
      "Arglist": "op_name, param_name, incorrect_dtype, reason",
      "suggestion": {
        "Possible Cause": "Parameter tensor data type validation failed.",
        "Solution": "Check whether the dtype of input/output tensor meets the conditions."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Dtype",
      "ErrCode": "EZ0020",
      "ErrMessage": "OP %s's parameters %s have incorrect dtypes %s. Reason: %s.",
      "Arglist": "op_name, param_names, incorrect_dtypes, reason",
      "suggestion": {
        "Possible Cause": "Multiple parameter tensors have data type validation failures.",
        "Solution": "Check whether the dtypes of input/output tensors meet the conditions."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument",
      "ErrCode": "EZ0023",
      "ErrMessage": "OP %s's parameter %s has incorrect value %s. Reason: %s.",
      "Arglist": "op_name, param_name, incorrect_value, reason",
      "suggestion": {
        "Possible Cause": "Parameter value validation failed.",
        "Solution": "Check whether the parameter value is correct."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument",
      "ErrCode": "EZ0025",
      "ErrMessage": "Parameter %s of OP %s has incorrect value %s, it should be %s.",
      "Arglist": "param_name, op_name, incorrect_value, expect",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the parameter value is correct."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Stride",
      "ErrCode": "EZ0028",
      "ErrMessage": "Parameter %s of OP %s has incorrect stride %s, it should be %s.",
      "Arglist": "param_name, op_name, incorrect_stride, expect",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the stride of input/output tensor is correct."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "File_Operation_Error_Invalid_Path",
      "ErrCode": "EZ0029",
      "ErrMessage": "Input path %s is invalid. Reason: %s.",
      "Arglist": "file_path, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Try again with a valid path."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "File_Operation_Error_Open",
      "ErrCode": "EZ0030",
      "ErrMessage": "Failed to open file %s. Reason: %s.",
      "Arglist": "file_path, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "1. Configure the file path correctly. \n2. Configure the file permissions correctly. \n3. Reinstall the package."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "File_Operation_Error_Parse",
      "ErrCode": "EZ0031",
      "ErrMessage": "Failed to parse file %s. Reason: %s.",
      "Arglist": "file_name, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Modify the configuration file by referring to the specifications in the user guide."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Config_Error",
      "ErrCode": "EZ0032",
      "ErrMessage": "Value %s of configuration item %s in configuration file %s is invalid, it should be %s.",
      "Arglist": "value, item, config_file, expect",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Modify the configuration file by referring to the specifications in the user guide."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Config_Error",
      "ErrCode": "EZ0033",
      "ErrMessage": "Value %s of configuration item %s in configuration file %s is invalid. Reason: %s.",
      "Arglist": "value, item, config_file, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Modify the configuration file by referring to the specifications in the user guide."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Config_Error",
      "ErrCode": "EZ0034",
      "ErrMessage": "Values %s of configuration items %s in configuration file %s are invalid. Reason: %s.",
      "Arglist": "values, items, config_file, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Modify the configuration file by referring to the specifications in the user guide."
      }
    },
  ]
}
)";
REG_FORMAT_ERROR_MSG(g_msg.c_str(), g_msg.length());

#endif
} // namespace Base
} // namespace Ops