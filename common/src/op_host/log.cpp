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
 * \file log.cpp
 * \brief
 */

#include <string>
#include <vector>
#include "error_util.h"

namespace Ops {
namespace NN {

#ifdef BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG

const static std::string g_msg = R"(
{
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Shape",
      "ErrCode": "EZ0009",
      "ErrMessage": "Parameter %s of operator %s has incorrect shape [%s]. Reason: %s.",
      "Arglist": "param_name, op_name, incorrect_shape, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the shape of input/output tensor is correct."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Shape",
      "ErrCode": "EZ0010",
      "ErrMessage": "Parameters %s of operator %s have incorrect shapes %s. Reason: %s.",
      "Arglist": "param_names, op_name, incorrect_shapes, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the shapes of input/output tensors meet the relationship."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Shape_Dim",
      "ErrCode": "EZ0011",
      "ErrMessage": "Parameter %s of operator %s has incorrect shape dim %s. The correct one should be %s.",
      "Arglist": "param_name, op_name, incorrect_dim, correct_dim",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the shape dimension of input/output tensor is correct."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Shape_Size",
      "ErrCode": "EZ0016",
      "ErrMessage": "Parameters %s of operator %s have incorrect shape sizes %s. Reason: %s.",
      "Arglist": "param_names, op_name, incorrect_sizes, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the shape sizes of input/output tensors meet the relationship."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Format",
      "ErrCode": "EZ0017",
      "ErrMessage": "Parameter %s of operator %s has incorrect format %s. The correct one should be %s.",
      "Arglist": "param_name, op_name, incorrect_format, correct_format",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the format of input/output tensor is correct."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Format",
      "ErrCode": "EZ0018",
      "ErrMessage": "Parameters %s of operator %s have incorrect formats %s. Reason: %s.",
      "Arglist": "param_names, op_name, incorrect_formats, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the formats of input/output tensors meet the condition."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Dtype",
      "ErrCode": "EZ0019",
      "ErrMessage": "Parameter %s of operator %s has incorrect dtype %s. The correct one should be %s.",
      "Arglist": "param_name, op_name, incorrect_dtype, correct_dtype",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the dtype of input/output tensor is correct."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Dtype",
      "ErrCode": "EZ0020",
      "ErrMessage": "Parameter %s of operator %s has incorrect dtype %s. Reason: %s.",
      "Arglist": "param_name, op_name, incorrect_dtype, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the dtype of input/output tensor meets the condition."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Dtype",
      "ErrCode": "EZ0021",
      "ErrMessage": "Parameters %s of operator %s have incorrect dtypes %s. Reason: %s.",
      "Arglist": "param_names, op_name, incorrect_dtypes, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the dtypes of input/output tensors meet the condition."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument",
      "ErrCode": "EZ0024",
      "ErrMessage": "Parameter %s of operator %s has incorrect value %s. The correct one should be %s.",
      "Arglist": "param_name, op_name, incorrect_value, correct_value",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the parameter value is correct."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument",
      "ErrCode": "EZ0026",
      "ErrMessage": "Parameter %s of operator %s has incorrect value %s. Reason: %s.",
      "Arglist": "param_name, op_name, incorrect_value, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the parameter value is correct."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Stride",
      "ErrCode": "EZ0028",
      "ErrMessage": "Parameter %s of operator %s has incorrect stride %s, it should be %s.",
      "Arglist": "param_name, op_name, incorrect_stride, correct_stride",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the stride of input/output tensor is correct."
      }
    }
  ]
}
)";
REG_FORMAT_ERROR_MSG(g_msg.c_str(), g_msg.length());

#endif
} // namespace NN
} // namespace Ops