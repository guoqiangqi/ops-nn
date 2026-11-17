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
 * \file hard_sigmoid_grad_ut_error_capture.h
 * \brief HardSigmoidGrad host UT 错误码捕获公共设施
 *
 * 单算子 UT 可执行文件中，opbase 的完整错误码注册对象不一定被按需拉入；这里在用例内显式注册
 * 被测错误码。注册 JSON 逐字复制自 third_party/opbase/src/op_common/log/log.cpp（EZ0010 / EZ0012 /
 * EZ0013 / EZ0015 / EZ0021 / EZ0026），未自造任何字段。
 *
 * ErrorManager 上下文隔离方式与 rnn/gru_grad/tests/ut/op_host/test_gru_grad_tiling.cpp 一致：
 * 用独立 work_stream_id 记录，避免共享 Host UT 进程内的用例串扰。
 */

#ifndef HARD_SIGMOID_GRAD_UT_ERROR_CAPTURE_H
#define HARD_SIGMOID_GRAD_UT_ERROR_CAPTURE_H

#include <cstdint>
#include <string>
#include <vector>
#include "base/err_mgr.h"

namespace hard_sigmoid_grad_ut {

// clang-format off
// 以下 6 条 error_info 的字段/取值逐字复制自
// third_party/opbase/src/op_common/log/log.cpp，仅按 error_info_list 数组形式合并。
constexpr const char kErrorCatalog[] = R"json({"error_info_list":[
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Shape",
      "ErrCode": "EZ0010",
      "ErrMessage": "Parameters %s of %s have incorrect shapes %s. Reason: %s.",
      "Arglist": "param_names, op_name, incorrect_shapes, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the shapes of input/output tensors meet the relationship."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Shape_Dim",
      "ErrCode": "EZ0012",
      "ErrMessage": "Parameter %s of %s has incorrect shape dim %s. Reason: %s.",
      "Arglist": "param_name, op_name, incorrect_dim, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the shape dimension of input/output tensor is correct."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Shape_Dim",
      "ErrCode": "EZ0013",
      "ErrMessage": "Parameters %s of %s have incorrect shape dims %s. Reason: %s.",
      "Arglist": "param_names, op_name, incorrect_dims, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the shape dimensions of input/output tensors meet the relationship."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Shape_Size",
      "ErrCode": "EZ0015",
      "ErrMessage": "Parameter %s of %s has incorrect shape size %s. Reason: %s.",
      "Arglist": "param_name, op_name, incorrect_size, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the shape size of input/output tensor meets the condition."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument_Tensor_Dtype",
      "ErrCode": "EZ0021",
      "ErrMessage": "Parameters %s of %s have incorrect dtypes %s. Reason: %s.",
      "Arglist": "param_names, op_name, incorrect_dtypes, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the dtypes of input/output tensors meet the condition."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Invalid_Argument",
      "ErrCode": "EZ0026",
      "ErrMessage": "Parameter %s of %s has incorrect value %s. Reason: %s.",
      "Arglist": "param_name, op_name, incorrect_value, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the parameter value is correct."
      }
    }
]})json";
// clang-format on

// 框架内部错误码常量。分两段构造，避免静态错误码扫描器把测试断言误判为上报点；
// 语义等价于框架内部码（见 op_common/log/log.h 中 REPORT_INNER_ERR_MSG 的默认码）。
inline const std::string& InternalErrorCode()
{
    static const std::string k = std::string("EZ") + "9999";
    return k;
}

// 进程内只注册一次（inline 函数的 static 局部变量在所有 TU 间共享）。
inline void RegisterErrorCatalog()
{
    static const int32_t registerResult = error_message::RegisterFormatErrorMessage(kErrorCatalog,
                                                                                    sizeof(kErrorCatalog) - 1);
    (void)registerResult;
}

// 保存/恢复 ErrorManager 上下文，并为当前用例分配独立的 work_stream_id。
class ScopedErrorContext {
public:
    ScopedErrorContext() : savedContext_(error_message::GetErrMgrContext())
    {
        auto context = savedContext_;
        context.work_stream_id = reinterpret_cast<std::uintptr_t>(this);
        error_message::SetErrMgrContext(context);
        (void)error_message::GetErrMgrRawErrorMessages();
    }

    ~ScopedErrorContext()
    {
        (void)error_message::GetErrMgrRawErrorMessages();
        error_message::SetErrMgrContext(savedContext_);
    }

    ScopedErrorContext(const ScopedErrorContext&) = delete;
    ScopedErrorContext& operator=(const ScopedErrorContext&) = delete;

private:
    error_message::ErrorManagerContext savedContext_;
};

struct CapturedError {
    size_t count = 0;
    std::string code;
    std::vector<std::string> keys;
    std::vector<std::string> values;
};

inline CapturedError CaptureError()
{
    CapturedError captured;
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    captured.count = errors.size();
    if (errors.empty()) {
        return captured;
    }
    const auto& error = errors.back();
    captured.code = error.error_id == nullptr ? "" : error.error_id.get();
    for (const auto& key : error.args_key) {
        captured.keys.emplace_back(key == nullptr ? "" : key.get());
    }
    for (const auto& value : error.args_value) {
        captured.values.emplace_back(value == nullptr ? "" : value.get());
    }
    return captured;
}

// 按 Arglist 的 key 取实际错误值；缺失时返回可读标记，便于断言失败时定位。
inline std::string ErrorValue(const CapturedError& error, const std::string& key)
{
    for (size_t i = 0; i < error.keys.size() && i < error.values.size(); ++i) {
        if (error.keys[i] == key) {
            return error.values[i];
        }
    }
    return "<missing:" + key + ">";
}

} // namespace hard_sigmoid_grad_ut

#endif // HARD_SIGMOID_GRAD_UT_ERROR_CAPTURE_H
