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
 * \file test_hardtanh_grad_error_code_tiling.cpp
 * \brief HardtanhGrad tiling 错误码单元测试
 *
 * 校验 RunTiling 外层 OP_LOGE_WITHOUT_REPORT 去重后，每条失败路径只保留 1 条正式错误码
 * (EZ0019 / EZ0021 / EZ0010)，不再叠加内部兜底码。
 */

#include <cstdint>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "base/err_mgr.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "atvoss/elewise/elewise_tiling.h"

namespace {
using TensorDesc = gert::TilingContextPara::TensorDescription;

// 以下三条错误码格式在单算子 UT 构建中可能未被链接进入，逐字取自
// third_party/opbase/src/op_common/log/log.cpp 的注册表。
constexpr const char kEz0010Message[] = R"json({"error_info_list":[
    {"errClass":"Operator Errors","errTitle":"Invalid_Argument_Tensor_Shape",
     "ErrCode":"EZ0010",
     "ErrMessage":"Parameters %s of %s have incorrect shapes %s. Reason: %s.",
     "Arglist":"param_names, op_name, incorrect_shapes, reason",
     "suggestion":{"Possible Cause":"N/A","Solution":"Check whether the shapes of input/output tensors meet the relationship."}}
]})json";

constexpr const char kEz0019Message[] = R"json({"error_info_list":[
    {"errClass":"Operator Errors","errTitle":"Invalid_Argument_Tensor_Dtype",
     "ErrCode":"EZ0019",
     "ErrMessage":"Parameter %s of %s has incorrect dtype %s. It should be %s.",
     "Arglist":"param_name, op_name, incorrect_dtype, correct_dtype",
     "suggestion":{"Possible Cause":"N/A","Solution":"Check whether the dtype of input/output tensor is correct."}}
]})json";

constexpr const char kEz0021Message[] = R"json({"error_info_list":[
    {"errClass":"Operator Errors","errTitle":"Invalid_Argument_Tensor_Dtype",
     "ErrCode":"EZ0021",
     "ErrMessage":"Parameters %s of %s have incorrect dtypes %s. Reason: %s.",
     "Arglist":"param_names, op_name, incorrect_dtypes, reason",
     "suggestion":{"Possible Cause":"N/A","Solution":"Check whether the dtypes of input/output tensors meet the condition."}}
]})json";

// 独立 work_stream_id 隔离本文件记录，避免共享 Host UT 进程内串扰。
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

private:
    error_message::ErrorManagerContext savedContext_;
};

struct CapturedError {
    size_t count = 0;
    std::string code;
    std::vector<std::string> keys;
    std::vector<std::string> values;
};

CapturedError CaptureError()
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

// ErrorManager 按 args_key 升序保存参数，故按 key 查找而不是按固定下标取值。
std::string ErrorValue(const CapturedError& error, const std::string& key)
{
    for (size_t i = 0; i < error.keys.size(); ++i) {
        if (error.keys[i] == key) {
            return i < error.values.size() ? error.values[i] : std::string();
        }
    }
    return std::string();
}

CapturedError RunTilingErrorCase(const std::vector<TensorDesc>& inputs, const std::vector<TensorDesc>& outputs)
{
    Ops::Base::ElewiseCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 262144;
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"min_val", Ops::NN::AnyValue::CreateFrom<float>(-1.0)},
        {"max_val", Ops::NN::AnyValue::CreateFrom<float>(1.0)},
    };
    gert::TilingContextPara para("HardtanhGrad", inputs, outputs, attrs, &compileInfo);
    ScopedErrorContext errorContext;
    ExecuteTestCase(para, ge::GRAPH_FAILED);
    return CaptureError();
}
} // namespace

class HardtanhGradErrorCodeTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        (void)error_message::RegisterFormatErrorMessage(kEz0010Message, sizeof(kEz0010Message) - 1);
        (void)error_message::RegisterFormatErrorMessage(kEz0019Message, sizeof(kEz0019Message) - 1);
        (void)error_message::RegisterFormatErrorMessage(kEz0021Message, sizeof(kEz0021Message) - 1);
    }
};

TEST_F(HardtanhGradErrorCodeTiling, tiling_input_dtype_invalid_reports_ez0019)
{
    const std::vector<TensorDesc> inputs = {
        {{{2, 3}, {2, 3}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{2, 3}, {2, 3}}, ge::DT_INT32, ge::FORMAT_ND},
    };
    const std::vector<TensorDesc> outputs = {
        {{{2, 3}, {2, 3}}, ge::DT_INT32, ge::FORMAT_ND},
    };

    const CapturedError error = RunTilingErrorCase(inputs, outputs);
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0019");
    EXPECT_EQ(ErrorValue(error, "param_name"), "input result");
}

TEST_F(HardtanhGradErrorCodeTiling, tiling_output_dtype_invalid_reports_ez0019)
{
    const std::vector<TensorDesc> inputs = {
        {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    const std::vector<TensorDesc> outputs = {
        {{{2, 3}, {2, 3}}, ge::DT_INT32, ge::FORMAT_ND},
    };

    const CapturedError error = RunTilingErrorCase(inputs, outputs);
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0019");
    EXPECT_EQ(ErrorValue(error, "param_name"), "output y");
}

TEST_F(HardtanhGradErrorCodeTiling, tiling_dtype_mismatch_reports_ez0021)
{
    const std::vector<TensorDesc> inputs = {
        {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{2, 3}, {2, 3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    const std::vector<TensorDesc> outputs = {
        {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };

    const CapturedError error = RunTilingErrorCase(inputs, outputs);
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0021");
}

TEST_F(HardtanhGradErrorCodeTiling, tiling_shape_mismatch_reports_ez0010)
{
    const std::vector<TensorDesc> inputs = {
        {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    const std::vector<TensorDesc> outputs = {
        {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };

    const CapturedError error = RunTilingErrorCase(inputs, outputs);
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0010");
    EXPECT_EQ(ErrorValue(error, "param_names"), "input result, input grad");
}
