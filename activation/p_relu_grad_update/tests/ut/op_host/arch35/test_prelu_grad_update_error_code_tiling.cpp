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
 * \file test_prelu_grad_update_error_code_tiling.cpp
 * \brief PReluGradUpdate host 侧 tiling 错误码单元测试（arch35 / Ascend950）
 *
 * 被测：op_host/arch35/prelu_grad_update_tiling_arch35.cpp 的错误上报：
 *   C37 CalcInputDtype  features dtype 非法        -> EZ0020（param_name="features"）
 *   C39 CalcInputDtype  weights  dtype 非法        -> EZ0020（param_name="weights"）
 *   C41 CalcInputDtype  grads    dtype 非法        -> EZ0020（param_name="grads"）
 *   C42 CalcInputDtype  三输入 dtype 不一致        -> EZ0021（param_names="grads,weights,features"）
 *   C46 CheckAndInferShape weights shape size 非法 -> EZ0015（param_name="weights"）
 *   C48/C50 CalcOutputDtype dx/da dtype 与 features 不一致 -> EZ0021（产线不可达，见下）
 *   C55 DoOpTiling else 分支 input dtype          -> EZ0020（产线不可达，见下）
 *
 * 不覆盖原因（分支不可达，与 03_pre_review_table.md 结论一致）：
 *   C48/C50：DoOpTiling 在 CalcOutputDtype 之前先执行 CalcInputDtype，且 dx/update 的 dtype 由
 *            InferDataType4PReluGradUpdate 强制与 grads 一致、而 C42 已要求 grads/features dtype 相同
 *            （feature 侧 C37 也已限定 fp16/bf16/fp32），故进入 CalcOutputDtype 时 dx/da dtype 必然
 *            等于 features dtype，C48/C50 在正常图构建路径下不可达（仅伪造 dtype 描述符才可触发）。
 *   C55    ：同一函数内前置的 C37 已对 features dtype 做过同一集合校验，else 分支的 inputDtype
 *            与 inputFeturesDtype 来自同一 desc，C37 通过即说明 C55 不会命中。
 *
 * 断言口径：返回 GRAPH_FAILED；error.count==1（首错唯一）；错误码精确等于目标码；
 * 参数名、算子名、错误值字段与 reason 关键片段按实现断言。
 */

#include <cstdint>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "base/err_mgr.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "atvoss/broadcast/broadcast_tiling.h"

namespace {
// ErrorManager 上下文隔离方式与 activation/hard_sigmoid_grad 的错误码 UT 一致：
// 用独立 work_stream_id 记录，避免共享 Host UT 进程内的用例串扰。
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

// 按 Arglist 的 key 取实际错误值；缺失时返回可读标记，便于断言失败时定位。
std::string ErrorValue(const CapturedError& error, const std::string& key)
{
    for (size_t i = 0; i < error.keys.size() && i < error.values.size(); ++i) {
        if (error.keys[i] == key) {
            return error.values[i];
        }
    }
    return "<missing:" + key + ">";
}

constexpr const char* kOpName = "PReluGradUpdate";

// 与 op_host/arch35/prelu_grad_update_tiling_arch35.cpp 中 TilingParse 注册的类型保持一致。
Ops::Base::BroadcastCompileInfo g_compileInfo{};

using TensorDesc = gert::TilingContextPara::TensorDescription;

// gert::StorageShape 只能逐维 Append
gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape{};
    for (const int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

struct CaseData {
    std::vector<int64_t> gradsDims = {2, 4, 8, 8};
    std::vector<int64_t> featuresDims = {2, 4, 8, 8};
    std::vector<int64_t> weightsDims = {4};
    ge::DataType gradsDtype = ge::DT_FLOAT;
    ge::DataType featuresDtype = ge::DT_FLOAT;
    ge::DataType weightsDtype = ge::DT_FLOAT;
    ge::DataType dxDtype = ge::DT_FLOAT;
    ge::DataType updateDtype = ge::DT_FLOAT;
};

// grads(0) / features(1) / weights(2) -> dx(0) / update(1)
gert::TilingContextPara MakePara(const CaseData& data)
{
    const auto gradsShape = MakeShape(data.gradsDims);
    const auto featuresShape = MakeShape(data.featuresDims);
    const auto weightsShape = MakeShape(data.weightsDims);
    // 失败用例均在 dtype/shape 校验阶段返回，输出 shape 不参与判定；按 broadcast 结果填写。
    const auto outShape = MakeShape(data.featuresDims);

    std::vector<TensorDesc> inputs = {
        {gradsShape, data.gradsDtype, ge::FORMAT_ND},
        {featuresShape, data.featuresDtype, ge::FORMAT_ND},
        {weightsShape, data.weightsDtype, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        {outShape, data.dxDtype, ge::FORMAT_ND},
        {outShape, data.updateDtype, ge::FORMAT_ND},
    };
    // 本算子无 attr；空 attr 列表 + BroadcastCompileInfo，与注册的 tiling 签名一致。
    const std::vector<gert::TilingContextPara::OpAttr> attrs = {};
    return gert::TilingContextPara(kOpName, inputs, outputs, attrs, &g_compileInfo);
}

// 失败用例公共断言：返回码由 ExecuteTestCase 断言为 GRAPH_FAILED，这里校验错误码与首错唯一性。
void ExpectSingleFormalError(const CapturedError& error, const std::string& expectedCode)
{
    EXPECT_EQ(error.count, 1U) << "expected exactly one first error, actual code=" << error.code;
    EXPECT_EQ(error.code, expectedCode);
    // 四个语义宏 Arglist 均为 4 项：参数名 / 算子名 / 错误值 / 原因
    EXPECT_EQ(error.keys.size(), 4U);
    EXPECT_EQ(error.values.size(), 4U);
}

} // namespace

class PReluGradUpdateErrorCodeTiling : public testing::Test {};

// C37 features dtype 非法 -> EZ0020
TEST_F(PReluGradUpdateErrorCodeTiling, tiling_features_dtype_invalid_reports_ez0020)
{
    CaseData data;
    data.featuresDtype = ge::DT_INT32;
    data.gradsDtype = ge::DT_FLOAT;
    data.weightsDtype = ge::DT_FLOAT;

    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(data), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0020");
    EXPECT_EQ(ErrorValue(error, "param_name"), "features");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    // ge::TypeUtils::DataTypeToSerialString 输出枚举名 "DT_INT32"。
    EXPECT_EQ(ErrorValue(error, "incorrect_dtype"), "DT_INT32");
    EXPECT_EQ(ErrorValue(error, "reason"), "only support float16, bfloat16 and float32");
}

// C39 weights dtype 非法 -> EZ0020
TEST_F(PReluGradUpdateErrorCodeTiling, tiling_weights_dtype_invalid_reports_ez0020)
{
    CaseData data;
    data.featuresDtype = ge::DT_FLOAT;
    data.gradsDtype = ge::DT_FLOAT;
    data.weightsDtype = ge::DT_INT32;

    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(data), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0020");
    EXPECT_EQ(ErrorValue(error, "param_name"), "weights");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    EXPECT_EQ(ErrorValue(error, "incorrect_dtype"), "DT_INT32");
    EXPECT_EQ(ErrorValue(error, "reason"), "only support float16, bfloat16 and float32");
}

// C41 grads dtype 非法 -> EZ0020
TEST_F(PReluGradUpdateErrorCodeTiling, tiling_grads_dtype_invalid_reports_ez0020)
{
    CaseData data;
    data.featuresDtype = ge::DT_FLOAT;
    data.gradsDtype = ge::DT_INT8;
    data.weightsDtype = ge::DT_FLOAT;

    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(data), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0020");
    EXPECT_EQ(ErrorValue(error, "param_name"), "grads");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    EXPECT_EQ(ErrorValue(error, "incorrect_dtype"), "DT_INT8");
    EXPECT_EQ(ErrorValue(error, "reason"), "only support float16, bfloat16 and float32");
}

// C42 三输入 dtype 不一致 -> EZ0021
TEST_F(PReluGradUpdateErrorCodeTiling, tiling_input_dtypes_mismatch_reports_ez0021)
{
    CaseData data;
    data.featuresDtype = ge::DT_FLOAT;
    data.gradsDtype = ge::DT_FLOAT;
    data.weightsDtype = ge::DT_FLOAT16;

    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(data), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0021");
    EXPECT_EQ(ErrorValue(error, "param_names"), "grads,weights,features");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    // 实现按 grads,weights,features 顺序以 "," 拼接 DataTypeToSerialString。
    EXPECT_EQ(ErrorValue(error, "incorrect_dtypes"), "DT_FLOAT,DT_FLOAT16,DT_FLOAT");
    EXPECT_EQ(ErrorValue(error, "reason"), "the dtypes of grads, weights and features must be the same");
}

// C46 weights shape size 非法（weightSize != 1 且 != features dim1）-> EZ0015
TEST_F(PReluGradUpdateErrorCodeTiling, tiling_weights_shape_size_invalid_reports_ez0015)
{
    CaseData data;
    // features dim1 = 4，weights 元素个数为 3，既非 1 也非 4。
    data.featuresDims = {2, 4, 8, 8};
    data.gradsDims = {2, 4, 8, 8};
    data.weightsDims = {3};

    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(data), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0015");
    EXPECT_EQ(ErrorValue(error, "param_name"), "weights");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    EXPECT_EQ(ErrorValue(error, "incorrect_size"), "3");
    EXPECT_EQ(ErrorValue(error, "reason"), "weight shape size must be 1 or features dim1 size");
}
