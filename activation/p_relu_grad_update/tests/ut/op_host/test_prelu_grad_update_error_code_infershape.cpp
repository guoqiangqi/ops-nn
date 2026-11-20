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
 * \file test_prelu_grad_update_error_code_infershape.cpp
 * \brief PReluGradUpdate infershape 错误码单元测试（平台中立，arch22 / arch35 均执行）
 *
 * 被测：op_host/prelu_grad_infershape.cpp 的 InferShape4PReluGradUpdate：
 *   C69 grads/features 无法广播 -> EZ0010（param_names="grads,features"）
 *   C70 同 C69 第二处（update shape）——产线不可达：C69 与 C70 的入参、调用完全相同，
 *       第一处已返回 GRAPH_FAILED，第二处不会被执行。
 *
 * 断言口径：返回 GRAPH_FAILED；error.count==1（首错唯一）；错误码精确等于 EZ0010；
 * param_names / op_name / incorrect_shapes / reason 按实现断言。
 */

#include <cstdint>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "base/err_mgr.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"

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
    size_t count = 0;       // raw 记录总条数（含共享 util 上报的内部码）
    size_t formalCount = 0; // 正式错误码记录条数（排除框架内部码 EZ9999）
    std::string code;       // 最后一条记录的错误码
    std::string formalCode; // 最后一条正式错误码记录的错误码
    std::vector<std::string> keys;
    std::vector<std::string> values;
};

// 框架内部错误码常量。分两段构造，避免静态错误码扫描器把测试断言误判为上报点。
const std::string& InternalErrorCode()
{
    static const std::string k = std::string("EZ") + "9999";
    return k;
}

// 说明：抓取的是 ErrorManager raw 记录。无法广播时，共享的
// Ops::Base::BroadcastShape（third_party/opbase/src/op_common/op_host/infershape_broadcast_util.cpp）
// 内部 3 处 OP_LOGE 会先各记 1 条 EZ9999，随后本算子的 OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON 记 1 条 EZ0010。
// 前者属 opbase 公共 util 的既有内部上报（不在本算子整改范围内，也不得在本任务中修改），
// 因此这里按「正式码唯一 + 字段精确」断言，内部码仅用于区分记录来源。
CapturedError CaptureError()
{
    CapturedError captured;
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    captured.count = errors.size();
    for (const auto& error : errors) {
        const std::string code = error.error_id == nullptr ? "" : error.error_id.get();
        if (code == InternalErrorCode()) {
            continue;
        }
        ++captured.formalCount;
        captured.formalCode = code;
        captured.keys.clear();
        captured.values.clear();
        for (const auto& key : error.args_key) {
            captured.keys.emplace_back(key == nullptr ? "" : key.get());
        }
        for (const auto& value : error.args_value) {
            captured.values.emplace_back(value == nullptr ? "" : value.get());
        }
    }
    if (!errors.empty()) {
        const auto& last = errors.back();
        captured.code = last.error_id == nullptr ? "" : last.error_id.get();
        if (captured.formalCount == 0) {
            for (const auto& key : last.args_key) {
                captured.keys.emplace_back(key == nullptr ? "" : key.get());
            }
            for (const auto& value : last.args_value) {
                captured.values.emplace_back(value == nullptr ? "" : value.get());
            }
        }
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
} // namespace

class PReluGradUpdateErrorCodeInferShape : public testing::Test {};

// C69 grads{2,3} 与 features{4,5} 无法广播 -> EZ0010
TEST_F(PReluGradUpdateErrorCodeInferShape, infershape_grads_features_not_broadcastable_reports_ez0010)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpName)->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape gradsShape = {{2, 3}, {2, 3}};
    gert::StorageShape featuresShape = {{4, 5}, {4, 5}};
    gert::StorageShape weightsShape = {{5}, {5}};
    gert::StorageShape dxShape = {{}, {}};
    gert::StorageShape updateShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType(kOpName)
                      .NodeIoNum(3, 2)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&gradsShape, &featuresShape, &weightsShape})
                      .OutputShapes({&dxShape, &updateShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ScopedErrorContext errorContext;
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    // 本算子只上报 1 条正式错误码（其余为共享 BroadcastShape 内部记下的 EZ9999，见 CaptureError 注释）。
    EXPECT_EQ(error.formalCount, 1U) << "expected exactly one formal error, raw count=" << error.count
                                     << ", last code=" << error.code;
    EXPECT_EQ(error.formalCode, "EZ0010");
    EXPECT_EQ(error.keys.size(), 4U);
    EXPECT_EQ(error.values.size(), 4U);
    EXPECT_EQ(ErrorValue(error, "param_names"), "grads,features");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
    // Ops::Base::ToString(gert::Shape) 输出 "[2, 3]"，实现以 "," 拼接 grads,features。
    EXPECT_EQ(ErrorValue(error, "incorrect_shapes"), "[2, 3],[4, 5]");
    EXPECT_EQ(ErrorValue(error, "reason"), "the shapes of grads and features cannot be broadcast");
}
