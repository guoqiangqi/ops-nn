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
 * \file test_renorm_error_code_tiling.cpp
 * \brief Renorm tiling 错误码单元测试 (arch35)
 *
 * 校验 RenormTilingFunc 外层兜底上报改为 OP_LOGE_WITHOUT_REPORT 后，每条负向路径只保留 1 条
 * 正式错误码 (EZ0012 / EZ0015 / EZ0020 / EZ0026)，不再叠加内层 EZ9999 兜底首错。
 */

#include <cstdint>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "base/err_mgr.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

namespace {
using TensorDesc = gert::TilingContextPara::TensorDescription;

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
};

// 取首错并校验条数：count 必须为 1，否则说明存在第二条兜底上报 (如 EZ9999)。
CapturedError CaptureError()
{
    CapturedError captured;
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    captured.count = errors.size();
    if (errors.empty()) {
        return captured;
    }
    const auto& error = errors.front();
    captured.code = error.error_id == nullptr ? "" : error.error_id.get();
    return captured;
}

gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.MutableStorageShape().AppendDim(dims[i]);
        shape.MutableOriginShape().AppendDim(dims[i]);
    }
    return shape;
}

CapturedError RunRenormTilingErrorCase(const std::vector<int64_t>& xDims, ge::DataType dtype, int64_t dim, float p,
                                       float maxnorm)
{
    gert::StorageShape xShape = MakeShape(xDims);
    gert::StorageShape yShape = MakeShape(xDims);
    const std::vector<TensorDesc> inputs = {{xShape, dtype, ge::FORMAT_ND}};
    const std::vector<TensorDesc> outputs = {{yShape, dtype, ge::FORMAT_ND}};
    // 属性按 tiling 的索引访问顺序传入: 0 -> p(float), 1 -> dim(int64), 2 -> maxnorm(float)
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"p", Ops::NN::AnyValue::CreateFrom<float>(p)},
        {"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(dim)},
        {"maxnorm", Ops::NN::AnyValue::CreateFrom<float>(maxnorm)},
    };
    // RenormCompileInfo 为空结构，tiling 不依赖编译期信息。
    static int compileInfo = 0;
    gert::TilingContextPara para("Renorm", inputs, outputs, attrs, &compileInfo);

    ScopedErrorContext errorContext;
    ExecuteTestCase(para, ge::GRAPH_FAILED);
    return CaptureError();
}
} // namespace

class RenormErrorCodeTiling : public testing::Test {};

// 1. x 为 1D，dimNum < 2 -> EZ0012
TEST_F(RenormErrorCodeTiling, tiling_input_shape_dim_less_than_2_reports_ez0012)
{
    const CapturedError error = RunRenormTilingErrorCase({8}, ge::DT_FLOAT, 0, 2.0f, 0.0f);
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0012");
}

// 2. x shape 含 0 元素 -> EZ0015
TEST_F(RenormErrorCodeTiling, tiling_input_shape_size_zero_reports_ez0015)
{
    const CapturedError error = RunRenormTilingErrorCase({2, 0}, ge::DT_FLOAT, 1, 2.0f, 0.0f);
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0015");
}

// 3. dim 越界（属性取值） -> EZ0026
TEST_F(RenormErrorCodeTiling, tiling_attr_dim_out_of_range_reports_ez0026)
{
    const CapturedError error = RunRenormTilingErrorCase({2, 3}, ge::DT_FLOAT, 5, 2.0f, 0.0f);
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0026");
}

// 4. p < 0 -> EZ0026
TEST_F(RenormErrorCodeTiling, tiling_attr_p_negative_reports_ez0026)
{
    const CapturedError error = RunRenormTilingErrorCase({2, 3}, ge::DT_FLOAT, 0, -1.0f, 0.0f);
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0026");
}

// 5. maxnorm < 0 -> EZ0026
TEST_F(RenormErrorCodeTiling, tiling_attr_maxnorm_negative_reports_ez0026)
{
    const CapturedError error = RunRenormTilingErrorCase({2, 3}, ge::DT_FLOAT, 0, 1.0f, -1.0f);
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0026");
}

// 6. x dtype 非 FLOAT16/FLOAT/BF16 -> EZ0020
TEST_F(RenormErrorCodeTiling, tiling_input_dtype_invalid_reports_ez0020)
{
    const CapturedError error = RunRenormTilingErrorCase({2, 3}, ge::DT_INT32, 0, 1.0f, 0.0f);
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0020");
}
