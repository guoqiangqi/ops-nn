/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <map>
#include <string>
#include "common_includes.h"
#include "single_op_ut/ut_meta.h"
#include "single_op_ut/op_executor.h"

namespace tests {
namespace op {

class TestApplyAdamTiling : public OpExecutor
{
public:
    TestApplyAdamTiling() : OpExecutor("ApplyAdam") {}
    ~TestApplyAdamTiling() override = default;

protected:
    std::vector<ge::DataType> SupportDataTypeImpl() const override
    {
        return {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16};
    }

    std::vector<std::vector<int64_t>> SupportInputOutputShapeImpl() const override  
    {
        return {{20}, {100}, {1000}};
    }

    void SetMetaOpNameAndNumImpl(std::string& opName, size_t& numInput) const override
    {
        opName = "ApplyAdam";
        numInput = 10; // var, m, v, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad
    }
};

std::shared_ptr<TestApplyAdamTiling> g_testApplyAdamTiling = std::make_shared<TestApplyAdamTiling>();

INSTANTIATE_TEST_CASE_P(TestApplyAdamTiling, OpExecutor, 
                        ::testing::Values(g_testApplyAdamTiling.get()));

}  // namespace op
}  // namespace tests