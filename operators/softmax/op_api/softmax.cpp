/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Source Software License Version 1.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.ascend.com/license
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "softmax.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(Softmax);

static const std::initializer_list<op::DataType> DTYPE_SUPPORT = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16
};

static bool IsAiCoreSupport(const aclTensor* x)
{
    return CheckType(x->GetDataType(), DTYPE_SUPPORT);
}

static bool SoftmaxInferShape(const op::Shape& xShape, op::Shape& outShape)
{
    // Softmax does not change the input shape
    outShape = xShape;
    return true;
}

static const aclTensor* SoftmaxAiCore(const aclTensor* x, int64_t dim,
                                       const aclTensor* out, aclOpExecutor* executor)
{
    L0_DFX(SoftmaxAiCore, x, out);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(Softmax, OP_INPUT(x), OP_OUTPUT(out), 
                                            OP_ATTR("dim", dim));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "SoftmaxAiCore failed."), return nullptr);
    return out;
}

const aclTensor* Softmax(const aclTensor* x, int64_t dim, aclOpExecutor* executor)
{
    Shape outShape;
    const aclTensor* out = nullptr;

    if (!SoftmaxInferShape(x->GetViewShape(), outShape)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Infer shape failed.");
        return nullptr;
    }

    if (!IsAiCoreSupport(x)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Softmax not supported: dtype=%d", static_cast<int>(x->GetDataType()));
        return nullptr;
    }

    out = executor->AllocTensor(outShape, x->GetDataType());
    return SoftmaxAiCore(x, dim, out, executor);
}

} // namespace l0op
