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
 * \file threshold.cpp
 * \brief
 */
#include "opdev/op_executor.h"
#include "opdev/shape_utils.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "threshold.h"

#ifdef ACLNN_WITH_BINARY
#include <map>
#include <tuple>
#include <vector>
#include "graph/ascend_string.h"
#include "op_resource.h"
typedef std::vector<void *> OpHostFuncHandle;
typedef std::tuple<const uint8_t *, const uint8_t *> OpRes;
typedef std::vector<OpRes> OpBinaryRes;
typedef std::vector<OpRes> OpRuntimeKbRes;
typedef std::map<ge::AscendString, std::tuple<OpHostFuncHandle, OpBinaryRes, OpRuntimeKbRes>> OpResources;
typedef std::map<ge::AscendString,
    std::tuple<OpHostFuncHandle, std::map<ge::AscendString, OpBinaryRes>, OpRuntimeKbRes>> OpSocResources;
EXTERN_OP_RESOURCE(ThresholdV2)
namespace op {
extern uint32_t GenOpTypeId(const char *op_name, const OpResources &op_resources);
extern uint32_t GenOpTypeId(const char *op_name, const OpSocResources &op_resources);
}
#endif

namespace l0op {
uint32_t ThresholdV2OpTypeId()
{
    op::GenInternalOpTypeId();
#ifdef ACLNN_WITH_BINARY
    static uint32_t thresholdV2OpTypeId = op::GenOpTypeId("ThresholdV2", AUTO_GEN_OP_RESOURCE(ThresholdV2));
#else
    static uint32_t thresholdV2OpTypeId = op::GenOpTypeId("ThresholdV2");
#endif
    return thresholdV2OpTypeId;
}

static const aclTensor* ThresholdImpl(
    const aclTensor* self, const aclScalar* threshold, const aclScalar* value, const aclTensor* out,
    aclOpExecutor* executor)
{
    CHECK_RET(out != nullptr, nullptr);

    const aclTensor* thresholdTensor = executor->ConvertToTensor(threshold, self->GetDataType());
    CHECK_RET(thresholdTensor != nullptr, nullptr);

    const aclTensor* valueTensor = executor->ConvertToTensor(value, self->GetDataType());
    CHECK_RET(valueTensor != nullptr, nullptr);

    auto retAicore =
        ADD_TO_LAUNCHER_LIST_AICORE(ThresholdV2, OP_INPUT(self, thresholdTensor, valueTensor), OP_OUTPUT(out));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(
        retAicore != ACLNN_SUCCESS, return nullptr, "ThresholdV2 ADD_TO_LAUNCHER_LIST_AICORE failed.");
    return out;
}

const aclTensor* ThresholdV2(
    const aclTensor* self, const aclScalar* threshold, const aclScalar* value, aclOpExecutor* executor)
{
    L0_DFX(ThresholdV2, self, threshold, value);
    auto out = executor->AllocTensor(self->GetStorageShape(), self->GetDataType(), self->GetStorageFormat());
    CHECK_RET(out != nullptr, nullptr);
    return ThresholdImpl(self, threshold, value, out, executor);
}

const aclTensor* ThresholdV2Out(
    const aclTensor* self, const aclScalar* threshold, const aclScalar* value, const aclTensor* out,
    aclOpExecutor* executor)
{
    return ThresholdImpl(self, threshold, value, out, executor);
}
} // namespace l0op
