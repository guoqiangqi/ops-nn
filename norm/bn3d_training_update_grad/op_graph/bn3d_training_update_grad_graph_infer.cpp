/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// bn3d_training_update_grad_package/op_graph/bn3d_training_update_grad_graph_infer.cpp
// =============================================================================
//
// ROLE: Graph-level data type inference for the Bn3dTrainingUpdateGrad operator.
//   GE needs the output data types before execution. This host-side callback
//   tells GE what dtype each output carries. It is loaded via op_build and run
//   during graph compilation (never on the device).
//
//   Semantics authority: design/InferShapeDtype.md.
//   Both outputs are ALWAYS float32 (spec.yaml outputs[*].dtype_rule =
//   np.float32, dtype_policy.accumulator_dtype = float32). This is independent
//   of the grads/x dtype (fp16/bf16 are cast to fp32 inside the kernel), so the
//   callback sets DT_FLOAT unconditionally rather than following any input.
//
// CONTENTS:
//   - InferDataTypeForBn3dTrainingUpdateGrad() — the type inference function
//   - IMPL_OP(Bn3dTrainingUpdateGrad).InferDataType(...) — registration macro
//
// =============================================================================

#include "register/op_impl_registry.h" // IMPL_OP macro for operator registration
#include "op_common/log/log.h"         // OP_LOGE / OP_CHECK_IF for input-legality rejection

using namespace ge;

namespace ops {

// Input index constants (design/InferShapeDtype.md): grads=0, x=1.
constexpr size_t INPUT_GRADS_INDEX = 0;
constexpr size_t INPUT_X_INDEX = 1;

// Output index constants (design/InferShapeDtype.md).
constexpr size_t OUTPUT_DIFF_SCALE_INDEX = 0;
constexpr size_t OUTPUT_DIFF_OFFSET_INDEX = 1;

// ---------------------------------------------------------------------------
// InferDataTypeForBn3dTrainingUpdateGrad(context) — data type inference callback
//
// diff_scale.dtype = diff_offset.dtype = float32, unconditionally. The op has no
// dtype promotion (dtype_policy.promotion = fixed): regardless of whether
// grads/x are fp16/fp32/bf16, both parameter-gradient outputs are fp32.
// ---------------------------------------------------------------------------
static ge::graphStatus InferDataTypeForBn3dTrainingUpdateGrad(gert::InferDataTypeContext* context)
{
    // Input-legality check: grads and x must carry the SAME dtype.
    //   spec.yaml dtype_policy.supported_combinations lists only {fp16/fp16, fp32/fp32,
    //   bf16/bf16} and the proto declares "grads: same dtype as x". A mismatched pair
    //   (e.g. fp16 grads + fp32 x) is illegal; the kernel casts both through one shared
    //   path and would silently mis-read x otherwise. Reject here so GE fails graph
    //   compilation instead of executing an unsupported combination.
    const ge::DataType grads_dtype = context->GetInputDataType(INPUT_GRADS_INDEX);
    const ge::DataType x_dtype = context->GetInputDataType(INPUT_X_INDEX);
    const char* node = (context->GetNodeName() == nullptr) ? "Bn3dTrainingUpdateGrad" : context->GetNodeName();
    OP_CHECK_IF(grads_dtype != x_dtype,
                OP_LOGE(node, "grads dtype (%d) must equal x dtype (%d).", static_cast<int32_t>(grads_dtype),
                        static_cast<int32_t>(x_dtype)),
                return ge::GRAPH_FAILED);

    context->SetOutputDataType(OUTPUT_DIFF_SCALE_INDEX, ge::DT_FLOAT);
    context->SetOutputDataType(OUTPUT_DIFF_OFFSET_INDEX, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

// IMPL_OP(Bn3dTrainingUpdateGrad).InferDataType(func):
//   Registers InferDataTypeForBn3dTrainingUpdateGrad as the type inference
//   function for the Bn3dTrainingUpdateGrad operator type.
IMPL_OP(Bn3dTrainingUpdateGrad).InferDataType(InferDataTypeForBn3dTrainingUpdateGrad);
} // namespace ops
