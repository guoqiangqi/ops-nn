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
 * \file fused_adamw_op_proto.h
 * \brief
 */

#ifndef FUSED_ADAMW_OP_PROTO_H_
#define FUSED_ADAMW_OP_PROTO_H_

#include "graph/op_proto_utils.h"

namespace ge {
REG_OP(FusedAdamW)
    .INPUT_DYNAMIC(params, "dynamic")
    .INPUT_DYNAMIC(grads, "dynamic")
    .INPUT_DYNAMIC(exp_avgs, "dynamic")
    .INPUT_DYNAMIC(exp_avg_sqs, "dynamic")
    .OPTIONAL_INPUT_DYNAMIC(max_exp_avg_sqs, "dynamic")
    .INPUT_DYNAMIC(state_steps, "dynamic")
    .OPTIONAL_INPUT(grad_scale, TensorType({DT_FLOAT}))
    .OUTPUT_DYNAMIC(params_ref, "dynamic")
    .OUTPUT_DYNAMIC(grads_ref, "dynamic")
    .OUTPUT_DYNAMIC(exp_avgs_ref, "dynamic")
    .OUTPUT_DYNAMIC(exp_avg_sqs_ref, "dynamic")
    .OPTIONAL_OUTPUT_DYNAMIC(max_exp_avg_sqs_ref, "dynamic")
    .REQUIRED_ATTR(lr, Float, 0.001)
    .REQUIRED_ATTR(beta1, Float, 0.9)
    .REQUIRED_ATTR(beta2, Float, 0.999)
    .REQUIRED_ATTR(weight_decay, Float, 0.0)
    .REQUIRED_ATTR(eps, Float, 1e-8)
    .REQUIRED_ATTR(amsgrad, Bool, false)
    .REQUIRED_ATTR(maximize, Bool, false)
    .OP_END_FACTORY_REG(FusedAdamW)
} // namespace ge

#endif // FUSED_ADAMW_OP_PROTO_H_