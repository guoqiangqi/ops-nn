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
 * \file threshold_grad_v2_d_proto.h
 * \brief
 */
#ifndef THRESHOLD_GRAD_V2_D_PROTO_H_
#define THRESHOLD_GRAD_V2_D_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
REG_OP(ThresholdGradV2D)
    .INPUT(input_gradient, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16, DT_INT32, DT_INT8, DT_UINT8}))
    .INPUT(input_feature, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16, DT_INT32, DT_INT8, DT_UINT8}))
    .OUTPUT(output_backprops, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16, DT_INT32, DT_INT8, DT_UINT8}))
    .REQUIRED_ATTR(threshold, Float)
    .OP_END_FACTORY_REG(ThresholdGradV2D)
} // namespace ge
#endif
