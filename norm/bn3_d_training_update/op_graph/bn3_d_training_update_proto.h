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
 * \file bn3_d_training_update_proto.h
 * \brief
 */
#ifndef BN3_D_TRAINING_UPDATE_PROTO_H
#define BN3_D_TRAINING_UPDATE_PROTO_H

#include "graph/operator_reg.h"  // REG_OP, TensorType, INPUT, OUTPUT, OP_END_FACTORY_REG

namespace ge {

REG_OP(BN3DTrainingUpdate)
    // Inputs (7): x, sum, square_sum, scale, offset, mean, variance.
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(sum, TensorType({DT_FLOAT}))
    .INPUT(square_sum, TensorType({DT_FLOAT}))
    .INPUT(scale, TensorType({DT_FLOAT}))
    .INPUT(offset, TensorType({DT_FLOAT}))
    .INPUT(mean, TensorType({DT_FLOAT}))
    .INPUT(variance, TensorType({DT_FLOAT}))
    // Outputs (5): y, mean_out, variance_out, batch_mean, batch_variance.
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(mean_out, TensorType({DT_FLOAT}))
    .OUTPUT(variance_out, TensorType({DT_FLOAT}))
    .OUTPUT(batch_mean, TensorType({DT_FLOAT}))
    .OUTPUT(batch_variance, TensorType({DT_FLOAT}))
    .ATTR(factor, Float, 0.1)
    .ATTR(epsilon, Float, 1.0e-5)
    .OP_END_FACTORY_REG(BN3DTrainingUpdate)
}

#endif
