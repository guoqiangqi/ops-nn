/**
 * /**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file global_lp_pool_proto.h
 * \brief GlobalLpPool operator proto header
 */

#ifndef GLOBAL_LP_POOL_PROTO_H_
#define GLOBAL_LP_POOL_PROTO_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief Global Lp Pooling: y = (sum(|x|^p along spatial dims))^(1/p).
 *
 * @par Inputs:
 * @li x: A 4D (NCHW) or 5D (NCD0D1D2) Tensor.
 *        Must be one of: bfloat16, float16, float32.
 *
 * @par Attributes:
 * @li p: Optional float, default 2.0. The Lp norm power exponent.
 *
 * @par Outputs:
 * @li y: Output has same dtype as x.
 *        4D input -> shape (N,C,1,1); 5D input -> shape (N,C,1,1,1).
 */
REG_OP(GlobalLpPool)
    .INPUT(x, TensorType::NumberType())
    .OUTPUT(y, TensorType::NumberType())
    .ATTR(p, Float, 2.0)
    .OP_END_FACTORY_REG(GlobalLpPool)

} // namespace ge

#endif // GLOBAL_LP_POOL_PROTO_H_
