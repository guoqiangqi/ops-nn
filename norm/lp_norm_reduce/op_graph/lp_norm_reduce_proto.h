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
 * \file lp_norm_reduce_proto.h
 * \brief GEIR entry for the public LpNormReduce graph prototype.
 *
 * LpNormReduce computes the reduction stage of an Lp norm. For finite p it
 * returns sum(abs(x) ^ p), with p=0 and p=1 using nonzero-count and
 * absolute-sum semantics. Integer sentinels 2147483647 and -2147483648 select
 * max(abs(x)) and min(abs(x)). It does not apply the final 1/p power.
 *
 * The input x and output y use ND format and the same FLOAT16, FLOAT, or
 * BFLOAT16 dtype. Attribute axes selects the reduction dimensions (an empty
 * list means all axes), keepdim controls whether reduced dimensions are kept,
 * and p defaults to 2. Attribute epsilon defaults to 1e-12 and is retained for
 * legacy ABI compatibility; this reduction stage does not consume it. A
 * matching LpNormUpdate stage applies the final power and epsilon lower bound.
 *
 * This forwarding header intentionally includes the repository-wide generated
 * prototype instead of registering a second REG_OP(LpNormReduce) definition.
 */
#ifndef LP_NORM_REDUCE_OP_PROTO_H_
#define LP_NORM_REDUCE_OP_PROTO_H_

// LpNormReduce is declared by the repository-wide public prototype. Keep this
// forwarding header for the V1 inference implementation without registering a
// second operator prototype.
#include "ops_proto_nn.h"

#endif  // LP_NORM_REDUCE_OP_PROTO_H_
