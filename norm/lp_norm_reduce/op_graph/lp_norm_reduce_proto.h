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
 * \brief Compatibility include for the public LpNormReduce graph prototype.
 */
#ifndef LP_NORM_REDUCE_OP_PROTO_H_
#define LP_NORM_REDUCE_OP_PROTO_H_

// LpNormReduce is declared by the repository-wide public prototype. Keep this
// forwarding header for the V1 inference implementation without registering a
// second operator prototype.
#include "ops_proto_nn.h"

#endif  // LP_NORM_REDUCE_OP_PROTO_H_
