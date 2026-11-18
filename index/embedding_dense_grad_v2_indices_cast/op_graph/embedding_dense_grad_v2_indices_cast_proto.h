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
 * \file embedding_dense_grad_v2_indices_cast_proto.h
 * \brief
 */
#ifndef EMBEDDING_DENSE_GRAD_V2_INDICES_CAST_PROTO_H
#define EMBEDDING_DENSE_GRAD_V2_INDICES_CAST_PROTO_H
#include "graph/operator_reg.h"
namespace ge {
// Internal arch22 preprocessing. Values in [0, INT32_MAX] remain exact; other
// values produce negative int32 or INT32_MAX, rejected before GM access.
REG_OP(EmbeddingDenseGradV2IndicesCast)
    .INPUT(indices, TensorType({DT_INT64}))
    .OUTPUT(y, TensorType({DT_INT32}))
    .OP_END_FACTORY_REG(EmbeddingDenseGradV2IndicesCast)
} // namespace ge
#endif
