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
 * \file index_check_proto.h
 * \brief
 */
#ifndef INDEX_CHECK_PROTO_H
#define INDEX_CHECK_PROTO_H

#include "graph/operator_reg.h"

namespace ge {
REG_OP(IndexCheck)
    .INPUT(bounds, TensorType({DT_INT64}))
    .DYNAMIC_INPUT(indices_list, TensorType({DT_INT32, DT_INT64}))
    .OP_END_FACTORY_REG(IndexCheck)
} // namespace ge

#endif // INDEX_CHECK_PROTO_H
