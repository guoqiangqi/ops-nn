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
 * \file npu_alloc_float_status_proto.h
 * \brief
 */
#ifndef OP_PROTO_NPU_ALLOC_FLOAT_STATUS_PROTO_H_
#define OP_PROTO_NPU_ALLOC_FLOAT_STATUS_PROTO_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 *@brief Allocates NPU float status. No input; output is a float32 tensor of fixed shape (8,).
 *@par Inputs:
 *No inputs. \n

 *@par Outputs:
 *data: A Tensor of fixed shape (8,). Must be one of the following types: float32. \n

 *@par Third-party framework compatibility
 *Compatible with the NPUAllocFloatStatus operator.
 */
#ifndef OPS_PROTO_DEF_NPUALLOCFLOATSTATUS
#define OPS_PROTO_DEF_NPUALLOCFLOATSTATUS
REG_OP(NPUAllocFloatStatus).OUTPUT(data, TensorType({DT_FLOAT})).OP_END_FACTORY_REG(NPUAllocFloatStatus)
#endif

} // namespace ge

#endif // OP_PROTO_NPU_ALLOC_FLOAT_STATUS_PROTO_H_
