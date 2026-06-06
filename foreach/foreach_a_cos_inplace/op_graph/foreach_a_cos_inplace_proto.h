/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file foreach_a_cos_inplace_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_FOREACH_A_COS_INPLACE_H_
#define OPS_OP_PROTO_INC_FOREACH_A_COS_INPLACE_H_

#include "graph/operator_reg.h"
namespace ge {
/**
 * @brief x = acos(x) element-wise over a tensor list, written back in place. Valid range [-1, 1].
 */
REG_OP(ForeachACosInplace)
    .DYNAMIC_INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OP_END_FACTORY_REG(ForeachACosInplace)
} // namespace ge
#endif // OPS_OP_PROTO_INC_FOREACH_A_COS_INPLACE_H_
