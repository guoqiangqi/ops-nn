#ifndef OP_PROTO_LP_LOSS_PROTO_H_
#define OP_PROTO_LP_LOSS_PROTO_H_
#include "graph/operator_reg.h"
#include "graph/operator.h"

namespace ge {
REG_OP(LpLoss)
    .INPUT(predict, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(label, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(p, Int, 1)
    .ATTR(reduction, String, "mean")
    .OP_END_FACTORY_REG(LpLoss);
}
#endif