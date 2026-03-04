#ifndef OP_PROTO_SMOOTH_L1_LOSS_GRAD_V2_PROTO_H_
#define OP_PROTO_SMOOTH_L1_LOSS_GRAD_V2_PROTO_H_

#include "graph/operator_reg.h"
#include "graph/operator.h"

namespace ge {

REG_OP(SmoothL1LossGradV2)
    .INPUT(predict, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(label, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(dout, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(gradient, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(sigma, Float, 1.0f)
    .ATTR(reduction, String, "mean")
    .OP_END_FACTORY_REG(SmoothL1LossGradV2);

} // namespace ge

#endif // OP_PROTO_SMOOTH_L1_LOSS_GRAD_V2_PROTO_H_