#ifndef OP_PROTO_SMOOTHL1LOSSV2_PROTO_H_
#define OP_PROTO_SMOOTHL1LOSSV2_PROTO_H_

#include "graph/operator_reg.h"
#include "graph/operator.h"

namespace ge {
/**
* @brief Computes the Smooth L1 Loss between prediction and target.
*
* SmoothL1(x) =
*   0.5 * x^2 / beta, if |x| < beta
*   |x| - 0.5 * beta, otherwise
*
* @par Inputs:
* @li prediction: A tensor of type float16, float32, bf16.
* @li target: A tensor of type float16, float32, bf16.
*
* @par Attributes:
* @li beta: A float scalar, default = 1.0.
*
* @par Outputs:
* @li loss: A tensor of type float16, float32, bf16.
*/
REG_OP(SmoothL1LossV2)
    .INPUT(prediction, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(target, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(loss, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(beta, Float, 1.0)
    .OP_END_FACTORY_REG(SmoothL1LossV2);

} // namespace ge

#endif // OP_PROTO_SMOOTHL1LOSSV2_PROTO_H_

