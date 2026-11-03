#ifndef DEEP_NORM_PROTO_H_
#define DEEP_NORM_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(DeepNorm)
    .INPUT(x, ge::TensorType::ALL())
    .INPUT(gx, ge::TensorType::ALL())
    .INPUT(beta, ge::TensorType::ALL())
    .INPUT(gamma, ge::TensorType::ALL())
    .OUTPUT(mean, ge::TensorType::ALL())
    .OUTPUT(rstd, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .ATTR(alpha, Float, 0.3)
    .ATTR(epsilon, Float, 1e-06)
    .OP_END_FACTORY_REG(DeepNorm);

}

#endif
