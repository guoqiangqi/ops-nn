#ifndef GATHER_PROTO_H_
#define GATHER_PROTO_H_

#include "graph/operator_reg.h"
namespace ge {
REG_OP(Gather)
    .INPUT(x, TensorType::BasicType())
    .INPUT(indices, TensorType::IndexNumberType())
    .OUTPUT(y, TensorType::BasicType())
    .ATTR(validate_indices, Bool, true)
    .OP_END_FACTORY_REG(Gather)
} // namespace ge
#endif // GATHER_PROTO_H_
