#ifndef OPS_OP_PROTO_INC_DEQUANTIZE_H_
#define OPS_OP_PROTO_INC_DEQUANTIZE_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

REG_OP(Dequantize)
    .INPUT(x, TensorType(DT_QINT8, DT_QUINT8, DT_QINT32, DT_QINT16, DT_QUINT16))
    .INPUT(min_range, TensorType{DT_FLOAT})
    .INPUT(max_range, TensorType{DT_FLOAT})
    .OUTPUT(y, TensorType({DT_FLOAT}))
    .ATTR(mode, String, "MIN_COMBINED")
    .OP_END_FACTORY_REG(Dequantize)

} // namespace ge

#endif // OPS_OP_PROTO_INC_DEQUANTIZE_H_
