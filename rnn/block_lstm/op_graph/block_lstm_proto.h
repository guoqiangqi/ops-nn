#ifndef OPS_OP_PROTO_INC_BLOCK_LSTM_H_
#define OPS_OP_PROTO_INC_BLOCK_LSTM_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

#ifndef OPS_PROTO_DEF_BLOCKLSTM
#define OPS_PROTO_DEF_BLOCKLSTM
REG_OP(BlockLstm)
    .INPUT(seq_len_max, TensorType({DT_INT64}))
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(cs_prev, TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(h_prev, TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(w, TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(wci, TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(wcf, TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(wco, TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(b, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(i, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(cs, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(f, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(o, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(ci, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(co, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(h, TensorType({DT_FLOAT, DT_FLOAT16}))
    .ATTR(forget_bias, Float, 0.0)
    .ATTR(cell_clip, Float, 0.0)
    .ATTR(use_peephole, Bool, false)
    .ATTR(gate_order, String, "ifco")
    .OP_END_FACTORY_REG(BlockLstm)
#endif

} // namespace ge

#endif // OPS_OP_PROTO_INC_BLOCK_LSTM_H_
