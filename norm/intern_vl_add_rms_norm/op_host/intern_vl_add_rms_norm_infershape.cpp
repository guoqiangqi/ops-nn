/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 */
#include "graph/operator.h"

namespace ops {

ge::graphStatus InternVlAddRmsNormInferShape(const ge::Operator& op, ge::Operator& out_op) {
    auto x_shape = op.GetInputDescByName("x").GetShape();
    out_op.GetOutputDescByName("y").SetShape(x_shape);
    out_op.GetOutputDescByName("residual_out").SetShape(x_shape);
    return ge::GRAPH_SUCCESS;
}

} // namespace ops
