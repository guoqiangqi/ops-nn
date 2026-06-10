/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "graph/operator.h"

namespace ops {

ge::graphStatus MatmulAddInferShape(const ge::Operator& op, ge::Operator& out_op)
{
    auto a_shape = op.GetInputDescByName("a").GetShape();
    auto b_shape = op.GetInputDescByName("b").GetShape();

    bool trans_a = false;
    bool trans_b = false;
    op.GetAttr("trans_a", trans_a);
    op.GetAttr("trans_b", trans_b);

    int64_t M = trans_a ? a_shape.GetDim(1) : a_shape.GetDim(0);
    int64_t N = trans_b ? b_shape.GetDim(0) : b_shape.GetDim(1);

    ge::Shape out_shape({M, N});
    out_op.GetOutputDescByName("y").SetShape(out_shape);
    return ge::GRAPH_SUCCESS;
}

} // namespace ops
