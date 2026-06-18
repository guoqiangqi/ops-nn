/**
 * soft_margin_loss_grad 算子形状推导
 * 输出 shape = broadcast_shapes(gradOutput, self, target)
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include <algorithm>
#include <vector>

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4SoftMarginLossGrad(gert::InferShapeContext* context)
{
    // 获取三个数据输入的 shape（第4个输入 cof 是 scalar，不参与 shape 推导）
    const gert::Shape* grad_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, grad_shape);
    const gert::Shape* self_shape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, self_shape);
    const gert::Shape* target_shape = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, target_shape);

    gert::Shape* output_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_shape);

    // Broadcast 推导：取三个输入的最大 rank，逐维取 max
    size_t max_rank = std::max({grad_shape->GetDimNum(), self_shape->GetDimNum(), target_shape->GetDimNum()});
    if (max_rank == 0) {
        // 标量输入
        gert::Shape scalar_shape;
        scalar_shape.AppendDim(1);
        *output_shape = scalar_shape;
        return GRAPH_SUCCESS;
    }

    std::vector<int64_t> out_dims(max_rank, 1);
    auto pad_and_merge = [&](const gert::Shape* s) {
        size_t rank = s->GetDimNum();
        size_t offset = max_rank - rank;
        for (size_t d = 0; d < rank; d++) {
            int64_t dim = s->GetDim(d);
            size_t idx = offset + d;
            if (out_dims[idx] == 1) {
                out_dims[idx] = dim;
            } else if (dim != 1 && dim != out_dims[idx]) {
                return GRAPH_FAILED;
            }
        }
        return GRAPH_SUCCESS;
    };

    OP_CHECK_IF(pad_and_merge(grad_shape) != GRAPH_SUCCESS,
                OP_LOGE(context, "Broadcast shape mismatch: gradOutput"),
                return GRAPH_FAILED);
    OP_CHECK_IF(pad_and_merge(self_shape) != GRAPH_SUCCESS,
                OP_LOGE(context, "Broadcast shape mismatch: self"),
                return GRAPH_FAILED);
    OP_CHECK_IF(pad_and_merge(target_shape) != GRAPH_SUCCESS,
                OP_LOGE(context, "Broadcast shape mismatch: target"),
                return GRAPH_FAILED);

    *output_shape = gert::Shape();
    for (size_t d = 0; d < out_dims.size(); d++) {
        output_shape->AppendDim(out_dims[d]);
    }
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SoftMarginLossGrad).InferShape(InferShape4SoftMarginLossGrad);

} // namespace ops
