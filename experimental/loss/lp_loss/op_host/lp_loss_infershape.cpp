#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace ops {

static ge::graphStatus LpLossInferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    
    // [修复] 使用 Index 1 获取 reduction 属性 (p 是 0)
    const char* reduction = context->GetAttrs()->GetStr(1);
    
    if (reduction != nullptr) {
        std::string reduction_str(reduction);
           if (reduction_str == "sum" || reduction_str == "mean") {
               // 标量输出：使用 1 维且维度为 1，避免 0 维带来的尺寸歧义
               y_shape->SetDimNum(1);
               y_shape->SetDim(0, 1);
           }
    }
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(LpLoss).InferShape(LpLossInferShape);
} // namespace ops