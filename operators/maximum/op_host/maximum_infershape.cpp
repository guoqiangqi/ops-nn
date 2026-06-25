#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
using namespace ge;
namespace ops {
static bool BrcShapes(const gert::Shape& s1, const gert::Shape& s2, gert::Shape& out) {
    auto r1 = s1.GetDimNum(), r2 = s2.GetDimNum();
    auto or_ = (r1 > r2) ? r1 : r2;
    out.SetDimNum(or_);
    for (size_t i = 0; i < or_; i++) {
        auto d1 = (i + r1 >= or_) ? s1.GetDim(r1 - or_ + i) : 1;
        auto d2 = (i + r2 >= or_) ? s2.GetDim(r2 - or_ + i) : 1;
        if (d1 != d2 && d1 != 1 && d2 != 1) return false;
        out.SetDim(i, (d1 > d2) ? d1 : d2);
    }
    return true;
}
static ge::graphStatus InferShape4Maximum(gert::InferShapeContext* ctx) {
    auto s1 = ctx->GetInputShape(0); if (!s1) return ge::GRAPH_FAILED;
    auto s2 = ctx->GetInputShape(1); if (!s2) return ge::GRAPH_FAILED;
    auto y = ctx->GetOutputShape(0); if (!y) return ge::GRAPH_FAILED;
    if (!BrcShapes(*s1, *s2, *y)) return ge::GRAPH_FAILED;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(Maximum).InferShape(InferShape4Maximum);
}
