#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

    static ge::graphStatus InferShapeSoftmaxGrad(gert::InferShapeContext* context)
    {
        return GRAPH_SUCCESS;
    }

    static ge::graphStatus InferDataTypeSoftmaxGrad(gert::InferDataTypeContext* context)
    {
        return GRAPH_SUCCESS;
    }
    IMPL_OP_INFERSHAPE(SoftmaxGrad).InferShape(InferShapeSoftmaxGrad).InferDataType(InferDataTypeSoftmaxGrad);
}
