#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
using namespace ge;
static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    ge::DataType sizeDtype = context->GetInputDataType(IDX_0);
    context->SetOutputDataType(IDX_0, sizeDtype);
    return GRAPH_SUCCESS;
}
IMPL_OP(LpLoss).InferDataType(InferDataType);
};