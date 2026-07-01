/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */

#include "register/op_impl_registry.h"
#include "op_common/op_host/infershape_broadcast_util.h"

using namespace Ops::Base;
namespace ops {

static ge::graphStatus InferShape4SoftplusV2Grad(gert::InferShapeContext* context)
{
    // Broadcast: gradOutput + self → output gradInput
    return InferShape4Broadcast(context, 2);
}

IMPL_OP_INFERSHAPE(SoftplusV2Grad).InferShape(InferShape4SoftplusV2Grad);

} // namespace ops
