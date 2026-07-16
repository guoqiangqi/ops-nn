/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * MuonBmmScaleAdd graph operator declaration.
 */
#ifndef OPS_OPTIM_MUON_BMM_SCALE_ADD_PROTO_H_
#define OPS_OPTIM_MUON_BMM_SCALE_ADD_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {

REG_OP(MuonBmmScaleAdd)
    .INPUT(x1, TensorType({DT_BF16}))
    .INPUT(x2, TensorType({DT_BF16}))
    .INPUT(bias, TensorType({DT_BF16}))
    .OUTPUT(y, TensorType({DT_BF16}))
    .REQUIRED_ATTR(alpha, Float)
    .REQUIRED_ATTR(beta, Float)
    .REQUIRED_ATTR(has_beta, Bool)
    .OP_END_FACTORY_REG(MuonBmmScaleAdd)

} // namespace ge

#endif // OPS_OPTIM_MUON_BMM_SCALE_ADD_PROTO_H_
