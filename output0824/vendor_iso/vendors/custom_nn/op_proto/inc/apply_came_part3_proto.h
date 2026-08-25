#ifndef APPLY_CAME_PART3_PROTO_H_
#define APPLY_CAME_PART3_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(ApplyCamePart3)
    .INPUT(u, ge::TensorType::ALL())
    .INPUT(m_in, ge::TensorType::ALL())
    .INPUT(eps, ge::TensorType::ALL())
    .INPUT(beta1, ge::TensorType::ALL())
    .INPUT(clip_threshold, ge::TensorType::ALL())
    .INPUT(sum_square_u, ge::TensorType::ALL())
    .OPTIONAL_INPUT(global_shape, ge::TensorType::ALL())
    .OUTPUT(m_out, ge::TensorType::ALL())
    .OUTPUT(sum_u_r, ge::TensorType::ALL())
    .OUTPUT(sum_u_c, ge::TensorType::ALL())
    .OUTPUT(sum_u_rc, ge::TensorType::ALL())
    .ATTR(use_first_moment, Bool, false)
    .OP_END_FACTORY_REG(ApplyCamePart3);

}

#endif
