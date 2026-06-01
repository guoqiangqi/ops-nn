/*
 * gemma_rms_norm_cust_proto.h
 *
 * Phase 6 — 图模式 REG_OP 原型定义（GemmaRmsNormCust）
 */
#ifndef OPS_OP_PROTO_INC_GEMMA_RMS_NORM_CUST_H_
#define OPS_OP_PROTO_INC_GEMMA_RMS_NORM_CUST_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief Custom GemmaRmsNorm:
 *        y_i = x_i * (1 + gamma_i) / sqrt(mean(x^2) + epsilon)
 *
 * @par Inputs:
 *   - x:     ND tensor, FP32/FP16/BF16
 *   - gamma: ND tensor, dtype 同 x，shape = x.shape[n:] (n = x.rank - gamma.rank)
 *
 * @par Attributes:
 *   - epsilon: float, default 1e-6
 *
 * @par Outputs:
 *   - y:    ND tensor, dtype 同 x, shape = x.shape
 *   - rstd: ND tensor, dtype FP32, shape = x.shape[:n]
 *
 * @par Third-party framework compatibility
 *   Independent custom op; not compatible with any external framework op directly.
 */
REG_OP(GemmaRmsNormCust)
    .INPUT(x,     TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(gamma, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(y,    TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(rstd, TensorType({DT_FLOAT}))
    .ATTR(epsilon, Float, 1e-6f)
    .OP_END_FACTORY_REG(GemmaRmsNormCust)

}  // namespace ge

#endif  // OPS_OP_PROTO_INC_GEMMA_RMS_NORM_CUST_H_
