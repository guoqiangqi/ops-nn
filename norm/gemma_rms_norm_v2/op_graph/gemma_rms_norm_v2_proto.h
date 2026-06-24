/* gemma_rms_norm_v2 IR 原型（Phase 6，REG_OP）。
 *
 * 复合算子 class=broadcast+reduce / Ascend950 / arch35。
 * REG_OP 的算子名须 == GemmaRmsNormV2（与 OpDef OP_ADD 锁定一致）。
 *
 *   y_i  = (1/Rms(x)) · x_i · (1 + gamma_i)
 *   Rms(x) = sqrt( mean_{norm}(x_i²) + epsilon )
 *   rstd = 1/Rms(x)   （FP32 恒定输出，消减型）
 *
 * 输入 x/gamma（fp16/bf16/fp32 同源）；输出 y（同 x dtype，保形）/ rstd（恒 fp32，消减）；attr epsilon(Float)。
 */
#ifndef OPS_OP_PROTO_GemmaRmsNormV2_H_
#define OPS_OP_PROTO_GemmaRmsNormV2_H_
#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

REG_OP(GemmaRmsNormV2)
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(gamma, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OUTPUT(rstd, TensorType({DT_FLOAT}))
    .ATTR(epsilon, Float, 1e-6f)
    .OP_END_FACTORY_REG(GemmaRmsNormV2)

} // namespace ge
#endif // OPS_OP_PROTO_GemmaRmsNormV2_H_
