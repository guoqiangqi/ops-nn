/* ada_layer_norm_v3_proto.h — IR 原型 REG_OP（Phase 6 developer 填实）
 *
 * 复合算子 ada_layer_norm_v3（AdaLayerNormV3）｜ class=broadcast+reduce（reduce-first）｜ arch35。
 * REG_OP 的 INPUT/OPTIONAL_INPUT/OUTPUT/ATTR 名字与顺序与 op_host/ada_layer_norm_v3_def.cpp 锁定一致。
 *   Input 序：x / weight(OPTIONAL) / bias(OPTIONAL) / scale / shift（与 kernel GM_ADDR 载荷序对齐）。
 *   Output：out（shape-preserving，K1 唯一输出）。Attr：epsilon（Float，默认 1e-5）。
 */
#ifndef OPS_OP_PROTO_AdaLayerNormV3_H_
#define OPS_OP_PROTO_AdaLayerNormV3_H_
#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief AdaLayerNormV3（自适应层归一化，AdaLN）：
 *        out = LayerNorm(x) * (1 + scale) + shift
 *        LayerNorm(x) = (x - E(x)) / sqrt(Var(x) + epsilon) * weight + bias（沿最后一维 H 归一化）。
 * @par Inputs:
 * @li x: A Tensor [B,S,H]，rank 2~8。类型 float32 / float16 / bfloat16。
 * @li weight: (Optional) A Tensor [H]。缺省视为全 1。类型同 x。
 * @li bias:   (Optional) A Tensor [H]。缺省视为全 0。类型同 x。
 * @li scale:  A Tensor [B,1,H]（S 维广播）。类型同 x。
 * @li shift:  A Tensor [B,1,H]（S 维广播）。类型同 x。
 * @par Attributes:
 * @li epsilon: A Float。加在 Var(x) 上的数值稳定项。默认 1e-5。
 * @par Outputs:
 * @li out: A Tensor，shape/dtype 与 x 一致 [B,S,H]（shape-preserving）。
 */
REG_OP(AdaLayerNormV3)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(weight, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(bias, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(scale, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(shift, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(out, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .ATTR(epsilon, Float, 1e-5)
    .OP_END_FACTORY_REG(AdaLayerNormV3)

} // namespace ge
#endif // OPS_OP_PROTO_AdaLayerNormV3_H_
