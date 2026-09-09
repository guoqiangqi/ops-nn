/**
 * =============================================================================
 * thnn_fused_gru_cell_package/op_graph/thnn_fused_gru_cell_proto.h
 * =============================================================================
 * Role: Operator prototype (IR node) declaration for ThnnFusedGruCell.
 *        Uses the REG_OP macro to register the ThnnFusedGruCell operator node with
 *        the GE (Graph Engine) operator registry.  This defines the operator's
 *        graph-mode signature: number of inputs/outputs, their names, and
 *        supported data types.
 *
 *        The registration below is kept consistent with
 *        docs/thnn_fused_gru_cell/develop/proto.md §1 (OpDef 类定义):
 *          - 5 inputs:  input_gates / hidden_gates / hx (required),
 *                       input_bias / hidden_bias (OPTIONAL_INPUT).
 *          - 2 outputs: hy / storage (required).
 *          - dtype list per tensor: {DT_BF16, DT_FLOAT16, DT_FLOAT}
 *            (proto.md §2, 3 same-dtype combinations).
 *
 * Contents:
 *   - Include guard: THNN_FUSED_GRU_CELL_PROTO_H
 *   - The ThnnFusedGruCell registration declares:
 *       INPUT  input_gates:  bfloat16 / float16 / float32
 *       INPUT  hidden_gates: bfloat16 / float16 / float32
 *       INPUT  hx:           bfloat16 / float16 / float32
 *       OPTIONAL_INPUT input_bias:  bfloat16 / float16 / float32
 *       OPTIONAL_INPUT hidden_bias: bfloat16 / float16 / float32
 *       OUTPUT hy:        bfloat16 / float16 / float32
 *       OUTPUT storage: bfloat16 / float16 / float32
 *     .OP_END_FACTORY_REG(ThnnFusedGruCell): finalises registration.
 *   - [REF_SAMPLE] block: the original sample registration (x/y→z) preserved
 *     verbatim in comments.
 *
 * Operator name variants:
 *   - PascalCase:   ThnnFusedGruCell
 *   - snake_case:   thnn_fused_gru_cell
 *   - UPPER_SNAKE:  THNN_FUSED_GRU_CELL
 *   - camelCase:    thnnFusedGruCell
 * =============================================================================
 */

#ifndef THNN_FUSED_GRU_CELL_PROTO_H
#define THNN_FUSED_GRU_CELL_PROTO_H

// operator_reg.h: provides REG_OP, TensorType, INPUT, OPTIONAL_INPUT, OUTPUT, OP_END_FACTORY_REG.
#include "graph/operator_reg.h"

namespace ge {

/**
 * The declaration below registers a GE IR node type named "ThnnFusedGruCell".
 *
 *   .INPUT(input_gates, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT})): (B, 3H)
 *     gate matrix from the input-side matmul; dtype dispatch anchor.
 *   .INPUT(hidden_gates, ...): (B, 3H) gate matrix from the hidden-side matmul.
 *   .INPUT(hx, ...): (B, H) previous hidden state; output allocation anchor.
 *   .OPTIONAL_INPUT(input_bias, ...): (3H,) optional bias — a missing/optional
 *     input is equivalent to an all-zero bias (proto.md §1).
 *   .OPTIONAL_INPUT(hidden_bias, ...): (3H,) optional bias, same semantics.
 *   .OUTPUT(hy, ...): (B, H) new hidden state; dtype identical to the inputs.
 *   .OUTPUT(storage, ...): (B, 5H) reverse intermediates, five-segment layout.
 *   .OP_END_FACTORY_REG(ThnnFusedGruCell): completes the factory registration so the
 *     node can be instantiated via op::ThnnFusedGruCell("name").
 */
REG_OP(ThnnFusedGruCell)
    .INPUT(input_gates, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(hidden_gates, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(hx, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OPTIONAL_INPUT(input_bias, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OPTIONAL_INPUT(hidden_bias, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(hy, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(storage, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OP_END_FACTORY_REG(ThnnFusedGruCell)

// [REF_SAMPLE] BEGIN — original sample registration (Add-custom style x/y→z).
// Preserved verbatim as comments; superseded by the prototype-consistent
// registration above.  Do not delete.
//
// REG_OP(ThnnFusedGruCell)
//     .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT}))
//     .INPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
//     .OUTPUT(z, TensorType({DT_FLOAT16, DT_FLOAT}))
//     .OP_END_FACTORY_REG(ThnnFusedGruCell)
//
// [REF_SAMPLE] END

}

#endif
