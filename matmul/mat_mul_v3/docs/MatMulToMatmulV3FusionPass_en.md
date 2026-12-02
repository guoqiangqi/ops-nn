# MatMulToMatmulV3FusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-10-12T17:00:43.382Z pushedAt=2026-10-13T01:47:29.746Z -->

## Fusion Pattern

This fusion converts MatMulV2/MatMul and BatchMatMulV2/BatchMatMul operators that match the graph fusion pattern into MatMulV3/BatchMatMulV3 operators.

![](../../../docs/en/figures/MatMulToMatmulV3FusionPass_1.png)

## Constraints

- Data types supported for the inputs x1 and x2: FLOAT16, BFLOAT16, FLOAT32, INT8, and INT32.
- When one of x1 and x2 is INT8 and the other is FLOAT16, BFLOAT16, or FLOAT32, insert a Cast operator on the INT8 side to convert the INT8 input to the data type of the other side, and then feed the converted input into MatMulV3/BatchMatMulV3. The data type of output y is the same as that of the other side.

- When both x1 and x2 are INT32 (non-batch MatMul/MatMulV2 only), no Cast operator is inserted; the INT32 inputs are fed directly into MatMulV3, and output y is INT32. The computation is implemented as integer direct multiply on the vector FMA (products take the low 32 bits, additions wrap around, that is, modulo-2^32 integer arithmetic), which is bitwise consistent with INT32 matmul on the CPU. The input format must be ND; bias supports INT32 or no bias.
- Mixed data types with INT32 on one side only (for example, INT32 and FLOAT32) are not fused; the original graph is kept.
- For INT32 inputs of BatchMatMul/BatchMatMulV2, Cast operators are inserted on the input side to convert the inputs to FLOAT32 before feeding them into BatchMatMulV3, and a Cast operator is inserted on the output side to convert the result back to INT32 (aligned with the fp32-approximate semantics of the original canndev vector implementation; low bits are lost when the absolute value of an intermediate result exceeds 2^24, which differs from the modulo-2^32 exact integer semantics of non-batch MatMulV3).

## Applicable Products

<!-- npu="950" id1 -->
<term>Ascend 950PR&950DT products</term>
<!-- end id1 -->
