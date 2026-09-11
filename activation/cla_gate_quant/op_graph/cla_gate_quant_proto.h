/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file cla_gate_quant_proto.h
 * \brief ClaGateQuant graph IR definition.
 */

#ifndef OPS_OP_PROTO_INC_CLA_GATE_QUANT_H_
#define OPS_OP_PROTO_INC_CLA_GATE_QUANT_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {
/**
 * @brief CLA（Cross-Layer Attention）两路 head-wise gate 加权合并与双轴动态块量化的融合算子。
 *
 * 先对 Global/CLA 分支与 Local/SWA 分支的 Attention 输出分别施加 Sigmoid 门控并加权合并，
 * 再将合并结果 reshape 为 [T, K]（K = N * D），并在 K 方向（[1,32] block，row-wise）
 * 与 T 方向（[32,1] block，col-wise）做基于块的动态量化，输出低精度 FP8/FP4 张量及
 * 对应的 E8M0 缩放因子。
 *
 * 计算公式：
 * @li s_g = sigmoid(global_gate_logits), s_l = sigmoid(local_gate_logits)
 * @li merged[t, n, d] = s_g[t, n] * global_attn[t, n, d] + s_l[t, n] * local_attn[t, n, d]
 * @li shared_exp = floor(log2(max_i |V_i|)) - emax; scale = 2^shared_exp
 * @li data_i = cast(V_i / scale)
 * 其中 emax 为目标数据类型的最大正则数指数位，block 内共享指数。
 *
 * @par Inputs:
 * @li global_attn: Global/CLA 分支 Attention 输出，shape [T, N, D]，3 维。
 * @li local_attn: Local/SWA 分支 Attention 输出，shape [T, N, D]，与 global_attn 一致。
 * @li global_gate_logits: Global gate 的 Sigmoid 前值，shape [T, N]，2 维。
 * @li local_gate_logits: Local gate 的 Sigmoid 前值，shape [T, N]，与 global_gate_logits 一致。
 *
 * @par Outputs:
 * @li row_data: Row-wise（K 方向，block [1,32]）量化数据，shape [T, N*D]。
 * @li row_scale: Row-wise 每个 [1,32] 分组的 E8M0 缩放因子，两两一组存最后一维，
 *     偶数 pad 补 0，shape [T, ceil(N*D/64), 2]。
 * @li col_data: Col-wise（T 方向，block [32,1]）量化数据，shape [T, N*D]；
 *     dual_axis_flag=false 时为空输出。
 * @li col_scale: Col-wise 每个 [32,1] 分组的 E8M0 缩放因子，偶数 pad 补 0，
 *     shape [ceil(T/64), N*D, 2]；dual_axis_flag=false 时为空输出。
 *
 * @par Attributes:
 * @li dst_type: 可选 int，目标量化类型，取值 FLOAT8_E5M2 / FLOAT8_E4M3FN /
 *     FLOAT4_E2M1 / FLOAT4_E1M2，默认 36（FLOAT8_E4M3FN）。
 * @li round_mode: 可选 string，舍入模式。FP8 仅支持 "rint"；FP4 支持
 *     "rint"/"floor"/"round"。默认 "rint"。
 * @li scale_alg: 可选 int，scale 计算方法。1=cuBLAS，0=OCP；FP4 仅支持 0。默认 1。
 * @li inputAttnLayout: 可选 string，输入 global_attn/local_attn 的排布格式，
 *     当前仅支持 "TND"。默认 "TND"。
 * @li dual_axis_flag: 可选 bool。true=双轴量化（同时输出 row/col 两套结果）；
 *     false=单轴量化（仅输出 row-wise，col_data/col_scale 为空输出）。默认 false。
 *
 * @par Restrictions:
 * @li global_attn / local_attn 必须为 3 维张量且 shape 一致；N 属于 [1,128]，D 取 128 或 256。
 * @li global_gate_logits / local_gate_logits 必须为 2 维张量 [T, N]，数据类型与 attention 输出一致。
 * @li dst_type 为 FP4 时 N*D 必须可被 4 整除，且 scale_alg 必须为 0。
 * @li 默认支持饱和模式。
 *
 * @par Third-party framework compatibility
 * 自定义算子，无对应的 Caffe / ONNX / TensorFlow / PyTorch 算子。
 */
#ifndef OPS_PROTO_DEF_CLAGATEQUANT
#define OPS_PROTO_DEF_CLAGATEQUANT
REG_OP(ClaGateQuant)
    .INPUT(global_attn, TensorType({DT_BF16, DT_FLOAT16}))
    .INPUT(local_attn, TensorType({DT_BF16, DT_FLOAT16}))
    .INPUT(global_gate_logits, TensorType({DT_BF16, DT_FLOAT16}))
    .INPUT(local_gate_logits, TensorType({DT_BF16, DT_FLOAT16}))
    .OUTPUT(row_data, TensorType({DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2}))
    .OUTPUT(row_scale, TensorType({DT_FLOAT8_E8M0}))
    .OUTPUT(col_data, TensorType({DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2}))
    .OUTPUT(col_scale, TensorType({DT_FLOAT8_E8M0}))
    .ATTR(dst_type, Int, 36)
    .ATTR(round_mode, String, "rint")
    .ATTR(scale_alg, Int, 1)
    .ATTR(inputAttnLayout, String, "TND")
    .ATTR(dual_axis_flag, Bool, false)
    .OP_END_FACTORY_REG(ClaGateQuant)
#endif
} // namespace ge

#endif // OPS_OP_PROTO_INC_CLA_GATE_QUANT_H_
