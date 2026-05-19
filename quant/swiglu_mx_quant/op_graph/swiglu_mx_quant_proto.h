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
 * \file swiglu_mx_quant_proto.h
 * \brief SwiGLU激活函数 + 动态块级MX量化融合算子的算子原型声明
 *
 * SwiGLU = Swish(x1) * x2，其中输入沿activate_dim维度均分为x1和x2两部分。
 * MX量化采用OCP（Open Compute Project）Micro Scaling格式，
 * 以32个元素为一个block，共享一个E8M0格式的缩放因子（scale factor）。
 * 本融合算子主要应用于LLM推理中的激活值量化场景。
 */

#ifndef SWIGLU_MX_QUANT_PROTO_H_
#define SWIGLU_MX_QUANT_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {

/**
* @brief 融合算子：SwiGLU激活 + 动态块级MX量化
* 先按activate_dim分割输入，计算SwiGLU激活，再沿axis轴做按块量化。
*
* @par 计算流程:
*   1. 输入x沿activate_dim均分为x1和x2两半
*   2. 计算 SwiGLU(x1, x2) = Swish(x1) * x2
*   3. 沿axis轴以32元素为block粒度计算绝对最大值求指数，计算E8M0缩放因子
*   4. 将FP16/BF16数值缩放到目标格式（FP4或FP8）的表示范围
*
* @par Inputs:
* @li x: 输入张量，类型为float16或bfloat16，activate_dim维度必须为偶数，支持2-7维
* @li group_index: 可选输入，预留参数，int32/int64类型，暂未启用

* @par Attributes:
* @li activate_left: 可选bool，预留参数，SwiGLU激活侧选择。默认false。
* @li activate_dim: 可选int，SwiGLU分割维度，必须为-1或-2。默认-1。
* @li swiglu_mode: 可选int，SwiGLU变体模式。默认0。mode=1时clamp_limit必须>0。
*    mode=0: 标准SwiGLU，沿激活维分割为左右两半
*    mode=1: 奇偶分割变体（预留）
* @li clamp_limit: 可选float，SwiGLU变体的钳位上限。默认7.0。
* @li glu_alpha: 可选float，SwiGLU变体的alpha参数。默认1.702。
* @li glu_bias: 可选float，SwiGLU变体的bias参数。默认1.0。
* @li group_mode: 可选int，group_index模式。0=count模式，1=cumsum模式。默认0。当前仅支持0。
* @li axis: 可选int，做块级量化的轴，必须为-1或-2。默认-1。
* @li dst_type: 可选int，目标量化数据类型。40=FP4_E2M1, 41=FP4_E1M2, 36=FP8_E4M3FN, 35=FP8_E5M2。默认40(FP4_E2M1)。
* @li round_mode: 可选string，量化舍入模式。"rint", "floor", "round"。默认"rint"。
*    FP8时必须是"rint"。
* @li scale_alg: 可选int，缩放因子计算算法。0=OCP标准, 1=cuBLAS风格, 2=RNE。默认0。
*    FP4时必须是0。
* @li max_dtype_value: 可选float，预留参数，scale_alg=2且dst_type=FP4_E1M2时使用。默认0。

* @par Outputs:
* @li y: SwiGLU激活后量化输出张量，shape的activate_dim维度减半，数据类型为FP4/FP8
* @li mxscale: 每个量化块的缩放因子，E8M0格式。
*    shape计算：\n
*    - act_shape = 经SwiGLU后的shape（输入shape activate_dim减半）\n
*    - axis_idx = axis (若axis>=0) 或 axis + rank(act_shape) (若axis<0) \n
*    - mxscale.shape = act_shape \n
*    - mxscale.shape[axis_idx] = ceil(act_shape[axis_idx] / 32) \n
*    - mxscale.shape[-1] = (mxscale.shape[-1] + 1) // 2 (packed存储）\n
*    - mxscale.shape = mxscale.shape + [2] (最后一维展开为实部和虚部)

* @par Constraints:
* @li activate_dim维度必须被2整除（SwiGLU分割需要）
* @li activate_dim和axis必须为最后或倒数第二个维度（-1或-2）
* @li FP4输出时，最后一维必须被4整除（因2个FP4打包为1字节）
* @li FP8输出时，舍入模式仅支持"rint"
* @li FP4输出时，舍入模式支持"rint"/"floor"/"round"

* @par Framework compatibility
* 自定义算子，无对应框架算子。
*/
REG_OP(SwigluMxQuant)
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(group_index, TensorType({DT_INT32, DT_INT64}))
    .OUTPUT(y, TensorType({DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2}))
    .OUTPUT(mxscale, TensorType({DT_FLOAT8_E8M0}))
    .ATTR(activate_dim, Int, -1)
    .ATTR(activate_left, Bool, false)
    .ATTR(swiglu_mode, Int, 0)
    .ATTR(clamp_limit, Float, 7.0f)
    .ATTR(glu_alpha, Float, 1.702f)
    .ATTR(glu_bias, Float, 1.0f)
    .ATTR(group_mode, Int, 0)
    .ATTR(axis, Int, -1)
    .ATTR(dst_type, Int, DT_FLOAT4_E2M1)
    .ATTR(round_mode, String, "rint")
    .ATTR(scale_alg, Int, 0)
    .ATTR(max_dtype_value, Float, 0.0f)
    .OP_END_FACTORY_REG(SwigluMxQuant)

} // namespace ge

#endif // SWIGLU_MX_QUANT_PROTO_H_
