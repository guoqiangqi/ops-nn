/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lrn_grad_proto.h
 * \brief LRNGrad算子GEIR原型（沿用canndev REG_OP(LRNGrad)接口，950PR使能）
 *
 * 与TensorFlow LRNGrad同名同型同默认值，tf_plugin（common/src/framework/
 * lrn_grad_tf_plugin.cpp，AutoMappingFn + ImplyType::TVM）零转换直传。
 */
#ifndef OPS_NN_NORM_LRN_GRAD_PROTO_H_
#define OPS_NN_NORM_LRN_GRAD_PROTO_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief LRNGrad计算LRN（局部响应归一化）的反向梯度 z = dL/dx。 \n
 * 归一化窗口沿C维（NCHW）滑动，窗口宽 = 2*depth_radius+1。 \n
 *
 * @par Inputs:
 * @li grads: 4D Tensor，上游梯度 dL/dy，类型float16/float32，格式NCHW。 \n
 * @li x: 4D Tensor，LRN前向输入（D的真值源），与grads同形同型。 \n
 * @li y: 4D Tensor，LRN前向输出（参与 y*grads/D 交叉项），与grads同形同型。 \n
 *
 * @par Outputs:
 * @li z: 4D Tensor，反向梯度 dL/dx，与grads同形同型。 \n
 *
 * @par Attributes:
 * @li depth_radius: Int，归一化窗口半径，窗口宽 = 2*depth_radius+1，默认5，
 *     取值范围[0, 48]（kernel能力）。 \n
 * @li bias: Float，分母常数项k，默认1.0，须为正。 \n
 * @li alpha: Float，缩放系数α（TF语义，不除窗口宽），默认1.0，须为正。 \n
 * @li beta: Float，幂指数β，默认0.5，须为正。 \n
 *
 * @par Third-party framework compatibility
 * Compatible with the TensorFlow operator LRNGrad.
 */
REG_OP(LRNGrad)
    .INPUT(grads, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(z, TensorType({DT_FLOAT16, DT_FLOAT}))
    .ATTR(depth_radius, Int, 5)
    .ATTR(bias, Float, 1.0)
    .ATTR(alpha, Float, 1.0)
    .ATTR(beta, Float, 0.5)
    .OP_END_FACTORY_REG(LRNGrad)

} // namespace ge

#endif // OPS_NN_NORM_LRN_GRAD_PROTO_H_
