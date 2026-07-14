/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file smooth_l1_loss_grad.h
 * @brief ACLNN L0 API 接口声明 - SmoothL1LossGrad
 *
 * L0 API 是 ACLNN 底层实现，由 L2 API 调用。
 * 职责：平台检查、Kernel 调度（sigma 属性经 OP_ATTR 下发至 kernel/Tiling）。
 */

#ifndef OP_API_INC_LEVEL0_SMOOTH_L1_LOSS_GRAD_H_
#define OP_API_INC_LEVEL0_SMOOTH_L1_LOSS_GRAD_H_

#include "opdev/op_executor.h"

namespace l0op {

// 返回 kernel 计算结果 aclTensor*（AllocTensor 分配的输出，供 L2 ViewCopy 到用户 gradient）。
// sigma 为 float：op 属性注册为 Float（4B），OP_ATTR 按 C++ 变量类型序列化，
//   必须与 def.cpp/proto 的 Float 属性一致（若用 double 则序列化 8B，Tiling GetAttrPointer<float>
//   读低 4B，sigma=1.0 会误读为 0.0）。参考 relu6_d L0 签名。
const aclTensor* SmoothL1LossGrad(const aclTensor* predict, const aclTensor* label,
                                  const aclTensor* dout, float sigma, aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_SMOOTH_L1_LOSS_GRAD_H_
