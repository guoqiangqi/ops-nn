/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_conv2d_proto.h
 * \brief FusedConv2d 的 GE IR 声明，给图模式的工具 include。
 *
 * **为什么放在 graph/ 而不是 op_graph/。** cmake 只 glob `op_graph/*_proto*.h`
 * （func.cmake:570 和 :897），glob 到的头会被 merge_proto.py 合并进
 * ops_proto_nn.h（gen_ops_info.cmake:260-268），也就是**会改变构建产物**，而且
 * 和 opbuild 自动生成的 build/autogen/fused_conv2d_proto.h 有双重 REG_OP 注册的
 * 风险。放 graph/ 则对构建完全不可见，纯粹给 examples/ 下的工具 include。
 * 仓里有先例：conv/quant_conv2d/graph/quant_conv2d_proto.h（那个目录里也没有
 * CMakeLists.txt）。
 *
 * **内容必须和 opbuild 生成的那份保持一致**，否则图模式建出来的节点和算子实际
 * 注册的原型不符。来源是 build/autogen/fused_conv2d_proto.h（由
 * op_host/fused_conv2d_def.cpp 生成）。改了 def 文件就要同步这里。
 *
 * guard 名**故意和 autogen 那份完全相同**（FUSED_CONV2D_PROTO_H_）：万一哪天两份
 * 被同一个翻译单元看到，先 include 的那份生效，不会重复注册。
 */
#ifndef FUSED_CONV2D_PROTO_H_
#define FUSED_CONV2D_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(FusedConv2d)
    .INPUT(x, ge::TensorType::ALL())
    .DYNAMIC_INPUT(filters, ge::TensorType::ALL())
    .OPTIONAL_INPUT(bias1, ge::TensorType::ALL())
    .OPTIONAL_INPUT(bias2, ge::TensorType::ALL())
    .OPTIONAL_INPUT(dequant_scale2, ge::TensorType::ALL())
    .OPTIONAL_INPUT(quant_scale1, ge::TensorType::ALL())
    .OPTIONAL_INPUT(quant_scale2, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .ATTR(fixed_shift1, Int, 42)
    .ATTR(fixed_shift2, Int, 42)
    .ATTR(relu1, Bool, true)
    .ATTR(relu2, Bool, true)
    .ATTR(kernel_size, ListInt, {3, 3})
    .ATTR(strides, ListInt, {1, 2})
    .ATTR(pads, ListInt, {1, 1})
    .ATTR(a16w8_shift1, Int, 29)
    .OP_END_FACTORY_REG(FusedConv2d);

}  // namespace ge

#endif  // FUSED_CONV2D_PROTO_H_
