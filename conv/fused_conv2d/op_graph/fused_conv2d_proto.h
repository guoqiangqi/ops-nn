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
 * **为什么必须放在 op_graph/。** atc 走 --framework=5 编 om 时，GE 要在**已加载的
 * .so** 里找到这个算子的 IR，找不到就是
 *     E10501: IR for Op fused_conv2d with optype FusedConv2d is not registered.
 * 而 IR 进包的唯一路径就是 op_graph/*_proto*.h：cmake 在 add_modules_sources()
 * 里 glob 它（func.cmake:570、:897），由 merge_proto.py 合并进 ops_proto_nn.h
 * （gen_ops_info.cmake:260-268）再编进 proto 库。仓里 672 个算子都是这么放的，
 * 这是惯例而不是例外。
 *
 * 这个头原来放在 graph/，理由是「避免和 opbuild 自动生成的
 * build/autogen/fused_conv2d_proto.h 双重 REG_OP 注册」。**那个理由不成立**：
 * autogen 那份只是 opbuild 的副产品，全仓没有任何 cmake 规则编译它
 * （build 树里连 .o 都没有），所以从来不存在双重注册。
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

// 三个 DYNAMIC list 的顺序**就是** IR 序号 0/1/2/3，下游所有按序号取输入的地方
// （infershape、tiling、kernel 入口、onnx 插件）都依赖它。
REG_OP(FusedConv2d)
    .INPUT(x, ge::TensorType::ALL())
    .DYNAMIC_INPUT(filters, ge::TensorType::ALL())
    .DYNAMIC_INPUT(bias, ge::TensorType::ALL())
    .DYNAMIC_INPUT(quant, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .ATTR(fixed_shift, ListInt, {42, 42})
    .ATTR(relu, ListInt, {1, 1})
    // 这三个是 REQUIRED：它们的「缺省值」只是上一版写死的那套，漏传会静默编出
    // 几何全错的 om。先例 conv/quant_conv3d/op_graph/quant_conv3d_proto.h:144。
    .REQUIRED_ATTR(kernel_size, ListInt)
    .REQUIRED_ATTR(strides, ListInt)
    .REQUIRED_ATTR(pads, ListInt)
    .ATTR(a16w8_shift1, Int, 29)
    // 这两个也是 REQUIRED，理由见 def 文件：漏传会分别静默换掉整条通路
    // （out_dtype）和静默多加一次 bias（bias_mask）。顺序必须和 def 一致。
    .REQUIRED_ATTR(out_dtype, Int)
    .REQUIRED_ATTR(bias_mask, Int)
    .OP_END_FACTORY_REG(FusedConv2d);

}  // namespace ge

#endif  // FUSED_CONV2D_PROTO_H_
