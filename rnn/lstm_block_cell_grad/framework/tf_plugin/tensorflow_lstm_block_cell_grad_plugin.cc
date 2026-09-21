/*!
 * \file tensorflow_lstm_block_cell_grad_plugin.cc
 * \brief TensorFlow -> CANN 映射插件. LSTMBlockCellGrad, 直通.
 *
 * 同名认领: 本算子实现 TF 原生算子 tf.raw_ops.LSTMBlockCellGrad, 交付目标
 * 就是认领 TF 图里的 LSTMBlockCellGrad 节点并路由到本算子——
 * REGISTER_CUSTOM_OP("LSTMBlockCellGrad").OriginOpType("LSTMBlockCellGrad").
 * adapter 的白名单按 TF 节点名查表、表按 CANN OpType 生成, TF 节点名与
 * CANN OpType 必须逐字一致——不同名则节点静默留在 CPU 上, 不报错.
 *
 * AutoMappingByOpFn 按位置匹配输入、按名字匹配属性, CANN 侧原型与 TF OpDef
 * 是同一份签名 (16 进 5 出 1 bool attr), 无须 ParseOpToGraphFn 建子图.
 *
 * ⚠ 本文件只 include CANN 的 register/register.h, 不 include 任何 TensorFlow
 * 头. 编译打包不需要机器上装 TensorFlow; 只有造图与运行才需要 TF.
 *
 * ⚠ 扩展名 .cc 是构建强制的, 不是风格选择. framework/tf_plugin/CMakeLists.txt
 * 里的 glob 只收 tf_plugin 目录下的 .cc——改成 .cpp 会被静默漏掉: 构建照样
 * RC=0, 包照样装得上, 只是插件不在里面, 症状是「TF 图节点无人认领」.
 */

#include "register/register.h"

namespace domi {

REGISTER_CUSTOM_OP("LSTMBlockCellGrad")
    .FrameworkType(TENSORFLOW)
    .OriginOpType("LSTMBlockCellGrad")
    .ParseParamsByOperatorFn(AutoMappingByOpFn);

} // namespace domi
