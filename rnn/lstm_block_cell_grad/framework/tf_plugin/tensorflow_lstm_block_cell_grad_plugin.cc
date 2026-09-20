/*!
 * \file tensorflow_lstm_block_cell_grad_plugin.cc
 * \brief TensorFlow -> CANN 映射插件. LSTMBlockCellGrad, 直通.
 *
 * 同名认领（本算子与 RNN 范式范例的关键差异）
 * ------------------------------------------------
 * LstmBlockCellGrad 是 TF 原生算子 `tf.raw_ops.LSTMBlockCellGrad` 的 NPU 实现,
 * 交付目标就是认领 TF 图里的 `LSTMBlockCellGrad` 节点并路由到本算子
 * (REQUIREMENTS §5.9 / §8.1, 裁定 3)——与范例「另名并存、不劫持原生」不同,
 * 本算子刻意同名:
 *
 *   REGISTER_CUSTOM_OP("LSTMBlockCellGrad").OriginOpType("LSTMBlockCellGrad")
 *
 * ⚠ adapter 的白名单是按 TF 节点名查表的, 而那份表由工具链按 CANN OpType 生成.
 * (tf_adapter/util/npu_ops_identifier.cc 读 npu_supported_ops.json;
 *  om_partition_subgraphs_pass.cc 用 node->type_string() 去查.)
 * TF 节点名 (`LSTMBlockCellGrad`, TF OpDef REGISTER_OP 字面名) 与 CANN OpType
 * 必须逐字一致——不同名则节点静默留在 CPU 上, 不报错. 因此本包的
 * REG_OP/OP_ADD 注册名也是 `LSTMBlockCellGrad` (docs/LstmBlockCellGrad/
 * develop/proto.md「参考源接口裁定」), 仅 vendor 目录名用工作流展示名
 * `LstmBlockCellGrad` (vendors/LstmBlockCellGrad/).
 *
 * 为什么 AutoMappingByOpFn 就够
 * -----------------------------
 * 它按位置匹配输入、按名字匹配属性. CANN 侧原型与 TF OpDef 是同一份签名
 * (16 进 5 出 1 bool attr, REQUIREMENTS §3.3 逐字实录), 无须 ParseOpToGraphFn
 * 建子图. TF 侧 use_peephole 在 OpDef 中必填 (无默认值), 图节点上恒存在,
 * AutoMappingByOpFn 原样搬入; CANN OpDef 侧声明 OPTIONAL 默认 false
 * (Interface.md「Attrs」, 裁定 10).
 *
 * ⚠ 本文件只 include CANN 的 register/register.h, 不 include 任何 TensorFlow
 * 头. 编译打包不需要机器上装 TensorFlow; 只有造图与运行才需要 TF.
 *
 * ⚠⚠ 扩展名 .cc 是构建强制的, 不是风格选择. framework/tf_plugin/CMakeLists.txt
 * 里的 glob 只收 tf_plugin 目录下的 .cc——改成 .cpp 会被静默漏掉: 构建照样
 * RC=0, 包照样装得上, 只是插件不在里面, 症状是「TF 图节点无人认领」.
 */

#include "register/register.h"

namespace domi {

// TF 节点名与 CANN OpType 逐字同名 (LSTMBlockCellGrad): adapter 白名单按 TF
// 节点名查表、表按 CANN OpType 生成——不同名则节点静默留在 CPU、不报错,
// 故必须同名.
REGISTER_CUSTOM_OP("LSTMBlockCellGrad")
    .FrameworkType(TENSORFLOW)
    .OriginOpType("LSTMBlockCellGrad")
    .ParseParamsByOperatorFn(AutoMappingByOpFn);

} // namespace domi
