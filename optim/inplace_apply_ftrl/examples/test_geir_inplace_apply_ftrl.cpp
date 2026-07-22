/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * GEIR InplaceApplyFtrl 图模式三输出调用示例
 *
 * 本示例演示如何在 GEIR 图模式中使用 InplaceApplyFtrl 算子的三显式输出：
 * - var_out, accum_out, linear_out 均为显式输出
 * - 图编译器决定是否复用输入 buffer（算子侧不感知）
 */

#include <iostream>
#include <vector>
#include "ge/ge_api.h"
#include "graph/graph.h"
#include "graph/types.h"
#include "graph/tensor.h"
#include "graph/attr_value.h"
#include "graph/op_desc.h"

using namespace ge;

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "GEIR InplaceApplyFtrl 图模式三输出示例" << std::endl;
    std::cout << "========================================" << std::endl;

    // 1. 创建 Graph
    Graph graph("InplaceApplyFtrlGraph");

    // 2. 定义输入 shape 和 dtype
    std::vector<int64_t> mainShape = {2, 3};  // var/accum/linear/grad 同形
    std::vector<int64_t> scalarShape = {1};   // lr/l1/l2/lr_power 为 1-element Tensor
    DataType dtype = DT_FLOAT;

    // 3. 创建输入节点（Data 算子）
    auto varData    = op::Data("var_input");
    auto accumData  = op::Data("accum_input");
    auto linearData = op::Data("linear_input");
    auto gradData   = op::Data("grad_input");
    auto lrData     = op::Data("lr_input");
    auto l1Data     = op::Data("l1_input");
    auto l2Data     = op::Data("l2_input");
    auto lrPowerData= op::Data("lr_power_input");

    // 设置输入 shape 和 dtype
    TensorDesc varDesc(Shape(mainShape), FORMAT_ND, dtype);
    TensorDesc accumDesc(Shape(mainShape), FORMAT_ND, dtype);
    TensorDesc linearDesc(Shape(mainShape), FORMAT_ND, dtype);
    TensorDesc gradDesc(Shape(mainShape), FORMAT_ND, dtype);
    TensorDesc scalarDesc(Shape(scalarShape), FORMAT_ND, dtype);

    varData.update_input_desc_x(varDesc);
    varData.update_output_desc_y(varDesc);
    accumData.update_input_desc_x(accumDesc);
    accumData.update_output_desc_y(accumDesc);
    linearData.update_input_desc_x(linearDesc);
    linearData.update_output_desc_y(linearDesc);
    gradData.update_input_desc_x(gradDesc);
    gradData.update_output_desc_y(gradDesc);

    lrData.update_input_desc_x(scalarDesc);
    lrData.update_output_desc_y(scalarDesc);
    l1Data.update_input_desc_x(scalarDesc);
    l1Data.update_output_desc_y(scalarDesc);
    l2Data.update_input_desc_x(scalarDesc);
    l2Data.update_output_desc_y(scalarDesc);
    lrPowerData.update_input_desc_x(scalarDesc);
    lrPowerData.update_output_desc_y(scalarDesc);

    // 4. 创建 InplaceApplyFtrl 算子节点
    auto ftrlOp = op::InplaceApplyFtrl("inplace_apply_ftrl_op")
        .set_input_var(varData)
        .set_input_accum(accumData)
        .set_input_linear(linearData)
        .set_input_grad(gradData)
        .set_input_lr(lrData)
        .set_input_l1(l1Data)
        .set_input_l2(l2Data)
        .set_input_lr_power(lrPowerData)
        .set_attr_use_locking(false)                 // 仅支持 false
        .set_attr_multiply_linear_by_lr(false);      // 标准路径

    // 设置输出 desc（三显式输出，shape/dtype 与对应输入一致）
    ftrlOp.update_output_desc_var_out(varDesc);
    ftrlOp.update_output_desc_accum_out(accumDesc);
    ftrlOp.update_output_desc_linear_out(linearDesc);

    std::cout << "\n[Graph] Created InplaceApplyFtrl op with 3 explicit outputs:" << std::endl;
    std::cout << "  Inputs:  var, accum, linear, grad (shape=[2,3], float32)" << std::endl;
    std::cout << "           lr, l1, l2, lr_power (shape=[1], float32)" << std::endl;
    std::cout << "  Outputs: var_out, accum_out, linear_out (shape=[2,3], float32)" << std::endl;
    std::cout << "  Attrs:   use_locking=false, multiply_linear_by_lr=false" << std::endl;

    // 5. 创建输出节点（NetOutput 算子，标记图输出）
    auto netOutput = op::NetOutput("net_output")
        .set_input_x({ftrlOp.output_var_out, ftrlOp.output_accum_out, ftrlOp.output_linear_out});

    // 6. 添加节点到图
    std::vector<Operator> inputs = {
        varData, accumData, linearData, gradData,
        lrData, l1Data, l2Data, lrPowerData
    };
    std::vector<Operator> outputs = {netOutput};

    graph.SetInputs(inputs).SetOutputs(outputs);

    std::cout << "\n[Graph] Graph structure:" << std::endl;
    std::cout << "  Data(var/accum/linear/grad/lr/l1/l2/lr_power)" << std::endl;
    std::cout << "    └─> InplaceApplyFtrl" << std::endl;
    std::cout << "          ├─> var_out    (output 0)" << std::endl;
    std::cout << "          ├─> accum_out  (output 1)" << std::endl;
    std::cout << "          └─> linear_out (output 2)" << std::endl;
    std::cout << "              └─> NetOutput" << std::endl;

    // 7. 编译图（实际部署时调用 GE Session compile/run）
    std::cout << "\n[Graph] Graph construction completed." << std::endl;
    std::cout << "  三输出均为显式端口，图编译器决定是否复用 buffer（算子侧不感知）" << std::endl;
    std::cout << "  InplaceApplyFtrl proto 声明：8 输入 / 3 输出（var/accum/linear 均 inplace alias）" << std::endl;

    // 8. 示例代码说明
    std::cout << "\n========================================" << std::endl;
    std::cout << "GEIR 图模式集成要点:" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "1. proto 定义（op_graph/inplace_apply_ftrl_proto.h）：" << std::endl;
    std::cout << "   REG_OP(InplaceApplyFtrl)" << std::endl;
    std::cout << "     .INPUT(var, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))" << std::endl;
    std::cout << "     .INPUT(accum, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))" << std::endl;
    std::cout << "     .INPUT(linear, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))" << std::endl;
    std::cout << "     .INPUT(grad, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))" << std::endl;
    std::cout << "     .INPUT(lr, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))" << std::endl;
    std::cout << "     .INPUT(l1, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))" << std::endl;
    std::cout << "     .INPUT(l2, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))" << std::endl;
    std::cout << "     .INPUT(lr_power, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))" << std::endl;
    std::cout << "     .OUTPUT(var_out, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))" << std::endl;
    std::cout << "     .OUTPUT(accum_out, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))" << std::endl;
    std::cout << "     .OUTPUT(linear_out, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))" << std::endl;
    std::cout << "     .ATTR(use_locking, Bool, false)" << std::endl;
    std::cout << "     .ATTR(multiply_linear_by_lr, Bool, false)" << std::endl;
    std::cout << "     .OP_END_FACTORY_REG(InplaceApplyFtrl)" << std::endl;

    std::cout << "\n2. OpDef 定义（op_host/inplace_apply_ftrl_def.cpp）：" << std::endl;
    std::cout << "   - 声明三输出：var_out / accum_out / linear_out" << std::endl;
    std::cout << "   - SetShapeFromDef() 标记 var/accum/linear 输出 shape 与输入一致" << std::endl;
    std::cout << "   - SetDtypeFromDef() 标记三输出 dtype 与对应输入一致" << std::endl;

    std::cout << "\n3. InferShape（op_host/inplace_apply_ftrl_infershape.cpp）：" << std::endl;
    std::cout << "   - 三输出 shape 推导：var_out.shape = var.shape（accum/linear 同理）" << std::endl;
    std::cout << "   - 三输出 dtype 推导：var_out.dtype = var.dtype" << std::endl;
    std::cout << "   - 校验：四主张量（var/accum/linear/grad）shape 严格一致" << std::endl;
    std::cout << "   - 校验：lr/l1/l2/lr_power 为 1-element Tensor（shape=[1]）" << std::endl;

    std::cout << "\n4. TensorFlow 映射（tf_plugin/）：" << std::endl;
    std::cout << "   - TF ApplyFtrl → InplaceApplyFtrl(multiply_linear_by_lr=false)" << std::endl;
    std::cout << "   - TF ResourceApplyFtrl → InplaceApplyFtrl(multiply_linear_by_lr=false)" << std::endl;
    std::cout << "   - TF ApplyFtrlMultiplyLinearByLr → InplaceApplyFtrl(multiply_linear_by_lr=true)" << std::endl;

    std::cout << "\n========================================" << std::endl;
    std::cout << "GEIR 图模式示例构建完成" << std::endl;
    std::cout << "========================================" << std::endl;

    return 0;
}
