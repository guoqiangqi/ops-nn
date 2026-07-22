# ONNX Plugin Python 化需求分析

相关开源仓：ops-nn: https://gitcode.com/cann/ops-nn，GE: https://gitcode.com/cann/ge，metadef: https://gitcode.com/cann/metadef。

本文基于 `ops-nn/activation/threshold/framework/threshold_relu_onnx_plugin.cpp` 分析。目标不是改造现有 C++ 插件，而是新增一套 Python 化能力，让开发者可以用 Python 编写 ONNX 到 GE IR 的转换逻辑。

注意ops-nn仓仅是说明当前onnx插件的C++实现而选取的示例说明仓，而并非实际代码开发仓，代码开发主要在GE仓完成

## 1. 目标能力

当前 C++ 文件完成了三件事：

1. 注册 ONNX 原始算子到 GE 目标算子：
   `ThresholdedRelu` 注册为 GE 的 `PartitionedCall`。
2. 解析 ONNX `NodeProto`（一对一）：
   读取 `node.name()` 和 `alpha` 属性，设置到 `ge::Operator`，并注册动态输入输出。
3. 构造 GE 子图（一对多）：
   用 `Data -> Identity -> Threshold -> Mul` 表达 `ThresholdedRelu`，再设置 `Graph` 输入输出。

Python 化后，业务代码期望大致写成（**仅是示例，代码设计不要局限于此**）：

```python
@onnx_plugin.register(
    ge_op="PartitionedCall",
    origin_types=[f"ai.onnx::{v}::ThresholdedRelu" for v in range(10, 19)],
    imply_type="TVM",
)
def thresholded_relu(ctx):
    alpha = ctx.onnx.attr("alpha", default=1.0, dtype="float")

    ctx.dest.set_attr("name", ctx.onnx.name)
    ctx.dest.set_attr("alpha", alpha)
    ctx.dest.set_attr("original_type", "ai.onnx::11::ThresholdedRelu")
    ctx.dest.dynamic_input("x", 1)
    ctx.dest.dynamic_output("y", 1)

    x = ctx.graph.data("data1", index=0)
    identity = ctx.graph.op("Identity", "identity").input("x", x)
    threshold = ctx.graph.op("Threshold", "threshold").input("x", identity).attr("threshold", alpha)
    y = ctx.graph.op("Mul", "mul").input("x1", identity).input("x2", threshold)
    ctx.graph.inputs([x]).outputs([(y, [0])])
```

这里的重点是：Python 层要提供“ONNX node 读取、GE Operator 属性设置、动态 IO 注册、GE 子图构建、插件注册描述”这些能力，而不是让开发者直接接触 C++ 指针和 `REGISTER_CUSTOM_OP`。

## 2. 需要 Python 化的 GE 能力

结合 GE 和 metadef，需要重点分析和补齐以下接口。

| 能力 | GE 侧类/接口 | Python 化要求 |
| --- | --- | --- |
| 插件注册描述 | metadef `inc/external/register/register.h` 中的 `REGISTER_CUSTOM_OP`、`OpRegistrationData` | Python 需能描述 `ge_op`、`origin_types`、`framework=ONNX`、`imply_type`，对应 C++ 的 `FrameworkType`、`OriginOpType`、`ImplyType` |
| 注册表接入 | GE 中 `OpRegistry::Register`，声明见 `inc/graph_metadef/register/op_registry.h`，实现见 `graph_metadef/register/register.cpp` | Python 注册信息最终要进入 GE parser map，使 GE 能按 `ge_op + origin_type` 找到回调 |
| ONNX 输入 | metadef `graph_metadef/proto/onnx/ge_onnx.proto` 生成的 `ge.onnx.NodeProto` | Python 需暴露 `name`、`inputs`、`outputs`、`attr(name, default, dtype)`，隐藏 protobuf 细节 |
| ParseParams 回调 | metadef `ParseParamFunc = Status(const google::protobuf::Message*, ge::Operator&)` | Python 函数需要被 bridge 成 GE 可调用回调，返回 `SUCCESS/FAILED/PARAM_INVALID` |
| ParseOpToGraph 回调 | metadef `ParseOpToGraphFunc = Status(const ge::Operator&, ge::Graph&)` | Python 需要能表达把单个 GE op 展开成 `ge::Graph` 的逻辑 |
| GE Operator 属性 | GE `ge::Operator::SetAttr/GetAttr`，路径 `inc/graph_metadef/external/graph/operator.h` | Python 支持 int、float、bool、str、list、Tensor、DataType 等常见属性类型 |
| 动态输入输出 | `Operator::DynamicInputRegister`、`DynamicOutputRegister` | Python 提供 `ctx.dest.dynamic_input(name, num)`、`dynamic_output(name, num)` |
| TensorDesc 修改 | `Operator::GetInputDesc/GetOutputDesc/UpdateInputDesc/UpdateOutputDesc`，`GeTensorDesc::SetFormat/SetOriginFormat/SetDataType` | MVP 可暂缓；完整能力需支持 format/dtype 修改，例如 MatMul、AntiQuant 类插件 |
| GE 子图构建 | `ge::Graph::SetInputs/SetOutputs`，路径 `inc/graph_metadef/external/graph/graph.h` | Python 提供 graph builder，能创建 `Data/Identity/Threshold/Mul/Const/Cast` 等节点并设置输出 index |
| GE IR op 创建 | C++ 当前通过 `op::Data`、`op::Identity`、`op::Threshold`、`op::Mul` 等生成 | Python 需要统一的 `ctx.graph.op(type, name)` 工厂，不能依赖每个 op 都手写 Python 类 |

**注意**：
当前GE仓已经有了api/python/ge/ge的python模块，上述能力应该尽量使用ge python模块已有的能力，必要时再添加新增python子模块到ge中

## 3. 需要进一步打开的分析点

第一，注册链路怎么接入 Python。  
`REGISTER_CUSTOM_OP` 在 metadef 的 `inc/external/register/register.h` 中定义，本质是构造 `OpRegistrationData` 并通过静态 `OpReceiver` 收集注册数据。GE 当前 `OpRegistry::Register` 存的是 C++ 函数对象。Python 能力需要一个 C++ bridge：GE 仍注册 C++ 回调，回调内部按 `origin_type` 找到 Python 函数并执行。
python的注册考虑使用新的发现机制，比如复用ASCEND_CUSTOM_OPP_PATH（跟SE赵鑫鑫对齐，必要时评审）

第二，Graph builder 的最小集合。  
至少需要 `Data`、`Identity`、`Threshold`、`Mul`、`Graph.SetInputs`、`Graph.SetOutputs`。后续扩展到 `Resize/TopK` 时再补 
`Const`、`Cast`、`Shape`、`Slice`、控制边和 Tensor 常量。
注意：当前实例使用的Graph.SetInputs的构图方式，**推荐使用ES构图的方式**，ES构图简洁且目前已经有python能力，无需对上述接口做封装

第三，列出来本需求需要修改或者新增的python模块和接口的完整集合
基于前面说的分析和补齐的接口进一步确认

第四，Python 对象和 GE C++ 对象的生命周期。  
使用ctypes或者pybind提供python能力，需要注意生命周期的管理


## 4. 计划
预期依次完成如下事项
1. 列出来本需求需要修改或者新增的python模块和接口的完整集合
2. 给出来一个 用 Python 写出的 `ThresholdedRelu` 插件，在 ONNX 解析链路中生成的 GE op 属性、动态 IO 和子图结构最终示例
3. 启动开发

其中1，2 完成之后找我和SE赵鑫鑫对齐，对齐之后再启动开发
