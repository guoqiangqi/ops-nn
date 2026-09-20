**状态**: ❌失败

# hard_sigmoid_grad 最终 diff 定向复审

## 范围与规则

- 源码目录：`/workspace/ops-nn/activation/hard_sigmoid_grad/op_graph/`、`op_host/`、`op_kernel/`
- 设计/spec：`/workspace/LongTailInfo/HardSigmoidGrad/DESIGN.md`、`spec.yaml`
- 适用规则：TOPK 1-7、9、11；cpp-secure 1.1-1.3、2.2、3.1-3.2、5.1-5.3、6.1、7.4-7.5、8.1-8.2；PERF-1 至 PERF-7、PREC-1、PREC-3、TIL-1 至 TIL-3。无 SIMT，排除 D8 纯格式。

## 实际检视文件

- `/workspace/ops-nn/activation/hard_sigmoid_grad/op_graph/hard_sigmoid_grad_graph_infer.cpp`
- `/workspace/ops-nn/activation/hard_sigmoid_grad/op_graph/hard_sigmoid_grad_proto.h`
- `/workspace/ops-nn/activation/hard_sigmoid_grad/op_host/hard_sigmoid_grad_def.cpp`
- `/workspace/ops-nn/activation/hard_sigmoid_grad/op_host/hard_sigmoid_grad_infershape.cpp`
- `/workspace/ops-nn/activation/hard_sigmoid_grad/op_host/arch35/hard_sigmoid_grad_tiling_arch35.cpp`
- `/workspace/ops-nn/activation/hard_sigmoid_grad/op_kernel/hard_sigmoid_grad_apt.cpp`
- `/workspace/ops-nn/activation/hard_sigmoid_grad/op_kernel/arch35/hard_sigmoid_grad.h`
- `/workspace/ops-nn/activation/hard_sigmoid_grad/op_kernel/arch35/hard_sigmoid_grad_tiling_data.h`
- `/workspace/ops-nn/activation/hard_sigmoid_grad/op_kernel/arch35/hard_sigmoid_grad_tiling_key.h`

验证证据：Tiling UT、OpAPI UT、TTK spec/CSV，以及用户提供的 Host 3/3、OpAPI 17/17、Kernel 3/3、binary/package 成功、Ascend950PR TTK 6/6 PASS。

## 结果

| ID | 级别 | 结论 | 位置 |
|---|---|---|---|
| F-001 | FAIL | GE Tiling 只按 `grads` dtype 选择 Kernel，未校验 `input_x` dtype；Graph 注册允许两个输入独立 dtype，直接 GE mixed dtype 路径可能按错误元素宽度解释 `input_x`。 | `/workspace/ops-nn/activation/hard_sigmoid_grad/op_host/arch35/hard_sigmoid_grad_tiling_arch35.cpp:147-153` |
| S-001 | SUSPICIOUS | Graph proto alpha 默认 `0.16666666` 与 OpDef/Host/aclnn 的精确 `1.0f/6.0f` 表示不一致，边界默认值契约需统一或由框架规则明确。 | `/workspace/ops-nn/activation/hard_sigmoid_grad/op_graph/hard_sigmoid_grad_proto.h:43-47` |

F-001 不涉及公开 ACLNN `PromoteType` 兼容；ACLNN 的 promotion/cast 链、逐维 shape、attrs finite/非零校验、Tiling UT、三 dtype/特殊值 TTK 均通过。F-001 需要在 GE Tiling 增加第二输入 dtype 的判空和一致性校验，并补 direct GE mixed dtype 负向 UT。
