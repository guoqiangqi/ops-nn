# SoftplusV2Grad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：[aclnnSoftplus](../softplus_v2/docs/aclnnSoftplus.md)的反向传播，根据前向输入self和上游梯度gradOutput，计算对前向输入的梯度gradInput。

- 计算公式：

  $$
  gradInput = gradOutput \cdot \begin{cases}
  \dfrac{1}{1+e^{(-\beta \cdot self)}}, & \beta \cdot self \le threshold \\
  1, & \beta \cdot self > threshold
  \end{cases}
  $$

  当 $\beta \cdot self > threshold$ 时梯度退化为1.0（即 $gradInput = gradOutput$），避免 $exp$ 溢出，保证数值稳定性。

## 参数说明

<table style="undefined;table-layout: fixed; width: 900px"><colgroup>
  <col style="width: 140px">
  <col style="width: 120px">
  <col style="width: 280px">
  <col style="width: 200px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>input_gradients</td>
      <td>输入</td>
      <td>上游梯度张量，公式中的gradOutput，支持0D~8D，与input_features同dtype、满足broadcast关系。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input_features</td>
      <td>输入</td>
      <td>前向传播的原始输入张量，公式中的self，支持0D~8D，与input_gradients同dtype、满足broadcast关系。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>可选属性</td>
beta/threshold支持可转换为FLOAT的值，包括±Inf和NaN；不额外进行有限值拦截。特殊值按ATen分支及IEEE计算行为执行，允许输出Inf/NaN；已验证kernel96条和ACLNN101条。
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>threshold</td>
      <td>可选属性</td>
beta/threshold支持可转换为FLOAT的值，包括±Inf和NaN；不额外进行有限值拦截。特殊值按ATen分支及IEEE计算行为执行，允许输出Inf/NaN；已验证kernel96条和ACLNN101条。
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>output_backprops</td>
      <td>输出</td>
      <td>对前向输入的梯度，公式中的gradInput，shape为input_gradients与input_features的broadcast结果，dtype与两输入相同。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- input_gradients和input_features的dtype必须一致，不支持混合精度。
- input_gradients和input_features满足broadcast关系，output_backprops的shape为两者的broadcast结果（aclnn接口要求gradOutput、self、gradInput三者shape相同，不支持广播）。
- beta和threshold为Host侧标量属性，非Tensor。
beta/threshold支持可转换为FLOAT的值，包括±Inf和NaN；不额外进行有限值拦截。特殊值按ATen分支及IEEE计算行为执行，允许输出Inf/NaN；已验证kernel96条和ACLNN101条。
- CANN9.3.0（20261021）已验证动态Shape(-1)和未知Rank(-2)：22条显式dyn_input_shapes用例中20条执行通过，2条广播冲突由InferShape4Broadcast明确拒绝。验证范围见geir_dynamic_compatibility.csv；旧CANN9.2.0的不支持结论仅适用于历史环境。
- CANN9.3.0（20261021）已验证动态Shape(-1)和未知Rank(-2)：22条显式dyn_input_shapes用例中20条执行通过，2条广播冲突由InferShape4Broadcast明确拒绝。验证范围见geir_dynamic_compatibility.csv；旧CANN9.2.0的不支持结论仅适用于历史环境。
- 默认确定性实现。
- 与Atlas A2系列产品（910b）基线实现的差异（迁移说明）：910b的aclnnSoftplusBackward支持gradOutput/gradInput为DOUBLE、self为整数/布尔类型（内部自动Cast到float计算）；Ascend 950PR&950DT/A3仅支持FLOAT/FLOAT16/BFLOAT16且三张量同dtype，无隐式Cast兜底，上述依赖DOUBLE或整数/布尔self的调用迁移到950后会在第一段接口返回ACLNN_ERR_PARAM_INVALID(161002)，需先完成显式类型转换。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_softplus_v2_grad](./examples/test_aclnn_softplus_v2_grad.cpp) | 通过[aclnnSoftplusBackward](./docs/aclnnSoftplusBackward.md)接口方式调用SoftplusV2Grad算子。    |
| 图模式调用 | [test_geir_softplus_v2_grad](./examples/test_geir_softplus_v2_grad.cpp)   | 通过<a href="op_graph/softplus_v2_grad_proto.h">算子IR</a>构图方式调用SoftplusV2Grad算子。 |

图模式样例的编译与运行：该示例依赖 CANN 编译器头文件（`compiler/include` 下的 `graph.h`、`ge_api.h`、`ge_ir_build.h` 等）与算子 IR 原型头文件（`op_graph/softplus_v2_grad_proto.h`），通过 CMakeLists 链接 `libgraph`、`libge_runner`、`libgraph_base` 构建可执行文件，运行前 `source setenv.bash` 加载算子包，具体步骤与 CMakeLists/run.sh 模板参见[快速算子调用（GE图模式）](../../docs/zh/invocation/quick_op_invocation.md#ge图模式)。

## 支持范围

CANN9.3.0（20261021）已验证动态Shape(-1)和未知Rank(-2)：22条显式dyn_input_shapes用例中20条执行通过，2条广播冲突由InferShape4Broadcast明确拒绝。验证范围见geir_dynamic_compatibility.csv；旧CANN9.2.0的不支持结论仅适用于历史环境。

kernel/GEIR不再额外限制有效rank≤8；保留4/8维执行路径，超过8维使用覆盖当前CANN gert::Shape容量25的路径。ACLNN共享接口仍保留A2原始rank≤8约束，两个通路的支持范围分开判定。

计算采用 gradOutput * exp(beta*self) / (1 + exp(beta*self))，当 beta*self > threshold 时输出gradOutput。极值输入可能产生中间溢出，特殊值行为应结合实际计算路径判断。

### 2026-10-25 当前交付实现
kernel/GEIR不再额外限制有效rank≤8；保留4/8维执行路径，超过8维使用覆盖当前CANN gert::Shape容量25的路径。ACLNN共享接口仍保留A2原始rank≤8约束，两个通路的支持范围分开判定。
beta/threshold支持可转换为FLOAT的值，包括±Inf和NaN；不额外进行有限值拦截。特殊值按ATen分支及IEEE计算行为执行，允许输出Inf/NaN；已验证kernel96条和ACLNN101条。
当前计算使用 z=exp(beta*self)，beta*self>threshold时返回grad，否则按(grad*z)/(1+z)顺序计算；阈值直接构造，不使用t-t生成零。保留FP32中间计算，不做指数钳制。旧稳定公式及017/018优化记录仅为历史版本证据。
用例预期及执行状态见随用例同步的delivery-expectations.csv；历史FAIL保留，专项验收不改写为TTK原始PASS。最终包全量绑定仍待完成。
