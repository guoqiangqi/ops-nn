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
      <td><ul><li>公式中的beta，控制softplus陡峭程度，beta越大越接近ReLU。</li><li>默认值为1.0。</li><li>仅支持有限float值，不支持inf/NaN。</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>threshold</td>
      <td>可选属性</td>
      <td><ul><li>公式中的threshold，数值稳定性阈值，超过后梯度退化为1.0。</li><li>默认值为20.0。</li><li>仅支持有限float值，不支持inf/NaN。</li></ul></td>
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
- beta和threshold仅支持有限float值，不支持inf/NaN。
- 不支持动态Shape（-1）与动态Rank（-2），仅支持静态Shape（编译期确定）。
- GEIR图模式经CANN内置op_proto的SoftplusV2GradInferShape处理（历史遗留），仅支持同shape输入；广播shape场景仅kernel/ACLNN链路支持。
- 默认确定性实现。
- 与Atlas A2系列产品（910b）基线实现的差异（迁移说明）：910b的aclnnSoftplusBackward支持gradOutput/gradInput为DOUBLE、self为整数/布尔类型（内部自动Cast到float计算）；Ascend 950PR&950DT/A3仅支持FLOAT/FLOAT16/BFLOAT16且三张量同dtype，无隐式Cast兜底，上述依赖DOUBLE或整数/布尔self的调用迁移到950后会在第一段接口返回ACLNN_ERR_PARAM_INVALID(161002)，需先完成显式类型转换。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_softplus_v2_grad](./examples/test_aclnn_softplus_v2_grad.cpp) | 通过[aclnnSoftplusBackward](./docs/aclnnSoftplusBackward.md)接口方式调用SoftplusV2Grad算子。    |
| 图模式调用 | [test_geir_softplus_v2_grad](./examples/test_geir_softplus_v2_grad.cpp)   | 通过<a href="op_graph/softplus_v2_grad_proto.h">算子IR</a>构图方式调用SoftplusV2Grad算子。 |

图模式样例的编译与运行：该示例依赖 CANN 编译器头文件（`compiler/include` 下的 `graph.h`、`ge_api.h`、`ge_ir_build.h` 等）与算子 IR 原型头文件（`op_graph/softplus_v2_grad_proto.h`），通过 CMakeLists 链接 `libgraph`、`libge_runner`、`libgraph_base` 构建可执行文件，运行前 `source setenv.bash` 加载算子包，具体步骤与 CMakeLists/run.sh 模板参见[快速算子调用（GE图模式）](../../../docs/zh/invocation/quick_op_invocation.md#ge图模式)。

<!-- delivery-dynamic-policy-20261023 -->
当前交付仅承诺静态 Shape。GEIR 图编译实际使用 CANN 9.2.0 内置 canndev `SoftplusV2GradInferShape`；仓内 InferShape 对 `-1/-2` 的处理不代表该图通路支持。历史 kernel 实值执行通过不能作为动态 Shape/Rank 支持证据。


### 2026-10-23 已确认的 rank 口径
保留现有实现。kernel/GEIR 的 tiling 先删除所有输入和输出共同为 1 的维度，再要求有效 rank≤8；因此可压缩的原始 rank9 属于正常兼容场景，不应作为预期拒绝。不可压缩的有效 rank9 需取得本次 tiling 拒绝证据后归档。ACLNN 还在接口层检查原始 rank≤8，其限制与 kernel/GEIR 分开描述；不能由 kernel 通过推导 ACLNN 通过。历史仅写 rank≤8 的表述须结合本节通路说明理解。本次未修改 rank 实现，单点结果另附 regression。


### 注册标志与当前动态图通路
SoftplusV2Grad 的 DynamicShapeSupportFlag=true 用于启用已有编译包装及预编译任务生成，仓内 infershape 本身具备相应能力；该注册标志不代表当前 canndev 图通路已支持动态shape。当前交付仍不支持动态shape（-1）及动态rank（-2）；后续迁移仓内推导通路后须单独验证再更新支持声明。本次仅修改 DynamicShapeSupportFlag，不联动修改其他注册标志。


## 2026-10-23 评审结论：017/018 极值计算稳定性
用户确认：softplus_v2_grad_kernel_017、softplus_v2_grad_kernel_018 的参考端中间溢出属于本算子算法优化所体现的数值稳定性差异，不认定为算子错误，暂不修改算子算法。
CPU ATen 在当前版本先计算 grad*exp(beta*x)，再除以 1+exp(beta*x)，中间乘积可先溢出；仓内 kernel 使用 grad/(1+exp(-beta*x))，避免该乘积。相同FP32输入的CPU复现已证明该差异发生在转回BF16之前。
本轮 seed=20261023 的完整证据：017 正常数结果相对80位稳定公式正确舍入值最大差1 FP32 ULP；018 全8元素与正确舍入BF16值一致。017 的极小值置零满足现有小值绝对误差规则；本结论不扩大非规格化数支持声明。
原始三方比较器的FAIL及原始数组原样保留；评审结论另列为 ACCEPTED_ALGORITHM_OPTIMIZATION，不能把原始FAIL改写为比较器PASS。未修改golden、全局比较器或容差。本结论仅适用于已核证据的017/018，不自动覆盖其他用例或其他误差。
证据位于 /home/s00947152/LongTail/ops-self-check/board-exec/delivery-audit-20261023-v1/regression/：
sp-flag-extreme-result.csv、dumps-sp-flag/、softplus_v2_grad_kernel_017-decimal80.json、softplus_v2_grad_kernel_018-decimal80.json、softplus-018-cpu-order-proof.json。
匹配CPU版本源码：https://github.com/pytorch/pytorch/blob/e2d141dbde55c2a4370fac5165b0561b6af4798b/aten/src/ATen/native/cpu/Activation.cpp#L1023-L1038
