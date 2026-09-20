# GeluV2ONNXFusionPass

## 融合模式

该融合将 RealDiv/Mul、Erf/Tanh、Add、Mul 小算子组合融合成单个 GeluV2 算子。共支持 6 种场景（2 种激活类型 × 3 种拓扑），每种场景按 Add/Mul 常量输入位置再展开 8 个模式变体，共 48 个模式，覆盖可交换算子的各种导出顺序。

计算公式：

- erf 场景（approximate="none"）：

  $$
  gelu(x) = 0.5 \times x \times (1 + erf(x \div \sqrt{2}))
  $$

- tanh 场景（approximate="tanh"）：

  $$
  gelu(x) = 0.5 \times x \times (1 + tanh(x \times \sqrt{2 \div \pi}))
  $$

### erf 场景（approximate="none"）

场景一：div 节点为 RealDiv（除法形式），0.5 常量先与 x 相乘：

![](../../../docs/zh/figures/gelu_v2_onnx_fusion_pass_erf_1.png)

场景二：div 节点为 RealDiv（除法形式），0.5 常量位于末级 Mul：

![](../../../docs/zh/figures/gelu_v2_onnx_fusion_pass_erf_2.png)

场景三：div 节点为 Mul（等价除法 TrueDiv），0.5 常量先与 x 相乘：

![](../../../docs/zh/figures/gelu_v2_onnx_fusion_pass_erf_3.png)

### tanh 场景（approximate="tanh"）

场景四：div 节点为 RealDiv（除法形式），0.5 常量先与 x 相乘：

![](../../../docs/zh/figures/gelu_v2_onnx_fusion_pass_tanh_1.png)

场景五：div 节点为 RealDiv（除法形式），0.5 常量位于末级 Mul：

![](../../../docs/zh/figures/gelu_v2_onnx_fusion_pass_tanh_2.png)

场景六：div 节点为 Mul（等价除法 TrueDiv），0.5 常量先与 x 相乘：

![](../../../docs/zh/figures/gelu_v2_onnx_fusion_pass_tanh_3.png)

## 使用约束

- 数据类型约束：
  - 输入 x 支持 FLOAT16、FLOAT32、BFLOAT16。
  - 公式常量（div 常量、1.0、0.5）必须是 FLOAT16 或 FLOAT32 标量。

- 常量取值约束：
  - div 常量按场景匹配（FLOAT32 容差 0.00001，FLOAT16 容差 0.001）：

    | 场景 | RealDiv（除法形式） | TrueDiv（Mul 形式） |
    | ---- | ---- | ---- |
    | erf（approximate="none"） | 1.41421356（√2） | 0.70710678（1/√2） |
    | tanh（approximate="tanh"） | 1.25331414（√(π/2)） | 0.79788456（√(2/π)） |

  - Add 常量必须等于 1.0，Mul 常量必须等于 0.5。

- 拓扑约束：
  - 中间节点（div、act、add、第一个 mul）的输出只能被子图内的下一个节点消费；任一中间结果被子图外的节点复用时跳过融合。
  - div 节点要求 x 位于第一个输入、常量位于第二个输入；TrueDiv（Mul 形式）场景下 x 不能是标量。
  - Add/Mul 节点的常量输入位置不限（支持两种导出顺序）。

- 支持动态 shape 场景，输出 shape 与输入 x 一致。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR/Ascend 950DT
<!-- end id1 -->
