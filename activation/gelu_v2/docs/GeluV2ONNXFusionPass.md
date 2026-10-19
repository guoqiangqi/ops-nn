# GeluV2ONNXFusionPass

## 融合模式

该融合将小算子组合融合成单个 GeluV2 算子。erf 场景支持 3 种拓扑（RealDiv + 0.5 常量两种位置、TrueDiv），每种按 Add/Mul 输入顺序展开 8 个变体共 24 个模式；tanh 场景匹配内核计算的完整近似公式，按 κ/β/1.0 常量位置 × 0.5 常量族 × 外部乘法顺序展开 64 个变体，合计 88 个模式，覆盖可交换算子的各种导出顺序。

计算公式：

- erf 场景（approximate="none"）：

  $$
  gelu(x) = 0.5 \times x \times (1 + erf(x \div \sqrt{2}))
  $$

- tanh 场景（approximate="tanh"，与内核一致的完整近似）：

  $$
  gelu(x) = 0.5 \times x \times (1 + tanh(\sqrt{2 \div \pi} \times (x + 0.044715 \times x^3)))
  $$

### erf 场景（approximate="none"）

场景一：div 节点为 RealDiv（除法形式），0.5 常量先与 x 相乘：

![](../../../docs/zh/figures/gelu_v2_onnx_fusion_pass_erf_1.png)

场景二：div 节点为 RealDiv（除法形式），0.5 常量位于末级 Mul：

![](../../../docs/zh/figures/gelu_v2_onnx_fusion_pass_erf_2.png)

场景三：div 节点为 Mul（等价除法 TrueDiv），0.5 常量先与 x 相乘：

![](../../../docs/zh/figures/gelu_v2_onnx_fusion_pass_erf_3.png)

### tanh 场景（approximate="tanh"）

场景四：完整近似公式，内层链为 `Mul(x,x) → Mul(·,x) → Mul(·,κ) → Add(x,·) → Mul(β,·) → Tanh`，外部与 erf 场景相同的 0.5 乘法链（0.5 常量位置与输入顺序按 64 个变体枚举）。下图为 PyTorch 导出规范形（κ/β/1.0 常量在第一输入、0.5 在 mul0），常量标注在连接线上：

![](../../../docs/zh/figures/gelu_v2_onnx_fusion_pass_tanh.png)

## 使用约束

- 数据类型约束：
  - 输入 x 支持 FLOAT16、FLOAT32、BFLOAT16。
  - 公式常量（erf 的 div 常量、tanh 的 κ/β 常量、1.0、0.5）必须是 FLOAT16 或 FLOAT32 标量。

- 常量取值约束：
  - erf div 常量按场景匹配（FLOAT32 容差 0.00001，FLOAT16 容差 0.001）：

    | 场景 | RealDiv（除法形式） | TrueDiv（Mul 形式） |
    | ---- | ---- | ---- |
    | erf（approximate="none"） | 1.41421356（√2） | 0.70710678（1/√2） |

  - tanh 内层常量：β = 0.79788456（√(2/π)，容差同上）、κ = 0.044715（容差 0.0001）。

  - Add 常量必须等于 1.0，Mul 常量必须等于 0.5。

- 拓扑约束：
  - 中间节点的输出只能被子图内的下一个节点消费；任一中间结果被子图外的节点复用时跳过融合（tanh 场景中间节点为 8 个：squareMul/cubeMul/kappaMul/innerAdd/betaMul/Tanh/add/mul0）。
  - erf div 节点要求 x 位于第一个输入、常量位于第二个输入；TrueDiv（Mul 形式）场景下 x 不能是标量。
  - tanh 内层链固定：`squareMul=Mul(x,x)`、`cubeMul=Mul(squareMul,x)`（左结合）、内层 Add（innerAdd）为 `Add(x, κx³)`（读序）；κ/β/1.0 常量位置与外部乘法顺序不限。
  - erf 的 Add/Mul 节点常量输入位置不限（支持两种导出顺序）。

- 支持动态 shape 场景，输出 shape 与输入 x 一致。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->
