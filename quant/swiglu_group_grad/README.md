# SwigluGroupGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |    √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |    ×    |
|  <term>Atlas 推理系列产品</term>    |    ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 接口功能：完成 ClampedSwiglu 激活函数的反向梯度计算。从上游梯度 `grad_y` 和前向输入 `x` 重算 clamp mask 与 sigmoid，输出 `grad_x` 与可选 `grad_weight`。

- 梯度公式（开区间约定）：

  前向分解：x 按 hidden 维劈半得到 gate (g) 和 up (u)；可选 clamp 产生 g̃ = min(c, g)、ũ = clip(u, −c, c)；SiLU(g̃) = g̃·σ(g̃)；y = SiLU(g̃)·ũ·w_t。

  <p style="text-align: center">
  SiLU'(g̃) = s + f − f·s （数值改写，避免 ∞·0）
  </p>
  <p style="text-align: center">
  dg = grad_y · SiLU'(g̃) · ũ · w_t · I(g < c) · m_r
  </p>
  <p style="text-align: center">
  du = grad_y · f · w_t · I(−c < u < c) · m_r
  </p>
  <p style="text-align: center">
  grad_weight = Σ(grad_y · y_origin) along hidden dimension
  </p>

  其中 I 为开区间指示函数（边界值时 mask=0），m_r 为 group_index mask，w_t 为 weight 的 broadcast。

  **约束**：weight 和 y_origin 必须同时提供或同时为空；成对提供时计算 grad_weight。

  grad_x 拼回：gradX[..., :H] = dg，gradX[..., H:] = du。

## 参数说明

<table style="undefined;table-layout: fixed; width: 970px"><colgroup>
  <col style="width: 181px">
  <col style="width: 144px">
  <col style="width: 273px">
  <col style="width: 256px">
  <col style="width: 116px">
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
      <td>grad_y</td>
      <td>输入</td>
      <td>上游梯度，shape (T, H) 或 (B, S, H)。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>前向输入，shape (T, 2H) 或 (B, S, 2H)，包含 gate 和 up 分支。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>可选输入</td>
      <td>MoE top-k 路由权重，shape (T, 1) 或 (B, S, 1)，dtype FP32。缺省视作全1。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y_origin</td>
      <td>可选输入</td>
      <td>前向输出 y，shape (T, H) 或 (B, S, H)，dtype 同 grad_y；weight 存在时 y 已乘该权重。weight 提供时必须同时提供。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>group_index</td>
      <td>可选输入</td>
      <td>各分组 token/batch 数量索引，shape (G,)，G > 0，dtype INT64。缺省视作全部行有效。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>clamp_limit</td>
      <td>属性</td>
      <td>截断门限标量 c；缺省 0 表示不 clamp（等价 c=+∞）。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>grad_x</td>
      <td>输出</td>
      <td>x 的梯度，shape (T, 2H) 或 (B, S, 2H)，dtype 同 grad_y。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_weight</td>
      <td>可选输出</td>
      <td>weight 的梯度，shape (T, 1) 或 (B, S, 1)，dtype FP32。仅 weight 和 y_origin 同时提供时计算。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- H > 0
- x.shape[-1] = 2 × H（grad_y.shape[-1]）
- grad_y 与 x 的前导维度必须一致，且二者均为 2D 或 3D Tensor
- weight 和 y_origin 必须同时提供才能计算 grad_weight
- clamp_limit 缺省时禁用 clamp（等价 c = +∞）
- group_index 非空时必须是一维非空 Tensor（G > 0）
- group_index 缺省时所有前导维度展平后的行均为有效行

## 调用说明

| 调用方式  | 样例代码                                                     | 说明                                                         |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| aclnn接口 | [test_aclnn_swiglu_group_grad](./examples/test_aclnn_swiglu_group_grad.cpp) | 通过[aclnnSwigluGroupGrad](./docs/aclnnSwigluGroupGrad.md)调用SwigluGroupGrad算子 |
| 图模式 | [test_geir_swiglu_group_grad](./examples/test_geir_swiglu_group_grad.cpp) | 通过[算子IR](./op_graph/swiglu_group_grad_proto.h)调用SwigluGroupGrad算子 |
| torch接口 | [test_torch_swiglu_group_grad](./examples/test_torch_swiglu_group_grad.py) | 通过`torch.ops.cann_ops_nn.swiglu_group_backward`调用SwigluGroupGrad算子 |
