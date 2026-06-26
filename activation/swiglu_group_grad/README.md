# SwigluGroupGrad

## 贡献说明

| 贡献者      | 贡献算子 | 贡献时间       | 贡献内容     |
|----------|------|------------|----------|
| CANN-BOT SIMT | swiglu_group_grad | 2026/06/26 | 新增swiglu_group_grad算子 |

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                     |     √    |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>    |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>    |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                               |    ×     |
| <term>Atlas 训练系列产品</term>                               |    ×     |

## 功能说明

- 算子功能：完成 SwiGLU（Swish-Gated Linear Unit）激活函数的反向梯度计算，专用于 MoE（Mixture of Experts）FFN 层的反向传播。从上游梯度 gradY 和前向输入 x 重算 clamp mask 与 sigmoid，输出输入梯度 gradX 与可选的权重梯度 gradWeight。

- 计算公式：

$$
\tilde{g} = \min(c, g), \quad \tilde{u} = \text{clip}(u, -c, c)
$$

$$
s = \sigma(\tilde{g}), \quad f = \tilde{g} \cdot s
$$

$$
\text{silu}'(\tilde{g}) = s + f - f \cdot s
$$

$$
dg = \text{gradY} \cdot \text{silu}'(\tilde{g}) \cdot \tilde{u} \cdot w_t \cdot m_g \cdot m_r
$$

$$
du = \text{gradY} \cdot f \cdot w_t \cdot m_u \cdot m_r
$$

$$
\text{gradX} = [dg, du]
$$

$$
\text{gradWeight} = \sum(\text{gradY} \cdot y_{\text{origin}}) \text{ along hidden}
$$

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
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
      <td>上游梯度，shape (T, H) 或 [B, S, H]</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>前向输入，包含 gate 和 up 分支，shape (T, 2H) 或 [B, S, 2H]</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>输入（可选）</td>
      <td>MoE top-k 路由权重，shape (T, 1) 或 [B, S, 1]</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y_origin</td>
      <td>输入（可选）</td>
      <td>前向输出 y，shape (T, H) 或 [B, S, H]</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>group_index</td>
      <td>输入（可选）</td>
      <td>各分组 token 数量索引，shape (G,)</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_x</td>
      <td>输出</td>
      <td>x 的梯度，shape 与 x 一致</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_weight</td>
      <td>输出（可选）</td>
      <td>weight 的梯度，shape (T, 1) 或 [B, S, 1]</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>clamp_limit</td>
      <td>属性</td>
      <td>截断门限标量 c，0 表示不 clamp</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- gradY、x、yOrigin、gradX 四者 dtype 必须一致（BF16/FP16/FP32）
- weight 和 gradWeight 固定为 FP32
- groupIndex 固定为 INT64
- x 的最后一维必须为偶数
- clampLimit = 0 时等价于不 clamp（c = +∞）
- 支持空 tensor（T=0 时 kernel 不执行，输出空 tensor）
- 支持非连续 tensor（aclnn 层做 Contiguous 转换）

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>aclnn调用</td>
    <td><a href="./examples/test_aclnn_swiglu_group_grad.cpp">test_aclnn_swiglu_group_grad</a></td>
    <td rowspan="2">参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
  <tr>
    <td>图模式调用</td>
    <td><a href="./examples/test_geir_swiglu_group_grad.cpp">test_geir_swiglu_group_grad</a></td>
  </tr>
</tbody>
</table>
