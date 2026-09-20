# GeluV2

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | √ |
| <term>Atlas 训练系列产品</term> | √ |

## 功能说明

- 算子功能：高斯误差线性单元（GELU）激活函数。
- 计算公式：

  - approximate="none"（默认，erf 精确计算）：

    $$
    y = x \times \Phi(x) = 0.5 \times x \times (1 + erf(x \div \sqrt{2}))
    $$

  - approximate="tanh"（tanh 近似计算）：

    $$
    y = 0.5 \times x \times (1 + tanh(x \times \sqrt{2 \div \pi}))
    $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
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
      <td>x</td>
      <td>输入</td>
      <td>公式中的输入x。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>approximate</td>
      <td>可选属性</td>
      <td><ul><li>gelu 计算模式："none" 为 erf 精确计算，"tanh" 为 tanh 近似计算。</li><li>默认值为"none"。</li></ul></td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>公式中的输出y，shape与输入x一致。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :---------------- | :---------------- | :---------------- |
| aclnn调用 | [test_aclnn_gelu_v2](examples/test_aclnn_gelu_v2.cpp) | 通过 aclnn 接口调用 GeluV2 算子。 |

## 参考资源

- [aclnnGeluV2 接口文档](docs/aclnnGeluV2.md)
- [GeluV2ONNXFusionPass 融合规则说明](docs/GeluV2ONNXFusionPass.md)：图模式下将 onnx 导出的 gelu 公式子图融合为单个 GeluV2 算子。

如您想要贡献该算子的 AscendC 实现，请参考[贡献流程](../../CONTRIBUTING.md)。
