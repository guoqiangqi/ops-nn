# PostLayerNorm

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

- 算子功能：残差相加+LayerNorm融合算子。先按zoomScaleValue对残差输入res_in缩放并与主输入x相加得到r，再沿最后一维计算均值和有偏方差做归一化，最后做gamma/beta仿射变换输出result。

- 计算公式：

$$
r = x + zoomScaleValue \cdot res\_in
$$

$$
mu = \frac{1}{N}\sum_{j=1}^{N} r_{j}
$$

$$
var = \frac{1}{N}\sum_{j=1}^{N} (r_{j} - mu)^{2}
$$

$$
result = gamma \cdot \frac{r - mu}{\sqrt{var + epsilon}} + beta
$$

其中N为x最后一维长度，中间计算全程fp32，epsilon加在开方号内，输出按round-to-nearest-even转回fp16。

- 本算子无aclnn接口，图模式GE为唯一外部可调入口。

## 参数说明

<table><thead>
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
    <td>主输入张量，公式中的x。任意1D~8D，最后一维为归一化维。</td>
    <td>float16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>res_in</td>
    <td>输入</td>
    <td>残差输入张量，公式中的res_in。shape与x逐维相等。</td>
    <td>float16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>gamma</td>
    <td>输入</td>
    <td>归一化缩放系数，公式中的gamma。1D向量，长度等于x最后一维，逐行广播参与仿射计算。</td>
    <td>float16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>beta</td>
    <td>输入</td>
    <td>归一化偏置，公式中的beta。shape与gamma逐维相等，逐行广播参与仿射计算。</td>
    <td>float16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>result</td>
    <td>输出</td>
    <td>输出张量，公式中的result。shape与x相同，dtype与x相同。</td>
    <td>float16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>epsilon</td>
    <td>属性</td>
    <td>方差平滑项，加在开方号内。缺省值1e-5。</td>
    <td>Float</td>
    <td>-</td>
  </tr>
  <tr>
    <td>zoomScaleValue</td>
    <td>属性</td>
    <td>残差缩放系数。缺省值1.0。</td>
    <td>Float</td>
    <td>-</td>
  </tr>
</tbody></table>

## 约束说明

- **数据类型约束**：x、res_in、gamma、beta、result五者dtype相同。原型已声明float16和bfloat16，ascend950实现当前仅支持float16。
- **维度约束**：x维度数取值范围为[1,8]，且每一维必须大于0，空tensor会被tiling校验报错拒绝。
- **shape约束**：
  - x与res_in逐维相等。
  - gamma与beta逐维相等，且长度等于x最后一维。
  - result与x同shape。
- **精度约束**：中间计算全程fp32。fast模式（常规shape）精度为rtol=1e-3、atol=1e-8；slice模式（最后一维过大，约8192及以上时自动切换）精度为rtol=2e-2、atol=2e-2。
- **值域约束**：fp16输入接近最大值65504时，残差相加结果理论溢出±inf，golden与kernel的fp32归约微差在该场景下可能导致RNE舍入边界翻转（详见已知问题与风险）。
- **并行约束**：参与计算的核数不超过64（ascend950）。
- **输出确定性**：相同输入和shape下输出确定。

## 实现说明

本算子基于canndev 910b传统AscendC vec API复用基线迁移而来（非从零SIMT开发）。tiling支持fast/slice双模式自动切换：常规shape走fast模式，整行数据驻留UB计算；最后一维过大（UB放不下整行，约8192及以上）时自动切换slice模式，按列分片迭代计算。

## 已知问题与风险

- fp16大值域场景存在8条信息性禁用用例：输入接近fp16最大值65504、输出理论溢出±inf时，golden与kernel的fp32归约微差在RNE边界翻转，属信息性禁用。
- 原2条非对齐残留精度问题已修复（TTK round4，黑盒166/166）。

## 测试现状

TTK黑盒166/166、白盒有效208/208、网络20/20。

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>图模式调用</td>
    <td><a href="./examples/test_geir_post_layer_norm.cpp">test_geir_post_layer_norm</a></td>
    <td>参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
</tbody>
</table>
