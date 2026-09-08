# TurboquantCompress

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     ×    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：把MLA的KV latent按token压缩成TurboQuant 4bit slot。对每个token先求L2范数并做归一化，再把归一化后的每个元素量化到16个码本中心里最近的一个，得到的4bit索引按维度顺序两两打包进一个字节。`output_mode=0`时存储原始L2范数并保持原320字节布局；`output_mode=1`时存储码本范数修正后的scale并输出258字节紧凑布局。

  输入`latent`要求是**已经完成量化基旋转（signed Hadamard）且未归一化**的张量。旋转矩阵本身正交，因此旋转前后的L2范数一致，算子内部重新计算范数不会引入额外误差。

- 计算公式：

  $$
  norm_i = \sqrt{\sum_{d} latent_{i,d}^2 + \epsilon}, \quad \epsilon = 10^{-16}
  $$

  $$
  u_{i,d} = latent_{i,d} \times \frac{1}{norm_i}
  $$

  $$
  nibble_{i,d} = \sum_{b=0}^{14} \left[ u_{i,d} \ge \frac{centroids_b + centroids_{b+1}}{2} \right]
  $$

  $$
  slot_{i,k} = nibble_{i,2k}\ |\ (nibble_{i,2k+1} \ll 4), \quad 0 \le k < headDim/2
  $$

  `output_mode=1`额外计算：

  $$
  correctedScale_i = \frac{norm_i}
  {\sqrt{\sum_d centroids_{nibble_{i,d}}^2 + \epsilon}}
  $$

  由于`centroids`升序排列，相邻中心的中点构成15个单调递增的边界，统计`u`超过了多少个边界即等价于取最近的码本中心下标。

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
      <td>latent</td>
      <td>输入</td>
      <td><ul><li>表示待压缩的KV latent，对应公式中的`latent`。shape为[numTokens, headDim]，仅支持2维。</li><li>要求已完成signed Hadamard旋转且未归一化。</li><li>`headDim`当前仅支持512。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>centroids</td>
      <td>输入</td>
      <td><ul><li>表示4bit量化码本，对应公式中的`centroids`。元素总数必须为16。</li><li>必须按升序排列，否则中点边界不单调，量化结果不可预期。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>output_mode</td>
      <td>属性</td>
      <td><ul><li>输出slot模式，支持0或1，默认值为0。</li><li>0：原320字节对齐布局，scale为latent的L2范数。</li><li>1：258字节紧凑布局，scale为latent范数除以所选码本向量范数。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>slot</td>
      <td>输出</td>
      <td><ul><li>表示压缩后的slot，对应公式中的`slot`。`output_mode=0`时shape为[numTokens, ceil((headDim / 2 + 2) / 64) * 64]，headDim为512时末维为320；`output_mode=1`时shape为[numTokens, headDim / 2 + 2]，headDim为512时末维为258。</li><li>[0, headDim/2)存放打包后的4bit索引，低位nibble对应偶数维；随后2字节存放float16 scale；模式0的其余字节为0填充。</li></ul></td>
      <td>UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- `latent`的`headDim`当前仅支持512（MLA的kv_lora_rank）。slot布局的推导本身是按`headDim`泛化的，放开其他取值需要先补充硬件验证。
- `centroids`元素总数必须为16：4bit索引与16个码本中心是一一对应关系，取值数量不可配置。
- `centroids`必须升序排列，算子不对其做排序或校验。
- `output_mode`仅支持0和1。默认值0保持既有调用及320字节slot布局不变；模式1须与读取258字节compact corrected slot的融合算子配套使用。
- 归一化与Hadamard旋转的先后顺序不影响结果，但算子只接受旋转之后的张量；旋转矩阵与码本的生成不在本算子范围内。
- 量化索引取"最近的码本中心"，平局（取值恰好落在两个中心的中点上）时取**较大**的索引。
- 归一化后的取值超出码本首末中心的范围时按最近邻饱和到边界桶，不做截断报错。码本按`N(0, 1/headDim)`拟合，输入分布显著偏离时量化误差会增大，但行为是确定的。

### 非有限输入与范数溢出

算子不对非有限输入做特殊处理，其行为由归一化流程自然导出，且是确定的：

| 输入情况 | `slot`中的量化索引 | 存储的float16范数 |
| :--- | :--- | :--- |
| 该token含NaN | 全部为0（NaN参与的比较恒为false） | NaN |
| 该token含+INF或-INF | INF所在维度为0，其余维度为8 | +INF |
| 全部有限，但`\|\|z\|\|`超出float16表示范围（>65504） | 正常量化 | **+INF，幅值不可恢复** |

最后一行是使用时需要注意的：`slot`只用2字节float16存放范数，若输入张量的L2范数超过65504，读取侧无法还原幅值。MLA的KV latent经RMSNorm后范数在1附近，不会触及该边界。

## 实现来源

本算子基于 [TurboQuantCompressLatent](../../experimental/quant/turbo_quant_compress_latent/README.md)
新增为正式目录下的独立算子，沿用其量化算法、两种输出布局及 A2/A3 支持范围。
原 experimental 算子继续保留；新算子使用独立的注册名、Kernel 入口和 ACLNN/PyTorch 接口。
原算子的历史性能数据不作为新接口的实测结果，验证步骤见 [测试指南](tests/TEST_GUIDE.md)。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_turboquant_compress](examples/test_aclnn_turboquant_compress.cpp) | 通过[aclnnTurboquantCompress](docs/aclnnTurboquantCompress.md)接口方式调用TurboquantCompress算子。 |
| PyTorch接口 | [turboquant_compress](torch_extension/turboquant_compress.py) | 通过`torch.ops.cann_ops_nn.turboquant_compress`调用TurboquantCompress算子。 |
| 图模式 | [graph_convert_turboquant_compress](torch_extension/graph_convert_turboquant_compress.py)  | 通过[算子IR](op_graph/turboquant_compress_proto.h)构图方式调用TurboquantCompress算子。         |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| ---- | ---- | ---- | ---- | ---- |
| chen-weipeng12 | 个人开发者 | TurboQuantCompressLatent | 2026/08/04 | TurboquantCompress算子AscendC实现，适配开源仓 |
| chen-weipeng12 | 个人开发者 | TurboquantCompress | 2026/09/08 | 基于实验算子新增正式目录算子，接入独立接口与测试 |
