# aclnnTurboQuantCompressLatent

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/experimental/quant/turbo_quant_compress_latent)

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：不支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas 推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas 训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：把MLA的KV latent按token压缩成TurboQuant 4bit slot。对每个token先求L2范数并归一化，再把归一化后的每个元素量化到16个码本中心里最近的一个，4bit索引按维度顺序两两打包进一个字节，范数以float16紧随其后存放。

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
  out_{i,k} = nibble_{i,2k}\ |\ (nibble_{i,2k+1} \ll 4), \quad 0 \le k < headDim/2
  $$

## 函数原型

每个算子分为[两段式接口](../../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnTurboQuantCompressLatentGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnTurboQuantCompressLatent”接口执行计算。

```Cpp
aclnnStatus aclnnTurboQuantCompressLatentGetWorkspaceSize(
  const aclTensor   *latent,
  const aclTensor   *centroids,
  const aclTensor   *out,
  uint64_t          *workspaceSize,
  aclOpExecutor    **executor)
```

```Cpp
aclnnStatus aclnnTurboQuantCompressLatent(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnTurboQuantCompressLatentGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 170px">
  <col style="width: 120px">
  <col style="width: 271px">
  <col style="width: 330px">
  <col style="width: 223px">
  <col style="width: 101px">
  <col style="width: 190px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>latent（aclTensor*）</td>
      <td>输入</td>
      <td>表示待压缩的KV latent，对应公式中的`latent`。</td>
      <td>shape为[numTokens, headDim]，要求已完成signed Hadamard旋转且未归一化。headDim当前仅支持512。</td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>centroids（aclTensor*）</td>
      <td>输入</td>
      <td>表示4bit量化码本，对应公式中的`centroids`。</td>
      <td>元素总数必须为16，且必须按升序排列。</td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>out（aclTensor*）</td>
      <td>输出</td>
      <td>表示压缩后的slot，对应公式中的`out`。</td>
      <td>shape为[numTokens, slotSize]，slotSize = ceil((headDim / 2 + 2) / 64) * 64。headDim为512时slotSize为320。</td>
      <td>UINT8</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn_return_code.md)。

  <table style="undefined;table-layout: fixed; width: 1030px"><colgroup>
  <col style="width: 253px">
  <col style="width: 140px">
  <col style="width: 637px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_NULLPTR</td>
      <td rowspan="2">161001</td>
      <td>传入的latent、centroids或out是空指针。</td>
    </tr>
    <tr>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>latent、centroids或out的数据类型不在支持的范围内。</td>
    </tr>
    <tr>
      <td>latent不是2维，或headDim不等于512。</td>
    </tr>
    <tr>
      <td>centroids的元素总数不等于16。</td>
    </tr>
  </tbody></table>

## aclnnTurboQuantCompressLatent

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1030px"><colgroup>
  <col style="width: 253px">
  <col style="width: 130px">
  <col style="width: 647px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace（void*）</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t）</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnTurboQuantCompressLatentGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor*）</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream（aclrtStream）</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- `headDim`当前仅支持512（MLA的kv_lora_rank）。slot布局的推导本身是按`headDim`泛化的，放开其他取值需要先补充硬件验证。
- `centroids`必须升序排列，算子不对其做排序或校验；乱序会导致中点边界不单调，量化结果不可预期。
- 量化索引取最近的码本中心，平局时取较大的索引；归一化后超出码本范围的取值饱和到边界桶。
- 非有限输入的行为由归一化流程自然导出且确定：该token含NaN时全部索引为0、范数存NaN；含±INF时INF所在维度索引为0、其余为8、范数存+INF。
- `slot`只用2字节float16存放范数，若输入的L2范数超过65504，存储的范数为+INF，读取侧无法还原幅值。MLA的KV latent经RMSNorm后范数在1附近，不会触及该边界。

## 调用示例

详见[TurboQuantCompressLatent自定义算子样例说明算子调用章节](../README.md#调用说明)。
