# InitEmbeddingHashTable

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
| <term>Ascend 950PR&950DT系列产品</term> |√|
| <term>Atlas A3系列产品</term>    |    ✗     |
| <term>Atlas A2系列产品</term> |    ✗     |
| <term>Atlas 200I/500 A2推理产品</term> |      ✗     |
| <term>Atlas推理系列产品</term> |      ✗     |
| <term>Atlas训练系列产品</term> |      ✗     |

## 功能说明

- 算子功能：初始化hash表。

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
      <td>table_handle</td>
      <td>输入</td>
      <td>输入hash表handle句柄，里面包含了hash表的表头地址等。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>sampled_values</td>
      <td>输入</td>
      <td>外部生成随机数，用于填充value值，initializer_mode为random时生效。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>bucket_size</td>
      <td>输入属性</td>
      <td>hash表桶数量。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>embedding_dim</td>
      <td>输入属性</td>
      <td>hash表桶深度。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>initializer_mode</td>
      <td>输入属性</td>
      <td>支持random（使用sampled_values初始化）和constant（使用constant_value初始化）。</td>
      <td>STRING</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>constant_value</td>
      <td>输入属性</td>
      <td>hash表的初始填充值，initializer_mode为constant时生效。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- table_handle 为只含 1 个元素的 int64 张量，存放 hash 表句柄结构的地址。
- bucket_size、embedding_dim 取值范围 [0, 2^31-1]；bucket_size 为 0 时算子为合法空操作。表总大小（bucket_size × 每桶字节数，每桶字节数为 24 + embedding_dim × 4 向上按 8 对齐）须在设备内存范围内。
- initializer_mode 仅支持 "random" 与 "constant"；random 模式下 sampled_values 元素数必须等于 bucket_size × embedding_dim。
- 输入数据格式仅支持 ND，声明为其它格式的连续张量按 ND 解释。
- 输入/输出 Tensor 须为连续内存的 ND Tensor，不支持非连续 Tensor（原型未声明 AutoContiguous）。
## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 无 | 无 | 无 |
