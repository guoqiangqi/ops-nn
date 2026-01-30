# aclnnDualLevelQuantMatmulWeightNz

## 产品支持情况

| 产品                                                         |  是否支持   |
| :----------------------------------------------------------- |:-------:|
| <term>Ascend 950PR/Ascend 950DT</term>                             |    √    |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×    |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> |    ×    |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×    |
| <term>Atlas 推理系列产品 </term>                             |    ×    |
| <term>Atlas 训练系列产品</term>                              |    ×    |

## 功能说明

- 算子功能：完成二级量化mxfp4的矩阵乘计算
  - <term>Ascend 950PR/Ascend 950DT</term>：推理系列产品，支持矩阵乘二级量化，提升精度。
- 计算公式
  - <term>Ascend 950PR/Ascend 950DT</term>：
      $$
      out =\sum_{i}^{level0GroupSize} x1Levl0Scale @ x2Levl0Scale \sum_{ij}^{level1GroupSize} ((x1Levl1Scale @ x1_{ij})@ (x2Levl1Scale @ x2_{ij})) + bias
      $$
      - x1、x2分别为矩阵计算的左右矩阵，数据类型为FLOAT4_E2M1
      - x1Levl0Scale、x2Levl0Scale一级量化参数，数据类型为FLOAT32
      - x1Levl1Scale、x2Levl1Scale二级量化参数，数据类型为FLOAT8_E8M0
      - bias可选参数，矩阵乘运算后累加的偏置，数据类型为FLOAT32
      - level0GroupSize为一级量化groupsize的大小，仅支持512
      - level1GroupSize为一级量化groupsize的大小，仅支持32

## 算子原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用“aclnnDualLevelQuantMatmulWeightNzGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnDualLevelQuantMatmulWeightNz”接口执行计算。

```c++
aclnnStatus aclnnDualLevelQuantMatmulWeightNzGetWorkspaceSize(
    const aclTensor* x1, 
    const aclTensor* x2, 
    const aclTensor* x1Level0Scale, 
    const aclTensor* x1Level1Scale,
    const aclTensor* x2Level0Scale, 
    const aclTensor* x2Level1Scale, 
    const aclTensor* optionalBias, 
    bool transposeX1,
    bool transposeX2, 
    int64_t level0GroupSize, 
    int64_t level1GroupSize, 
    aclTensor* out, 
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
```

```c++
aclnnStatus aclnnDualLevelQuantMatmulWeightNz(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnDualLevelQuantMatmulWeightNzGetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1554px"><colgroup>
  <col style="width: 248px">
  <col style="width: 121px">
  <col style="width: 170px">
  <col style="width: 397px">
  <col style="width: 220px">
  <col style="width: 115px">
  <col style="width: 138px">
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
        <td>x1(aclTensor*)</td>
        <td>输入</td>
        <td>矩阵乘运算中的左矩阵。</td>
        <td>
          <ul>
            <li>不支持空Tensor。</li>
            <li>仅支持非转置。</li>
          </ul>
        </td>
        <td>FLOAT4_E2M1</td>
        <td>ND</td>
        <td>2</td>
        <td>-</td>
      </tr>
      <tr>
        <td>x2(aclTensor*)</td>
        <td>输入</td>
        <td>矩阵乘运算中的右矩阵。</td>
        <td>
          <ul>
            <li>不支持空Tensor。</li>
            <li>仅支持转置。</li>
          </ul>
        </td>
        <td>FLOAT4_E2M1</td>
        <td>FRACTAL_NZ</td>
        <td>4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>x1Level0Scale(aclTensor*)</td>
        <td>输入</td>
        <td>x1的一级量化参数的缩放因子，对应公式的x1Level0Scale。</td>
        <td>
        <ul>
            <li>不支持空Tensor。</li>
            <li>仅支持非转置。</li>
          </ul>
          </td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>2</td>
        <td>-</td>
      </tr>
      <tr>
        <td>x1Level1Scale(aclTensor*)</td>
        <td>输入</td>
        <td>x1的二级量化参数的缩放因子，对应公式的x1Level1Scale。</td>
        <td>
          <ul>
            <li>不支持空Tensor。</li>
            <li>仅支持非转置。</li>
          </ul>
        </td>
        <td>FLOAT8_E8M0</td>
        <td>ND</td>
        <td>3</td>
        <td>-</td>
      </tr>
      <tr>
        <td>x2Level0Scale(aclTensor*)</td>
        <td>输入</td>
        <td>x2的一级量化参数的缩放因子，对应公式的x2Level0Scale。</td>
        <td>
          <ul>
            <li>不支持空Tensor。</li>
            <li>仅支持非转置。</li>
          </ul>
        </td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>2</td>
        <td>-</td>
      </tr>
      <tr>
        <td>x2Level1Scale(aclTensor*)</td>
        <td>输入</td>
        <td>x2的二级量化参数的缩放因子，对应公式的x2Level1Scale。</td>
        <td>
         <ul>
            <li>不支持空Tensor。</li>
            <li>仅支持转置。</li>
         </ul>
        </td>
        <td>FLOAT8_E8M0</td>
        <td>ND</td>
        <td>3</td>
        <td>-</td>
      </tr>
      <tr>
        <td>optionalBias(aclTensor*)</td>
        <td>可选输入</td>
        <td>矩阵乘运算后累加的偏置，对应公式中的bias。</td>
        <td>
          <ul>
            <li>不支持空Tensor。</li>
          </ul>
        </td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1</td>
        <td>-</td>
      </tr>
      <tr>
        <td>transposeX1(bool)</td>
        <td>输入</td>
        <td>表示x1的输入shape是否转置。</td>
        <td>-</td>
        <td>BOOL</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>transposeX2(bool)</td>
        <td>输入</td>
        <td>表示x2的输入shape是否转置。</td>
        <td>-</td>
        <td>BOOL</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>level0GroupSize(int64_t)</td>
        <td>输入</td>
        <td>一级量化下，对输入x1和x2进行反量化计算的groupSize输入，描述一组反量化参数对应的待反量化数据量在Reduce方向的大小。</td>
        <td>
          <ul>
            <li>一级量化groupsize，仅支持512</li>
          </ul>
        </td>
        <td>INT64</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>level1GroupSize(int64_t)</td>
        <td>输入</td>
        <td>二级量化下，对输入x1和x2进行反量化计算的groupSize输入，描述一组反量化参数对应的待反量化数据量在Reduce方向的大小。</td>
        <td>
          <ul>
            <li>二级量化groupsize，仅支持32</li>
          </ul>
        </td>
        <td>INT64</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out(aclTensor)</td>
        <td>输出</td>
        <td>举证计算的输出out。</td>
        <td>
          <ul>
            <li>不支持空Tensor。</li>
          </ul>
        </td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>2</td>
        <td>✓</td>
      </tr>
      <tr>
        <td>workspaceSize(uint64_t)</td>
        <td>输出</td>
        <td>返回需要在Device侧申请的workspace大小。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td style="white-space: nowrap">executor(aclOpExecutor)</td>
        <td>输出</td>
        <td>返回op执行器，包含了算子计算流程。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
  </tbody></table>

- **返回值**
  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## aclnnDualLevelQuantMatmulWeightNz

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 168px">
  <col style="width: 128px">
  <col style="width: 854px">
  </colgroup>
  <thead>
    <tr>
    <th>参数名</th>
    <th>输入/输出</th>
    <th>描述</th>
    </tr></thead>
  <tbody>
  <tr>
    <td>workspace</td>
    <td>输入</td>
    <td>在Device侧申请的workspace内存地址。</td>
  </tr>
  <tr>
    <td>workspaceSize</td>
    <td>输入</td>
    <td>在Device侧申请的workspace大小，由第一段接口aclnnQuantMatmulV5GetWorkspaceSize获取。</td>
  </tr>
  <tr>
    <td>executor</td>
    <td>输入</td>
    <td>op执行器，包含了算子计算流程。</td>
  </tr>
  <tr>
    <td>stream</td>
    <td>输入</td>
    <td>指定执行任务的Stream。</td>
  </tr>
</tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 确定性计算：
  - <term>Ascend 950PR/Ascend 950DT</term>：aclnnDualLevelQuantMatmulWeightNz默认确定性实现。
- <term>Ascend 950PR/Ascend 950DT</term>：
</style>
<table class="tg" style="undefined;table-layout: fixed; width: 900px"><colgroup>
<col style="width: 60px">
<col style="width: 60px">
<col style="width: 60px">
<col style="width: 60px">
<col style="width: 60px">
<col style="width: 60px">
<col style="width: 60px">
<col style="width: 60px">
<col style="width: 60px">
<col style="width: 60px">
<col style="width: 60px">
<col style="width: 60px">
<col style="width: 60px">
</colgroup>
<thead>
  <tr>
    <th class="tg-i7zr">x1</th>
    <th class="tg-j5n6">x2</th>
    <th class="tg-i7zr">x1Level0Scale</th>
    <th class="tg-i7zr">x1Level1Scale</th>
    <th class="tg-i7zr">x2Level0Scale</th>
    <th class="tg-i7zr">x2Level1Scale</th>
    <th class="tg-i7zr">optionalBias</th>
    <th class="tg-i7zr">level0GroupSize</th>
    <th class="tg-i7zr">level1GroupSize</th>
    <th class="tg-i7zr">out</th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-0lax">FLOAT4_E2M1</td>
    <td class="tg-0pky">FLOAT4_E2M1</td>
    <td class="tg-0lax">FLOAT32</td>
    <td class="tg-0lax">FLOAT_E8M0</td>
    <td class="tg-0lax">FLOAT32</td>
    <td class="tg-0lax">FLOAT_E8M0</td>
    <td class="tg-0lax">FLOAT32/NULL</td>
    <td class="tg-0lax">INT64</td>
    <td class="tg-0lax">INT64</td>
    <td class="tg-0lax">BFLOAT16/FLOAT16</td>
  </tr>
</tbody>
</table>

