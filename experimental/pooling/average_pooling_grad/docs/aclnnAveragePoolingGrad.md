# aclnnAveragePoolingGrad


## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |

## 功能说明

计算average_pooling函数的梯度。公式为 $dx = dy \times \frac{1}{kernelSize}$，其中 kernelSize 为池化窗口面积（默认值为9，对应3×3池化）。

## 函数原型

每个算子分为[两段式接口](../../../../docs/zh/context/两段式接口.md)，必须先调用"aclnnAveragePoolingGradGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnAveragePoolingGrad"接口执行计算。

```Cpp
aclnnStatus aclnnAveragePoolingGradGetWorkspaceSize(
    const aclTensor* dy,
    aclTensor*       dx,
    int64_t          kernelSize,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor)
```

```Cpp
aclnnStatus aclnnAveragePoolingGrad(
    void            *workspace,
    uint64_t         workspaceSize,
    aclOpExecutor   *executor,
    aclrtStream      stream)
```

## aclnnAveragePoolingGradGetWorkspaceSize

- **参数说明**：

    </style>
    <table class="tg" style="undefined;table-layout: fixed; width: 1547px"><colgroup>
    <col style="width: 217px">
    <col style="width: 120px">
    <col style="width: 280px">
    <col style="width: 350px">
    <col style="width: 200px">
    <col style="width: 115px">
    <col style="width: 120px">
    <col style="width: 145px">
    </colgroup>
    <thead>
      <tr>
        <th class="tg-0pky">参数名</th>
        <th class="tg-0pky">输入/输出</th>
        <th class="tg-0pky">描述</th>
        <th class="tg-0pky">使用说明</th>
        <th class="tg-0pky">数据类型</th>
        <th class="tg-0pky">数据格式</th>
        <th class="tg-0pky">维度(shape)</th>
        <th class="tg-0pky">非连续Tensor</th>
      </tr></thead>
    <tbody>
      <tr>
        <td class="tg-0pky">dy（aclTensor*）</td>
        <td class="tg-0pky">输入</td>
        <td class="tg-0pky">上游梯度输入。</td>
        <td class="tg-0pky">数据类型需为FLOAT / FLOAT16。</td>
        <td class="tg-0pky">FLOAT / FLOAT16</td>
        <td class="tg-0pky">ND</td>
        <td class="tg-0pky">1-8</td>
        <td class="tg-0pky">√</td>
      </tr>
      <tr>
        <td class="tg-0pky">dx（aclTensor*）</td>
        <td class="tg-0pky">输出</td>
        <td class="tg-0pky">梯度计算结果输出。</td>
        <td class="tg-0pky">shape与dy一致。</td>
        <td class="tg-0pky">FLOAT / FLOAT16</td>
        <td class="tg-0pky">ND</td>
        <td class="tg-0pky">1-8</td>
        <td class="tg-0pky">√</td>
      </tr>
      <tr>
        <td class="tg-0pky">kernelSize（int64_t）</td>
        <td class="tg-0pky">输入</td>
        <td class="tg-0pky">池化窗口面积 kH × kW。</td>
        <td class="tg-0pky">默认值为9（3×3池化）。</td>
        <td class="tg-0pky">INT64</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
      </tr>
      <tr>
        <td class="tg-0pky">workspaceSize（uint64_t*）</td>
        <td class="tg-0pky">输出</td>
        <td class="tg-0pky">返回需要在Device侧申请的workspace大小。</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
      </tr>
      <tr>
        <td class="tg-0pky">executor（aclOpExecutor**）</td>
        <td class="tg-0pky">输出</td>
        <td class="tg-0pky">返回op执行器，包含了算子计算流程。</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
      </tr>
    </tbody></table>

- **返回值**：

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn返回码.md)。

## aclnnAveragePoolingGrad

- **参数说明：**

    <table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
      <col style="width: 200px">
      <col style="width: 150px">
      <col style="width: 800px">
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
          <td>在Device侧申请的workspace大小，由第一段接口aclnnAveragePoolingGradGetWorkspaceSize获取。</td>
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
      </tbody>
    </table>

## 约束说明

- 确定性计算：
  - aclnnAveragePoolingGrad默认确定性实现。
