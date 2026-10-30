# ScatterElementsV2

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                          |    √  |
| <term>Atlas A3系列产品</term>    |    √    |
| <term>Atlas A2系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×   |

## 功能说明

- 算子功能: 将tensor src中的值按指定的轴和方向以及对应的位置关系逐个替换/累加/累乘至tensor self中。

- 示例：
  对于一个3D tensor，self会按照如下的规则进行更新：

  ```bash
  self[index[i][j][k]][j][k] += src[i][j][k] # 如果dim == 0 && reduction == 1
  self[i][index[i][j][k]][k] *= src[i][j][k] # 如果dim == 1 && reduction == 2
  self[i][j][index[i][j][k]] = src[i][j][k]  # 如果dim == 2 && reduction == 0
  ```

  在计算时需要满足以下要求：
  - self、index和src的维度数量必须相同。
  - 对于每一个维度d，有index.size(d) <= src.size(d)的限制。
  - 对于每一个维度d，如果d != dim,有index.size(d) <= self.size(d)的限制。
  - dim的值的大小必须在 [-self的维度数量, self的维度数量-1] 之间。
  - self的维度数应该小于等于8。
  - index中对应维度dim的值的大小必须在[0, self.size(dim)-1]之间。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 310px">
  <col style="width: 212px">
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
      <td>self</td>
      <td>输入</td>
      <td>公式中的`self`，Device侧的aclTensor。</td>
      <td>UINT8、INT8、INT16、INT32、INT64、BOOL、FLOAT16、FLOAT32、DOUBLE、COMPLEX64、COMPLEX128、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>输入</td>
      <td>用来scatter的维度，数据类型为INT64。</td>
      <td>int64_t</td>
      <td>-</td>
    </tr>
    <tr>
      <td>index</td>
      <td>输入</td>
      <td>公式中的`index`，Device侧的aclTensor。</td>
      <td>INT32、INT64。</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>src</td>
      <td>输入</td>
      <td>公式中的`src`，Device侧的aclTensor。</td>
      <td>UINT8、INT8、INT16、INT32、INT64、BOOL、FLOAT16、FLOAT32、DOUBLE、COMPLEX64、COMPLEX128、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>输入</td>
      <td>Host侧的字符串，选择应用的reduction操作。</td>
      <td>string</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>公式中的输出。</td>
      <td>FLOAT、FLOAT16、DOUBLE、BFLOAT16、INT8、INT16、INT32、INT64、UINT8、BOOL</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_scatter](./examples/test_aclnn_scatter.cpp) | 通过[aclnnScatter&aclnnInplaceScatter](./docs/aclnnScatter&aclnnInplaceScatter.md)接口方式调用ScatterElementsV2算子。 |

## ScatterReduce 内部 workspace 优化

A2/A3 的 FP32 sum、`include_self=false` 首轴计算按特征列分块，每块保留该列的全部更新。块内复用 ScatterElementsV2 的首次命中状态，未命中位置保留 self。分块宽度结合输出行数、设备 Vector Core 数量及临时张量预算选择。

该路径覆盖 ND 二维连续 self/src/out、INT32/INT64 连续索引或步长为 `[1,0]` 的展开索引，要求 index 与 src 同形、列数与 self 相同、输出行数至少 32768、更新元素至少 8×1024² 个。部分重叠存储及其他布局沿用通用路径。公共接口的参数开放由[需求 #7692](https://gitcode.com/cann/ops-nn/issues/7692)的后续 PR 完成。

使用配套 vendor 和可执行 false 的集成测试库运行空间、精度及延迟测试：

```bash
python tests/st/test_scatter_reduce_workspace.py --library /path/to/libcust_opapi.so \
  --suite correctness --output /tmp/scatter_correctness.json
python tests/st/test_scatter_reduce_workspace.py --library /path/to/libcust_opapi.so \
  --suite fallbacks --output /tmp/scatter_fallbacks.json
python tests/st/test_scatter_reduce_workspace.py --library /path/to/libcust_opapi.so \
  --suite benchmark --warmup 20 --samples 50 --output /tmp/scatter_benchmark.json
```

命令在算子目录执行。测试直接调用 ACLNN，记录 workspace、输出与临时分配的峰值活跃显存、完整调用及执行阶段耗时。`--suite public` 用于检查本 PR 生产库的参数限制。
