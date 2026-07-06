# ScatterMaxWithArgmax

## 贡献说明

| 贡献者      | 贡献算子 | 贡献时间       | 贡献内容     |
|----------|------|------------|----------|
| CANN-BOT SIMT | scatter_max_with_argmax | 2026/07/06 | 新增scatter_max_with_argmax算子 |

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

- 算子功能：沿第0维执行 scatter max 操作，同时记录每个位置最大值来自哪个 update（argmax 索引）。功能等同于 `torch_scatter.scatter_max(src=updates, index=indices, dim=0)`。

- 计算公式：

给定:
```
  x:       [N, D1, D2, ...] float32   # 用于确定输出 shape，不参与计算
  indices: [M] int32                   # scatter 索引，0 <= indices[i] < N
  updates: [M, D1, D2, ...] float32   # scatter 源数据

计算:
  y      = full(x.shape, -inf)         # 初始化为负无穷
  argmax = full(x.shape, M)            # 初始化为 M（表示"无更新"标记值）

  for i in range(M):
      idx = indices[i]
      for each element position p in (D1, D2, ...):
          if updates[i][p] > y[idx][p]:        # 严格大于（GT 比较）
              y[idx][p]      = updates[i][p]
              argmax[idx][p] = i
```

输出:
```
  y:      [N, D1, D2, ...] float32   # scatter max 结果
  argmax: [N, D1, D2, ...] int32     # 最大值来源索引（0~M-1），未被指到位置为 M
```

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
      <td>x</td>
      <td>输入</td>
      <td>输出 shape 参考张量，仅用于确定输出 shape，不参与计算。N 为第0维大小。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>scatter 索引张量，取值范围 [0, N)，M 为索引数量。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>updates</td>
      <td>输入</td>
      <td>scatter 源数据张量，shape[0] = M，shape[1:] 与 x.shape[1:] 相同。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>scatter max 结果，shape 与 x 相同。未被指到位置为 -3.4e+38。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>argmax</td>
      <td>输出</td>
      <td>最大值来源索引（0~M-1），shape 与 x 相同。未被指到位置为 M。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入 x 支持 1D ~ 8D。
- `updates.shape[0]` 必须等于 `indices.shape[0]`（M 一致）。
- `updates.shape[1:]` 必须等于 `x.shape[1:]`（除第0维外其余维度一致）。
- `x.shape[0]` 必须 >= max(indices)（索引不越界）。
- 仅支持 float32/int32 数据类型组合。
- 确定性保证：相同输入产生相同输出（GT 严格大于比较，相等时保留先到索引）。
- 未被 indices 指到的位置，y 输出 -3.4e+38，argmax 输出 M。

## 调用说明

参见<a href="./docs/aclnnScatterMaxWithArgmax.md">aclnnScatterMaxWithArgmax</a>了解算子调用详情。
