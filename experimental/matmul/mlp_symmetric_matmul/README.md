# MlpSymmetricMatmul

## 产品支持情况

| 产品                                                     | 是否支持 |
| :------------------------------------------------------- | :------: |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas A3系列产品</term> |    √     |

## 功能说明

- 接口功能：

  计算输入矩阵 `a` 与自身的对称矩阵乘。当 `trans_b = true` 时计算 `y = a @ a^T`（输入 `a` 形状 `[M, K]`）；当
  `trans_b = false` 时计算 `y = a @ a`（此时输入 `a` 为方阵且对称，`K = M`）。支持 2D（`[M, K]`）与
  3D（`[B, M, K]`，逐 batch 计算）两种输入。算子内部只计算上三角的 `SINGLE_M × SINGLE_N` 分块，并利用结果的
  对称性将分块转置写回下三角位置，从而减少一半的 Cube 计算量。

- 计算公式：

  设输入为 `a`：

  $$
  y =
  \begin{cases}
  a \cdot a^{\top}, & \text{trans\_b} = \text{true} \\
  a \cdot a,        & \text{trans\_b} = \text{false}
  \end{cases}
  $$

  其中 `trans_b = false` 时需要 `a` 为对称方阵，以保证结果对称。

## 参数说明

<table style="undefined;table-layout: fixed; width: 970px"><colgroup>
  <col style="width: 181px">
  <col style="width: 144px">
  <col style="width: 273px">
  <col style="width: 256px">
  <col style="width: 116px">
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
      <td>a</td>
      <td>输入</td>
      <td>公式中的输入 a，形状 [M, K] 或 [B, M, K]，最后一维为 K。</td>
      <td>FLOAT16 / BF16 / FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>trans_b</td>
      <td>可选属性</td>
      <td>是否对右操作数取转置。true 时 y = a @ a^T；false 时 y = a @ a。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>aicore_num</td>
      <td>可选属性</td>
      <td>限制使用的 Cube 核数；不大于 0 或大于平台核数时按平台核数处理。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>公式中的 y，形状 [M, M] 或 [B, M, M]。</td>
      <td>FLOAT16 / BF16 / FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 支持 FLOAT16 / BF16 / FLOAT(fp32) 三种数据类型，输入 `a` 与输出 `y` 同 dtype。
- 行数 `M` 必须是 256（`SINGLE_M`，同时也是 `C_ALIGNMENT`）的整数倍。
- `K` 方向 stride 不超过 65535。
- 当 `trans_b = false` 时要求输入为方阵（`K = M`）且对称，否则结果的对称假设不成立。

## 调用说明

- aclnn 调用示例：[examples/test_aclnn_mlp_symmetric_matmul.cpp](./examples/test_aclnn_mlp_symmetric_matmul.cpp)

| 调用方式   | 调用样例 | 说明                                                                              |
| ---------- | -------- | --------------------------------------------------------------------------------- |
| Kernel UT  | [test_mlp_symmetric_matmul.cpp](./tests/ut/op_kernel/test_mlp_symmetric_matmul.cpp) | 通过 x86 CPU 仿真（TmSim）运行 kernel，并逐元素比对 golden。 |
| 图模式调用 | -        | 通过算子 IR（本算子暂未提供 op_graph proto）构图调用。                            |

## 编译与部署

```bash
cd <ops-nn 仓库根目录>
# 真实 kernel 二进制编译
bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_symmetric_matmul
# 完整包编译
bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_symmetric_matmul
# host(tiling/infershape) UT
bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_symmetric_matmul
# kernel UT（CPU 仿真）
bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_symmetric_matmul
```

## 贡献说明

欢迎在 [ops-nn](https://gitcode.com/cann/ops-nn) 仓库提交 Issue 或 Pull Request。
