# MlpIndexPut（experimental）

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：MlpIndexPut 在张量 `value` 的第 0 轴上按 `indices` 指定的目标行号做「按行写入」（first-axis index put），即把 `value` 的第 `i` 行整体写入 `output` 的第 `indices[i]` 行。该算子用于训练场景中把一批源行散射写入一块更大的目标缓冲区，`output` 由调用方预先分配（通常已清零）。
- 计算公式：

  $$
  output[\text{indices}[i]] = value[i], \quad i = 0, 1, \ldots, M-1
  $$

  其中 `value` 形状为 `(M, D)`（或 1 维 `(M,)`），`indices` 形状为 `(M,)`（或 2 维，仅使用第 0 维），`output` 形状为 `(dst, D)`（或 1 维 `(dst,)`），`dst` 为调用方指定的目标行数，满足 `indices[i] \in [0, dst)`。

- 示例：假设 `value = [[1, 2], [3, 4], [5, 6]]`，`indices = [2, 0, 3]`，`dst = 4`，则输出：

  $$
  output = \begin{bmatrix} 3 & 4 \\ 0 & 0 \\ 1 & 2 \\ 5 & 6 \end{bmatrix}
  $$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :---: | :--- | :--- | :---: |
| value | 输入 | 待写入的源张量，形状 (M, D) 或 (M,)。 | FLOAT、BFLOAT16 | ND |
| indices | 输入 | 每行对应的目标行号，形状 (M,) 或 2 维（仅使用第 0 维），取值在 [0, dst)。 | INT64 | ND |
| output | 输出 | 目标缓冲区，形状 (dst, D) 或 (dst,)，由调用方分配，dtype 与 value 一致。 | 与 value 一致 | ND |

## 约束说明

- `value`、`indices` 的维度必须为 1 或 2，且 `value.dim(0)` 必须等于 `indices.dim(0)`（均为 M）。
- `value` 为 2 维时，`output.dim(1)` 必须与 `value.dim(1)` 一致。
- `output` 的第 0 维 `dst` 无法由输入推导，由调用方在运行时决定；infershape 将其标记为动态维 `-1`，末维与 `value` 一致。
- `output` 的 dtype 与 `value` 一致，取值为 FLOAT 或 BFLOAT16。
- `indices` 为 INT64，元素取值必须在 `[0, dst)` 范围内。
- 当前支持 Atlas A2（ascend910b）和 Atlas A3（ascend910_93）系列产品。

## 调用说明

- aclnn 调用示例：[examples/test_aclnn_mlp_index_put.cpp](./examples/test_aclnn_mlp_index_put.cpp)

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| Kernel UT | [test_mlp_index_put.cpp](./tests/ut/op_kernel/test_mlp_index_put.cpp) | 通过 x86 CPU 仿真（ICPU）验证 kernel 逻辑正确性，覆盖 float/bf16、2 维/1 维、多核/单核与列非对齐场景。 |
| Infershape UT | [test_mlp_index_put_infershape.cpp](./tests/ut/op_host/test_mlp_index_put_infershape.cpp) | 验证输出 shape/dtype 推导。 |

## 编译与部署

```bash
# 在 ops-nn 仓根目录
# 仅编译算子 kernel
bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_index_put

# 编译并运行单元测试
bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_index_put
```

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| :--- | :--- | :--- | :--- | :--- |
| Meituan | 美团 | MlpIndexPut | 2026/10/15 | 新增按 indices 沿第 0 轴散射写入的 index put 算子。 |
