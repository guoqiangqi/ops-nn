# MlpEmbeddingGrad（experimental）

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

- 算子功能：MlpEmbeddingGrad 是 `nn.Embedding` 前向的反向算子（稀疏词表梯度），根据已排序的索引 `sortedIndex` 与对应的 `argsort` 结果 `indice`，将上游梯度 `gradIn` 按词表 id 累加（scatter-add）回词表梯度 `gradOut`。相比通用实现，本算子采用「已排序输入 + 单次遍历」的方式，避免原子累加与重复随机访存，适合训练场景中稀疏、且大量重复 id 的 embedding 反向。
- 计算公式：

  $$
  gradOut[\text{sortedIndex}[j]] \mathrel{+}= gradIn[\text{indice}[j]], \quad j = 0, 1, \ldots, M-1
  $$

  其中 `sortedIndex` 为升序排列的词表 id（取值在 `[0, numWeights)`），`indice` 为对应的位置索引（即对原始 index 做 `argsort` 的结果），`gradIn` 形状为 `(M, D)`，输出 `gradOut` 形状为 `(numWeights, D)`。

- 示例：假设 `gradIn = [[1, 2], [3, 4], [5, 6]]`，`sortedIndex = [0, 0, 2]`，`indice = [0, 1, 2]`，`numWeights = 4`，则输出：

  $$
  gradOut = \begin{bmatrix} 4 & 6 \\ 0 & 0 \\ 5 & 6 \\ 0 & 0 \end{bmatrix}
  $$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :---: | :--- | :--- | :---: |
| sortedIndex | 输入 | 已升序排列的词表 id，形状 (M,)，取值在 [0, numWeights)。 | INT32 | ND |
| indice | 输入 | 与 sortedIndex 对应的 argsort 位置索引，形状 (M,)。 | INT32 | ND |
| gradIn | 输入 | 上游梯度张量，形状 (M, D)。 | BFLOAT16、FLOAT16 | ND |
| gradOut | 输出 | 词表梯度，形状 (numWeights, D)。 | 与 gradIn 一致 | ND |
| numWeights | 属性 | 词表行数（输出第 0 维大小）。 | INT（必选） | - |
| optZero | 属性 | 是否开启 token id=0 的特殊优化路径，1 开启、0 关闭。 | INT（必选） | - |

## 约束说明

- `sortedIndex`、`indice` 必须为 1 维张量，`gradIn` 必须为 2 维张量。
- `gradIn.dim(0)` 必须等于 `sortedIndex.dim(0)`（均为 M）。
- `sortedIndex` 必须按升序排列，元素取值在 `[0, numWeights)` 范围内。
- `gradOut` 的 dtype 与 `gradIn` 一致，取值为 BFLOAT16 或 FLOAT16。
- `optZero == 1` 时仅当 token id 0 存在且其出现次数不小于参与计算的 vector 核数时才会真正走优化路径，否则自动退化为通用路径。
- 当前支持 Atlas A2（ascend910b）和 Atlas A3（ascend910_93）系列产品。

## 调用说明

- aclnn 调用示例：[examples/test_aclnn_mlp_embedding_grad.cpp](./examples/test_aclnn_mlp_embedding_grad.cpp)

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| Kernel UT | [test_mlp_embedding_grad.cpp](./tests/ut/op_kernel/test_mlp_embedding_grad.cpp) | 通过 x86 CPU 仿真（ICPU）验证 kernel 逻辑正确性，覆盖 bf16/fp16、optZero 开关、多核/单核与列非对齐场景。 |
| Infershape UT | [test_mlp_embedding_grad_infershape.cpp](./tests/ut/op_host/test_mlp_embedding_grad_infershape.cpp) | 验证输出 shape/dtype 推导。 |

## 编译与部署

```bash
# 在 ops-nn 仓根目录
# 仅编译算子 kernel
bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_embedding_grad

# 编译并运行单元测试
bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_embedding_grad
```

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| :--- | :--- | :--- | :--- | :--- |
| Meituan | 美团 | MlpEmbeddingGrad | 2026/10/15 | 新增已排序输入稀疏词表梯度累加算子（Embedding 反向）。 |
