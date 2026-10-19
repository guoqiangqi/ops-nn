# MlpGatherBackward（experimental）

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

- 算子功能：MlpGatherBackward 是 `mlp_gather`（带 topk 聚合的 gather / 等价于按 `idx // topk` 做 `index_select`）的反向算子。前向把上游张量 `x` 的第 `idx[j] // topk` 行取到输出第 `j` 行，反向则把上游梯度 `grady` 按同一映射累加回 `gradx`。
- 计算公式：

  $$
  gradx[i] = \sum_{j:\ \lfloor idx[j] / topk \rfloor = i} grady[j], \quad i = 0, 1, \ldots, \frac{M}{topk}-1
  $$

  其中 `grady` 形状为 `(M, D)`、`idx` 形状为 `(M,)`（`idx` 为 `[0, M)` 的排列），`topk` 为聚合因子，输出 `gradx` 形状为 `(M / topk, D)`。

- 示例：假设 `grady = [[1, 1], [2, 2], [3, 3], [4, 4]]`，`idx = [2, 0, 3, 1]`，`topk = 2`，则输出：

  $$
  gradx = \begin{bmatrix} 2 & 2 \\ 4 & 4 \end{bmatrix}
  $$

  （`idx[0]//2 = 1`、`idx[3]//2 = 0` 分别把 `grady[0]`、`grady[3]` 累加到 `gradx[1]`；`idx[1]//2 = 0`、`idx[2]//2 = 1` 分别把 `grady[1]`、`grady[2]` 累加到 `gradx[0]`。）

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :---: | :--- | :--- | :---: |
| grady | 输入 | 上游梯度张量，形状 (M, D)。 | FLOAT16、BFLOAT16、FLOAT | ND |
| idx | 输入 | 源行到目标行的映射索引，形状 (M,)，取值为 [0, M) 的排列。 | INT32 | ND |
| gradx | 输出 | 聚合后的梯度，形状 (M / topk, D)。 | 与 grady 一致 | ND |
| topk | 属性 | 聚合因子，M 必须能整除 topk。 | INT（必选） | - |

## 约束说明

- `grady` 必须为 2 维张量，`idx` 必须为 1 维张量，且 `grady.dim(0) == idx.dim(0)`（均为 M）。
- `M` 必须能被 `topk` 整除，且 `M / topk > 0`。
- `idx` 中的元素必须为 `[0, M)` 的一个排列（每个源行恰好映射到唯一目标行）。
- `gradx` 的 dtype 与 `grady` 一致，取值为 FLOAT16、BFLOAT16 或 FLOAT。
- FLOAT（fp32）输入仅支持 `topk == 1`。
- `topk == 1` 时，`D` 受 UB 容量限制需满足 `D <= 150KB / sizeof(grady.dtype)`。
- 当前支持 Atlas A2（ascend910b）和 Atlas A3（ascend910_93）系列产品。

## 调用说明

- aclnn 调用示例：[examples/test_aclnn_mlp_gather_backward.cpp](./examples/test_aclnn_mlp_gather_backward.cpp)

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| Kernel UT | [test_mlp_gather_backward.cpp](./tests/ut/op_kernel/test_mlp_gather_backward.cpp) | 通过 x86 CPU 仿真（ICPU）验证 kernel 逻辑正确性，覆盖 fp16/bf16/fp32、topk=1/2/3、多核/单核与列非 32B 对齐场景。 |
| Infershape UT | [test_mlp_gather_backward_infershape.cpp](./tests/ut/op_host/test_mlp_gather_backward_infershape.cpp) | 验证输出 shape/dtype 推导。 |

## 编译与部署

```bash
# 在 ops-nn 仓根目录
# 仅编译算子 kernel
bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_gather_backward

# 编译并运行单元测试
bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_gather_backward
```

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| :--- | :--- | :--- | :--- | :--- |
| Meituan | 美团 | MlpGatherBackward | 2026/10/15 | 新增带 topk 聚合的 gather 反向算子。 |
