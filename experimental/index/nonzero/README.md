# NonZero

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件|√|

## 功能说明

- 算子功能：返回输入 tensor 中所有非零元素的索引，对标 `torch.nonzero`。

- 计算公式：

  $$
  y = \{(i_0, i_1, \ldots, i_{n-1}) \mid x[i_0, i_1, \ldots, i_{n-1}] \neq 0\}
  $$

  返回的索引按行优先（row-major / C-order）排列。

- 示例：

  $$
  x = \begin{bmatrix}1 & 0 & 2\\ 0 & 3 & 0\end{bmatrix} \rightarrow
  y = \begin{bmatrix}0 & 0\\ 0 & 2\\ 1 & 1\end{bmatrix}
  $$

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
|--------|:----------:|------|----------|:--------:|
| x | 输入 | 需要查找非零元素的输入张量 | FLOAT, FLOAT16, BFLOAT16, INT32 | ND |
| y | 输出 | 非零元素索引 [K, ndim] | INT64 | ND |

## 约束说明

- 输入维度至少为 2。
- 输出第一维（K = 非零元素数量）为动态维度。
- 全零输入时输出形状 [0, ndim]。
- fp16/bf16 在 host 端转为 fp32 处理。

## 实现说明

**核内算法**：
- 标量 `GlobalTensor::GetValue` 逐元素读取 + 比较
- 每 2 对非零索引（4 int64 = 32 bytes）批量写回 GM，满足 32B 对齐
- Workspace: 每核 8 个 int32（32 bytes），仅首元素存非零计数

**Host 端**：
- fp16/bf16 → fp32 转换
- 读取 workspace 各核计数 → 切片输出至 [totalK, 2]

**性能**（vs torch.nonzero, Ascend910B4）：

| dtype | 加速比 |
|-------|--------|
| float32 | ~1.8x |
| int32 | ~28x |
| 几何平均 | 2.86x |

## 调用说明

| 调用方式 | 样例 |
|----------|------|
| aclnn调用 | [test_aclnn_nonzero_v1.cpp](./examples/test_aclnn_nonzero_v1.cpp) |
