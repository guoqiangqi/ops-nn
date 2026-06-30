# aclnnRenorm & aclnnInplaceRenorm

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| Ascend 950PR/Ascend 950DT | √ |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √ |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √ |
| Atlas A5 训练系列产品/Atlas A5 推理系列产品 | √ |

## 功能说明

- 接口功能：返回一个张量，其中输入张量 self 沿维度 dim 的每个子张量都经过归一化，使得子张量的 p 范数低于 maxNorm 值。

- 计算公式：

$$
output_i=\left\{
\begin{aligned}
input_i,\quad ||input_i||_p \le maxNorm \\
\frac {input_i} {max(||input_i||_p, eps)} \cdot maxNorm,\quad ||input_i||_p>maxNorm
\end{aligned}
\right.
$$

其中 $i$ 为 dim 确定的某维度张量切片：

$$
||input_i||_p =\left\{
\begin{aligned}
count\_nonzero(input_i),\quad p = 0 \\
\sqrt[p]{reduce\_sum(|input_i|^p, dim)},\quad (p > 0) \& (p \neq inf) \\
max(|input_i|),\quad p = inf
\end{aligned}
\right.
$$

其中 p = 0 时，范数为子张量中非零元素个数（0-范数语义）。

- 举例：

```
x = tensor([[1.,1.,1.],
            [2.,2.,2.],
            [3.,3.,3.]])
p=1,dim=0,maxNorm=5:
- 第0行范数=3 < 5, 不变
- 第1行范数=6 > 5, 缩放: (2/6)*5=1.6667
- 第2行范数=9 > 5, 缩放: (3/9)*5=1.6667
结果: tensor([[1.0000,1.0000,1.0000],[1.6667,1.6667,1.6667],[1.6667,1.6667,1.6667]])
```

## 函数原型

aclnnRenorm 和 aclnnInplaceRenorm 实现相同的功能，使用区别如下：
- aclnnRenorm：需新建输出张量对象存储计算结果
- aclnnInplaceRenorm：无需新建输出张量对象，直接在输入张量的内存中存储计算结果

每个算子分为两段式接口，必须先调用 GetWorkspaceSize 接口获取计算所需 workspace 大小以及包含了算子计算流程的执行器，再调用第二段接口执行计算。

### aclnnRenorm

```cpp
aclnnStatus aclnnRenormGetWorkspaceSize(
  const aclTensor* self,
  const aclScalar* p,
  int64_t          dim,
  const aclScalar* maxNorm,
  aclTensor*       out,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)

aclnnStatus aclnnRenorm(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream)
```

### aclnnInplaceRenorm

```cpp
aclnnStatus aclnnInplaceRenormGetWorkspaceSize(
  aclTensor*       selfRef,
  const aclScalar* p,
  int64_t          dim,
  const aclScalar* maxNorm,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)

aclnnStatus aclnnInplaceRenorm(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream)
```

## 参数说明

### aclnnRenormGetWorkspaceSize

| 参数名 | 输入/输出 | 描述 | 数据类型 | 维度(shape) | 非连续Tensor |
|--------|-----------|------|----------|-------------|-------------|
| self | 输入 | 输入张量 | FLOAT32/FLOAT16/BFLOAT16 | 2-8 | √ |
| p | 输入 | 范数幂次，p >= 0 | FLOAT32 | - | - |
| dim | 输入 | 指定维度，[-ndim, ndim-1] | - | - | - |
| maxNorm | 输入 | 最大范数值，>= 0 | FLOAT32 | - | - |
| out | 输出 | 输出张量，同dtype同shape | FLOAT32/FLOAT16/BFLOAT16 | 2-8 | √ |

### aclnnInplaceRenormGetWorkspaceSize

| 参数名 | 输入/输出 | 描述 | 数据类型 | 维度(shape) | 非连续Tensor |
|--------|-----------|------|----------|-------------|-------------|
| selfRef | 输入/输出 | 输入兼输出张量 | FLOAT32/FLOAT16/BFLOAT16 | 2-8 | √ |
| p | 输入 | 范数幂次，p >= 0 | FLOAT32 | - | - |
| dim | 输入 | 指定维度，[-ndim, ndim-1] | - | - | - |
| maxNorm | 输入 | 最大范数值，>= 0 | FLOAT32 | - | - |

## 返回值

aclnnStatus：返回状态码。

第一段接口完成入参校验，出现以下场景时报错：

| 返回码 | 错误码 | 描述 |
|--------|--------|------|
| ACLNN_ERR_PARAM_NULLPTR | 161001 | self/p/maxNorm/out 为空指针 |
| ACLNN_ERR_PARAM_INVALID | 161002 | dtype不支持、shape不一致、dtype不一致、p<0、dim越界、maxNorm<0、维度不在[2,8] |

## 约束说明

- 确定性计算：aclnnRenorm 和 aclnnInplaceRenorm 默认确定性实现
- p = 0 时，范数为非零元素个数（0-范数语义），按 count_nonzero 处理
- A5 平台支持 FLOAT32、FLOAT16、BFLOAT16 三种数据类型

## 调用示例

（占位，详见 examples/ 目录）
