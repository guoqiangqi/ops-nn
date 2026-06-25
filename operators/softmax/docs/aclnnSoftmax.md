# aclnnSoftmax 接口文档

## 1. 产品支持情况

| 芯片 | 支持 |
|------|------|
| Ascend950 | ✅ |

## 2. 功能说明

沿指定维度对输入张量计算 Softmax 归一化，输出张量 shape 和 dtype 与输入相同。

## 3. 函数原型

两段式调用：

```c
// L2 第一段：计算 workspace 大小并创建 executor
aclnnStatus aclnnSoftmaxGetWorkspaceSize(
    const aclTensor* self,
    int64_t dim,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

// L2 第二段：执行计算
aclnnStatus aclnnSoftmax(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

## 4. 参数说明

### aclnnSoftmaxGetWorkspaceSize

| 参数 | 类型 | 方向 | 描述 |
|------|------|------|------|
| self | const aclTensor* | in | 输入张量描述，ND 格式 |
| dim | int64_t | in | 计算 Softmax 的维度 |
| out | aclTensor* | in/out | 输出张量描述 |
| workspaceSize | uint64_t* | out | 所需 workspace 大小 |
| executor | aclOpExecutor** | out | 执行器指针 |

### aclnnSoftmax

| 参数 | 类型 | 方向 | 描述 |
|------|------|------|------|
| workspace | void* | in | workspace 地址 |
| workspaceSize | uint64_t | in | workspace 大小 |
| executor | aclOpExecutor* | in | 执行器 |
| stream | aclrtStream | in | 执行流 |

## 5. 返回值

- ACLNN_SUCCESS: 成功
- ACLNN_ERR_PARAM_NULLPTR: 空指针参数
- ACLNN_ERR_PARAM_INVALID: 参数非法

## 6. 约束说明

- 输入输出 tensor 必须非空或同时为空
- dim 取值范围：[-rank, rank-1]
- rank 最大支持 8 维
- 输入输出 dtype 必须相同，支持 float16/float32/bfloat16

## 7. 调用示例

```python
import torch
import cann_bench

x = torch.randn(1024, 2048, dtype=torch.float32, device="npu")
y = cann_bench.softmax(x, dim=-1)
y = cann_bench.softmax(x, dim=0)
y = cann_bench.softmax(x, dim=1)
```
<!-- 阶段四阶段补充完整示例 -->
