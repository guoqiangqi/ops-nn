# aclnnSoftmaxGrad

## 功能描述

计算Softmax函数的反向传播梯度。给定Softmax的前向输出和上游梯度，计算输入的梯度。

### 数学公式

$$
\text{grad\_x} = \text{softmax} \cdot (\text{grad\_softmax} - \sum(\text{grad\_softmax} \cdot \text{softmax}, \text{axis}=-1))
$$

等价展开形式：
```
tmp = grad_softmax * softmax
sum_result = reduce_sum(tmp, axis=-1, keepdims=True)
grad_x = softmax * (grad_softmax - sum_result)
```

## 支持的产品型号

- Atlas A2 训练系列产品
- Atlas 800I A2 推理产品

## 函数原型

### 第一段接口

```cpp
aclnnStatus aclnnSoftmaxGradGetWorkspaceSize(
    const aclTensor* softmax,
    const aclTensor* gradSoftmax,
    const aclIntArray* axes,
    aclTensor* gradX,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

### 第二段接口

```cpp
aclnnStatus aclnnSoftmaxGrad(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

## 参数说明

### aclnnSoftmaxGradGetWorkspaceSize

| 参数名 | 输入/输出 | 描述 |
|--------|----------|------|
| softmax | 输入 | Softmax前向输出，Device侧的aclTensor，数据类型支持FLOAT、FLOAT16、BFLOAT16 |
| gradSoftmax | 输入 | 上游梯度，Device侧的aclTensor，shape和dtype与softmax一致 |
| axes | 输入 | 归约轴，当前版本仅支持axis=-1，可传nullptr使用默认值 |
| gradX | 输出 | 输入梯度，Device侧的aclTensor，shape和dtype与softmax一致 |
| workspaceSize | 输出 | 返回用户需要在Device侧申请的workspace大小 |
| executor | 输出 | 返回op执行器，包含了算子计算流程 |

### aclnnSoftmaxGrad

| 参数名 | 输入/输出 | 描述 |
|--------|----------|------|
| workspace | 输入 | 在Device侧申请的workspace内存地址 |
| workspaceSize | 输入 | 在Device侧申请的workspace大小 |
| executor | 输入 | op执行器，包含了算子计算流程 |
| stream | 输入 | acl stream流 |

## 返回值

| 返回值 | 描述 |
|--------|------|
| ACL_SUCCESS (0) | 成功 |
| 其他值 | 失败，参考ACL错误码 |

## 约束与限制

1. **归约轴**: 当前版本仅支持 axis=-1（沿最后一维归约）
2. **数据类型**: 支持 FLOAT、FLOAT16、BFLOAT16
3. **Shape约束**: softmax和gradSoftmax必须具有相同的shape和dtype
4. **内存对齐**: 输入输出tensor需要32字节对齐

## 调用示例

```cpp
#include "acl/acl.h"
#include "aclnn_softmax_grad.h"

int main() {
    // 1. 初始化ACL
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    // 2. 准备数据
    int64_t shape[] = {4, 8};
    size_t bytes = 4 * 8 * sizeof(float);

    void *softmax_dev, *grad_softmax_dev, *grad_x_dev;
    aclrtMalloc(&softmax_dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&grad_softmax_dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&grad_x_dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST);

    // 3. 创建tensor
    aclTensor* softmax_tensor = aclCreateTensor(shape, 2, ACL_FLOAT, nullptr, 0,
                                                ACL_FORMAT_ND, shape, 2, softmax_dev);
    aclTensor* grad_softmax_tensor = aclCreateTensor(shape, 2, ACL_FLOAT, nullptr, 0,
                                                     ACL_FORMAT_ND, shape, 2, grad_softmax_dev);
    aclTensor* grad_x_tensor = aclCreateTensor(shape, 2, ACL_FLOAT, nullptr, 0,
                                               ACL_FORMAT_ND, shape, 2, grad_x_dev);

    // 4. 获取workspace
    uint64_t workspaceSize;
    aclOpExecutor* executor;
    aclnnSoftmaxGradGetWorkspaceSize(softmax_tensor, grad_softmax_tensor,
                                     nullptr, grad_x_tensor,
                                     &workspaceSize, &executor);

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    // 5. 执行算子
    aclnnSoftmaxGrad(workspace, workspaceSize, executor, stream);
    aclrtSynchronizeStream(stream);

    // 6. 清理资源
    aclDestroyTensor(softmax_tensor);
    aclDestroyTensor(grad_softmax_tensor);
    aclDestroyTensor(grad_x_tensor);
    if (workspace) aclrtFree(workspace);
    aclrtFree(softmax_dev);
    aclrtFree(grad_softmax_dev);
    aclrtFree(grad_x_dev);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return 0;
}
```

## 精度标准

| 数据类型 | 精度标准 |
|---------|---------|
| FLOAT | 1e-4 |
| FLOAT16 | 1e-3 |
| BFLOAT16 | 1e-3 |

## 性能指标

- 目标: 达到TBE实现性能的95%以上
- 实测: 整体性能达到TBE的112%，大规模计算场景可达150%+
