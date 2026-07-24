# aclnnPoissonNllLoss

## 功能描述

计算泊松分布的负对数似然损失。

## 接口原型

### aclnnPoissonNllLoss

```c++
aclnnStatus aclnnPoissonNllLoss(
    const aclTensor *input,
    const aclTensor *target,
    bool logInput,
    bool full,
    double eps,
    int64_t reduction,
    aclTensor *output,
    aclOpExecutor **executor
);
```

### 参数说明

| 参数名 | 输入/输出 | 说明 |
|--------|----------|------|
| input | 输入 | 预测值张量，支持float16、float32 |
| target | 输入 | 目标值张量，与input类型相同，shape相同或可广播 |
| logInput | 输入 | 是否对input取对数。true: loss = exp(input) - target * input; false: loss = input - target * log(input + eps) |
| full | 输入 | 是否计算完整损失（含斯特林近似项） |
| eps | 输入 | 防止log(0)的小常数，默认1e-8 |
| reduction | 输入 | 归约模式。0=none, 1=mean, 2=sum |
| output | 输出 | 输出张量。reduction=0时shape与input相同，否则为标量 |
| executor | 输出 | 算子执行器，用于异步执行 |

### 返回值

- ACL_SUCCESS: 成功
- 其他值: 失败

## 约束说明

1. **数据类型约束**
   - input和target必须是float16或float32
   - input和target的dtype必须相同
   - output的dtype与input相同

2. **Shape约束**
   - input和target的shape必须相同或可广播
   - reduction=0(none)时，output shape与input相同
   - reduction=1(mean)或2(sum)时，output shape为(1,)

3. **参数约束**
   - eps不能为0
   - reduction必须是0、1或2

4. **精度说明**
   - float16输入时，内部提升到float32计算，输出转回float16
   - 建议容差: float32=1e-4, float16=1e-3

## 调用示例

```c++
#include "aclnn/acl_nn.h"

// 创建输入张量
aclTensor *input = ...;   // [batch, feature], float32
aclTensor *target = ...;  // [batch, feature], float32
aclTensor *output = ...;  // [1,], float32 (for mean reduction)

// 配置参数
bool logInput = true;
bool full = false;
double eps = 1e-8;
int64_t reduction = 1;  // mean

// 调用算子
aclOpExecutor *executor = nullptr;
aclnnStatus status = aclnnPoissonNllLoss(
    input, target, logInput, full, eps, reduction, output, &executor
);

if (status == ACL_SUCCESS) {
    // 执行算子
    status = aclnnExecute(executor);
}

// 清理资源
aclnnDestroyExecutor(executor);
```

## 数学公式

**基本损失计算:**

- 当logInput=true时: `loss = exp(input) - target * input`
- 当logInput=false时: `loss = input - target * log(input + eps)`

**完整损失(full=true):**

额外添加斯特林近似项（仅当target > 1时）:
```
stirling = target * log(target) - target + 0.5 * log(2π * target)
loss = loss + stirling
```

**归约:**

- reduction=0 (none): 返回逐元素损失
- reduction=1 (mean): 返回所有元素的平均值
- reduction=2 (sum): 返回所有元素的总和

## 支持的芯片

- Ascend910B
- Ascend910_93
- Ascend950

## 版本说明

- 首次支持版本: CANN 9.1.0

## 参考

- PyTorch接口: `torch.nn.PoissonNLLLoss`
