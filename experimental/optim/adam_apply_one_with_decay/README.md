# AdamApplyOneWithDecay

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
| <term>Atlas 800I/T A2（ascend910b）</term> |    √     |

## 功能说明

- **算子功能**：Adam优化器的参数更新算子，用于计算Adam优化器中的一阶矩、二阶矩和参数更新。

- **计算公式**：

$$
\begin{aligned}
v_{new} &= \nabla^2 \cdot (1-\beta_2) + v \cdot \beta_2 \\
m_{new} &= \nabla \cdot (1-\beta_1) + m \cdot \beta_1 \\
param_{new} &= param - \left(\frac{m_{new}}{\sqrt{v_{new}} + \epsilon} + param \cdot weight\_decay\right) \cdot lr
\end{aligned}
$$

其中：
- $\nabla$：梯度（gradient，input0）
- $v$：二阶矩（second moment，input1）
- $m$：一阶矩（first moment，input2）
- $param$：参数（input3）
- $lr$：学习率（input4）
- $\beta_1$：一阶矩衰减率（mul0_x）
- $1-\beta_1$：一阶矩更新系数（mul1_x）
- $\beta_2$：二阶矩衰减率（mul2_x）
- $1-\beta_2$：二阶矩更新系数（mul3_x）
- $weight\_decay$：权重衰减（mul4_x）
- $\epsilon$：防止除零的小常数（add2_y）

- **与PyTorch对应**：`torch.optim.Adam` 的单步更新逻辑

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 150px">
  <col style="width: 120px">
  <col style="width: 300px">
  <col style="width: 260px">
  <col style="width: 150px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>input0</td>
      <td>输入</td>
      <td>梯度张量（gradient），支持广播</td>
      <td>BF16, FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input1</td>
      <td>输入</td>
      <td>二阶矩张量（v），支持广播</td>
      <td>BF16, FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input2</td>
      <td>输入</td>
      <td>一阶矩张量（m），支持广播</td>
      <td>BF16, FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input3</td>
      <td>输入</td>
      <td>参数张量（param），支持广播</td>
      <td>BF16, FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input4</td>
      <td>输入</td>
      <td>学习率（lr），标量</td>
      <td>BF16, FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mul0_x</td>
      <td>输入</td>
      <td>一阶矩衰减率（beta1），标量</td>
      <td>BF16, FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mul1_x</td>
      <td>输入</td>
      <td>一阶矩更新系数（1-beta1），标量</td>
      <td>BF16, FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mul2_x</td>
      <td>输入</td>
      <td>二阶矩衰减率（beta2），标量</td>
      <td>BF16, FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mul3_x</td>
      <td>输入</td>
      <td>二阶矩更新系数（1-beta2），标量</td>
      <td>BF16, FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mul4_x</td>
      <td>输入</td>
      <td>权重衰减（weight_decay），标量</td>
      <td>BF16, FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>add2_y</td>
      <td>输入</td>
      <td>防止除零的小常数（epsilon），标量</td>
      <td>BF16, FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>output0</td>
      <td>输出</td>
      <td>更新后的二阶矩（v_new）</td>
      <td>BF16, FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>output1</td>
      <td>输出</td>
      <td>更新后的一阶矩（m_new）</td>
      <td>BF16, FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>output2</td>
      <td>输出</td>
      <td>更新后的参数（param_new）</td>
      <td>BF16, FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 数据类型映射

| 输入类型 | 输出类型 | Tiling Key | Kernel类 | 计算精度 | 说明 |
|---------|---------|-----------|----------|---------|------|
| FLOAT | FLOAT | 0 | AdamApplyOneWithDecayKernel | float32 | 直接计算 |
| FLOAT16 | FLOAT16 | 1 | AdamApplyOneWithDecayHalfKernel | 大部分half | 仅sqrt时cast到float |
| BF16 | BF16 | 2 | AdamApplyOneWithDecayBf16Kernel | float32 | 全部cast到float计算（API限制） |

**注：**
- 所有输入输出的数据类型必须一致
- input0与input1广播得到output0的shape
- input0与input2广播得到output1的shape
- input2与input3广播得到output2的shape
- input4/mul0_x-mul4_x/add2_y为标量输入（shape为[1]或标量）
- BF16类型因AscendC API限制（Muls/Adds不完全支持bf16），全部计算在float32精度下进行

## 约束说明

- 所有输入输出数据类型必须一致
- input0-input3必须满足广播规则
- input4/mul0_x-mul4_x/add2_y为标量输入
- 不支持动态广播（input0-input3需要shape一致或可广播）
- 支持动态shape和动态rank

## 实现说明

### 目录结构
```
adam_apply_one_with_decay/
├── op_host/                                    # Host侧实现
│   ├── adam_apply_one_with_decay_def.cpp      # 算子定义（11输入3输出）
│   ├── adam_apply_one_with_decay_infershape.cpp # 广播形状推导
│   └── adam_apply_one_with_decay_tiling.cpp   # Tiling计算实现
├── op_kernel/                                  # Kernel侧实现
│   ├── adam_apply_one_with_decay.cpp          # Kernel入口（3分支）
│   ├── adam_apply_one_with_decay_float.h      # Float32直接计算路径
│   ├── adam_apply_one_with_decay_half.h       # Float16 TBE风格（仅sqrt cast）
│   ├── adam_apply_one_with_decay_bf16.h       # BF16全cast计算路径
│   └── adam_apply_one_with_decay_tiling_data.h # Tiling数据结构定义
├── examples/                                   # ACLNN调用示例
│   ├── test_aclnn_adam_apply_one_with_decay_fp32.cpp
│   ├── test_aclnn_adam_apply_one_with_decay_fp16.cpp
│   └── test_aclnn_adam_apply_one_with_decay_bf16.cpp
└── tests/ut/                                   # 单元测试
    ├── op_host/
    │   └── test_adam_apply_one_with_decay_tiling.cpp
    └── op_kernel/
        └── test_adam_apply_one_with_decay.cpp
```

### Tiling参数说明
- `totalNum`：总元素个数
- `blockFactor`：每个核处理的元素数
- `ubFactor`：单次UB循环处理的元素数
- `useDoubleBuffer`：是否使用双缓冲（totalNum > 1024时启用）
- `tilingKey`：算子类型标识（0=float32, 1=float16, 2=bf16）

### 分核策略
参考softsign算子，采用均分策略：

1. **分核逻辑**：
   ```
   blockFactor = CeilDiv(totalNum, coreNum)
   usedCoreNum = CeilDiv(totalNum, blockFactor)
   ```

2. **核间数据分配**：
   - 前 `totalNum % blockFactor` 个核处理 `blockFactor` 个元素
   - 其余核处理 `blockFactor - 1` 个元素

3. **偏移计算**：
   - 每个核的GM偏移：`offset = blockIdx * blockFactor`

### 数据分块和内存优化策略

根据数据类型和是否开启Double Buffer计算单次可处理的元素数：

**Float32（直接计算路径）**：
- Double Buffer：`(4+3)*2 + 3 = 17` 个buffer × 4B = **68 bytes/element**
- Single Buffer：`(4+3)*1 + 3 = 10` 个buffer × 4B = **40 bytes/element**

**Float16（TBE风格 - 仅sqrt时cast）**：
- Double Buffer：`7*2*2B + 3*2B + 1*4B` = **38 bytes/element**
- Single Buffer：`7*1*2B + 3*2B + 1*4B` = **24 bytes/element**

**BFloat16（全cast计算 - API限制）**：
- Double Buffer：`7*2*2B + 10*4B` = **68 bytes/element**
- Single Buffer：`7*1*2B + 10*4B` = **54 bytes/element**

### 三种计算路径差异

| 特性 | Float32模板 | Float16模板 | BFloat16模板 |
|------|------------|-------------|--------------|
| 输入Queue类型 | float | half | bfloat16_t |
| 输出Queue类型 | float | half | bfloat16_t |
| tmpBuf类型 | float (3个) | half (3个) + sqrtBuf (1个float) | float (10个) |
| 计算精度 | 全float | 大部分half，sqrt用float | 全float |
| Cast操作 | 无 | 仅Sqrt时: half→float→half | 全部输入: bf16→float<br>全部输出: float→bf16 |
| API限制 | 无 | Sqrt需要float精度 | Muls/Adds不支持bf16 |

## 调用说明

### ACLNN API调用
参见 `examples/test_aclnn_adam_apply_one_with_decay_*.cpp` 示例代码：

```cpp
#include "aclnnop/aclnn_adam_apply_one_with_decay.h"

// 1. 创建tensor描述
aclTensor* input0 = ...;  // gradient
aclTensor* input1 = ...;  // v (second moment)
aclTensor* input2 = ...;  // m (first moment)
aclTensor* input3 = ...;  // param
aclTensor* input4 = ...;  // lr (scalar)
aclTensor* mul0_x = ...;  // beta1 (scalar)
aclTensor* mul1_x = ...;  // 1-beta1 (scalar)
aclTensor* mul2_x = ...;  // beta2 (scalar)
aclTensor* mul3_x = ...;  // 1-beta2 (scalar)
aclTensor* mul4_x = ...;  // weight_decay (scalar)
aclTensor* add2_y = ...;  // epsilon (scalar)

aclTensor* output0 = ...; // v_new
aclTensor* output1 = ...; // m_new
aclTensor* output2 = ...; // param_new

// 2. 获取workspace大小
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnStatus ret = aclnnGetWorkspaceSize(...);

// 3. 执行算子
ret = aclnnAdamApplyOneWithDecay(workspace, workspaceSize, executor, stream);
```

## 与TBE版本差异

| 特性 | TBE版本（910B） | AscendC版本（910B） |
|------|----------------|-------------------|
| 实现语言 | Python DSL | AscendC |
| 分核逻辑 | auto_schedule自动调优 | 参考softsign均分策略 |
| BF16精度 | 仅sqrt时cast到fp32 | 全部cast到fp32（API限制） |
| 计算公式 | 完全一致 | 完全一致 |

## 性能标准

- 精度方面：与TBE版本对齐
- 性能方面：所有核参与计算场景下，性能不低于原TBE算子的95%
- BF16类型因API限制（全部float计算），精度因为整体提升float32进行计算比仅在sqrt升精度的更靠近理论真值，性能理论上比仅sqrt在float计算的逻辑稍差

## 参考文献

- [PyTorch Adam Optimizer](https://pytorch.org/docs/stable/generated/torch.optim.Adam.html)
- [AscendC编程指南](https://www.hiascend.com/document)
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| ---- | ---- | ---- | ---- | ---- |
| alfengyuan | 个人开发者 | AdamApplyOneWithDecay | 2026/4/20 | 新增AdamApplyOneWithDecay算子（910B AscendC实现） |
