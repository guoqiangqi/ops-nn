# ApplyAdamax

## 算子说明

执行Adamax优化器的单步参数更新（Adam的无穷范数变种）。根据当前梯度和一阶矩估计、无穷范数估计，计算参数更新量并**原地**更新权重参数（inplace语义）。对标TensorFlow `tf.raw_ops.ApplyAdaMax`接口。

### 计算公式

$$
\begin{aligned}
m_{t} &= \beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot grad \\
v_{t} &= \max(\beta_2 \cdot v_{t-1},\ |grad|) \\
var_{t} &= var_{t-1} - \frac{lr}{1 - \beta_1^t} \cdot \frac{m_{t}}{v_{t} + \epsilon}
\end{aligned}
$$

其中：
- `var`：待更新的权重参数
- `m`：一阶矩估计（梯度指数移动平均）
- `v`：无穷范数估计
- `beta1Power`：$\beta_1^t$（外部传入）
- `lr`：学习率
- `beta1`：一阶矩衰减系数，取值范围 [0, 1)
- `beta2`：二阶矩衰减系数，取值范围 [0, 1)
- `epsilon`：数值稳定常数，必须 >= 0
- `grad`：当前梯度

## 产品支持情况

| 产品 | 是否支持 |
|------|:------:|
| Ascend 950PR / Ascend 950DT（Atlas A5 推理系列，DAV_3510） | √ |
| Atlas A3 训练系列 / Atlas A3 推理系列 | × |
| Atlas A2 训练系列 / Atlas A2 推理系列 | × |
| Atlas 200I/500 A2 推理产品 | × |
| Atlas 推理系列 | × |
| Atlas 训练系列 | × |

## 调用方式支持

| 调用方式 | 是否支持 |
|---------|:--------:|
| ACLNN单算子调用 | √ |
| torch_npu单算子调用 | × |
| torch.compile入图 | × |
| GE图模式（静态shape） | × |
| GE图模式（动态shape） | × |

> **说明**：本算子仅支持ACLNN单算子调用，暂不支持GE图模式、torch_npu单算子及torch.compile入图。因此仅提供ACLNN调用示例`test_aclnn_apply_adamax.cpp`，**不提供GE IR示例**。

## 数据类型

| 参数 | 支持dtype |
|-----|-----------|
| var / m / v / grad | FLOAT16、FLOAT |
| beta1Power / lr / beta1 / beta2 / epsilon (aclScalar) | FLOAT |

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|-------|----------|------|
| var | 输入+输出(inplace) | 权重参数Tensor，dtype ∈ {FLOAT16, FLOAT}，1-8维ND格式 |
| m | 输入+输出(inplace) | 一阶矩Tensor，shape/dtype必须与var一致 |
| v | 输入+输出(inplace) | 无穷范数Tensor，shape/dtype必须与var一致 |
| beta1Power | 输入 | $\beta_1^t$ 标量 |
| lr | 输入 | 学习率标量 |
| beta1 | 输入 | 一阶矩衰减系数标量，取值范围 [0, 1) |
| beta2 | 输入 | 二阶矩衰减系数标量，取值范围 [0, 1) |
| epsilon | 输入 | 数值稳定常数标量，必须 >= 0 |
| grad | 输入 | 梯度Tensor，shape/dtype必须与var一致 |
| varOut | 输出 | 与var共享Device内存 |
| mOut | 输出 | 与m共享Device内存 |
| vOut | 输出 | 与v共享Device内存 |

## 约束说明

- 本算子仅支持Ascend 950PR / Ascend 950DT产品（Atlas A5推理系列，DAV_3510架构）。
- `var`、`m`、`v`、`grad`的shape必须**完全相同**，不支持广播。
- `var`、`m`、`v`、`grad`的dtype必须**完全一致**。
- 不支持0维标量Tensor作为var / m / v / grad。
- 参数值域：`epsilon >= 0`，`beta1Power ∈ [0, 1)`。
- **Inplace语义**：`varOut / mOut / vOut`分别与`var / m / v`共享GM地址。
- 空Tensor处理：元素数为0时直接返回成功，不执行计算。
- FP16精度路径：Kernel内部提升为FP32计算，输出时转回FP16，以保证精度。

## 目录结构

```
apply_adamax/
├── CMakeLists.txt
├── README.md
├── examples/
│   └── arch35/
│       └── test_aclnn_apply_adamax.cpp  # aclnn调用示例
├── op_host/
├── op_kernel/
├── op_api/
└── tests/
```

## 调用示例

本算子提供ACLNN调用示例，样例代码位于 [`examples/arch35/test_aclnn_apply_adamax.cpp`](examples/arch35/test_aclnn_apply_adamax.cpp)。

具体编译和运行过程可参考 [编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。
