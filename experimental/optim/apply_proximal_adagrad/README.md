# ApplyProximalAdagrad

## 1. 算子简介

`ApplyProximalAdagrad` 是带 L1 / L2 正则的 Proximal Adagrad 优化器一步参数更新算子，常用于稀疏 (L1) / 权重衰减 (L2) 场景下的训练优化。在 Adagrad 自适应步长基础上叠加近端 (proximal) 算子，实现稀疏诱导。

- **对标接口**：TensorFlow `tensorflow.python.training.gen_training_ops.apply_proximal_adagrad`（原始 kernel 见 `tensorflow/core/kernels/training_ops.cc`）。
- **接口形式**：var / accum 在 L2 适配层通过 Ref Tensor 原地更新；同时输出 `varOut`、`accumOut` 占位 Tensor，二者绑定到与 var / accum 相同的 Device 存储，调用结束后从 var / accum 直接读取最新值。
- **目标平台**：Atlas A3 / Atlas 950 系列（Ascend950，`__NPU_ARCH__=3510`）。

## 2. 计算公式

$$
accum' = accum + grad^2
$$

$$
eta = lr \times \dfrac{1}{\sqrt{accum'}}
$$

$$
prox = var - eta \times grad
$$

$$
var' = \begin{cases}
\dfrac{prox}{1 + eta \times l2}, & l1 = 0 \\\\
\dfrac{\operatorname{sign}(prox)}{1 + eta \times l2} \times \max\bigl(|prox| - eta \times l1,\ 0\bigr), & l1 > 0
\end{cases}
$$

其中 `sign(0) = 0`，与 TensorFlow 语义一致。

## 3. 接口规格

### 3.1 函数原型

```cpp
aclnnStatus aclnnApplyProximalAdagradGetWorkspaceSize(
    const aclTensor *var,
    const aclTensor *accum,
    const aclTensor *lr,
    const aclTensor *l1,
    const aclTensor *l2,
    const aclTensor *grad,
    aclTensor       *varOut,
    aclTensor       *accumOut,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor);

aclnnStatus aclnnApplyProximalAdagrad(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);
```

### 3.2 参数说明

| 参数       | 输入/输出 | 描述                                                       |
| ---------- | --------- | ---------------------------------------------------------- |
| `var`      | 输入      | 待更新权重张量，shape 任意 (1-8 维)，原地更新              |
| `accum`    | 输入      | Adagrad 累积平方梯度，shape 与 `var` 相同，非负，原地更新  |
| `lr`       | 输入      | 学习率标量（0-D 或 shape=[1]，非负）                       |
| `l1`       | 输入      | L1 正则系数标量（0-D 或 shape=[1]，非负）                  |
| `l2`       | 输入      | L2 正则系数标量（0-D 或 shape=[1]，非负）                  |
| `grad`     | 输入      | 梯度张量，shape 与 `var` 完全相同                          |
| `varOut`   | 输出      | 输出占位张量，绑定到与 `var` 相同 Device 存储              |
| `accumOut` | 输出      | 输出占位张量，绑定到与 `accum` 相同 Device 存储            |

## 4. 数据类型与 shape 约束

- **数据类型**：`var / accum / lr / l1 / l2 / grad / varOut / accumOut` 必须一致，仅支持 `FLOAT` (float32)。
- **Format**：`ND`。
- **Shape**：
  - `var` 维度范围 [1, 8]；
  - `accum.shape == grad.shape == varOut.shape == accumOut.shape == var.shape`（不广播）；
  - `lr / l1 / l2` 必须为 0-D 或 shape=[1] 的标量张量。
- **值域约束**：
  - `accum >= 0`（调用方保证；若 accum + grad^2 == 0，rsqrt 退化为 +Inf，结果未定义）；
  - `lr / l1 / l2` 建议非负；传入负值时结果未定义。
- **内存别名**：
  - `varOut` 必须与 `var` 指向同一块 Device 存储；
  - `accumOut` 必须与 `accum` 指向同一块 Device 存储；
  - 其他输入/输出之间不允许内存别名。
- **精度标准**：
  - FP32：MERE < 2^-13 (~1.22e-4)，MARE < 10 * 2^-13 (~1.22e-3)。

## 5. TilingKey 路由

| TilingKey | 触发条件                              | Kernel 路径                             |
| --------- | ------------------------------------- | --------------------------------------- |
| 10001     | `total % 8 == 0` 且 `l1 != 0`          | 对齐快路径 + 通用 sign / soft-threshold |
| 10002     | `total % 8 != 0` 且 `l1 != 0`          | DataCopyPad 写回 + 通用路径             |
| 10003     | 任意对齐 + 主机侧已知 `l1 == 0`        | 跳过 sign / soft-threshold 的快路径    |

`l1 == 0` 时即便 host 侧未提示，kernel 也会在 runtime 上做一次 `l1Scalar_ == 0` fast-path，避免做无效的 `Abs / Maxs / Sign`。

## 6. 编译 / 安装 / 运行

### 6.1 编译自定义算子包

```bash
# 1. 加载 CANN 环境
source /home/g00450343/Ascend/ascend-toolkit/set_env.sh

# 2. 在 ops-nn 仓根目录执行
cd /home/g00450343/code/ops-nn
bash build.sh --pkg --experimental --soc=ascend950 --ops=apply_proximal_adagrad -j16
```

成功后会在 `build_out/` 下生成 `cann-ops-nn-custom_linux-${arch}.run`。

### 6.2 安装

```bash
./build_out/cann-ops-nn-custom_linux-${arch}.run
```

### 6.3 运行 aclnn 调用样例

```bash
bash build.sh --experimental --run_example apply_proximal_adagrad eager cust --vendor_name=custom --soc=ascend950
```

## 7. 目录结构

```
experimental/optim/apply_proximal_adagrad/
├── README.md                                    # 本文件
├── CMakeLists.txt                               # 算子工程根 CMake (add_modules_sources)
├── op_host/
│   ├── apply_proximal_adagrad_def.cpp           # OpDef
│   ├── apply_proximal_adagrad_infershape.cpp    # InferShape / InferDataType
│   └── apply_proximal_adagrad_tiling.cpp        # Tiling 实现
├── op_kernel/
│   ├── apply_proximal_adagrad.cpp               # Kernel 入口
│   ├── apply_proximal_adagrad.h                 # Kernel 实现头
│   ├── apply_proximal_adagrad_tiling_data.h     # TilingData 结构
│   └── apply_proximal_adagrad_tiling_key.h      # TilingKey ASCENDC_TPL_ARGS_DECL
├── examples/
│   └── arch35/
│       └── test_aclnn_apply_proximal_adagrad.cpp # aclnn 调用样例
└── tests/
    └── .gitkeep
```
