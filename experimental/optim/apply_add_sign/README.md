# ApplyAddSign 自定义算子

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :------: |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | 是 |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | 是 |
| Atlas 训练系列产品 | 否 |
| Atlas 推理系列产品 | 否 |
| Atlas 200I/500 A2 推理产品 | 否 |
| Ascend 950PR/Ascend 950DT | 否 |

## 功能说明

ApplyAddSign 是一种优化器更新算子，基于梯度符号和动量符号的组合来自适应调整学习率，更新权重变量 `var` 和动量矩阵 `m`。该算法来源于论文 "Neural Optimizer Search with Reinforcement Learning"（Bello et al., 2017）。

**计算公式**：

```
m_new = beta * m + (1 - beta) * grad
update = (alpha + sign_decay * sign(grad) * sign(m_new)) * grad
var = var - lr * update
```

其中：
- `var`：权重变量（Tensor，inplace 更新）
- `m`：动量矩阵（Tensor，inplace 更新）
- `grad`：梯度（Tensor）
- `lr`：学习率（标量）
- `alpha`：基础缩放因子（标量）
- `beta`：指数衰减率（标量）
- `sign_decay`：符号衰减率（标量）

## 参数说明

### 输入参数

| 参数名 | 类型 | 数据类型 | 数据格式 | 维度 | 说明 |
| :----- | :--- | :------ | :------ | :--- | :--- |
| var | aclTensor* | FLOAT, FLOAT16 | ND | 1-8 | 要更新的权重变量（inplace 输入输出）。不支持空 Tensor。var 的数据类型为计算主导类型。 |
| m | aclTensor* | FLOAT, FLOAT16 | ND | 1-8 | 动量矩阵（inplace 输入输出）。shape 必须与 var 相同。数据类型需满足隐式类型转换规则。 |
| lr | aclScalar* | FLOAT, FLOAT16 | - | - | 学习率标量。 |
| signDecay | aclScalar* | FLOAT, FLOAT16 | - | - | 符号衰减率标量。 |
| alpha | aclScalar* | FLOAT, FLOAT16 | - | - | 基础缩放因子标量。 |
| beta | aclScalar* | FLOAT, FLOAT16 | - | - | 指数衰减率标量。 |
| grad | aclTensor* | FLOAT, FLOAT16 | ND | 1-8 | 梯度。shape 必须与 var 相同。数据类型需满足隐式类型转换规则。不支持空 Tensor。 |

### 输出参数

| 参数名 | 类型 | 说明 |
| :----- | :--- | :--- |
| var | aclTensor* | 更新后的权重变量（原地写回输入 var） |
| m | aclTensor* | 更新后的动量矩阵（原地写回输入 m） |

## 约束说明

1. var 和 m 为 inplace 操作，计算结果直接写回输入 Tensor。
2. var、m、grad 的 shape 必须完全一致，不支持广播。
3. 不支持 DOUBLE（float64）数据类型。仅支持 FLOAT 和 FLOAT16。
4. var 的数据类型为计算主导类型。m 和 grad 的数据类型如与 var 不同，需可隐式转换为 var 的数据类型。
5. shape 维度范围 1-8。
6. 不支持空 Tensor 输入。
7. 确定性计算：相同输入保证产生相同输出。

## 调用说明

### ACLNN 调用方式

采用两段式调用接口：

```cpp
// 第一段：获取 workspace 大小并创建执行器
aclnnStatus aclnnApplyAddSignGetWorkspaceSize(
    const aclTensor *var,
    const aclTensor *m,
    const aclScalar *lr,
    const aclScalar *signDecay,
    const aclScalar *alpha,
    const aclScalar *beta,
    const aclTensor *grad,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

// 第二段：执行计算
aclnnStatus aclnnApplyAddSign(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

### 调用步骤

1. 调用 `aclInit` 初始化 ACL 环境。
2. 调用 `aclrtSetDevice` 设置设备。
3. 调用 `aclrtCreateStream` 创建 Stream。
4. 准备输入数据（var、m、grad Tensor 和 lr、signDecay、alpha、beta 标量），分配 Device 内存并拷贝数据。
5. 调用 `aclnnApplyAddSignGetWorkspaceSize` 获取 workspace 大小和执行器。
6. 按返回的 workspaceSize 分配 workspace 内存。
7. 调用 `aclnnApplyAddSign` 执行计算。
8. 调用 `aclrtSynchronizeStream` 同步等待计算完成。
9. 从 Device 拷贝结果（var、m 已 inplace 更新）。
10. 释放资源。

### 调用示例

- ACLNN 调用示例：[examples/test_aclnn_apply_add_sign.cpp](examples/test_aclnn_apply_add_sign.cpp)
- GE IR 图构建示例：[examples/test_geir_apply_add_sign.cpp](examples/test_geir_apply_add_sign.cpp)

## 工程构建

```bash
# 编译算子包
bash build.sh --soc=ascend910b

# 安装算子包
./build/custom_opp_ubuntu_aarch64.run

# 编译并运行调用示例
cd examples && bash run.sh
```

## 目录结构

```
apply_add_sign/
├── CMakeLists.txt              # 构建配置
├── build.sh                    # 构建脚本
├── README.md                   # 本文件
├── docs/
│   ├── REQUIREMENTS.md         # 需求分析文档
│   ├── DESIGN.md               # 详细设计文档
│   └── aclnnApplyAddSign.md    # aclnn API 接口文档
├── examples/
│   ├── run.sh                  # 示例编译运行脚本
│   ├── test_aclnn_apply_add_sign.cpp   # ACLNN 调用示例
│   └── test_geir_apply_add_sign.cpp    # GE IR 图构建示例
├── op_api/                     # ACLNN 接口层
├── op_host/                    # Host 侧逻辑（算子定义、Tiling、InferShape）
├── op_kernel/                  # Kernel 侧实现（NPU 计算逻辑）
└── tests/
    ├── ut/                     # 单元测试
    └── st/                     # 系统测试
```
