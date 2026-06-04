# EluGradV2

## 产品支持情况

| 产品 | 是否支持 |
|:--|:--:|
| Atlas A2 训练系列产品 / Atlas A2 推理系列产品 | 支持 |

> 当前算子代码已注册 `ascend310b` 与 `ascend910b` AICore 配置，实际验收场景为 `Ascend 910B4`。

## 功能说明

- 算子功能：完成 ELU 激活函数的反向梯度计算。
- 输入含义：
  - `dy` 表示上游梯度；
  - `x` 在 `is_result=false` 时表示 ELU 前向输入，在 `is_result=true` 时表示 ELU 前向输出。

- 计算公式：

当 `x > 0` 时：

$$
y = dy \times scale
$$

当 `x \le 0` 且 `is_result = false` 时：

$$
y = dy \times \alpha \times scale \times input\_scale \times \exp(x \times input\_scale)
$$

当 `x \le 0` 且 `is_result = true` 时：

$$
y = dy \times input\_scale \times (x + \alpha \times scale)
$$

- 实现说明：
  - Host 侧完成算子定义、shape/dtype 推导和 tiling 计算；
  - Kernel 侧按 `schMode` 分发到 generic 路径、single-tile 路径和对齐 fast path；
  - 对 `float16` / `bfloat16` 通用路径，内部通过提升到 `float32` 计算来兼顾精度。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|:--|:--:|:--|:--|:--|
| `dy` | 输入 | ELU 反向计算的上游梯度 | `FLOAT`、`FLOAT16`、`BFLOAT16` | `ND` |
| `x` | 输入 | 当 `is_result=false` 时表示 ELU 前向输入；当 `is_result=true` 时表示 ELU 前向输出 | `FLOAT`、`FLOAT16`、`BFLOAT16`，且需与 `dy` dtype 一致 | `ND` |
| `y` | 输出 | ELU 反向计算结果，即前向输入对应的梯度 | 通常与 `dy` 同 dtype；底层实现支持部分 mixed-output 场景 | `ND` |
| `alpha` | 属性 | ELU 激活系数 | `float` | - |
| `scale` | 属性 | 输出缩放系数 | `float` | - |
| `input_scale` | 属性 | 输入缩放系数 | `float` | - |
| `is_result` | 属性 | `false` 表示 `x` 为前向输入，`true` 表示 `x` 为前向输出 | `bool` | - |

## 约束说明

- `dy` 与 `x` 的 shape 必须一致。
- `dy` 与 `x` 的 dtype 必须一致，当前支持 `float16`、`float32`、`bfloat16`。
- 通过 `aclnn` 调用时，输入维度数最大支持 8 维。
- 输出 `y` 的 shape 必须与输入一致。
- 推荐输入输出使用 `ND` 格式。
- 当 `is_result=true` 时，`alpha` 不能小于 0。
- 非连续 Tensor 支持通过 `aclnn` 封装层的 `Contiguous` 路径完成处理。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|:--|:--|:--|
| `aclnn` 直调 | [test_aclnn_elu_grad_v2.cpp](./examples/test_aclnn_elu_grad_v2.cpp) | 用于完成算子编译、部署和基础功能验证 |

补充说明：

- `aclnn` 接口文档见 [docs/aclnnEluBackward.md](./docs/aclnnEluBackward.md)。
- 目录结构如下：

```text
.
├── docs
│   └── aclnnEluBackward.md
├── examples
│   └── test_aclnn_elu_grad_v2.cpp
├── op_host
│   ├── elu_grad_v2_def.cpp
│   ├── elu_grad_v2_infershape.cpp
│   ├── elu_grad_v2_tiling.cpp
│   └── op_api
├── op_kernel
│   ├── elu_grad_v2.cpp
│   ├── elu_grad_v2.h
│   ├── elu_grad_v2_tiling_data.h
│   └── elu_grad_v2_tiling_key.h
└── tests
    └── ut
```

## 贡献说明

- 本算子文档与代码提交请遵循仓库统一规范：[docs/CONTRIBUTING_DOCS.md](../../../docs/CONTRIBUTING_DOCS.md)。
- 若修改 README、接口文档或测试，请同步保持以下内容一致：
  - `README.md`
  - `docs/aclnnEluBackward.md`
  - `tests/ut/` 下的单元测试
- 若新增 dtype、格式或调度模式，请同步补充：
  - Host 侧推导与 tiling 说明
  - Kernel 调度说明
  - 对应精度与参数校验测试
