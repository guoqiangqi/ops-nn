# ApplyFtrlV2 算子设计文档

## 算子概述

apply_ftrl_v2 是 apply_ftrl 的改进版本，增加了对 L2 shrinkage 的支持。

## 特性

- 支持FTRL优化算法
- 新增 L2 shrinkage 参数
- 保持与 TensorFlow ApplyFtrlV2 的兼容性

## 计算公式

**精度提升**：将 b16 类型提升至 b32 类型计算。

```
grad_with_shrinkage = grad + 2 * l2_shrinkage * var
accum_new = accum + grad * grad
linear += grad_with_shrinkage - (accum_new^(-lr_power) - accum^(-lr_power)) / lr * var
quadratic = 1.0 / (accum_new^(lr_power) * lr) + 2 * l2
var = (sign(linear) * l1 - linear) / quadratic if |linear| > l1 else 0.0
accum = accum_new
```

## 输入输出参数

### 输入参数

| 参数 | 数据类型 | 描述 | 是否必须 |
|------|----------|------|----------|
| var | float, float16, bfloat16 | 待更新的参数 | 是 |
| accum | float, float16, bfloat16 | 累积梯度 | 是 |
| linear | float, float16, bfloat16 | 线性项 | 是 |
| grad | float, float16, bfloat16 | 梯度 | 是 |
| lr | float, float16, bfloat16 | 学习率 | 是 |
| l1 | float, float16, bfloat16 | L1正则化系数 | 是 |
| l2 | float, float16, bfloat16 | L2正则化系数 | 是 |
| l2_shrinkage | float, float16, bfloat16 | L2收缩系数 | 是 |
| lr_power | float, float16, bfloat16 | 学习率幂 | 是 |

### 输出参数

| 参数 | 数据类型 | 描述 |
|------|----------|------|
| var | float, float16, bfloat16 | 更新后的参数 |

### 属性

| 参数 | 数据类型 | 描述 |
|------|----------|------|
| use_locking | bool | 默认为false，不影响计算逻辑 |

## 支持的数据类型

float, float16, bfloat16

## 支持的芯片架构

ascend950

## 实现模式

该算子为 Elementwise 模式

## 约束条件

1. **实现方案**：使用atvoss模板实现：tiling侧使用atvoss模板能力；kernel侧使用atvoss模板的自定义op能力。
    - 自定义三个计算节点：CalcAccumOp, CalcLinearOp, CalcVarOp分别实现accum、linear和var的数值计算。当输入为float32类型时不存在精度转换问题，当输入为float16或bfloat16类型时需要在计算前做精度提升。在自定义op中计算，并对参与后续计算、非直接搬出的dag计算图搬出前使用Cast降为原始精度。公式中的Power计算在dag计算图中使用atvoss封装操作完成，并将power结果作为自定义Op的输入；其余计算均在三个自定义Op内部完成，dag计算图中除自定义Op外仅包含CopyIn、CopyOut、Cast以及Power计算
    - CalcAccumOp的输入为原始类型，在LoadTensor时使用DataCopy+UnPack实现升精度，标量直接升精度；在StoreTensor时直接保存升精度计算结果，此结果作为CalcLinearOp和CalcVarOp节点的输入
    - CalcLinearOp的输入包括原始类型与float32类型，其中CalcAccumOp节点的计算结果accum_new为float32类型，在LoadTensor时不需要升精度，其余输入为原始类型，在LoadTensor时使用DataCopy+UnPack实现升精度，标量直接升精度；在StoreTensor时直接保存升精度计算结果，此结果作为CalcVarOp节点的输入
    - CalcVarOp的输入包括原始类型与float32类型，其中前两个节点的计算结果为float32类型，在LoadTensor时不需要升精度，其余输入为原始类型，在LoadTensor时使用DataCopy+UnPack实现升精度，标量直接升精度；在StoreTensor时直接使用DataCopy+Pack实现降精度保存，此结果作为可直接搬出
    - 在dag计算图搬出前，使用cast将CalcAccumOp、CalcLinearOp的计算结果降精度到原始精度搬出，将CalcVarOp的计算结果直接搬出
2. **输入参数要求**：第0、1、2、3个输入(var, accum, linear, grad)为张量，且shape必须相同；第4、5、6、7、8个输入(lr, l1, l2, l2_shrinkage, lr_power)为标量
3. **原地更新**：accum 参数与 linear 参数需要原地更新，但不在原型中定义，在 kernel 侧通过 Init 传入同名参数实现同地址更新

## 参考算子

- `apply_momentum` - 优化算子开发的标准模板
- `apply_ftrl` - FTRL 优化算法的原始实现

## 开发状态

- [x] 算子原型定义
- [x] 算子信息库
- [x] InferShape 实现
- [x] Tiling 实现
- [x] Kernel 实现
- [x] 配置文件
- [x] ascendc_config.json 注册
- [ ] 单元测试

## 文件清单

### 核心实现文件
1. `op_graph/apply_ftrl_v2_proto.h` - 算子原型定义
2. `op_host/apply_ftrl_v2_def.cpp` - 算子信息库
3. `op_host/apply_ftrl_v2_infershape.cpp` - InferShape 实现
4. `op_host/arch35/apply_ftrl_v2_tiling.h` - Tiling 头文件
5. `op_host/arch35/apply_ftrl_v2_tiling.cpp` - Tiling 实现
6. `op_kernel/arch35/apply_ftrl_v2_dag.h` - DAG 计算图
7. `op_kernel/arch35/apply_ftrl_v2_tiling_key.h` - Tiling Key
8. `op_kernel/arch35/apply_ftrl_v2_tiling_data.h` - Tiling 数据结构
9. `op_kernel/apply_ftrl_v2_apt.cpp` - Kernel 入口

### 配置文件
10. `op_host/config/ascend950/apply_ftrl_v2_binary.json` - 二进制配置
11. `op_host/config/ascend950/apply_ftrl_v2_simplified_key.ini` - Simplified Key 配置

### 构建文件
12. `CMakeLists.txt` - 主 CMake 配置
13. `op_graph/CMakeLists.txt` - 图引擎 CMake 配置
14. `op_host/CMakeLists.txt` - Host 侧 CMake 配置

### 全局配置
15. `scripts/kernel/binary_config/ascendc_config.json` - 算子注册配置（在项目根目录的 scripts 目录中）
