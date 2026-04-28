# ApplyAdagradD 算子

基于 Ascend C 框架实现的 Adagrad 优化器参数更新算子。

## 算子功能

ApplyAdagradD 执行逐元素的 Adagrad 参数更新，计算公式为：

$$
accum = accum + grad^2
$$

$$
var = var - \frac{lr \cdot grad}{\sqrt{accum}}
$$

其中 `update_slots` 控制是否累加梯度平方更新 `accum`（默认 true）。若 `update_slots = false`，则 `accum` 不更新，仅更新 `var`。

对标 TensorFlow 接口：`tf.raw_ops.ApplyAdagrad`。

### ACLNN 接口

```cpp
// 第一段接口：计算 workspace 大小
aclnnStatus aclnnApplyAdagradDGetWorkspaceSize(
    const aclTensor* var, const aclTensor* accum,
    const aclTensor* lr, const aclTensor* grad,
    bool updateSlots, bool useLocking,
    uint64_t* workspaceSize, aclOpExecutor** executor);

// 第二段接口：执行计算
aclnnStatus aclnnApplyAdagradD(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, const aclrtStream stream);
```

### 输入输出

| 参数 | 类型 | 格式 | 说明 |
|------|------|------|------|
| var | Tensor (输入/输出) | ND | 待更新的参数张量，in-place 更新 |
| accum | Tensor (输入/输出) | ND | 累加的平方梯度张量，in-place 更新 |
| lr | Tensor (输入) | ND | 学习率标量，shape 为 {1} |
| grad | Tensor (输入) | ND | 梯度张量，shape 与 var 相同 |
| update_slots | 属性 | - | 是否累加梯度平方更新 accum，默认 true |
| use_locking | 属性 | - | 并发更新锁，默认 false |

## 支持的数据类型

| 数据类型 | 支持 | 计算路径 |
|---------|------|---------|
| float32 | 是 | float32 原地计算 |
| float16 | 是 | 提升至 float32 计算后转回 |
| bfloat16 | 是 | 提升至 float32 计算后转回 |

## 支持的芯片

| 芯片型号 | 架构 | 编译宏 |
|---------|------|--------|
| Ascend 910B | A2 (arch32) | DAV_2201 |

## 精度标准

| 数据类型 | 相对误差 (rtol) | 绝对误差 (atol) | 说明 |
|---------|----------------|----------------|------|
| float32 | 1e-3 | 1e-3 | 历史 TBE 对标标准 |
| float16 | 1e-2 | 1e-2 | 历史 TBE 对标标准 |
| bfloat16 | 1e-2 | 1e-2 | 历史 TBE 对标标准 |

## 工程结构

```
ops/apply_adagrad_d/
├── CMakeLists.txt                          # 顶层 CMake 构建文件
├── build.sh                                # 编译脚本
├── op_host/
│   ├── CMakeLists.txt                      # Host 侧构建
│   ├── apply_adagrad_d_def.cpp             # 算子定义（IR、Attr、AICore 配置）
│   ├── apply_adagrad_d_infershape.cpp      # Shape 推导
│   └── apply_adagrad_d_tiling.cpp          # Tiling 计算（多核切分 + UB 切分）
├── op_kernel/
│   ├── CMakeLists.txt                      # Kernel 侧构建
│   ├── apply_adagrad_d.cpp                 # Kernel 入口
│   ├── apply_adagrad_d.h                   # Kernel 实现（CopyIn/Compute/CopyOut）
│   ├── apply_adagrad_d_tiling_data.h       # TilingData 结构定义
│   └── apply_adagrad_d_tiling_key.h        # TilingKey 模板参数定义
├── op_graph/
│   ├── apply_adagrad_d_graph_infer.cpp     # Graph 推理
│   └── apply_adagrad_d_proto.h             # Graph 原型
├── examples/
│   ├── test_aclnn_apply_adagrad_d.cpp      # ACLNN eager 调用示例
│   └── test_geir_apply_adagrad_d.cpp       # GEIR 图模式调用示例
├── tests/
│   └── ut/                                 # 单元测试
│       ├── op_host/
│       │   └── test_apply_adagrad_d_tiling.cpp
│       └── op_kernel/
│           └── test_apply_adagrad_d.cpp
```

## 约束与限制

- `var`、`accum`、`grad` 的 shape 和 dtype 必须一致
- `lr` 为标量张量，shape 为 {1}
- 仅支持 ND 数据格式
- `use_locking` 属性当前无特殊并发控制实现
- 空 tensor（shape 含 0 维度）：正常接受，执行 no-op 操作
- 特殊值遵循 IEEE 754 浮点运算规则
