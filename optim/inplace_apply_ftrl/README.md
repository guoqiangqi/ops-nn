# InplaceApplyFtrl

## 算子简介

InplaceApplyFtrl 是 FTRL-Proximal（Follow The Regularized Leader - Proximal）在线学习优化算法的参数更新算子，用于推荐系统 / CTR 预估模型训练阶段。该算子通过 L1 正则化产生稀疏解（大规模特征场景下 90%+ 权重置零），支持 L2 正则化和自适应学习率。

**主要特性**：
- 三显式 inplace 输出（var / accum / linear），输入输出同名
- 支持 L1 正则化（产生稀疏解）和 L2 正则化
- 支持自适应学习率（lr_power 控制，通常为 -0.5）
- 支持数值稳定性变体 `multiply_linear_by_lr`（对标 TensorFlow，避免除以极小学习率）
- 全程 FP32 计算（bf16/fp16 Cast up 到 FP32，输出 Cast down）

**典型应用场景**：
- Wide & Deep 模型的 Wide 部分稀疏化训练
- CTR 预估系统的 Embedding 稀疏化
- 大规模稀疏特征场景（亿级词表、用户/广告 ID one-hot）
- 在线学习持续训练循环

**版本说明**：
- 本算子为库上 ApplyFtrl（V1）的 remake 版本
- 相比 V1：新增三显式输出端口、新增 MLBL 数值稳定性变体、新增 aclnn 单算子接口
- 相比弃用版 ApplyFtrlD：采用 AscendC regbase 架构，支持 bf16

---

## 功能描述

### 数学公式

FTRL-Proximal 单步参数更新公式。记 `power = accum^(-lr_power)`，`new_power = accum_new^(-lr_power)`，`Δpower = new_power - power`。

**标准路径（multiply_linear_by_lr = false）**：

```
1. accum_new  = accum + grad^2
2. power      = accum^(-lr_power)
   new_power  = accum_new^(-lr_power)
   Δpower     = new_power - power
3. linear_new = linear + grad - Δpower * var / lr
4. x          = l1 * sign(linear_new) - linear_new
   y          = new_power / lr + 2 * l2
5. var_new    = (|linear_new| > l1) ? x / y : 0
6. accum, linear 原地更新为 accum_new, linear_new
```

**MLBL 路径（multiply_linear_by_lr = true）**：

```
1. accum_new  = accum + grad^2
2. new_power  = accum_new^(-lr_power)；Δpower = new_power - power
3. linear_new = linear + grad * lr - Δpower * var
4. y          = new_power + 2 * l2 * lr
5. var_new    = (|linear_new| > l1 * lr) ? (l1 * lr * sign(linear_new) - linear_new) / y : 0
6. accum, linear 原地更新为 accum_new, linear_new
```

**MLBL 数值稳定性说明**：MLBL 路径将分子分母同乘 `lr`，消除两处 `/lr` 除法，避免在学习率极小时（warmup 初期、cosine 衰减末端、fine-tuning 微学习率）出现数值失稳。两路径在 `lr > 0` 时数学等价。

### 输入输出规格

**输入（8 个）**：

| 参数 | 类型 | 形状约束 | 描述 |
|:-----|:-----|:---------|:-----|
| var | bf16/fp16/fp32 | ND, rank ∈ [1,8] | 待更新变量（稀疏特征权重） |
| accum | bf16/fp16/fp32 | shape == var | 梯度平方累积（自适应学习率状态） |
| linear | bf16/fp16/fp32 | shape == var | 线性项（FTRL 状态变量） |
| grad | bf16/fp16/fp32 | shape == var | 当前 batch 梯度 |
| lr | bf16/fp16/fp32 | 1-element Tensor（shape {1}） | 学习率 |
| l1 | bf16/fp16/fp32 | 1-element Tensor | L1 正则系数（控制稀疏性） |
| l2 | bf16/fp16/fp32 | 1-element Tensor | L2 正则系数 |
| lr_power | bf16/fp16/fp32 | 1-element Tensor | lr 幂次（通常 -0.5） |

**输出（3 个，均 inplace）**：

| 参数 | 类型 | 形状约束 | 描述 |
|:-----|:-----|:---------|:-----|
| var | bf16/fp16/fp32 | shape == 输入 var | 更新后的变量（var_new） |
| accum | bf16/fp16/fp32 | shape == 输入 var | 更新后的累积（accum_new） |
| linear | bf16/fp16/fp32 | shape == 输入 var | 更新后的线性项（linear_new） |

> **Inplace 说明**：输入输出同名（var/accum/linear），是否复用 buffer 由图编译器决定，算子侧不感知。

**属性（2 个）**：

| 属性 | 类型 | 默认值 | 说明 |
|:-----|:-----|:-------|:-----|
| use_locking | Bool | false | 是否使用锁，**仅支持 false**（NPU 无 Ref 锁语义） |
| multiply_linear_by_lr | Bool | false | 数值稳定性变体，编码进 tiling key 编译期分支 |

---

## 支持的数据类型和芯片

### 数据类型

| 数据类型 | 是否支持 | 说明 |
|:---------|:--------:|:-----|
| FLOAT（fp32） | ✅ | 原生 FP32 计算 |
| FLOAT16（fp16） | ✅ | Cast up 到 FP32 计算，输出 Cast down 回 FP16 |
| BFLOAT16（bf16） | ✅ | Cast up 到 FP32 计算，输出 Cast down 回 BF16 |
| FLOAT64（fp64） | ❌ | 不支持（推荐系统场景非必需） |
| INT8 及其他整型 | ❌ | 优化器算子不涉及 |

**说明**：所有输入（var/accum/linear/grad + lr/l1/l2/lr_power）与输出（var/accum/linear）dtype 必须一致（同一 T）。所有中间计算在 FP32 域进行（`accum^(-lr_power)` 幂运算对精度敏感），输出前才 Cast 回降。

### 芯片支持

| 芯片型号 | 服务器型号 | 编译宏架构 | 是否支持 |
|:---------|:-----------|:-----------|:--------:|
| Ascend950PR | Ascend 950PR | DAV_3510（arch35） | ✅ |
| Ascend950DT | Ascend 950DT | DAV_3510（arch35） | ✅ |
| Ascend910/910b/910_93/310p | — | — | ❌ |

**说明**：InplaceApplyFtrl 仅适配 ascend950（arch35 / DAV_3510）。

---

## 调用方式

### GEIR 图模式调用

InplaceApplyFtrl 支持 GEIR 图模式，三显式 inplace 输出（var_out / accum_out / linear_out）。

**图构建示例**：

```cpp
#include "graph/graph.h"
#include "graph/types.h"

using namespace ge;

// 创建 Graph
Graph graph("InplaceApplyFtrlGraph");

// 定义输入 shape 和 dtype
std::vector<int64_t> mainShape = {2, 3};     // var/accum/linear/grad 同形
std::vector<int64_t> scalarShape = {1};      // lr/l1/l2/lr_power 为 1-element Tensor
DataType dtype = DT_FLOAT;

// 创建输入节点（Data 算子）
auto varData    = op::Data("var_input");
auto accumData  = op::Data("accum_input");
auto linearData = op::Data("linear_input");
auto gradData   = op::Data("grad_input");
auto lrData     = op::Data("lr_input");
auto l1Data     = op::Data("l1_input");
auto l2Data     = op::Data("l2_input");
auto lrPowerData= op::Data("lr_power_input");

// 设置输入 desc
TensorDesc mainDesc(Shape(mainShape), FORMAT_ND, dtype);
TensorDesc scalarDesc(Shape(scalarShape), FORMAT_ND, dtype);
varData.update_output_desc_y(mainDesc);
accumData.update_output_desc_y(mainDesc);
linearData.update_output_desc_y(mainDesc);
gradData.update_output_desc_y(mainDesc);
lrData.update_output_desc_y(scalarDesc);
l1Data.update_output_desc_y(scalarDesc);
l2Data.update_output_desc_y(scalarDesc);
lrPowerData.update_output_desc_y(scalarDesc);

// 创建 InplaceApplyFtrl 算子节点
auto ftrlOp = op::InplaceApplyFtrl("inplace_apply_ftrl_op")
    .set_input_var(varData)
    .set_input_accum(accumData)
    .set_input_linear(linearData)
    .set_input_grad(gradData)
    .set_input_lr(lrData)
    .set_input_l1(l1Data)
    .set_input_l2(l2Data)
    .set_input_lr_power(lrPowerData)
    .set_attr_use_locking(false)                 // 仅支持 false
    .set_attr_multiply_linear_by_lr(false);      // 标准路径

// 设置输出 desc（三显式输出）
ftrlOp.update_output_desc_var_out(mainDesc);
ftrlOp.update_output_desc_accum_out(mainDesc);
ftrlOp.update_output_desc_linear_out(mainDesc);

// 创建输出节点
auto netOutput = op::NetOutput("net_output")
    .set_input_x({ftrlOp.output_var_out, ftrlOp.output_accum_out, ftrlOp.output_linear_out});

// 添加节点到图
std::vector<Operator> inputs = {
    varData, accumData, linearData, gradData,
    lrData, l1Data, l2Data, lrPowerData
};
std::vector<Operator> outputs = {netOutput};
graph.SetInputs(inputs).SetOutputs(outputs);
```

**REG_OP 定义**：

```cpp
REG_OP(InplaceApplyFtrl)
    .INPUT(var, TensorType::NumberType())
    .INPUT(accum, TensorType::NumberType())
    .INPUT(linear, TensorType::NumberType())
    .INPUT(grad, TensorType::NumberType())
    .INPUT(lr, TensorType::NumberType())
    .INPUT(l1, TensorType::NumberType())
    .INPUT(l2, TensorType::NumberType())
    .INPUT(lr_power, TensorType::NumberType())
    .OUTPUT(var, TensorType::NumberType())
    .OUTPUT(accum, TensorType::NumberType())
    .OUTPUT(linear, TensorType::NumberType())
    .ATTR(use_locking, Bool, false)
    .ATTR(multiply_linear_by_lr, Bool, false)
    .OP_END_FACTORY_REG(InplaceApplyFtrl)
```

完整示例代码见：`examples/test_geir_inplace_apply_ftrl_example.cpp`

### ACLNN 单算子调用

InplaceApplyFtrl 提供 aclnn 两段式接口（Level-2），支持单算子 Eager 调用。

**函数原型**：

```cpp
// 第一段：计算 workspace 大小
aclnnStatus aclnnInplaceApplyFtrlGetWorkspaceSize(
    const aclTensor *var, const aclTensor *accum, const aclTensor *linear,
    const aclTensor *grad, const aclTensor *lr, const aclTensor *l1,
    const aclTensor *l2, const aclTensor *lrPower,
    bool multiplyLinearByLr,
    aclTensor *varOut, aclTensor *accumOut, aclTensor *linearOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);

// 第二段：执行计算
aclnnStatus aclnnInplaceApplyFtrl(
    void *workspace, uint64_t workspaceSize,
    aclOpExecutor *executor, aclrtStream stream);
```

**调用示例**：

```cpp
#include "acl/acl.h"
#include "aclnn_inplace_apply_ftrl.h"

// 1. 初始化 ACL
aclInit(nullptr);
aclrtSetDevice(0);
aclrtStream stream;
aclrtCreateStream(&stream);

// 2. 准备数据（shape=[2,3]，float32）
const int64_t shape[] = {2, 3};
const int64_t dimCount = 2;
std::vector<float> h_var    = {1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f};
std::vector<float> h_accum  = {0.1f,  0.2f,  0.3f,  0.4f,  0.5f,  0.6f};
std::vector<float> h_linear = {0.5f, -0.5f,  1.0f, -1.0f,  0.2f, -0.2f};
std::vector<float> h_grad   = {0.5f, -0.5f,  1.0f, -1.0f,  2.0f, -2.0f};
std::vector<float> h_lr     = {0.01f};
std::vector<float> h_l1     = {0.1f};
std::vector<float> h_l2     = {0.01f};
std::vector<float> h_lr_power = {-0.5f};

// 3. 分配 device 内存并拷贝
void *d_var, *d_accum, *d_linear, *d_grad, *d_lr, *d_l1, *d_l2, *d_lr_power;
aclrtMalloc(&d_var, 6 * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
// ... 分配其他 tensor 内存
aclrtMemcpy(d_var, 6 * sizeof(float), h_var.data(), 6 * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
// ... 拷贝其他 tensor 数据

// 4. 创建 aclTensor
aclTensor *var    = aclCreateTensor(shape, dimCount, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape, dimCount, d_var);
aclTensor *accum  = aclCreateTensor(shape, dimCount, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape, dimCount, d_accum);
aclTensor *linear = aclCreateTensor(shape, dimCount, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape, dimCount, d_linear);
aclTensor *grad   = aclCreateTensor(shape, dimCount, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape, dimCount, d_grad);

int64_t scalarShape[] = {1};
aclTensor *lr       = aclCreateTensor(scalarShape, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, scalarShape, 1, d_lr);
aclTensor *l1       = aclCreateTensor(scalarShape, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, scalarShape, 1, d_l1);
aclTensor *l2       = aclCreateTensor(scalarShape, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, scalarShape, 1, d_l2);
aclTensor *lrPower  = aclCreateTensor(scalarShape, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, scalarShape, 1, d_lr_power);

// 5. 创建输出 aclTensor（inplace alias 输入）
aclTensor *varOut    = aclCreateTensor(shape, dimCount, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape, dimCount, d_var);
aclTensor *accumOut  = aclCreateTensor(shape, dimCount, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape, dimCount, d_accum);
aclTensor *linearOut = aclCreateTensor(shape, dimCount, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape, dimCount, d_linear);

// 6. 两段式调用
// 6.1 第一段：获取 workspace 大小
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
bool multiplyLinearByLr = false;  // 标准路径

aclnnInplaceApplyFtrlGetWorkspaceSize(
    var, accum, linear, grad, lr, l1, l2, lrPower,
    multiplyLinearByLr,
    varOut, accumOut, linearOut,
    &workspaceSize, &executor);

// 6.2 分配 workspace
void *workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}

// 6.3 第二段：执行算子
aclnnInplaceApplyFtrl(workspace, workspaceSize, executor, stream);

// 7. 同步并回读结果
aclrtSynchronizeStream(stream);
std::vector<float> h_var_out(6);
std::vector<float> h_accum_out(6);
std::vector<float> h_linear_out(6);
aclrtMemcpy(h_var_out.data(),    6 * sizeof(float), d_var,    6 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
aclrtMemcpy(h_accum_out.data(),  6 * sizeof(float), d_accum,  6 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
aclrtMemcpy(h_linear_out.data(), 6 * sizeof(float), d_linear, 6 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

// 8. 清理资源
aclDestroyTensor(var); aclDestroyTensor(accum); aclDestroyTensor(linear); aclDestroyTensor(grad);
aclDestroyTensor(lr); aclDestroyTensor(l1); aclDestroyTensor(l2); aclDestroyTensor(lrPower);
aclDestroyTensor(varOut); aclDestroyTensor(accumOut); aclDestroyTensor(linearOut);
if (workspace) aclrtFree(workspace);
aclrtFree(d_var); aclrtFree(d_accum); aclrtFree(d_linear); aclrtFree(d_grad);
aclrtFree(d_lr); aclrtFree(d_l1); aclrtFree(d_l2); aclrtFree(d_lr_power);
aclrtDestroyStream(stream);
aclrtResetDevice(0);
aclFinalize();
```

完整示例代码见：`examples/test_aclnn_inplace_apply_ftrl_example.cpp`

详细接口文档见：`docs/aclnnInplaceApplyFtrl.md`

### TensorFlow 映射

通过 TensorFlow 插件（tf_plugin/），可将 TensorFlow 的 FTRL 优化器映射到 InplaceApplyFtrl：

- `tf.raw_ops.ApplyFtrl` → `InplaceApplyFtrl(multiply_linear_by_lr=false)`
- `tf.raw_ops.ResourceApplyFtrl` → `InplaceApplyFtrl(multiply_linear_by_lr=false)`
- `tf.raw_ops.ResourceApplyFtrlV2`（含 `multiply_linear_by_lr` 属性）→ `InplaceApplyFtrl(multiply_linear_by_lr=true/false)`

---

## 使用限制

### 计算约束

- **中间计算精度**：bf16/fp16 路径所有中间计算 Cast up 到 FP32 域进行，避免低精度溢出与精度损失（幂运算 `accum^(-lr_power)` 尤其敏感）。
- **除法数值稳定**：标准路径在 lr 极小时 `Δpower/lr`、`power/lr` 可能不稳定，建议使用 `multiply_linear_by_lr=true` 变体。
- **INF/NAN**：当 accum=0 且 lr_power<0 时，幂运算 accum^(-lr_power) 溢出产生 inf，按 INF/NAN 标准处理（不做显式屏蔽）。

### 资源约束

- **shape 约束**：var / accum / linear / grad 四者 shape 必须完全一致，rank ∈ [1,8]（ND）。
- **标量约束**：lr / l1 / l2 / lr_power 必须为 1-element Tensor。
- **dtype 约束**：所有 tensor 输入输出 dtype 必须一致（同一 T），支持 bf16/fp16/fp32。
- **空 Tensor**：totalNum == 0 时 SetBlockDim(1)。

### 特殊约束

- **Inplace 语义**：输入输出同名（var/accum/linear），是否复用 buffer 由图编译器决定，算子侧不感知。
- **use_locking 仅支持 false**：NPU 无 Ref 锁语义。
- **不支持稀疏梯度**：首版仅 dense；TF SparseApplyFtrl 稀疏版本作为后续扩展。
- **确定性计算**：本算子为逐元素计算（无 Reduce / 无矩阵运算），无跨元素累加，默认支持确定性实现。

---

## 注意事项

### 数值稳定性

1. **MLBL 变体使用场景**：当学习率极小（warmup 初期、cosine 衰减末端、fine-tuning 微学习率）时，建议使用 `multiply_linear_by_lr=true` 避免除法数值失稳。
2. **两路径等价性**：MLBL 与标准路径在 `lr > 0` 时数学等价，可通过 golden 测试交叉验证。
3. **幂运算精度**：`accum^(-lr_power)` 对精度敏感，内部全程 FP32 计算（bf16/fp16 Cast up），输出前才 Cast 回降。

### 精度说明

- **精度标准**：商用标准（双标杆 Ratio），L1 级。
- **比对方法**：双标杆比对——以高精度 CPU NumPy（FP64 计算）为 Golden，同时评估 NPU 实现与三方芯片（TF GPU/CPU）实现相对 Golden 的误差。
- **比对输出**：var / accum / linear 三输出均需独立比对 MARE / MERE / RMSE Ratio。
- **L1 级通过标准**：MARE Ratio ≤ 5，MERE Ratio ≤ 1.5，RMSE Ratio ≤ 1.5（用例规模 ≥ 10,000，输出 ≥ 100 万元素）。

### 特殊场景处理

1. **小值域场景**：L1 正则将 `|linear| ≤ l1` 权重直接置零，推荐系统中 90%+ 权重置零是常态。当 golden 中存在 `|var_out| < Small Value Threshold` 时，启用小值域标准（ErrorCount ratio ≤ 2，需双标杆）。
2. **INF/NAN 场景**：当 accum=0 且 lr_power<0 时，幂运算产生 inf。按 INF/NAN 通过标准判定（NPU 与标杆值一致性）。

### 性能说明

- **性能 bound 类型**：搬运 Bound（MTE2 Bound），逐元素计算，内存访问是瓶颈。
- **理论耗时**（1M elements, 950PR PCIE）：FP32 20.0 μs，FP16/BF16 10.0 μs。
- **达标目标**：理论 Bound +20% 内。
- **MLBL 路径性能影响**：MLBL 用 Mul 替代 Div，计算 Bound 略降，但 MTE2 是瓶颈，整体性能差异可忽略。

---

## 参考资料

### 相关文档

- 需求文档：`docs/REQUIREMENTS.md`
- 设计文档：`docs/DESIGN.md`
- 接口文档：`docs/aclnnInplaceApplyFtrl.md`
- 测试设计：`docs/TEST.md`
- 精度验收报告：`docs/precision-report.md`

### 学术论文

- [FTRL-Proximal 原始论文（McMahan et al. KDD 2013）](https://dl.acm.org/doi/10.1145/2487575.2488204)
- [Wide & Deep 论文（Cheng et al. 2016）](https://arxiv.org/abs/1606.07792)

### TensorFlow 参考

- [TensorFlow Ftrl Optimizer 文档](https://www.tensorflow.org/api_docs/python/tf/keras/optimizers/Ftrl)
- [TF Ftrl Kernel 源码](https://github.com/tensorflow/tensorflow/blob/master/tensorflow/core/kernels/training_ops_gpu.cu.cc)

---

## 版本历史

| 版本 | 日期 | 说明 |
|:-----|:-----|:-----|
| v1.0 | 2026-07-13 | 初始版本，基于库上 ApplyFtrl（V1）remake，新增三显式输出、MLBL 变体、aclnn 接口 |

---

**Copyright © 2026 Huawei Technologies Co., Ltd. All Rights Reserved.**
