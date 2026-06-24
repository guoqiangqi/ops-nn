# aclnnApplyAdagradDAD

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

> **说明**：本算子当前仅适配 Ascend 950 平台。Atlas A2/A3 系列（Ascend910B/910_93）已有 TBE 内置实现，通过 GE IR 图模式调用，不走 aclnn 通路。

## 功能说明

aclnnApplyAdagradDAD 实现 Adagrad Dual Averaging（AdagradDA）优化器的参数更新步骤。该算子结合 Adagrad 的自适应学习率机制与 Dual Averaging 的稀疏性诱导特性，适用于稀疏线性模型训练（如推荐系统 Wide & Deep、DeepFM 等场景中的 Embedding 层参数更新）。

算子根据当前梯度更新模型参数（var）、梯度累加器（gradient_accumulator）和梯度平方累加器（gradient_squared_accumulator）三个状态变量。计算逻辑如下：

1. **梯度累加**：

   $$
   g_t = g_{t-1} + \nabla_t
   $$

   $$
   gg_t = gg_{t-1} + \nabla_t^2
   $$

2. **稀疏性截断**（当 $\lambda_1 > 0$ 时）：

   $$
   \text{tmp} = \text{sign}(g_t) \cdot \max(|g_t| - \lambda_1 \cdot T, \; 0)
   $$

3. **直接传递**（当 $\lambda_1 = 0$ 时）：

   $$
   \text{tmp} = g_t
   $$

4. **参数更新**：

   $$
   w_t = \frac{-\eta \cdot \text{tmp}}{\lambda_2 \cdot T \cdot \eta + \sqrt{gg_t}}
   $$

其中：$g_t$ 为梯度累加器，$gg_t$ 为梯度平方累加器，$\nabla_t$ 为当前梯度，$\eta$ 为学习率，$\lambda_1$ 为 L1 正则化强度，$\lambda_2$ 为 L2 正则化强度，$T$ 为全局训练步数。

> **注意**：本算子主要通过 GE IR 图模式调用（TensorFlow 框架），aclnn 接口作为底层计算接口供图引擎调度。

## 函数原型

每个算子分为两段式接口，必须先调用"aclnnApplyAdagradDADGetWorkspaceSize"接口获取计算所需 workspace 大小以及包含了算子计算流程的执行器，再调用"aclnnApplyAdagradDAD"接口执行计算。

```cpp
aclnnStatus aclnnApplyAdagradDADGetWorkspaceSize(
  const aclTensor  *var,
  const aclTensor  *gradientAccumulator,
  const aclTensor  *gradientSquaredAccumulator,
  const aclTensor  *grad,
  const aclTensor  *lr,
  const aclTensor  *l1,
  const aclTensor  *l2,
  const aclTensor  *globalStep,
  aclTensor        *varOut,
  aclTensor        *gradientAccumulatorOut,
  aclTensor        *gradientSquaredAccumulatorOut,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnApplyAdagradDAD(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnApplyAdagradDADGetWorkspaceSize

- **参数说明**

  | 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度(shape) | 非连续Tensor |
  |:-------|:---------|:-----|:---------|:---------|:---------|:-----------|:------------|
  | var（aclTensor*） | 输入 | 模型参数，对应公式中 $w_{t-1}$。 | 支持空Tensor。数据类型与grad一致。shape需与gradientAccumulator、gradientSquaredAccumulator、grad完全一致。 | FLOAT、FLOAT16、BFLOAT16 | ND | 0-8 | × |
  | gradientAccumulator（aclTensor*） | 输入 | 梯度累加器，对应公式中 $g_{t-1}$。 | 支持空Tensor。数据类型与var一致。shape需与var完全一致。 | FLOAT、FLOAT16、BFLOAT16 | ND | 0-8 | × |
  | gradientSquaredAccumulator（aclTensor*） | 输入 | 梯度平方累加器，对应公式中 $gg_{t-1}$。初始值应为正值（默认0.1）。 | 支持空Tensor。数据类型与var一致。shape需与var完全一致。 | FLOAT、FLOAT16、BFLOAT16 | ND | 0-8 | × |
  | grad（aclTensor*） | 输入 | 当前batch的梯度，对应公式中 $\nabla_t$。 | 支持空Tensor。数据类型与var一致。shape需与var完全一致。 | FLOAT、FLOAT16、BFLOAT16 | ND | 0-8 | × |
  | lr（aclTensor*） | 输入 | 学习率，对应公式中 $\eta$。 | 必须为scalar。数据类型与var一致。 | FLOAT、FLOAT16、BFLOAT16 | ND | 0 | - |
  | l1（aclTensor*） | 输入 | L1正则化强度，对应公式中 $\lambda_1$。 | 必须为scalar。数据类型与var一致。 | FLOAT、FLOAT16、BFLOAT16 | ND | 0 | - |
  | l2（aclTensor*） | 输入 | L2正则化强度，对应公式中 $\lambda_2$。 | 必须为scalar。数据类型与var一致。 | FLOAT、FLOAT16、BFLOAT16 | ND | 0 | - |
  | globalStep（aclTensor*） | 输入 | 全局训练步数，对应公式中 $T$。 | 必须为scalar。 | INT32、INT64 | ND | 0 | - |
  | varOut（aclTensor*） | 输出 | 更新后的模型参数，对应公式中 $w_t$。 | 不支持空Tensor。数据类型与var一致。shape与var一致。 | FLOAT、FLOAT16、BFLOAT16 | ND | 0-8 | × |
  | gradientAccumulatorOut（aclTensor*） | 输出 | 更新后的梯度累加器，对应公式中 $g_t$。 | 不支持空Tensor。数据类型与var一致。shape与var一致。 | FLOAT、FLOAT16、BFLOAT16 | ND | 0-8 | × |
  | gradientSquaredAccumulatorOut（aclTensor*） | 输出 | 更新后的梯度平方累加器，对应公式中 $gg_t$。 | 不支持空Tensor。数据类型与var一致。shape与var一致。 | FLOAT、FLOAT16、BFLOAT16 | ND | 0-8 | × |
  | workspaceSize（uint64_t*） | 输出 | 返回需要在Device侧申请的workspace大小。 | - | - | - | - | - |
  | executor（aclOpExecutor**） | 输出 | 返回op执行器，包含了算子计算流程。 | - | - | - | - | - |

- **返回值**

  第一段接口完成入参校验，出现以下场景时报错：

  | 返回值 | 错误码 | 描述 |
  |:-------|:-------|:-----|
  | ACLNN_ERR_PARAM_NULLPTR | 161001 | var、gradientAccumulator、gradientSquaredAccumulator、grad、lr、l1、l2、globalStep、varOut、gradientAccumulatorOut、gradientSquaredAccumulatorOut存在空指针。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | var、gradientAccumulator、gradientSquaredAccumulator、grad、lr、l1、l2的数据类型不在支持范围内。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | var、gradientAccumulator、gradientSquaredAccumulator、grad的数据类型不一致。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | var、gradientAccumulator、gradientSquaredAccumulator、grad的shape不一致。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | lr、l1、l2不是scalar。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | globalStep不是scalar或数据类型不是INT32/INT64。 |

## aclnnApplyAdagradDAD

- **参数说明**

  | 参数名 | 输入/输出 | 描述 |
  |:-------|:---------|:-----|
  | workspace | 输入 | 在Device侧申请的workspace内存地址。 |
  | workspaceSize | 输入 | 在Device侧申请的workspace大小，由第一段接口aclnnApplyAdagradDADGetWorkspaceSize获取。 |
  | executor | 输入 | op执行器，包含了算子计算流程。 |
  | stream | 输入 | 指定执行任务的Stream。 |

- **返回值**

  aclnnStatus：返回状态码。

## 约束说明

- aclnnApplyAdagradDAD默认确定性实现。
- float16和bfloat16输入时，内部cast到float32完成全部计算，输出再cast回原始dtype（精度提升路径）。
- gradientSquaredAccumulator的初始值应为正值（推荐默认0.1），否则sqrt运算可能产生数值不稳定。
- globalStep参与计算时转换为float类型，当步数极大时（超过float32精确表示范围约1.6×10^7）可能存在精度损失。

## 调用示例

本算子支持两种调用方式：aclnn 直调和 GE IR 图模式。

### aclnn 直调示例

通过 aclnn 两段式接口直接调用算子，适用于 C++ 推理场景。

```cpp
#include "acl/acl.h"
#include "aclnn_apply_adagrad_dad.h"

// 1. 初始化 ACL
aclInit(nullptr);
aclrtSetDevice(0);
aclrtStream stream;
aclrtCreateStream(&stream);

// 2. 准备输入数据（以 float32, shape=[4,4] 为例）
std::vector<int64_t> shape = {4, 4};
int64_t numElements = 16;

// 创建输入 Tensor（var, gradientAccumulator, gradientSquaredAccumulator, grad）
// 创建标量 Tensor（lr=0.01, l1=0.001, l2=0.001, globalStep=1）
// ... 省略 Tensor 创建代码，详见 examples/test_aclnn_apply_adagrad_dad.cpp

// 3. 第一段：获取 workspace 大小和执行器
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnApplyAdagradDADGetWorkspaceSize(
    var, gAcc, ggAcc, grad, lrTensor, l1Tensor, l2Tensor, globalStepTensor,
    false, &workspaceSize, &executor);

// 4. 分配 workspace
void* workspaceAddr = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}

// 5. 第二段：执行计算
aclnnApplyAdagradDAD(workspaceAddr, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);

// 6. 读取结果（var_out, g_acc_out, gg_acc_out 已更新到 device 内存）
// ... 使用 aclrtMemcpy 拷贝回 host

// 7. 释放资源
aclDestroyTensor(var); /* ... 其他 Tensor ... */
aclrtFree(varAddr);    /* ... 其他 device 内存 ... */
aclrtDestroyStream(stream);
aclrtResetDevice(0);
aclFinalize();
```

### GE IR 图模式示例

通过 GE IR 图模式调用，适用于 TensorFlow 框架集成场景。

```cpp
#include "graph.h"
#include "ge_api.h"
#include "ge_ir_build.h"
#include "../op_graph/apply_adagrad_da_proto.h"

using namespace ge;

// 1. 初始化 GE
std::map<AscendString, AscendString> global_options = {
    {"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
ge::GEInitialize(global_options);

// 2. 构建计算图
Graph graph("apply_adagrad_da_graph");
auto op_node = op::ApplyAdagradDA("apply_adagrad_da_1");

// 添加 Tensor 输入（var, gradient_accumulator, gradient_squared_accumulator, grad）
// 添加标量输入（lr=0.01, l1=0.001, l2=0.001, global_step=1）
// 设置输出描述
// ... 详见 examples/test_geir_apply_adagrad_dad.cpp

// 3. 创建 Session 并执行
Session* session = new Session({});
uint32_t graph_id = 0;
session->AddGraph(graph_id, graph, {});

std::vector<ge::Tensor> output;
session->RunGraph(graph_id, input, output);

// 4. 读取输出结果并写入文件
// ... 详见 examples/test_geir_apply_adagrad_dad.cpp

// 5. 清理
ge::GEFinalize();
```

### 编译与运行

完整示例代码位于 `examples/` 目录，编译和运行方式如下：

```bash
# 编译
cd examples && mkdir -p build && cd build
cmake .. -DASCEND_CANN_PACKAGE_PATH=$ASCEND_HOME_PATH -DOP_BUILD_PATH=../../build
make

# 运行 aclnn 直调示例
./test_aclnn_apply_adagrad_dad

# 运行 GEIR 图模式示例
./test_geir_apply_adagrad_dad
```

也可直接使用 `run.sh` 一键编译运行：

```bash
cd examples && bash run.sh
```
