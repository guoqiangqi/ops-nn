# aclnnL2Normalize（不适用）

> **接口适用性结论**：本需求不提供、不新增`aclnnL2NormalizeGetWorkspaceSize`或`aclnnL2Normalize`。本文记录aclnn不适用结论并指引GE IR调用示例（见[调用示例](#调用示例)）；本文不是接口声明，也不表示后续会新增该接口。

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人 |
|---|---|---|---|
| v1.0 | 初始版本，记录aclnn不适用结论 | 2026-09-02 | Codex（需求分析） |
| v1.1 | 补充“调用示例”章节：aclnn不适用结论保持，示例指引examples/test_geir_l2_normalize.cpp（GE IR registry invoke形态） | 2026-09-03 | CANNBot（4.3 开发总结） |

## 产品支持情况

本表描述的是**aclnn接口支持情况**，不是GE IR算子支持情况。L2Normalize本次仅为Ascend950PR/DT新增GE IR/registry invoke实现。

| 产品 | aclnnL2Normalize是否支持 |
|---|:---:|
| <term>Ascend 950PR/Ascend 950DT</term> | 不适用（未提供接口） |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | 不在本需求范围 |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | 不在本需求范围 |
| <term>Atlas 200I/500 A2 推理产品</term> | 不在本需求范围 |
| <term>Atlas 推理系列产品</term> | 不在本需求范围 |
| <term>Atlas 训练系列产品</term> | 不在本需求范围 |

## 功能说明

GE IR算子`L2Normalize`沿`axis`指定维度执行L2归一化，实际锁定公式为：

$$
y=\frac{x}{\sqrt{\max(\sum_{axis}x^2,eps)}}
$$

当`axis={}`时不执行归约，平方和项为逐元素$x^2$。完整契约见[REQUIREMENTS.md](REQUIREMENTS.md)。

上述说明仅用于识别对应IR算子，**不能据此推断存在同名aclnn接口**。

## 适用性依据

1. 用户明确要求：当三仓没有待开发算子的既有实现时，新建950算子但不新增aclnn接口。
2. `ops-nn`、`ops-math`、`ops-transformer`均无正向L2Normalize Host/Kernel/API实现；只有`ops-nn/norm/l2_normalize_grad`同族反向实现。
3. 三仓和canndev未发现`aclnnL2Normalize`、`aclnnL2NormalizeGetWorkspaceSize`或正向`op_api`基线。
4. 本需求调用范围明确为GE IR/registry invoke。

## 函数原型

**无。**

本需求禁止杜撰如下任何接口：

- `aclnnL2NormalizeGetWorkspaceSize`
- `aclnnL2Normalize`

因此不存在两段式函数原型、workspace查询接口或执行接口。

## 参数说明

无aclnn参数。

GE IR参数`x`、`y`、`axis`和`eps`的定义以[REQUIREMENTS.md的算子规格](REQUIREMENTS.md#4-算子规格)及精确REG_OP为准，不属于本文件的aclnn参数表。

## 返回值

无aclnn返回值或aclnn错误码定义。

## 约束说明

- 不得新增、导出或文档化任何`aclnnL2Normalize*`符号。
- 不得为满足文档模板而构造虚假的`aclTensor`、`aclIntArray`、workspace、executor或stream参数。
- Ascend950实现只能通过GE IR/registry invoke调用。
- 若未来业务确需aclnn，必须作为独立新需求重新调研接口命名、两段式原型、参数校验、产品支持和兼容性；不能从本文反推。

## 调用示例

aclnn调用示例不适用：不存在可调用的`aclnnL2Normalize*`接口（ACLNNTYPE=aclnn_exclude）。

Ascend950上的实际调用方式为GE IR构图后经registry invoke执行。完整可运行示例见[examples/test_geir_l2_normalize.cpp](../examples/test_geir_l2_normalize.cpp)：4个样例（fp32/fp16单轴归约、空`axis`逐元素不归约、多轴归约），自带FP64 golden自校验；真机（Ascend950PR）验证4/4 PASS，运行日志见[run.log](../examples/run.log)。该示例为GE IR构图示例，不属于aclnn调用示例。

### 最小调用片段（C++）

```cpp
#include <map>
#include <vector>
#include "array_ops.h"
#include "ge_api.h"
#include "graph.h"
#include "../op_graph/l2_normalize_proto.h"  // L2Normalize REG_OP原型

// 1. 初始化GE
std::map<ge::AscendString, ge::AscendString> globalOptions = {
    {"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
ge::GEInitialize(globalOptions);
ge::Session session({});

// 2. 构图：op::Data(x) -> op::L2Normalize(axis, eps) -> y
ge::TensorDesc desc(ge::Shape({4, 16}), ge::FORMAT_ND, ge::DT_FLOAT);
auto dataOp = op::Data("x");
dataOp.set_attr_index(0);
dataOp.update_input_desc_x(desc);

auto l2n = op::L2Normalize("l2n");
l2n.set_input_x(dataOp);
l2n.set_attr_axis({1});      // 空列表{}表示不归约
l2n.set_attr_eps(1e-4f);
l2n.update_output_desc_y(desc);

ge::Graph graph("l2_normalize_demo");
graph.SetInputs({dataOp}).SetOutputs({l2n});

// 3. 注册并执行：RunGraph触发registry invoke，GE路由到ascend950实现
uint32_t graphId = 0;
session.AddGraph(graphId, graph, {});
std::vector<ge::Tensor> result;
session.RunGraph(graphId, {inputTensor}, result);  // feed输入数据，输出从result取回
```

> `inputTensor`为由`ge::TensorDesc`加host数据构造的输入tensor；完整构造与输出校验见示例源文件。

### 编译与运行

```bash
bash examples/run.sh
```

`run.sh`一次完成两步：CMake + make编译（链接GE IR库）与真机执行；脚本自带环境检查（CANN环境、vendor算子包通道）。

### 环境要求

1. CANN环境：`source <cann>/set_env.sh`（本工程为`source /workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0/set_env.sh`）。
2. 自定义算子包环境：`source <cann>/vendors/custom_nn/bin/set_env.bash`——GE经该通道发现L2Normalize的ascend950实现，缺失时`RunGraph`报找不到算子。
3. 算子包已部署（`build_deploy.sh --pkg`产物）且NPU设备可用（Ascend950PR/DT）。

## 审计结论

| 审计项 | 结论 |
|---|---|
| 是否需要本文件 | 是，仅用于工作流审计和记录不适用结论 |
| 是否存在aclnn接口 | 否 |
| 是否计划在本需求新增aclnn | 否 |
| 实际调用方式 | GE IR/registry invoke |
| 目标产品 | Ascend950PR/Ascend950DT（DAV_3510、arch35） |
