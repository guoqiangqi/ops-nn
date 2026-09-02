# aclnnL2Normalize（不适用）

> **接口适用性结论**：本需求不提供、不新增`aclnnL2NormalizeGetWorkspaceSize`或`aclnnL2Normalize`。本文仅为满足`ops-registry-invoke-workflow`需求阶段交付件审计，并记录aclnn不适用结论；本文不是接口声明，也不表示后续会新增该接口。

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人 |
|---|---|---|---|
| v1.0 | 初始版本，记录aclnn不适用结论 | 2026-09-02 | Codex（需求分析） |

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

不适用：不存在可调用的aclnn接口。

GE IR构图示例应在后续开发阶段放入算子`examples/`，并以`L2Normalize`的REG_OP为入口；该示例不属于aclnn调用示例。

## 审计结论

| 审计项 | 结论 |
|---|---|
| 是否需要本文件 | 是，仅用于工作流审计和记录不适用结论 |
| 是否存在aclnn接口 | 否 |
| 是否计划在本需求新增aclnn | 否 |
| 实际调用方式 | GE IR/registry invoke |
| 目标产品 | Ascend950PR/Ascend950DT（DAV_3510、arch35） |
