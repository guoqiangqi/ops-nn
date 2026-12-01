# aclnnNonzeroV2 参数功能说明

## 基本信息

- **算子名称**：aclnnNonzeroV2（NonZero，V2 接口）
- **目标产品系列**：Ascend 950PR / Ascend 950DT（文档"产品支持情况"：支持）
- **功能说明**：找出 `self` 中非零元素的位置。设 `self` 的维度为 D，`self` 中非零元素的个数为 N，则返回 `out` 的 shape 为 D×N，**每一列**表示一个非零元素的位置坐标（列主序/转置布局，对应 golden `transpose=True` 语义）。**动态 shape 输出算子**：输出实际列数 N 依赖输入数据内容，执行后通过 `aclGetViewShape` 获取实际输出 shape。
- **两段式接口**：`aclnnNonzeroV2GetWorkspaceSize(self, out, workspaceSize, executor)` + `aclnnNonzeroV2(workspace, workspaceSize, executor, stream)`
- **确定性计算**：aclnnNonzeroV2 默认确定性实现。

## 参数列表

| 参数名 | 类型 | 输入/输出 | 必选/可选 | 维度/长度 | 数据格式 | 数据类型 | 取值范围 | 空tensor | 非连续 | 补充说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self | aclTensor | 输入 | 必选 | 0-8 维（文档"-"未明示，按 V1 与代码 `MAX_SUPPORT_DIMS_NUMS=8` 对齐；`OP_CHECK_MAX_DIM(self, 8)`） | ND | FLOAT、DOUBLE、INT8、UINT8、INT16、UINT16、INT32、UINT32、INT64、UINT64、FLOAT16、BOOL、BFLOAT16（文档声明 13 种；950 无排除声明） | 依赖具体数据类型；数值语义见 R5（0/±0.0 判为零，非零值及 inf/nan 判为非零） | 支持（代码 `self->IsEmpty()` 时直接返回成功） | 支持（√） | 待计算的目标张量 |
| out | aclTensor | 输出 | 必选 | 2 维（语义 [D, N]；文档"-"，代码 `OP_CHECK_MAX_DIM(out, 8)` 仅上界校验） | ND | INT64 | 申请列数 R ≥ 实际非零元素个数 N；常规按最大输出 R=numel(self) 申请（输出实测不能超过 2GB） | 支持（`out->IsEmpty()` 时直接返回成功） | 支持（√；op_api V2 对非连续 out 经 `l0op::Contiguous` 处理——与 V1 的关键差异） | 输出索引张量，shape=[D, N]（动态，转置布局） |

> workspaceSize、executor 为两段式接口框架参数，不参与参数定义。

## 约束关系

- **R1（类型等值）**：`out.dtype` 必须为 INT64。来源：参数表 + `op_api/aclnn_nonzero_v2.cpp` `CheckDtypeValid` 中 `OP_CHECK_DTYPE_NOT_MATCH(out, DT_INT64)`。违反时报 161002（V2 文档错误码表明确包含"self 或 out 的数据类型不在支持的范围之内"）。条件因子：无。
- **R2（维度值域）**：`self.dimensions` ∈ [0, 8]。来源：代码 `OP_CHECK_MAX_DIM(self, MAX_SUPPORT_DIMS_NUMS=8)`（文档维度列"-"未明示，按代码与 V1 文档对齐）。违反时报 161002。条件因子：无。
- **R3（维度值域）**：`out.dimensions` ≤ 8（代码 `OP_CHECK_MAX_DIM(out, 8)`），语义上 out 为 [D, N] 二维张量。违反时报 161002。条件因子：无。
- **R4（计算约束，输出 shape）**：`out.shape = [D, R]`，其中 `D = self.dimensions`；申请列数 R 按最大输出申请时 `R = numel(self)`（全部元素非零时的最大输出），实测输出大小不能超过 2GB。执行后实际 view shape 为 `[D, N]`（N 为实际非零元素个数，动态依赖数据；**转置布局，与 V1 行主序不同**）。条件因子：无。
- **R5（数值语义）**：非零判定规则——数值 0（含 +0.0、-0.0）判为零元素；任何非零值（含 +inf、-inf、nan）判为非零元素。来源：功能说明 + `tests/assets/golden.py` `non_zero_golden`（`transpose=True` 时 `np.asarray(np.nonzero(x))`，即 [D, N]）。条件因子：无。
- **R6（产品条件约束，非目标产品）**：Atlas训练/推理/A2/A3 系列输入某一维不能超过 int32 表示范围；**目标产品 950PR/950DT 代码跳过该校验**（`curArch != DAV_3510 && !IsArch92` 才执行 `CheckDims`）。产品隔离原则：本约束不影响 950 用例域。
- **R7（容量约束）**：输出实测大小不能超过 2GB；申请 out 时需考虑 workspace 大小，避免超过 Device 可用内存。条件因子：无。（超限大 shape 属 L2 极端场景，仅设计说明）

## 错误码（第一段接口入参校验）

| 返回值 | 错误码 | 描述 | 覆盖方式 |
| --- | --- | --- | --- |
| ACLNN_ERR_PARAM_NULLPTR | 161001 | 传入的 self 或 out 是空指针 | L2（CSV 层无法表达空指针，设计文档说明） |
| ACLNN_ERR_PARAM_INVALID | 161002 | self 或 out 的数据类型不在支持的范围之内 | L2 EX 场景（dtype 域外值） |
| ACLNN_ERR_PARAM_INVALID | 161002 | self 的 shape 某一维范围不满足要求 | L2 EX 场景（dimensions=9） |

## GAP 记录（文档与代码不一致，保留证据不改源码）

- `op_api/aclnn_nonzero_v2.cpp` 的 `GetDtypeSupportList()` 在 950（DAV_3510，`IsRegbase`=true）走 `ASCEND910B_DTYPE_SUPPORT_LIST`（10 种：FLOAT、FLOAT16、DOUBLE、INT32、INT64、INT16、INT8、UINT8、BOOL、BFLOAT16），**不含 UINT16、UINT32、UINT64**；而 V2 文档参数表对 950 无 dtype 排除声明（仅 910/310p 声明不支持 BFLOAT16）。本设计按文档公开契约（13 种 dtype）生成功能用例，UINT16/UINT32/UINT64 三类用例存在被 161002 拒绝的风险，标注待上板验证，需文档或代码侧确认修复（V1 的 `GetDtypeSupportList` 在 950 走 `REGBASE_DTYPE_SUPPORT_LIST` 含 13 种，无此问题）。

## 与其他接口的关系

- V1（aclnnNonzero）输出为 [N, D] 行主序，out 不支持非连续，详见 `design/aclnnNonzero/`。
- kernel（REG_OP NonZero）含 transpose/dtype 属性，详见 `design/NonZero/`。
