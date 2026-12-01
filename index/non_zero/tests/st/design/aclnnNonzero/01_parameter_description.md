# aclnnNonzero 参数功能说明

## 基本信息

- **算子名称**：aclnnNonzero（NonZero，V1 接口）
- **目标产品系列**：Ascend 950PR / Ascend 950DT（文档"产品支持情况"：支持；`op_api/aclnn_nonzero.cpp` 中 `NonZeroArch::IsRegbaseOrArch92(DAV_3510)=true` 走 `REGBASE_DTYPE_SUPPORT_LIST`）
- **功能说明**：找出 `self` 中非零元素的位置。设 `self` 的维度为 D，`self` 中非零元素的个数为 N，则返回 `out` 的 shape 为 N×D，每一行表示一个非零元素的位置坐标（行主序布局）。**动态 shape 输出算子**：输出实际行数 N 依赖输入数据内容，执行后通过 `aclGetViewShape` 获取实际输出 shape。
- **两段式接口**：`aclnnNonzeroGetWorkspaceSize(self, out, workspaceSize, executor)` + `aclnnNonzero(workspace, workspaceSize, executor, stream)`
- **确定性计算**：aclnnNonzero 默认确定性实现。

## 参数列表

| 参数名 | 类型 | 输入/输出 | 必选/可选 | 维度/长度 | 数据格式 | 数据类型 | 取值范围 | 空tensor | 非连续 | 补充说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self | aclTensor | 输入 | 必选 | 0-8 维 | ND | FLOAT、FLOAT16、DOUBLE、INT32、INT64、INT16、INT8、UINT8、BOOL、BFLOAT16、UINT16、UINT32、UINT64（共 13 种；950 无 dtype 排除声明） | 依赖具体数据类型；数值语义见 R5（0/±0.0 判为零，非零值及 inf/nan 判为非零） | 支持（代码 `self->IsEmpty()` 时直接返回成功，workspaceSize=0） | 支持（√；op_api 中经 `l0op::Contiguous` 转连续后计算） | 待计算的目标张量 |
| out | aclTensor | 输出 | 必选 | 2 维 | ND | INT64 | 申请行数 R ≥ 实际非零元素个数 N；常规按最大输出 R=numel(self) 申请（输出实测不能超过 2GB） | 支持（`out->IsEmpty()` 时直接返回成功） | 不支持（×；op_api V1 无 out 非连续处理分支，文档标注 ×） | 输出索引张量，shape=[N, D]（动态） |

> workspaceSize、executor 为两段式接口框架参数，不参与参数定义。

## 约束关系

- **R1（类型等值）**：`out.dtype` 必须为 INT64。来源：参数表数据类型列 + `op_api/aclnn_nonzero.cpp` `CheckDtypeValid` 中 `OP_CHECK_DTYPE_NOT_MATCH(out, DT_INT64)`。违反时报 161002（ACLNN_ERR_PARAM_INVALID）。条件因子：无。
- **R2（维度值域）**：`self.dimensions` ∈ [0, 8]。来源：参数表"维度（shape）0-8" + `OP_CHECK_MAX_DIM(self, MAX_DIM_LEN=8)`。违反时报 161002。条件因子：无。
- **R3（维度值域）**：`out.dimensions` 必须为 2（out 是二维张量）。来源：参数表 out 维度"2" + `CheckShape` 中 `out->GetViewShape().GetDimNum() != 2` 报错。违反时报 161002。条件因子：无。
- **R4（计算约束，输出 shape）**：`out.shape = [R, D]`，其中 `D = self.dimensions`；申请行数 R 按最大输出申请时 `R = numel(self)`（全部元素非零时的最大输出），且实测输出大小不能超过 2GB。执行后实际 view shape 为 `[N, D]`（N 为实际非零元素个数，动态依赖数据）。条件因子：无。
- **R5（数值语义）**：非零判定规则——数值 0（含 +0.0、-0.0）判为零元素（不输出位置）；任何非零值（含 +inf、-inf、nan）判为非零元素（输出位置）。来源：功能说明 + `tests/assets/golden.py` `non_zero_golden`（`np.transpose(np.nonzero(x))`，transpose=False 对应 V1 行主序语义）。条件因子：无。
- **R6（产品条件约束，非目标产品）**：Atlas训练/推理/A2/A3 系列因输出索引要求在 int32 精度范围内，输入某一维不能超过 int32 表示范围；**目标产品 950PR/950DT 代码跳过该校验**（`curArch != DAV_3510 && !IsArch92` 才执行 `CheckDims`）。产品隔离原则：本约束不影响 950 用例域。
- **R7（容量约束）**：输出实测大小不能超过 2GB；申请 out 时需考虑 workspace 大小，避免超过 Device 可用内存。条件因子：无。（超限大 shape 属 L2 极端场景，无法在本环境造数执行，仅设计说明，见 03 场景枚举）

## 错误码（第一段接口入参校验）

| 返回值 | 错误码 | 描述 | 覆盖方式 |
| --- | --- | --- | --- |
| ACLNN_ERR_PARAM_NULLPTR | 161001 | 传入的 self 或 out 是空指针 | L2（CSV 层无法表达空指针，设计文档说明） |
| ACLNN_ERR_PARAM_INVALID | 161002 | self 的数据类型不在支持的范围之内 | L2 EX 场景（dtype 域外值） |
| ACLNN_ERR_PARAM_INVALID | 161002 | self 的 shape 某一维范围不满足要求，或 out 不是二维张量 | L2 EX 场景（dimensions=9 / out 非 2 维） |

> 注：`op_api` 代码中 `CheckDtypeValid` 同时校验 out dtype 非 INT64 报 161002（文档错误码表未单列，按代码事实保留为 EX 场景）。

## 与其他接口的关系

- V2（aclnnNonzeroV2）输出为 [D, N] 列主序（转置）布局，out 支持非连续，详见 `design/aclnnNonzeroV2/`。
- kernel（REG_OP NonZero）含 transpose/dtype 属性，详见 `design/NonZero/`。
