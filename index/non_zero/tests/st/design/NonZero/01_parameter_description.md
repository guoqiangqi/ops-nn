# NonZero 参数功能说明（kernel / REG_OP 模式）

## 基本信息

- **算子名称**：NonZero（REG_OP 注册名；kernel 直调通路）
- **目标产品系列**：Ascend 950PR / Ascend 950DT（README.md 产品支持表仅 950PR&950DT 为 √，其余产品 ×；`op_host/non_zero_def.cpp` 主配置挂 DAV_3510/9201/9202）
- **资料来源**：`op_graph/non_zero_proto.h`（ge::REG_OP(NonZero)：参数结构/约束）+ `op_host/non_zero_def.cpp`（ops::OpDef：NPU 支持 dtype/format/默认值）+ `README.md`（功能说明/产品支持）
- **功能说明**：找出 `x` 中非零元素的位置，返回非零元素索引。设 `x` 的维度为 D，非零元素个数为 N，`transpose=false` 时输出 shape 为 N×D（行主序，golden `transpose=False`）；`transpose=true` 时输出 shape 为 D×N（列主序，golden `transpose=True`，即 V2 语义）。**动态 shape 输出算子**（`OutputShapeDependOnCompute`）。
- **golden**：`tests/assets/golden.py` `non_zero_golden(x, transpose=...)`，numpy 实现。
- **tiling 分支（arch35）**：小 mask（tilingKey=1/2-8/9-15 按 dim×transpose）、大 mask（20001-20008 按 dim）、full load（40000+dim，仅 dim1-4，数据量阈值 16K/8K/8K/4K）。

## 参数列表

| 参数名 | 类型 | 输入/输出/属性 | 必选/可选 | 维度/长度 | 数据格式 | 数据类型 | 取值范围 | 空tensor | 非连续 | 补充说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| x | aclTensor | 输入 | 必选 | 0-8 维（proto 注释未限定上界；def.cpp 无维度校验；arch35 tiling 模板按 dim 1-8 分派，0 维走空/null 分支） | ND | FLOAT、FLOAT16、DOUBLE、INT32、INT64、INT16、INT8、UINT8、BOOL、BFLOAT16、UINT16、UINT32、UINT64（def.cpp 主配置 inputDataType 13 种，proto 同） | 依赖具体数据类型；数值语义见 R5 | 支持（op_kernel 存在 non_zero_null.h 空输入分支） | 支持（op_api 经 Contiguous 处理；kernel 侧 ND 任意 stride） | 待计算的目标张量 |
| y | aclTensor | 输出 | 必选 | 2 维（[N,D] 或 [D,N] 依 transpose） | ND | INT64、INT32（proto：TensorType({DT_INT64, DT_INT32})；def.cpp outPutDataType 含 INT32/INT64 两类） | 申请大小 R ≥ 实际非零元素个数 N；常规按最大输出 R=numel(x) 申请（输出实测 ≤ 2GB） | 支持（OutputShapeDependOnCompute 动态输出） | 支持（kernel 直调输出按申请 shape 分配） | 输出索引张量，shape 动态 |
| transpose | bool（属性） | 属性 | 可选（默认 false） | - | - | BOOL | true / false（false → 输出 [N,D] 行主序；true → 输出 [D,N] 列主序，对应 V2 语义） | - | - | def.cpp：`.Attr("transpose").AttrType(OPTIONAL).Bool(false)` |
| dtype | aclDataType（属性） | 属性 | 可选（默认 DT_INT64） | - | - | Type（int32 / int64） | 指定输出数据类型（proto.h `.ATTR(dtype, Type, DT_INT64)`；def.cpp 未注册此属性——GEIR/proto 通路生效，kernel 直调通路不消费，见 GAP） | - | - | 仅 GEIR 图执行时生效 |

> 说明：def.cpp（ops::OpDef，kernel 直调与 AscendC 编译注册）仅注册 `transpose` 属性；proto.h（ge::REG_OP，GE IR 图执行注册）额外含 `dtype` 属性。kernel CSV 的 attributes 覆盖 transpose；dtype 属性由 geir 通路用例覆盖（见 geir 设计）。

## 约束关系

- **R1（类型值域）**：`y.dtype` ∈ {INT64, INT32}（proto OUTPUT TensorType({DT_INT64, DT_INT32})；def.cpp 输出 dtype 列表）。条件因子：无。
- **R2（维度值域）**：`x.dimensions` ∈ [0, 8]（arch35 tiling 模板按 dim 1-8 分派 + 空/null 分支；与 aclnn 通路 OP_CHECK_MAX_DIM=8 对齐）。条件因子：无。
- **R3（维度值域）**：`y.dimensions` = 2（输出 [N,D] / [D,N] 二维索引张量，OutputShapeDependOnCompute）。条件因子：无。
- **R4（计算约束，输出 shape）**：`transpose=false` 时 `y.shape = [numel(x), D]`；`transpose=true` 时 `y.shape = [D, numel(x)]`（按最大输出申请）；执行后实际 view shape 为 [N, D] / [D, N]（动态依赖数据）。条件因子：transpose。
- **R5（数值语义）**：非零判定——0（含 ±0.0）判为零；非零值（含 inf/nan）判为非零。来源：README 功能说明 + golden.py。条件因子：无。
- **R6（属性组合）**：transpose ∈ {true, false} 两个分支都须覆盖（对应 tiling 的 needTranspose=0/1 分支：小 mask 时 tilingKey=inputDims vs inputDims+7）。条件因子：无。
- **R7（tiling 分支覆盖）**：数据量与维度组合应覆盖小 mask / 大 mask / full load 三类模板（arch35：full load 仅 dim1-4，阈值 16K/8K/8K/4K 元素；大 mask 由 maskUbSize ≥ 阈值触发）。条件因子：无。（通过 shape 分层设计实现，见 03 场景枚举）
- **R8（产品条件约束，非目标产品）**：输出索引要求在 int32 精度范围内时输入某一维不能超过 int32 表示范围（README 约束说明；950 已支持超大 shape 跳过校验）。条件因子：无。
- **R9（容量约束）**：输出实测 ≤ 2GB（README 约束说明"接口的输出 size 需要按照最大的输出 size 申请（即全部非 0 的场景，实测输出 size 不能超过 2G）"，同时 workspace 较大，需关注 Device 内存）。条件因子：无。

## 错误码

kernel 直调通路无独立入参错误码表（aclnn 通路的 161001/161002 见 `design/aclnnNonzero*/`）；非法 dtype/dim 在 GE 图编译或 tiling 阶段拦截。L2 异常主要来自域外 dtype 与维度溢出。

## GAP 记录（保留证据不改源码）

- proto.h 注册 `dtype` 属性（Type，默认 DT_INT64）但 def.cpp 未注册：GEIR 通路与 kernel 直调通路的属性集不一致。本设计 kernel CSV 仅覆盖 transpose（def.cpp 事实注册集），dtype 属性在 geir 用例中覆盖。
