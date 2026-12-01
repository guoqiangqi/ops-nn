# aclnnNonzeroV2 场景枚举

## 约束关系清单

| 约束 ID | 描述 | 条件因子 |
| --- | --- | --- |
| R1 | out.dtype 必须为 INT64 | 无 |
| R2 | self.dimensions ∈ [0, 8] | 无 |
| R3 | out.dimensions 语义为 2（[D, N]），代码上界 8 | 无 |
| R4 | out 申请 shape = [D, numel(self)]，D = self.dimensions；执行后实际 view shape = [D, N] | 无 |
| R5 | 数值语义：0/±0.0 判为零；非零值及 inf/nan 判为非零 | 无 |
| R6 | （非目标产品 950 不生效）A2/A3/910/310p 输入单维 ≤ int32 表示范围 | 无 |
| R7 | 输出实测 ≤ 2GB，申请需考虑 workspace 不超 Device 内存 | 无 |

## 子场景枚举

### C1: 输出 shape 申请与动态输出（R4，转置布局）

| 子场景 | 描述 | 覆盖方式 |
| --- | --- | --- |
| S1 | out 按最大输出申请 [D, numel]，实际输出 [D, N]，N < numel（稀疏数据） | L0/L1 默认随机数据 |
| S2 | 全零输入 → N=0，实际输出 [D, 0] | L1 数据分布场景（data_range=[0,0]） |
| S3 | 全非零输入 → N=numel，实际输出 = 申请大小 | L1 数据分布场景（data_range 无零段） |
| S4 | 输出实际大小接近 2GB 上限（R7 极端） | L2 设计说明（本地无 NPU 无法执行） |

### C2: 数值语义（R5）

| 子场景 | 描述 | 覆盖方式 |
| --- | --- | --- |
| S1 | 全零张量（精确 0）→ 无输出列 | data_range [0,0] 段 |
| S2 | 含 +0.0 / -0.0 / 混合零 → 均判为零 | data_range [+0,+0] / [-0,-0] / [-0,+0] 段 |
| S3 | 含 +inf / -inf → 判为非零 | data_range [inf,inf] / [-inf,-inf] 段 |
| S4 | 含 nan → 判为非零 | data_range [nan,nan] 段 |
| S5 | 整型 0 / 非 0、bool False/True 混合 | 各整型/bool dtype 默认值域段 |
| S6 | 类型最小值/最大值、次正规数 → 判非零 | DEFAULT_VALUE_RANGES 极值/最小正数段 |

### C3: V2 特有差异场景（相对 V1，说明性条目，不参与场景覆盖求解）

- **转置输出布局 [D, N]**：golden `transpose=True`（`np.asarray(np.nonzero(x))`）——全部 V2 用例的 golden 语义，随每条用例验证。
- **out 非连续（V2 支持，V1 不支持）**：op_api 对非连续 out 经 `l0op::Contiguous` 处理。CSV 因子层无 out stride 表达位，属设计保留项——由上板执行器构造非连续 out 验证（见 06 评审报告遗留项）。
- **dtype GAP（UINT16/UINT32/UINT64）**：文档声明支持但代码 950 走 ASCEND910B 列表（10 种）。功能用例按文档 13 种 dtype 生成并标注风险（01 GAP 记录）；上板确认后决定是否转 L2。

### 空tensor维度场景

| 子场景 ID | locked因子 | 预期输出 | 测试重点 |
|----------|-----------|---------|---------|
| ET-S1 | self.shape=[0,3], self.dimensions=2 | out 申请 [2,0]；实际 [2,0]（空输入，workspaceSize=0 直接成功） | 2 维空输入（转置布局） |
| ET-S2 | self.shape=[0], self.dimensions=1 | out 申请 [1,0]；实际 [1,0] | 1 维空输入 |
| ET-S3 | self.shape=[2,0,5], self.dimensions=3 | out 申请 [3,0]；实际 [3,0] | 中间轴为 0 |
| ET-S4 | self.shape=[], self.dimensions=0 | out 申请 [0,1]；实际 [0,N]（0 维输入，D=0） | 0 维标量 tensor（探索性覆盖） |

### 边界值场景

| 子场景 ID | locked因子 | 约束来源 | 测试重点 |
|----------|-----------|---------|---------|
| BD-S1 | self.shape=[1], self.dimensions=1 | 默认兜底 | 单元素 shape |
| BD-S2 | self.shape=[1,1,1], self.dimensions=3 | 默认兜底 | 全 1 维度 |
| BD-S3 | self.shape=[1024,1024], self.dimensions=2 | 默认兜底 | 中 shape（1M 元素） |
| BD-S4 | self.shape=[4096,4096], self.dimensions=2 | R4/R7 | 大 shape（输出 2×16M×8B=256MB ≤ 2GB） |
| BD-S5 | self.shape=[4096,4096,2], self.dimensions=3 | R4/R7 | 大 shape 3 维（输出 3×32M×8B=768MB ≤ 2GB） |

### 异常场景

| 子场景 ID | locked因子 | 预期错误码 | 测试重点 |
|----------|-----------|-----------|---------|
| EX-S1 | self.dimensions=9 | 161002 (ACLNN_ERR_PARAM_INVALID) | Rank > 8 维度溢出（R2 违反） |
| EX-S2 | self.dtype=complex64 | 161002 (ACLNN_ERR_PARAM_INVALID) | self dtype 不支持 |
| EX-S3 | self.dtype=string | 161002 (ACLNN_ERR_PARAM_INVALID) | self dtype 不支持（非法类型） |
| EX-S4 | out.dimensions=3 | 161002 (ACLNN_ERR_PARAM_INVALID) | out 维度异常（R3 语义违反） |
| EX-S5 | out.dtype=float32 | 161002 (ACLNN_ERR_PARAM_INVALID) | out dtype 非 INT64（R1 违反；V2 文档明确列入错误码表） |


## 设计说明（仅说明不生成用例的极端场景）

- BD-S6（原边界值场景表行，移入设计说明）：上边界（仅设计说明：本地无法造数执行，不生成 CSV 条目）。locked因子 self.shape=[1,2147483647], self.dimensions=2，约束来源 R6（950 不执行 CheckDims）。该 shape 元素量约 2^31-1，输出按最大申请达 2GB 上限（R7/R9），本地无 NPU 环境无法造数与执行，且 TTK 执行资源不可达；仅在设计中说明，待有板环境后人工补充验证。

## 设计说明（仅说明不生成用例的异常场景）

- 空指针异常（161001 ACLNN_ERR_PARAM_NULLPTR）：self 或 out 传空指针。TTK CSV 无 nullptr 表达位，由算子仓 UT（tests/ut/op_host/test_aclnn_nonzero_v2.cpp）覆盖，不在 ST CSV 中生成。
- 输入单维超过 int32 表示范围（161002 ACLNN_ERR_PARAM_INVALID）：仅 A2/A3/910/310p 生效（R6，op_api 中 950 跳过 CheckDims）；且该 shape 本地无法造数执行，L2 仅设计说明。

## 场景覆盖验证

- ET/BD/EX 因子均为锚点因子（self.shape / self.dimensions / self.dtype / out.dimensions / out.dtype 均未出现在 @solves target）。
- 数据分布场景依赖引擎 DEFAULT_VALUE_RANGES 的 [0,0]、[inf,inf] 等分段，在 L0 InfNan 覆盖与 L1 数据范围覆盖目标中自动命中。
- out 非连续场景（见 C3 说明）在 CSV 因子层无表达位，设计文档保留，由上板执行器构造。
