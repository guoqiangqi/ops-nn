# aclnnNonzero 场景枚举

## 约束关系清单

| 约束 ID | 描述 | 条件因子 |
| --- | --- | --- |
| R1 | out.dtype 必须为 INT64 | 无 |
| R2 | self.dimensions ∈ [0, 8] | 无 |
| R3 | out.dimensions 必须为 2 | 无 |
| R4 | out 申请 shape = [numel(self), D]，D = self.dimensions；执行后实际 view shape = [N, D] | 无 |
| R5 | 数值语义：0/±0.0 判为零；非零值及 inf/nan 判为非零 | 无 |
| R6 | （非目标产品 950 不生效）A2/A3/910/310p 输入单维 ≤ int32 表示范围 | 无 |
| R7 | 输出实测 ≤ 2GB，申请需考虑 workspace 不超 Device 内存 | 无 |

## 子场景枚举

### C1: 输出 shape 申请与动态输出（R4）

| 子场景 | 描述 | 覆盖方式 |
| --- | --- | --- |
| S1 | out 按最大输出申请 [numel, D]，实际输出 [N, D]，N < numel（稀疏数据） | L0/L1 默认随机数据（多数 data_range 段含 0） |
| S2 | 全零输入 → N=0，实际输出 [0, D]（动态输出为空但申请非空） | L1 数据分布场景 DS1（data_range=[0,0]） |
| S3 | 全非零输入 → N=numel，实际输出 = 申请大小 | L1 数据分布场景 DS3（data_range=[1,10] 等无零段） |
| S4 | 输出实际大小接近 2GB 上限（R7 极端，如 256M 元素全非零 × INT64） | L2 设计说明（本地无 NPU 无法执行，见"边界值场景"BD 备注） |

### C2: 数值语义（R5）

| 子场景 | 描述 | 覆盖方式 |
| --- | --- | --- |
| S1 | 全零张量（精确 0）→ 无输出行 | data_range [0,0] 段（DEFAULT_VALUE_RANGES） |
| S2 | 含 +0.0 / -0.0 / 混合零 → 均判为零 | data_range [+0,+0] / [-0,-0] / [-0,+0] 段 |
| S3 | 含 +inf / -inf → 判为非零，输出位置 | data_range [inf,inf] / [-inf,-inf] 段 |
| S4 | 含 nan → 判为非零，输出位置 | data_range [nan,nan] 段 |
| S5 | 整型 0 / 非 0、bool False/True 混合 | 各整型/bool dtype 默认值域段 |
| S6 | 类型最小值/最大值、次正规数 → 判非零 | DEFAULT_VALUE_RANGES 极值/最小正数段 |

### 空tensor维度场景

| 子场景 ID | locked因子 | 预期输出 | 测试重点 |
|----------|-----------|---------|---------|
| ET-S1 | self.shape=[0,3], self.dimensions=2 | out 申请 [0,2]；实际 [0,2]（空输入，workspaceSize=0 直接成功） | 2 维空输入 |
| ET-S2 | self.shape=[0], self.dimensions=1 | out 申请 [0,1]；实际 [0,1] | 1 维空输入 |
| ET-S3 | self.shape=[2,0,5], self.dimensions=3 | out 申请 [0,3]；实际 [0,3] | 中间轴为 0 |
| ET-S4 | self.shape=[], self.dimensions=0 | out 申请 [1,0]；实际 [N,0]（0 维输入，D=0；N 依数据 0 或 1） | 0 维标量 tensor（探索性覆盖，golden: np.transpose(np.nonzero(0-d array))） |

### 边界值场景

| 子场景 ID | locked因子 | 约束来源 | 测试重点 |
|----------|-----------|---------|---------|
| BD-S1 | self.shape=[1], self.dimensions=1 | 默认兜底 | 单元素 shape |
| BD-S2 | self.shape=[1,1,1], self.dimensions=3 | 默认兜底 | 全 1 维度（最小非空秩 3） |
| BD-S3 | self.shape=[1024,1024], self.dimensions=2 | 默认兜底 | 中 shape（1M 元素，触发多核/大 mask 路径） |
| BD-S4 | self.shape=[4096,4096], self.dimensions=2 | R4/R7 | 大 shape（16M 元素，输出申请 16M×2×8B=256MB ≤ 2GB） |
| BD-S5 | self.shape=[4096,4096,2], self.dimensions=3 | R4/R7 | 大 shape 3 维（输出 32M×3×8B=768MB ≤ 2GB） |

### 异常场景

| 子场景 ID | locked因子 | 预期错误码 | 测试重点 |
|----------|-----------|-----------|---------|
| EX-S1 | self.dimensions=9 | 161002 (ACLNN_ERR_PARAM_INVALID) | Rank > 8 维度溢出（R2 违反） |
| EX-S2 | self.dtype=complex64 | 161002 (ACLNN_ERR_PARAM_INVALID) | self dtype 不支持（13 种之外） |
| EX-S3 | self.dtype=string | 161002 (ACLNN_ERR_PARAM_INVALID) | self dtype 不支持（非法类型） |
| EX-S4 | out.dimensions=3 | 161002 (ACLNN_ERR_PARAM_INVALID) | out 非二维（R3 违反） |
| EX-S5 | out.dtype=float32 | 161002 (ACLNN_ERR_PARAM_INVALID) | out dtype 非 INT64（R1 违反；代码 OP_CHECK_DTYPE_NOT_MATCH） |


## 设计说明（仅说明不生成用例的极端场景）

- BD-S6（原边界值场景表行，移入设计说明）：上边界（仅设计说明：约 2G 元素 × dtype，本地无法造数执行，不生成 CSV 条目）。locked因子 self.shape=[1,2147483647], self.dimensions=2，约束来源 R6（950 不执行 CheckDims）。该 shape 元素量约 2^31-1，输出按最大申请达 2GB 上限（R7/R9），本地无 NPU 环境无法造数与执行，且 TTK 执行资源不可达；仅在设计中说明，待有板环境后人工补充验证。

## 设计说明（仅说明不生成用例的异常场景）

- 空指针异常（161001 ACLNN_ERR_PARAM_NULLPTR）：self 或 out 传空指针。TTK CSV 无 nullptr 表达位，由算子仓 UT（tests/ut/op_host/test_aclnn_nonzero.cpp）覆盖，不在 ST CSV 中生成。
- 输入单维超过 int32 表示范围（161002 ACLNN_ERR_PARAM_INVALID）：仅 A2/A3/910/310p 生效（R6，op_api 中 950 跳过 CheckDims）；且该 shape 本地无法造数执行，L2 仅设计说明。

## 场景覆盖验证

- ET-S1~S4：`self.shape` 为 IMPL-SHAPE 锚点因子，锁定合法；`out.shape` 由 `@solves` 推导不锁定（派生因子锁定禁令）。
- BD/EX 因子均为锚点因子（self.dimensions / self.dtype / out.dimensions / out.dtype 均未出现在 @solves target）。
- 数据分布场景（DS1 全零 / DS2 inf / DS3 全非零）依赖引擎 DEFAULT_VALUE_RANGES 的 [0,0]、[inf,inf]、[1,10] 等分段，在 L0 InfNan 覆盖与 L1 数据范围覆盖目标中自动命中。
