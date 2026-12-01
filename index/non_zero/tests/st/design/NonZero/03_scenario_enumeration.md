# NonZero 场景枚举（kernel / REG_OP 模式）

## 约束关系清单

| 约束 ID | 描述 | 条件因子 |
| --- | --- | --- |
| R1 | y.dtype ∈ {INT64, INT32} | 无 |
| R2 | x.dimensions ∈ [0, 8] | 无 |
| R3 | y.dimensions = 2 | 无 |
| R4 | y 申请 shape 依 transpose：false → [numel, D]；true → [D, numel] | transpose |
| R5 | 数值语义：0/±0.0 判为零；非零值及 inf/nan 判为非零 | 无 |
| R6 | transpose ∈ {true, false} 两分支均覆盖 | 无 |
| R7 | tiling 分支覆盖：小 mask / 大 mask / full load × dim 1-8 | 无 |
| R8 | （非目标产品）输入单维 ≤ int32 表示范围；950 跳过 | 无 |
| R9 | 输出实测 ≤ 2GB，workspace 较大需关注 Device 内存 | 无 |

## 子场景枚举

### C1: 输出 shape 申请与动态输出（R4）

| 子场景 | 描述 | 覆盖方式 |
| --- | --- | --- |
| S1 | transpose=false：y 申请 [numel, D]，实际 [N, D] | transpose.value=false 用例（L0/L1） |
| S2 | transpose=true：y 申请 [D, numel]，实际 [D, N]（V2 语义） | transpose.value=true 用例（L0/L1） |
| S3 | 全零输入 → N=0，实际输出空 | data_range [0,0] 段 |
| S4 | 全非零输入 → N=numel，实际输出 = 申请大小 | data_range 无零段 |

### C2: 数值语义（R5）

| 子场景 | 描述 | 覆盖方式 |
| --- | --- | --- |
| S1 | 全零张量（精确 0）→ 无输出行/列 | data_range [0,0] 段 |
| S2 | 含 +0.0 / -0.0 / 混合零 → 均判为零 | data_range [+0,+0] / [-0,-0] / [-0,+0] 段 |
| S3 | 含 +inf / -inf → 判为非零 | data_range [inf,inf] / [-inf,-inf] 段 |
| S4 | 含 nan → 判为非零 | data_range [nan,nan] 段 |
| S5 | 整型 0 / 非 0、bool False/True 混合 | 各整型/bool dtype 默认值域段 |
| S6 | 类型最小值/最大值、次正规数 → 判非零 | DEFAULT_VALUE_RANGES 极值段 |

### C3: tiling 分支覆盖（R7，arch35）

| 子场景 | 描述 | 覆盖方式 |
| --- | --- | --- |
| S1 | 小 mask + dim1（key=1） | shape 小（≤ 数千元素）× dim1 |
| S2 | 小 mask + transpose（key=dim 2-8）/ no transpose（key=dim+7） | dim 2-8 × transpose true/false × 小 shape |
| S3 | 大 mask（key=20001-20008，按 dim 1-8） | 大 shape（触发 maskUbSize ≥ 阈值，约 ≥ 核数×UB 容量，百万级元素） |
| S4 | full load（key=40000+dim，dim1-4，阈值 16K/8K/8K/4K） | dim1-4 × 数据量 4K-16K 区间及以下 |
| S5 | 空输入（null 分支） | shape 含 0 轴（ET 场景） |

### 空tensor维度场景

| 子场景 ID | locked因子 | 预期输出 | 测试重点 |
|----------|-----------|---------|---------|
| ET-S1 | x.shape=[0,3], x.dimensions=2, transpose.value=false | y 申请 [0,2]；实际 [0,2] | 2 维空输入，行主序 |
| ET-S2 | x.shape=[0,3], x.dimensions=2, transpose.value=true | y 申请 [2,0]；实际 [2,0] | 2 维空输入，转置 |
| ET-S3 | x.shape=[2,0,5], x.dimensions=3, transpose.value=false | y 申请 [0,3]；实际 [0,3] | 中间轴为 0 |
| ET-S4 | x.shape=[], x.dimensions=0, transpose.value=false | y 申请 [1,0]；实际 [N,0] | 0 维标量 tensor（探索性覆盖，null/空分支） |

### 边界值场景

| 子场景 ID | locked因子 | 约束来源 | 测试重点 |
|----------|-----------|---------|---------|
| BD-S1 | x.shape=[1], x.dimensions=1 | 默认兜底 | 单元素（full load dim1 阈值下） |
| BD-S2 | x.shape=[1,1,1], x.dimensions=3 | 默认兜底 | 全 1 维度 |
| BD-S3 | x.shape=[16384], x.dimensions=1 | R7 full load dim1 阈值 16K | full load 边界（恰好 16384） |
| BD-S4 | x.shape=[8192,2], x.dimensions=2 | R7 full load dim2 阈值 8K | full load 边界（乘积 16384） |
| BD-S5 | x.shape=[1024,1024], x.dimensions=2 | R7 | 中 shape 1M 元素（大 mask 候选） |
| BD-S6 | x.shape=[4096,4096], x.dimensions=2 | R9 | 大 shape 16M 元素（输出 256MB ≤ 2GB） |
| BD-S7 | x.shape=[4096,4096,2], x.dimensions=3 | R9 | 大 shape 3 维 |

### 异常场景

| 子场景 ID | locked因子 | 预期错误码 | 测试重点 |
|----------|-----------|-----------|---------|
| EX-S1 | x.dimensions=9 | 161002 (ACLNN_ERR_PARAM_INVALID) | Rank > 8 维度溢出（R2 违反） |
| EX-S2 | x.dtype=complex64 | 161002 (ACLNN_ERR_PARAM_INVALID) | dtype 不支持 |
| EX-S3 | x.dtype=string | 161002 (ACLNN_ERR_PARAM_INVALID) | dtype 不支持（非法类型） |


## 设计说明（仅说明不生成用例的极端场景）

- BD-S8（原边界值场景表行，移入设计说明）：上边界（仅设计说明：本地无法造数执行，不生成 CSV 条目）。locked因子 x.shape=[1,2147483647], x.dimensions=2，约束来源 R8（950 跳过）。该 shape 元素量约 2^31-1，输出按最大申请达 2GB 上限（R7/R9），本地无 NPU 环境无法造数与执行，且 TTK 执行资源不可达；仅在设计中说明，待有板环境后人工补充验证。

## 设计说明（仅说明不生成用例的异常场景）

- 输入单维超过 int32 表示范围（161002 ACLNN_ERR_PARAM_INVALID）：仅非 950 产品生效（R8）；950 跳过校验且该 shape 本地无法造数执行，L2 仅设计说明。

## 场景覆盖验证

- ET/BD/EX 因子均为锚点因子（x.shape / x.dimensions / x.dtype / transpose.value 均未出现在 @solves target；y.shape 为派生因子不锁定）。
- 数据分布场景依赖 DEFAULT_VALUE_RANGES 分段（[0,0]、[inf,inf] 等）自动命中。
- tiling 分支场景通过 dimensions × shape 大小分层设计（BD-S3/S4 覆盖 full load 阈值、BD-S5/S6/S7 覆盖大 mask）+ L1 随机 shape 组合实现。
