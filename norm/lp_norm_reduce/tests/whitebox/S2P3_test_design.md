# lp_norm_reduce 白盒测试设计

<!-- BEGIN SCRIPT GENERATED SECTION -->
## 1. 生成与输入摘要

| 项目 | 值 |
|------|----|
| 算子 | `lp_norm_reduce` |
| 输出目录 | `/workspace/cannbot-debug/LpNormReduce/ops-nn/norm/lp_norm_reduce/tests/whitebox` |
| 平台 | npu_arch=DAV_3510, soc_version=ASCEND950, chip_model=Ascend950PR, core_count=64, ub_size=248 |
| path 数 | 16 |
| group 数 | 7 |
| case 数 | 42 |
| low config 数 | 14 |
| reachability 分布 | `reachable`=16 |

### 1.1 输入产物清单

| 文件 | 状态 | 路径 |
|------|------|------|
| `S2P1_path_list.json` | OK: json parsed | `/workspace/cannbot-debug/LpNormReduce/ops-nn/norm/lp_norm_reduce/tests/whitebox/S2P1_path_list.json` |
| `S2P1_operator_model.json` | OK: json parsed | `/workspace/cannbot-debug/LpNormReduce/ops-nn/norm/lp_norm_reduce/tests/whitebox/S2P1_operator_model.json` |
| `S2P1_low_configs.json` | OK: json parsed | `/workspace/cannbot-debug/LpNormReduce/ops-nn/norm/lp_norm_reduce/tests/whitebox/S2P1_low_configs.json` |
| `S2P2_param_def.json` | OK: json parsed | `/workspace/cannbot-debug/LpNormReduce/ops-nn/norm/lp_norm_reduce/tests/whitebox/S2P2_param_def.json` |
| `S2P2_cases.json` | OK: json parsed | `/workspace/cannbot-debug/LpNormReduce/ops-nn/norm/lp_norm_reduce/tests/whitebox/S2P2_cases.json` |
| `S2P2_traceability.md` | OK: text loaded | `/workspace/cannbot-debug/LpNormReduce/ops-nn/norm/lp_norm_reduce/tests/whitebox/S2P2_traceability.md` |

## 2. 接口与参数模型

#### Inputs

| 名称 | 类型/必选 | dtype | rank | shape/value |
|------|-----------|-------|------|-------------|
| `x` | REQUIRED | `values`=[float16, float32, bfloat16] | `min`=0<br>`max`=8 | `constraints`=[rank(x) <= 8（spec.yaml shape_constraints.global_constraints；0 维输入支持）, 支持空 tensor：p 非 ±inf 时空输入走框架 Empty pattern 正常输出；p=±inf（INT_MAX/INT_MIN）时任一归约维长度为 0 或（axes 为空且 totalNum==0）tiling 期报错（lp_norm_reduce_tiling_arch35.cpp:395-415）, 0 维输入 + axes 空 → 输出 0 维标量（tiling/kernel 层 storage shape 按 {1} 处理）, axes 含 shape=1 维时可能有精度差（canndev 契约原文，契约内已知行为）] |

#### Outputs

| 名称 | 类型/必选 | dtype | rank | shape/value |
|------|-----------|-------|------|-------------|
| `y` | REQUIRED | `sync_with`=x | - | `rule`=derived<br>`expr`=y.shape = reduce_shape(x.shape, axis=(全部轴 if axes 为空 else 归一+去重后的 axes), keepdims=keepdim)：axes 为空 → 全轴归约（keepdim=false 输出 0 维标量，true 所有维保留为 1）；负轴按 axis + rank(x) 归一；keepdim=true 归约维保留为 1，false 删除归约维；重复 axes 不影响输出 shape<br>`source`=lp_norm_reduce_infershape.cpp:50-75 |

#### Attributes

| 名称 | 类型 | 默认值 | 范围/约束 | 来源 |
|------|------|--------|-----------|------|
| `p` | Int (底层 int64) | 2 | 整数；INT_MAX(2147483647)→+inf（y=max\|x\|）、INT_MIN(-2147483648)→-inf（y=min\|x\|）、0→非零元素计数、1→Σ\|x\|、2→Σx²、3→Σ\|x\|³、其他整数（含负 p 与 ≥4）→Σ\|x\|^p（Power 路径，含 0 元素时结果为 inf，不报错） | lp_norm_reduce_def.cpp:42; lp_norm_reduce_tiling_arch35.cpp:59-61,261-275 |
| `axes` | ListInt | - | 每个元素 ∈ [-rank(x), rank(x))，域外 tiling 期报错；负轴按 axis + rank(x) 归一；空列表 {} 或未设置 → 全轴归约；重复轴不影响输出 shape（计算语义按归一+去重后的有效轴集归约） | lp_norm_reduce_def.cpp:43; lp_norm_reduce_tiling_arch35.cpp:336-368 |
| `keepdim` | Bool | - | true: 归约维保留为长度 1；false: 删除归约维；默认 false | lp_norm_reduce_def.cpp:44; lp_norm_reduce_infershape.cpp:63-68 |
| `epsilon` | Float | 1e-12 | float32；reduce 段不参与计算（属性仅为对齐 REG_OP 契约保留，tiling 不读取；开 p 次根与 epsilon 夹紧由下游 LpNormUpdate 承担） | lp_norm_reduce_def.cpp:45; lp_norm_reduce_tiling_arch35.cpp:383 |

#### API 暴露补充

```json
{
  "status": "not_found",
  "param_gaps": []
}
```

## 3. 路径与 Group 覆盖

### 3.1 代码路径全景

| path | key | reachability | group | conditions | kernel | source |
|------|-----|--------------|-------|------------|--------|--------|
| `T1K1` | `5` | reachable | p_inf | p_==2147483647<br>xDtype_==float16 | ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReducePInfDag<DTYPE_X, half, DTYPE_Y>::OpDag> | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:179 -> op_kernel/lp_norm_reduce_apt.cpp:90 |
| `T1K2` | `5` | reachable | p_inf | p_==2147483647<br>xDtype_==bfloat16 | ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReducePInfDag<DTYPE_X, float, DTYPE_Y>::OpDag> | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:184 -> op_kernel/lp_norm_reduce_apt.cpp:90 |
| `T1K3` | `5` | reachable | p_inf | p_==2147483647<br>xDtype_==float32 | ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReducePInfDag<DTYPE_X, float, DTYPE_Y>::OpDag> | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:188 -> op_kernel/lp_norm_reduce_apt.cpp:90 |
| `T2K1` | `4` | reachable | p_ninf | p_==-2147483648<br>xDtype_==float16 | ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReducePNInfDag<DTYPE_X, half, DTYPE_Y>::OpDag> | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:206 -> op_kernel/lp_norm_reduce_apt.cpp:83 |
| `T2K2` | `4` | reachable | p_ninf | p_==-2147483648<br>xDtype_==bfloat16 | ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReducePNInfDag<DTYPE_X, float, DTYPE_Y>::OpDag> | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:211 -> op_kernel/lp_norm_reduce_apt.cpp:83 |
| `T2K3` | `4` | reachable | p_ninf | p_==-2147483648<br>xDtype_==float32 | ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReducePNInfDag<DTYPE_X, float, DTYPE_Y>::OpDag> | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:215 -> op_kernel/lp_norm_reduce_apt.cpp:83 |
| `T3K1` | `0` | reachable | p0 | p_==0<br>xDtype_in['float16', 'bfloat16'] | ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReduceP0Dag<DTYPE_X, float, DTYPE_Y>::OpDag> | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:115 -> op_kernel/lp_norm_reduce_apt.cpp:63 |
| `T3K2` | `0` | reachable | p0 | p_==0<br>xDtype_==float32 | ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReduceP0Dag<DTYPE_X, float, DTYPE_Y>::OpDag> | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:123 -> op_kernel/lp_norm_reduce_apt.cpp:63 |
| `T4K1` | `1` | reachable | p1 | p_==1<br>xDtype_in['float16', 'bfloat16'] | ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReduceP1Dag<DTYPE_X, float, DTYPE_Y>::OpDag> | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:137 -> op_kernel/lp_norm_reduce_apt.cpp:68 |
| `T4K2` | `1` | reachable | p1 | p_==1<br>xDtype_==float32 | ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReduceP1Dag<DTYPE_X, float, DTYPE_Y>::OpDag> | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:141 -> op_kernel/lp_norm_reduce_apt.cpp:68 |
| `T5K1` | `2` | reachable | p2 | p_==2<br>xDtype_in['float16', 'bfloat16'] | ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReduceP2Dag<DTYPE_X, float, DTYPE_Y>::OpDag> | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:93 -> op_kernel/lp_norm_reduce_apt.cpp:73 |
| `T5K2` | `2` | reachable | p2 | p_==2<br>xDtype_==float32 | ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReduceP2Dag<DTYPE_X, float, DTYPE_Y>::OpDag> | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:101 -> op_kernel/lp_norm_reduce_apt.cpp:73 |
| `T6K1` | `3` | reachable | p3 | p_==3<br>xDtype_in['float16', 'bfloat16'] | ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReduceP3Dag<DTYPE_X, float, DTYPE_Y>::OpDag> | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:159 -> op_kernel/lp_norm_reduce_apt.cpp:78 |
| `T6K2` | `3` | reachable | p3 | p_==3<br>xDtype_==float32 | ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReduceP3Dag<DTYPE_X, float, DTYPE_Y>::OpDag> | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:163 -> op_kernel/lp_norm_reduce_apt.cpp:78 |
| `T7K1` | `6` | reachable | p_other | p_notin[-2147483648, 0, 1, 2, 3, 2147483647]<br>xDtype_in['float16', 'bfloat16'] | ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReducePOtherDag<DTYPE_X, float, DTYPE_Y>::OpDag> | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:235 -> op_kernel/lp_norm_reduce_apt.cpp:97 |
| `T7K2` | `6` | reachable | p_other | p_notin[-2147483648, 0, 1, 2, 3, 2147483647]<br>xDtype_==float32 | ReduceSch<REDUCE_TPL_VALUE, LpNormReduce::LpNormReducePOtherDag<DTYPE_X, float, DTYPE_Y>::OpDag> | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:239 -> op_kernel/lp_norm_reduce_apt.cpp:97 |

### 3.2 测试关注点（groups）

#### 3.2.1 p_inf

**路由条件**：P_INF — p_ == 2147483647（INT_MAX→+inf 映射）：y = max\|x\|，TemplateNum=5

**约束**：p_ 恒为 2147483647（退化维度：group 级条件 p_==INT_MAX 映射 +inf，max 归约，取值不随 path/dtype 变化）。dtype 覆盖 {float16, bfloat16, float32} 三条独立实例化分支，key 同为 5（升精度差异由 per-dtype binary 承载，dtype 不进 key）。axesEmpty_ ∈ {true,false}：true=axes 空/缺省→全轴归约；false=axes 非空→部分归约（每轴值 ∈ [-rank, rank)，负轴归一后去重）。红线：p_ 为 ±inf 映射时，任一归约维长度为 0、或 axesEmpty_ 为 true 且输入元素总数为 0 → tiling 期报错，本 group 用例禁止空归约域。epsilon/keepdim tiling 不读取（下游注入默认值）。无 op 级 shape 维度，shape/rank 覆盖由 Step 5 按 rank ∈ [0,8] 组装。

| dtype | path | key | 维度字段 | 预估组合数 |
|-------|------|-----|----------|------------|
| `float16` | `T1K1` | `5` | `axesEmpty_`=[True, False] | 2 |
| `float32` | `T1K3` | `5` | `axesEmpty_`=[True, False] | 2 |
| `bfloat16` | `T1K2` | `5` | `axesEmpty_`=[True, False] | 2 |

**group_dims**：`p_`=[2147483647]

**预估组合数**：约 6

#### 3.2.2 p_ninf

**路由条件**：P_NINF — p_ == -2147483648（INT_MIN→-inf 映射）：y = min\|x\|，TemplateNum=4

**约束**：p_ 恒为 -2147483648（退化维度：group 级条件 p_==INT_MIN 映射 -inf，min 归约，取值不随 path/dtype 变化）。dtype 覆盖 {float16, bfloat16, float32} 三条独立实例化分支，key 同为 4（升精度差异由 per-dtype binary 承载，dtype 不进 key）。axesEmpty_ ∈ {true,false}：true=axes 空/缺省→全轴归约；false=axes 非空→部分归约（每轴值 ∈ [-rank, rank)，负轴归一后去重）。红线：p_ 为 ±inf 映射时，任一归约维长度为 0、或 axesEmpty_ 为 true 且输入元素总数为 0 → tiling 期报错，本 group 用例禁止空归约域。epsilon/keepdim tiling 不读取（下游注入默认值）。无 op 级 shape 维度，shape/rank 覆盖由 Step 5 按 rank ∈ [0,8] 组装。

| dtype | path | key | 维度字段 | 预估组合数 |
|-------|------|-----|----------|------------|
| `float16` | `T2K1` | `4` | `axesEmpty_`=[True, False] | 2 |
| `float32` | `T2K3` | `4` | `axesEmpty_`=[True, False] | 2 |
| `bfloat16` | `T2K2` | `4` | `axesEmpty_`=[True, False] | 2 |

**group_dims**：`p_`=[-2147483648]

**预估组合数**：约 6

#### 3.2.3 p0

**路由条件**：P0 — p_ == 0：y = 非零元素计数 Σ(x≠0)，TemplateNum=0

**约束**：p_ 恒为 0（退化维度：非零元素计数语义，取值不随 path/dtype 变化）。dtype：float16 与 bfloat16 共用路径 T3K1（key=0，2 字节实例化等价），float32 独立路径 T3K2（key=0）。axesEmpty_ ∈ {true,false}：true=axes 空/缺省→全轴归约；false=axes 非空→部分归约（每轴值 ∈ [-rank, rank)，负轴归一后去重）。空 tensor 合法（求和单位元 0，框架 Empty pattern）。epsilon/keepdim tiling 不读取（下游注入默认值）。无 op 级 shape 维度，shape/rank 覆盖由 Step 5 按 rank ∈ [0,8] 组装。

| dtype | path | key | 维度字段 | 预估组合数 |
|-------|------|-----|----------|------------|
| `float16` | `T3K1` | `0` | `axesEmpty_`=[True, False] | 2 |
| `float32` | `T3K2` | `0` | `axesEmpty_`=[True, False] | 2 |
| `bfloat16` | `T3K1` | `0` | `axesEmpty_`=[True, False] | 2 |

**group_dims**：`p_`=[0]

**预估组合数**：约 6

#### 3.2.4 p1

**路由条件**：P1 — p_ == 1：y = Σ\|x\|，TemplateNum=1

**约束**：p_ 恒为 1（退化维度：L1 求和语义，取值不随 path/dtype 变化）。dtype：float16 与 bfloat16 共用路径 T4K1（key=1，2 字节实例化等价），float32 独立路径 T4K2（key=1）。axesEmpty_ ∈ {true,false}：true=axes 空/缺省→全轴归约；false=axes 非空→部分归约（每轴值 ∈ [-rank, rank)，负轴归一后去重）。空 tensor 合法（求和单位元 0）。epsilon/keepdim tiling 不读取（下游注入默认值）。无 op 级 shape 维度，shape/rank 覆盖由 Step 5 按 rank ∈ [0,8] 组装。

| dtype | path | key | 维度字段 | 预估组合数 |
|-------|------|-----|----------|------------|
| `float16` | `T4K1` | `1` | `axesEmpty_`=[True, False] | 2 |
| `float32` | `T4K2` | `1` | `axesEmpty_`=[True, False] | 2 |
| `bfloat16` | `T4K1` | `1` | `axesEmpty_`=[True, False] | 2 |

**group_dims**：`p_`=[1]

**预估组合数**：约 6

#### 3.2.5 p2

**路由条件**：P2 — p_ == 2（属性缺省默认值）：y = Σx²，TemplateNum=2

**约束**：p_ 恒为 2（退化维度：L2 求和语义；属性 p 未设置时缺省值亦为 2，同落本 group）。dtype：float16 与 bfloat16 共用路径 T5K1（key=2，2 字节实例化等价），float32 独立路径 T5K2（key=2）。axesEmpty_ ∈ {true,false}：true=axes 空/缺省→全轴归约；false=axes 非空→部分归约（每轴值 ∈ [-rank, rank)，负轴归一后去重）。空 tensor 合法（求和单位元 0）。epsilon/keepdim tiling 不读取（下游注入默认值）。无 op 级 shape 维度，shape/rank 覆盖由 Step 5 按 rank ∈ [0,8] 组装。

| dtype | path | key | 维度字段 | 预估组合数 |
|-------|------|-----|----------|------------|
| `float16` | `T5K1` | `2` | `axesEmpty_`=[True, False] | 2 |
| `float32` | `T5K2` | `2` | `axesEmpty_`=[True, False] | 2 |
| `bfloat16` | `T5K1` | `2` | `axesEmpty_`=[True, False] | 2 |

**group_dims**：`p_`=[2]

**预估组合数**：约 6

#### 3.2.6 p3

**路由条件**：P3 — p_ == 3：y = Σ\|x\|³，TemplateNum=3

**约束**：p_ 恒为 3（退化维度：立方求和语义，取值不随 path/dtype 变化；tiling 侧按契约预留 Power tmpBuffer 预算，不影响分支选择）。dtype：float16 与 bfloat16 共用路径 T6K1（key=3，2 字节实例化等价），float32 独立路径 T6K2（key=3）。axesEmpty_ ∈ {true,false}：true=axes 空/缺省→全轴归约；false=axes 非空→部分归约（每轴值 ∈ [-rank, rank)，负轴归一后去重）。空 tensor 合法（求和单位元 0）。epsilon/keepdim tiling 不读取（下游注入默认值）。无 op 级 shape 维度，shape/rank 覆盖由 Step 5 按 rank ∈ [0,8] 组装。

| dtype | path | key | 维度字段 | 预估组合数 |
|-------|------|-----|----------|------------|
| `float16` | `T6K1` | `3` | `axesEmpty_`=[True, False] | 2 |
| `float32` | `T6K2` | `3` | `axesEmpty_`=[True, False] | 2 |
| `bfloat16` | `T6K1` | `3` | `axesEmpty_`=[True, False] | 2 |

**group_dims**：`p_`=[3]

**预估组合数**：约 6

#### 3.2.7 p_other

**路由条件**：P_OTHER — p_ ∉ {-2147483648, 0, 1, 2, 3, 2147483647}（负 p 与 ≥4）：y = Σ\|x\|^p，Power 路径，TemplateNum=6

**约束**：p_ ∈ {-3,-2,-1,4,5,6,8,16,32,64}（离散取值：P_OTHER 域 = 整数 ∉ {-2147483648,0,1,2,3,2147483647}，含负 p 与 ≥4 两个不连通子域，池内两子域均覆盖；指数经 tiling data 下发由 Power 计算）。dtype：float16 与 bfloat16 共用路径 T7K1（key=6，2 字节实例化等价），float32 独立路径 T7K2（key=6；tiling 侧按契约预留 Power tmpBuffer 预算，不影响分支选择）。axesEmpty_ ∈ {true,false}：true=axes 空/缺省→全轴归约；false=axes 非空→部分归约（每轴值 ∈ [-rank, rank)，负轴归一后去重）。空 tensor 合法（输出 0）；p_ < 0 且数据含 0 元素时结果为 inf（数学正确行为，非报错）。epsilon/keepdim tiling 不读取（下游注入默认值）。无 op 级 shape 维度，shape/rank 覆盖由 Step 5 按 rank ∈ [0,8] 组装。

| dtype | path | key | 维度字段 | 预估组合数 |
|-------|------|-----|----------|------------|
| `float16` | `T7K1` | `6` | `axesEmpty_`=[True, False] | 2 |
| `float32` | `T7K2` | `6` | `axesEmpty_`=[True, False] | 2 |
| `bfloat16` | `T7K1` | `6` | `axesEmpty_`=[True, False] | 2 |

**group_dims**：`p_`=[-3, -2, -1, 4, 5, 6, 8, 16, 32, 64]

**预估组合数**：约 6

## 4. Case 枚举与一致性校验

### 4.1 Case 枚举摘要

| 项目 | 值 |
|------|----|
| case 总数 | 42 |
| 按 group 分布 | `p_inf`=6<br>`p_ninf`=6<br>`p0`=6<br>`p1`=6<br>`p2`=6<br>`p3`=6<br>`p_other`=6 |
| 按 key 分布 | `5`=6<br>`4`=6<br>`0`=6<br>`1`=6<br>`2`=6<br>`3`=6<br>`6`=6 |
| 按 `x_dtype` 分布 | `float16`=14<br>`float32`=14<br>`bfloat16`=14 |

### 4.2 自动一致性校验

| 检查项 | 结果 | 说明 |
|--------|------|------|
| 输入文件存在且 JSON 可解析 | PASS | parse_inputs 已完成 |
| path ID 唯一且非空 | PASS | 16/16 |
| group ID 和顺序可读取 | PASS | p_inf, p_ninf, p0, p1, p2, p3, p_other |
| reachable path 必须有 group | PASS | - |
| group 引用 path 必须存在 | PASS | - |
| case 引用 path 必须存在 | PASS | - |

## 5. 自动发现的未确认项

无。
<!-- END SCRIPT GENERATED SECTION -->

<!-- BEGIN LLM ANALYSIS SECTION -->
## 6. 测试设计分析

### 6.1 事实摘要与设计结论

- **算子形态**：单输入单输出归约段算子（y=Σ|x|^p，不开根不夹 epsilon），p 整数分派 7 分支（INT_MAX→P_INF / INT_MIN→P_NINF / 0/1/2/3 → P0/P1/P2/P3 / 其余含负 p → P_OTHER Power 路径），dtype FP16/FP32/BF16 输出恒同输入，仅 ascend950，仅 GEIR 图模式（无 aclnn）。
- **路径结构**：16 条代码路径 = 7 分支 × dtype 子分支（P_INF/P_NINF 三路 FP16 不升精度 / BF16 升精度 / FP32；求和类两路 FP16‖BF16 升精度 / FP32），全部可达，无 dead/disputed。
- **tiling key 结构**：TemplateNum（0..6）占运行时 key bit[26:30)；dtype 不进 key（per-dtype binary 承载）；patternID 等低 26 位由 atvoss ReduceSch 框架按 shape 内建决定（AR/ARA/Empty/Group 等 pattern 族，全量实测出现过 50 个不同完整 tiling key）。
- **设计结论**：分组按 p 分支（7 组）是唯一正交维度；每组内以 dtype×axes 两维展开（per-dtype 分桶 + axesEmpty 双值），shape/rank 覆盖（rank 0..8、空 tensor、对齐/非对齐、大 R group 两阶段）由 Step 5 网络配置与 low shape 变体承载。42 条参数组合用例 × Step 5 扩展（网络 14 配置 + 空 tensor + data_range high 档）构成最终用例集。

### 6.2 关键派生变量

- `p_`（group 路由维）：int64 属性 p 经整数比较分派 → templateNum ∈ {0..6}；p_other 组为开域（非 {0,1,2,3,INT_MAX,INT_MIN} 的全部整数），离散池 [-3,-2,-1,4,5,6,8,16,32,64] 覆盖负 p 与 ≥4 双子域。
- `xDtype_`（per_dtype 分桶）：FP16/BF16 升 FP32 累加（P_INF/P_NINF 的 FP16 不升精度直算），输出 RINT cast 回原 dtype。
- `axesEmpty_`：axes 空→全轴归约（框架 patternID 路由）vs 非空（负轴归一+去重后的有效归约轴集）；影响空输入 ±inf 报错域判定（C8：仅 axes 空 && totalNum==0 或任一归约维长 0 时报错）。
- `reduceAxis_`（Step 5 维度）：归一去重后归约轴集，决定 outSize 与 pattern 选择（尾轴 AR / 首轴 ARA / 多轴合并）。
- 派生不变量：P0 计数 ≤256 bitwise（bf16 7-bit 尾数 >256 舍入）；负 p 含 0 元素 → +inf 不报错；P_NINF Empty 填充值 INFINITY；P3/P_OTHER 预留 Power tmpBuffer（reservedNode=3）。

### 6.3 执行模式分析

- 执行载体：TTK kernel binary-only（-d=false -b=release，vendor 通道 custom_nn，BINARY_MATCH 逐例核验）+ GEIR 静/动双腿（动态图看护 InferShape/InferDataType）。
- 确定性：归约 deterministic（stable_in_axis），同输入动静输出 bitwise 一致（probe 实测）；batchInvariant 为 caller_option（GetDeterministicLevel()==3），不进参数空间。
- 资源：UB 248KB（Power tmpBuffer 预留后预算 37%）；group 两阶段归约在大 R（≥2^14 量级）触发（[1,2^24] 实测 PASS）；workspace 16MB。

<!-- END LLM ANALYSIS SECTION -->
<!-- BEGIN VERIFIER SECTION -->
## 8. Step 3 验证结论（原 §9 验证结论）
（Step 3 完成后由 verifier 填写）
<!-- END VERIFIER SECTION -->
