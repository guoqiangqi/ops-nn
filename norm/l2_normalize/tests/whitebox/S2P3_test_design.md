# l2_normalize 白盒测试设计

<!-- BEGIN SCRIPT GENERATED SECTION -->
## 1. 生成与输入摘要

| 项目 | 值 |
|------|----|
| 算子 | `l2_normalize` |
| 输出目录 | `/workspace/cannbot-debug/L2Normalize/ops-nn/norm/l2_normalize/tests/whitebox` |
| 平台 | DAV_3510 / ASCEND950 (Ascend950PR), core_count=64, ub_size=248KB |
| path 数 | 6 |
| group 数 | 5 |
| case 数 | 66 |
| low config 数 | 15 |
| reachability 分布 | `reachable`=6 |

### 1.1 输入产物清单

| 文件 | 状态 | 路径 |
|------|------|------|
| `S2P1_path_list.json` | OK: json parsed | `/workspace/cannbot-debug/L2Normalize/ops-nn/norm/l2_normalize/tests/whitebox/S2P1_path_list.json` |
| `S2P1_operator_model.json` | OK: json parsed | `/workspace/cannbot-debug/L2Normalize/ops-nn/norm/l2_normalize/tests/whitebox/S2P1_operator_model.json` |
| `S2P1_low_configs.json` | OK: json parsed | `/workspace/cannbot-debug/L2Normalize/ops-nn/norm/l2_normalize/tests/whitebox/S2P1_low_configs.json` |
| `S2P2_param_def.json` | OK: json parsed | `/workspace/cannbot-debug/L2Normalize/ops-nn/norm/l2_normalize/tests/whitebox/S2P2_param_def.json` |
| `S2P2_cases.json` | OK: json parsed | `/workspace/cannbot-debug/L2Normalize/ops-nn/norm/l2_normalize/tests/whitebox/S2P2_cases.json` |
| `S2P2_traceability.md` | OK: text loaded | `/workspace/cannbot-debug/L2Normalize/ops-nn/norm/l2_normalize/tests/whitebox/S2P2_traceability.md` |

## 2. 接口与参数模型

#### Inputs

| 名称 | 类型/必选 | dtype | rank | shape/value |
|------|-----------|-------|------|-------------|
| `x` | REQUIRED | `values`=[float16, float32] | `min`=1<br>`max`=8 | `constraints`=[rank ∈ [1, 8]（l2_normalize_tiling.cpp:776 RANK_MIN=1/RANK_MAX=8；proto.h 文档 1D-8D）, 支持 0-size 维：任一 dim==0 时 totalNum==0，路由 EMPTY 空张量回退（l2_normalize_tiling.cpp:794）, 支持 known-rank 动态维度（def.cpp:42 DynamicShapeSupportFlag(true)）；动态 rank 不承诺, ND 布局 row-major 连续（tiling CollapseDims 按连续 stride 折叠，l2_normalize_tiling.cpp:212-216）, y 与 x dtype 必须一致（l2_normalize_tiling.cpp:121；infershape SetOutputDataType=输入 dtype）] |

#### Outputs

| 名称 | 类型/必选 | dtype | rank | shape/value |
|------|-----------|-------|------|-------------|
| `y` | REQUIRED | `sync_with`=x | - | `rule`=same_as_input<br>`input`=x<br>`source`=l2_normalize_infershape.cpp:35 |

#### Attributes

| 名称 | 类型 | 默认值 | 范围/约束 | 来源 |
|------|------|--------|-----------|------|
| `axis` | ListInt | - | 任意 int64 轴列表；每个元素解析后须在 [-rank, rank)（负轴按 rank 折叠，l2_normalize_tiling.cpp:142-143；越界报错 :145）；等价轴排序去重（:157-158）；缺省为空列表 {}（= 无规约轴，路由 ELEWISE） | l2_normalize_def.cpp:38 |
| `eps` | Float | 0.0001 | 无值域校验（spec 红线：原样透传，禁止任何值/范围校验，l2_normalize_tiling.cpp:161-162）；任意有限 float，仅写入 TilingData 不影响路径选择 | l2_normalize_def.cpp:39 |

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
| `T1K1` | `1` | reachable | G1 | info.totalNum==0 | L2Normalize::L2NormalizeEmpty | l2_normalize_tiling.cpp:794 -> l2_normalize.cpp:53 |
| `T2K1` | `256` | reachable | G2 | axisList.empty()==True | L2Normalize::ElewiseNorm<DTYPE_X> | l2_normalize_tiling.cpp:798 -> l2_normalize.cpp:45 |
| `T3K1` | `513` | reachable | G3 | info.segCount==1<br>info.a0Size==1<br>boundary:ubFactorN>=1 | L2Normalize::ArFullLoad<DTYPE_X> | l2_normalize_tiling.cpp:806 -> l2_normalize.cpp:57 |
| `T3K2` | `769` | reachable | G3 | info.segCount==1<br>info.a0Size==1<br>boundary:ubFactorN==0 | L2Normalize::ArSplitD<DTYPE_X> | l2_normalize_tiling.cpp:809 -> l2_normalize.cpp:61 |
| `T4K1` | `1025` | reachable | G4 | info.segCount==1<br>info.a0Size>1 | L2Normalize::AraStrided<DTYPE_X> | l2_normalize_tiling.cpp:811 -> l2_normalize.cpp:65 |
| `T5K1` | `1281` | reachable | G5 | info.segCount>=2 | L2Normalize::MultiSeg<DTYPE_X> | l2_normalize_tiling.cpp:815 -> l2_normalize.cpp:69 |

### 3.2 测试关注点（groups）

#### 3.2.1 G1

**路由条件**：EMPTY — info.totalNum==0（任一 dim 为 0 的空张量），无数据访问回退，key=1

**约束**：info.totalNum 恒为 0（l2_normalize_tiling.cpp:794 优先级最高，任一维为 0 即触发）；info.rSize ∈ [1,128] 仅作伴随非零维用于构造 [0, r] 形空张量（axis=[1]）；eps 原样透传不影响路由；无数据访问、无语义承诺。

| dtype | path | key | 维度字段 | 预估组合数 |
|-------|------|-----|----------|------------|
| `float16` | `T1K1` | `1` | `info.totalNum`=[0] | 1 |
| `float32` | `T1K1` | `1` | `info.totalNum`=[0] | 1 |

**group_dims**：`info.rSize`=[23, 31, 33, 53, 66, 95, 96, 103, 115, 120]

**预估组合数**：约 2

#### 3.2.2 G2

**路由条件**：ELEWISE — axisList.empty()==true（axis 属性空/缺省 {}），无规约逐元素 y=x/sqrt(max(x*x,eps))，key=256

**约束**：axisList.empty() 恒为 true（axis 为空列表或缺省 {}，l2_normalize_tiling.cpp:798）；info.totalNum ∈ [1,500]（totalNum==0 已被 G1 优先接管，故 ≥1）；dtype 不进 key（binary.json 双变体）。

| dtype | path | key | 维度字段 | 预估组合数 |
|-------|------|-----|----------|------------|
| `float16` | `T2K1` | `256` | `axisList.empty()`=[True] | 1 |
| `float32` | `T2K1` | `256` | `axisList.empty()`=[True] | 1 |

**group_dims**：`info.totalNum`=[5, 6, 62, 118, 162, 260, 365, 406, 409, 446]

**预估组合数**：约 2

#### 3.2.3 G3

**路由条件**：AR — info.segCount==1 && info.a0Size==1（单尾轴 R 段）：rSize 在 UB 驻留阈值内 → AR_FULLLOAD(key=513)，超阈值 → AR_SPLIT_D(key=769)

**约束**：info.segCount 恒 1、info.a0Size 恒 1（单 R 段位于最内层，l2_normalize_tiling.cpp:802）；路由由 info.rSize 与 dtype 决定：float16 时 info.rSize ≤ 20096 → key 513（全行驻留 UB），≥ 20097 → key 769（列分块）；float32 时 ≤ 12032 → 513，≥ 12033 → 769（UB 预算 240KB = 248KB-8KB 预留推导，等价推导见 S2P2_traceability.md）；info.a1Size ∈ [1,16] 为行数（tensor 空间维度）。

| dtype | path | key | 维度字段 | 预估组合数 |
|-------|------|-----|----------|------------|
| `float16` | `T3K1` | `513` | `info.segCount`=[1]<br>`info.a0Size`=[1]<br>`info.rSize`=[6141, 6699, 12746, 12766, 17308] | 5 |
| `float16` | `T3K2` | `769` | `info.segCount`=[1]<br>`info.a0Size`=[1]<br>`info.rSize`=[23480, 37844, 43505, 48242, 60556] | 5 |
| `float32` | `T3K1` | `513` | `info.segCount`=[1]<br>`info.a0Size`=[1]<br>`info.rSize`=[1913, 4230, 6967, 7979, 9245] | 5 |
| `float32` | `T3K2` | `769` | `info.segCount`=[1]<br>`info.a0Size`=[1]<br>`info.rSize`=[13906, 15688, 39279, 43098, 62852] | 5 |

**group_dims**：`info.a1Size`=[1, 3, 5, 6, 8, 10, 12, 13, 14, 15]

**预估组合数**：约 20

#### 3.2.4 G4

**路由条件**：ARA_STRIDED — info.segCount==1 && info.a0Size>1（单 R 段非尾轴，A0 列分块 + rChunk 行批），key=1025

**约束**：info.segCount 恒 1、info.a0Size ∈ [2,256] >1（R 段内侧仍有 A 维，l2_normalize_tiling.cpp:811）；info.rSize ∈ [1,320] 跨越 255（repeatTimes uint8 上界）：≤255 为 rChunk==rSize 的 full-load 形态、>255 为 rChunk<rSize 的行分块形态（同 key 1025 参数变体，l2_normalize_tiling.cpp:510/:311）；info.a1Size ∈ [1,8] 为行数。

| dtype | path | key | 维度字段 | 预估组合数 |
|-------|------|-----|----------|------------|
| `float16` | `T4K1` | `1025` | `info.segCount`=[1]<br>`info.a0Size`=[30, 66, 99, 192, 200] | 5 |
| `float32` | `T4K1` | `1025` | `info.segCount`=[1]<br>`info.a0Size`=[61, 67, 208, 233, 247] | 5 |

**group_dims**：`info.rSize`=[1, 78, 82, 87, 122, 136, 142, 215, 274, 319]<br>`info.a1Size`=[1, 2, 3, 4, 5, 6, 7, 8]

**预估组合数**：约 10

#### 3.2.5 G5

**路由条件**：MULTI_SEG — info.segCount>=2（≥2 个 R 段，嵌套展开），key=1281

**约束**：info.segCount ∈ {2,3,4}（相邻同类型维已合并故 R 段交替出现，rank ≤ 8 内最多 4 段）；rank ≤ 8 约束（RANK_MAX=8，l2_normalize_tiling.cpp:776）：最深结构 rank = (a1Size>1) + segCount + (segCount-1) + (innerA0Size>1)，segCount=4 时 a1Size 与 innerA0Size 不可同时 >1（否则 rank=9 超限），以独立 entry 固定 a1Size==1 或 innerA0Size==1 保障；info.a1Size==1 时序列 R 前导（tiling 前插 A[1] 组维，l2_normalize_tiling.cpp:608-609），>1 为 A 前导；info.innerA0Size==1 ⟺ 序列以 R 结尾（AR 内层块形态），≥2 ⟺ 以 A 结尾（ARA 内层 tile 形态，l2_normalize_tiling.cpp:615）；segCount ∈ {2,3} 时两维自由组合覆盖全部四种前后缀；info.rSize ∈ [1,32] 为首 R 段长度，中间段尺寸由用例构造派生。

| dtype | path | key | 维度字段 | 预估组合数 |
|-------|------|-----|----------|------------|
| `float16` | `T5K1` | `1281` | `info.segCount`=[2, 3]<br>`info.a1Size`=[1, 2, 3, 4, 7]<br>`info.innerA0Size`=[3, 4, 5, 7, 8] | 50 |
| `float16` | `T5K1` | `1281` | `info.segCount`=[4]<br>`info.a1Size`=[1]<br>`info.innerA0Size`=[3, 4, 5, 6, 8] | 5 |
| `float16` | `T5K1` | `1281` | `info.segCount`=[4]<br>`info.a1Size`=[2, 3, 4, 6, 7]<br>`info.innerA0Size`=[1] | 5 |
| `float32` | `T5K1` | `1281` | `info.segCount`=[2, 3]<br>`info.a1Size`=[1, 3, 5, 7, 8]<br>`info.innerA0Size`=[2, 4, 5, 6, 8] | 50 |
| `float32` | `T5K1` | `1281` | `info.segCount`=[4]<br>`info.a1Size`=[1]<br>`info.innerA0Size`=[2, 3, 6, 7, 8] | 5 |
| `float32` | `T5K1` | `1281` | `info.segCount`=[4]<br>`info.a1Size`=[2, 3, 5, 7, 8]<br>`info.innerA0Size`=[1] | 5 |

**group_dims**：`info.rSize`=[2, 4, 11, 15, 19, 20, 24, 27, 29, 32]

**预估组合数**：约 120

## 4. Case 枚举与一致性校验

### 4.1 Case 枚举摘要

| 项目 | 值 |
|------|----|
| case 总数 | 66 |
| 按 group 分布 | `G1`=2<br>`G2`=2<br>`G3`=20<br>`G4`=10<br>`G5`=32 |
| 按 key 分布 | `1`=2<br>`256`=2<br>`513`=10<br>`769`=10<br>`1025`=10<br>`1281`=32 |
| 按 `x_dtype` 分布 | `float16`=33<br>`float32`=33 |

### 4.2 自动一致性校验

| 检查项 | 结果 | 说明 |
|--------|------|------|
| 输入文件存在且 JSON 可解析 | PASS | parse_inputs 已完成 |
| path ID 唯一且非空 | PASS | 6/6 |
| group ID 和顺序可读取 | PASS | G1, G2, G3, G4, G5 |
| reachable path 必须有 group | PASS | - |
| group 引用 path 必须存在 | PASS | - |
| case 引用 path 必须存在 | PASS | - |

## 5. 自动发现的未确认项

无。
<!-- END SCRIPT GENERATED SECTION -->

<!-- BEGIN LLM ANALYSIS SECTION -->
## 6. 测试设计分析

### 6.1 事实摘要与设计结论

- 6 条 tiling 路径全部 reachable，按 T 前缀归入 5 个 group（G1 empty / G2 elewise / G3 ar / G4 ara_strided / G5 multi_seg），tiling key 集合 {1, 256, 513, 769, 1025, 1281} 与 kernel 侧 6 个 `if constexpr (partition, mode)` 实例化一一对应，无 orphan、无 dead/disputed/api_warn，无 torch_npu param_gaps（`npu_l2_normalize` 未暴露，GE IR/registry invoke 唯一调用形态）。
- 路由维度完全由 shape 结构与 dtype 决定：`info.totalNum`（空张量）、`axisList.empty()`（axis 属性空/非空）、`info.segCount`（R 段数）、`info.a0Size`（R 段内侧 A 乘积）、`info.rSize`（首 R 段长度，跨 UB 驻留阈值路由 fullload/split-D）。
- dtype（fp16/fp32）不进 TilingKey（binary.json 双变体 L2Normalize_float16 / L2Normalize_float32 + 编译期 DTYPE_X），但通过 es=2/4 参与 UB 预算不等式，使 G3 的 fullload/split-D 阈值随 dtype 漂移（fp16 20096 / fp32 12032），因此 G3 采用 dtype 特定 per_dtype 条目，其余 group 走 `_template`。
- 66 条 S2P2 参数组合 + 15 条网络配置（覆盖 6 条路径的真实场景）+ Step 5.3 追加的空张量变体，构成 low 档；high 档由 data_range policy 展开（见 §7）。
- eps 按契约原样透传（无值域校验红线），不参与路由，仅在 data_range 设计时考虑 near_zero/tiny_pos 等值域形态。

### 6.2 关键派生变量

依据 S2P2_traceability.md（平台代入：UB 248KB → ubBudget=245760B，es=2/4）：

| 派生变量 | 计算链（tiling 源码） | 等价输入条件 | 消费位置 |
|---------|----------------------|-------------|---------|
| `ubFactorN` | = SolveArFullLoadRows(CeilAlign(info.rSize,128), es, ubBudget)（:805, :270-287）；bytes(u)=(4·es+4)·u·cols+CeilAlign(u,64)·4+max(reduceBuf,4096) ≤ ubBudget 的最大 u | fp16: info.rSize ≤ 20096 ⟺ ubFactorN ≥ 1；fp32: ≤ 12032；超限 ⟺ ubFactorN == 0 | G3 per_dtype.info.rSize 取值边界（T3K1 hi / T3K2 lo） |
| `params.rChunk` | = min(rSize, rChunkMax)，rChunkMax = min(rSize, 255, rUb)（:510, :311） | info.rSize ≤ 255 ⟺ rChunk==rSize（full 形态）；> 255 ⟺ 行分块 | G4 group_dims.info.rSize 范围 [1,320] 跨 255 |
| `endsWithA` | = !seq.back().second()（:615） | info.innerA0Size == 1 ⟺ 序列以 R 结尾；≥ 2 ⟺ 以 A 结尾 | G5 group_dims.info.innerA0Size（含 1） |
| R 前导判定 | info.dimNum > 0 && info.isReduce[0]（:608） | info.a1Size == 1 ⟺ R 前导（触发 A[1] 前插） | G5 group_dims.info.a1Size（含 1） |

### 6.3 执行模式分析

- **多核切分**：ELEWISE 按元素量均分（coreNumUsed = ceil(totalNum·dtypeBits/32Kbit)，≤64 核，512 元素对齐，:331-335）；AR/ARA/MULTI_SEG 按"工作单元"（行/组）切分（SplitRowsByCore :403-409）；EMPTY 单核无数据访问。白盒用例 a1Size∈[1,16] 覆盖少核/多核行分配及 tailCoreTiles 尾核形态。
- **UB 预算**：所有 reduction 模式的块参数均按 240KB 预算求解（fullload 行数 u、split-D chunkCols=(4·es+4) 列宽不等式 :454、ARA rChunkMax 两步法 :294-313、MULTI_SEG AR/ARA 代价模型 :559-592）。G3 的 rSize 边界用例（fp16 20096/20097、fp32 12032/12033 邻域）直接压测该预算判定的两侧。
- **对齐**：AR 行宽 2VL(=128, fp32 lane) 对齐（colsAlign2VL）；split-D chunkCols 32B 块对齐（FP32_BLOCK=8）；ARA alignedCols 按 dtype 32B 块（fp32 8 / fp16 16）；MULTI_SEG 累加器 32B padded 物理槽（accStrides）。用例的 rSize 取值含非对齐奇数（如 6141、1913），覆盖对齐校正路径。
- **尾块**：ELEWISE blockTail/ubTail（:337, :356-358）；AR/ARA tailCoreTiles；split-D lastChunkSize（:458）。rSize 非块对齐取值天然覆盖尾块分支。
- **特殊路径**：EMPTY（totalNum==0，无 GM/UB 访问）；MULTI_SEG R 前导 A[1] 前插（a1Size==1 用例覆盖）；MULTI_SEG endsWithA 两形态（innerA0Size 1 与 ≥2 用例覆盖）；workspace 恒 0（全片上归约）。
- **动态 shape**：known-rank 动态维支持（DynamicShapeSupportFlag），白盒用例以静态 shape 等价表达路由条件；动态 rank 不承诺，不在白盒范围。

## 7. 风险与补充建议

- **API 暴露**：无 torch_npu 入口（`torch_npu.npu_l2_normalize` 不存在），调用形态唯一（GE IR / registry invoke，aclnn_exclude）。无 param_gaps，无 api_dead/api_warn 风险。
- **dead/orphan 路径**：无。6 个 kernel dispatch key 与 tiling 路径一一对应。Phase 0 scout_k 曾误判 op_kernel/l2_normalize.cpp 为 910B 实现而排除（entries=0），经 CMakeLists `COMPUTE_UNITS ascend950`、arch35 头 include 链、模板入口签名三重源码证据修正（见 S2P0_source_scope.md 修正记录与 source_constraints C18-C20），最终 6 key 全覆盖、0 orphan。建议人工复核该修正记录。
- **同 key 参数变体**（不影响 key，建议 TTK 执行时观察 tiling 日志确认参数落点）：G4 的 rChunk full(≤255)/split(>255) 两形态（group_dims.rSize 含 1 与 319）；G5 的 endsWithA 两形态与 R 前导形态（a1Size/innerA0Size 均含 1）。这些变体已在维度取值中显式覆盖。
- **边界精度风险**：G3 阈值（20096/20097、12032/12033）由 UB 预算不等式代入推导并经逐点验算（见 traceability 边界数值验证）；若运行环境 UB 规格 differs（如非 950PR Server），阈值漂移属预期行为，用例路由应以 tiling 实际输出 key 为准。
- **额外 case 建议**：无需补充。6 路径 × 2 dtype × 边界邻域 + 15 网络配置 + 空张量变体已构成完整 low 档；high 档按 data_range policy 展开（value_domain 无约束，9 种值域标签全适用；建议 with_inf/with_nan 保留为信息性验证——L2Normalize 对 inf/nan 输入的传播行为未在 tiling 层特殊处理）。
- **结论**：可进入 Step 3（Task D Contract Gate）。
<!-- END LLM ANALYSIS SECTION -->
<!-- BEGIN VERIFIER SECTION -->
## 8. Step 3 验证结论（原 §9 验证结论）

- **status: pass**（2026-09-03，`s3_task_d_gate.py`，检查项 D1 cases_path_key_coverage，1/1 通过；G5 rank≤8 取值空间修正后复验）
- case 总数 66；reachable path 覆盖 6/6 = 100%；param_def path 覆盖 6/6 = 100%；tilingkey 覆盖 6/6 = 100%（keys: 1, 256, 513, 769, 1025, 1281）；param_def entry 覆盖 12/12 = 100%
- 无 missing/unknown paths、tilingkeys、entries；无 issues
- 详见 `S3_verification_report.json` / `S3_verification_report.md`
- Step 4 用户闸门：已由任务发起方预先授权跳过（自动推进），直接进入 Step 5 case mapper
<!-- END VERIFIER SECTION -->
