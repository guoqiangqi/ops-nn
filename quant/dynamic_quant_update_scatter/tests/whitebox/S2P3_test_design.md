# DynamicQuantUpdateScatter 白盒测试设计

> 平台：Ascend950DT_9592（npu_arch=DAV_3510，soc_version=ASCEND950），VectorCore=72，UB=248KB。
> 本文档由 Step 2 Phase 3b 生成（本轮重新生成，覆盖 07-15 旧版）。Step 3 交叉验证结论见 §9。

## 1. 输入概览

| 输入类别 | 是否提供 | 说明 |
|----------|----------|------|
| torch 接口 | 否 | 无 `op_host/op_api/` 目录；`aclnn_ops_nn_dynamic_quant_update_scatter.h` 为空壳，仅注册 GE 图算子，**接口层校验全部落在 tiling** |
| tiling 代码 | 是 | `op_host/dynamic_quant_update_scatter_tiling.cpp`（入口，A2/A5 分派）+ `dynamic_quant_update_scatter_tiling_arch35.cpp`（A5 regbase 实现） |
| kernel 代码 | 是 | `op_kernel/arch35/dynamic_quant_update_scatter.cpp` + `dynamic_quant_update_scatter_regbase.h` |
| 资料描述 | 部分 | 无 `docs/aclnn*.md`；有 `docs/dynamic_quant_update_scatter_arch35_design.md`、`spec.yaml`、`tests/assets/golden.py`（同时是 TTK golden + input 插件） |

## 2. 事实摘要

| 项目 | 结论 | 来源类别 | 类型 |
|------|------|----------|------|
| 平台 | ASCEND950 / DAV_3510 / 72 VectorCore / UB 248KB | 平台参数 | 输入 |
| tiling key | **A5 恒为 0**（`TILING_KEY_REGBASE`），无条件 `SetTilingKey(0)` | tiling_arch35.cpp:47,354 | 事实 |
| kernel dispatch | 单入口，唯一编译期分支是 `smoothScales == nullptr` 选择模板实参 false/true | kernel:35-43 | 事实 |
| A2 多分支 | `tiling.cpp` 的 100~106 七分支 tiling mode 在 A5 **完全不生效** | tiling.cpp:758 | 事实 |
| 空 tensor | **不支持**：`ShapeSize()` 对 `dim <= 0` 直接返回失败 | tiling_arch35.cpp:89-99 | 事实 |
| `axis` 默认值 | def.cpp 声明 `Int(0)`，但 A5 强制 `0 < axis < rank-1` → **默认值 0 必然 tiling 失败** | def.cpp:58 / tiling_arch35.cpp:159 | 事实 |
| indices 值域 | kernel 直接用其值算 GM 偏移，**全程无越界检查** | regbase.h:97-118 | 事实（高危） |
| inplace | 输出 var/var_scale 与输入 0/1 同 shape，kernel 只写被 scatter 命中的行 → **必须 inplace (0,1)** | infershape.cpp:36-48 | 事实 |
| 重复索引 | rank1 天然无冲突；rank2 可冲突，已由构造消除 | regbase.h:106-113 | 推断（见 §7.2） |

## 3. 代码路径全景

```
dynamic_quant_update_scatter (Ascend950 / DAV_3510 路径)
└── IsRegbaseSocVersion(ASCEND950) == true                    [tiling.cpp:758]
    └── Tiling4DynamicQuantUpdateScatterRegbase()             [tiling_arch35.cpp:364]
        ├── GetPlatformInfo / GetShapesAndDtypes / CheckShapeRelations  (校验，失败即 GRAPH_FAILED)
        └── FillTilingData() → SetTilingKey(TILING_KEY_REGBASE=0)       [tiling_arch35.cpp:354]
            ├── smoothScales == nullptr                                  [kernel:35]
            │   └── [T1K1] regbase_smoothScales_absent
            │       └── DynamicQuantUpdateScatterRegbase<DTYPE_INDICES, DTYPE_UPDATES, false>
            │           → Init() / Process() → ProcessSegment()（两趟：AccumulateMax → Quantize）
            └── smoothScales != nullptr                                  [kernel:39]
                └── [T1K2] regbase_smoothScales_present
                    └── DynamicQuantUpdateScatterRegbase<DTYPE_INDICES, DTYPE_UPDATES, true>
                        → 多一路 smoothScalesQueue_ + Mul(inputFp32, smoothFp32)
```

共 **2** 条路径（= `S2P1_path_list.json` paths 数组长度），分为 **1** 个 group（= `S2P2_param_def.json` groups 数组长度）。

> **路径数少是本算子的客观事实，不是分析不足**：A5 只有一个 tiling key，kernel 只有一个编译期分支。真正的覆盖度来自 group 内的**运行时数据分支**（indicesRank、UB 多趟、分核尾核、32B 对齐来源），它们不改变 tiling key，只能靠参数组合覆盖 —— 见 §5/§6。

## 4. 关键派生变量

| 变量 | 公式 | 依赖项 | 是否参与分支 | 来源 |
|------|------|--------|--------------|------|
| `var4d` | MergeTo4D(var, axis) = [batch=dim0, head=∏dim(1..axis-1), axis=dim[axis], tail=∏dim(axis+1..)] | var.shape, axis | 是（全部约束基于它） | tiling_arch35.cpp:101-127 |
| `originalLastDim` | `updates.shape[-1]` | updates.shape | 是（量化行长） | tiling_arch35.cpp:201 |
| `quantReptNum` | `updates4d.tail / originalLastDim` | updates4d.tail | 是（每 axis 位置的量化行数） | tiling_arch35.cpp:297 |
| `totalSegments` | `updatesElements / originalLastDim` | — | 是 | tiling_arch35.cpp:298 |
| `totalGroups` | `totalSegments / quantReptNum` | — | 是（分核总量） | tiling_arch35.cpp:302 |
| `eachCoreGroups` | `CeilDiv(totalGroups, 72)` | totalGroups | 是（分核） | tiling_arch35.cpp:304 |
| `usedCoreNum` | `CeilDiv(totalGroups, eachCoreGroups)` | — | 是（实际开核数 = BlockDim） | tiling_arch35.cpp:305 |
| `lastCoreGroups` | `totalGroups - eachCoreGroups*(usedCoreNum-1)` | — | 是（尾核） | tiling_arch35.cpp:306 |
| `ubBytesPerElement` | `sizeof(updates) + 1 + (hasSmooth ? sizeof(updates) : 0)` | hasSmoothScales, updates_dtype | 是（决定 tileElements） | tiling_arch35.cpp:308 |
| `tileElements` | `⌊(UB-16KB)/ubBytesPerElement⌋` 向下对齐 64，再 `min(originalLastDim)`，再上对齐 64 | UB, dtype, smooth | 是（UB 切分） | tiling_arch35.cpp:310-316 |
| `innerLoopTimes` | `CeilDiv(originalLastDim, tileElements)` | — | 是（UB 多趟） | tiling_arch35.cpp:347 |
| `innerLoopTail` | `originalLastDim % tileElements` | — | 是（UB 尾块） | tiling_arch35.cpp:348 |

## 5. 测试关注点（groups）

### 5.1 regbase

**路由条件**：`IsRegbaseSocVersion(ASCEND950)==true` → 唯一 tiling 模式，tiling key 恒 0。组内 T1K1/T1K2 由 `hasSmoothScales` 区分 kernel 模板实参。

**约束**（与 `S2P2_param_def.json` constraint_note 语义一致）：
- `rank >= 3` 且 `0 < axis < rank-1`（axis 必须是内轴）
- `var_scale.shape = var.shape[:-1] + [1]`，且 `var.shape[-1] == updates.shape[-1]`（两条约束联立的必然结果）
- `updates.shape[i] == var.shape[i]`（∀ i>=1, i != axis）；`updates4dBatch <= var4dBatch`；`updates4dAxis <= var4dAxis`
- `var4dTail = originalLastDim * quantReptNum` 必须 `% 32 == 0`
- `indices.shape[0] == updates4dBatch`；rank2 时 `indices.shape[1] == 2`
- smooth_scales：rank1，numel == originalLastDim，dtype == updates dtype

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| `hasSmoothScales` | T1K1=0 / T1K2=1（path 级常量） | 编译期分支 | kernel:35-43 |
| `indices_dtype` | int32, int64 | dtype | def.cpp:31-34 |
| `updates_dtype` | float16, bfloat16 | dtype（影响 `ubBytesPerElement`→tileElements） | def.cpp:36-39 |
| `var_scale_dtype` | float32（唯一取值） | dtype | def.cpp:27-30 |
| `reduce` | "update", "none", ""（空串） | attr（仅校验分支，不入 tiling data） | tiling_arch35.cpp:152 |
| `axisAttrNegative` | 0（正 axis）/ 1（下发 axis-rank 负值） | attr（覆盖负 axis 归一化分支） | tiling_arch35.cpp:158 |
| `shape_layout` (rank, axis, var4dHead, quantReptNum, originalLastDim) | 14 组合：rank=3/4/5；axis 覆盖全部合法内轴；var4dHead=1/2/4/6/8/32；quantReptNum=1/2/4/8；originalLastDim=4/8/16/32/64/128/256/576 | instruction_align + ub_tile | tiling_arch35.cpp:101-127, 275-280 |
| `batch_layout` (indicesRank, updates4dBatch, var4dBatch) | 10 组合：rank1 含 Bu==Bv 与 Bu<Bv（1/1、1/4、2/2、8/8、3/16、32/32）；**rank2 恒 updates4dBatch=1**（1/1、1/2、1/8、1/64） | core_split | tiling_arch35.cpp:265-268 |
| `axis_layout` (var4dAxis, updates4dAxis) | 10 组合：含 Ua==Va 全覆盖边界（1/1、2/2、256/256）、Ua<Va 部分写入、非整除 (33,7) | scatter 偏移 | tiling_arch35.cpp:272-274 |
| `originalLastDim` 大值代表例 | 79232 (T1K1) / 47552 (T1K2) —— 单独成条，其余维度钉死最小值 | ub_tile（强制 innerLoopTimes>1） | tiling_arch35.cpp:310-316 |

**预估组合数**：`S2P2_cases.json` 实际产出 **24** 条（T1K1×12 / T1K2×12，其中 indicesRank=1 共 20 条、indicesRank=2 共 4 条；含 2 条大 originalLastDim 代表例）。

**value_domain 标注**（按模板要求）：本算子唯一带 `value_domain` 约束的输入是 **`indices`**（`{"type":"range","min":0,"max":…}`）——它是控制量，值域由 case mapper 按每条用例实际 shape 逐条计算，见 §7.1。其余 4 个输入（var / var_scale / updates / smooth_scales）`value_domain` 均为 null，data_range 全标签开放。

## 6. 执行模式分析

### 轴映射

| 执行层级 | 映射轴 | 控制变量 | 来源 |
|---------|--------|---------|------|
| 分核 | `totalGroups`（= batch×head×updAxis） | `CeilDiv(totalGroups, 72)` | tiling_arch35.cpp:302-306 |
| UB 切分 | `originalLastDim`（量化行内） | `tileElements = ⌊(248KB-16KB)/ubBytesPerElement⌋` 对齐 64 | tiling_arch35.cpp:308-316 |
| 指令对齐 | `originalLastDim` 对 `VECTOR_LENGTH_FP32=64`；`var4dTail` 对 32B | `UpdateMask<float>(remaining)` 处理尾数 | regbase.h:182-196 |

### 三层覆盖策略

| 层级 | 模式 | 触发条件 | 对应维度取值 |
|------|------|---------|-------------|
| 分核 | 未开满核 | totalGroups < 72 | batch_layout(1,1,1) + axis_layout(1,1) → totalGroups=1 |
| 分核 | 开满核 | totalGroups >= 72 | batch_layout(32,32) × var4dHead=32 × updates4dAxis → totalGroups 达数千 |
| 分核 | 有尾核 | totalGroups % 72 != 0 | axis_layout(33,7)、batch_layout(3,16) 等非整除组合 |
| UB | 单 pass | originalLastDim <= tileElements | originalLastDim ∈ {4..576}（绝大多数条目，innerLoopTimes=1） |
| UB | 多 pass + 尾块 | originalLastDim > tileElements | **originalLastDim=79232 (T1K1 fp16 无 smooth) / 47552 (T1K2 有 smooth)** → innerLoopTimes=2 + 尾块 |
| 指令 | 对齐 | originalLastDim % 64 == 0 | 64 / 128 / 256 / 576 |
| 指令 | 非对齐 | originalLastDim % 64 != 0 | 4 / 8 / 16 / 32（靠 quantReptNum 补足 32B tail 对齐） |

> **UB 多趟只能靠大 originalLastDim 触发**：`tileElements` 上限 ≈ (248-16)KB/3B ≈ 79189（fp16 无 smooth）、≈ 47513（fp16 有 smooth），故必须 originalLastDim 超过该值才能 innerLoopTimes>1。这类条目单条 var 元素数仅 ~158K（远小于 2^31），但为压缩条数，按预算要求**只保留 T1K1/T1K2 各 1 条代表例**（共 2 条），其余维度钉死最小值。

## 7. 未确认项 / 已裁决项

### 7.1 indices 值域（控制量）—— 已裁决

`indices` 是控制量，kernel `GetOutputOffset`（regbase.h:97-118）直接用其值算 GM 偏移且**无任何越界检查**：
- `indicesRank==1`：`outputBatchIndex = updateBatchIndex`（不取自 indices），`outputAxisIndex = indices[b] + updateAxisIndex` → 合法域 `indices[b] ∈ [0, var4dAxis - updates4dAxis]`
- `indicesRank==2`：`outputBatchIndex = indices[b*2] ∈ [0, var4dBatch)`，`outputAxisIndex = indices[b*2+1] ∈ [0, var4dAxis - updates4dAxis]`

**处理**：绝不使用通用随机 data_range。由 case mapper 按每条用例实际 shape 逐条计算 `_value_domain`；`S2P1_operator_model.json` 中的静态 `{"min":0,"max":0}` 仅作 fallback（**禁止 max=null**，null 会让 normal 回退到 `(0, 10.0)` 而越界）。正确性以产出 CSV 的逐条自校验为准。

### 7.2 重复索引写序 —— 已裁决（无需登记 SEMANTIC）

**已从构造上消除，非遗留风险**：
- rank1：`outputBatchIndex = updateBatchIndex`（regbase.h:106），各 update batch 天然写入互不相交的 var batch，**indices 取值重复也不产生写冲突**；
- rank2：batch 分量取自 indices 可能冲突 → 强制 `updates4dBatch=1`（单 batch 无从冲突）；
- **双保险**：`tests/assets/golden.py` 的 `__input__` 钩子用 `arange(batch) % var_batch` 生成 batch 分量，因 `updates4dBatch <= var4dBatch`（tiling 硬约束）恒为互异值 → 结构性 non-overlapping。

结论：本算子 **无需登记 SEMANTIC 用例**，golden 可确定比对。

### 7.3 其余

| # | 问题 | 原因 | 处理 |
|---|------|------|------|
| 1 | `reduce` 三取值行为是否有差异？ | 三值都只过属性校验，**不写入 tiling data，kernel 完全不读 reduce** → 行为完全相同 | 保留三值覆盖校验分支，不期望结果差异；golden 同样忽略 reduce |
| 2 | 空 tensor 档位 | tiling 拒绝任何 dim<=0（ShapeSize:89-99） | 空 tensor 只能作 error 用例，**不纳入 low/full 正常档**（与 skill 默认空 tensor 变体冲突，已排除） |
| 3 | 网络名归属 | 15 条 low_configs 的 shape 经全部硬约束校验通过且为标准 KV-cache 布局，但**网络名是推断而非检索所得**（仓内无 network 归属证据，公网无该算子文档） | 采纳 shape；网络名仅作文档说明，不作 provenance |
| 4 | `indices` 的 data_range 是否有效？ | `__input__` 钩子**无条件重算 indices**，CSV 里 indices 的 data_range 永远被覆写 | **将 indices 排出 high 档 one-hot 展开维度**（零信息量），预算让给真生效的 var/var_scale/updates/smooth_scales |
| 5 | `tileElements == 0` 兜底分支（tiling_arch35.cpp:312-314） | **本平台死代码**：UB=248KB 下 `tileElements >= 47488`，任何合法 shape 都不可能为 0 | 不构造用例（无法触发），记录为 dead branch |
| 6 | `per_dtype` 轴退化为 int8 | `assemble_dim_spec.py` 取**第一个**带 `dtype.values` 的输入（= `var`，恒 int8），真正有变化的 `updates`(fp16/bf16) / `indices`(int32/int64) 无法走 per_dtype 轴 | 已改为显式维度 `indices_dtype`/`updates_dtype` 承载；**建议反馈给共享脚本 owner** |

## 8. 设计估算

| 项目 | 值 | 说明 |
|------|----|------|
| 路径数 | 2 | T1K1 / T1K2 |
| group 数 | 1 | regbase |
| tiling key 数 | 1（key=0） | tilingkey 覆盖率天然 100%，**无区分度**，不作为有效门禁指标 |
| S2P2 参数组合 | 24 | `S2P2_cases.json`（T1K1×12 / T1K2×12） |
| 网络用例 | 15 | `S2P1_low_configs.json`（>1 亿元素的将在 5c 被过滤） |
| 空 tensor 变体 | 0 | 算子不支持，见 §7.3-2 |
| 最大元素数 | ~33.5M (2^25) | 远低于 2^31 预算上限 |
| high 档有效展开输入 | 4（var / var_scale / updates / smooth_scales） | indices 被插件架空，已排除 |
| **最终 low CSV** | **35** 条 | path 24 + network 11（4 条网络例因 >1 亿元素被 5c 硬规则过滤）+ 空 tensor 0 |
| **最终 full CSV** | **1000** 条 | 5d 展开 1323 → 分层等距均衡裁剪至 1000（T1K2 629 / T1K1 371） |
| indices 值域自校验 | **1035/1035 精确等于源码合法域** | 0 负值、0 越界、0 潜在写冲突 |
| `output_inplace_indexes` | `(0, 1)` × 1035 行 | 指向 var / var_scale |
| `--plugin` | `tests/assets/golden.py` | 已注册 `__golden__` + `__input__`，未生成 `golden_plugin.py` |

## 9. 验证结论

Step 3 交叉验证报告：`S3_verification_report.md`（全局 status=fail：pass 2 / fail 1 / warn 2）。主 Agent 已对 fail 项**独立核实源码**后逐条裁决如下：

### F1（D2 schema_compliance）—— ❌ 判定为**验证器误判**，S2 产物不修改

- **验证器声称**：`per_dtype["int8"]` 数组长度（4）必须 == group 内 reachable path 数（2），并称该规则源自 `04-step4-output.md 4.2 校验项 6`。
- **主 Agent 独立核实**：校验项 6 的权威实现是 `scripts/update_path_list.py:121-137`，其逻辑为 **set 比较而非长度比较**：
  ```python
  covered = set(e["path"] for e in entries)   # {T1K1, T1K2}，重复 entry 被去重
  extra = covered - reachable_paths           # 空集 → 无 error
  if all_covered != reachable_paths: ...      # 相等 → 无 error
  ```
  即该规则只要求 **path 集合覆盖**，**显式允许同一 path 有多条 entry**。
- **实测**：以本轮真实产物运行该权威脚本，**exit code = 0，6 项校验全部通过**（与 Task D 自述一致）。
- **结论**：`design-verifier/03-verify-task-d.md:38` 把「集合覆盖」误写成「数组长度相等」，并错误归因于校验项 6。**F1 不成立**，`S2P2_param_def.json` 保持原样。第 3/4 条 entry（originalLastDim=79232/47552）是覆盖 `innerLoopTimes>1` 的**有意设计**，且拆分为独立 entry 是必要的——若并入主 `shape_layout` 列表，`compress_per_dtype` 的独立随机采样会让大 originalLastDim 与大 batch/head 组合，元素数暴涨并违反上板预算。
- **建议**：`03-verify-task-d.md:38` 的措辞应修正为「path 集合必须与 reachable path 集合相等」，避免后续算子被同一误判阻塞。

### W1（A1.4 variables 不自洽）—— ⚠️ 接受，不修改

`source_constraints[C17]` 的 `variables` 含 `axis`，而 `source_expr` 文本未出现 `axis`。核实：`axis` 确实用于该约束所在 for 循环体内的 `if (dim == axis) continue;`（tiling_arch35.cpp:253），是该约束语义的组成部分（"除 axis 外每维must相等"）。列入 variables 语义正确，仅字面不匹配。不影响用例生成，保留。

### W2（operator_model 无 aiconfig 字段）—— ⚠️ 接受，不修改

`aiconfig` 非 `S2P1_operator_model.json` 的必填字段，且 capability flags（如 ascend950 的 `DynamicFormatFlag(false)`）不参与用例参数推导。不影响用例生成，保留。

### 附：D1 调查发现（未触发规则，记录备查）

`S2P2_traceability.md` 引用的约束编号与 `S2P1_path_list.json` 的 `source_constraints` 编号**系统性错位**（traceability 的 C12 ↔ path_list 的 C17；C1↔C4；C7↔C12；C2/C3/C20↔C5/C6/C19），但**行号全部正确**。属文档交叉引用瑕疵，不影响用例正确性，不返工。

**总裁决**：唯一 fail 项经源码核实为验证器误判，其余 2 项 warn 均接受。**S2 产物全部保留，Step 4 闸门按任务要求跳过，直接进入 Step 5。**
