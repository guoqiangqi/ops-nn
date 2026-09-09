# WtsARQ 白盒测试设计

## 1. 输入概览

| 输入类别 | 是否提供 | 说明 |
|----------|----------|------|
| torch 接口 | 否 | GEIR-only 图模式算子，无 aclnn / torch 用户态 API（torchair 仅有自动生成的 GE raw op 1:1 包装） |
| tiling 代码 | 是 | `op_host/arch35/wts_arq_tiling.cpp`（含合轴、广播决策链、UB 切分、多核切分） |
| kernel 代码 | 是 | `op_kernel/arch35/wts_arq_kernel.h`（RegBase VF 计算，`WtsArqKernel<T, RANK>` 双模板） |
| 资料描述 | 是 | 算子工作目录 `operators/wts_arq/docs/`（REQUIREMENTS.md / spec.yaml v1.2 / DESIGN.md / TEST.md） |

平台：Ascend950DT_9592（DAV_3510），VectorCore=72，UB=248KB。

## 2. 事实摘要

| 项目 | 结论 | 来源类别 | 类型 |
|------|------|----------|------|
| 接口形态 | `WtsARQ(w, w_min, w_max, num_bits=8, offset_flag=false) -> y`，GEIR 注册（OP_ADD），无 aclnn | `op_host/wts_arq_def.cpp` | 接口 |
| dtype | 仅 float16 / float32，四 tensor 一致 | `wts_arq_infershape.cpp:158-176`、`wts_arq_tiling.cpp:337-347` | 约束 |
| shape 约束 | y==w；w_min==w_max shape；同 rank；每维 =1 或 =w 对应维（受限广播）；rank ≤ 8；w 总元素数 ≤ 2^31 | `wts_arq_infershape.cpp:94-140` | 约束 |
| 属性约束 | num_bits 仅支持 8（tiling.cpp:359-363 强制）；offset_flag bool 默认 false | `wts_arq_tiling.cpp:359` | 约束 |
| tiling 要求具体 shape | 动态 -1 dim 在 tiling 阶段报错 | `wts_arq_tiling.cpp:245-262` | 约束 |
| dispatch | kernel 无 TILING_KEY，RANK∈{4,8} constexpr 模板分发（TilingKey=2） | `op_kernel/wts_arq.cpp` | 结构 |
| 搬运决策链 | brcMode 三路：UB BRC（优先级2 NLast+尾轴≥4096B / 优先级3 fp16+尾轴 32B 对齐）/ NDDMA / OneDim+DataCopyPad | `wts_arq_tiling.cpp` 决策链 | 结构 |
| dcacheHalf | GetNddmaDcacheSize()/2 = 8192/2 = 4096B（opbase platform_util.h:126-129 硬编码） | third_party/opbase | 常量 |
| dead 路径 | T3K1/T3K2（多维无广播）被 CollapseShape 结构性排除 | wts_arq_tiling.cpp:124 | 可达性 |
| 精度判定 | MERE/MARE + rint 平局豁免（spec v1.2 quantization_tie_exemption） | operators/wts_arq/docs/spec.yaml | 容差 |

## 3. 代码路径全景

```
wts_arq (DAV_3510 / Ascend950DT)
├── isEmpty == true（wElems==0，kernel 早退）
│   ├── shapeLen ≤ 4 → [T1K1] RANK=4 模板，空 tensor 直接返回（不写回）
│   └── shapeLen 5~8 → [T1K2] RANK=8 模板，空 tensor 直接返回（不写回）
├── isEmpty == false 且 shapeLen == 1（合轴收敛 1 维）
│   └── [T2K1] OneDim 特判：brcMode=NONE，128B 对齐，w_min/w_max 标量广播 Duplicate 或 plain DataCopyPad
├── isEmpty == false 且 isOneDim == false 且 collapse.hasBroadcast == false
│   ├── [T3K1] DEAD（CollapseShape 相邻同 flag 合并必产出 shapeLen==1，条件组合结构性矛盾）
│   └── [T3K2] DEAD（同上）
├── isEmpty == false 且 isOneDim == false 且 hasBroadcast == true
│   ├── lastAxisNotBroadcast && hasOuterBroadcast && dims[last]*typeSize ≥ 4096B
│   │   ├── shapeLen ≤ 4 → [T4K1] BRC_UB 优先级2（NLast 大尾轴），RANK=4
│   │   └── shapeLen 5~8 → [T4K2] BRC_UB 优先级2，RANK=8
│   ├── typeSize==2（fp16）且 dims[last]*2 % 32 == 0
│   │   ├── shapeLen ≤ 4 → [T5K1] BRC_UB 优先级3（fp16 尾轴 32B 对齐），RANK=4
│   │   └── shapeLen 5~8 → [T5K2] BRC_UB 优先级3，RANK=8
│   └── brcMode==NDDMA（默认广播路径）
│       ├── shapeLen - split.axis ≤ 5
│       │   ├── shapeLen ≤ 4 → [T6K1] NDDMA WITHOUT_LOOP，RANK=4
│       │   └── shapeLen 5~8 → [T6K2] NDDMA WITHOUT_LOOP，RANK=8
│       └── shapeLen - split.axis > 5（shapeLen ≥ 6）
│           └── [T7K2] NDDMA WITH_LOOP，RANK=8（RANK=4 结构性不可达）
```

共 12 条路径（= S2P1_path_list.json paths 数组长度；10 reachable + 2 dead），分为 6 个 group（= S2P2_param_def.json groups 数组长度）。

## 4. 关键派生变量

| 变量 | 公式 | 依赖项 | 是否参与分支 | 来源 |
|------|------|--------|--------------|------|
| wElems | Π w.shape | w shape | 是（isEmpty 判定） | tiling.cpp |
| shapeLen | collapse 后轴数 | collapse flag 序列 | 是（T1/T2/T6/T7 路由、RANK 模板选择） | tiling.cpp:124 |
| isOneDim | shapeLen == 1 | shapeLen | 是（OneDim 特判） | tiling.cpp |
| brcMode | 决策链：优先级2/3 → UB BRC，否则 NDDMA；isOneDim 时恒 NONE | dtype、末轴对齐、dcacheHalf=4096B | 是（T4/T5/T6/T7 分流） | tiling.cpp:478 附近 |
| split.axis（ubSplitAxis） | UB 切分轴 | perBufElems、core-feeding shrink | 是（T6/T7 分界 shapeLen-axis ≤5/>5） | tiling.cpp |
| perBufElems | 运行期 GetCoreMemSize(UB) 反解，逐 buffer 精确求和（§3.9 override） | UB 248KB、5-buffer、dtype | 间接（tile 大小/尾块） | DESIGN §3.9 |
| blockNum / 多核切分 | GetCoreNumAiv()=72，展平均分 + 核利用率 shrink | wElems | 间接（喂核） | tiling.cpp |
| scale/offset | TBE 语义两分支（见 spec formula） | num_bits=8、offset_flag | 否（运行期值，不分支结构） | kernel.h |

## 5. 测试关注点（groups）

> 维度值与 S2P2_param_def.json 各 group 的 per_dtype 取值一致；`f_i` 为 collapse 后轴 i 的广播 flag（f=1 → w_min/w_max 该轴为 1）。标量属性默认值：num_bits=8、offset_flag=false（S2P1_operator_model.json）。`data_range` 为 Step 5c 展开维度（low 档全 normal；high 档按算子语义取 normal/zero/extreme/negative/near_zero/with_nan 做 one-hot 展开，无 value_domain 约束）。

### 5.1 empty（T1K1/T1K2）

**路由条件**：wElems==0（w 含 0 维，固定 collapsed 轴 0，d0=0）
**约束**：isEmpty=true，kernel 早退；shapeLen≤4 → RANK=4，5~8 → RANK=8；f_i 退化为交替模式

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| shapeLen | 1~2（K1）/ 5~8（K2） | attr（rank 分发） | param_def empty |
| d0 | 0（固定） | — | 同上 |
| dtype | fp16 / fp32 | — | def.cpp:29 |
| data_range | normal（空 tensor 无数据） | — | Step 5c |

**预估组合数**：~8

### 5.2 brc_none_onedim（T2K1）

**路由条件**：非空且 collapse 后 shapeLen==1（isOneDim=true，brcMode 决策链不进入，恒 BRC_NONE）
**约束**：d0 为 collapsed 唯一轴长，覆盖 1（标量）到 65536（超 OneDim perBufElems fp16=13824/fp32=12480，触发多 tile 尾块）；f0=1 全广播 / f0=0 无广播均落 OneDim

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| d0 | fp16: [14053, 22868, 29139, 50659, 56880]；fp32: [5846, 6720, 9054, 52821, 64101] | ub_tile（多 tile + 尾块） | param_def brc_none_onedim |
| f0 | [0, 1] | 广播形态（全广播/无广播） | 同上 |
| dtype | fp16 / fp32 | — | def.cpp:29 |
| data_range | Step 5c 展开 | — | 模板指引 |

**预估组合数**：~20（low）

### 5.3 brc_ub_nlast（T4K1/T4K2）

**路由条件**：多维广播、末轴非广播、存在外层广播轴、且 dims[last]*typeSize ≥ dcacheHalf（4096B）
**约束**：末轴 d_last ∈ [2048, 4096] 采样（fp16 2048*2=4096B 恰好命中 ≥ 边界）；外层广播轴 flag=T

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| collapsed_shape | shapeLen 2~4（K1）/ 5~8（K2），末轴 2048~4096 量级 | instruction_align / ub_tile | param_def brc_ub_nlast |
| f 序列 | 末轴 f=0，至少一个外层轴 f=1 | 广播形态 | 同上 |
| dtype | fp16（边界命中）/ fp32（8192B 满足） | — | 同上 |
| data_range | Step 5c 展开 | — | 模板指引 |

**预估组合数**：~10（low）

### 5.4 brc_ub_fp16（T5K1/T5K2）

**路由条件**：fp16（typeSize==2）且末轴 32B 对齐（dims[last]*2 % 32 == 0），末轴广播使优先级 2 确定性短路
**约束**：仅 float16（fp32 结构性不可达本 group）；末轴 d_last=16*m（m∈[1,4]），末轴 flag=T

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| collapsed_shape | shapeLen 2~4（K1）/ 5~8（K2），末轴 16/32/48/64 | instruction_align（32B） | param_def brc_ub_fp16 |
| f 序列 | 末轴 f=1 | 广播形态 | 同上 |
| dtype | 仅 float16 | — | 同上 |
| data_range | Step 5c 展开 | — | 模板指引 |

**预估组合数**：~8（low）

### 5.5 brc_nddma_without_loop（T6K1/T6K2）

**路由条件**：广播默认路径（优先级 2/3 均规避：fp32 typeSize≠2；fp16 末轴 d_last∈[2,7] → 4~14B 不对齐），且 shapeLen - ubSplitAxis ≤ 5
**约束**：T6K2 shapeLen 固定 5（shrink 只增大 ubSplitAxis，5-axis≤5 恒成立，避免 schMode 漂移）；末轴 flag=T

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| collapsed_shape | shapeLen 2~4（K1）/ 5（K2），小维度组合 | ub_tile | param_def brc_nddma_without_loop |
| f 序列 | 末轴 f=1 | 广播形态 | 同上 |
| dtype | fp16 / fp32 | — | 同上 |
| data_range | Step 5c 展开 | — | 模板指引 |

**预估组合数**：~10（low）

### 5.6 brc_nddma_with_loop（T7K2）

**路由条件**：collapse rank ≥ 6 且全量 fit UB（ubSplitAxis==0），shapeLen - ubSplitAxis > 5
**约束**：shapeLen∈{6,7,8}；总元素数 ≤ 576 < shrink 下限 MIN_TILE_ELEMS=1024（allFit 恒成立，与 shrink 行为无关）；仅 RANK=8

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| collapsed_shape | shapeLen 6/7/8，d_i 小值（2~3 量级） | attr（rank 分发） | param_def brc_nddma_with_loop |
| f 序列 | 交替含广播轴（如 f1=f3=f5=1） | 广播形态 | 同上 |
| dtype | fp16 / fp32 | — | 同上 |
| data_range | Step 5c 展开 | — | 模板指引 |

**预估组合数**：~5（low）

## 6. 执行模式分析

### 轴映射

| 执行层级 | 映射轴 | 控制变量 | 来源 |
|---------|--------|---------|------|
| 分核 | collapsed 外轴（split.axis 以外）/ flat tile 展平均分 | GetCoreNumAiv()=72 动态核数 | tiling.cpp 多核切分 |
| UB 切分 | split.axis（ubSplitAxis） | perBufElems（248KB/5-buffer 反解） | DESIGN §3.9 |
| 指令对齐 | collapsed 末轴 | VL=GetVecLen()/4；OneDim 128B / 多维 256B 对齐 | kernel.h / DESIGN |

### 三层覆盖策略

| 层级 | 模式 | 触发条件 | 对应维度取值 |
|------|------|---------|-------------|
| 分核 | 未开满核 | tile 数 < 72 | empty / 小 shape 组合 |
| 分核 | 开满核无尾核 | tile 数 == 72 或整倍 | brc_none_onedim 大 d0 |
| 分核 | 开满核有尾核 | tile 数 % 72 != 0 | brc_none_onedim 大 d0 非整除值 |
| UB | 单 pass | 数据量 ≤ perBufElems | brc_none_onedim 小 d0 / brc_*_nddma 小 shape |
| UB | 多 pass + 尾块 | 数据量 > perBufElems 且不整除 | brc_none_onedim d0 > perBufElems（fp16 13824 / fp32 12480） |
| 指令 | 对齐 | 末轴 % VL == 0 | brc_ub_fp16 末轴 16*m |
| 指令 | 非对齐 | 末轴 % VL != 0 | brc_nddma_without_loop 末轴 [2,7] |

## 7. 未确认项

| # | 问题 | 原因 | 建议处理 |
|---|------|------|---------|
| 1 | 无 | Task D 返回 disputed=0；dead 路径 2 条均有源码结构性证据 | — |

## 8. 设计估算

| 项目 | 值 | 说明 |
|------|----|------|
| 代码路径 | 12（10 reachable + 2 dead） | S2P1_path_list.json |
| group 数 | 6 | S2P2_param_def.json |
| 参数组合枚举 | 61 条 | S2P2_cases.json |
| tiling_keys | [4, 8]（RANK 模板值） | kernel 无 TILING_KEY |
| 网络用例 | 16 个典型配置 | S2P1_low_configs.json |
| low 档用例 | ~61 + 网络 + 空 tensor 变体（>1 亿元素过滤） | Step 5c 产出 |
| high 档用例 | low × data_range one-hot 展开 | Step 5d 产出 |

## 9. 验证结论

（Step 3 交叉验证，报告：tests/whitebox/S3_verification_report.md）

**全局 status = pass_with_warnings**：5 项检查 — pass 4 / warn 1 / fail 0（A1 源码引用 46/46、B1 接口事实 11/11、D1 追溯事实 35/35、D2 schema、D3 gen_cases 语义均通过）。

**warn W1（B1.6）处置结论：不修正**——S2P1_operator_model.json 无 `aiconfig` 字段，def.cpp L56-61 capability flags 未参与比对；平台一致性已核实（`AddConfig("ascend950")` ↔ ASCEND950），该字段对白盒用例生成无消费方，仅作接口比对完整性提示留痕。

**事实记录**（不影响判定）：K2 系 key_instructions 行号偏移 1 行（Init L37/Process L38）；C_constexpr pattern（0 TILING_KEY）以 `if constexpr (RANK==4)/else` dispatch 块判定，落位正确；`GetNddmaDcacheSize=8192` 为读取范围外符号，已在 path_list 披露为未溯源（tiling L478 调用行已核实）。
