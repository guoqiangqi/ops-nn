# 参数推导可追溯性报告：apply_ftrl (npu_arch=DAV_3510, soc_version=ASCEND950, chip_model=Ascend950PR, core_count=64, ub_size=248)

## Group: G1 (uniform_split)

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `dataType == ge::DT_FLOAT` | apply_ftrl_tiling.cpp:217-218 | dTypeVar=0，ASCENDC_TPL_SEL_PARAM 选中 tiling key 0（path T1K1） |
| `dataType == ge::DT_FLOAT16` | apply_ftrl_tiling.cpp:217-218 | dTypeVar=1，选中 tiling key 1（path T2K1） |
| `dataType == ge::DT_BF16` | apply_ftrl_tiling.cpp:217-218 | dTypeVar=27，选中 tiling key 27（path T3K1） |
| `dataType ∈ {float32, float16, bfloat16}` | apply_ftrl_tiling.cpp:173 | 其余 dtype 校验失败返回 GRAPH_FAILED（约束 C1） |
| 单一切分策略（无 mode 分支） | apply_ftrl_tiling.cpp:244-283 | RunTiling→FillTiling 对所有 dtype 走同一 512 元素多核 + 256B UB 切分；dtype 仅改 key 与 UB 每元素占用，不产生新 tiling 分支 |

### 内部变量 → params 等价推导

本 group 的 path 级 conditions 仅含 `dataType`（input_variable，直接由用户设置的 tensor dtype），无 internal_variable 参与路由判定，故路由维度无需内部变量回溯。

与 tensor 规模相关的内部量 `totalElements` 的推导关系记录如下（用于说明 group_dims 与 constraint_note 的数值来源）：

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `totalElements >= 1` | L168: `totalElements = varShape.GetShapeSize()` | `totalElements(=var 元素总数) >= 1` | group_dims.totalElements（取值边界 lo=1） |
| `totalElements == 0`（空 tensor 边界） | L273-280: `if (totalElements==0){ SetBlockDim(1); SetTilingKey(dataType); }` | `totalElements == 0` 单核短路、key 仍按 dtype 设置 | constraint_note（约束文字，边界由框架空 tensor 用例覆盖） |
| UB 每元素占用随 dtype 变化 | L198: `ubBufCount = (dataType==DT_FLOAT)?19:16` | fp32=19 单位 / fp16,bf16=16 单位，仅影响 ubFactor 上限，不改 key 与 tensor shape | constraint_note（约束文字） |

### 复合维度映射

本 group 无耦合维度，所有路由维度独立取值。唯一路由维度为 dataType（经 per_dtype 分桶表达），唯一 tensor 规模维度为 totalElements（group_dims，dtype 无关）。

### constraint_note 一致性核验

constraint_note 中出现的所有数值/条件均可在上表找到对应：
- `dataType ∈ {float32, float16, bfloat16}` → key {0,1,27}：触发条件表（cpp:173/217-218）
- coreNum=64 / 512 元素对齐 / 256B UB 对齐：触发条件表（切分策略，cpp:186/199）
- fp32=19 / fp16,bf16=16 UB 每元素占用：等价推导表（cpp:198）
- `totalElements >= 1`、`totalElements == 0` 空 tensor 边界：等价推导表（cpp:168/273-280）
- accum/linear/grad shape 与 var 一致、lr/l1/l2/lr_power 为 0D 或 numel==1、全部输入 dtype 与 var 一致：源码约束 C6/C7/C8（cpp:70/83/94），均为输入合法性前置约束，非中间变量。

无中间变量名残留于 constraint_note。
