# 参数推导可追溯性报告：apply_ftrl (Ascend910B3 / DAV_2201 / arch22)

## 数据类型路由与 tiling key 编码（全局）

| 模板参数 | 取值列表（DECL 顺序） | 索引 | 来源 |
|---------|---------------------|------|------|
| `D_T_VAR` | C_DT_FLOAT16, C_DT_BF16, C_DT_FLOAT | 0,1,2 | apply_ftrl_tiling_key.h:46 |
| `PAD_TAIL` | 0, 1 | 0,1 | apply_ftrl_tiling_key.h:47 |
| `HAS_L1` | 0, 1 | 0,1 | apply_ftrl_tiling_key.h:48 |

tiling key 由 `ASCENDC_TPL_SEL_PARAM(context, dTypeVar, padTail, hasL1)`（apply_ftrl_tiling.cpp:180,224）按 DECL 低位到高位的位置基数编码：
`key = idx(D_T_VAR) + idx(PAD_TAIL) * 3 + idx(HAS_L1) * 3 * 2`（基数 3 × 2 × 2 = 12）。
host 永远只产出 `HAS_L1=1`（idx=1），故可达 key 仅为 {6,7,8,9,10,11}；`HAS_L1=0`（idx=0）对应的 key {0,1,2,3,4,5} 为 dead（仅 kernel-direct UT 可驱动，见 S2P1 P_dead_1..6）。

| 路径 | (D_T_VAR, PAD_TAIL, HAS_L1) | key |
|------|----------------------------|-----|
| P1 (float16 承载) | (0,0,1) | 6 |
| P1 (bfloat16 承载) | (1,0,1) | 7 |
| P1 (float32 承载) | (2,0,1) | 8 |
| P2,P3 (fp16,pad0) | (0,0,1) | 6 |
| P4,P5 (fp16,pad1) | (0,1,1) | 9 |
| P6,P7 (bf16,pad0) | (1,0,1) | 7 |
| P8,P9 (bf16,pad1) | (1,1,1) | 10 |
| P10,P11 (fp32,pad0) | (2,0,1) | 8 |
| P12,P13 (fp32,pad1) | (2,1,1) | 11 |

注：S2P2_param_def.json 的 per_dtype.key 取该 dtype 的不补尾（PAD_TAIL=0）代表 key（6/7/8）；补尾 key（9/10/11）由 var_totalElements 取值列表中非 32 倍数的值触发，完整 key 集合写入顶层 tiling_keys，供覆盖校验消费。

---

## Group: empty_noop

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `totalElements == 0` | apply_ftrl_tiling.cpp:173 | 空张量分支入口；SetBlockDim(1)，产出最简二进制后直接返回 |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `totalElements == 0` | apply_ftrl_tiling.cpp:127: `totalElements = EnsureNotScalar(varShape).GetShapeSize()` | `var_totalElements == 0` | per_dtype.{dtype}.var_totalElements（取值全为 0） |
| `padTail == 0`（强制） | apply_ftrl_tiling.cpp:178: `uint32_t padTail = 0U` | 与 params 无关（空分支硬编码不补尾） | constraint_note（约束文字） |
| `hasL1 == 1`（强制） | apply_ftrl_tiling.cpp:179: `uint32_t hasL1 = 1U` | 与 params 无关（host 无法在 tiling 时读取 Device GM 上的 l1 标量，恒置 1） | constraint_note（约束文字） |

注：本 group 的 `l1_value` 不进入路由——kernel 在 Init 阶段因 totalElements==0 短路返回（apply_ftrl.h:220-223），Process 在使用 l1 之前即返回（apply_ftrl.h:510-512），故 l1_value 不影响 behaviour，统一取默认值（见 constraint_note）。

---

## Group: elementwise_main

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `totalElements != 0`（空分支 else） | apply_ftrl_tiling.cpp:173 取反 → 184 起 | 进入逐元素主分支：多核切分 + UB 切片 + FTRL 计算 |
| `(totalElements % ubBlockSize) != 0 ? 1 : 0` | apply_ftrl_tiling.cpp:222 | padTail dispatch 位：是否非 32B 对齐尾部 |
| `hasL1 = 1U`（强制） | apply_ftrl_tiling.cpp:223 | HAS_L1 恒置 1；kernel 在运行时 l1==0 时走快速路径 |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `totalElements != 0` | apply_ftrl_tiling.cpp:127: `totalElements = EnsureNotScalar(varShape).GetShapeSize()` | `var_totalElements != 0`（下界 1） | per_dtype.{dtype}.var_totalElements（取值列表下界 1） |
| `padTail == 0` | apply_ftrl_tiling.cpp:222: `padTail = ((totalElements % ubBlockSize) != 0) ? 1U : 0U`；ubBlockSize=32（C5: GetUbBlockSize 在本平台返回常量 32U，apply_ftrl_tiling.cpp:185） | `var_totalElements % 32 == 0` | per_dtype.{dtype}.var_totalElements（取值列表中 64/2048/65536） + constraint_note（约束文字） |
| `padTail == 1` | 同上 | `var_totalElements % 32 != 0` | per_dtype.{dtype}.var_totalElements（取值列表中 1/4095） + constraint_note（约束文字） |
| `hasL1 == 1`（强制） | apply_ftrl_tiling.cpp:223: `uint32_t hasL1 = 1U`（host 无法读取 Device GM 标量 l1，恒置 1） | 与 params 无关；运行时 l1 路由见下两行 | constraint_note（约束文字） |
| `l1Scalar_ == 0.0f`（kernel 运行时快速路径） | apply_ftrl.h:421（l1Scalar_ 由 apply_ftrl.h:269 从 l1 GM 标量加载，等于 l1_value） | `l1_value == 0` | per_dtype.{dtype}.l1_value（取值 0.0） + constraint_note（约束文字） |
| `l1Scalar_ != 0.0f`（kernel 运行时全路径） | 同上 | `l1_value != 0` | per_dtype.{dtype}.l1_value（取值 0.0001/0.001/0.01/0.1） + constraint_note（约束文字） |
| `blockFactor`（内部数值，非 key） | apply_ftrl_tiling.cpp:190: `blockFactor = CeilAlign(CeilDiv(totalElements, coreNum), ubBlockSize)`；coreNum=40, ubBlockSize=32 | 不路由 group；仅影响多核切分数值（var_totalElements 越大用核越多） | 不进入 params（内部计算中间变量，C6/C8/C9 均为数值非 key） |
| `ubFactor`（内部数值，非 key） | apply_ftrl_tiling.cpp:202-213: min(2048, ubCapacityElem)，按 64 元素下对齐、按 blockFactor 上限封顶、按 64 元素下限托底 | 不路由 group；在本平台（ub=192KB）2048 上限分支永不命中（C7），仅影响切片数值 | 不进入 params（内部计算中间变量） |

注：`var_dtype` 路由 D_T_VAR 数据类型位（C16/C17：float 走 ReinterpretCast 复用输入张量；bf16/fp16 另分配 fp32 缓冲并 Cast；bf16 标量需借道 DataCopyPad+Cast），三种数据类型共用同一套切分判断，仅 dispatch key 数据类型位与标量加载方式不同；故各 dtype 同属本 group，由 per_dtype 区分。

### constraint_note 校验

- `empty_noop.constraint_note` 引用 `var_totalElements == 0`、不补尾、含 L1、与数据类型无关、l1_value 取默认值——全部可在上表「写入位置 = constraint_note」行找到对应，无中间变量名残留。
- `elementwise_main.constraint_note` 引用 `var_totalElements != 0`、`var_totalElements % 32 == 0/!= 0`（含数值 32、64、2048、65536、1、4095）、`l1_value == 0 / != 0`（含数值 0.0、0.0001、0.001、0.01、0.1）、三种数据类型 float16/bfloat16/float32——全部可在上表「写入位置 = constraint_note」行找到对应，无中间变量名（blockFactor/ubFactor/padTail/hasL1/l1Scalar_/ubBlockSize）残留。
