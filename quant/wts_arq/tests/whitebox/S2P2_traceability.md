# 参数推导可追溯性报告：wts_arq (DAV_3510 / ASCEND950, core_count=72, ub_size=248KB)

## 参数化总约定（params → tensor 形状构造规则）

所有 group 以 **collapse 后形状** 为参数空间（tiling 决策只依赖 collapsed dims/flags，见 `CollapseShape` wts_arq_tiling.cpp:108-143）：

- `shapeLen`：collapsed rank（路由维）。
- `d0..d7`：collapsed 各轴轴长；`i >= shapeLen` 时取值 1 为 padding 哨兵，**不入 shape**。
- `f0..f7`：collapsed 各轴广播 flag；`i >= shapeLen` 时为 0 padding。
- 形状实现（realization）：原始 w rank = shapeLen，w 轴 i 长度 = `d_i`；`w_min`/`w_max` 轴 i = `1`（f_i=1）或 `d_i`（f_i=0，含 d_i=0 时取 0）；`y` shape = w shape。
- 合法性：各 group 的 f_i 表达式保证相邻 flag 严格交替 → collapse 不再合并 → 实现的 collapsed 形状与参数一致；flag=T 轴 d_i >= 2（w>1 才构成 C12 定义的广播轴）。
- dtype：`w_dtype` 路由；w_min/w_max/y dtype 同步 w（C3）；`num_bits` 固定 8（C1，唯一合法值，不设参数）；`offset_flag` 为非路由标量属性（不影响 tiling 分支，仅写入 tiling->offsetFlag，行396），由下游 case-mapper 注入默认值。

## 平台常量锚定

| 常量 | 值 | 来源 |
|------|----|------|
| ubSize | 253952B (248KB) | 平台参数 |
| UB 可用 | 249856B | 253952 - UB_EXTRA_RESERVE(4096)，行430 |
| bytesPerElem | fp16=18 / fp32=20 | 4*4 + typeSize，行428 (C15) |
| perBufElems 初值（多维） | fp16=13824 / fp32=12480 | FloorAlign(249856/bytesPerElem, 256B/typeSize)，行430-431 |
| perBufElems 初值（OneDim） | fp16=13824 / fp32=12480 | 128B 对齐，同上 |
| shrink 步长 / 下限 | 32 elems / 1024 elems | SHRINK_STEP_BYTES/4=32，行451；MIN_TILE_ELEMS=1024，行452 |
| dcacheHalf | **4096B** | GetNddmaDcacheSize=8192（opbase platform_util.h:126-129，仓库 third_party 头文件确认）/2，行478 |

## Group: empty

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `isEmpty = (wElems == 0)` | wts_arq_tiling.cpp:533,437-446 | w 任一轴为 0 → 无实际工作，kernel 在 fusedProduct==0 退出 |
| `shapeLen <= 4 → RANK=4 / else RANK=8` | wts_arq_tiling.cpp:538-542 | 模板选择（C16） |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `isEmpty == true` | L305-315: `wElems = Π wShape[d]`，任一 dim==0 → wElems=0 | `d0 == 0`（退化，零轴固定在 collapsed 轴 0） | per_dtype.*.compound_dims.collapsed_shape.derived.d0 |
| `shapeLen <= 4` / `5~8` | L536: `shapeLen = collapse.dims.size()` | base `shapeLen ∈ [1,4]`（T1K1）/ `[5,8]`（T1K2） | per_dtype.*.compound_dims.collapsed_shape.base（取值边界） |
| 广播 flag 交替约束 | L121-137: 同 flag 相邻轴合并；w=0 轴 min 只能==w（C8）→ f0=F | `f_i = i % 2`（退化交替模式，f0=0） | constraint_note（约束文字）+ derived.f_i |

### 复合维度映射

| path | 复合维度名 | 耦合类型 | 子维度 | 耦合关系 | 基准维 |
|------|-----------|---------|--------|---------|--------|
| T1K1/T1K2 | collapsed_shape | 确定性 | d0..d7, f0..f7 | d_i 依赖 shapeLen（i>=shapeLen → padding 1）；f_i 为 shapeLen 的交替函数 | shapeLen |

## Group: brc_none_onedim

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `isOneDim = (shapeLen == 1)` | wts_arq_tiling.cpp:424 | UB split 走 OneDim 分支（行151-156） |
| `!isOneDim && hasBroadcast` 为假 → brcMode=BRC_NONE | wts_arq_tiling.cpp:467-468 | isOneDim 时决策链不进入 |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `shapeLen == 1` | L120-137: 无广播时全合并为 1 维；或 rank1 输入 | `shapeLen` 退化固定 1 | per_dtype.*.dims.shapeLen（{"value":1}） |
| `collapse.hasBroadcast ∈ {false,true}` | L121: `isBroadcast = (min==1 && w>1)` | `f0 ∈ {0,1}`：f0=0 → w_min=w；f0=1 → w_min=[1] 全广播 | per_dtype.*.dims.f0（取值列表） |
| 无 | — | `d0 ∈ [1,65536]`：覆盖标量(1)、UB 内小 tensor、超 perBufElems(13824/12480) 多 tile 场景 | per_dtype.*.dims.d0（取值边界） |

### 复合维度映射

本 group 无耦合维度，所有路由维度独立取值。

## Group: brc_ub_nlast

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `lastAxisNotBroadcast && hasOuterBroadcast && dims[last]*typeSize >= dcacheHalf` | wts_arq_tiling.cpp:470,472-477,479-480 | priority 2 → brcMode=BRC_UB |
| `shapeLen <= 4 / 5~8` | wts_arq_tiling.cpp:538-542 | RANK=4 / RANK=8 |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `collapse.dims[last] * typeSize >= dcacheHalf` | L478: `dcacheHalf = GetNddmaDcacheSize/2 = 8192/2 = 4096B` | `d_last * typeSize >= 4096` → 采样 big ∈ [2048,4096]：fp16 2048*2=4096B 命中边界，fp32 8192B 满足 | per_dtype.*.compound_dims.collapsed_shape.params.big（取值边界） |
| `lastAxisNotBroadcast == true` | L470: `minStrides[last] != 0` ⟺ flag[last]=F（L122 stride 置 0 条件） | `f_{shapeLen-1} == 0` | derived.f_i 交替表达式（末轴 F） |
| `hasOuterBroadcast == true` | L472-477: 存在 d<last 使 minStrides[d]==0 | shapeLen>=2 且严格交替、末轴 F ⟹ 倒数第二轴 flag=T，自动满足（冗余条件） | constraint_note（约束文字） |
| `collapse.hasBroadcast == true` | L139-141 | 交替模式含 flag=T 轴 ⟹ 满足 | constraint_note（约束文字） |
| flag 交替约束 | L124: 相邻同 flag 合并 | `f_i = (shapeLen-1-i) % 2 == 1`（退化交替模式） | derived.f_i + constraint_note |
| `shapeLen <= 4 / 5~8` | L536-542 | base shapeLen ∈ [2,4]（T4K1）/ [5,8]（T4K2）；shapeLen>=2 由 multi-dim 前提保证 | base（取值边界） |
| 元素数上限 | L316: `wElems <= 2^31`（C9） | max_product = 4096 * 4^7 = 2^26 < 2^31 ✓ | constraint_note（约束文字） |

### 复合维度映射

| path | 复合维度名 | 耦合类型 | 子维度 | 耦合关系 | 基准维 |
|------|-----------|---------|--------|---------|--------|
| T4K1/T4K2 | collapsed_shape | 确定性 | d0..d7, f0..f7, big, s0..s7 | d_last=big（随 shapeLen 定位末轴）；其余轴=s_i；f_i 为 shapeLen 交替函数 | shapeLen |

## Group: brc_ub_fp16

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `typeSize == 2 && (dims[last]*typeSize) % 32 == 0` | wts_arq_tiling.cpp:481-482 | priority 3 → brcMode=BRC_UB，仅 fp16 可达 |
| priority 2 不命中（末轴广播） | wts_arq_tiling.cpp:470,479 | lastAxisNotBroadcast=false 短路 priority 2 |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `typeSize == 2` | L348: fp16 → typeSize=2 | `w_dtype == float16`（float32 不可达本 group，per_dtype 仅含 float16） | per_dtype 仅 float16（取值边界） |
| `(dims[last] * 2) % 32 == 0` | L481 | `d_last = 16*m`，m ∈ [1,4] → d_last ∈ {16,32,48,64} | params.m + derived.d_i（取值边界） |
| priority 2 规避 | L470: 末轴 flag=T → lastAxisNotBroadcast=false | `f_{shapeLen-1} == 1`（与 dcacheHalf 取值无关，确定性规避） | derived.f_i 交替表达式（末轴 T） |
| flag 交替约束 | L124 | `f_i = (shapeLen-1-i) % 2 == 0`（退化交替模式） | derived.f_i + constraint_note |
| `shapeLen <= 4 / 5~8` | L536-542 | base shapeLen ∈ [2,4]（T5K1）/ [5,8]（T5K2） | base（取值边界） |

### 复合维度映射

| path | 复合维度名 | 耦合类型 | 子维度 | 耦合关系 | 基准维 |
|------|-----------|---------|--------|---------|--------|
| T5K1/T5K2 | collapsed_shape | 确定性 | d0..d7, f0..f7, m, s0..s7 | d_last=16*m；其余轴=s_i；f_i 为 shapeLen 交替函数（末轴 T） | shapeLen |

## Group: brc_nddma_without_loop

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| priority 2/3 均不命中 → brcMode=BRC_NDDMA | wts_arq_tiling.cpp:483-484 | priority 4 默认 |
| `shapeLen - split.axis <= NDDMA_MAX_DIMS(5)` → SCH_WITHOUT_LOOP | wts_arq_tiling.cpp:489-490 | schMode 决策 |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| priority 2 规避 | L470: 末轴 flag=T | `f_{shapeLen-1} == 1` | derived.f_i（末轴 T） |
| priority 3 规避 | L481: fp32 typeSize=4 恒不满足；fp16 需 d_last*2 % 32 != 0 | fp32 自动规避；fp16 `d_last ∈ [2,7]` → *2B ∈ [4,14]，%32!=0 | params.s_i hi=7（取值边界）+ constraint_note |
| `shapeLen - split.axis <= 5` | L162-185: split.axis 由内向外首个放不下轴；shrink（L454-463）只减 perBufElems → axis 单调不减 → 左式单调不增 | T6K1: shapeLen<=4 ⟹ 左式 <=4 恒成立；T6K2: shapeLen 退化固定 5 ⟹ 左式 <=5 恒成立（与 shrink 无关） | base（取值边界）+ constraint_note |
| flag 交替约束 | L124 | `f_i = (shapeLen-1-i) % 2 == 0`（退化交替模式） | derived.f_i |

### 复合维度映射

| path | 复合维度名 | 耦合类型 | 子维度 | 耦合关系 | 基准维 |
|------|-----------|---------|--------|---------|--------|
| T6K1 | collapsed_shape | 确定性 | d0..d7, f0..f7, s0..s7 | d_i=s_i（i<shapeLen）；f_i 交替（末轴 T） | shapeLen |
| T6K2 | collapsed_shape | 确定性 | 同上 | 同上，shapeLen 固定 5 | shapeLen |

## Group: brc_nddma_with_loop

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| brcMode=BRC_NDDMA（同上） | wts_arq_tiling.cpp:483-484 | priority 4 默认 |
| `shapeLen - split.axis > 5` → SCH_WITH_LOOP | wts_arq_tiling.cpp:489-490 | 需 shapeLen>=6（故仅 RANK=8 路径 T7K2 可达） |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `split.axis == 0` | L170-173: allFit（Π d_i <= perBufElems）→ axis=0；shrink 下限 floorElems=max(1024, alignElems)=1024（L452），shrink 后 perBufElems >= 1024 | `Π d_i <= 3*3*2^6 = 576 < 1024` ⟹ shrink 全程 allFit 成立 ⟹ axis 恒 0 | params p0/p1（lo2/hi3）+ derived.d_i 固定 2（取值边界）+ constraint_note |
| `shapeLen - 0 > 5` | 上式 | base `shapeLen ∈ [6,8]` | base（取值边界） |
| priority 2/3 规避 | 同 without_loop group | 末轴 flag=T；fp16 d_last∈{2,3} 非 16 倍数 | derived.f_i + constraint_note |
| flag 交替约束 | L124 | `f_i = (shapeLen-1-i) % 2 == 0` | derived.f_i |

### 复合维度映射

| path | 复合维度名 | 耦合类型 | 子维度 | 耦合关系 | 基准维 |
|------|-----------|---------|--------|---------|--------|
| T7K2 | collapsed_shape | 确定性 | d0..d7, f0..f7, p0, p1 | d0=p0, d1=p1 ∈ {2,3}，d_i(i>=2)=2（i<shapeLen）；f_i 交替（末轴 T）；乘积 <=576 约束由固定小值保证 | shapeLen |

## tiling key 说明

kernel 侧 0 条 TILING_KEY（C_constexpr dispatch），模板参数 RANK∈{4,8} 为唯一 key 维度（wts_arq_tiling_key.h:27-31，ASCENDC_TPL_SEL 按 RANK 选择）。analysis_data 中以 key=4/8 标识 RANK 模板值；brcMode/schMode 差异经 group 归属与 path 字段表达。

## Dead 路径记录

| path | dead_reason |
|------|------------|
| T3K1/T3K2 | 无广播轴 ⟹ 全部 collapse flag=F ⟹ L124 相邻同 flag 合并必然产出 shapeLen==1，与 isOneDim==false 矛盾（条件组合被源码约束完全排除） |

## constraint_note 一致性核验

逐 group 核验：constraint_note 中所有数值（4096B dcacheHalf、perBufElems 13824/12480、shrink 下限 1024、max_product 2^26、16*m、末轴交替模式、shapeLen 边界）均可在本报告「内部变量 → params 等价推导」表中找到来源行；未引用任何内部/中间变量名（isEmpty/hasBroadcast/perBufElems 等仅以计算链形式出现，等价后落在 params 上）。无 disputed 路径。
