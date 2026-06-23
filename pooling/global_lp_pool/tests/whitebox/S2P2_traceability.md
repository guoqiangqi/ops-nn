# 参数推导可追溯性报告：GlobalLpPool (Ascend950PR (DAV_3510, arch35))

## Group: empty_A

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `tc.A == 0` | global_lp_pool_tiling_arch35.cpp:161 | A=N*C=0 时设置 isEmptyA=true，进入 empty tensor 分支 |
| `isEmptyA` 为 true | global_lp_pool_tiling_arch35.cpp:524 | ComputeTiling 主分支判断：进入 FillEmptyTilingData |
| `isEmptyA` 参数传入 FillEmptyTilingData | global_lp_pool_tiling_arch35.cpp:442 | isEmptyA=true 分支设置 usedCoreNum=0，内核无操作 |
| tilingKey = (1u << 0) \| (0u << 1) | global_lp_pool_tiling_arch35.cpp:527 | isEmptyTensor=1, isTailR=0 |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `tc.A == 0` | L161: `tc.A = n * c` (L152), n=shape[0], c=shape[1] | `A == 0` | constraint_note（A=0 触发 EMPTY_A） |
| `usedCoreNum == 0` | L444: 由 isEmptyA=true 直接赋值 | `A == 0` → isEmptyA=true → usedCoreNum=0 | constraint_note（内核无操作） |
| 无内部变量回溯影响 R | R 在 empty_A 中未参与任何 internal_variable 计算 | R 为非路由维度，取 [0, 65536] 区间 10 值 | group 级 `R` 字段 |

## Group: empty_R

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `tc.A > 0` （隐式，因 A==0 提前返回） | global_lp_pool_tiling_arch35.cpp:161 | A>0 才进入第二个判断 |
| `tc.R == 0` | global_lp_pool_tiling_arch35.cpp:165 | R=0 设置 isEmptyR=true |
| `isEmptyR` 为 true | global_lp_pool_tiling_arch35.cpp:524 | ComputeTiling 主分支判断：进入 FillEmptyTilingData |
| `isEmptyA` 为 false | global_lp_pool_tiling_arch35.cpp:442 | isEmptyA=false 分支走 EMPTY_R 逻辑 |
| tilingKey = (1u << 0) \| (0u << 1) | global_lp_pool_tiling_arch35.cpp:527 | isEmptyTensor=1, isTailR=0 |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `tc.R == 0` | L158: `R = product(spatial dims)` | `R == 0` | constraint_note（R=0 触发 EMPTY_R） |
| `aUb` = min(maxInitElem, CeilDiv(A, coreNum), A) | L465-467: EMPTY_R 中 aUb 计算 | `A = N*C`（A 取值范围 [1, 65536]） | per_dtype.A（5 值：1,16,256,4096,65536） |
| `usedCore` = from aChunks/coreNum 分布 | L470-474: 核间负载分配 | `A > 0`，A=1→单核，A>>28→全核 | constraint_note（A>0，平台 28 核） |

## Group: normal_AR_p1

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `tc.isEmptyA == false && tc.isEmptyR == false` | global_lp_pool_tiling_arch35.cpp:524（隐式） | 非 empty tensor：进入 Normal 计算路径 |
| Normal 路径完整流水线 | global_lp_pool_tiling_arch35.cpp:540-556 | CalcAUbFactor → CalcRFromBudget → TryExpandA → CalcBufferSizes → CalcMultiCoreSplit → CheckCacheBufConstraint |
| tilingKey = (0u << 0) \| (1u << 1) | global_lp_pool_tiling_arch35.cpp:566 | isEmptyTensor=0, isTailR=1 |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `pVal == 1.0f` | kernel.h:321 → Reg::Abs | `p == 1.0` | constraint_note（p=1.0 Abs 快速路径） |
| `invPVal == 1.0f` | kernel.h:433 → identity | `p == 1.0`（invP=1.0） | constraint_note（PostElewise 恒等路径） |
| `kNeedCast = !(std::is_same_v<D_T, float>)` | kernel.h:266 | `dtype == half/bf16` | constraint_note（half/bf16 需 Cast） |
| `aUbFactor = min(maxInitElem, CeilDiv(A,coreNum), A)` | L183-184 | `A = N*C`，A 范围 [1, 65536] | per_dtype.A |
| `rUbFactor = min(rIMax, R)` | L206 | `R` 范围 [1, 65536] | per_dtype.R（与 tiling 参数计算链无关，R 取独立值范围） |

## Group: normal_AR_p2

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| 同 normal_AR_p1（tiling 代码不区分 p 值） | global_lp_pool_tiling_arch35.cpp:540-556 | 与 normal_AR_p1 共用同一 tiling 计算链 |
| tilingKey = (0u << 0) \| (1u << 1) | global_lp_pool_tiling_arch35.cpp:566 | isEmptyTensor=0, isTailR=1 |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `pVal == 2.0f` | kernel.h:334 → Reg::Mul(vx,vx) | `p == 2.0` | constraint_note（p=2.0 平方快速路径） |
| `invPVal == 0.5f` | kernel.h:453 → Reg::Sqrt | `p == 2.0`（invP=0.5） | constraint_note（PostElewise Sqrt 路径） |
| `kNeedCast = !(std::is_same_v<D_T, float>)` | kernel.h:266 | `dtype == half/bf16` | constraint_note（half/bf16 需 Cast） |
| `aUbFactor = min(maxInitElem, CeilDiv(A,coreNum), A)` | L183-184 | `A` 范围 [1, 65536] | per_dtype.A |
| `rUbFactor = min(rIMax, R)` | L206 | `R` 范围 [1, 65536] | per_dtype.R |

## Group: normal_AR_p_general

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| 同 normal_AR_p1（tiling 代码不区分 p 值） | global_lp_pool_tiling_arch35.cpp:540-556 | 与 normal_AR_p1 共用同一 tiling 计算链 |
| tilingKey = (0u << 0) \| (1u << 1) | global_lp_pool_tiling_arch35.cpp:566 | isEmptyTensor=0, isTailR=1 |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `pVal != 1.0f && pVal != 2.0f` | kernel.h:354 → Abs+Ln+Muls(p)+Exp | `p != 1.0 且 p != 2.0` | per_dtype.p（5 值：0.1,0.5,1.5,3.0,10.0） |
| `tc.p != 0.0f` | global_lp_pool_tiling_arch35.cpp:403 | `p != 0` | constraint_note（p≠0 安全除保护） |
| `invP` via general Ln+Muls(invP)+Exp | kernel.h:474 | `p` 取任意值（逆幂 = Ln+Muls(1/p)+Exp） | constraint_note（PostElewise 通用逆幂路径） |
| `kNeedCast = !(std::is_same_v<D_T, float>)` | kernel.h:266 | `dtype == half/bf16` | constraint_note（half/bf16 需 Cast） |
| `aUbFactor = min(maxInitElem, CeilDiv(A,coreNum), A)` | L183-184 | `A` 范围 [1, 65536] | per_dtype.A |
| `rUbFactor = min(rIMax, R)` | L206 | `R` 范围 [1, 65536] | per_dtype.R |

## constraint_note 校验对照表

| group | constraint_note 中引用的 param | 对应 traceability 行 |
|-------|-------------------------------|---------------------|
| empty_A | A=0, R 为非路由维度 | empty_A 第 1 行（A=0），第 3 行（R 非路由） |
| empty_R | A>0, R=0 | empty_R 第 1 行（R=0），第 2-3 行（A>0） |
| normal_AR_p1 | A>0, R>0, p=1.0, invP=1.0, half/bf16 Cast | normal_AR_p1 第 1-4 行 |
| normal_AR_p2 | A>0, R>0, p=2.0, invP=0.5, half/bf16 Cast | normal_AR_p2 第 1-4 行 |
| normal_AR_p_general | A>0, R>0, p!=1.0 && p!=2.0, p=0 保护, half/bf16 Cast | normal_AR_p_general 第 1-4 行 |
