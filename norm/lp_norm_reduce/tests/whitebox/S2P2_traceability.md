# 参数推导可追溯性报告：lp_norm_reduce (npu_arch=DAV_3510, soc_version=ASCEND950, chip_model=Ascend950PR, core_count=64, ub_size=248)

> 源码读取范围：op_host/arch35/lp_norm_reduce_tiling_arch35.cpp（P0）、op_kernel/arch35/lp_norm_reduce_tiling_key.h（P1）、op_kernel/arch35/lp_norm_reduce_dag.h（P1）。行号均指上述文件（tiling = lp_norm_reduce_tiling_arch35.cpp，dag = lp_norm_reduce_dag.h，key.h = lp_norm_reduce_tiling_key.h）。

## 全局：路由结构总览

| 层级 | 维度 | 写入位置 | 依据 |
|------|------|---------|------|
| op 级 7 分支路由 | `p_`（属性 p，Int/int64） | `group_dims.p_`（6 组定值退化、p_other 离散池） | tiling L261-275 p 整数比较分派链；p_ 是唯一 op 控制的 key 选择子（C10/C11/C16） |
| group 内 path 路由 | `xDtype_`（输入 x dtype） | `per_dtype.{dtype}` 分桶结构（dtype 不进 key，由 per-dtype binary 分派，key.h L20） | 各 Handle* 内 dtype if/else（见各组触发条件表）；C2 白名单 {FP16, BF16, FP32} |
| 框架 pattern 路由 | `axesEmpty_`（axes 属性空/缺省标志） | `per_dtype.{dtype}.dims.axesEmpty_`（离散 [true, false]） | tiling L336-345：axesEmpty_ 决定全轴归约（reduceAxis_ 填全部轴）vs 部分归约，进而路由框架 patternID（key.h L34-65 ASCENDC_TPL_SEL 枚举 Empty/A/AR/ARA/... 框架 pattern 变体，占运行时 key bit[2:10)，C16）。虽不影响 op 级 7 分支，但影响运行时 tiling key 与输出 shape，按路由维度处理以保证每个 path×dtype 双值覆盖 |

**框架内部变量不作为 param**（S2P1_path_list internal_variables，均为委托 atvoss ReduceSch 框架计算的纯中间变量，tiling 侧无对应输入回溯链）：

| 内部变量 | 计算位置 | 不纳入原因 |
|---------|---------|-----------|
| `key_.reduceTiling.patternID` | 框架 Tiling4ReduceOp/DoReduceTiling（tiling L98-104，框架范围外） | 按 shape/axes 由框架决定，op 侧无赋值链可回溯（C15/C16） |
| `key_.reduceTiling.loopARCount` / `loopInnerARCount` | 框架按 shape 计算 | 同上 |
| `key_.reduceTiling.isContiguous` | 框架判断输入连续性 | 同上 |
| `key_.templateNum` | tiling L280 `key_.templateNum = templateNum_`（templateNum_ 在各 Handle* 内赋值） | 不是独立输入维度，是 `p_` 的确定性编码（见各组等价推导表），其取值已通过 `key` 字段进入 per_dtype entry |
| `key_.reduceTiling.batchInvariant`（caller_option） | tiling L251（GetDeterministicLevel()==3 时置 1，进 key bit[1]） | 由调用方执行模式控制，与算子输入无关，正交于 7 分支，不产生独立路径（C9），不进参数空间 |

**epsilon / keepdim 不纳入**：tiling L383-384 注释明确不读取（epsilon reduce 段不参与计算、keepdim 由 InferShape 承接），不属于任何约束或 input_variables，由下游 case-mapper 注入默认值（epsilon=1e-12、keepdim=false）。

**复合维度**：本算子无耦合维度，所有路由维度（`p_`、`axesEmpty_`）独立取值，无 compound_dims。

**元素数校验（Step 4）**：op 级无 shape 维度（tile factor 与 reduce pattern 选择整体委托 atvoss ReduceSch，C16/tiling_analysis delegated），max_product/min_product 校验不适用；shape/rank 覆盖由 Step 5 按 operator model 约束（rank ∈ [0,8]）组装，无残余风险。

---

## Group: p_inf

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `p_ == P_POS_INF (2147483647)` | tiling L261→L262（HandlePInf） | group 级条件：+inf 映射，max 归约 |
| `xDtype_ == ge::DT_FLOAT16` | tiling L179 | path T1K1（FP16 不升精度 Dag<half,half,half>，L181） |
| `xDtype_ == ge::DT_BF16` | tiling L184 | path T1K2（升精度 Dag<half,float,half>，L185） |
| `else`（xCtype_==DT_FLOAT，由 C2 白名单等价） | tiling L188 | path T1K3（Dag<float,float,float>，L189） |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `key_.templateNum == 5` | dag L40 `TEMPLATE_P_INF = 5`；tiling L178 `templateNum_ = TEMPLATE_P_INF`；tiling L280 `key_.templateNum = templateNum_`；tiling L76 GEN_REDUCE_TILING_KEY（key.h L31-32：TemplateNum 4bit，bit[26:30)） | `p_ == 2147483647` | group_dims.p_（取值：value=2147483647） |
| `key_.templateNum == 5` | 同上 | `p_ == 2147483647` → key 分量 = 5 | per_dtype.{float16,float32,bfloat16}.key = 5（取值边界） |
| `p_ 为 ±inf 映射且（任一归约维长度为 0 或 axesEmpty_ 为 true 且元素总数为 0）→ tiling 期报错` | tiling L395（p_ != P_POS_INF && p_ != P_NEG_INF 提前返回）、L404-410（hasEmptyReduceDim 遍历）、L411 OP_CHECK_IF 报错 | `p_ == ±214748364{7,8}` 时禁止空归约域 | constraint_note（约束文字：红线条款） |
| `axesEmpty_ ∈ {true, false}` | tiling L336-338（axisListPtr 空或 size==0 → axesEmpty_=true，L339-342 reduceAxis_ 填全部轴）；L345（非空 → axesEmpty_=false，L349-368 负轴归一+去重）；C6 | axes 空/缺省 → 全轴归约；axes 非空 → 部分归约 | per_dtype.{dtype}.dims.axesEmpty_（取值：[true, false]）+ constraint_note（约束文字：每轴 ∈ [-rank, rank) 来自 tiling L353 域检查 C5） |

### 复合维度映射

本 group 无耦合维度，所有路由维度（`p_`、`axesEmpty_`）独立取值。

---

## Group: p_ninf

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `p_ == P_NEG_INF (-2147483648)` | tiling L263→L264（HandlePNinf） | group 级条件：-inf 映射，min 归约 |
| `xDtype_ == ge::DT_FLOAT16` | tiling L206 | path T2K1（FP16 不升精度 Dag<half,half,half>，L208） |
| `xDtype_ == ge::DT_BF16` | tiling L211 | path T2K2（升精度 Dag<half,float,half>，L212） |
| `else`（DT_FLOAT） | tiling L215 | path T2K3（Dag<float,float,float>，L216） |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `key_.templateNum == 4` | dag L39 `TEMPLATE_P_NINF = 4`；tiling L205 `templateNum_ = TEMPLATE_P_NINF`；L280/L76 同 p_inf 链 | `p_ == -2147483648` | group_dims.p_（取值：value=-2147483648） |
| `key_.templateNum == 4` | 同上 | key 分量 = 4 | per_dtype.{dtype}.key = 4（取值边界） |
| `p_ 为 ±inf 映射时空归约域报错` | tiling L395-415（同 p_inf 组，C7/C8） | 禁止空归约域 | constraint_note（约束文字：红线条款） |
| `axesEmpty_ ∈ {true, false}` | tiling L336-345（同 p_inf 组） | 全轴/部分归约 | per_dtype.{dtype}.dims.axesEmpty_（取值：[true, false]）+ constraint_note |

### 复合维度映射

本 group 无耦合维度，所有路由维度（`p_`、`axesEmpty_`）独立取值。

---

## Group: p0

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `p_ == 0` | tiling L265→L266（HandleP0） | group 级条件：非零元素计数 y=Σ(x≠0) |
| `xDtype_ == DT_FLOAT16 \|\| xDtype_ == DT_BF16` | tiling L115 | path T3K1（Dag<half,float,half>，L120；BF16 结构等价实例化） |
| `else`（DT_FLOAT） | tiling L123 | path T3K2（Dag<float,float,float>，L124） |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `key_.templateNum == 0` | dag L35 `TEMPLATE_P0 = 0`；tiling L114 `templateNum_ = TEMPLATE_P0`；L280/L76 同前链 | `p_ == 0` | group_dims.p_（取值：value=0） |
| `key_.templateNum == 0` | 同上 | key 分量 = 0 | per_dtype.{dtype}.key = 0（取值边界） |
| `axesEmpty_ ∈ {true, false}` | tiling L336-345 | 全轴/部分归约 | per_dtype.{dtype}.dims.axesEmpty_（取值：[true, false]）+ constraint_note |
| `p_ != ±inf 映射 → 空输入不报错（Empty pattern 输出 0）` | tiling L395-397（p_ 非 ±inf 直接返回成功）；框架 Empty pattern（C18：sum 类填 0） | 空 tensor 合法 | constraint_note（约束文字：空 tensor 合法） |

### 复合维度映射

本 group 无耦合维度，所有路由维度（`p_`、`axesEmpty_`）独立取值。

---

## Group: p1

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `p_ == 1` | tiling L267→L268（HandleP1） | group 级条件：y=Σ\|x\| |
| `xDtype_ == DT_FLOAT16 \|\| DT_BF16` | tiling L137 | path T4K1（L138） |
| `else`（DT_FLOAT） | tiling L141 | path T4K2（L142） |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `key_.templateNum == 1` | dag L36 `TEMPLATE_P1 = 1`；tiling L136；L280/L76 | `p_ == 1` | group_dims.p_（取值：value=1） |
| `key_.templateNum == 1` | 同上 | key 分量 = 1 | per_dtype.{dtype}.key = 1（取值边界） |
| `axesEmpty_ ∈ {true, false}` | tiling L336-345 | 全轴/部分归约 | per_dtype.{dtype}.dims.axesEmpty_（取值：[true, false]）+ constraint_note |
| `p_ != ±inf 映射 → 空输入不报错` | tiling L395-397 | 空 tensor 合法 | constraint_note |

### 复合维度映射

本 group 无耦合维度，所有路由维度（`p_`、`axesEmpty_`）独立取值。

---

## Group: p2

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `p_ == 2` | tiling L269→L270（HandleP2） | group 级条件：y=Σx²（Mul 链主路径）；属性 p 缺省时 P_DEFAULT=2（tiling L61、L381 `(pPtr == nullptr) ? P_DEFAULT : *pPtr`）同落本 group |
| `xDtype_ == DT_FLOAT16 \|\| DT_BF16` | tiling L93 | path T5K1（L98） |
| `else`（DT_FLOAT） | tiling L101 | path T5K2（L102） |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `key_.templateNum == 2` | dag L37 `TEMPLATE_P2 = 2`；tiling L92；L280/L76 | `p_ == 2`（含缺省语义） | group_dims.p_（取值：value=2） |
| `key_.templateNum == 2` | 同上 | key 分量 = 2 | per_dtype.{dtype}.key = 2（取值边界） |
| `p 缺省（pPtr==nullptr）→ p_ = P_DEFAULT = 2` | tiling L61 `P_DEFAULT = 2`；L381 三目赋值 | 属性 p 未设置 ≡ p_ == 2 | constraint_note（约束文字：缺省默认值条款） |
| `axesEmpty_ ∈ {true, false}` | tiling L336-345 | 全轴/部分归约 | per_dtype.{dtype}.dims.axesEmpty_（取值：[true, false]）+ constraint_note |
| `p_ != ±inf 映射 → 空输入不报错` | tiling L395-397 | 空 tensor 合法 | constraint_note |

### 复合维度映射

本 group 无耦合维度，所有路由维度（`p_`、`axesEmpty_`）独立取值。

---

## Group: p3

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `p_ == 3` | tiling L271→L272（HandleP3） | group 级条件：y=Σ\|x\|³（Mul 链）；L157 GetPowerTmpBufferFactorSize 预留 Power tmpBuffer（影响 tile factor 预算，不影响分支选择，C21） |
| `xDtype_ == DT_FLOAT16 \|\| DT_BF16` | tiling L159 | path T6K1（L160） |
| `else`（DT_FLOAT） | tiling L163 | path T6K2（L164） |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `key_.templateNum == 3` | dag L38 `TEMPLATE_P3 = 3`；tiling L158；L280/L76 | `p_ == 3` | group_dims.p_（取值：value=3） |
| `key_.templateNum == 3` | 同上 | key 分量 = 3 | per_dtype.{dtype}.key = 3（取值边界） |
| `GetPowerTmpBufferFactorSize(true,false,false,sizeof(float),...)` | tiling L157（reservedNode/reservedSize，C21） | 无 param 等价条件（仅 UB 预算预留，不改路由） | constraint_note（约束文字：预留 tmpBuffer 条款） |
| `axesEmpty_ ∈ {true, false}` | tiling L336-345 | 全轴/部分归约 | per_dtype.{dtype}.dims.axesEmpty_（取值：[true, false]）+ constraint_note |
| `p_ != ±inf 映射 → 空输入不报错` | tiling L395-397 | 空 tensor 合法 | constraint_note |

### 复合维度映射

本 group 无耦合维度，所有路由维度（`p_`、`axesEmpty_`）独立取值。

---

## Group: p_other

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `else`（p_ ∉ {P_POS_INF, P_NEG_INF, 0, 1, 2, 3}，即 ∉ {2147483647, -2147483648, 0, 1, 2, 3}，含负 p 与 ≥4） | tiling L273→L274（HandlePOther）；tiling L258-259 注释「其他整数（≥4 及负 p）」 | group 级条件：y=Σ\|x\|^p（Power 路径）；L231 GetPowerTmpBufferFactorSize 预留 Power tmpBuffer（C21） |
| `xDtype_ == DT_FLOAT16 \|\| DT_BF16` | tiling L235 | path T7K1（L236） |
| `else`（DT_FLOAT） | tiling L239 | path T7K2（L240） |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `key_.templateNum == 6` | dag L41 `TEMPLATE_P_OTHER = 6`；tiling L232 `templateNum_ = TEMPLATE_P_OTHER`；L280/L76 | `p_ ∉ {-2147483648, 0, 1, 2, 3, 2147483647}` | group_dims.p_（取值：values=[-3,-2,-1,4,5,6,8,16,32,64]，覆盖负 p 与 ≥4 两子域） |
| `key_.templateNum == 6` | 同上 | key 分量 = 6 | per_dtype.{dtype}.key = 6（取值边界） |
| `tilingData.p = (float)p_`（Power 指数下发） | tiling L71 `tilingData_->p = static_cast<float>(p_)`；kernel 侧 SetVar<float, VAR_INDEX_1> 消费（C20，kernel L100） | p_ 取值即 Power 指数（负 p 时含 0 元素结果为 inf，dag L174 注释「数学正确，不报错」） | group_dims.p_（取值）+ constraint_note（约束文字：p_<0 含 0 元素 → inf 条款） |
| `axesEmpty_ ∈ {true, false}` | tiling L336-345 | 全轴/部分归约 | per_dtype.{dtype}.dims.axesEmpty_（取值：[true, false]）+ constraint_note |
| `p_ != ±inf 映射 → 空输入不报错` | tiling L395-397 | 空 tensor 合法（输出 0） | constraint_note |

### 复合维度映射

本 group 无耦合维度，所有路由维度（`p_`、`axesEmpty_`）独立取值。

---

## constraint_note 校验结论

逐组核验 S2P2_analysis_data.json 中 constraint_note 引用的全部数值与条件，均可回溯到上表「写入位置 = constraint_note / group_dims / per_dtype」行：

| constraint_note 中的数值/条件 | 对应推导行 |
|------------------------------|-----------|
| p_ == 2147483647 / -2147483648 / 0 / 1 / 2 / 3 | 各组 `key_.templateNum == {N}` 行（p 分派链 L261-275 + dag L35-41） |
| key = 5 / 4 / 0 / 1 / 2 / 3 / 6 | 各组 `key_.templateNum == {N}` 行（key 分量） |
| P_OTHER 域 ∉ {-2147483648,0,1,2,3,2147483647}、负 p 与 ≥4、含 0 元素 p_<0 → inf | p_other 组 `key_.templateNum == 6` 行与 `tilingData.p` 行 |
| dtype 三条独立实例化分支 / FP16 与 BF16 共用路径、FP32 独立路径 | 各组触发条件表（Handle* dtype if/else 行号） |
| axesEmpty_ true=全轴归约 / false=部分归约；每轴 ∈ [-rank, rank)、负轴归一后去重 | 各组 `axesEmpty_ ∈ {true, false}` 行（tiling L336-345、L353、L361-367） |
| ±inf 空归约域红线（任一归约维长 0 或 axesEmpty_ 且元素总数 0） | p_inf / p_ninf 组 `空归约域报错` 行（tiling L395-415） |
| 空 tensor 合法 / 求和单位元 0 | 各求和类组 `p_ != ±inf → 空输入不报错` 行（tiling L395-397） |
| epsilon/keepdim tiling 不读取、下游注入默认值 | 全局节「epsilon / keepdim 不纳入」（tiling L383-384） |
| rank ∈ [0,8]（shape 由 Step 5 组装） | operator model inputs.x.rank（无 tiling 源码 shape 维度，Step 4 元素数校验不适用） |

无中间变量名残留（constraint_note 中未出现 templateNum_/key_/reduceAxis_/totalNum 等 tiling 内部变量名）。
