# 代码概要

算子: LpNormReduce | 功能: 沿指定 axes 归约计算 y = Σ|x|^p（不开 p 次根、不夹 epsilon，开根/夹紧由 LpNormUpdate 承接），p 经 7 分支编译期模板分派 | 侧别: 混合（file_input 同时含 op_kernel 与 op_host）

> 检视范围：`op_kernel/`（lp_norm_reduce_apt.cpp + arch35/ 3 个 .h）与 `op_host/`（def/infershape .cpp + arch35/ tiling .h/.cpp）共 8 文件 1129 行。目录内无 .asc 文件（probe/ 下的 .asc 为独立探针工程，不在 file_input 范围）。

## 代码脉络

**入口**（3 个宿主入口 + 1 个 Kernel 入口）:
- `Tiling4LpNormReduceFunc`（op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:445）→ 经 `IMPL_OP_OPTILING(LpNormReduce).Tiling(...)` 注册（:504-506）→ GE 编排 tiling 阶段调用
- `TilingPrepare4LpNormReduce`（同文件 :457）→ 经 `.TilingParse<ReduceOpCompileInfo>` 注册（:506）→ binary 编译期平台信息提取
- `InferShape4LpNormReduce`（op_host/lp_norm_reduce_infershape.cpp:34，static）→ 经 `IMPL_OP_INFERSHAPE(LpNormReduce)` 注册（:80）→ 图编译 shape 推导
- `lp_norm_reduce`（op_kernel/lp_norm_reduce_apt.cpp:54，`__global__ __aicore__`，`template <REDUCE_TPL_PARAM, uint32_t TemplateNum>`）→ 经 ASCENDC_TPL_SEL 声明（lp_norm_reduce_tiling_key.h:34-65）由框架按 TilingKey 选中 binary 后下发 AI Core

**数据流**:
GM x（FP16/FP32/BF16，ND）→ tiling 侧 `GetInputParam` 读取 shape/dtype/axes 计算 `ReduceOpTilingData`（多核/UB 切分参数）+ `tilingData.p` + TilingKey → 下发 tiling buffer → kernel 侧 `GET_TILING_DATA_WITH_STRUCT` 解析 → `ReduceSch<DAG>` 框架按 DAG 声明执行 CopyIn(GM→UB) → Cast/Promote → 逐 p 分支数学 → ReduceSum/Max/Min → Cast(RINT) 回原 dtype → CopyOut(UB→GM y)

**计算核心**: `ReduceSch<REDUCE_TPL_VALUE, Dag>::Process(val)`（apt.cpp:67 等 7 处）→ 循环语义由 atvoss 框架按 `ReduceOpTilingData`（shape/stride/sliceNum/coreNum/ubFactorA/ubFactorR 等，见 reduce_tiling_data.h:22-43）驱动，多核切 A 轴、UB 切 R 轴分块搬运归约；算子代码本身无显式主循环（DAG 声明式）

**分支覆盖**:

| 分支条件 | 位置(文件:行) | 触发场景 | 处理逻辑 | 涉及 API |
|---------|-------------|---------|---------|----------|
| `TemplateNum == TEMPLATE_P0..P_OTHER`（if constexpr） | lp_norm_reduce_apt.cpp:63-103 | tiling 侧按 p 值设定 TilingKey 后 binary 分派 | 7 路编译期模板分发，各实例化对应 DAG 后 Init+Process | ReduceSch::Init/Process、SetVar |
| `TemplateNum == TEMPLATE_P_NINF`（empty 填充值） | lp_norm_reduce_apt.cpp:62 | Empty pattern 死路径兜底 | val=INFINITY（min 空集单位元），其余分支 val=0.0f | 无 |
| `xDtype_ == DT_FLOAT16 \|\| DT_BF16` vs else | tiling_arch35.cpp:93/115/137/159/235 | 求和类 5 分支 dtype 实例化 | FP16/BF16→`Dag<half,float,half>`、FP32→`Dag<float,float,float>` | Tiling4ReduceOp |
| `xDtype_` 三路（P_INF/P_NINF） | tiling_arch35.cpp:179-192/206-218 | max/min 分支 dtype 实例化 | FP16 不升精度 `Dag<half,half,half>`、BF16→`Dag<half,float,half>`、FP32→`Dag<float,float,float>` | Tiling4ReduceOp |
| `p_ == P_POS_INF/P_NEG_INF/0/1/2/3/else` | tiling_arch35.cpp:261-275 | p 整数比较分派 | 分别调 HandlePInf/HandlePNinf/HandleP0/P1/P2/P3/POther | Handle* → Tiling4ReduceOp |
| `axes 为空` | tiling_arch35.cpp:336-344 | axes 未设置或 {} | axesEmpty_=true，reduceAxis_ 填全部轴（全轴归约） | 无 |
| `dim < -rank \|\| dim >= rank` | tiling_arch35.cpp:353-359 | axes 域外 | OP_LOGE_FOR_INVALID_VALUE_WITH_REASON 报错返回 FAILED | 无 |
| `p=±inf 且（归约维含 0 长度 或 axes空且totalNum==0）` | tiling_arch35.cpp:411-415 | 空输入 × ±inf（无单位元） | tiling 期报错拦截（issue_20260904 决议） | OP_CHECK_IF |
| `axes->GetSize() == 0`（InferShape） | lp_norm_reduce_infershape.cpp:50 | axes 空 | 全轴归约：keepdim=false 输出 0 维标量，true 各维保留为 1 | 无 |
| `tmpAxes < 0`（InferShape） | lp_norm_reduce_infershape.cpp:57 | 负轴 | axis + rank(x) 归一 | 无 |
| `*keepdim`（InferShape） | lp_norm_reduce_infershape.cpp:63-65 | keepdim=true | 归约维保留为 1，否则删除 | 无 |

**关键变量流转**:
| 变量 | 来源 | 用途 | 流转路径 |
|------|------|------|----------|
| p_（int64） | 外部输入（Int 属性，默认 2） | p 分派 + Power 指数 | GetAndCheckAttrs 读取 → TilingReduce 整数比较分派 → SetTilingData 写 tilingData_->p → kernel P_OTHER 经 SetVar<float,VAR_INDEX_1> 消费 |
| templateNum_ | Tiling 分支设定 | TilingKey 的 TemplateNum 轴 | Handle* 设定 → key_.templateNum → GEN_REDUCE_TILING_KEY → SetTilingKey → kernel 模板参数 |
| reduceAxis_ | 外部输入（axes 属性） | 归约轴集 | 负轴归一+std::set 去重 → opInput.axes → 框架 GetInputParam/Tiling4ReduceOp 切分 |
| xDtype_ | 外部输入（输入 desc） | dtype 实例化矩阵选择 | GetAndCheckDtypes 读取并校验 → Handle* 三路/两路分支 |
| reduceTiling | Tiling 计算（框架） | 多核/UB 切分 | Tiling4ReduceOp 填充 → kernel 侧 `(ReduceOpTilingData*)&tilingData.reduceTiling` 传给 ReduceSch |
| DTYPE_X/DTYPE_Y 宏 | 构建系统注入（per-dtype binary） | kernel 实际 dtype | 构建系统按 binary dtype 注入 → apt.cpp 7 分支 Dag<DTYPE_X,...,DTYPE_Y> |
| val | 编译期常量 | Empty 路径填充值 | kernel 内 `(TemplateNum==TEMPLATE_P_NINF)?INFINITY:0.0f` → op.Process(val) |

**核心 API**: ReduceSch（Init/Process/SetVar）、Tiling4ReduceOp、GetInputParam、GEN_REDUCE_TILING_KEY、GetPowerTmpBufferFactorSize、EnsureNotScalar、GetCoreNumAiv/GetCoreMemSize/GetCacheLineSize/GetUbBlockSize/GetVRegSize、GetDeterministicLevel；DAG 原语：Vec::CopyIn/Cast/Abs/Mul/Power/Compare/Select/Duplicate/ReduceSumOp/ReduceMaxOp/ReduceMinOp/CopyOut、MAKE_CONST

**输出**: GM y（dtype 恒等于 x，契约红线 tiling_arch35.cpp:294-298 校验）→ 同步机制：算子层无显式 EnQue/DeQue，由 atvoss DAGSch 框架内部管理（模式 7 声明式）

## 算子业务语义（Kernel 侧）

**数学运算**: y = Σ_{axes} |x|^p（各分支显式公式见下）| **输入输出**: 1 输入 x（被归约张量）→ 1 输出 y（归约量；epsilon/keepdim/p 均为属性，keepdim 只影响 shape 不影响值）
**计算模式**: 模式 7 DAG Declarative (atvoss)（`DAGSch` + `Bind` + `Placeholder`，dag.h:73 等） | **同步契约**: 全部由框架 DAGSch/ReduceSch 封装，算子代码零显式同步原语；MemCfg=MemOptCfg<MemLevel::LEVEL_2>（L2 访存优化）

各分支数学（dag.h 注释与结构证据）：
- P0: y = Σ(x≠0)（非零计数，0^0 记 0；Cast→Compare(EQ,0)→Select(tensor-scalar,1,0)→ReduceSum）
- P1: y = Σ|x|（Cast→Abs→ReduceSum）
- P2: y = Σx²（默认主路径；Cast→Mul(x,x)→ReduceSum，Mul 链比 Power 精度好性能优）
- P3: y = Σ|x|³（Cast→Abs→Mul→Mul→ReduceSum）
- P_INF（p=INT_MAX）: y = max|x|（Cast→Abs→ReduceMax）
- P_NINF（p=INT_MIN）: y = min|x|（Cast→Abs→ReduceMin）
- P_OTHER（其他整数含负 p）: y = Σ|x|^p（Cast→Abs→Power(Var1=p)→ReduceSum；负 p 含 0 元素时结果 inf 不报错）

数学不变量：输出 dtype ≡ 输入 dtype；P_INF/P_NINF 无累加误差故 FP16 不升精度（GetPromoteType<half>::T=half，apt.cpp:38-41），求和类升 FP32 累加；min 空集单位元 +INFINITY、sum 空集单位元 0。

### 分支业务含义
| 分支条件 | 位置(文件:行) | 业务含义 | 处理逻辑 |
|---------|-------------|---------|---------|
| TemplateNum 7 值 | apt.cpp:63-103 | p 值到计算路径的编译时路由（不同算法变体 kernel） | if constexpr 各实例化对应 DAG，二进制不膨胀 |
| val 三元 | apt.cpp:62 | 空归约集的单位元语义（数学正确性兜底） | sum 类填 0、min 填 +inf |
| GetPromoteType 特化 | apt.cpp:34-51 | inf 场景 max/min 不需升精度（V2 先例） | half→half、bfloat16_t→float、float→float |

### 模板参数语义
| 参数 | 取值 | 业务含义 |
|------|------|---------|
| REDUCE_TPL_PARAM | 框架 reduce 模式参数组（Empty/A/AR/ARA/ARAR/ARARARAR/ARARARARA × Normal/Group × BatchInvariant，tiling_key.h:34-65） | 归约 pattern：A=非归约轴、R=归约轴的嵌套结构，由框架 DoReduceTiling 决定 |
| TemplateNum | 0..6（4bit） | p 值路由轴：P0/P1/P2/P3/P_NINF/P_INF/P_OTHER，编号照抄 V2 |
| Dtype（DAG 模板 T/PromoteT/OutT） | half/float 组合 | 输入 dtype/计算精度/输出 dtype 三元组，per-dtype binary 注入 DTYPE_X/DTYPE_Y |

## Tiling 业务语义（Tiling 侧）

**切分策略**: 按归约轴切（reduce 轴 R 分块 + 非归约轴 A 分核，具体由框架 Tiling4ReduceOp 按 ReduceOpTilingData.factorA*/factorR*/coreNum 执行） | **Buffer策略**: 框架按 Dag 参数规划；P3/P_OTHER 显式调 GetPowerTmpBufferFactorSize 预留 Power tmpBuffer（高阶 API 需 UB 临时空间，tiling_arch35.cpp:157/231）
**TilingKey 轴**: IsContiguous(1bit)/BatchInvariant(1bit，确定性 level==3 置 1)/PatternID(8bit)/LoopARCount(8bit)/LoopInnerARCount(8bit)（框架轴）+ TemplateNum(4bit，0..6，p 路由)（tiling_key.h:16-20）；dtype 不进 TilingKey，由 per-dtype binary 在 binary 匹配阶段分派

### 校验策略
| 校验条件 | 位置(文件:行) | 数学不变量 |
|---------|-------------|-----------|
| `xDtype_ != yDtype` 报错 | tiling_arch35.cpp:295-298 | 输出 dtype 恒等于输入（无 V2 的 FP16→FP32 组合） |
| x ∉ {FLOAT, FLOAT16, BF16} 报错 | tiling_arch35.cpp:300-303 | dtype 支持域 |
| `dim < -rank \|\| dim >= rank` 报错 | tiling_arch35.cpp:353-359 | axes ∈ [-rank(x), rank(x))（spec machine_constraint） |
| `hasEmptyReduceDim \|\| (axesEmpty_ && totalNum==0)`（p=±inf）报错 | tiling_arch35.cpp:411-415 | max/min 无空集单位元，空输入×±inf 数学无定义 |
| `vectorCoreNum == 0` 报错 | tiling_arch35.cpp:466-469 | 平台信息有效 |
| `ubSize <= CACHE_BUF_SIZE` 报错 | tiling_arch35.cpp:473-476 | UB 至少容纳 cache buffer |
| `cacheLineSize/ubBlockSize/vRegSize == 0` 报错 | tiling_arch35.cpp:480-495 | 平台信息有效 |
| `tilingContext_ == nullptr` 报错 | tiling_arch35.cpp:421-424 | 上下文非空 |
| InferShape 各 GetInputShape/GetOutputShape/GetAttrs/axes/keepdim 判空 | lp_norm_reduce_infershape.cpp:37-45 | 推导输入有效性 |

注：重复 axes 在 InferShape 层不排序不去重（只影响计数路径），tiling 层 std::set 归一+去重承接计算语义（infershape.cpp:20-21 注释、tiling_arch35.cpp:347-368）。

### 切分变量语义
| 变量 | 公式 | 业务含义 |
|------|------|---------|
| reduceAxis_ | axes 空→[0,rank)；否则负轴+rank 归一后 set 去重 | 有效归约轴集 |
| key_.reduceTiling.batchInvariant | `GetDeterministicLevel() == 3`（:251） | 确定性批量一致性开关 |
| opInput.reservedNode/reservedSize | `GetPowerTmpBufferFactorSize(true,false,false,sizeof(float),...)`（:157/231） | Power 高阶 API tmpBuffer 预留（Design Contract API Constraints #3） |
| ReduceOpTilingData.*（框架填充） | Tiling4ReduceOp 内部（外部黑盒） | factorACntPerCore/factorRCntPerCore=每核 A/R 工作量、ubFactorA/ubFactorR=UB 单块、coreNum/realCoreNum=核数、shape/stride/sliceNum/sliceShape/sliceStride=切片几何 |

### TilingKey 语义
| 轴 | 取值 | 业务含义 |
|----|------|---------|
| TemplateNum（本算子唯一自管轴） | 0..6 | p 值编译时路由（0=P0…6=P_OTHER），与 kernel 侧 if constexpr 一一对应 |
| BatchInvariant | 0/1 | 确定性 level==3 时置 1（V2 先例），影响框架归约顺序 |
| PatternID/Loop*Count | 框架 DoReduceTiling 决定 | 归约嵌套 pattern（AR/ARA/ARAR…）与循环深度 |

## 变量溯源

| 变量 | 声明(文件:行) | 初始化(文件:行) | 校验(文件:行) | 来源类型 |
|------|-------------|----------------|-------------|---------|
| p_（int64_t=2） | tiling_arch35.h:76 | tiling_arch35.cpp:380-381（GetInt 或 P_DEFAULT） | 无显式域校验（Int 属性任意整数合法，负 p/大 p 走 P_OTHER） | 外部输入（属性） |
| xDtype_（DT_FLOAT） | tiling_arch35.h:72 | tiling_arch35.cpp:289 | :295-303（dtype 域+一致性） | 外部输入 |
| reduceAxis_（vector<int64_t>） | tiling_arch35.h:77 | tiling_arch35.cpp:339-342（全轴）/367（去重插入） | :353-359（轴域） | 外部输入（属性派生） |
| axesEmpty_（bool=true） | tiling_arch35.h:78 | tiling_arch35.cpp:338/345 | 无需（布尔语义自洽） | 外部输入（属性派生） |
| templateNum_（uint32_t=0） | tiling_arch35.h:79 | 各 Handle* 首行（:92/114/136/158/178/205/232） | 枚举值 0..6 编译期约束（dag.h:35-41） | Tiling 内部 |
| key_（LpNormReduceTilingKey） | tiling_arch35.h:74 | :251（batchInvariant）/框架 GetInputParam（reduceTiling）/:280（templateNum） | 框架内部 | 混合 |
| tilingData_（LpNormReduceTilingData*） | tiling_arch35.h:75 | tiling_arch35.cpp:425（GetTilingData） | :74（rawTilingData 判空） | TilingContext |
| tilingContext_（nullptr） | tiling_arch35.h:73 | 构造函数 h:45 | tiling_arch35.cpp:421-424 | 外部输入 |
| val（kernel 局部 float） | apt.cpp:62 | 编译期三元 | 无需（常量语义） | 编译期常量 |
| INFINITY / 0.0f | apt.cpp:62 | 标准库宏/字面量 | 无需 | 编译期常量 |

## 函数清单

> 完整函数列表，供通用检视子 agent 快速定位目标代码。

| 函数 | 签名 | 行范围 | 角色 |
|------|------|--------|------|
| lp_norm_reduce | `template <REDUCE_TPL_PARAM, uint32_t TemplateNum> __global__ __aicore__ void lp_norm_reduce(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)` | apt.cpp:54-103 | Kernel 入口（7 分支 dispatch） |
| GetPromoteType<half/bfloat16_t/float> | `template<> struct GetPromoteType`（特化） | apt.cpp:34-51 | 辅助（inf 场景精度选择） |
| LpNormReduceP0Dag | `template <typename T, typename PromoteT, typename OutT> struct` | dag.h:54-74 | 计算核心（DAG 声明，非函数） |
| LpNormReduceP1Dag | 同上 | dag.h:78-93 | 计算核心（DAG） |
| LpNormReduceP2Dag | 同上 | dag.h:97-112 | 计算核心（DAG，默认主路径） |
| LpNormReduceP3Dag | 同上 | dag.h:116-133 | 计算核心（DAG） |
| LpNormReducePInfDag | `template <typename T, typename PromoteT = T, typename OutT = T> struct` | dag.h:137-152 | 计算核心（DAG） |
| LpNormReducePNInfDag | 同上 | dag.h:156-171 | 计算核心（DAG） |
| LpNormReducePOtherDag | `template <typename T, typename PromoteT, typename OutT> struct` | dag.h:176-192 | 计算核心（DAG） |
| LpNormReduce::LpNormReduce | `explicit LpNormReduce(const char* name) : OpDef(name)` | def.cpp:29-54 | 注册（算子定义构造） |
| InferShape4LpNormReduce | `static ge::graphStatus (gert::InferShapeContext*)` | infershape.cpp:34-78 | 回调（shape 推导） |
| LpNormReduceTiling::SetTilingData | `ge::graphStatus ()` | tiling_arch35.cpp:67-85 | 回调收尾（写 p + SetTilingKey） |
| LpNormReduceTiling::HandleP2 | `ge::graphStatus (const ReduceOpCompileInfo*, ReduceOpInputParam&, ReduceOpTilingData&)` | tiling_arch35.cpp:89-107 | 初始化（P2 tiling） |
| LpNormReduceTiling::HandleP0 | 同上 | tiling_arch35.cpp:111-129 | 初始化（P0 tiling） |
| LpNormReduceTiling::HandleP1 | 同上 | tiling_arch35.cpp:133-147 | 初始化（P1 tiling） |
| LpNormReduceTiling::HandleP3 | 同上 | tiling_arch35.cpp:152-169 | 初始化（P3 tiling，Power tmpBuffer 预留） |
| LpNormReduceTiling::HandlePInf | 同上 | tiling_arch35.cpp:175-194 | 初始化（P_INF tiling，三路 dtype） |
| LpNormReduceTiling::HandlePNinf | 同上 | tiling_arch35.cpp:202-221 | 初始化（P_NINF tiling，三路 dtype） |
| LpNormReduceTiling::HandlePOther | 同上 | tiling_arch35.cpp:227-245 | 初始化（P_OTHER tiling，Power tmpBuffer 预留） |
| LpNormReduceTiling::TilingReduce | `ge::graphStatus (const ReduceOpCompileInfo*)` | tiling_arch35.cpp:247-283 | 计算核心（p 分派） |
| LpNormReduceTiling::GetAndCheckDtypes | `ge::graphStatus ()` | tiling_arch35.cpp:285-305 | 校验（dtype） |
| getAxesVector | `static std::string (const gert::TypedContinuousVector<int64_t>*)` | tiling_arch35.cpp:307-322 | 辅助（日志格式化） |
| LpNormReduceTiling::GetAndCheckReduceAxis | `ge::graphStatus ()` | tiling_arch35.cpp:324-371 | 校验（axes 归一去重） |
| LpNormReduceTiling::GetAndCheckAttrs | `ge::graphStatus ()` | tiling_arch35.cpp:373-386 | 校验（p 读取） |
| LpNormReduceTiling::CheckEmptyInputWithInf | `ge::graphStatus ()` | tiling_arch35.cpp:388-417 | 校验（空输入×±inf） |
| LpNormReduceTiling::RunTiling | `ge::graphStatus (const ReduceOpCompileInfo*)` | tiling_arch35.cpp:419-443 | 入口（tiling 主流程编排） |
| Tiling4LpNormReduceFunc | `ge::graphStatus (gert::TilingContext*)` | tiling_arch35.cpp:445-455 | 入口（tiling 注册回调） |
| TilingPrepare4LpNormReduce | `ge::graphStatus (gert::TilingParseContext*)` | tiling_arch35.cpp:457-502 | 回调（编译期平台信息提取） |

## 调用关系图

| 函数 | 调用者 | 调用者计数 | 无外部调用者? | 重复调用链? |
|------|--------|-----------|--------------|------------|
| lp_norm_reduce | 框架 binary 分派（ASCENDC_TPL_SEL 声明） | 0（框架级） | 是,白名单:Kernel 入口(__global__ __aicore__) | |
| InferShape4LpNormReduce | IMPL_OP_INFERSHAPE 宏注册 | 0（框架级） | 是,白名单:宏注册(IMPL_OP_INFERSHAPE) | |
| Tiling4LpNormReduceFunc | IMPL_OP_OPTILING 宏注册 | 0（框架级） | 是,白名单:宏注册(IMPL_OP_OPTILING) | |
| TilingPrepare4LpNormReduce | IMPL_OP_OPTILING.TilingParse 注册 | 0（框架级） | 是,白名单:宏注册(IMPL_OP_OPTILING) | |
| LpNormReduceTiling::RunTiling | Tiling4LpNormReduceFunc（cpp:454） | 1 | 否 | |
| SetTilingData | RunTiling（cpp:442） | 1 | 否 | |
| TilingReduce | RunTiling（cpp:439） | 1 | 否 | |
| GetAndCheckDtypes | RunTiling（cpp:427） | 1 | 否 | |
| GetAndCheckReduceAxis | RunTiling（cpp:430） | 1 | 否 | |
| GetAndCheckAttrs | RunTiling（cpp:433） | 1 | 否 | |
| CheckEmptyInputWithInf | RunTiling（cpp:436） | 1 | 否 | |
| HandleP0 | TilingReduce（cpp:266） | 1 | 否 | |
| HandleP1 | TilingReduce（cpp:268） | 1 | 否 | |
| HandleP2 | TilingReduce（cpp:270） | 1 | 否 | |
| HandleP3 | TilingReduce（cpp:272） | 1 | 否 | |
| HandlePInf | TilingReduce（cpp:262） | 1 | 否 | |
| HandlePNinf | TilingReduce（cpp:264） | 1 | 否 | |
| HandlePOther | TilingReduce（cpp:274） | 1 | 否 | |
| getAxesVector | GetAndCheckReduceAxis（cpp:355） | 1 | 否 | |
| LpNormReduce ctor | OP_ADD 宏（def.cpp:57） | 0（框架级） | 是,白名单:宏注册(OP_ADD) | |

> Handle* 七兄弟为 p 分派互斥分支，各被调一次，无重复调用链。7 个 DAG 结构体均为类型定义（非函数），经 Tiling4ReduceOp（Host）与 ReduceSch（Kernel）双侧模板实例化。

## API 调用索引

> 所有 AscendC / atvoss 框架 API 调用及其位置，供通用检视子 agent 直接定位到行。

| API | 行号 | 上下文 |
|-----|------|--------|
| REGISTER_TILING_DEFAULT | apt.cpp:56 | 注册默认 TilingData 类型 optiling::LpNormReduceTilingData |
| GET_TILING_DATA_WITH_STRUCT | apt.cpp:57 | 从 tiling GM 解析 LpNormReduceTilingData |
| ReduceSch<>::Init | apt.cpp:66/71/76/81/87/88/94/101 | 初始化（传 pipe/x/y/workspace） |
| ReduceSch<>::Process | apt.cpp:67/72/77/82/89/95/102 | 执行 DAG（传 empty 填充值 val） |
| ReduceSch<>::SetVar<float, VAR_INDEX_1> | apt.cpp:100 | P_OTHER 下发 Power 指数 tilingData.p |
| Vec::CopyIn | dag.h:56/80/99/118/139/158/178 | DAG 输入搬运 GM→UB |
| Vec::Cast | dag.h:58/68/82/87/101/106/120/127/141/146/160/165/180/186 | 精度转换（CAST_MODE_NONE 升精度 / CAST_MODE_RINT 回写） |
| Vec::Compare<uint8_t,PromoteT,EQ> | dag.h:60 | P0 非零判断 |
| Vec::Select<uint8_t,PromoteT,TENSOR_SCALAR> | dag.h:63 | P0 计数选择（mask?1:0） |
| Vec::Duplicate | dag.h:62 | P0 生成全 0 tensor |
| Vec::Abs | dag.h:83/121/142/161/181 | P1/P3/P_INF/P_NINF/P_OTHER 绝对值 |
| Vec::Mul | dag.h:102/122/123 | P2 x²、P3 |x|³ |
| Vec::Power | dag.h:182 | P_OTHER |x|^p（高阶 API，需 tmpBuffer） |
| Vec::ReduceSumOp | dag.h:65/84/103/124/183 | P0/P1/P2/P3/P_OTHER 归约求和 |
| Vec::ReduceMaxOp | dag.h:143 | P_INF 归约最大 |
| Vec::ReduceMinOp | dag.h:162 | P_NINF 归约最小 |
| Vec::CopyOut | dag.h:70/89/108/129/148/167/188 | DAG 输出搬运 UB→GM |
| MAKE_CONST | dag.h:59/61 | P0 常量 0/1 |
| GetDeterministicLevel | tiling_arch35.cpp:251 | 读确定性级别（==3 开 batchInvariant） |
| GetInputParam（重载带 ReduceTilingKey&） | tiling_arch35.cpp:253 | 框架读输入参数+pattern 决策 |
| Tiling4ReduceOp<Dag> | tiling_arch35.cpp:98/102/120/124/138/142/160/164/181/185/189/208/212/216/236/240 | 框架按 DAG 拓扑做 UB/多核切分（14 处） |
| GetPowerTmpBufferFactorSize | tiling_arch35.cpp:157/231 | P3/P_OTHER Power tmpBuffer 预留 |
| EnsureNotScalar | tiling_arch35.cpp:328/401 | 0 维输入按 storage shape {1} 处理 |
| GetCoreNumAiv | tiling_arch35.cpp:465 | AIV 核数提取 |
| GetCoreMemSize(UB) | tiling_arch35.cpp:472 | UB 大小提取 |
| GetCacheLineSize | tiling_arch35.cpp:479 | cache line 大小 |
| GetUbBlockSize | tiling_arch35.cpp:485 | UB block 大小 |
| GetVRegSize | tiling_arch35.cpp:491 | VReg 大小 |
| GEN_REDUCE_TILING_KEY | tiling_arch35.cpp:76 | 组合 TilingKey（pattern+TemplateNum） |
| SetTilingKey | tiling_arch35.cpp:83 | 写回 TilingContext |
| GetTilingData<LpNormReduceTilingData> | tiling_arch35.cpp:425 | 取 tiling data 指针 |
| OP_CHECK_IF / OP_CHECK_NULL_WITH_CONTEXT | tiling_arch35.cpp 全文（:74/253/276/288/292/295/300/327/333/411/427-440/450/460/463/466/473/480/486/492 等） | 防御性校验 |

## 常量清单

> 编译期常量及其值，供通用检视子 agent 校验类型安全和溢出。

| 常量 | 值 | 位置(行) | 用途 |
|------|-----|---------|------|
| TEMPLATE_P0..TEMPLATE_P_OTHER | 0/1/2/3/4/5/6 | dag.h:35-41 | p 分支编号（TemplateNum 轴值域） |
| CAST_MODE_NONE | 0 | dag.h:43 | 升精度 Cast 模式 |
| CAST_MODE_RINT | 1 | dag.h:44 | 回写 Cast 模式（round-to-nearest-even） |
| COMPARE_MODE_EQ | 2 | dag.h:45 | P0 相等比较 |
| SEL_MODE_TENSOR_SCALAR | 1 | dag.h:46 | Select 模式（tensor-scalar） |
| VAR_INDEX_1 | 1 | dag.h:48 | Power 指数变量槽位 |
| LP_NORM_REDUCE_BIT_WIDTH | 4 | tiling_key.h:26 | TemplateNum 位宽（4bit，值域 0..6） |
| ATTR_INDEX_P / ATTR_INDEX_AXIS | 0 / 1 | tiling_arch35.cpp:55-56 | 属性索引 |
| P_POS_INF | 2147483647LL（INT_MAX） | tiling_arch35.cpp:59 | +inf 映射哨兵 |
| P_NEG_INF | -2147483648LL（INT_MIN） | tiling_arch35.cpp:60 | -inf 映射哨兵 |
| P_DEFAULT | 2 | tiling_arch35.cpp:61 | p 属性默认值 |
| EMPTY_SHAPE_DIM_NUM_ONE | 1 | tiling_arch35.cpp:63 | 0 维输入的等效 rank |
| BATCH_INVARIANT_LEVEL | 3 | tiling_arch35.cpp:65 | 确定性级别阈值 |
| INDEX_AXES / INDEX_KEEPDIM | 1 / 2 | infershape.cpp:31-32 | InferShape 属性索引 |
| p/axes/keepdim/epsilon 默认值 | 2 / {} / false / 1e-12f | def.cpp:42-45 | REG_OP 契约默认值（epsilon/keepdim tiling 不读取） |
| val（empty 填充） | INFINITY 或 0.0f | apt.cpp:62 | 空归约集单位元 |

## 跨文件防御摘要

> 以下发现来自 Step 4 的跨文件追踪，供后续通用检视子 agent 直接利用，避免重复 grep。

| 关联文件 | 关键发现 | 位置(文件:行) | 影响范围 |
|---------|---------|-------------|---------|
| atvoss/reduce/reduce_tiling_data.h（框架，CANN 9.2.0 安装树） | `ReduceOpTilingData` 定义：factorACntPerCore/factorATotalCnt/ubFactorA/factorRCntPerCore/factorRTotalCnt/ubFactorR/groupR/outSize/basicBlock/resultBlock/coreNum/realCoreNum/useNddma/meanVar/shape[MAX_DIM]/stride[MAX_DIM]/dstStride/sliceNum/sliceShape/sliceStride | reduce_tiling_data.h:22-43 | kernel 侧 `(ReduceOpTilingData*)&tilingData.reduceTiling` 的内存布局契约（apt.cpp:65 等） |
| atvoss/reduce/reduce_tiling.h（框架） | `ReduceOpCompileInfo`{vectorCoreNum,ubSize,cacheLineSize,ubBlockSize,vRegSize}（:55-61）；`ReduceOpInputParam`{reservedSize,reservedNode,isTailAOne,inputDtype,promoteDtpye,axes,shape,dimStrides}（:76-85）；`ReduceTilingKey`{patternID,loopARCount,loopInnerARCount,isContiguous,batchInvariant}（:87-93） | reduce_tiling.h:55-93 | tiling cpp 中 key_/opInput/compileInfo 的结构契约 |
| op_host/lp_norm_reduce_def.cpp | AddConfig 仅 "ascend950"（:53，平台隔离红线）；ExtendCfgInfo("opFile.value","lp_norm_reduce_apt")（:52）绑定 kernel 源名；输出 dtype 集合与输入相同（:31-40） | def.cpp:31-53 | kernel 文件命名、binary dtype 注入（DTYPE_X/DTYPE_Y）、平台域 |
| op_host/lp_norm_reduce_infershape.cpp | axes 空全轴归约、负轴归一、keepdim 语义、重复轴不去重（:50-69）；0 维输入 axes 空输出 0 维标量（:22 注释） | infershape.cpp:50-75 | y 的 shape 契约（与 tiling 层 outSize 对齐由框架承接） |
| op_kernel/arch35/lp_norm_reduce_tiling_struct.h | TilingData 仅 2 字段：reduceTiling + float p（:27-30）；相对 V2 删 recp/epsilon | tiling_struct.h:27-30 | Host↔Kernel 的 tiling buffer 契约（两侧共用此定义） |
| op_kernel/arch35/lp_norm_reduce_tiling_key.h | TemplateNum 4bit 值域 0..6 与 12 组 pattern SEL 组合（:31-65）；dtype 不进 key | tiling_key.h:31-65 | TilingKey 生成（GEN_REDUCE_TILING_KEY）与 binary 选择 |
| op_kernel/arch35/lp_norm_reduce_dag.h | 7 DAG 均无 Sqrt/Power(recp)/Maxs(epsilon) 尾节点（与 V2 差异，:16-19 注释）；MemCfg=LEVEL_2 | dag.h 全文 | 计算语义边界（开根/夹紧归 LpNormUpdate） |
| op_host/arch35/lp_norm_reduce_tiling_arch35.h | 成员默认值：xDtype_=DT_FLOAT/p_=2/axesEmpty_=true/templateNum_=0（:72-79）；tilingContext_ 构造初始化（:45） | tiling_arch35.h:43-80 | 未初始化使用风险排查基线 |

## TilingData 值域溯源

> 每个 Kernel 侧使用的 TilingData 字段，追溯其在 Host 侧 Tiling 代码中的计算公式和输入来源。

| TilingData 字段 | Host 侧计算(文件:行) | 公式 | 输入参数 | 约束 |
|---------------|---------------------|------|---------|------|
| p | tiling_arch35.cpp:71 | `tilingData_->p = static_cast<float>(p_)`，p_ ← attrs->GetInt(0)（:380-381，缺省 P_DEFAULT=2） | Int 属性 p（int64，±inf 经 INT_MAX/INT_MIN 映射） | 仅 P_OTHER 分支消费（apt.cpp:100）；int64→float 隐式截断（|p|>2^24 时精度损失，属 P_OTHER 域） |
| reduceTiling.*（16+ 字段） | tiling_arch35.cpp:98 等（Tiling4ReduceOp 框架内部填充） | 框架黑盒（按 DAG 拓扑 + shape/stride + compileInfo 的 ubSize/coreNum 等计算切分） | x shape/dtype、axes（opInput.axes=reduceAxis_）、ReduceOpCompileInfo | 框架保证（atvoss reduce 框架，非本算子代码） |
| （TilingKey） | tiling_arch35.cpp:76/83 | `GEN_REDUCE_TILING_KEY(tilingKey, key_.reduceTiling, key_.templateNum)` → SetTilingKey | key_.reduceTiling（框架 GetInputParam+batchInvariant）、key_.templateNum（Handle* 设定） | TemplateNum ∈ [0,6]（tiling_key.h:32 编译期约束） |

## 芯片架构参数

> 约束 TilingData 值和 Kernel 行为的硬件参数。来自 Tiling 代码中的 platformInfo_ 或芯片规格。

| 参数 | 值 | 来源 | 影响范围 |
|------|-----|------|---------|
| 目标 SoC | Ascend 950（arch35/DAV_3510） | def.cpp:53 AddConfig("ascend950")（唯一配置，无 A2/A3） | 平台隔离红线 |
| aivNum（vectorCoreNum） | 运行时 `GetCoreNumAiv()`（tiling_arch35.cpp:465，校验非 0） | TilingPrepare4LpNormReduce | ReduceOpTilingData.coreNum/realCoreNum 多核切分 |
| ubSize | 运行时 `GetCoreMemSize(UB)`（:472，校验 > CACHE_BUF_SIZE） | 同上 | ubFactorA/ubFactorR UB 切分上限 |
| cacheLineSize | 运行时 `Ops::Base::GetCacheLineSize`（:479，校验非 0） | 同上 | 框架 cacheline 切分（ReduceTilingUnit） |
| ubBlockSize | 运行时 `Ops::Base::GetUbBlockSize`（:485，校验非 0） | 同上 | 对齐粒度 |
| vRegSize | 运行时 `Ops::Base::GetVRegSize`（:491，校验非 0） | 同上 | 框架 VReg 规划 |
| MAX_DIM | 框架常量（ReduceOpTmpl::MAX_DIM，reduce_tiling_data.h:37-42 数组维度） | atvoss 框架 | shape/stride/slice* 数组长度上限 |

> 注：全部硬件参数为运行时平台 API 提取（TilingParse 阶段落入 compileInfo），代码内无硬编码核数/UB 数值；SoC 代际为 ascend950（arch35），未使用 npu-arch skill 二次确认的必要——代码中无静态硬件数值需要比对。

## 代码关联

**上游文件**:
| 文件路径 | 关联方式 | 依据 |
|----------|----------|------|
| atvoss/reduce/reduce_sch.h、reduce_tiling.h、reduce_tiling_data.h、reduce_tiling_key_decl*.h、reduce_operator.h、util/{elems,dag,vec,placeholder}.h | include（框架） | apt.cpp:25；tiling_key.h:28-29；tiling_struct.h:24；tiling_arch35.h:31-32；dag.h:25-29 |
| register/op_def_registry.h、op_impl_registry.h、tilingdata_base.h | include（框架） | def.cpp:23；infershape.cpp:27；tiling_arch35.h:30 |
| tiling/tiling_api.h、platform/platform_info.h、util/platform_util.h、op_host/tiling_util.h、op_host/tiling_base.h | include（框架） | tiling_arch35.cpp:42-48 |
| op_kernel/arch35/{lp_norm_reduce_dag.h, lp_norm_reduce_tiling_key.h} | include | tiling_arch35.cpp:49-50 |

**下游文件**:
| 文件路径/API | 关联方式 | 依据 |
|----------|----------|------|
| ReduceSch / Tiling4ReduceOp / GetInputParam / GEN_REDUCE_TILING_KEY（atvoss） | API 依赖 | apt.cpp:64-102；tiling_arch35.cpp:76/98-241/253 |
| Vec::* 计算原语（atvoss） | API 依赖（DAG Bind 声明） | dag.h 全文 |
| LpNormUpdate（后续算子，不在 file_input） | 业务衔接（开根+epsilon 夹紧由其承接） | dag.h:17-19 注释 |

## 高性能设计（仅 Kernel 侧）

**流水线模式**: DAG Declarative（atvoss ReduceSch，模式 7）——纯 Vector 归约框架，算子层无手工流水线编排

**流水线设计**:
| 机制 | 状态 | 设计意图 |
|------|------|----------|
| EnQue/DeQue同步 | 无（框架内部管理，算子代码不可见） | DAGSch 封装 MTE↔Vector 交接 |
| Buffer 管理模式 | 框架管理（MemOptCfg<LEVEL_2>）；P3/P_OTHER 显式预留 Power tmpBuffer | L2 访存优化 + 高阶 API tmpBuffer 保障 |

**切分策略**（框架参数化，算子侧无可调常量）:
| 维度 | 切分方式 | 每核处理量 | 切分粒度 |
|------|----------|-----------|---------|
| 多核切分 | A 轴（非归约轴）分核 + R 轴分块，框架按 factorACntPerCore/factorRCntPerCore 分配 | 运行时由 Tiling4ReduceOp 按 vectorCoreNum 计算 | ReduceOpTilingData（框架黑盒） |
| UB切分 | ubFactorA/ubFactorR 单块元素数 | 运行时由 ubSize/cacheline 计算 | 框架黑盒 |

**Buffer 规划**:
| Buffer | 类型 | 大小(B) | 用途 |
|--------|------|------|------|
| Power tmpBuffer（仅 P3/P_OTHER） | 框架 UB 预留 | GetPowerTmpBufferFactorSize(true,false,false,sizeof(float)) 返回的 reservedSize | Vec::Power 高阶 API 中间空间 |
| 其余 UB buffer | 框架 DAGSch 按 DAG 节点字节数（ReduceOpDagParam.maxInputBytes/minInputBytes）规划 | 运行时计算 | CopyIn/Cast/计算/CopyOut 链 |

> 说明：本算子为 atvoss 声明式框架形态，传统 Kernel 侧量化指标（BUFFER_NUM、loopCount、显式 TQue 大小）均在框架内部，算子代码不可见——概要以框架结构体字段名（reduce_tiling.h/data.h）标注对应概念，具体数值为运行时决定，无法从源码静态提取（已标注原因）。

## 跨文件关系（多文件时填充）

> 追踪 file_input 中各文件之间的依赖关系，供通用检视子 agent 理解跨文件上下文。

| 关系类型 | 源文件 | 目标文件 | 内容 | 位置 |
|---------|--------|---------|------|------|
| 命名绑定 | op_host/lp_norm_reduce_def.cpp | op_kernel/lp_norm_reduce_apt.cpp | ExtendCfgInfo("opFile.value","lp_norm_reduce_apt") → 构建系统按名定位 kernel 源并注入 DTYPE_X/DTYPE_Y | def.cpp:52 → apt.cpp:12-23 注释 |
| include | op_host/arch35/lp_norm_reduce_tiling_arch35.h | op_kernel/arch35/lp_norm_reduce_tiling_struct.h | LpNormReduceTilingData 结构共享（相对路径 ../../） | tiling_arch35.h:33 → tiling_struct.h:27-30 |
| include | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp | op_kernel/arch35/lp_norm_reduce_dag.h、lp_norm_reduce_tiling_key.h | tiling 侧实例化 DAG 做 UB/多核规划 | tiling_arch35.cpp:49-50 → dag.h/tiling_key.h |
| include | op_kernel/lp_norm_reduce_apt.cpp | arch35/ 三个 .h | kernel 侧 DAG/Key/Struct | apt.cpp:26-28 |
| 数据流 | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp | op_kernel/lp_norm_reduce_apt.cpp | tilingData_->p（:71）+ reduceTiling（Tiling4ReduceOp）+ TilingKey（:76/83）→ kernel GET_TILING_DATA_WITH_STRUCT（apt.cpp:57）+ SetVar 消费（apt.cpp:100） | cpp:67-85 → apt.cpp:56-57 |
| 数据流 | op_host/lp_norm_reduce_infershape.cpp | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp | y shape 契约（keepdim/axes 语义）→ tiling 层 outSize/storage shape 对齐（框架承接） | infershape.cpp:34-78 → tiling cpp:328 |
| 共享常量 | op_kernel/arch35/lp_norm_reduce_dag.h | apt.cpp、tiling_arch35.cpp | TEMPLATE_P0..P_OTHER（0..6）双侧一致 | dag.h:35-41 → apt.cpp:63-97、tiling cpp:92/114/136/158/178/205/232 |
| 共享常量 | op_kernel/arch35/lp_norm_reduce_dag.h | apt.cpp | VAR_INDEX_1（Power 变量槽位） | dag.h:48 → apt.cpp:100 |
| 实例化矩阵 | op_host/arch35/lp_norm_reduce_tiling_arch35.cpp | op_kernel/arch35/lp_norm_reduce_dag.h | Handle* 以 dtype 三元组实例化 7 DAG（求和类<half,float,half>/<float,float,float>；P_INF/P_NINF FP16<half,half,half>）——Host 侧 sizeof 等价实例化，kernel 侧由 DTYPE_X/DTYPE_Y 宏实例化 | tiling cpp:93-243 → dag.h:54-192 |
| 注册链 | op_host/lp_norm_reduce_def.cpp | op_host/lp_norm_reduce_infershape.cpp、op_host/arch35/lp_norm_reduce_tiling_arch35.cpp | OP_ADD(LpNormReduce) 统一算子名 → IMPL_OP_INFERSHAPE/IMPL_OP_OPTILING 同名绑定 | def.cpp:57；infershape.cpp:80；tiling cpp:504-506 |
