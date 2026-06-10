# 开发记录: LayerNormV3

## 元信息
- 算子名称: LayerNormV3
- 开发模式: 增量开发
- 目标芯片: 910D (A5)
- 编程模型: A5 Regbase
- 创建时间: 2026-06-08
- 当前 Stage: 2
- 版本号 V(t): 0.20
- 错误累积 E(t): 0

## 进度表
| Stage | 状态 | 完成时间 | 备注 |
|-------|------|---------|------|
| 1 环境确认 | COMPLETED | 2026-06-08 | 环境就绪，交叉编译(开发机910B3→目标910D) |
| 2 需求分析 | COMPLETED | 2026-06-09 | 设计文档分析完成，6个不明确项待澄清 |
| 3 需求澄清 | pending | - | - |
| 4.0 编码前置 | pending | - | 编程模型: A5 Regbase |
| 4.A 数据结构层（TilingData） | pending | - | - |
| 4.B Host Tiling + OpDef | pending | - | - |
| 4.C Kernel/VF 实现 | pending | - | C-A5 |
| 4.D Kernel 入口（A5） | pending | - | A5 Regbase |
| 4.E 构建配置（CMakeLists） | pending | - | - |
| 4.F 编码后自检 | pending | - | - |
| 5 编译出包 | pending | - | - |

## Stage 1: 环境确认

### 环境信息
- CANN 路径: /home/l00940213/Ascend/cann-9.0.0
- ASCEND_TOOLKIT_HOME: /home/l00940213/Ascend/cann-9.0.0
- ASCEND_OPP_PATH: /home/l00940213/Ascend/cann-9.0.0/opp
- 编译器: ccec (clang 15.0.5, aarch64-unknown-linux-gnu)
- 驱动: /usr/local/Ascend/driver/lib64/driver (LD_LIBRARY_PATH 已配置)
- 开发机芯片: 910B3 (npu-smi 确认，交叉编译到 910D)
- 目标芯片: 910D (A5)
- 编程模型: A5 Regbase

### 硬件参数 (910D / 910_95xx 系列)
- 架构: AIC-C-310, NpuArch=3510
- UB 大小: 253952 Bytes (248KB)
- UB Bank: 16 banks, 8 groups, bank_size=4096
- 对齐要求: 32 Bytes
- Vector 宽度: 128 Bytes (fp16 x 64, fp32 x 32)
- Cube 尺寸: 16x16x16
- 核类型: CubeCore + VectorCore (split 模式, vector_core_cnt = 2 x cube_core_cnt)
- L0A/L0B: 64KB, L0C: 256KB, L1: 512KB

### 算子代码路径
- 根目录: /home/hhh/LN_request/ops-nn/norm/layer_norm_v3
- op_host: layer_norm_v3_def.cpp, layer_norm_v3_infershape.cpp, arch35/, config/
- op_kernel: layer_norm_v3_apt.cpp, layer_norm_v3_apt.h, arch35/
- op_host/arch35 (Tiling): layer_norm_v3_tiling.h, layer_norm_v3_tiling_base.cpp, layer_norm_v3_welford_tiling.cpp 等
- op_kernel/arch35 (Kernel): layer_norm_v3_welford.h, layer_norm_v3_two_pass.h 等

### 需求文档
- 路径: /home/hhh/ops-nn/norm/layer_norm_v3/docs/layer_norm_v3_welford_multi_reduce_design.md
- 内容: 新增 WelfordMultiReduce 模板，支持 begin_norm_axis < begin_params_axis 场景
- 核心设计: R1(外层reduce) x R2(内层reduce) 两层切分，cutR1OrR0 策略

### 参考代码
- Tiling: /home/hhh/LN_request/ops-nn/norm/layer_norm_v3/op_host/arch35/layer_norm_v3_welford_tiling.cpp
- Kernel: /home/hhh/LN_request/ops-nn/norm/layer_norm_v3/op_kernel/arch35/layer_norm_v3_welford.h

## Stage 2: 需求分析

### 不明确项清单

| 编号 | 维度 | 问题描述 | 状态 | 代码验证结果 |
|------|------|---------|------|-------------|
| AMB-1 | TilingKey 冲突 | 设计文档定义 `WELFORD_MULTI_REDUCE = 7`，TilingKey = 7*100+dtypeKey = 700/710/711/720/722。但现有 `NormNotEqualParams` 模板已占用 700 系列（`layer_norm_v3_tiling.h:165-175` 已注册 `LayerNormV3_700` ~ `LayerNormV3_722` 到 `LayerNormV3TilingDataRegBaseNormNotEqualParams`）。新模板必须使用独立 TilingKey（建议 800 系列），否则 TilingData 路由会混乱。 | 待澄清 | 确认冲突真实存在：REGISTER_TILING_DATA_CLASS(LayerNormV3_700, ...) 已被占用 |
| AMB-2 | 优先级竞争 | 新模板优先级 3500 < NormNotEqualParams 5000。NormNotEqualParams 的 IsCapable 有 rowAlign 上限（`rowAlign > 2*vlFp32^2*2` 返回 false）+ colSize/rowAlign 阈值限制。当 reduce 轴很长时 NormNotEqualParams 会自动返回 false，新模板自动接管。但中间地带（row 适中、`outerReduce>1`）两者都 capable 时会选 NormNotEqualParams。需确认：是否需要在 NormNotEqualParams.IsCapable() 中排除 `outerReduce>1` 场景？ | 待澄清 | NormNotEqualParams 已处理 r1!=1 场景（rAxisCount=1），与新模板功能重叠 |
| AMB-3 | commonParams 扩展 | 设计文档要求新增 `outerReduce` 和 `paramSize`。代码验证：现有 `normToParamsSize`（line 277-294）在 `beginNormAxis < beginParamsAxis` 时等于 R1（外层 reduce 长度），可直接复用为 `outerReduce`。`paramSize` 可计算为 `rowSize / normToParamsSize`。建议：不新增字段，直接复用 `normToParamsSize` 作为 outerReduce，新增 `paramSize = rowSize / normToParamsSize`。 | 待澄清（建议方案已有） | normToParamsSize 语义与 outerReduce 完全一致 |
| AMB-4 | 边界条件 | cutR2 模式下 Welford 的 `tileLength`：设计文档 6.4 节 "tileLength 的计算与现有 Welford 模板一致"，但 6.2 节 perTileCost_cutR2 公式包含 `FP32`（welfordTemp 每元素开销）。分析结论：Welford 阶段的 tileLength 独立于 cutR1/cutR2 决策，两者共享同一 UB 空间但时序分离（先 Welford 后 Normalize）。IsValidTileLength 应基于 Normalize 阶段的 UB 布局计算 max tile（因为 Normalize 阶段 buffer 占用更大）。 | 待澄清 | 现有 Welford 模板 IsValidTileLength 同时计算所有 buffer，Welford+Normalize 共用 UB |
| AMB-5 | 默认值 | `outerReduce=1` 时 IsCapable 直接返回 false（`commonParams.outerReduce > 1` 条件不满足），退化到现有 Welford 模板。`paramSize=0` 不应出现，因为 rowSize/normToParamsSize 在 normToParamsSize=1 时等于 rowSize，此时 IsCapable 已返回 false。 | 已闭环 | IsCapable 条件完备，无需额外默认值处理 |
| AMB-6 | Kernel 侧 TBuf 传参 | cutR1 场景下 gamma 从 TBuf 获取。现有 Welford kernel 使用 `TBuf<TPosition::VECCALC>` 的 `Get<float>()` 返回 LocalTensor，Normalize API 的 gamma 参数类型为 `LocalTensor<U>`，可直接传入 TBuf.Get() 的结果（无位置类型约束）。但需注意：TBuf 不参与流水同步，Normalize 内部如果修改 gamma tensor 会产生数据竞争风险。建议只读使用确保安全。 | 待验证 | 参考现有 welfordTempBuffer/apiTempBuffer 用法，TBuf.Get() 可直接传 API |

### 2.1 需求概述

**背景**: 当前 LayerNormV3 的 Welford 模板仅支持 `begin_norm_axis == begin_params_axis`。当 `begin_norm_axis < begin_params_axis` 时（如 X[A, R1, R2], gamma[R2]），`tiling_base.cpp` 中 `normToParamsSize > 1` 的场景会被现有 `NormNotEqualParams` 模板处理（TwoPass 算法）。对于 reduce 轴非常长的情况，TwoPass 需要 powerOfTwo 对齐，内存效率低，而 Welford 是更优选择。

**目标**: 新增 WelfordMultiReduce 模板，在 `begin_norm_axis < begin_params_axis` 且 reduce 轴较长时（Welford 适用场景），使用 Welford+Normalize 两阶段算法替代 TwoPass。

**数学公式**:
```
对于输入 X[A, R1, R2]，reduce 总长 N = R1 * R2:
  mean[a] = (1/N) * sum_{r1,r2} X[a, r1, r2]
  var[a]  = (1/N) * sum_{r1,r2} (X[a, r1, r2] - mean[a])^2
  rstd[a] = 1 / sqrt(var[a] + epsilon)
  Y[a, r1, r2] = rstd[a] * (X[a, r1, r2] - mean[a]) * gamma[r2] + beta[r2]
```

### 2.2 代码架构分析

**现有模板注册体系**（从 `layer_norm_v3_tiling.h` + 各 tiling.cpp 验证）:

| 模板类 | TilingKey | 优先级 | 适用场景 | IsCapable 核心条件 |
|--------|-----------|--------|---------|-------------------|
| LayerNormV3RegBaseTwoPassTiling | 300 系列 | 200 | regbase + 通用 reduce | isRegBase (兜底) |
| LayerNormV3WelfordTiling | 400 系列 | 4000 | regbase + 大 reduce + norm==params | isRegBase && normToParamsSize==1 && paramsToNormSize==1 |
| LayerNormV3RegBaseTwoPassPerfTiling | 500 系列 | 3000 | regbase + 小 reduce 高性能 | isRegBase + UB 能放下整行 |
| LayerNormV3RegBaseNoReduceTiling | 600 系列 | 2000 | regbase + 无 reduce | isRegBase + rowSize==1 (推测) |
| LayerNormV3RegBaseNormNotEqualParamsTiling | 700 系列 | 5000 | regbase + norm!=params + 行不太长 | isRegBase && rowAlign<=2*vlFp32^2*2 && CanFitInBuffer(1,true) && 非大行场景 |

**新增模板位置**: WelfordMultiReduce 需在 norm!=params 且 reduce 轴较长时生效。

**关键发现**（代码验证）:
1. `NormNotEqualParams` 的 IsCapable 对 rowAlign 有硬上限 `2*vlFp32*vlFp32*2`（910D vlFp32=32，上限=4096），同时 colSize>=4096 && rowAlign>=8192 时也返回 false。这意味着大 reduce 场景下 NormNotEqualParams 不可用，新模板可自然接管。
2. 现有 Welford 模板 `IsCapable()` 要求 `normToParamsSize==1 && paramsToNormSize==1`（即 norm_axis==params_axis），明确排除了本场景。
3. `tiling_base.cpp` 的 `GetShapeAttrsInfo()` 不再强制要求 norm_axis==params_axis（之前的限制已在 commit 4036a3e2a 中移除），但也未计算独立的 outerReduce/paramSize 字段。
4. `ParamsLayerNomrV3.normToParamsSize` 在 `beginNormAxis < beginParamsAxis` 时已正确计算为 R1 长度，可直接作为 outerReduce 使用。

**关键代码路径**:
- `layer_norm_v3_tiling_base.cpp:GetShapeAttrsInfo()` — 轴融合与 commonParams 计算（line 274-294）
- `layer_norm_v3_welford_tiling.cpp:IsValidTileLength()` — UB 验证公式（line 60-125）
- `layer_norm_v3_welford_tiling.cpp:DoLibApiTiling()` — tileLength 搜索（line 127-138）
- `layer_norm_v3_welford.h:Init()` — Buffer 初始化（line 84-96）
- `layer_norm_v3_welford.h:Process()` — Welford+Normalize 双阶段（line 98-172）
- `layer_norm_v3_welford.h:ProcessNormalize()` — gamma 按 tileLength 加载（line 311-359）

### 2.3 Tiling 策略分析

#### 2.3.1 分核策略
按 A 轴均分：`blockFactor = CeilDiv(A, coreNum)`，与现有 Welford 一致。

#### 2.3.2 cutR1OrR0 两路切分

**核心决策逻辑**: 先假设 cutR2 计算可用空间，再判断 R2 是否放得下。

**Case 0 (cutR2)**: R2 > UB 可用空间
- gamma/beta 按 r2Factor 分段 double buffer 加载
- 每 tile 开销: `2*T*2 + 2*U*2 + FP32` (per element)
- Normalize 循环: R1 * loopR2outer 次

**Case 1 (cutR1)**: R2 <= UB 可用空间
- gamma/beta 预加载到 TBuf，常驻 UB
- 先扣除 gamma+beta 固定开销，剩余给 x/y/welfordTemp
- 每 tile 开销: `2*T*2 + FP32` (per element, 无 gamma)
- Normalize 循环: loopR1outer * (curR1 行)

#### 2.3.3 Welford 迭代
- 对整行 N = R1*R2 做归约，不区分 R1/R2 边界
- `tileLength` 逐步增大（步长 64），直到 UB 放不下
- `welfordUpdateTimes = N / tileLength`
- `welfordUpdateTail = N % welfordUpdateTimes * tileLength`

#### 2.3.4 UB 预算（910D, UB=253952B）

**验证参考**：现有 Welford 模板的 `IsValidTileLength()` 计算方式（line 60-125）：
- xSize = DOUBLE_BUFFER * tileLength * T_SIZE
- ySize = DOUBLE_BUFFER * tileLength * T_SIZE
- meanSize = DOUBLE_BUFFER * 256 * 4
- rstdSize = DOUBLE_BUFFER * 256 * 4
- welfordTempSize = DOUBLE_BUFFER * tileLength * 4 + 256 * 4
- gammaSize = DOUBLE_BUFFER * tileLength * U_SIZE
- betaSize = DOUBLE_BUFFER * tileLength * U_SIZE
- apiTempSize = Normalize + WelfordUpdate + WelfordFinalize 的 minValue 之和

**新模板 UB 布局（两种模式对比）**:

| Buffer | cutR2 模式（R2>UB） | cutR1 模式（R2<=UB） | 说明 |
|--------|-----------|-----------|------|
| xBuffer | 2 * r2Factor * T_SIZE | 2 * tileLength * T_SIZE | TQue double buffer |
| yBuffer | 2 * r2Factor * T_SIZE | 2 * tileLength * T_SIZE | TQue double buffer |
| gammaBuffer | 2 * r2Factor * U_SIZE | paramSize * U_SIZE (TBuf) | cutR2 流水 vs cutR1 常驻 |
| betaBuffer | 2 * r2Factor * U_SIZE | paramSize * U_SIZE (TBuf) | cutR2 流水 vs cutR1 常驻 |
| welfordTemp | 2 * tileLength * 4 + 256*4 | 2 * tileLength * 4 + 256*4 | 与现有 Welford 一致 |
| meanBuffer | 2 * 256 * 4 | 2 * 256 * 4 | 聚合输出 |
| rstdBuffer | 2 * 256 * 4 | 2 * 256 * 4 | 聚合输出 |
| apiTempBuffer | API 临时空间 | API 临时空间 | GetXxxMaxMinTmpSize |

**关键设计点**：Welford Phase 和 Normalize Phase 时序分离，但共用同一 UB 空间。
- Welford Phase 使用：xBuffer + welfordTemp + meanBuffer + rstdBuffer + apiTemp
- Normalize Phase 使用：xBuffer + yBuffer + gammaBuffer + betaBuffer + meanBuffer + rstdBuffer + apiTemp
- 由于两 Phase 不并行，理论上可复用部分 buffer，但为简化实现（避免重新 InitBuffer），所有 buffer 同时分配。
- `IsValidTileLength()` 按**所有 buffer 同时存在**计算上限（与现有 Welford 模板一致）。

### 2.4 Kernel 设计分析

**两阶段架构**:
1. **Welford Phase**: 完全复用现有 `layer_norm_v3_welford.h` 逻辑（WelfordInitialize → WelfordUpdate × N/tileLength → WelfordFinalize）
2. **Normalize Phase**: 新逻辑 — 按 R1/R2 二维结构访问 X，应用 gamma[r2]/beta[r2]

**Buffer 管理差异**:
- cutR2: gamma/beta 用 TQue（double buffer），每次 R2 循环重新加载
- cutR1: gamma/beta 用 TBuf（单次预加载），全 R1 循环复用

**地址偏移**:
- 核间: X/Y 按 `blockIdx * blockFactor * N` 偏移
- 核内 Welford: `i*N + k*tileLength` (线性扫描)
- 核内 Normalize: `i*N + r1*R2 + r2Offset` (二维结构)
- gamma: 所有核共享，偏移固定为 `r2Offset`（cutR2）或 0（cutR1）

### 2.5 变更点列表

| 编号 | 文件 | 操作 | 变更类型 | 说明 | 影响范围 |
|------|------|------|---------|------|---------|
| C-1 | `op_host/arch35/layer_norm_v3_tiling.h` | 修改 | 数据结构+声明 | (a) 新增 `LayerNormV3TilingDataWelfordMultiReduce` TilingData 定义; (b) 新增 `LNTemplateKey::WELFORD_MULTI_REDUCE = 7`（注意：需确认 TilingKey 不冲突，见 AMB-1）; (c) 新增 `LayerNormV3WelfordMultiReduceTiling` 类声明; (d) REGISTER_TILING_DATA_CLASS 注册（需避开 700 系列）; (e) ParamsLayerNomrV3 新增 outerReduce/paramSize 字段（或通过已有字段计算） | 所有 Tiling 模板编译 |
| C-2 | `op_host/arch35/layer_norm_v3_tiling_base.cpp` | 修改 | 逻辑变更 | GetShapeAttrsInfo() line 274-294 之后新增三轴融合计算：`outerReduce = normToParamsSize`，`paramSize = rowSize / normToParamsSize` | 所有依赖 commonParams 的模板（需验证无副作用） |
| C-3 | `op_host/arch35/layer_norm_v3_welford_multi_reduce_tiling.cpp` | 新增 | Tiling 实现 | 完整 Tiling 模板：IsCapable(`isRegBase && outerReduce>1`)、DoOpTiling（分核+cutR1OrR0）、IsValidTileLength、DoLibApiTiling（tileLength 搜索）、PostTiling、GetTilingKey | 无影响（新文件） |
| C-4 | `op_kernel/arch35/layer_norm_v3_welford_multi_reduce.h` | 新增 | Kernel 实现 | Init（Buffer 初始化，cutR1/cutR2 两种 gamma 管理）、Process（Welford Phase 复用 + Normalize Phase 新逻辑）、ProcessNormalizeR2/ProcessNormalizeR1 两路分支 | 无影响（新文件） |
| C-5 | `op_kernel/arch35/layer_norm_v3_welford_multi_reduce.cpp` | 新增 | Kernel 入口 | extern "C" __global__ 函数，TilingKey switch-case 分发模板实例化 | 需在 CMakeLists 中注册 |
| C-6 | `CMakeLists.txt` | 修改 | 构建配置 | 新增 C-3 的 .cpp 到 HOST_SRCS，C-5 的 .cpp 到 KERNEL_SRCS | 编译链路 |

### 2.6 编码计划

| 阶段 | 文件 | 依赖 | 预估复杂度 | 关键实现要点 |
|------|------|------|-----------|------------|
| 4.A 数据结构 | layer_norm_v3_tiling.h | 无 | 低 | TilingData 定义（19 字段）+ 类声明 + LNTemplateKey 枚举扩展 + REGISTER_TILING_DATA_CLASS（需确认 TilingKey 编码，AMB-1） |
| 4.B-1 base 扩展 | layer_norm_v3_tiling_base.cpp | 4.A | 低 | GetShapeAttrsInfo 末尾追加 outerReduce/paramSize 计算（3 行代码） |
| 4.B-2 Host Tiling | layer_norm_v3_welford_multi_reduce_tiling.cpp | 4.A + 4.B-1 | 高 | IsCapable + DoOpTiling（分核）+ cutR1OrR0 决策 + IsValidTileLength（两路 UB 公式）+ DoLibApiTiling（tileLength 搜索）+ PostTiling + GetTilingKey |
| 4.C Kernel 实现 | layer_norm_v3_welford_multi_reduce.h | 4.A | 高 | Init（两路 buffer 初始化）+ Process（Welford Phase 复用 + Normalize Phase cutR1/cutR2 双分支）+ gamma TBuf vs TQue 管理 + mean/rstd 聚合输出（复用 RefreshCache 模式） |
| 4.D Kernel 入口 | layer_norm_v3_welford_multi_reduce.cpp | 4.C | 低 | extern "C" __global__ + TilingKey dispatch（5 个 dtype 组合 x IsOutRstd） |
| 4.E 构建配置 | CMakeLists.txt | 4.B/4.C/4.D | 低 | 新增 2 个源文件到编译目标 |
| 4.F 编码后自检 | - | 全部 | 中 | UB 公式一致性（Host vs Kernel）、地址偏移验证、对齐检查、cutR1/cutR2 边界正确性 |

### 2.7 参考算子映射

| 新模板功能点 | 参考来源 | 复用程度 | 具体位置 |
|-------------|---------|---------|---------|
| 分核策略 (A 轴均分) | layer_norm_v3_welford_tiling.cpp:DoOpTiling() | 完全复用 | line 40-57 |
| UB 计算 (IsValidTileLength) | layer_norm_v3_welford_tiling.cpp:IsValidTileLength() | 需扩展：cutR2 分支 gamma 按 r2Factor double buffer；cutR1 分支 gamma 用 TBuf 固定开销 | line 60-125 |
| tileLength 搜索 | layer_norm_v3_welford_tiling.cpp:DoLibApiTiling() | 完全复用逻辑 | line 127-138 |
| Welford Phase (Init/Update/Finalize) | layer_norm_v3_welford.h:Process() | 完全复用（WelfordInitialize + ProcessWelfordUpdate + WelfordFinalize 调用序列） | line 116-145 |
| Normalize Phase (CopyIn+计算+CopyOut) | layer_norm_v3_welford.h:ProcessNormalize() | 需重构：gamma 从按 tileLength 加载改为按 R2 段加载（cutR2）或 TBuf 预加载（cutR1） | line 311-359 |
| gamma/beta TBuf 常驻模式 | layer_norm_v3_welford.h:welfordTempBuffer/apiTempBuffer 用法 | 参考 TBuf 的 Get/使用模式 | line 88-96, 107-108 |
| mean/rstd 聚合输出 (AGGREGATION_COUNT=256) | layer_norm_v3_welford.h:ResetCache()/RefreshCache() | 完全复用 | line 175-267 |
| CopyIn/CopyOut helper | layer_norm_v3_welford.h:CopyIn()/CopyOut() | 完全复用（DataCopyPadExtParams 模式） | line 27-46 |
| PostTiling (SetBlockDim + SaveToBuffer) | layer_norm_v3_welford_tiling.cpp:PostTiling() | 完全复用模式 | line 141-151 |
| RegBase Kernel 入口模式 | layer_norm_v3_apt.cpp (推测) | 参考 extern "C" + TilingKey dispatch 模式 | - |

### 2.8 设计决策记录

| 决策点 | 选项 A | 选项 B | 最终决策 | 理由 |
|--------|--------|--------|---------|------|
| TilingKey 编码 | 复用 700 系列（与 NormNotEqualParams 冲突） | 使用独立 800 系列 | **待 AMB-1 澄清** | 设计文档写 700，但代码已占用 |
| commonParams 扩展方式 | 新增 outerReduce/paramSize 字段 | 复用 normToParamsSize + 计算 paramSize | **建议选项 B** | 最小改动，语义等价 |
| Welford+Normalize UB 分配 | 时序分离，复用 buffer | 同时分配所有 buffer | **同时分配** | 与现有 Welford 模板一致，避免 re-InitBuffer 开销 |
| cutR1 时 gamma 管理 | TQue double buffer | TBuf 预加载一次 | **TBuf 预加载** | 设计文档要求，减少 EnQue/DeQue 开销 |

## Stage 3: 需求澄清
<!-- 由 SubAgent ascendc-dev-s3-clarify 填充 -->

## Stage 4: 编码实现
<!-- 由 SubAgent ascendc-dev-s4-coding 填充 -->

## Stage 5: 编译出包
<!-- 由 SubAgent ascendc-dev-s5-compile 填充 -->

## 9.3 迭代记录
STAGE_COMPLETE | Stage 1 完成 | 2026-06-08 | 环境验证通过，开发记录已创建
STAGE_COMPLETE | Stage 2 完成 | 2026-06-09 | 设计文档分析完成，6个变更点+6个不明确项，编码计划已生成
