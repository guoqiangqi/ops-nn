# 代码概要

算子: SoftplusV2Grad | 功能: Broadcast 反向梯度计算（Softplus 激活函数的反向传播） | 侧别: 混合（Tiling + Kernel + Host API）

## 代码脉络

**入口**:
- Host API 层: `aclnnSoftplusBackwardGetWorkspaceSize` → 参数校验 → Contiguous/Cast → `l0op::SoftplusV2Grad` → `ADD_TO_LAUNCHER_LIST_AICORE` → 框架调度
- Tiling 层: `TilingFuncSoftplusV2Grad` → `SoftplusV2GradTiling::RunTiling()` → `GetShapeInfo()` → `DoTilingAndSet<4/8>()`
- Kernel 层: `softplus_v2_grad<RANK>` (global `__aicore__` 函数) → `SoftplusV2GradKernel::Init()` → `SoftplusV2GradKernel::Process()`

**数据流**:
gradOutput(GM) + self(GM) → NDDMA广播搬运→UB → VF融合计算(UB) → Cast(仅fp16/bf16) → DataCopy(UB→GM) → gradInput(GM)

**计算核心**:
- VF 融合链 `SoftplusV2GradVF<float>`: Mul→Neg→Exp→Adds(1)→Div→Compare(GT)→Select（9步全 RegBase 指令，不包含 Cast）
- fp32 路径: P=3 流水线 (UB_GRAD_O, UB_SELF, UB_RESULT)，3 对同步事件
- fp16/bf16 路径: P=4 流水线 (UB_TEMP, UB_SELF_FP32, UB_GRAD_O_FP32, UB_RESULT)，4 对同步事件（含 Cast 扩/缩精度）

**分支覆盖**:
| 分支条件 | 位置(softplus_v2_grad_kernel.h:行) | 触发场景 | 处理逻辑 | 涉及 API |
|---------|-----------------------------------|---------|---------|---------|
| `std::is_same_v<T, float>` | :233 | gradOutput dtype 为 fp32 | 走 ProcessFP32, P=3 流水线，无 Cast | SoftplusV2GradVF<float>, NDDMA DataCopy, DataCopyPad |
| `!std::is_same_v<T, float>` | :237 | gradOutput dtype 为 fp16/bf16 | 走 ProcessFP16BF16, P=4 流水线，含 Cast 扩/缩精度 | SoftplusV2GradVF<float>, Cast(CAST_NONE), Cast(CAST_RINT), DataCopyPad |
| `RANK <= 5` (CopyInBrc) | :390 | 低维（rank≤5） | NDDMA 单次搬运 | DataCopy<T, ND> |
| `RANK > 5` (CopyInBrc) | :393 | 高维（rank>5） | 外层 Flat loop + NDDMA 多次子搬运 | DataCopy<T, ND> 循环调用 |
| `beta*self > threshold` (VF) | :136 | 数值稳定性保护 | Select 选 gradOutput（梯度=1），避免 exp 大值溢出 | Compare(GT), Select |
| `beta*self <= threshold` (VF) | :139 | 正常计算区域 | Select 选 Div 结果（梯度=sigmoid） | Div, Select |

**关键变量流转**:
| 变量 | 来源 | 用途 | 流转路径 |
|------|------|------|---------|
| `td_->beta` | Host GetAttrs(0) → TilingData | softplus 陡峭度参数 | GetAttrs → TilingData.beta → Kernel Init → VF融合 |
| `td_->threshold` | Host GetAttrs(1) → TilingData | 数值稳定性阈值 | GetAttrs → TilingData.threshold → Kernel Init → VF融合 |
| `td_->split` | FindSplitAxis 计算 | UB 切分坐标 | UB容量→split→TilingData→Kernel GetUBSplitRange |
| `td_->multicore` | MultiCoreSplit 计算 | 多核任务分配 | 总tile数+核数→multicore→TilingData→Kernel GetCoreRange |
| `td_->input_strides` | PrecomputeInputStrides 计算 | NDDMA 搬运步长 | 归一化shape→strides→TilingData→Kernel NDDMA params |
| `td_->output_strides` | PrecomputeOutputStrides 计算 | CopyOut 地址计算 | 归一化shape→strides→TilingData→Kernel CalcOutputOffset |
| `td_->per_buf_bytes` | DoTilingAndSet 计算 | TBuf 初始化大小 | UB/P→32B对齐→TilingData→Kernel pipe_.InitBuffer |
| `compileInfo->coreNum` | GetCoreNumAiv() | 可用 AIV 核数 | TilingPrepare → CompileInfo → MultiCoreSplit |
| `compileInfo->ubSize` | GetCoreMemSize(UB) | 每核 UB 总容量 | TilingPrepare → CompileInfo → FindSplitAxis |

**核心 API**:
- Host: `GetInputShape`, `GetOutputShape`, `GetInputDesc`, `GetAttrs`, `GetTilingData`, `SetBlockDim`, `SetTilingKey`
- Kernel: `pipe_.InitBuffer`, `SetGlobalBuffer`, `DataCopy`(NDDMA), `DataCopyPad`, `Cast`, `Reg::Muls`, `Reg::Neg`, `Reg::Exp`, `Reg::Adds`, `Reg::Div`, `Reg::Sub`, `Reg::Compare`, `Reg::Select`, `SetFlag`, `WaitFlag`
- Host API: `Contiguous`, `Cast`, `ViewCopy`, `AllocTensor`, `ADD_TO_LAUNCHER_LIST_AICORE`, `CommonOpExecutorRun`

**输出**: gradInput(GM) → DataCopyPad 写回 → MTE3_MTE2 同步 → 主循环结束

## 算子业务语义（Kernel 侧）

**数学运算**:
```
T1 = beta * self
T2 = -T1 (Neg)
T3 = exp(T2)
T4 = T3 + 1
T5 = gradOutput / T4                           // sigmoid 路径
cmp = (T1 > threshold)                          // 阈值比较
gradInput = cmp ? gradOutput : T5               // Select: >threshold→gradOutput, ≤threshold→sigmoid
```
等效公式: `gradInput = gradOutput / (1 + exp(-beta*self))` when `beta*self <= threshold`, else `gradOutput`

**输入输出**: 2输入 (gradOutput, self) → 1输出 (gradInput)，支持 Broadcast

**计算模式**: Element-wise Broadcast + VF（Vector Fusion）融合链，9步全 RegBase 指令

**同步契约**:
- fp32: P=3 流水线，事件链 MTE2→V→MTE3→MTE2 循环
- fp16/bf16: P=4 流水线，事件链 MTE2→V→MTE2→V→MTE3→MTE2 循环，V_MTE2 表示 Vector→MTE2（Cast 后数据回 UB 可被 MTE2 读取）

### 分支业务含义
| 分支条件 | 位置(softplus_v2_grad_kernel.h:行) | 业务含义 | 处理逻辑 |
|---------|-----------------------------------|---------|---------|
| fp32 vs fp16/bf16 | :233-239 | 不同 dtype 的流水线深度不同 | fp32 无需 Cast，P=3 流水线；fp16/bf16 需 Cast 扩/缩精度，P=4 流水线 |
| beta\*self > threshold | :136 | 防止 exp 上溢，梯度截断为 1.0 | Compare(GT)+Select 选 gradOutput |
| beta\*self <= threshold | :139 | 正常 sigmoid 梯度区域 | Select 选 Div 计算结果 |
| RANK ≤ 5 vs > 5 | :390-406 | NDDMA 维度超限降级 | ≤5: 单次 DataCopy; >5: 外层 Flat loop + 多次 DataCopy |

### 模板参数语义
| 参数 | 取值 | 业务含义 |
|------|------|---------|
| T (dtype) | float, half, bfloat16_t | 由 DTYPE_GRADOUTPUT 宏推导，匹配 gradOutput 的数据类型 |
| RANK | 4 或 8 | TilingKey 控制，rank≤4 用 RANK=4，rank>4 用 RANK=8（静态体积分两档） |

## Tiling 业务语义（Tiling 侧）

**切分策略**: 从最内维向最外维扫描，找到第一个 `shape[k] * inner > per_buf_elems` 的维度作为 UB 切分轴（split_axis）。多核则在 split_axis 外层维度上平分 tile 数。

**Buffer策略**: 每 buffer slot 大小 = `(UB / P) & ~31`（32B对齐），fp32 路径 P=3，fp16/bf16 路径 P=4。实际 TBuf 按 `per_buf_bytes` 初始化。

### 校验策略
| 校验条件 | 位置(tiling_arch35.cpp:行) | 数学不变量 |
|---------|--------------------------|-----------|
| Broadcast 兼容性 | :26-51 (CheckBroadcastShape) | 对每维，所有非1的 input/output shape 必须相等 |
| dtype 合法性 | :222-228 | 仅支持 DT_FLOAT/DT_FLOAT16/DT_BF16 |
| beta/threshold 指针空 | :238-239 | GetAttrPointer 返回值非空才覆盖默认值 |
| Shape 获取空指针 | :207,214,220 | GetInputShape/GetOutputShape/GetInputDesc/GetCompileInfo 均做空检查 |

### 切分变量语义
| 变量 | 公式 | 业务含义 |
|------|------|---------|
| `per_buf_bytes` | `(ubSize / kPhysNodes) & ~31LL` | 每 buffer slot 的字节数，32B 对齐 |
| `per_buf_elems` | `per_buf_bytes / sizeof(float)` | 以 fp32 元素数为单位的 buffer 容量 |
| `a_i` | `per_buf_elems / inner` | UB 切分轴上每 tile 处理的元素数 |
| `a_o` | `ceil(max_bro_shape[k] / a_i)` | UB 切分轴的 tile 数量 |
| `a_i_tail` | `max_bro_shape[k] % a_i == 0 ? a_i : rem` | 最后一个 tile 的元素数（处理余数） |
| `total_tiles` | `outer_prod * a_o` | 多核切分前的总 tile 数 |
| `num_cores` | `min(total_tiles, max_cores)` | 实际使用的核数 |
| `tiles_main` | `total_tiles / num_cores` | 每核基础 tile 数 |
| `cores_tail` | `total_tiles % num_cores` | 多1个 tile 的核数 |

### TilingKey 语义
| 轴 | 取值 | 业务含义 |
|-----|------|---------|
| RANK | SOFTPLUS_V2_GRAD_RANK_4 (4) | 有效广播维度 rank ≤ 4 |
| RANK | SOFTPLUS_V2_GRAD_RANK_8 (8) | 有效广播维度 rank > 4 且 ≤ 8 |

## 变量溯源
| 变量 | 声明(tiling_arch35.h:行) | 初始化(tiling_arch35.cpp:行) | 校验(tiling_arch35.cpp:行) | 来源类型 |
|------|-------------------------|----------------------------|--------------------------|---------|
| `dtype_size_` | :84 | :222-228 (GetShapeInfo) | :222-228 (仅支持3种dtype) | 框架输入(GetInputDesc→GetDataType) |
| `rank_` | :85 | :245 (PadAndSqueeze后) | :364 (mapped分流) | 计算得出(由shape推导) |
| `beta_` | :86 | :231 (默认1.0f), :238 (GetAttrs覆盖) | :238 (指针非空检查) | Tiling传递(GetAttrs(0)) |
| `threshold_` | :87 | :232 (默认20.0f), :239 (GetAttrs覆盖) | :239 (指针非空检查) | Tiling传递(GetAttrs(1)) |
| `compileInfo->coreNum` | :65 (CompileInfo) | :393 (GetCoreNumAiv) | :390-391 (platformInfo/compileInfo空检查) | 硬件配置(平台API) |
| `compileInfo->ubSize` | :66 (CompileInfo) | :394 (GetCoreMemSize) | :390-391 (空检查) | 硬件配置(平台API) |
| `max_bro_shape_` | :81 | :243-244 (PadAndSqueeze) | :251-254 (CheckBroadcastShape) | 计算得出(shape归一化后) |
| `normal_input_shapes_` | :82 | :244 (PadAndSqueeze) | :251-254 (CheckBroadcastShape) | 计算得出(shape归一化后) |
| `normal_output_shapes_` | :83 | :244 (PadAndSqueeze) | :251-254 (CheckBroadcastShape) | 计算得出(shape归一化后) |
| `td_->split` | tiling_struct.h:13-17 | :271 (FindSplitAxis) | FindSplitAxis 内 shape 与 buf 容量比较 | Tiling传递(计算得出) |
| `td_->multicore` | tiling_struct.h:19-24 | :272 (MultiCoreSplit) | MultiCoreSplit 内 min(total_tiles, max_cores) | Tiling传递(计算得出) |
| `td_->per_buf_bytes` | tiling_struct.h:31 | :273 (赋值) | 32B 对齐 | Tiling传递(计算得出) |

## 函数清单
| 函数 | 签名 | 行范围 | 角色 |
|------|------|--------|------|
| CheckBroadcastShape | `bool(const vector<vector<int64_t>>&, const vector<vector<int64_t>>&, int64_t)` | tiling_arch35.cpp:21-52 | Tiling — 广播兼容性校验 |
| PadAndSqueeze | `bool(const vector<vector<int64_t>>&, const vector<vector<int64_t>>&, vector<int64_t>&, vector<vector<int64_t>>&, vector<vector<int64_t>>&)` | tiling_arch35.cpp:55-107 | Tiling — Shape 归一化(补1+压缩全1维) |
| FindSplitAxis | `bool(const vector<int64_t>&, int64_t, int64_t, int64_t, SplitResult&)` | tiling_arch35.cpp:110-136 | Tiling — UB 切分轴确定 |
| MultiCoreSplit | `bool(const vector<int64_t>&, const SplitResult&, int64_t, MultiCoreResult&)` | tiling_arch35.cpp:139-149 | Tiling — 多核任务划分 |
| PrecomputeInputStrides | `bool(const vector<int64_t>&, vector<int64_t>&)` | tiling_arch35.cpp:152-162 | Tiling — 输入 stride 预计算 |
| PrecomputeOutputStrides | `bool(const vector<int64_t>&, vector<int64_t>&)` | tiling_arch35.cpp:164-174 | Tiling — 输出 stride 预计算 |
| SoftplusV2GradTiling::GetShapeInfo | `ge::graphStatus()` | tiling_arch35.cpp:202-257 | Tiling — 读取 shape/dtype/attr，校验 broadcast |
| SoftplusV2GradTiling::DoTilingAndSet\<R\> | `template ge::graphStatus()` | tiling_arch35.cpp:259-357 | Tiling — 模板化填充 TilingData、设置 BlockDim/TilingKey |
| SoftplusV2GradTiling::RunTiling | `ge::graphStatus()` | tiling_arch35.cpp:359-373 | Tiling — 调度: GetShapeInfo → DoTilingAndSet |
| TilingFuncSoftplusV2Grad | `static ge::graphStatus(gert::TilingContext*)` | tiling_arch35.cpp:375-384 | Tiling — CANN 框架入口，workspace=0 |
| TilingPrepareForSoftplusV2Grad | `ge::graphStatus(gert::TilingParseContext*)` | tiling_arch35.cpp:386-396 | Tiling — 编译期准备(coreNum/ubSize) |
| GetCoreRange (Host inline) | `void(int64_t, int64_t, int64_t, int64_t&, int64_t&)` | tiling_arch35.h:37-47 | Tiling — 核内 tile 范围计算 |
| GetUBSplitRange (Host inline) | `int64_t(int64_t, int64_t, int64_t, int64_t)` | tiling_arch35.h:49-52 | Tiling — UB 切分段大小(含尾块) |
| CheckNotNull | `static bool(const aclTensor*, const aclTensor*, const aclTensor*)` | aclnn_softplus_backward.cpp:67-73 | Host API — 空指针校验 |
| CheckDtypeValid | `static bool(const aclTensor*, const aclTensor*, const aclTensor*)` | aclnn_softplus_backward.cpp:75-91 | Host API — dtype 校验(含 Cast 能力检查) |
| CheckShape | `static bool(const aclTensor*, const aclTensor*, const aclTensor*)` | aclnn_softplus_backward.cpp:93-101 | Host API — shape/dim 校验 |
| CheckParams | `static aclnnStatus(...)` | aclnn_softplus_backward.cpp:103-114 | Host API — 参数校验汇总 |
| aclnnSoftplusBackwardGetWorkspaceSize | `aclnnStatus(...)` | aclnn_softplus_backward.cpp:117-173 | Host API — 第一段: 构建计算图+workspaceSize |
| aclnnSoftplusBackward | `aclnnStatus(void*, uint64_t, aclOpExecutor*, aclrtStream)` | aclnn_softplus_backward.cpp:175-180 | Host API — 第二段: 执行计算 |
| l0op::SoftplusV2Grad | `const aclTensor*(const aclTensor*, const aclTensor*, float, float, aclOpExecutor*)` | softplus_v2_grad.cpp:22-38 | Host API — l0op 封装(AllocTensor + ADD_TO_LAUNCHER_LIST) |
| InferShape4SoftplusV2Grad | `static ge::graphStatus(gert::InferShapeContext*)` | softplus_v2_grad_infershape.cpp:12-16 | Host — Broadcast 形状推导 |
| SoftplusV2GradVF\<T\> | `__simd_vf__ void(...)` | softplus_v2_grad_kernel.h:93-144 | Kernel — VF 融合链(Mul→Neg→Exp→Adds→Div→Compare→Select) |
| GetCoreRange (aicore inline) | `__aicore__ void(int64_t, int64_t, int64_t, int64_t&, int64_t&)` | softplus_v2_grad_kernel.h:16-26 | Kernel — 核内 tile 范围计算 |
| GetUBSplitRange (aicore inline) | `__aicore__ int64_t(int64_t, int64_t, int64_t, int64_t)` | softplus_v2_grad_kernel.h:28-32 | Kernel — UB 切分段大小 |
| FlatToEffectiveCoord | `__aicore__ bool(int64_t, const int64_t*, int64_t, int64_t, int64_t, int64_t, int64_t*)` | softplus_v2_grad_kernel.h:34-47 | Kernel — Flat tile→多维坐标转换 |
| CalcInputOffset | `__aicore__ int64_t(const int64_t*, const int64_t*, int64_t)` | softplus_v2_grad_kernel.h:49-56 | Kernel — 输入 GM 偏移计算 |
| CalcOutputOffset | `__aicore__ int64_t(const int64_t*, const int64_t*, int64_t)` | softplus_v2_grad_kernel.h:58-65 | Kernel — 输出 GM 偏移计算 |
| CalcInputTransferCount | `__aicore__ int64_t(...)` | softplus_v2_grad_kernel.h:67-75 | Kernel — 输入搬运元素数 |
| CalcOutputTransferCount | `__aicore__ int64_t(...)` | softplus_v2_grad_kernel.h:77-85 | Kernel — 输出搬运元素数 |
| SoftplusV2GradKernel::Init | `__aicore__ void(GM_ADDR[kMaxInputSlots], GM_ADDR[kMaxOutputSlots], const TilingData*)` | softplus_v2_grad_kernel.h:168-210 | Kernel — 初始化 GM/TBuf/NDDMA参数 |
| SoftplusV2GradKernel::Process | `__aicore__ void()` | softplus_v2_grad_kernel.h:212-240 | Kernel — 分流 ProcessFP32/ProcessFP16BF16 |
| SoftplusV2GradKernel::ProcessFP32 | `__aicore__ void(...)` | softplus_v2_grad_kernel.h:246-289 | Kernel — fp32 P=3 流水线 |
| SoftplusV2GradKernel::ProcessFP16BF16 | `__aicore__ void(...)` | softplus_v2_grad_kernel.h:294-366 | Kernel — fp16/bf16 P=4 流水线 |
| SoftplusV2GradKernel::CopyInBrc | `__aicore__ void(...)` | softplus_v2_grad_kernel.h:371-407 | Kernel — NDDMA 多维广播搬运 |
| SoftplusV2GradKernel::CopyOutOne | `__aicore__ void(...)` | softplus_v2_grad_kernel.h:412-424 | Kernel — DataCopyPad 低维搬出 |
| softplus_v2_grad\<RANK\> | `__global__ __aicore__ void(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR)` | softplus_v2_grad_apt.cpp:13-35 | Kernel — CANN 框架入口，TilingData 解析+Kernel 实例化 |

## API 调用索引
| API | 行号(tiling_arch35.cpp) | 上下文 |
|-----|------------------------|--------|
| ctx_->GetCompileInfo | 204 | GetShapeInfo — 获取 CompileInfo |
| ctx_->GetInputShape | 207 | GetShapeInfo — 遍历输入 shape |
| ctx_->GetOutputShape | 214 | GetShapeInfo — 遍历输出 shape |
| ctx_->GetInputDesc | 220 | GetShapeInfo — 获取 dtype |
| ctx_->GetAttrs | 234 | GetShapeInfo — 读取 beta/threshold |
| ctx_->GetTilingData | 262 | DoTilingAndSet — 获取 TilingData 指针 |
| ctx_->SetBlockDim | 331 | DoTilingAndSet — 设置 block 维度 |
| ctx_->SetTilingKey | 367,370 | RunTiling — 设置 TilingKey |
| ctx_->GetWorkspaceSizes | 381 | TilingFunc — 设置 workspace=0 |
| context->GetPlatformInfo | 387 | TilingPrepare — 获取平台信息 |
| context->GetCompiledInfo | 389 | TilingPrepare — 获取 CompileInfo |
| ap.GetCoreNumAiv | 393 | TilingPrepare — 获取 AIV 核数 |
| ap.GetCoreMemSize(UB) | 394 | TilingPrepare — 获取 UB 容量 |

| API | 行号(softplus_v2_grad_kernel.h) | 上下文 |
|-----|-------------------------------|--------|
| pipe_.InitBuffer | 177 | Init — 初始化 TBuf |
| gmIn_[i].SetGlobalBuffer | 173-174 | Init — 绑定 GM 输入 |
| gmOut_[i].SetGlobalBuffer | 175 | Init — 绑定 GM 输出 |
| FetchEventID(MTE2_V/V_MTE2/V_MTE3/MTE3_MTE2) | 214-221 | Process — 获取硬件事件 ID |
| AscendC::GetBlockIdx | 224 | Process — 当前核 ID |
| AscendC::WaitFlag | 259,269,311,316,325,336,343,358 | ProcessFP32/FP16BF16 — 同步等待 |
| AscendC::SetFlag | 268,280,287,314,324,342,357,363 | ProcessFP32/FP16BF16 — 同步触发 |
| asc_vf_call\<SoftplusV2GradVF\> | 273-277,347-351 | ProcessFP32/FP16BF16 — VF 融合调用 |
| AscendC::Cast(CAST_NONE) | 321-323,339-341 | ProcessFP16BF16 — fp16/bf16→fp32 扩精度 |
| AscendC::Cast(CAST_RINT) | 354-356 | ProcessFP16BF16 — fp32→fp16/bf16 缩精度 |
| AscendC::DataCopy<T,ND> (NDDMA) | 391-392,403-404 | CopyInBrc — NDDMA 广播搬运 |
| AscendC::DataCopyPad | 423 | CopyOutOne — 低维搬出 |
| AscendC::Reg::Muls | 115 | VF — beta * self |
| AscendC::Reg::Neg | 118 | VF — -T1 |
| AscendC::Reg::Exp | 121 | VF — exp(T2) |
| AscendC::Reg::Adds | 124,133 | VF — T3+1, 0+threshold |
| AscendC::Reg::Div | 127 | VF — gradOutput / T4 |
| AscendC::Reg::Sub | 130 | VF — T1-T1 (构造零寄存器) |
| AscendC::Reg::Compare(GT) | 136 | VF — T1 > threshold |
| AscendC::Reg::Select | 139 | VF — 分支选择输出 |

| API | 行号(aclnn_softplus_backward.cpp) | 上下文 |
|-----|----------------------------------|--------|
| l0op::Contiguous | 140,142 | GetWorkspaceSize — 输入转连续 |
| l0op::Cast | 151,153 | GetWorkspaceSize — 类型转换 |
| l0op::SoftplusV2Grad | 160-161 | GetWorkspaceSize — 算子调用 |
| l0op::ViewCopy | 166 | GetWorkspaceSize — 结果拷贝到输出 |
| CREATE_EXECUTOR | 125 | GetWorkspaceSize — 创建 Executor |
| CommonOpExecutorRun | 179 | aclnnSoftplusBackward — 执行 |
| GetCurrentPlatformInfo | 50-51,59-60 | 平台信息获取(dtype列表分流) |

| API | 行号(softplus_v2_grad.cpp) | 上下文 |
|-----|---------------------------|--------|
| executor->AllocTensor | 27 | l0op — 分配输出 tensor |
| ADD_TO_LAUNCHER_LIST_AICORE | 31-35 | l0op — 将 AiCore 任务加入队列 |

## 常量清单
| 常量 | 值 | 位置(tiling_struct.h:行) | 用途 |
|------|-----|------------------------|------|
| kMaxInputSlots | 2 | :7 | 输入槽位固定为2 (gradOutput, self) |
| kMaxOutputSlots | 1 | :8 | 输出槽位固定为1 (gradInput) |
| kPhysNodes | 4 | :10 | 物理存活节点数 P=4，覆盖 fp16/bf16 含 Cast 路径 |
| SOFTPLUS_V2_GRAD_RANK_4 | 4 | struct.h:8 | rank≤4 的 TilingKey 枚举值 |
| SOFTPLUS_V2_GRAD_RANK_8 | 8 | struct.h:9 | rank>4 的 TilingKey 枚举值 |

## 跨文件防御摘要
| 关联文件 | 关键发现 | 位置 | 影响范围 |
|---------|---------|------|---------|
| tiling_struct.h → tiling_arch35.cpp | dtype_size_ 在 GetShapeInfo 中获取，但 DoTilingAndSet 中 FindSplitAxis 强制使用 `sizeof(float)=4` | tiling_arch35.cpp:271 | UB 切分始终以 fp32 元素计量，与实际 dtype_size_ 无关（因为 VF 链和 Cast 后始终用 fp32 计算） |
| tiling_struct.h → kernel.h | k PhysNodes=4 在 P=3(fp32) 和 P=4(fp16/bf16) 两路径间共享 | kernel.h:160,250,298 | UB_RESULT(fp32)与UB_TEMP(fp16/bf16)复用同一 slot 概念 |
| aclnn_softplus_backward.cpp → kernel.h | aclnn 中的 Cast 将非(fp32/fp16/bf16)类型转为 fp32 后调用 SoftplusV2Grad | aclnn_softplus_backward.cpp:145-155 | Kernel 始终接收 fp32 输入（通过 DTYPE_GRADOUTPUT），fp16/bf16 的 Cast 在 Host API 层可能在 Kernel 内也可能在 aclnn 层 |
| aclnn_softplus_backward.cpp ↔ softplus_v2_grad.cpp | aclnn 层通过 l0op::SoftplusV2Grad 将 beta/threshold 从 aclScalar 转为 float 传入 | aclnn_softplus_backward.cpp:157-161 | beta/threshold 以 float 形式进入 l0op，通过 OP_ATTR 传递给 Tiling |
| softplus_v2_grad_apt.cpp → kernel.h | DTYPE_GRADOUTPUT 宏由框架从 def 注册的 Input("gradOutput") 类型推导 | softplus_v2_grad_apt.cpp:26,31 | Kernel 模板实例化的 T 类型完全由 gradOutput 的 dtype 决定 |
| infershape.cpp → tiling_arch35.cpp | InferShape4Broadcast 与 PadAndSqueeze+CheckBroadcastShape 各自独立实现了 Broadcast 推导 | infershape.cpp:15, tiling_arch35.cpp:55-107 | InferShape 推导输出 shape，Tiling 校验输入兼容性，无直接依赖 |
| softplus_v2_grad_def.cpp → kernel.h | def 注册 DynamicRankSupportFlag(true) + DynamicShapeSupportFlag(true) | def.cpp:34-35 | Kernel 需要处理运行时变化的 rank 和 shape |
| tiling_arch35.cpp → kernel.h | TilingKey 决定 RANK 模板参数，DoTilingAndSet 填充时 delta = R-rank_ 做前补维 | tiling_arch35.cpp:284, kernel.h:150 | RANK 从 TilingKey 来，可能与实际 rank 不同（rank≤4→R=4, rank>4→R=8） |

## TilingData 值域溯源
| TilingData 字段 | Host 侧计算(tiling_arch35.cpp:行) | 公式 | 输入参数 | 约束 |
|----------------|-------------------------------|------|---------|------|
| split.axis | :123 | 从最内维向外扫描，`max_bro_shape[k]*inner > per_buf_elems` 的第一个 k | max_bro_shape, per_buf_elems | 必定有解(max_bro_shape 非空) |
| split.a_i | :119 | `per_buf_elems / inner` | per_buf_elems, inner(inner_dims 乘积) | UB 容量上限 |
| split.a_o | :120 | `ceil(max_bro_shape[k] / a_i)` | max_bro_shape[k], a_i | ≥1 |
| split.a_i_tail | :122 | `(rem == 0) ? a_i : rem`, rem=`max_bro_shape[k] % a_i` | split.a_i, max_bro_shape[k] | ∈[1, a_i] |
| multicore.num_cores | :145 | `min(total_tiles, coreNum)` | outer_prod * a_o, compileInfo->coreNum | ≤GetCoreNumAiv() |
| multicore.total_tiles | :144 | `outer_prod * a_o` | outer_prod(split_axis 外各维乘积), a_o | ≥1 |
| multicore.tiles_main | :146 | `total_tiles / num_cores` | total_tiles, num_cores | 整数除法 |
| multicore.cores_tail | :147 | `total_tiles % num_cores` | total_tiles, num_cores | ∈[0, num_cores) |
| per_buf_bytes | :268,273 | `(ubSize / kPhysNodes) & ~31LL` | compileInfo->ubSize | 32B 对齐, TBuf 初始化 |
| beta | :231,238,274 | 默认 1.0f, GetAttrs(0) 覆盖 | GetAttrs(0) | float 值，默认 1.0 |
| threshold | :232,239,275 | 默认 20.0f, GetAttrs(1) 覆盖 | GetAttrs(1) | float 值，默认 20.0 |
| rank | :245,283 | PadAndSqueeze 后 max_bro_shape 的 size | raw_input_shapes, raw_output_shapes | ∈[1, 8] |
| max_bro_shape | :243-244,287-288 | PadAndSqueeze 压缩全1维后的广播 shape | raw_input_shapes, raw_output_shapes | 每维≥1 |
| input_shapes[i][d] | :243-244,287-312 | normal_input_shapes 前补 delta 个 1 | PadAndSqueeze 结果 | 每维≥1 |
| input_strides[i][d] | :280,303 | PrecomputeInputStrides(normal_input_shapes[i]) | normal_input_shapes[i] | stride[d]=0 if shape[d]==1 |
| output_shapes[i][d] | :243-244,315-329 | normal_output_shapes 前补 delta 个 1 | PadAndSqueeze 结果 | 每维≥1 |
| output_strides[i][d] | :281,321 | PrecomputeOutputStrides(normal_output_shapes[i]) | normal_output_shapes[i] | stride[d]=0 if shape[d]==1 |

## 芯片架构参数
| 参数 | 值 | 来源 | 影响范围 |
|------|-----|------|---------|
| 目标架构 | arch35 (Ascend950, DAV_3510) | 文件名 arch35, def.cpp AICoreConfig "ascend950" | Kernel/Tiling 代码使用的指令集和硬件特性 |
| coreNum | GetCoreNumAiv() 运行时获取 | TilingPrepare: PlatformAscendC::GetCoreNumAiv | MultiCoreSplit 多核划分 |
| ubSize | GetCoreMemSize(UB) 运行时获取 | TilingPrepare: PlatformAscendC::GetCoreMemSize | FindSplitAxis UB 切分 |
| VL_F | GetVecLen()/sizeof(float) | kernel.h:154 | VF 融合 rep 计算 |
| 32B 对齐 | `& ~31LL` | tiling_arch35.cpp:113,268 | per_buf_bytes 向下对齐，TBuf 硬件要求 |

## 代码关联
**上游文件**:
| 文件路径 | 关联方式 | 依据 |
|---------|---------|------|
| ../op_kernel/arch35/softplus_v2_grad_tiling_struct.h | #include | tiling_arch35.h:6, tiling_arch35.cpp:3 |
| ../op_kernel/arch35/softplus_v2_grad_struct.h | #include | tiling_arch35.cpp:3 |
| register/op_impl_registry.h | #include | tiling_arch35.cpp:7, infershape.cpp:6 |
| tiling/platform/platform_ascendc.h | #include | tiling_arch35.cpp:9 |
| platform/soc_spec.h | #include | tiling_arch35.cpp:10 |
| ../op_kernel/arch35/softplus_v2_grad_kernel.h | #include | softplus_v2_grad_apt.cpp:6 |
| kernel_operator.h | #include | kernel.h:7, softplus_v2_grad_apt.cpp:5 |
| softplus_v2_grad_proto.h | #include (IR图模式) | 图模式编译 |
| opdev/op_executor.h | #include | softplus_v2_grad.cpp:11 |
| softplus_v2_grad.h | #include | aclnn_softplus_backward.cpp:11, softplus_v2_grad.cpp:15 |
| aclnn_kernels/cast.h | #include | aclnn_softplus_backward.cpp:12 |
| aclnn_kernels/contiguous.h | #include | aclnn_softplus_backward.cpp:13 |
| op_api/aclnn_util.h | #include | aclnn_softplus_backward.cpp:20 |
| op_common/op_host/infershape_broadcast_util.h | #include | infershape.cpp:7 |

**下游文件**:
| 文件路径/API | 关联方式 | 依据 |
|-------------|---------|------|
| CANN 框架 Runtime | IMPL_OP_OPTILING 注册 | tiling_arch35.cpp:398-400 |
| CANN 框架 Kernel Launcher | __global__ __aicore__ 入口 | softplus_v2_grad_apt.cpp:13 |
| CANN 框架 OpDef 注册 | OP_ADD(SoftplusV2Grad) | def.cpp:43 |
| torch_npu (aclnn 调用方) | aclnnSoftplusBackward API | aclnn_softplus_backward.h:32 |

## 跨文件关系
| 关系类型 | 源文件 | 目标文件 | 内容 | 位置 |
|---------|--------|---------|------|------|
| TilingData 定义→消费 | tiling_struct.h | kernel.h + tiling_arch35.cpp | SoftplusV2GradTilingData\<R\> 结构，Tiling 填充→Kernel 读取 | 全量字段 |
| TilingKey 定义→消费 | struct.h | tiling_arch35.cpp + softplus_v2_grad_apt.cpp | Host 设置 SET_TILING_KEY → Kernel 匹配 RANK 模板 | struct.h:8-14 |
| l0op→Tiling→Kernel 属性链路 | softplus_v2_grad.cpp:31-34 | tiling_arch35.cpp:234-240 → kernel.h:180-181 | beta/threshold: OP_ATTR→GetAttrs→TilingData→Kernel td_->beta/threshold_ | 属性转发 |
| InferShape→Tiling | infershape.cpp:15 | tiling_arch35.cpp:55-107 | 各自实现 Broadcast 推导，无直接调用 | 并行逻辑 |
| aclnn Cast 策略 | aclnn_softplus_backward.cpp:145-155 | kernel.h:320-357 | aclnn Cast(非fp32→fp32) + Kernel Cast(fp16/bf16↔fp32) 双重 Cast 链 | dtype 转换路径 |
| def 注册→Kernel 实例化 | def.cpp:35-39 | kernel.h:150, softplus_v2_grad_apt.cpp:20-31 | DynamicRankSupportFlag→TilingKey RANK; Input("gradOutput") dtype→DTYPE_GRADOUTPUT | 模板参数映射 |
| CompileInfo | tiling_arch35.h:64-67 | tiling_arch35.cpp:387-394 | TilingPrepare 填充 coreNum/ubSize → GetShapeInfo 中读取 | 编译期参数 |

## 高性能设计（仅 Kernel 侧）

**流水线模式**: 
- fp32: 3 级流水线（P=3），每个迭代 1 次 MTE2→V→MTE3 同步循环
- fp16/bf16: 4 级流水线（P=4），每个迭代 2 次 Cast 穿插，MTE2→V→MTE2→V→MTE3→MTE2 同步循环

**流水线设计**:
| 机制 | 状态 | 设计意图 |
|------|------|---------|
| Vector Fusion (asc_vf_call) | 已启用 | 9 步计算链一次性在 RS 寄存器内完成，减少 UB 读写次数 |
| NDDMA 多维广播 | 已启用 | CopyInBrc 利用硬件 NDDMA 完成广播搬运，避免手动循环 |
| UB_TEMP 复用 | 已启用 | fp16/bf16 路径 UB_TEMP 先被 S1a 使用后被 S2a 复用，减少 buffer 总量 |
| DataCopyPad 搬出 | 已启用 | CopyOutOne 使用 DataCopyPad 低维搬出，无 stride 开销 |
| 常量折叠 | 已启用 | VL_F, ND, kMaxInputSlots 等为 constexpr，编译期确定 |
| CAST_NONE(扩精度) | 已启用 | fp16/bf16→fp32 使用 CAST_NONE 无舍入模式，保留原始精度 |
| CAST_RINT(缩精度) | 已启用 | fp32→fp16/bf16 使用 CAST_RINT 舍入到最近偶数，符合 IEEE 754 |
| 模板化 RANK | 已启用 | 体积分 4/8 两档，避免超大 TilingData |

**切分策略**:
| 维度 | 切分方式 | 每核处理量 | 切分粒度 |
|------|---------|-----------|---------|
| split_axis (UB) | 按 UB buffer 容量沿 split_axis 切片 | a_i 元素/tile | tile 级 (UB→GM 单位) |
| split_axis 外层 | 多核平分 total_tiles | tiles_main 或 tiles_main+1 tile/核 | 核级 |

**Buffer 规划**:
| Buffer | 类型 | 大小(B) | 用途 |
|--------|------|---------|------|
| buf_[0] (fp32: UB_GRAD_O) | TBuf VECCALC | per_buf_bytes | fp32: 存放搬运后的 gradOutput / fp16bf16: UB_TEMP 临时搬运 |
| buf_[1] (fp32: UB_SELF) | TBuf VECCALC | per_buf_bytes | fp32: 存放搬运后的 self / fp16bf16: UB_SELF_FP32(Cast后) |
| buf_[2] (fp32: UB_RESULT) | TBuf VECCALC | per_buf_bytes | fp32: VF 计算结果 / fp16bf16: UB_GRAD_O_FP32(Cast后) |
| buf_[3] (仅 fp16bf16) | TBuf VECCALC | per_buf_bytes | fp16bf16: UB_RESULT(VF fp32 结果)/Cast 回 fp16 后写 UB_TEMP |
