# 代码概要

算子: l2_normalize | 功能: 沿指定 axis 做 L2 归一化，y = x / sqrt(max(sum_axis(x*x), eps))（axis 为空时 s = x*x 无归约）；arch35/Ascend950 RegBase 实现，fp16/fp32 双 dtype、6 模板变体单入口 | 侧别: 混合（op_kernel 10 文件 = Kernel 侧；op_host 4 文件 = Tiling/Host 注册侧）

## 代码脉络

**入口**:
- Kernel: `l2_normalize<partition, mode>`（op_kernel/l2_normalize.cpp:38-74，`__global__ __aicore__`）→ 由框架按 ASCENDC_TPL_ARGS_SEL 组合实例化（tiling_key.h:58-85 DECL+SEL）→ `if constexpr` 二级分发到 6 个模板类；dtype 由 DTYPE_X 编译宏 + binary.json 双变体（float16/float32）选择，不进 DECL
- Tiling: `L2NormalizeTilingFunc`（op_host/arch35/l2_normalize_tiling.cpp:757-817）→ `IMPL_OP_OPTILING(L2Normalize).Tiling(...)` 注册（:831-833）；`TilingParseForL2Normalize`（:819-829）注册 TilingParse
- 注册/形状: `L2Normalize` OpDef（op_host/l2_normalize_def.cpp:32-45，`OP_ADD`）；`InferShape4L2Normalize`/`InferDataType4L2Normalize`/`InferShapeRange4L2Normalize`（op_host/l2_normalize_infershape.cpp:28/40/48，`IMPL_OP_INFERSHAPE` 注册 :75-78）

**数据流**:
GM x →（DataCopyPad GM→UB，blockLen=有效字节，rightPadding=true 补零到 32B 块对齐）→ inQueueX(UB, DB=2) →（LoadAndCast: fp16 经 DIST_UNPACK_B16 装载 + Cast 升 fp32 寄存器；fp32 直读）→ VF 链 Mul(x*x) → [归约路径：物化 sqBuf(fp32) → ReduceSum(AR/RA/Level2) → 行/列和] → Maxs(sum, eps) → Sqrt → Div(x, den) → StoreY(fp32 直存 / fp16 CAST_RINT+DIST_PACK_B32) → outQueueY(UB, DB=2) →（DataCopyPad UB→GM）→ GM y。TilingData: Host 按模式写入 plain struct（GetTilingData<T>），Kernel 经 `GET_TILING_DATA_WITH_STRUCT` 读回（memcpy 配对语义）。

**计算核心**（各模板 Process 主循环）:
- ElewiseNorm::Process（regbase_elewise.h:88-103）: 循环语义 = 展平 1D 的 ubLoop 次全量 tile + ubTail 尾 tile
- ArFullLoad::Process（regbase_ar_full_load.h:93-106）: 本核 calcRowNum 行，步进 ubFactorN 批；每批 CopyIn→sq→行 ReduceSum→逐行广播除→CopyOut
- ArSplitD::Process（regbase_ar_split_d.h:99-111）: 本核行循环 × 两遍扫描（Pass1 分块累加 rowAcc 标量；Pass2 重读 x 除法写回），ubFactorN==1
- AraStrided::Process（regbase_ara_strided.h:108-120）: 本核 tile 循环 [a1Idx, a0TileIdx]；每 tile numBatches 个 rChunk 行批，RA 列归约 + Add 跨批合并
- MultiSeg::Process（regbase_multi_seg.h:172-180）: group 循环 → `Traverse<kDim,kDivide>` 编译期模板递归嵌套展开 A 维 → 内层 AR/ARA block 双重循环；两遍（InnermostAccumulate → ComputeDenominator → InnermostDivide）

**分支覆盖**:
| 分支条件 | 位置(文件:行) | 触发场景 | 处理逻辑 | 涉及 API |
|---------|-------------|---------|---------|----------|
| partition==ELEMENTWISE (编译期) | l2_normalize.cpp:43 | axis==[]（含默认 {}） | ElewiseNorm 模板 | Mul/Maxs/Sqrt/Div/DataCopyPad |
| partition==REDUCTION (编译期) | l2_normalize.cpp:48 | axis 非空 | 二级 mode 分发 | — |
| mode==EMPTY (编译期) | l2_normalize.cpp:50 | totalNum==0（pending_device_probe） | no-op，不触 GM/UB | — |
| mode==AR_FULLLOAD (编译期) | l2_normalize.cpp:56 | segCount==1 && a0Size==1 && 整行驻留 UB | [A1,R] 行分核 + 行 ReduceSum | ReduceSum(AR)/DIST_BRC_B32 |
| mode==AR_SPLIT_D (编译期) | l2_normalize.cpp:60 | 同上但超 full-load 阈值 | 两遍扫描 + 列 chunk + rowAcc 标量 | ReduceSum(Level2)/GetValue/SetValue/V_S/S_V |
| mode==ARA_STRIDED (编译期) | l2_normalize.cpp:64 | segCount==1 && a0Size>1（R 非尾轴） | tile 分核 + RA 列归约 + rChunk 行批 | ReduceSum(RA)/Add |
| mode==MULTI_SEG (编译期 else) | l2_normalize.cpp:68 | segCount>=2（ARAR/ARARA...） | 嵌套 Traverse + 段部分累加进 acc 列向量 | ReduceSum(AR/RA)/Add/DIST_BRC_B32 |
| core crop（运行期） | elewise.h:68 / full_load.h:62 / split_d.h:77 / ara_strided.h:82 / multi_seg.h:74 | blockIdx >= usedCoreNum(或 blockNum) | Init 提前 return，越界核不触数据 | GetBlockIdx |
| isLastBlock（运行期） | elewise.h:74-76 | blockIdx == blockNum-1 | 尾块切换 ubLoopOfTailBlock/ubTailOfTailBlock | — |
| chunkIdx==numChunks-1（运行期） | split_d.h:126/177 | 尾 chunk | cnt 取 lastChunkSize（有效长度） | DataCopyPad |
| b==0 vs b>0（运行期） | ara_strided.h:179-203 | ARA 行批首批/后续 | 首批 RA 直写 denBuf；后续写 sq 头再 Add 合并 | ReduceSum(RA)/Add |
| numBatches==1 vs >1（运行期） | ara_strided.h:205-209/234-239 | full-load vs row-split | 单批保留 xLocal 供 Pass B 复用；多批 Pass B 重读 | — |
| endsWithA_（运行期） | multi_seg.h:117-146/229/428 | 最内维是 A 还是 R | ARA tile（RA 列归约）vs AR block（行归约）策略切换 | ReduceSum(RA/AR) |
| dtype fp32 vs fp16（编译期 IsSameType） | common.h:91/104、各模板 numBlock 选择 | DTYPE_X 决定 | fp16 走 Cast 升降精度；对齐粒度 8/16 元素切换 | Cast/DIST_UNPACK_B16/DIST_PACK_B32 |

**关键变量流转**:
| 变量 | 来源 | 用途 | 流转路径 |
|------|------|------|----------|
| tilingData | Tiling 传递(GET_TILING_DATA_WITH_STRUCT) | 全部形状/切分/eps 参数 | Host Fill* 写入 → kernel Init 读取到成员 |
| eps_ | TilingData.eps（Host verbatim 透传） | 分母下限 max(s, eps) | ResolveAttrs → tiling->eps → 各模板 eps_ |
| coreIdx_/usedCoreNum_ | GetBlockIdx() / TilingData | 核裁剪与多核偏移 | GetBlockIdx → core crop 判断 → GM 基址偏移 |
| rowAcc | 局部标量(splitD) | 行累加器(ReduceSum 拆分合并) | chunk 循环累加 → tmpSumBuf[0] → 广播除 |
| xKeep | 局部(AraStrided) | full-load 形式的 x tile 复用 | Pass A 保存 → Pass B 直接复用 |
| accLocal/accStrides_ | TilingData(MULTI_SEG) + accBuf | 段部分累加器(32B padded 列向量) | Duplicate 清零 → Traverse 累加 → ComputeDenominator → Pass 2 除法 |

**核心 API**: DataCopyPad、DataCopy(Reg↔UB)、DataCopy<LoadDist::DIST_UNPACK_B16/DIST_BRC_B32>、DataCopy<StoreDist::DIST_PACK_B32>、Cast、Mul/Maxs/Sqrt/Div/Add、ReduceSum(Pattern::Reduce::AR/RA + Level2)、UpdateMask/CreateMask、Duplicate、SetFlag/WaitFlag<HardEvent::V_S/S_V>、GetValue/SetValue、AllocTensor/FreeTensor/EnQue/DeQue、InitBuffer、SetGlobalBuffer、GetBlockIdx；Host: PlatformAscendC(GetCoreNumAiv/GetCoreMemSize)、GetTilingData<T>/SetBlockDim/ASCENDC_TPL_SEL_PARAM、OP_CHECK_*/OP_LOG*

**输出**: GM y（各模板 CopyOut/CopyOutChunk/CopyOutTile DataCopyPad 写回）→ 同步机制 EnQue/DeQue（MTE↔Vector）；AR_SPLIT_D 额外 V_S/S_V HardEvent（VF↔标量）；纯 AIV（KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)，l2_normalize.cpp:41），无跨核同步

## 算子业务语义（Kernel 侧）

**数学运算**: y = x / sqrt(max(Σ_axis x², eps))；axis==[] 时退化为 y = x / sqrt(max(x², eps))（默认 axis 不得被替换为全轴，spec math_semantics） | **输入输出**: 1 输入 x → 1 输出 y（y.shape = x.shape，y.dtype = x.dtype，ND，无 alias）
**计算模式**: 模式 4 Compile-Time Branch Dispatch（`if constexpr` + 模板 uint32_t 参数 partition/mode）× 模式 2 Double Buffer Vector Pipeline（DB_NUM=2）× 模式 3 Multi-Step Vector Decomposition（TBuf<VECCALC> + Mul→Maxs→Sqrt→Div 链）；RegBase 编程模型（RegTensor/MaskReg/UpdateMask/__VEC_SCOPE__，Ascend950 arch35） | **同步契约**: EnQue/DeQue=搬运算子交接（全部模板）；SetFlag/WaitFlag<HardEvent::V_S>=VF 写→标量读（splitD chunkResult GetValue）；S_V=标量写→VF 广播读（splitD rowAcc）；无 CrossCoreSetFlag（AIV only）

### 分支业务含义
| 分支条件 | 位置(文件:行) | 业务含义 | 处理逻辑 |
|---------|-------------|---------|---------|
| Maxs→Sqrt 顺序（RED LINE） | elewise.h:152-153、full_load.h:159-160、split_d.h:195-196、ara_strided.h:222-223、multi_seg.h:418-419 | eps 必须在 sqrt 内部下限平方和（数值稳定契约；兄弟 grad 的 Sqrt→Maxs 顺序禁止照抄） | max(s,eps) 后再开方 |
| axis==[] → s=x² | elewise.h:151 | 空 axis 时 len(axes)>0?sum:square 语义 | 无归约直除 |
| rChunk==rSize vs < | ara_strided.h:133/78 | ARA full-load 单批 vs 行拆分多批（同一 TilingKey，rChunk 为显式形态踪迹） | 多批经 Add 合并 |
| endsWithA | multi_seg.h:87-88 | 最内段是 ARA tile [R,A0] 还是 AR block [A0,R] | 决定局部归约策略 |
| dtype 分支 | common.h:91-97/104-110 | fp16 上转 fp32 寄存器计算（spec numerical_stability），FP32 中间量不落 UB | LoadAndCast/StoreY |

### 模板参数语义
| 参数 | 取值 | 业务含义 |
|------|------|---------|
| partition | 0=ELEMENTWISE / 1=REDUCTION | paradigm_groups 开关 = axis 是否为空（DECL 首字段） |
| mode | 0=EMPTY/1=ELEWISE/2=AR_FULLLOAD/3=AR_SPLIT_D/4=ARA_STRIDED/5=MULTI_SEG | 分区子模板（编译期 kernel 变体路由） |
| T_X(=DTYPE_X) | float/half | dtype 变体（binary.json 双变体选择，不进 TilingKey） |
| BUFFER(DB_NUM/DEPTH_TWO) | 2 | 双缓冲（搬入与计算重叠） |

## Tiling 业务语义（Tiling 侧）

**切分策略**: ELEWISE 按元素均分（512 元素对齐，4KB/核最小工作量）；AR 族按行（rows=a1Size，行独立保确定性）；ARA 按 [A1,A0-tile] 工作单元（tilesTotal=a1Size*a0Outer）；MULTI_SEG 按最外保留维 dim0（group） | **Buffer策略**: 全模板 DB=2 双缓冲；各 buffer 尺寸由 UB 预算不等式运行时求解（见 Buffer 规划），无静态阈值
**TilingKey 轴**: partition（axis 开关）+ mode（子模板）——经 ASCENDC_TPL_UI_LIST 值列表索引编码（FastEncodeTilingKeyDirect）

### 校验策略
| 校验条件 | 位置(文件:行) | 数学不变量 |
|---------|-------------|-----------|
| xDtype ∈ {DT_FLOAT16, DT_FLOAT} | tiling.cpp:116-118 | dtype_policy: same_as_first_input，仅 fp16/fp32 无 bf16 |
| yDtype == xDtype | tiling.cpp:121-122 | 一进一出同 dtype |
| rank ∈ [1, 8] | tiling.cpp:776-779 | spec shape_constraints: 1<=rank(x)<=8 |
| axis 解析后 ∈ [0, rank)（负轴 +rank 折叠，越界拒绝） | tiling.cpp:141-152 | 归约轴必须落在秩内（attribute_value_out_of_range 公共错误契约） |
| axis 等价去重（sort+unique） | tiling.cpp:157-158 | 匹配 canndev list(set(axis)) 行为（非公开承诺） |
| eps 无任何值域校验（红线） | tiling.cpp:162 | spec attributes.eps.semantics: verbatim 透传 |
| coreNum != 0 / ubSize != 0 | tiling.cpp:105/107 | 平台信息有效性 |
| GetTilingData<T>() 非空 | 各 Fill* 函数 | TilingData 容器可用 |
| InferShape 空指针 | infershape.cpp:32/34/54 | 上下文参数有效性 |

### 切分变量语义
| 变量 | 公式 | 业务含义 |
|------|------|---------|
| coreNumUsed(ELEWISE) | min(CeilDiv(totalNum*bits, 32Kbit), coreNum)，下限 1 | 按量分配核数（4KB/核最小工作量） |
| blockFormer | CeilAlign(CeilDiv(totalNum, coreNumUsed), 512) | 每核基准元素数（512 对齐） |
| blockNum/blockTail | CeilDiv(totalNum, blockFormer) / totalNum-(blockNum-1)*blockFormer | 虚拟块数 / 尾块元素数 |
| ubFormer | FloorAlign((ubSize-8KB)*8/(4*bits), 256B/(bits/8))，下限取对齐粒度 | UB 单 tile 元素数（in×2+out×2 四实例分摊） |
| blockFactor | max(CeilDiv(rows, coreNum), 1) | 每核工作单元数（行/tile/group 通用） |
| usedCoreNum | CeilDiv(rows, blockFactor) | 实际使用核数（=SetBlockDim） |
| tailCoreTiles | rows-(usedCoreNum-1)*blockFactor | 尾核工作单元数 |
| ubFactorN(AR_FULLLOAD) | SolveArFullLoadRows: 最大 U 满足 (4es+4)·U·C2VL + CeilAlign(U,64)·4 + ReduceBuf(U·C2VL) ≤ ubBudget | 常驻行批大小（整行 UB 驻留） |
| chunkCols(AR_SPLIT_D) | FloorAlign((ubBudget-4096-36)/(4es+4), 8)，min(rSize) | 列 chunk 宽度 |
| tileA0Len(ARA) | SolveAraTileCols: FloorAlign((ubBudget-4096)/(4es+8), 8)，min(a0Size) | A0 方向 tile 列数（三约束保守替身） |
| rChunkMax(ARA) | 两步式: R_ub 预算解 + 精确 ReduceBuf 复验递减；clamp min(rSize, 255, R_ub) | 每批 R 行上界（repeatTimes≤255） |
| alignedAcc(MS) | 递归 32B-padded 物理布局宽（CeilAlign(extent,8) 起底） | 累加器物理槽位数（accBuf/denBuf 宽） |
| WS_SYS_SIZE | 0 | 全归约在片上完成，无 workspace |

### TilingKey 语义
| 轴 | 取值 | 业务含义 |
|----|------|---------|
| partition | 0/1 | 编译期 paradigm 路由：axis==[]（含默认 {}）vs 非空 |
| mode | 0-5 | 子模板路由：EMPTY/ELEWISE/AR_FULLLOAD/AR_SPLIT_D/ARA_STRIDED/MULTI_SEG（dtype 不进 Key，经 binary.json 双变体） |

## 变量溯源

| 变量 | 声明(文件:行) | 初始化(文件:行) | 校验(文件:行) | 来源类型 |
|------|-------------|----------------|-------------|---------|
| eps_ | 各模板类成员 float（elewise.h:194 等） | Init: tiling_->eps（elewise.h:65 等） | 无（Host 红线不校验，tiling.cpp:162） | TilingData传递 |
| usedCoreNum_ | 各模板类成员（elewise.h:188 等） | Init: tiling_->usedCoreNum | Host: blockNum/CeilDiv 派生 ≥1（tiling.cpp:336/407） | TilingData传递 |
| coreIdx_ | 各模板类成员 uint32_t（elewise.h:187 等） | Init: GetBlockIdx() | kernel 侧 core crop 比较（elewise.h:68 等） | 硬件配置 |
| blockFormer_/ubFormer_/blockFactor_/chunkCols_/rChunk_/tileA0Len_ 等 | 各模板类成员 int64_t | Init: tilingData 字段 | Host UB 不等式求解保证 ≥1 / ≤rSize | TilingData传递 |
| V_LENGTH/FLOAT_NUM_BLOCK 等常量 | constexpr（common.h:50-62） | 编译期 | — | 编译期常量（架构常量） |
| xGm_/yGm_ | GlobalTensor<T_X> 成员 | Init: SetGlobalBuffer(base + 核偏移) | 偏移由 blockFactor×coreIdx 保证在界内 | 外部输入(GM 地址)+Tiling |
| alignedAcc_/accStrides_ | multi_seg.h:578-581 | Init: tiling 字段（Host FillMultiSegTiling Step2 计算，8 倍数保证） | Host 递推构造，物理布局 32B 对齐 | TilingData传递 |
| dataType/dataFormat | def.cpp:29-30 静态 vector | 编译期 | — | 编译期常量 |

> 来源类型判定：TilingData 传递 → Host 已校验/求解；GetBlockIdx/平台 API → 硬件保证；constexpr → 编译期固定；GM 地址 → 框架传入。

## 函数清单

> 完整函数列表，供通用检视子 agent 快速定位目标代码。

| 函数 | 签名 | 行范围 | 角色 |
|------|------|--------|------|
| l2_normalize | `template<uint32_t partition, uint32_t mode> __global__ __aicore__ void l2_normalize(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)` | l2_normalize.cpp:38-74 | Kernel 入口（编译期分发） |
| GetVRegSize | `__aicore__ inline constexpr uint32_t GetVRegSize()` | regbase_common.h:40-47 | 辅助（VL 宽度选择） |
| Min<T> | `template<typename T> __aicore__ inline T Min(T, T)` | regbase_common.h:81-84 | 辅助 |
| LoadAndCast<T> | `template<typename T> __aicore__ inline void LoadAndCast(RegTensor<float>&, __local_mem__ T*, MaskReg&, uint32_t)` | regbase_common.h:88-98 | 辅助（装载+升精度） |
| StoreY<T> | `template<typename T> __aicore__ inline void StoreY(__local_mem__ T*, uint32_t, RegTensor<float>&, MaskReg&)` | regbase_common.h:102-111 | 辅助（降精度+存储） |
| ComputeReduceBufSize | `__aicore__ inline uint64_t ComputeReduceBufSize(uint64_t)` | regbase_common.h:115-120 | 辅助（ReduceSum tmpBuf 尺寸公式） |
| ElewiseNorm::Init/Process/SubProcess/CopyIn/Compute/CopyOut | （见文件） | regbase_elewise.h:58/88/106/114/129/164 | 初始化/计算核心 |
| L2NormalizeEmpty::Init/Process | （见文件） | l2_normalize_empty.h:33/40 | no-op 兜底 |
| ArFullLoad::Init/Process/SubProcess/CopyIn/CopyOut | （见文件） | regbase_ar_full_load.h:57/93/109/177/193 | 初始化/计算核心 |
| ArSplitD::Init/Process/Pass1ComputeDenominator/Pass2NormalizeWrite/CopyInChunk/CopyOutChunk | （见文件） | regbase_ar_split_d.h:64/99/115/170/214/229 | 初始化/计算核心（两遍扫描） |
| AraStrided::Init/Process/ProcessTile/CopyIn/CopyOut/AlignUpT | （见文件） | regbase_ara_strided.h:67/108/124/273/289/303 | 初始化/计算核心 |
| MultiSeg::Init/Process/ProcessGroup/Traverse<kDim,kDivide>/InnermostAccumulate/CopyInTile/AccArBlock/AccAraTile/ComputeDenominator/InnermostDivide/DivArBlock/DivAraTile/CopyOutTile/MinT/AlignUpT | （见文件） | regbase_multi_seg.h:69/172/185/198/227/251/268/336/403/426/450/493/533/548/553 | 初始化/计算核心（嵌套递归） |
| L2Normalize::L2Normalize | `explicit L2Normalize(const char*)` | l2_normalize_def.cpp:34-44 | OpDef 注册 |
| InferShape4L2Normalize | `static ge::graphStatus (gert::InferShapeContext*)` | l2_normalize_infershape.cpp:28-38 | 回调（形状推导） |
| InferDataType4L2Normalize | `static graphStatus (gert::InferDataTypeContext*)` | l2_normalize_infershape.cpp:40-46 | 回调（dtype 推导） |
| InferShapeRange4L2Normalize | `static graphStatus (gert::InferShapeRangeContext*)` | l2_normalize_infershape.cpp:48-73 | 回调（shape range 透传） |
| GetPlatformInfo | `static ge::graphStatus (gert::TilingContext*, uint64_t&, int64_t&)` | l2_normalize_tiling.cpp:99-109 | 辅助（平台信息） |
| CheckDtype | `static ge::graphStatus (gert::TilingContext*, int64_t&)` | l2_normalize_tiling.cpp:111-125 | 辅助（dtype 校验） |
| ResolveAttrs | `static ge::graphStatus (gert::TilingContext*, int64_t, std::vector<int64_t>&, float&)` | l2_normalize_tiling.cpp:130-164 | 辅助（axis 归一+eps 透传） |
| CollapseDims | `static void (const gert::Shape&, const std::vector<int64_t>&, CollapsedInfo&)` | l2_normalize_tiling.cpp:170-249 | 辅助（A/R 维度折叠） |
| ComputeReduceBufSize(host) | `static int64_t (int64_t)` | l2_normalize_tiling.cpp:259-264 | 辅助（与 kernel 侧公式对齐） |
| SolveArFullLoadRows | `static int64_t (int64_t, int64_t, int64_t)` | l2_normalize_tiling.cpp:270-287 | 辅助（full-load 行预算） |
| SolveAraChunkMax | `static int64_t (int64_t, int64_t, int64_t, int64_t)` | l2_normalize_tiling.cpp:294-313 | 辅助（rChunkMax 两步式） |
| SolveAraTileCols | `static int64_t (int64_t, int64_t, int64_t)` | l2_normalize_tiling.cpp:318-324 | 辅助（A0 tile 列界） |
| FillElewiseTiling | `static ge::graphStatus (gert::TilingContext*, const gert::Shape&, int64_t, int64_t, int64_t, float)` | l2_normalize_tiling.cpp:326-367 | 计算核心（ELEWISE tiling） |
| FillEmptyTiling | `static ge::graphStatus (gert::TilingContext*, float)` | l2_normalize_tiling.cpp:369-382 | 计算核心（EMPTY tiling） |
| FillCommonReduceionFields | `static void (L2NormalizeReduceionTilingData*, const CollapsedInfo&, float, int64_t, int64_t, int64_t)` | l2_normalize_tiling.cpp:385-400 | 辅助（公共字段填充） |
| SplitRowsByCore | `static void (int64_t, int64_t, int64_t&, int64_t&, int64_t&)` | l2_normalize_tiling.cpp:403-409 | 辅助（工作单元分核） |
| FillArFullLoadTiling | `static ge::graphStatus (...)` | l2_normalize_tiling.cpp:411-444 | 计算核心（AR_FULLLOAD tiling） |
| FillArSplitDTiling | `static ge::graphStatus (...)` | l2_normalize_tiling.cpp:446-488 | 计算核心（AR_SPLIT_D tiling） |
| SolveAraTileParams | `static void (AraTileParams&, int64_t, int64_t, int64_t, int64_t)` | l2_normalize_tiling.cpp:500-511 | 辅助（ARA 参数块求解） |
| FillAraStridedTiling | `static ge::graphStatus (...)` | l2_normalize_tiling.cpp:513-553 | 计算核心（ARA_STRIDED tiling） |
| MsCostArBlock | `static int64_t (int64_t, int64_t, int64_t, int64_t)` | l2_normalize_tiling.cpp:559-574 | 辅助（MS AR 块 UB 成本模型） |
| MsCostAraTile | `static int64_t (int64_t, int64_t, int64_t, int64_t)` | l2_normalize_tiling.cpp:577-592 | 辅助（MS ARA 块 UB 成本模型） |
| FillMultiSegTiling | `static ge::graphStatus (...)` | l2_normalize_tiling.cpp:603-755 | 计算核心（MULTI_SEG tiling） |
| L2NormalizeTilingFunc | `static ge::graphStatus (gert::TilingContext*)` | l2_normalize_tiling.cpp:757-817 | Tiling 入口 |
| TilingParseForL2Normalize | `static ge::graphStatus (gert::TilingParseContext*)` | l2_normalize_tiling.cpp:819-829 | 回调（编译信息解析） |

## 调用关系图

| 函数 | 调用者 | 调用者计数 | 无外部调用者? | 重复调用链? |
|------|--------|-----------|--------------|------------|
| l2_normalize | 框架入口（ASCENDC_TPL 实例化） | 0（框架级） | 是,白名单:Kernel 入口(__global__ __aicore__) | — |
| ElewiseNorm::Init/Process | l2_normalize.cpp:46-47 | 1 | 否 | — |
| L2NormalizeEmpty::Init/Process | l2_normalize.cpp:54-55 | 1 | 否 | — |
| ArFullLoad::Init/Process | l2_normalize.cpp:58-59 | 1 | 否 | — |
| ArSplitD::Init/Process | l2_normalize.cpp:61-62 | 1 | 否 | — |
| AraStrided::Init/Process | l2_normalize.cpp:66-67 | 1 | 否 | — |
| MultiSeg::Init/Process | l2_normalize.cpp:69-70 | 1 | 否 | — |
| ElewiseNorm::SubProcess | Process(elewise.h:96/101) | 2 | 否 | 全量 tile 循环 + 尾 tile 各一次（运行期循环，非兄弟分支） | |
| ElewiseNorm::CopyIn/Compute/CopyOut | SubProcess(elewise.h:108-110) | 各 1 | 否 | — |
| ArFullLoad::SubProcess/CopyIn/CopyOut | Process(full_load.h:103)/SubProcess(111/174) | 各 1 | 否 | — |
| ArSplitD::Pass1/Pass2 | Process(split_d.h:108-109) | 各 1 | 否 | — |
| ArSplitD::CopyInChunk/CopyOutChunk | Pass1(128)/Pass2(179/209) | 3 | 否 | Pass1/Pass2 各调 CopyInChunk（两遍扫描设计） |
| AraStrided::ProcessTile | Process(ara_strided.h:118) | 1 | 否 | — |
| AraStrided::CopyIn/CopyOut | ProcessTile(154/237/266) | CopyIn 2 处(PassA 154 / PassB 237) | 否 | Pass A/B 各调一次（row-split 形态；full-load 跳过 Pass B 重读） |
| MultiSeg::ProcessGroup | Process(multi_seg.h:178) | 1 | 否 | — |
| MultiSeg::Traverse | ProcessGroup(190/192) + 自递归(214/220) | 4 | 否 | accumulate/divide 两遍各一次 + 2 处自递归 |
| MultiSeg::InnermostAccumulate/InnermostDivide | Traverse(203/205) | 各 1 | 否 | — |
| MultiSeg::AccArBlock/AccAraTile | InnermostAccumulate(235/245) | 各 1 | 否 | — |
| MultiSeg::DivArBlock/DivAraTile | InnermostDivide(433/441) | 各 1 | 否 | — |
| MultiSeg::CopyInTile | AccArBlock(270)/AccAraTile(338)/DivArBlock(452)/DivAraTile(495) | 4 | 否 | 4 个块函数各一次（对称设计） |
| MultiSeg::CopyOutTile | DivArBlock(487)/DivAraTile(530) | 2 | 否 | — |
| MultiSeg::ComputeDenominator | ProcessGroup(191) | 1 | 否 | — |
| Min/LoadAndCast/StoreY/ComputeReduceBufSize(common) | 各计算模板多处 | 多 | 否 | — |
| L2NormalizeTilingFunc | IMPL_OP_OPTILING 注册(tiling.cpp:832) | 0（框架回调） | 是,白名单:宏注册(IMPL_OP_OPTILING) | — |
| TilingParseForL2Normalize | IMPL_OP_OPTILING 注册(tiling.cpp:833) | 0（框架回调） | 是,白名单:宏注册(IMPL_OP_OPTILING) | — |
| GetPlatformInfo/CheckDtype/ResolveAttrs/CollapseDims | L2NormalizeTilingFunc(762/768/783/791) | 各 1 | 否 | — |
| FillEmptyTiling/FillElewiseTiling/FillArFullLoadTiling/FillArSplitDTiling/FillAraStridedTiling/FillMultiSegTiling | L2NormalizeTilingFunc(796/800/807/809/813/816) | 各 1 | 否 | 优先级表互斥分支，每分支恰好一次 |
| FillCommonReduceionFields/SplitRowsByCore | FillArFullLoad/ArSplitD/AraStrided/MultiSeg(423/468/531/723 与 418/463/526/718) | 各 4 | 否 | 4 个 Fill* 各调一次（对称复用） |
| SolveArFullLoadRows | L2NormalizeTilingFunc(805) | 1 | 否 | — |
| SolveAraTileCols/SolveAraChunkMax | SolveAraTileParams(502/509) | 各 1 | 否 | — |
| SolveAraTileParams | FillAraStridedTiling(520) | 1 | 否 | — |
| MsCostArBlock/MsCostAraTile | FillMultiSegTiling(672/676/698/704) | 2/2 | 否 | AR 路径 cols/rows 求解各一次；ARA 路径 tileA0/rChunk 各一次 |
| host ComputeReduceBufSize | SolveArFullLoadRows/SolveAraChunkMax/MsCost*（280/305/572/590） | 4 | 否 | — |
| InferShape4L2Normalize/InferDataType4/InferShapeRange4 | IMPL_OP_INFERSHAPE 注册(infershape.cpp:75-78) | 0（框架回调） | 是,白名单:宏注册(IMPL_OP_INFERSHAPE) | — |
| L2Normalize(OpDef ctor) | OP_ADD(def.cpp:47) | 0（框架注册） | 是,白名单:宏注册(OP_ADD) | — |

## API 调用索引

> 所有 AscendC API 调用及其位置，供通用检视子 agent 直接定位到行。（kernel 侧，按文件）

| API | 行号 | 上下文 |
|-----|------|--------|
| KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY) | l2_normalize.cpp:41 | 声明纯 AIV 任务 |
| REGISTER_NONE_TILING / GET_TILING_DATA_WITH_STRUCT | l2_normalize.cpp:42/44/49 | 双 struct 分区取数 |
| DataCopyPad | elewise.h:124/174、full_load.h:189/203、split_d.h:224/239、ara_strided.h:283/298、multi_seg.h:261/542 | GM↔UB（blockLen=有效字节，rightPadding 补零） |
| DataCopy(RegTensor←UB) | common.h:92/95、full_load.h:138/158/165/197/221、split_d.h:148/194/197、ara_strided.h:171/197-200/221/224/255、multi_seg.h:303/324-327/371/392-395/417/420/468/514 | UB→寄存器 / 寄存器→UB |
| DataCopy<T, LoadDist::DIST_UNPACK_B16> | common.h:95 | fp16 解包装载 |
| DataCopy<T, StoreDist::DIST_PACK_B32> | common.h:109 | fp16 打包存储 |
| DataCopy<float, LoadDist::DIST_BRC_B32> | full_load.h:158、split_d.h:194、multi_seg.h:468 | 行标量广播到全 lane |
| Cast<float, T, castTraitB162B32> | common.h:96 | fp16→fp32 升精度（ZEROING） |
| Cast<T, float, castTraitB322B16> | common.h:108 | fp32→fp16 降精度（CAST_RINT） |
| Mul | elewise.h:151、full_load.h:137、split_d.h:147、ara_strided.h:170、multi_seg.h:302/370 | sq = x*x |
| Maxs | elewise.h:152、full_load.h:159、split_d.h:195、ara_strided.h:222、multi_seg.h:418 | max(s, eps)（RED LINE 先于 Sqrt） |
| Sqrt | elewise.h:153、full_load.h:160、split_d.h:196、ara_strided.h:223、multi_seg.h:419 | sqrt after floor |
| Div | elewise.h:154、full_load.h:166、split_d.h:203、ara_strided.h:258、multi_seg.h:476/519 | y = x / den |
| Add | ara_strided.h:199、multi_seg.h:326/394 | 跨批/跨段部分和合并 |
| ReduceSum<float, Pattern::Reduce::AR, true> | full_load.h:147、multi_seg.h:311 | 行归约（显式 sharedTmpBuffer 重载） |
| ReduceSum<float, Pattern::Reduce::RA, true> | ara_strided.h:182/189、multi_seg.h:379 | 列归约（srcShape[1]=32B 对齐宽） |
| ReduceSum<float>（Level 2 1D） | split_d.h:154 | chunk 内一维求和（count=有效长度） |
| UpdateMask | elewise.h:149、full_load.h:135/164、split_d.h:145/201、ara_strided.h:168/196/218/253、multi_seg.h:298/323/366/391/416/472/513 | 滑动掩码（POST_UPDATE 自动递减） |
| CreateMask<float, MaskPattern::ALL> | full_load.h:157、split_d.h:190 | 全 1 掩码（标量广播路径） |
| Duplicate | full_load.h:119、split_d.h:132、ara_strided.h:146/161、multi_seg.h:189/283/350/351 | 归约源/累加器预清零 |
| SetFlag<HardEvent::V_S> / WaitFlag<HardEvent::V_S> | split_d.h:157/158 | VF 写 chunkResult → 标量读同步 |
| SetFlag<HardEvent::S_V> / WaitFlag<HardEvent::S_V> | split_d.h:165/166 | 标量写 rowAcc → VF 广播读同步 |
| GetValue / SetValue | split_d.h:159/164 | 标量读写（rowAcc / chunkResult） |
| AllocTensor / FreeTensor | 各模板 CopyIn/Compute/CopyOut | 队列实例分配/释放 |
| EnQue / DeQue | 各模板 CopyIn/Compute/CopyOut | MTE↔Vector 同步 |
| InitBuffer | elewise.h:84-85、full_load.h:85-90、split_d.h:91-96、ara_strided.h:100-105、multi_seg.h:153-169 | TQue/TBuf UB 分配 |
| SetGlobalBuffer | 各模板 Init | GM 基址 + 核偏移 |
| GetBlockIdx | 各模板 Init | 核号 |

## 常量清单

> 编译期常量及其值，供通用检视子 agent 校验类型安全和溢出。

| 常量 | 值 | 位置(行) | 用途 |
|------|-----|---------|------|
| V_LENGTH | GetVRegSize()/4 = 64（arch310 取 VECTOR_REG_WIDTH=256B） | regbase_common.h:50 | fp32 lanes 每向量寄存器 |
| FLOAT_NUM_BLOCK | 8 | regbase_common.h:51 | fp32 32B 块元素数 |
| HALF_NUM_BLOCK | 16 | regbase_common.h:52 | fp16 32B 块元素数 |
| FLOAT_NUM_2VL | 128 | regbase_common.h:53 | AR 行 2VL 对齐（ReduceSum AR） |
| DB_NUM / DEPTH_TWO | 2 | regbase_common.h:54-55 | 双缓冲 |
| CHUNK_RESULT_BYTES / TMP_SUM_BYTES | 32 | regbase_common.h:57-58 | Level2 归约结果/行分母标量槽（32B TBuf 粒度） |
| VREG_SLACK_BYTES | 256 | regbase_common.h:62 | 队列实例尾载余量（一个全寄存器） |
| MS_MAX_DIMS | 9 | regbase_multi_seg.h:59 | shape/strides 容量 |
| MS_RA_REPEAT_LIMIT | 255 | regbase_multi_seg.h:60 | repeatTimes 上限（uint8） |
| MS_AR_ROWS_LIMIT | 65535 | regbase_multi_seg.h:61 | AR 行批 uint16 循环上限 |
| MS_ACC_ALIGN_SLOTS | 8 | regbase_multi_seg.h:62 | 累加器 32B padding 粒度（fp32 槽） |
| L2_NORMALIZE_TPL_PARTITION_* | 0 / 1 | l2_normalize_tiling_key.h:35-36 | partition 轴值 |
| L2_NORMALIZE_TPL_MODE_* | 0/1/2/3/4/5 | l2_normalize_tiling_key.h:39-44 | mode 轴值（EMPTY…MULTI_SEG） |
| RANK_MIN / RANK_MAX | 1 / 8 | l2_normalize_tiling.cpp:53-54 | rank 校验界 |
| MIN_TILING_BITS | 4*1024*8 | l2_normalize_tiling.cpp:55 | 每核 4KB 最小工作量（bit） |
| ELEM_ALIGN_FACTOR | 512 | l2_normalize_tiling.cpp:56 | elewise 每核元素对齐 |
| BUFFER_NUM_ELEWISE | 4 | l2_normalize_tiling.cpp:57 | in×2+out×2 实例数 |
| ELEWISE_ALIGN_BYTES | 256 | l2_normalize_tiling.cpp:58 | ubFormer 256B 下对齐粒度 |
| FLOAT_BYTE | 4 | l2_normalize_tiling.cpp:59 | fp32 字节 |
| FP32_BLOCK / FP16_BLOCK | 8 / 16 | l2_normalize_tiling.cpp:60-61 | dtype 32B 块元素数（与 kernel 侧一致） |
| UB_RESERVED | 8*1024 | l2_normalize_tiling.cpp:62 | TQue/TBuf 对齐+调度余量（含 VREG_SLACK） |
| AR_ROW_ALIGN_2VL | 128 | l2_normalize_tiling.cpp:65 | AR 行对齐（架构常量） |
| VL_FP32 | 64 | l2_normalize_tiling.cpp:66 | 与 kernel V_LENGTH 对齐 |
| REDUCE_TMPBUF_MIN | 4096 | l2_normalize_tiling.cpp:67 | ReduceSum tmpBuf 下限 |
| ARA_REPEAT_MAX | 255 | l2_normalize_tiling.cpp:68 | repeatTimes 界 |
| MS_AR_ROWS_LIMIT(host) | 65535 | l2_normalize_tiling.cpp:69 | 与 kernel 侧一致 |
| WS_SYS_SIZE | 0 | l2_normalize_tiling.cpp:70 | 无 workspace |
| COLLAPSE_CAP | 9 | l2_normalize_tiling.cpp:83 | 折叠序列容量 |
| INPUT_X_IDX / OUTPUT_Y_IDX | 0 / 0 | l2_normalize_infershape.cpp:25-26、tiling.cpp:49-50 | 端口索引 |
| ATTR_AXIS_IDX / ATTR_EPS_IDX | 0 / 1 | l2_normalize_tiling.cpp:51-52 | 属性索引 |
| castTraitB162B32 / castTraitB322B16 | trait 结构 | regbase_common.h:65-78 | 升/降精度 Cast 特征（ZEROING / CAST_RINT） |

## 跨文件防御摘要

> 以下发现来自 Step 4 的跨文件追踪，供后续通用检视子 agent 直接利用，避免重复 grep。

| 关联文件 | 关键发现 | 位置(文件:行) | 影响范围 |
|---------|---------|-------------|---------|
| op_kernel/arch35/l2_normalize_tiling_data.h | 两个 plain struct（Elewise 12 字段 / Reduceion 30+ 字段）为 Host↔Kernel 共享真值源；Host tiling.cpp 直接 include（跨侧同一定义） | tiling_data.h:35-92、tiling.cpp:36 | 全部 TilingData 字段一致性 |
| op_kernel/arch35/l2_normalize_tiling_key.h | TPL 宏值（partition/mode 0-5）双侧共用；ASCENDC_TPL_ARGS_DECL/SEL 定义 6 个合法组合；legacy TILING_KEY_IS/BEGIN_TILING_DATA_DEF 全仓禁用 | tiling_key.h:35-85、tiling.cpp:37/73-80 | 编译期分发与 Host SEL_PARAM 配对 |
| op_host/arch35/l2_normalize_tiling.cpp | eps verbatim 无校验（红线 tiling.cpp:162）；axis 越界拒绝（141-152）；rank [1,8]（776-779）；dtype 白名单（116-118）；核数/UB 运行时查询无硬编码（104/106） | tiling.cpp | Kernel 全部入参的上游保障 |
| op_host/arch35/l2_normalize_tiling.cpp | host ComputeReduceBufSize 与 kernel 侧公式逐字对齐（issue_20260903_reduce-tmpbuf-formula_01：host 采纳 DESIGN 公式，消除 8x 过预留与 (8192,12288] 提前路由） | tiling.cpp:259-264 ↔ regbase_common.h:115-120 | AR/ARA/MS 的 tmpBuf 预算与模式路由阈值 |
| op_kernel/arch35/l2_normalize_regbase_common.h | VREG_SLACK_BYTES=256 队列实例余量由 host UB_RESERVED=8KB 覆盖；fp16 中间量全程寄存器不落 UB | regbase_common.h:59-62、82-85 | UB 预算公式两侧对齐 |
| op_kernel/arch35/l2_normalize_regbase_multi_seg.h | DAV_3510 RV_VLD/RV_VST 32B 硬约束五对策（accStrides 32B padded 布局 / 批次收敛 8 倍数 / padding 槽保零 / DIST_BRC_B32 容忍 4B） | multi_seg.h:19-30/117-146 | MULTI_SEG 正确性 |
| op_host/l2_normalize_def.cpp | 仅 ascend950 单 AICore config；DynamicShapeSupportFlag(true)+DynamicCompileStaticFlag(true)，dynamic rank 不承诺；kernel 经 arch35 目录隔离 | def.cpp:41-43 | 支持域边界 |
| op_host/l2_normalize_infershape.cpp | y 一进一出透传（shape/dtype/shape-range）；空指针防御 OP_CHECK_NULL_WITH_CONTEXT | infershape.cpp:32-72 | 图编译期形状 |
| tests/ut/op_host/arch35/test_l2_normalize_tiling.cpp（范围外） | UT 引用同 tiling_data.h/tiling_key.h | test:55-56 | 侧别字段同步有测试看护 |

## TilingData 值域溯源

> 每个 Kernel 侧使用的 TilingData 字段，追溯其在 Host 侧 Tiling 代码（op_host/arch35/l2_normalize_tiling.cpp）中的计算公式和输入来源。

| TilingData 字段 | Host 侧计算(文件:行) | 公式 | 输入参数 | 约束 |
|---------------|---------------------|------|---------|------|
| ElewiseT.eps | tiling.cpp:162→348 | `eps = epsAttr ?: 1e-4f` | attr | 无校验（红线） |
| ElewiseT.usedCoreNum | tiling.cpp:336→349 | `= blockNum = CeilDiv(totalNum, blockFormer)` | totalNum, blockFormer | ≥1；kernel 用作核裁剪界 |
| ElewiseT.totalNum | tiling.cpp:329→350 | `= xShape.GetShapeSize()` | shape | >0（==0 走 EMPTY） |
| ElewiseT.blockFormer | tiling.cpp:335→351 | `CeilAlign(CeilDiv(totalNum, coreNumUsed), 512)`，coreNumUsed=min(CeilDiv(totalNum*bits, 32Kbit), coreNum) | shape, dtypeBits, coreNum | ≥512 的 512 倍数 |
| ElewiseT.blockNum / blockTail | tiling.cpp:336-337→352-353 | `CeilDiv(totalNum, blockFormer)` / `totalNum-(blockNum-1)*blockFormer` | 同上 | blockTail ∈ (0, blockFormer] |
| ElewiseT.ubFormer | tiling.cpp:341-343→354 | `FloorAlign((ubSize-8KB)*8/(4*bits), 256B/(bits/8))`，下限=对齐粒度 | ubSize, dtypeBits | fp32 64 倍数 / fp16 128 倍数 |
| ElewiseT.ubLoop/Tail×4 | tiling.cpp:355-358 | `blockFormer/ubFormer`、`%ubFormer`、同 tailBlock | blockFormer/ubFormer/blockTail | 商余配对，kernel 尾 tile 掩码覆盖 |
| Reduce.eps / usedCoreNum | tiling.cpp:385-389（FillCommonReduceionFields） | eps 透传；usedCoreNum=CeilDiv(rows, blockFactor) | — | ≥1 |
| Reduce.shape[9]/strides[9]/segCount/a1Size/rSize/a0Size | tiling.cpp:390-397 ← CollapseDims(170-249) | 维度折叠（size-1 A 剔除、同型合并、行主序 stride）；首 R 段分解 | xShape, axisList | dimNum ≤ 9；segCount ≥ 1 |
| Reduce.blockFactor / tailCoreTiles | tiling.cpp:398-399 ← SplitRowsByCore(403-409) | `max(CeilDiv(rows, coreNum),1)` / `rows-(usedCoreNum-1)*blockFactor` | rows, coreNum | kernel: 尾核 calcRowNum = tailCoreTiles |
| Reduce.tilesTotal | AR: tiling.cpp:424/469 = a1Size；ARA: 532 = a1Size*a0Outer；MS: 724 = groupCount | 工作单元总数 | 折叠信息 | kernel ARA 遍历上界 |
| Reduce.colsAlign2VL | tiling.cpp:425/470/533 | `CeilAlign(rSize, 128)` | rSize | 128 倍数（ReduceSum AR 行对齐） |
| Reduce.ubFactorN | FULLLOAD: SolveArFullLoadRows(270-287)@805；SPLITD: 471 = 1；MS: 726 = rowsB 解 | 预算不等式 `(4es+4)·U·C + CeilAlign(U,64)·4 + ReduceBuf(U·C) ≤ ubSize-8KB` 递减求解 | es, colsAlign2VL, ubBudget | ≥1（==0 则路由 SPLIT_D）；MS 收敛 8 倍数 |
| Reduce.numChunks / chunkCols / lastChunkSize | tiling.cpp:454-458→472-474 | `chunkCols=FloorAlign((ubBudget-4096-36)/(4es+4), 8)` clamp [8, rSize]；numChunks=CeilDiv(rSize, chunkCols)；last=rSize-(n-1)*c | es, ubBudget, rSize | chunkCols 8 倍数；MS 路径 numChunks=0 |
| Reduce.tileA0Len | tiling.cpp:318-324→502→538 | `min(a0Size, FloorAlign((ubBudget-4096)/(4es+8), 8))`，下限 8 | a0Size, es, ubBudget | >0（kernel 侧 0→1 防御）；MS 8 倍数 |
| Reduce.alignedCols | tiling.cpp:507→539 | `CeilAlign(tileA0Len, fp32?8:16)` | tileA0Len, es | dtype 32B 块倍数 |
| Reduce.a0Outer | tiling.cpp:508→540 | `CeilDiv(a0Size, tileA0Len)` | 同上 | ≥1 |
| Reduce.rChunkMax | tiling.cpp:294-313→509→541 | 两步式：R_ub 预算解→精确 ReduceBuf 复验递减→`max(1, min(rSize, 255, R_ub))` | rSize, alignedCols, es | 1..255；MS 路径 0（kernel 0→1） |
| Reduce.rChunk | tiling.cpp:510→542 | `min(rSize, rChunkMax)` | 同上 | ==rSize ⇔ full-load 形态 |
| MS.dimCount | tiling.cpp:614→738 | `seq.size()`（R 引导时前置 A[1]） | 折叠信息 | ≤9；严格 A/R 交替、dim0=A |
| MS.endsWithA | tiling.cpp:615→739 | `!seq.back().second` | 同上 | 0/1 |
| MS.accTotal / alignedAcc / accStrides[9] | tiling.cpp:640-655→740-744 | 递推：最内 extent=`CeilAlign(shape,8)`，外层 A stride=内物理块宽（递归 8 倍数） | norm.shape | 全部 merge/den 起始槽 8 倍数（32B） |

## 芯片架构参数

> 约束 TilingData 值和 Kernel 行为的硬件参数。来自 Tiling 代码中的 platformInfo_ 或芯片规格。

| 参数 | 值 | 来源 | 影响范围 |
|------|-----|------|---------|
| coreNum(AIV) | 运行时查询 `PlatformAscendC::GetCoreNumAiv()` | tiling.cpp:104/826 | 全部模式 usedCoreNum 上限、SetBlockDim |
| ubSize(UB) | 运行时查询 `GetCoreMemSize(CoreMemType::UB)` | tiling.cpp:106/827 | 全部 Buffer 预算（ubBudget = ubSize - 8KB） |
| 向量寄存器宽 | 256B（arch310 取 VECTOR_REG_WIDTH） | regbase_common.h:40-47（`__CCE_AICORE__==310` 分支） | V_LENGTH=64、UpdateMask 粒度 |
| 32B 块对齐 | fp32 8 / fp16 16 元素 | regbase_common.h:51-52、tiling.cpp:60-61 | DataCopyPad 行落位、RV_VLD/RV_VST 硬约束 |
| AR 行 2VL 对齐 | 128 fp32 lanes | tiling.cpp:65、regbase_common.h:53 | ReduceSum AR srcShape[1] |
| repeatTimes 上限 | 255（uint8） | tiling.cpp:68、multi_seg.h:60 | rChunkMax clamp |
| uint16 循环上限 | 65535 | multi_seg.h:61、tiling.cpp:69 | AR 行批上限 |
| 任务类型 | AIV only | l2_normalize.cpp:41 | 无 AIC 协同/跨核同步 |

> 本算子核数与 UB 大小全部运行时查询，代码内无硬编码容量字面量（tiling_data.h:23-25 声明此约束），无需外部芯片规格表反查。

## 代码关联

**上游文件**:
| 文件路径 | 关联方式 | 依据 |
|----------|----------|------|
| kernel_tiling/kernel_tiling.h | include（框架） | l2_normalize.cpp:26 及各模板头 |
| kernel_operator.h / adv_api/reduce/reduce.h | include（框架 API） | l2_normalize.cpp:27、multi_seg.h:53 |
| ascendc/host_api/tiling/template_argument.h | include（ASCENDC_TPL 宏） | tiling_key.h:32 |
| register/op_def_registry.h、register/op_impl_registry.h、register/tilingdata_base.h | include（Host 注册框架） | def.cpp:26、infershape.cpp:20、tiling.h:19-20 |
| op_common/op_host/util/{math_util,platform_util}.h、error_util.h、op_common/log/log.h | include（Ops::Base 工具） | tiling.cpp:31-35 |
| op_kernel/arch35/l2_normalize_tiling_data.h + tiling_key.h | include（**跨侧共享**） | tiling.cpp:36-37（Host 直接引用 Kernel 侧定义） |

**下游文件**:
| 文件路径/API | 关联方式 | 依据 |
|----------|----------|------|
| AscendC Vector/Reg API（DataCopyPad/DataCopy/Cast/Mul/Maxs/Sqrt/Div/Add/ReduceSum/UpdateMask/Duplicate/SetFlag...） | API 依赖 | 见 API 调用索引 |
| 框架注册点（OP_ADD / IMPL_OP_INFERSHAPE / IMPL_OP_OPTILING / ASCENDC_TPL） | 注册依赖 | def.cpp:47、infershape.cpp:75、tiling.cpp:831 |
| tests/ut/op_host/arch35/test_l2_normalize_tiling.cpp（范围外） | UT 依赖 tiling_data/key 头 | test:55-56 |

## 高性能设计（仅 Kernel 侧）

**流水线模式**: 纯 Vector（AIV only）+ 异步双缓冲（DB=2）

**流水线设计**:
| 机制 | 状态 | 设计意图 |
|------|------|----------|
| EnQue/DeQue 同步 | 有（全部模板 inQueueX/outQueueY） | MTE 搬运与 VF 计算重叠 |
| Buffer 管理模式 | Double Buffer（DB_NUM=2，in+out 各 2 实例） | tile N 计算与 tile N+1 搬入并行 |
| V_S / S_V HardEvent | 有（仅 AR_SPLIT_D，EVENT_ID0） | VF 写→标量读 / 标量写→VF 读的顺序性 |
| 寄存器驻留复用 | 有 | ARA den 向量驻留 VF 寄存器按行复用（零物化广播）；AraStrided full-load xKeep 免二次搬入；ArFullLoad x 行跨 pass 驻留 |
| fp16 寄存器内升精度 | 有 | FP32 中间量不物化 UB（省一半 UB 流量） |

**切分策略**（需给出具体数值）:
| 维度 | 切分方式 | 每核处理量 | 切分粒度 |
|------|----------|-----------|---------|
| ELEWISE 多核 | 展平 1D 按元素均分 | blockFormer（512 对齐，≥4KB/核） | blockNum = CeilDiv(totalNum, blockFormer) 核 |
| ELEWISE UB | ubFormer 元素/tile（256B 下对齐；fp32 如 UB≈196KB 预算时 ≈ 12K 元素/tile/实例） | 4 实例(in2+out2)×ubFormer×es ≤ ubSize-8KB | 商余循环（ubLoop + ubTail 滑动掩码） |
| AR 多核 | 按 行（行独立，片上确定性累加） | blockFactor 行（尾核 tailCoreTiles） | usedCoreNum = CeilDiv(rows, blockFactor) |
| AR_FULLLOAD UB | ubFactorN 行/批（整行驻留，预算递减求解） | (4es+4)·U·C2VL+CeilAlign(U,64)·4+ReduceBuf ≤ ubBudget | rSize 整行 1 chunk |
| AR_SPLIT_D UB | chunkCols 元素/chunk（8 对齐），行方向 ubFactorN=1 | (4es+4)·C+4096+36 ≤ ubBudget | 两遍扫描 × numChunks |
| ARA 多核 | 按 [A1,A0-tile] 工作单元 | blockFactor tiles（尾核 tailCoreTiles） | tilesTotal = a1Size×a0Outer |
| ARA UB | rChunk 行 × tileA0Len 列 / tile | (rChunk·C+64)·(4es+4)+... ≤ ubBudget | rChunk≤255；tileA0Len 8 对齐 |
| MULTI_SEG 多核 | 按最外保留维 dim0（group） | blockFactor groups | groupCount = shape[0] |
| MULTI_SEG UB | rowBatchCap×colTileCap 内层块（8 收敛） | MsCostArBlock/MsCostAraTile 逐项镜像 kernel InitBuffer | AR 行≤65535、2VL 列；ARA repeat≤255 |

**Buffer 规划**:
| Buffer | 类型 | 大小(B) | 用途 |
|--------|------|------|------|
| Elewise inQueueX/outQueueY | TQue VECIN/VECOUT, DB=2 | 各 2×ubFormer×es | 原生 dtype tile |
| ArFullLoad inQueueX/outQueueY | TQue, DB=2 | 各 2×(ubFactorN×colsAlign2VL×es + 256 slack) | 行批驻留（含尾载余量） |
| ArFullLoad sqBuf | TBuf VECCALC | ubFactorN×colsAlign2VL×4 | fp32 平方和物化（ReduceSum 源） |
| ArFullLoad tmpSumBuf | TBuf VECCALC | AlignUp(ubFactorN,64)×4 | 行和结果 |
| ArFullLoad tmpBuf | TBuf VECCALC | ComputeReduceBufSize(U·C2VL)（≥4096） | ReduceSum AR sharedTmp |
| ArSplitD in/out | TQue, DB=2 | 各 2×(chunkCols×es + 256) | chunk 搬运（两遍复用） |
| ArSplitD sqBuf / chunkResultBuf / tmpSumBuf / tmpBuf | TBuf VECCALC | chunkCols×4 / 32 / 32 / ReduceBuf(chunkCols) | 平方物化 / Level2 结果槽 / rowAcc 槽 / sharedTmp |
| AraStrided in/out | TQue, DB=2 | 各 2×(rChunk×alignedColsMax + 64)×es | [rChunk, tileAligned] tile |
| AraStrided sqBuf / denBuf / tmpBuf | TBuf VECCALC | (rChunk×C+64)×4 / (C+64)×4 / ReduceBuf(rChunk×C) | 平方物化 / 列分母向量 / RA sharedTmp |
| MultiSeg in/out | TQue, DB=2 | 各 2×(rowBatchCap×xRowStrideMax×es + 256) | 内层块搬运 |
| MultiSeg sqBuf | TBuf VECCALC | rowBatchCap×sqColsMax×4 + 256 | 平方物化（AR 2VL / RA 32B 行距） |
| MultiSeg tmpSumBuf / partialBuf | TBuf VECCALC | (AlignUp(rows,64)+64)×4 / (partialCols+64)×4 | AR 行标量部分 / RA 列部分向量 |
| MultiSeg accBuf / denBuf | TBuf VECCALC | 各 (alignedAcc+64)×4 | 段累加器 / 分母（32B padded 列向量） |
| MultiSeg tmpBuf | TBuf VECCALC | ReduceBuf(rows×sqColsMax) | ReduceSum sharedTmp |

## 跨文件关系（多文件时填充）

> 追踪 file_input 中各文件之间的依赖关系，供通用检视子 agent 理解跨文件上下文。

| 关系类型 | 源文件 | 目标文件 | 内容 | 位置 |
|---------|--------|---------|------|------|
| include | l2_normalize.cpp | arch35/l2_normalize_tiling_key.h | ASCENDC_TPL DECL/SEL + partition/mode 宏 | l2_normalize.cpp:28 |
| include | l2_normalize.cpp | arch35/l2_normalize_tiling_data.h | 双 TilingData struct（供 GET_TILING_DATA_WITH_STRUCT） | l2_normalize.cpp:29 |
| include | l2_normalize.cpp | arch35/l2_normalize_regbase_common.h + 5 个计算模板 + empty.h | 6 模板类定义 | l2_normalize.cpp:30-36 |
| include | 5 个计算模板头 | l2_normalize_regbase_common.h | 共享常量/Cast trait/LoadAndCast/StoreY/ReduceBufSize | 各模板 :47/48/54/57 |
| include | regbase_common.h、l2_normalize_empty.h | l2_normalize_tiling_data.h | TilingData struct 定义 | common.h:26、empty.h:25 |
| include（跨侧） | op_host/arch35/l2_normalize_tiling.cpp | op_kernel/arch35/l2_normalize_tiling_data.h | Host 写入与 Kernel 读取共用同一 struct 定义（字段一致性单点保证） | tiling.cpp:36 |
| include（跨侧） | op_host/arch35/l2_normalize_tiling.cpp | op_kernel/arch35/l2_normalize_tiling_key.h | TPL 宏值（TPL_PARTITION/MODE_* 常量与 SEL 值列表配对） | tiling.cpp:37、73-80 |
| 数据流 | tiling.cpp（Fill*，GetTilingData<T>） | 各 kernel 模板（GET_TILING_DATA_WITH_STRUCT） | TilingData 字段赋值 → 使用（见「TilingData 值域溯源」全表） | 如 tiling.cpp:348-358 → elewise.h:61-65 |
| 数据流 | tiling.cpp ASCENDC_TPL_SEL_PARAM | l2_normalize.cpp if constexpr 分发 | partition/mode 运行时选择 → 编译期实例路由 | tiling.cpp:361/378/437/482/545/747 → l2_normalize.cpp:43-68 |
| 数据流 | tiling.cpp SetBlockDim | 各模板 GetBlockIdx/core crop | 核数 = usedCoreNum（blockDim） | tiling.cpp:360/436/481/544/746 → 各模板 Init |
| 共享常量 | regbase_common.h（FP32_BLOCK 等） | 全部计算模板 | dtype 块对齐/双缓冲/VL 常量 | regbase_common.h:50-62 |
| 共享常量 | tiling_key.h 宏 | tiling.cpp 常量别名、l2_normalize.cpp constexpr 别名（L2NormalizeTpl） | partition/mode 值双侧同源 | tiling_key.h:35-56 |
| 公式镜像 | tiling.cpp ComputeReduceBufSize | regbase_common.h ComputeReduceBufSize | tmpBuf 尺寸公式两侧逐字对齐（issue reduce-tmpbuf-formula） | tiling.cpp:259-264 ↔ regbase_common.h:115-120 |
| 公式镜像 | tiling.cpp MsCostArBlock/MsCostAraTile | multi_seg.h InitBuffer | MS UB 成本模型逐项镜像 kernel 分配 | tiling.cpp:559-592 ↔ multi_seg.h:152-169 |
| 函数调用 | l2_normalize.cpp | 6 模板类 Init/Process | 编译期分支各调用一次 | l2_normalize.cpp:46-71 |
| 注册关联 | def.cpp（OP_ADD "L2Normalize"） | infershape.cpp / tiling.cpp（IMPL_OP_INFERSHAPE/IMPL_OP_OPTILING） | 同名算子的定义/形状/切分三注册点 | def.cpp:47、infershape.cpp:75、tiling.cpp:831 |
