# 代码概要

算子: InplaceApplyKerasMomentum | 功能: Keras 动量优化器 inplace 双输出（var+accum）更新 | 侧别: 混合（Kernel + Tiling + Proto）

## 代码脉络

**入口**: `inplace_apply_keras_momentum` (extern "C" __global__ __aicore__) → 被框架 GE 编译系统按 opFile 路径驱动实例化调用 → 触发条件: DTYPE_VAR 宏编译期注入（FP32/FP16/BF16 三个 kernel 实例）

**数据流**:
GM(var/accum/grad/lr/momentum) → DataCopyPad → UB(FP32 VECIN 或 half VECIN→Cast→FP32 VECIN) → Muls/Sub/Add(Keras 公式 FP32 域) → DataCopyPad → GM(var_out/accum_out inplace)

**计算核心**: `Process()` → 循环语义: 遍历当前核负责的 blockLength_ 元素，每次处理 ubLength_ 个元素（尾部不足 ubLength_ 时处理剩余量）

**分支覆盖**:
| 分支条件 | 位置(文件:行) | 触发场景 | 处理逻辑 | 涉及 API |
|---------|-------------|---------|---------|----------|
| `blockIdx >= blockNum_` | op_kernel/...h:137 | 多余核（核数 > blockNum） | totalElements_=0, 直接 return | GetBlockIdx |
| `totalElements_ == 0` | op_kernel/...h:199 | 空 tensor (dim0=0) 或多余核 | Process 直接 return | - |
| `SCH_MODE == 0` (constexpr) | op_kernel/...h:226,308 | FP32 dtype | FP32 直算：DataCopyPad GM→UB FP32，计算后 DataCopyPad UB→GM | DataCopyPad, Muls, Sub, Add |
| `SCH_MODE == 1` (constexpr) | op_kernel/...h:237,312 | FP16/BF16 dtype | 升精度：DataCopyPad half→UB, Cast(CAST_NONE)→FP32, 计算, Cast(CAST_ROUND)→half, DataCopyPad→GM | DataCopyPad, Cast, Muls, Sub, Add |
| `useNesterov_ == 0` | op_kernel/...h:290 | 标准动量模式 | var_new = var + accum_new | Add |
| `useNesterov_ == 1` | op_kernel/...h:293 | Nesterov 动量模式 | var_new = var + momentum*accum_new - lr*grad（保存 lr*grad 到 nesterovBuf_） | Muls, Sub, Add |
| `isLastBlock` | op_kernel/...h:155 | 最后一个核 | blockLength_ = totalElements - blockOffset（非对齐尾部） | - |
| `i == loopCount - 1` | op_kernel/...h:205 | 当前核最后一个 tile | currentK = blockLength_ - ubLength_*i（尾部不足量） | - |
| `totalElements == 0` | op_host/...arch35.cpp:218 | Host 侧空 tensor | SetBlockDim(1), 直接返回 | SetBlockDim |

**关键变量流转**:
| 变量 | 来源 | 用途 | 流转路径 |
|------|------|------|----------|
| totalElements_ | TilingData | 总元素数 | Host tiling.cpp:230 → Kernel .h:129 → Process .h:199,203 |
| tileLength_ | TilingData | 单次 UB 处理量 | Host CalcUbTiling:138 → Kernel .h:130 → ubLength_ .h:159 |
| blockFormer_ | TilingData | 每核基础元素数 | Host CalcBlockTiling:156 → Kernel .h:131 → blockOffset .h:156 |
| blockNum_ | TilingData | 虚拟 block 数 | Host CalcBlockTiling:165 → Kernel .h:132 → 早退判断 .h:137 |
| useNesterov_ | TilingData | Nesterov 模式标志 | Host tiling.cpp:232 → Kernel .h:133 → ComputeAndCopyOut .h:290 |
| lrValue_ | GM GetValue | 学习率标量 | GM lr → GetValue .h:146 → Muls .h:286 |
| momentumValue_ | GM GetValue | 动量系数标量 | GM momentum → GetValue .h:151 → Muls .h:285,298 |
| blockLength_ | Init 计算 | 当前核元素数 | .h:157-158 → Process .h:203,205 |
| schMode | 编译期常量 | SCH_MODE 路由 | SchModeTrait<DTYPE_VAR>::value .cpp:42 → 模板参数 .cpp:43 |

**核心 API**: DataCopyPad, Cast, Muls, Sub, Add, PipeBarrier<PIPE_ALL/MTE2/MTE3>, GetValue, SetGlobalBuffer, InitBuffer, AllocTensor, EnQue, DeQue, FreeTensor, GetBlockIdx

**输出**: var_out GM + accum_out GM（双输出 inplace 写回） → 同步机制: VECIN EnQue/DeQue(MTE2↔V) + PipeBarrier<PIPE_ALL>(V→MTE3) + PipeBarrier<PIPE_MTE3>(MTE3 完成)

## 算子业务语义（Kernel 侧）

**数学运算**: 
- accum_new = momentum * accum - lr * grad
- 标准模式 (use_nesterov=0): var_new = var + accum_new
- Nesterov 模式 (use_nesterov=1): var_new = var + momentum * accum_new - lr * grad
- accum = accum_new (inplace 写回)
| **输入输出**: 5 输入 → 2 输出
  - 输入: var(变量), accum(动量状态), lr(标量FP32), grad(梯度), momentum(标量FP32)
  - 输出: var(inplace 更新), accum(inplace 更新)
**计算模式**: Mode 4 — Compile-Time Branch Dispatch (`if constexpr (SCH_MODE==0/1)` + 模板 uint32_t SCH_MODE 参数)；分支内为 Simple Vector Pipeline | **同步契约**: 
  - VECIN EnQue/DeQue → MTE2↔V 阶段交接（自动）
  - PipeBarrier<PIPE_ALL> → V→MTE3 手动同步（Compute 后 DataCopyPad 前）
  - PipeBarrier<PIPE_MTE2> → half buf 无 EnQue/DeQue 时 FreeTensor 前确保 MTE2 完成
  - PipeBarrier<PIPE_MTE3> → 确保 MTE3 写入完成后再 FreeTensor

### 分支业务含义
| 分支条件 | 位置(文件:行) | 业务含义 | 处理逻辑 |
|---------|-------------|---------|---------|
| SCH_MODE==0 | .h:226,308 | FP32 直算路径，无精度转换开销 | FP32 GM→UB→计算→GM |
| SCH_MODE==1 | .h:237,312 | FP16/BF16 升精度路径，避免低精度累加误差 | half GM→half UB→Cast→FP32 UB→计算→Cast→half UB→GM |
| useNesterov_==0 | .h:290 | 标准 Keras 动量 | var += accum_new |
| useNesterov_==1 | .h:293 | Nesterov 动量（前瞻更新） | var += momentum*accum_new - lr*grad |
| blockIdx>=blockNum_ | .h:137 | 多余核不工作（partition_constraint） | 早退 return |
| isLastBlock | .h:155 | 尾核处理非对齐剩余元素 | blockLength_=totalElements-blockOffset |
| i==loopCount-1 | .h:205 | 尾 tile 处理不足 ubLength_ 的元素 | currentK=blockLength_-ubLength_*i |

### 模板参数语义
| 参数 | 取值 | 业务含义 |
|------|------|---------|
| T | float / half / bfloat16 | 数据类型，由构建系统 DTYPE_VAR 宏注入，框架按 dtype 自动实例化 3 个 kernel |
| SCH_MODE | 0 / 1 | 计算路径：0=FP32 直算（4 buffer, 16 B/elem），1=FP16/BF16 升精度（10 buffer, 32 B/elem）。由 SchModeTrait<T>::value 编译期决定，与 dtype 强耦合 |

## Tiling 业务语义（Tiling 侧）

**切分策略**: 按元素均分（elementwise 优化器，任意轴可切） | **Buffer策略**: SCH_MODE=0 单缓冲(4 buf × 4B=16B/elem), SCH_MODE=1 half double buffer + FP32 单缓冲(10 buf ≈32B/elem)；UB 使用率 90%
**TilingKey 轴**: 无 TilingKey。SCH_MODE 与 dtype 强耦合（FP32→0, FP16/BF16→1），由 SchModeTrait<DTYPE_VAR>::value 编译期决定，不能正交切分。框架按 opFile 路径自动实例化 3 个 kernel。

### 校验策略
| 校验条件 | 位置(文件:行) | 数学不变量 |
|---------|-------------|-----------|
| `OP_CHECK_NULL_WITH_CONTEXT(platformInfoPtr)` | tiling_arch35.cpp:73 | 平台信息必须存在 |
| `GetCoreNumAiv()==0 → GetCoreNumAic()==0 → fallback 1` | tiling_arch35.cpp:76-82 | 核数非零保证 |
| `GetCoreMemSize(UB)==0 → fallback 192KB` | tiling_arch35.cpp:84-87 | UB 容量非零保证 |
| `OP_CHECK_NULL_WITH_CONTEXT(inputVar)` | tiling_arch35.cpp:96 | var 输入必须存在 |
| `OP_CHECK_IF(supportedDtypes.count(*dataType)==0)` | tiling_arch35.cpp:105 | dtype ∈ {FP32, FP16, BF16} |
| `OP_CHECK_NULL_WITH_CONTEXT(inputDesc)` | tiling_arch35.cpp:101 | 输入描述符必须存在 |
| `OP_CHECK_NULL_WITH_CONTEXT(useNesterovAttr)` | tiling_arch35.cpp:109 | use_nesterov 属性必须存在 |
| `OP_CHECK_NULL_WITH_CONTEXT(tiling)` | tiling_arch35.cpp:207 | TilingData 指针非空 |
| `memset_s(...) != EOK` | tiling_arch35.cpp:208-210 | TilingData 清零成功 |
| `OP_CHECK_NULL_WITH_CONTEXT(currentWorkspace)` | tiling_arch35.cpp:119 | workspace 指针非空 |

### 切分变量语义
| 变量 | 公式 | 业务含义 |
|------|------|---------|
| totalElements | varShape.GetShapeSize() | var tensor 总元素数（var/accum/grad shape 严格一致） |
| calcCoreNum | min(CeilDiv(totalElements*minDtypeBits, 32768), coreNum) | 实际计算核数（按最小 32768 bits/核 估算，不超过物理核数） |
| blockFormer | CeilAlign(CeilDiv(totalElements, calcCoreNum), 512) | 每核基础元素数（512 元素对齐）；若 > tileLength 则降级为 tileLength 的 512 对齐 |
| blockNum | CeilDiv(totalElements, blockFormer) | 虚拟 block 数 = blockDim |
| tileLength | (ubSize*90% / bufferDivisor) 向下对齐到 256B/minDtypeBits | 单次 UB 处理元素数 = ubFormer |
| ubLoopOfFormerBlock | CeilDiv(blockFormer, ubFormer) | 首 block UB 循环次数 |
| ubTailOfFormerBlock | blockFormer - (ubLoopOfFormerBlock-1)*ubFormer | 首 block 尾部元素数 |
| ubLoopOfTailBlock | CeilDiv(blockTail, ubFormer) | 尾 block UB 循环次数 |
| ubTailOfTailBlock | blockTail - (ubLoopOfTailBlock-1)*ubFormer | 尾 block 尾部元素数 |

### TilingKey 语义
| 轴 | 取值 | 业务含义 |
|----|------|---------|
| (无) | - | 不使用 TilingKey。SCH_MODE 编译期决定，use_nesterov 运行时通过 TilingData 传递 |

### Workspace 数学来源
- WS_SYS_SIZE = 0：纯 elementwise 优化器，无中间结果需存储，不需要 workspace

## 变量溯源

| 变量 | 声明(文件:行) | 初始化(文件:行) | 校验(文件:行) | 来源类型 |
|------|-------------|----------------|-------------|---------|
| totalElements_ | .h:109 (uint32_t) | .h:129 = tilingData->totalElements | Host tiling.cpp:230 (Host 计算赋值) | TilingData 传递 |
| tileLength_ | .h:110 (uint32_t) | .h:130 = tilingData->tileLength | Host CalcUbTiling:138 | TilingData 传递 |
| blockFormer_ | .h:111 (uint32_t) | .h:131 = tilingData->blockFormer | Host CalcBlockTiling:156 | TilingData 传递 |
| blockNum_ | .h:112 (uint32_t) | .h:132 = tilingData->blockNum | Host CalcBlockTiling:165 | TilingData 传递 |
| useNesterov_ | .h:115 (uint8_t) | .h:133 = tilingData->useNesterov | Host tiling.cpp:232, GetAttrs:108 | TilingData 传递 |
| lrValue_ | .h:113 (float) | .h:146 = lrGm.GetValue(0) | 未在源码中找到（Kernel 侧无校验） | 外部输入（GM scalar） |
| momentumValue_ | .h:114 (float) | .h:151 = momGm.GetValue(0) | 未在源码中找到（Kernel 侧无校验） | 外部输入（GM scalar） |
| blockLength_ | .h:116 (int64_t) | .h:157-158 = isLastBlock ? totalElements_-blockOffset : blockFormer_ | 未在源码中找到 | Init 计算 |
| ubLength_ | .h:117 (int64_t) | .h:159 = tileLength_ | 未在源码中找到 | TilingData 传递（间接） |
| schMode | .cpp:42 (constexpr uint32_t) | .cpp:42 = SchModeTrait<DTYPE_VAR>::value | 编译期固定 | 编译期常量 |
| varGM/accumGM/gradGM/varOutGM/accumOutGM | .h:88-92 (GlobalTensor<T>) | .h:162-166 SetGlobalBuffer | 未在源码中找到 | 外部输入（GM 地址） |

> 注：lrValue_/momentumValue_ 为外部 GM scalar 读取，Kernel 侧无校验。Host 侧 tiling.cpp 也未对 lr/momentum 的值域做校验（仅校验 dtype=FP32 via def.cpp）。

## 函数清单

> 完整函数列表，供检视子 Agent 快速定位目标代码。

| 函数 | 签名 | 行范围 | 角色 |
|------|------|--------|------|
| inplace_apply_keras_momentum | `extern "C" __global__ __aicore__ void(GM_ADDR var, ..., GM_ADDR tiling)` | .cpp:33-46 | 入口 |
| SchModeTrait<T>::value | `template<T> struct { static constexpr uint32_t value = 1; }` | .h:59-67 | 编译期 trait |
| InplaceApplyKerasMomentum() | `__aicore__ inline()` | .h:72 | 构造函数 |
| Init | `__aicore__ inline void(GM_ADDR var, ..., const TilingData*)` | .h:123-190 | 初始化 |
| Process | `__aicore__ inline void()` | .h:195-208 | 主循环 |
| ProcessTile | `__aicore__ inline void(int64_t progress, int64_t K)` | .h:210-215 | tile 处理 |
| CopyIn | `__aicore__ inline void(int64_t progress, int64_t K)` | .h:220-264 | 数据搬入 |
| ComputeAndCopyOut | `__aicore__ inline void(int64_t progress, int64_t K)` | .h:274-333 | 计算+写回 |
| GetPlatformInfo | `static ge::graphStatus(gert::TilingContext*, uint64_t* ubSize, int64_t* coreNum)` | tiling.cpp:70-89 | Host 平台查询 |
| EnsureNotScalar | `static inline const gert::Shape(const gert::Shape&)` | tiling.cpp:61-67 | Host 辅助 |
| GetShapeAttrsInfo | `static ge::graphStatus(gert::TilingContext*, int64_t*, ge::DataType*, uint8_t*)` | tiling.cpp:92-114 | Host shape/attr 查询 |
| GetWorkspaceSize | `static ge::graphStatus(gert::TilingContext*)` | tiling.cpp:116-122 | Host workspace |
| CalcUbTiling | `static void(TilingData*, uint64_t ubSize, uint32_t minDtypeBits, ge::DataType)` | tiling.cpp:125-143 | Host UB 切分 |
| CalcBlockTiling | `static void(TilingData*, int64_t totalElements, uint32_t minDtypeBits, int64_t coreNum)` | tiling.cpp:146-168 | Host 多核切分 |
| CalcUbLoopInfo | `static void(TilingData*, int64_t totalElements)` | tiling.cpp:171-181 | Host UB 循环信息 |
| InplaceApplyKerasMomentumTilingFunc | `static ge::graphStatus(gert::TilingContext*)` | tiling.cpp:188-248 | Host Tiling 入口 |
| TilingParseForInplaceApplyKerasMomentum | `static ge::graphStatus(gert::TilingParseContext*)` | tiling.cpp:250-253 | Host TilingParse（空实现） |
| InferShape4InplaceApplyKerasMomentum | `static ge::graphStatus(gert::InferShapeContext*)` | infershape.cpp:39-54 | Infershape |
| InferDataType4InplaceApplyKerasMomentum | `static graphStatus(gert::InferDataTypeContext*)` | infershape.cpp:56-62 | Inferdtype |

## API 调用索引

> 所有 AscendC API 调用及其位置，供检视子 Agent 直接定位到行。

### Kernel 侧 (op_kernel/arch35/inplace_apply_keras_momentum.h)
| API | 行号 | 上下文 |
|-----|------|--------|
| REGISTER_TILING_DEFAULT | .cpp:38 | 注册 TilingData 类型 |
| GET_TILING_DATA_WITH_STRUCT | .cpp:39 | 解析 tiling 到 tilingData 结构 |
| GetBlockIdx | .h:136 | 获取当前核 blockIdx |
| GlobalTensor::SetGlobalBuffer | .h:145,150 | lrGm/momGm 绑定 GM scalar |
| GlobalTensor::SetGlobalBuffer | .h:162-166 | var/accum/grad/varOut/accumOut GM 绑定（含 blockOffset 偏移） |
| GlobalTensor::GetValue | .h:146,151 | 读取 lr/momentum 标量值 |
| TPipe::InitBuffer | .h:176-179 | FP32 buffer: inVarBuf/inAccumBuf/inGradBuf(VECIN,N=1) + nesterovBuf_(VECCALC) |
| TPipe::InitBuffer | .h:184-188 | SCH_MODE=1 half buffer: inVarHalf/inAccumHalf/inGradHalf(VECIN,N=2) + outVarHalf/outAccumHalf(VECOUT,N=1) |
| TQue::AllocTensor | .h:228-230 | SCH_MODE=0: FP32 vL/aL/gL 分配 |
| TQue::AllocTensor | .h:239-241 | SCH_MODE=1: half vH/aH/gH 分配 |
| TQue::AllocTensor | .h:248-250 | SCH_MODE=1: FP32 vF/aF/gF 分配 |
| TQue::AllocTensor | .h:314-315 | SCH_MODE=1: outVarHalf/outAccumHalf 分配 |
| DataCopyPad | .h:231-233 | SCH_MODE=0: GM→UB FP32 (var/accum/grad) |
| DataCopyPad | .h:242-244 | SCH_MODE=1: GM→UB half (var/accum/grad) |
| PipeBarrier<PIPE_ALL> | .h:245 | SCH_MODE=1: DataCopyPad 后 Cast 前同步 |
| Cast (CAST_NONE) | .h:251-253 | SCH_MODE=1: half→FP32 升精度（位映射，无精度损失） |
| TQue::EnQue | .h:234-236,254-256 | VECIN 入队（MTE2→V 交接） |
| PipeBarrier<PIPE_MTE2> | .h:259 | SCH_MODE=1: half buf FreeTensor 前确保 MTE2 完成 |
| TQue::FreeTensor | .h:260-262 | SCH_MODE=1: half buf 释放 |
| TQue::DeQue | .h:277-279 | FP32 VECIN 出队 |
| Muls | .h:285 | accum = accum * momentum |
| Muls | .h:286 | grad = grad * lr |
| Sub | .h:287 | accum_new = accum*mom - grad*lr |
| Muls | .h:297 | Nesterov: savedGrad = grad_fp32 * 1.0 (保存 lr*grad) |
| Muls | .h:298 | Nesterov: grad = accum_new * momentum |
| Sub | .h:299 | Nesterov: nesterov_delta = mom*accum_new - lr*grad |
| Add | .h:292 | 标准模式: var_new = var + accum_new |
| Add | .h:300 | Nesterov: var_new = var + nesterov_delta |
| TBuf::Get | .h:296 | nesterovBuf_ 获取 LocalTensor |
| PipeBarrier<PIPE_ALL> | .h:304 | V→MTE3 手动同步 |
| DataCopyPad | .h:310-311 | SCH_MODE=0: UB→GM FP32 (var_out + accum_out) |
| Cast (CAST_ROUND) | .h:317-318 | SCH_MODE=1: FP32→half 降精度（四舍五入） |
| PipeBarrier<PIPE_ALL> | .h:319 | SCH_MODE=1: Cast 后 DataCopyPad 前同步 |
| DataCopyPad | .h:321-322 | SCH_MODE=1: half UB→GM (var_out + accum_out) |
| PipeBarrier<PIPE_MTE3> | .h:324 | SCH_MODE=1: MTE3 完成后 FreeTensor |
| TQue::FreeTensor | .h:325-326 | SCH_MODE=1: outVarHalf/outAccumHalf 释放 |
| PipeBarrier<PIPE_MTE3> | .h:329 | MTE3 完成后 FreeTensor FP32 |
| TQue::FreeTensor | .h:330-332 | FP32 VECIN 释放 |

### Host 侧 (op_host/arch35/inplace_apply_keras_momentum_tiling_arch35.cpp)
| API | 行号 | 上下文 |
|-----|------|--------|
| PlatformAscendC::GetCoreNumAiv | tiling.cpp:75 | 获取 AIV 核数 |
| PlatformAscendC::GetCoreNumAic | tiling.cpp:77 | AIV=0 时 fallback 获取 AIC 核数 |
| PlatformAscendC::GetCoreMemSize(UB) | tiling.cpp:83 | 获取 UB 容量 |
| OP_CHECK_NULL_WITH_CONTEXT | tiling.cpp:73,96,101,109,119,207 | 空指针校验 |
| OP_CHECK_IF | tiling.cpp:105,194,200,203,208 | 条件校验 |
| OP_LOGE/OP_LOGW/OP_LOGI/OP_LOGD | tiling.cpp:81,86,190,221,238 | 日志 |
| context->GetPlatformInfo | tiling.cpp:72 | 获取平台信息 |
| context->GetInputShape(0) | tiling.cpp:95 | 获取 var shape |
| context->GetInputDesc(0) | tiling.cpp:100 | 获取 var dtype |
| context->GetAttrs()->GetAttrPointer<bool>(1) | tiling.cpp:108 | 获取 use_nesterov 属性 |
| context->GetWorkspaceSizes(1) | tiling.cpp:118 | 获取 workspace 指针 |
| context->GetTilingData<T>() | tiling.cpp:206 | 获取 TilingData 指针 |
| context->SetBlockDim | tiling.cpp:220,234 | 设置核数 |
| memset_s | tiling.cpp:208 | TilingData 清零 |
| CeilAlign | tiling.cpp:156 | blockFormer 512 对齐 |
| CeilDiv | tiling.cpp:157,166,173,178 | 整除向上取整 |
| IMPL_OP_OPTILING | tiling.cpp:257 | 注册 Tiling 函数 |

### Proto/Def/Infershape 侧
| API | 行号 | 上下文 |
|-----|------|--------|
| REG_OP | proto.h:65 | GE IR 算子注册 |
| OpDef::Input/Output/Attr | def.cpp:30-75 | 算子 I/O/属性定义 |
| OP_ADD | def.cpp:89 | 注册 OpDef |
| IMPL_OP_INFERSHAPE | infershape.cpp:64 | 注册 Infershape |
| context->GetInputShape | infershape.cpp:41 | 获取 var 输入 shape |
| context->GetOutputShape | infershape.cpp:45,49 | 获取 var/accum 输出 shape |
| context->GetInputDataType | infershape.cpp:59 | 获取 var 输入 dtype |
| context->SetOutputDataType | infershape.cpp:59-60 | 设置 var/accum 输出 dtype |

## 常量清单

> 编译期常量及其值，供检视子 Agent 校验类型安全和溢出。

### Kernel 侧
| 常量 | 值 | 位置(行) | 用途 |
|------|-----|---------|------|
| SchModeTrait<T>::value (泛化) | 1 | .h:61 | FP16/BF16 默认升精度模式 |
| SchModeTrait<float>::value (特化) | 0 | .h:66 | FP32 直算模式 |

### Host 侧 (tiling_arch35.cpp)
| 常量 | 值 | 位置(行) | 用途 |
|------|-----|---------|------|
| WS_SYS_SIZE | 0U | tiling.cpp:44 | workspace 大小（无 workspace） |
| WORKSPACE_NUM | 1 | tiling.cpp:45 | workspace 数量 |
| ELEM_ALIGN_FACTOR | 512 | tiling.cpp:46 | blockFormer 元素对齐粒度 |
| UB_ALIGN_BITS | 256 * 8 = 2048 | tiling.cpp:47 | UB 对齐位数（256B） |
| DEFAULT_UB_SIZE | 192 * 1024 = 196608 | tiling.cpp:48 | UB 容量 fallback（192KB） |
| UB_USAGE_PERCENT | 90 | tiling.cpp:49 | UB 使用率上限（90%） |
| PERCENTAGE_BASE | 100 | tiling.cpp:50 | 百分比基数 |
| MIN_TILING_BITS | 32768 | tiling.cpp:51 | 每核最小 tiling 位数（决定 calcCoreNum） |
| FP32_DTYPE_SIZE | 4 | tiling.cpp:52 | FP32 单元素字节数 |
| HALF_DTYPE_SIZE | 2 | tiling.cpp:53 | FP16/BF16 单元素字节数 |
| FP32_UB_BYTES_PER_ELEM | 16 | tiling.cpp:56 | SCH_MODE=0: 4 buffer × 4B = 16 B/elem |
| HALF_UB_BYTES_PER_ELEM | 32 | tiling.cpp:57 | SCH_MODE=1: 10 buffer ≈ 32 B/elem |
| g_vec_1_shape | {1} | tiling.cpp:59 | scalar→1D shape 转换 |

### Infershape 侧
| 常量 | 值 | 位置(行) | 用途 |
|------|-----|---------|------|
| VAR_INDEX | 0 | infershape.cpp:36 | var 输入/输出索引 |
| ACCUM_INDEX | 1 | infershape.cpp:37 | accum 输出索引（V2 新增） |

## 跨文件防御摘要

> 以下发现来自 Step 4 的跨文件追踪，供后续检视子 Agent 直接利用，避免重复 grep。

| 关联文件 | 关键发现 | 位置(文件:行) | 影响范围 |
|---------|---------|-------------|---------|
| tiling_data.h | TilingData 结构定义 12 字段，但 Kernel 仅使用 5 个（totalElements/tileLength/blockFormer/blockNum/useNesterov） | tiling_data.h:28-41 | blockDim/ubFormer/ubLoopOf*/ubTailOf*/dtypeSize 在 Host 计算但 Kernel 未消费（Kernel 自行重算 loopCount） |
| tiling_key.h | 空文件，不使用 TilingKey | tiling_key.h:31-33 | SCH_MODE 编译期决定，Host 无需 SetTilingKey |
| tiling_arch35.cpp | lr/momentum 仅校验 dtype=FP32（def.cpp:44,55），未校验值域（如 lr>0, momentum∈[0,1]） | tiling.cpp:92-114 | lrValue_/momentumValue_ 在 Kernel 无校验，极端值可能影响数值稳定性 |
| tiling_arch35.cpp | use_nesterov 属性索引为 1（属性顺序: use_locking=0, use_nesterov=1），与 def.cpp:74-75 一致 | tiling.cpp:108 | 索引一致性已验证 |
| tiling_arch35.cpp | use_locking 属性读取后忽略（NPU 单流执行） | tiling.cpp:112 | 不进 TilingData，不影响 Kernel |
| tiling_arch35.cpp | 空 tensor 路径 SetBlockDim(1) 但未设置 TilingData 其他字段（仅 totalElements=0） | tiling.cpp:218-224 | Kernel Process 对 totalElements_=0 早退，其他字段未初始化但不被使用 |
| def.cpp | ExtendCfgInfo opFile.value = "inplace_apply_keras_momentum" 驱动 DTYPE_VAR 编译期注入 | def.cpp:85 | 框架按 opFile 路径自动实例化 FP32/FP16/BF16 三个 kernel |
| infershape.cpp | var/accum 输出 shape = var 输入 shape（以 index 0 为源） | infershape.cpp:47,51 | 双输出 inplace 语义，shape/dtype 一致性 |
| proto.h | REG_OP 与 def.cpp I/O 定义一致：5 INPUT + 2 OUTPUT + 2 ATTR | proto.h:65-75 | 跨文件 I/O 定义一致性已验证 |

## TilingData 值域溯源

> 每个 Kernel 侧使用的 TilingData 字段，追溯其在 Host 侧 Tiling 代码（op_host/*.cpp）中的计算公式和输入来源。

| TilingData 字段 | Host 侧计算(文件:行) | 公式 | 输入参数 | 约束 |
|---------------|---------------------|------|---------|------|
| totalElements | tiling_arch35.cpp:230 | `tiling->totalElements = static_cast<uint32_t>(totalElements)` | totalElements = varShape.GetShapeSize() | >0（==0 走空 tensor 早退路径）; uint32_t 截断（totalElements < 2^32） |
| tileLength | tiling_arch35.cpp:138 (CalcUbTiling) | `tileLength = (maxElemNum / alignFactor) * alignFactor`; maxElemNum = ubSize / bufferDivisor * 90%; alignFactor = 256*8 / minDtypeBits | ubSize(GetCoreMemSize), bufferDivisor(16或32), minDtypeBits(dtypeSize*8) | tileLength >= alignFactor（==0 时 fallback alignFactor）; 256B 对齐 |
| blockFormer | tiling_arch35.cpp:156-158 (CalcBlockTiling) | `blockFormer = CeilAlign(CeilDiv(totalElements, calcCoreNum), 512)`; 若 > tileLength 则降级为 `(tileLength/512)*512` | totalElements, calcCoreNum(min(CeilDiv(total*bits,32768), coreNum)), tileLength | 512 元素对齐; <= tileLength; >= 512（==0 时 fallback 512） |
| blockNum | tiling_arch35.cpp:165-166 (CalcBlockTiling) | `blockNum = CeilDiv(totalElements, blockFormer)` | totalElements, blockFormer | blockNum >= 1; = blockDim(SetBlockDim) |
| useNesterov | tiling_arch35.cpp:232 | `tiling->useNesterov = useNesterov` | useNesterov = (*useNesterovAttr) ? 1 : 0 | 属性值 0 或 1 |
| blockDim | tiling_arch35.cpp:167 | `tiling->blockDim = tiling->blockNum` | blockNum | **Kernel 未使用**（Kernel 用 blockNum_ 判断多余核） |
| ubFormer | tiling_arch35.cpp:142 | `tiling->ubFormer = tiling->tileLength` | tileLength | **Kernel 未使用**（Kernel 用 ubLength_=tileLength_） |
| ubLoopOfFormerBlock | tiling_arch35.cpp:173-174 | `CeilDiv(blockFormer, ubFormer)` | blockFormer, ubFormer | **Kernel 未使用**（Kernel 自行计算 loopCount） |
| ubTailOfFormerBlock | tiling_arch35.cpp:175 | `blockFormer - (ubLoopOfFormerBlock-1)*ubFormer` | blockFormer, ubLoopOfFormerBlock, ubFormer | **Kernel 未使用** |
| ubLoopOfTailBlock | tiling_arch35.cpp:178 | `CeilDiv(blockTail, ubFormer)`; blockTail = totalElements - (blockNum-1)*blockFormer | totalElements, blockNum, blockFormer, ubFormer | **Kernel 未使用** |
| ubTailOfTailBlock | tiling_arch35.cpp:179-180 | `blockTail - (ubLoopOfTailBlock-1)*ubFormer` | blockTail, ubLoopOfTailBlock, ubFormer | **Kernel 未使用** |
| dtypeSize | tiling_arch35.cpp:231 | `tiling->dtypeSize = (dataType==DT_FLOAT) ? 4 : 2` | dataType | **Kernel 未使用**（Kernel 用 sizeof(T)） |

## 芯片架构参数

> 约束 TilingData 值和 Kernel 行为的硬件参数。来自 Tiling 代码中的 platformInfo_ 或芯片规格。
> arch35 = DAV_3510 = Ascend 950（来源：npu-arch skill）

| 参数 | 值 | 来源 | 影响范围 |
|------|-----|------|---------|
| NpuArch | DAV_3510 | npu-arch skill (arch35 映射) | 条件编译、指令集选择 |
| AIV 核数 | 动态获取（典型 28 PCIE / 32 Server） | `GetCoreNumAiv()` tiling.cpp:75 | calcCoreNum 上限 → blockFormer 下限 → blockNum |
| AIC 核数 | 动态获取（AIV=0 时 fallback） | `GetCoreNumAic()` tiling.cpp:77 | AIV 优先，AIC 兜底 |
| UB 容量 | 动态获取（典型 248 KB） | `GetCoreMemSize(UB)` tiling.cpp:83 | tileLength 上限（UB*90%/bufferDivisor） |
| UB fallback | 192 KB = 196608 B | `DEFAULT_UB_SIZE` tiling.cpp:48 | GetCoreMemSize 返回 0 时使用 |
| L0C 容量 | 256 KB | npu-arch skill (DAV_3510) | 本算子未使用 Cube，不影响 |
| BT 容量 | 4 KB | npu-arch skill (DAV_3510) | 本算子未使用，不影响 |
| 对齐要求 | 256 B (UB), 512 元素 (block) | `UB_ALIGN_BITS` tiling.cpp:47, `ELEM_ALIGN_FACTOR` tiling.cpp:46 | tileLength 256B 对齐, blockFormer 512 元素对齐 |
| 频率 | 1.65 GHz | npu-arch skill (Ascend950) | 性能估算（不直接影响 Tiling 逻辑） |

## 代码关联

**上游文件**:
| 文件路径 | 关联方式 | 依据 |
|----------|----------|------|
| kernel_operator.h | include | .h:50 — AscendC 基础头文件 |
| kernel_tiling/kernel_tiling.h | include | .h:51 — REGISTER_TILING_DEFAULT / GET_TILING_DATA_WITH_STRUCT 宏 |
| inplace_apply_keras_momentum_tiling_data.h | include | .h:52 — InplaceApplyKerasMomentumTilingData 结构定义 |
| inplace_apply_keras_momentum_tiling_key.h | include | .h:53 — TilingKey 说明（空文件） |
| register/op_def_registry.h | include | tiling.cpp:32, def.cpp:22 — OpDef/IMPL_OP_OPTILING 注册 |
| op_common/log/log.h | include | tiling.cpp:33, infershape.cpp:30 — OP_LOG* 宏 |
| op_common/op_host/util/math_util.h | include | tiling.cpp:34 — CeilAlign/CeilDiv |
| op_common/op_host/util/platform_util.h | include | tiling.cpp:35 — 平台工具 |
| register/op_impl_registry.h | include | infershape.cpp:28 — IMPL_OP_INFERSHAPE |
| exe_graph/runtime/infer_shape_context.h | include | infershape.cpp:29 — InferShapeContext |
| graph/operator_reg.h | include | proto.h:26 — REG_OP |
| graph/types.h | include | proto.h:27 — DT_FLOAT 等类型 |

**下游文件**:
| 文件路径/API | 关联方式 | 依据 |
|----------|----------|------|
| AscendC API (DataCopyPad/Cast/Muls/Sub/Add/PipeBarrier) | API依赖 | Kernel .h 多处调用 |
| PlatformAscendC API (GetCoreNumAiv/GetCoreMemSize) | API依赖 | tiling.cpp:75,83 |

## 高性能设计（仅 Kernel 侧）

**流水线模式**: 编译期分支分发 (Compile-Time Branch Dispatch) + 分支内 Simple Vector Pipeline（同步流水线，无异步重叠）

**流水线设计**:
| 机制 | 状态 | 设计意图 |
|------|------|----------|
| EnQue/DeQue同步 | 有 | VECIN 队列 MTE2↔V 阶段交接（inVarBuf/inAccumBuf/inGradBuf） |
| Buffer 管理模式 | SCH_MODE=0: 单缓冲(N=1); SCH_MODE=1: half VECIN 双缓冲(N=2) + FP32 单缓冲(N=1) + half VECOUT 单缓冲(N=1) | SCH_MODE=1 half double buffer 并行 MTE2 搬入与 Cast 计算；FP32/VECOUT 单缓冲因计算序列依赖 |
| PipeBarrier<PIPE_ALL> | 有 | V→MTE3 手动同步（VECIN EnQue/DeQue 不覆盖 V→MTE3） |
| PipeBarrier<PIPE_MTE2> | 有 | SCH_MODE=1 half buf 无 EnQue/DeQue，FreeTensor 前确保 MTE2 完成 |
| PipeBarrier<PIPE_MTE3> | 有 | 确保 MTE3 写入完成后再 FreeTensor |

**切分策略**（需给出具体数值）:
| 维度 | 切分方式 | 每核处理量 | 切分粒度 |
|------|----------|-----------|---------|
| 多核切分 | 按元素均分（elementwise），blockFormer 512 元素对齐 | blockFormer（512 对齐，<= tileLength） | blockNum = CeilDiv(totalElements, blockFormer) 核 |
| UB切分 | 单次处理 tileLength 个元素 | tileLength × sizeof(T)（256B 对齐，UB*90%/bufferDivisor） | 1 tile = ubLength_ 元素，loopCount = CeilDiv(blockLength_, ubLength_) |

**Buffer 规划**:
| Buffer | 类型 | 大小(B) | 用途 |
|--------|------|------|------|
| inVarBuf | TQue<VECIN, 1> | alignedLength × 4 (FP32) | var 输入（SCH_MODE=0/1 共用） |
| inAccumBuf | TQue<VECIN, 1> | alignedLength × 4 (FP32) | accum 输入（SCH_MODE=0/1 共用） |
| inGradBuf | TQue<VECIN, 1> | alignedLength × 4 (FP32) | grad 输入（SCH_MODE=0/1 共用） |
| nesterovBuf_ | TBuf<VECCALC> | alignedLength × 4 (FP32) | Nesterov 模式保存 lr*grad |
| inVarHalf | TQue<VECIN, 2> | alignedLength × sizeof(T) (half) | SCH_MODE=1: var half 输入（double buffer） |
| inAccumHalf | TQue<VECIN, 2> | alignedLength × sizeof(T) (half) | SCH_MODE=1: accum half 输入（double buffer） |
| inGradHalf | TQue<VECIN, 2> | alignedLength × sizeof(T) (half) | SCH_MODE=1: grad half 输入（double buffer） |
| outVarHalf | TQue<VECOUT, 1> | alignedLength × sizeof(T) (half) | SCH_MODE=1: var half 输出 |
| outAccumHalf | TQue<VECOUT, 1> | alignedLength × sizeof(T) (half) | SCH_MODE=1: accum half 输出 |

> alignedLength = (ubLength_ + 63) / 64 * 64，最小 64（.h:169-172）
> SCH_MODE=0 总 UB: 4 × alignedLength × 4 = 16 B/elem（FP32_UB_BYTES_PER_ELEM=16）
> SCH_MODE=1 总 UB: 4 × alignedLength × 4 + (3×2 + 2×1) × alignedLength × 2 = 16 + 16 = 32 B/elem（HALF_UB_BYTES_PER_ELEM=32）

## 跨文件关系（多文件时填充）

> 追踪 file_input 中各文件之间的依赖关系，供检视子 Agent 理解跨文件上下文。

| 关系类型 | 源文件 | 目标文件 | 内容 | 位置 |
|---------|--------|---------|------|------|
| include | op_kernel/...cpp | op_kernel/arch35/...h | Kernel 入口 include Kernel 类定义 | .cpp:31 → .h:47 |
| include | op_kernel/arch35/...h | inplace_apply_keras_momentum_tiling_data.h | TilingData 结构定义 | .h:52 → tiling_data.h:28 |
| include | op_kernel/arch35/...h | inplace_apply_keras_momentum_tiling_key.h | TilingKey 说明（空文件） | .h:53 → tiling_key.h:31 |
| include | op_host/arch35/tiling_arch35.cpp | op_kernel/arch35/...tiling_data.h | Host 复用 Kernel 侧 TilingData 结构 | tiling.cpp:36 → tiling_data.h:28 |
| include | op_host/arch35/tiling_arch35.cpp | op_kernel/arch35/...tiling_key.h | Host 复用 Kernel 侧 TilingKey 说明 | tiling.cpp:37 → tiling_key.h:31 |
| 数据流 | tiling_arch35.cpp | op_kernel/...h | tilingData.totalElements/tileLength/blockFormer/blockNum/useNesterov 赋值→Kernel Init 读取 | tiling.cpp:230,138,156,165,232 → .h:129-133 |
| 数据流 | tiling_arch35.cpp | op_kernel/...cpp | context->SetBlockDim(blockDim)→框架调度核数→Kernel blockIdx | tiling.cpp:234 → .cpp:33(GetBlockIdx via .h:136) |
| 数据流 | op_host/def.cpp | op_host/arch35/tiling_arch35.cpp | def.cpp 定义 5 输入+2 输出+2 属性→tiling 按 index 0(var)/1(accum)/2(lr)/3(grad)/4(momentum) 读取，属性 use_locking=0/use_nesterov=1 | def.cpp:30-75 → tiling.cpp:95,100,108 |
| 数据流 | op_host/def.cpp | op_host/inplace_apply_keras_momentum_infershape.cpp | def.cpp 输出索引 0(var)/1(accum)→infershape 按同 index 推导 | def.cpp:60,66 → infershape.cpp:45,49 |
| 共享常量 | op_host/arch35/tiling_arch35.cpp | (内部) | FP32_DTYPE_SIZE=4, HALF_DTYPE_SIZE=2, ELEM_ALIGN_FACTOR=512, UB_ALIGN_BITS=2048 等 Host 专用常量 | tiling.cpp:44-57 |
| 共享类型 | op_kernel/arch35/tiling_data.h | op_kernel/...h, op_host/arch35/tiling_arch35.cpp | InplaceApplyKerasMomentumTilingData struct 被 Kernel 和 Host 共同 include | tiling_data.h:28 → .h:52, tiling.cpp:36 |
| 函数调用 | op_kernel/...cpp | op_kernel/...h | op.Init() + op.Process() | .cpp:44-45 → .h:124,196 |
| 函数调用 | op_kernel/...h (Process) | op_kernel/...h (ProcessTile→CopyIn+ComputeAndCopyOut) | 主循环调用 tile 处理 | .h:204 → .h:211,213-214 |
| 函数调用 | op_host/arch35/tiling_arch35.cpp (TilingFunc) | GetPlatformInfo/GetShapeAttrsInfo/GetWorkspaceSize/CalcUbTiling/CalcBlockTiling/CalcUbLoopInfo | Tiling 入口编排各子函数 | tiling.cpp:194-228 |
| 注册 | op_host/arch35/tiling_arch35.cpp | (框架) | IMPL_OP_OPTILING 注册 Tiling 函数 | tiling.cpp:257 |
| 注册 | op_host/def.cpp | (框架) | OP_ADD 注册 OpDef | def.cpp:89 |
| 注册 | op_host/infershape.cpp | (框架) | IMPL_OP_INFERSHAPE 注册 Infershape | infershape.cpp:64 |
| 注册 | op_graph/proto.h | (框架) | REG_OP 注册 GE IR 原型 | proto.h:65 |
