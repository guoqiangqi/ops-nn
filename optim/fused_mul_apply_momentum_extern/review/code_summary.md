# Code Summary — FusedMulApplyMomentumExtern

> 生成方式：文件检视模式（8 步流程）
> 生成时间：2026-08-25
> 芯片架构：ascend950 / arch35 / dav-3510 (DAV_C310) / RegBase 路线

---

## 1. 侧别识别

| 维度 | 判定依据 | 结论 |
|------|----------|------|
| Kernel 侧 | `op_kernel/` 含 `__global__ __aicore__` 入口、`TPipe`/`TQue`/`TBuf`、`asc_vf_call`+`AscendC::Reg::*` VF 寄存器级 API、`GlobalTensor`/`LocalTensor`、`DataCopyPad` | **存在** |
| Tiling 侧 | `op_host/arch35/` 含 `gert::TilingContext`、`GetPlatformInfo`/`GetCoreNumAiv`/`GetCoreMemSize`、`SetBlockDim`、`ASCENDC_TPL_SEL_PARAM`、EleWise 切分计算 | **存在** |
| Host 其他 | `op_host/` 含 `OpDef`(def.cpp)、`InferShape`(infershape.cpp) | **存在** |
| Graph | `op_graph/` 含 `REG_OP`(proto.h) | **存在** |

**侧别：混合（Kernel 侧 + Tiling 侧）**

侧别分层特征：
- **Kernel 侧**：RegBase 路线，VF 寄存器级计算（`asc_vf_call` + `AscendC::Reg::Muls/Add/Sub/Cast/LoadAlign/StoreAlign`），计算域恒 FP32，低精度通路 LoadUpcastF32 升精度。
- **Tiling 侧**：EleWise 首维展平线性切分，多核（512 元素对齐）+ UB 块（256B 对齐），dtype 无感（保守 FP32 估算），TilingKey 编码 use_nesterov（0=标准 / 1=Nesterov）。

---

## 2. 算子概述

| 项目 | 内容 |
|------|------|
| 算子名 | FusedMulApplyMomentumExtern |
| 功能 | CANN 图模式融合训练算子，将梯度缩放（Mul）与带动量参数更新（ApplyMomentum）融合为单次逐元素更新，原地（inplace）更新主权重 var、动量缓冲 accum 及低精度副本 var_copy |
| 产生方式 | 由 `momentum_lossscale_fusion_pass` 融合 PASS 产生 |
| 对标 | TensorFlow `ApplyMomentum` 加号动量语义 |
| 输入 | 7 个：var(FP32) / accum(InT) / lr(scalar,InT) / x1(InT) / momentum(scalar,InT) / x2(scalar,InT) / var_copy(FP16) |
| 输出 | 3 个（inplace 复用输入名）：var(FP32) / var_copy(FP16) / accum(InT) |
| 属性 | use_nesterov(bool,默认false) / use_locking(bool,默认false,预留) |
| dtype 通路 | 2 通路（FP32 直算 / FP16 升精度）× 2 模式（标准 / Nesterov）= 4 TilingKey（K0~K3） |
| dtype 契约 | var 恒 FP32（master weight）；accum/lr/x1/momentum/x2 同 InT∈{float,half}；var_copy 恒 half；计算域恒 FP32 |

### 计算公式（锁定）

```
grad         = x1 * x2                              # x2 = LossScale 倒数标量
accum'       = accum * momentum + grad              # 加号动量
Δv (标准)    = accum' * lr
Δv (Nesterov)= grad * lr + accum' * momentum * lr
var_out      = var - Δv                             # 主权重恒 FP32
var_copy_out = var_copy - Cast(Δv)                  # 独立同步更新（非 Cast(var_out)）
accum_out    = Cast(accum')                         # FP32 通路为恒等
```

---

## 3. 代码脉络（入口 → 数据流 → 计算核心 → 输出）

### 3.1 入口函数

**文件**：`op_kernel/fused_mul_apply_momentum_extern_arch35.cpp`

```
fused_mul_apply_momentum_extern(GM_ADDR var, accum, lr, x1, momentum, x2,
                                var_copy, var_out, var_copy_out, accum_out,
                                workspace, tiling)
```

- **NPU 路径**（非 `__CCE_KT_TEST__`）：模板 `template <int USE_NESTEROV>`，`REGISTER_TILING_DEFAULT` + `GET_TILING_DATA_WITH_STRUCT` → 实例化 `FusedMulApplyMomentumExtern<DTYPE_ACCUM, DTYPE_VAR_COPY, USE_NESTEROV>` → `op.Init(...)` → `op.Process()`
- **CPU UT 路径**（`__CCE_KT_TEST__`）：`extern "C"` 非模板，`TILING_KEY_IS(1)` 运行期分派 USE_NESTEROV=1/0

### 3.2 数据流

```
Process()
 ├─ 空Tensor守卫: dim0==0 || blockLength_==0 → no-op
 ├─ LoadScalars(): GM标量 → DataCopyPad → UB(scalarBuf_) → MTE2_S同步 → GetValue → float
 └─ 循环 loopNum 次:
     ProcessTile(offset, currentNum)
      ├─ CopyIn(offset, currentNum)
      │    AllocTensor ×4 → DataCopyPad GM→UB(var/accum/x1/var_copy) → EnQue ×4
      ├─ Compute(currentNum)
      │    DeQue ×4 → AllocTensor ×3 → asc_vf_call<FVF>() → EnQue ×3 + FreeTensor ×4
      └─ CopyOut(offset, currentNum)
           DeQue ×3 → DataCopyPad UB→GM(var_out/var_copy_out/accum_out) → FreeTensor ×3
```

### 3.3 计算核心

**VF 函数**：`FusedMulApplyMomentumExternVF`（`__simd_vf__`，`op_kernel/arch35/fused_mul_apply_momentum_extern.h:113`）

逐 repeat 循环（count 个元素，VL=64）：
1. `UpdateMask<float>(sreg)` — 尾 repeat 掩码
2. `LoadAlign(varReg)` — var 恒 FP32 直载
3. `LoadUpcastF32(accumF32/x1F32)` — InT→FP32（FP32 直载 / FP16 unpack+Cast）
4. `Muls(gradReg, x1F32, x2)` — grad = x1 * x2
5. `Muls(accumTReg, accumF32, momentum)` + `Add(accumTReg, accumTReg, gradReg)` — accum' = accum*μ + grad
6. 标准: `Muls(deltaReg, accumTReg, lr)` — Δv = accum' * lr
   Nesterov: `Muls(deltaReg, gradReg, lr)` + `Muls(tmpReg, accumTReg, momentum)` + `Muls(tmpReg, tmpReg, lr)` + `Add(deltaReg, deltaReg, tmpReg)` — Δv = grad*lr + accum'*μ*lr
7. `Sub(varOutReg, varReg, deltaReg)` + `StoreAlign` — var_out = var - Δv
8. `UpdateVarCopy` — var_copy 独立更新：Load→Cast FP32→Cast delta FP16→Cast FP32→Sub→StoreDowncast
9. `StoreDowncast(accumOutAddr, accumTReg)` — accum_out = Cast(accum')

### 3.4 输出

3 个 inplace 输出写回 GM（var_out FP32 / var_copy_out FP16 / accum_out InT），与输入共享 GM 地址。

---

## 4. 业务语义

### 4.1 Kernel 侧

| 维度 | 内容 |
|------|------|
| 数学运算 | 逐元素：grad=x1*x2 → accum'=accum*μ+grad → Δv(标准/Nesterov) → var_out=var-Δv → var_copy_out=var_copy-Cast(Δv) → accum_out=Cast(accum') |
| 计算模式 | VF 寄存器级（asc_vf_call + Reg::*），计算域恒 FP32，低精度 LoadUpcastF32 升精度 / StoreDowncast 降精度 |
| 同步契约 | ① 标量搬入：`SetFlag/WaitFlag<HardEvent::MTE2_S>`（MTE2→S 同步，等 DataCopyPad 完成后 GetValue）；② TQue 流水线：EnQue/DeQue/FreeTensor 标准配对（MTE2→V→MTE3 隐式同步），depth=1 单缓冲 |
| 阻塞约束 | dav-3510 RegBase 必须走 `asc_vf_call` + `Reg::*`；禁止高层 LocalTensor Muls/Add/Sub（编译过但 NPU 静默失效） |

### 4.2 Tiling 侧

| 维度 | 内容 |
|------|------|
| 切分策略 | EleWise 首维展平线性切分；多核 blockFormer=512 元素对齐，动态分核 usedCore=min(ceil(dim0*32/32768),coreNum)；UB ubFormer=256B(64 FP32 元素)对齐 |
| 校验语义 | ① 四张量 shape 一致（var/accum/x1/var_copy）；② rank≤8；③ var 恒 FP32；④ accum/lr/x1/momentum/x2 同 dtype∈{FP32,FP16}；⑤ var_copy 恒 FP16；⑥ 空 Tensor 早退(dim0=0,SetBlockDim=1,仍选合法 TilingKey) |
| Buffer 规划 | 7 TQue(4 VECIN + 3 VECOUT) depth=1 单缓冲 + 1 scalarBuf(VECCALC, 3*32B=96B)；保守 FP32 估算 ELEM_BYTES=4 使 ubFormer 偏小无溢出 |
| workspace | =0（inplace 逐元素，无中间 buffer） |

---

## 5. 关联追踪

### 5.1 Include 头文件链

| 侧别 | 头文件 | 用途 |
|------|--------|------|
| Kernel | `kernel_operator.h` | AscendC 基础框架（TPipe/TQue/TBuf/GlobalTensor/LocalTensor/DataCopyPad） |
| Kernel | `kernel_tiling/kernel_tiling.h` | TilingData 宏（GET_TILING_DATA_WITH_STRUCT/REGISTER_TILING_DEFAULT） |
| Kernel | `fused_mul_apply_momentum_extern_tiling_data.h` | TilingData 结构体 |
| Kernel | `fused_mul_apply_momentum_extern_tiling_key.h` | TilingKey 模板参数（ASCENDC_TPL_ARGS_DECL/ASCENDC_TPL_SEL） |
| Kernel | `ascendc/host_api/tiling/template_argument.h` | TilingKey 模板参数声明基础设施 |
| Host | `register/op_def_registry.h` | OpDef / OP_ADD |
| Host | `register/op_impl_registry.h` | IMPL_OP_INFERSHAPE / IMPL_OP_OPTILING |
| Host | `exe_graph/runtime/infer_shape_context.h` | gert::InferShapeContext |
| Host | `op_common/log/log.h` | OP_LOGE/OP_LOGD/OP_CHECK_IF |
| Host | `op_common/op_host/util/math_util.h` | CeilAlign/CeilDiv/FloorAlign/FloorDiv |
| Host | `op_common/op_host/util/platform_util.h` | PlatformAscendC |
| Host | `graph/utils/type_utils.h` | ge::DataType |
| Graph | `graph/operator_reg.h` | REG_OP |
| Graph | `graph/types.h` | ge::DT_FLOAT/DT_FLOAT16 |

### 5.2 跨文件调用链

```
op_graph/proto.h:  REG_OP(FusedMulApplyMomentumExtern)           ← GE IR 图模式注册
op_host/def.cpp:   OpDef("FusedMulApplyMomentumExtern") + OP_ADD  ← 算子定义(dtype列/属性/AICoreConfig)
op_host/infershape.cpp: IMPL_OP_INFERSHAPE → InferShape4...       ← 形状推导
op_host/arch35/tiling.cpp: IMPL_OP_OPTILING → TilingFunc          ← Tiling 入口
    ├─ GetPlatformInfo()    → PlatformAscendC.GetCoreNumAiv/GetCoreMemSize(UB)
    ├─ GetShapeAttrsInfo()  → 4张量shape校验 + dtype校验 + use_nesterov属性
    ├─ GetWorkspaceSize()   → workspace[0]=0
    ├─ FillEleWiseTilingData() → 多核+UB切分 → 填充9字段 → SetBlockDim
    └─ ASCENDC_TPL_SEL_PARAM(context, useNesterovSel)             ← TilingKey 编码
op_kernel/arch35/tiling_key.h: ASCENDC_TPL_ARGS_DECL(USE_NESTEROV) ← 模板参数声明
op_kernel/arch35/tiling_data.h: struct TilingData(9字段)           ← TilingData 结构体
op_kernel/entry.cpp: fused_mul_apply_momentum_extern()             ← Kernel 入口
    └─ FusedMulApplyMomentumExtern<InT,VarCopyT,USE_NESTEROV>
        ├─ Init()    → SetGlobalBuffer ×10 + InitBuffer ×8
        ├─ LoadScalars() → DataCopyPad ×3 + MTE2_S sync + GetValue ×3
        └─ Process() → ProcessTile循环
            ├─ CopyIn()  → DataCopyPad ×4 + EnQue ×4
            ├─ Compute() → asc_vf_call<FVF> → EnQue ×3 + FreeTensor ×4
            └─ CopyOut() → DataCopyPad ×3 + FreeTensor ×3
```

### 5.3 TilingData 字段溯源

| 字段 | 类型 | 来源（Host Tiling 计算公式） | Kernel 消费 |
|------|------|------------------------------|-------------|
| dim0 | int64_t | varShape.GetStorageShape().GetShapeSize() | Process 空Tensor守卫 |
| coreNum | int64_t | blockNum = CeilDiv(dim0, blockFormer) | （Kernel 未直接使用，由 blockFormer+GetBlockIdx 隐式） |
| blockFormer | int64_t | CeilAlign(CeilDiv(dim0, usedCore), 512) | Init: blockOffset = blockFormer * GetBlockIdx() |
| blockNum | int64_t | CeilDiv(dim0, blockFormer) | Host SetBlockDim(blockNum) |
| ubFormer | int64_t | FloorAlign((ubSize-1024)/(7*4), 64) | Init: InitBuffer 大小; Process: 循环步长 |
| ubLoopOfFormerBlock | int64_t | CeilDiv(blockFormer, ubFormer) | （Kernel 自行计算 loopNum，此字段为冗余记录） |
| ubTailOfFormerBlock | int64_t | blockFormer - (ubLoopOfFormerBlock-1)*ubFormer | （同上） |
| ubLoopOfTailBlock | int64_t | CeilDiv(blockTail, ubFormer) | （同上） |
| ubTailOfTailBlock | int64_t | blockTail - (ubLoopOfTailBlock-1)*ubFormer | （同上） |

> 注：Kernel Process() 仅消费 dim0/ubFormer/blockFormer 三字段，自行计算 blockLength_ 和 loopNum。ubLoop/ubTail 系列字段为 Host 记录冗余，Kernel 未直接读取。

### 5.4 芯片架构参数

| 参数 | 值 | 来源 |
|------|----|------|
| 芯片型号 | ascend950 | CMakeLists.txt SUPPORT_COMPUTE_UNIT |
| 架构代号 | arch35 / dav-3510 | op_kernel/arch35/ 目录 |
| SoC (CPU UT) | DAV_C310 | test_fused_mul_apply_momentum_extern.cpp 注释 |
| VL (Vector Length) | GetVecLen() / sizeof(float) = 64 元素/repeat | Compute() constexpr oneRepeatSize |
| UB Size | PlatformAscendC.GetCoreMemSize(UB)（UT 默认 262144B=256KB） | GetPlatformInfo() |
| Core Num | PlatformAscendC.GetCoreNumAiv()（UT 默认 64） | GetPlatformInfo() |
| TilingKey 机制 | ASCENDC_TPL_ARGS_DECL(USE_NESTEROV, UI_LIST, 0, 1) | tiling_key.h |

---

## 6. 变量溯源

### 6.1 类成员变量（FusedMulApplyMomentumExtern）

| 变量 | 类型 | 声明 | 初始化 | 使用 |
|------|------|------|--------|------|
| pipe_ | TPipe | h:166 | — | Init: InitBuffer ×8 |
| varInQue_ | TQue<VECIN,1> | h:168 | Init: InitBuffer(ubFormer*4) | CopyIn: Alloc/EnQue; Compute: DeQue/Free |
| accumInQue_ | TQue<VECIN,1> | h:169 | Init: InitBuffer(ubFormer*sizeof(InT)) | 同上 |
| x1InQue_ | TQue<VECIN,1> | h:170 | Init: InitBuffer(ubFormer*sizeof(InT)) | 同上 |
| varCopyInQue_ | TQue<VECIN,1> | h:171 | Init: InitBuffer(ubFormer*sizeof(VarCopyT)) | 同上 |
| varOutQue_ | TQue<VECOUT,1> | h:173 | Init: InitBuffer(ubFormer*4) | Compute: Alloc/EnQue; CopyOut: DeQue/Free |
| varCopyOutQue_ | TQue<VECOUT,1> | h:174 | Init: InitBuffer(ubFormer*sizeof(VarCopyT)) | 同上 |
| accumOutQue_ | TQue<VECOUT,1> | h:175 | Init: InitBuffer(ubFormer*sizeof(InT)) | 同上 |
| scalarBuf_ | TBuf<VECCALC> | h:177 | Init: InitBuffer(3*32) | LoadScalars: Get/GetValue |
| varGm_ | GlobalTensor<float> | h:179 | Init: SetGlobalBuffer(var+blockOffset) | CopyIn: DataCopyPad源 |
| varOutGm_ | GlobalTensor<float> | h:179 | Init: SetGlobalBuffer(varOut+blockOffset) | CopyOut: DataCopyPad目的 |
| accumGm_ | GlobalTensor<InT> | h:180 | Init: SetGlobalBuffer(accum+blockOffset) | CopyIn |
| x1Gm_ | GlobalTensor<InT> | h:180 | Init: SetGlobalBuffer(x1+blockOffset) | CopyIn |
| accumOutGm_ | GlobalTensor<InT> | h:180 | Init: SetGlobalBuffer(accumOut+blockOffset) | CopyOut |
| lrGm_ | GlobalTensor<InT> | h:181 | Init: SetGlobalBuffer(lr, 1) | LoadScalars: DataCopyPad源 |
| momentumGm_ | GlobalTensor<InT> | h:181 | Init: SetGlobalBuffer(momentum, 1) | 同上 |
| x2Gm_ | GlobalTensor<InT> | h:181 | Init: SetGlobalBuffer(x2, 1) | 同上 |
| varCopyGm_ | GlobalTensor<VarCopyT> | h:182 | Init: SetGlobalBuffer(varCopy+blockOffset) | CopyIn |
| varCopyOutGm_ | GlobalTensor<VarCopyT> | h:182 | Init: SetGlobalBuffer(varCopyOut+blockOffset) | CopyOut |
| lr_ | float=0 | h:185 | LoadScalars: GetValue | Compute: 传入 asc_vf_call |
| momentum_ | float=0 | h:186 | LoadScalars: GetValue | 同上 |
| x2_ | float=0 | h:187 | LoadScalars: GetValue | 同上 |
| blockLength_ | int64_t=0 | h:189 | Init: min(blockFormer, remain) | Process: 循环边界 |
| ubFormer_ | int64_t=0 | h:190 | Init: tilingData->ubFormer | Process: 循环步长; InitBuffer大小 |
| dim0_ | int64_t=0 | h:191 | Init: tilingData->dim0 | Process: 空Tensor守卫 |

### 6.2 全局常量变量

| 变量 | 类型 | 值 | 用途 |
|------|------|----|------|
| g_castTraitB16ToB32 | constexpr CastTrait | {ZERO, UNKNOWN, ZEROING, UNKNOWN} | LoadUpcastF32: FP16→FP32 升精度 |
| g_castTraitB32ToB16 | constexpr CastTrait | {ZERO, NO_SAT, ZEROING, CAST_RINT} | StoreDowncast/UpdateVarCopy: FP32→FP16 降精度 |

### 6.3 校验链（Tiling 侧）

```
GetPlatformInfo:
  ├─ platformInfoPtr ≠ null
  ├─ coreNum ≠ 0
  └─ ubSize ≠ 0

GetShapeAttrsInfo:
  ├─ varShape/accumShape/x1Shape/varCopyShape ≠ null
  ├─ accumSize == varSize && x1Size == varSize && varCopySize == varSize
  ├─ varShape.GetDimNum() ≤ 8
  ├─ varDtype == DT_FLOAT
  ├─ accumDtype ∈ {DT_FLOAT, DT_FLOAT16}
  ├─ lr/x1/momentum/x2 dtype == accumDtype ∈ {DT_FLOAT, DT_FLOAT16}
  ├─ varCopyDtype == DT_FLOAT16
  └─ attrs ≠ null

FillEleWiseTilingData:
  ├─ blockFormer > 0
  └─ ubFormer > 0
```

---

## 7. 函数清单

### 7.1 Kernel 侧

| 函数 | 位置 | 属性 | 功能 |
|------|------|------|------|
| `fused_mul_apply_momentum_extern()` | entry.cpp:39/59 | `__global__ __aicore__` | Kernel 入口（CPU UT extern "C" / NPU template） |
| `LoadUpcastF32<T>()` | h:65 | `__simd_callee__ inline` | UB→FP32 寄存器（FP32 直载 / FP16 unpack+Cast） |
| `StoreDowncast<T>()` | h:79 | `__simd_callee__ inline` | FP32 寄存器→UB（FP32 直存 / FP16 Cast+pack） |
| `UpdateVarCopy<VarCopyT>()` | h:93 | `__simd_callee__ inline` | var_copy 独立同步更新 |
| `FusedMulApplyMomentumExternVF<InT,VarCopyT,USE_NESTEROV>()` | h:113 | `__simd_vf__ inline` | VF 计算核心（逐 repeat） |
| `FusedMulApplyMomentumExtern::Init()` | h:194 | `__aicore__ inline` | 初始化 GM/UB Buffer |
| `FusedMulApplyMomentumExtern::LoadScalars()` | h:234 | `__aicore__ inline` | 标量搬入+升精度 |
| `FusedMulApplyMomentumExtern::CopyIn()` | h:259 | `__aicore__ inline` | GM→UB 数据搬入 |
| `FusedMulApplyMomentumExtern::Compute()` | h:282 | `__aicore__ inline` | asc_vf_call 执行 VF 计算 |
| `FusedMulApplyMomentumExtern::CopyOut()` | h:314 | `__aicore__ inline` | UB→GM 数据搬出 |
| `FusedMulApplyMomentumExtern::ProcessTile()` | h:334 | `__aicore__ inline` | 单 tile 三段流水线 |
| `FusedMulApplyMomentumExtern::Process()` | h:343 | `__aicore__ inline` | 主循环 |

### 7.2 Tiling 侧

| 函数 | 位置 | 功能 |
|------|------|------|
| `GetPlatformInfo()` | tiling.cpp:53 | 获取 UB 大小和核数 |
| `GetShapeAttrsInfo()` | tiling.cpp:65 | 获取 shape/attr + 全量校验 |
| `GetWorkspaceSize()` | tiling.cpp:149 | 设置 workspace=0 |
| `FillEleWiseTilingData()` | tiling.cpp:158 | EleWise 切分计算+填充 TilingData |
| `FusedMulApplyMomentumExternTilingFunc()` | tiling.cpp:202 | Tiling 主入口 |
| `TilingParseForFusedMulApplyMomentumExtern()` | tiling.cpp:238 | TilingParse（空实现） |

### 7.3 Host 侧

| 函数 | 位置 | 功能 |
|------|------|------|
| `InferShape4FusedMulApplyMomentumExtern()` | infershape.cpp:41 | 三输出 inplace 继承输入 shape |

---

## 8. API 调用索引

### 8.1 Kernel 侧 — AscendC 框架 API

| API | 调用位置 | 用途 |
|-----|----------|------|
| `GET_TILING_DATA_WITH_STRUCT` | entry.cpp:45/65 | TilingData 反序列化 |
| `REGISTER_TILING_DEFAULT` | entry.cpp:64 | Tiling 注册（NPU） |
| `TILING_KEY_IS` | entry.cpp:47 | CPU UT TilingKey 判断 |
| `TPipe::InitBuffer` | Init:221-229 | Buffer 初始化（TQue/TBuf） |
| `TQue::AllocTensor` | CopyIn/Compute | 分配 LocalTensor |
| `TQue::EnQue` | CopyIn/Compute | 入队（MTE2→V / V→MTE3 同步） |
| `TQue::DeQue` | Compute/CopyOut | 出队 |
| `TQue::FreeTensor` | Compute/CopyOut | 释放 LocalTensor |
| `TBuf::Get` | LoadScalars | 获取 VECCALC Buffer |
| `GlobalTensor::SetGlobalBuffer` | Init:208-219 | GM 地址绑定 |
| `LocalTensor::GetPhyAddr` | Compute:298-301 | 获取 UB 物理地址（传 asc_vf_call） |
| `LocalTensor::GetValue` | LoadScalars:254-256 | 标量值读取 |
| `DataCopyPad` | CopyIn/LoadScalars/CopyOut | GM↔UB 数据搬运（带 pad） |
| `DataCopyExtParams` | CopyIn/LoadScalars/CopyOut | DataCopyPad 参数块 |
| `DataCopyPadExtParams` | CopyIn/LoadScalars | DataCopyPad pad 参数 |
| `SetFlag<HardEvent::MTE2_S>` | LoadScalars:251 | MTE2→S 同步置位 |
| `WaitFlag<HardEvent::MTE2_S>` | LoadScalars:252 | MTE2→S 同步等待 |
| `FetchEventID` | LoadScalars:250 | 事件 ID 获取 |
| `GetBlockIdx` | Init:203 | 核索引 |
| `GetVecLen` | Compute:294 | 向量长度 VL |
| `CeilDivision` | Compute:295 | 向上取整除法 |

### 8.2 Kernel 侧 — RegBase VF API（AscendC::Reg::*）

| API | 调用位置 | 用途 |
|-----|----------|------|
| `RegTensor<T>` | FVF:121 | VF 寄存器张量声明 |
| `MaskReg` | FVF:122 | 掩码寄存器 |
| `UpdateMask<float>` | FVF:125 | 更新掩码（尾 repeat） |
| `LoadAlign` | FVF:127 / LoadUpcastF32:70/73 | VF 对齐加载（含 DIST_UNPACK_B16） |
| `StoreAlign` | FVF:142 / StoreDowncast:84/88 | VF 对齐存储（含 DIST_PACK_B32） |
| `Cast<DstT,SrcT,CastTrait>` | LoadUpcastF32:74 / StoreDowncast:87 / UpdateVarCopy:101-103 | VF 精度转换 |
| `Muls` | FVF:130-131/134-136/139 | 标量乘 |
| `Add` | FVF:132/137 | 加法 |
| `Sub` | FVF:141/UpdateVarCopy:104 | 减法 |
| `CastTrait` | h:54-58 | Cast 特性（RegLayout/SatMode/MaskMergeMode/RoundMode） |
| `asc_vf_call` | Compute:297 | VF 函数调用封装 |

### 8.3 Kernel 侧 — CPU UT API

| API | 调用位置 | 用途 |
|-----|----------|------|
| `AscendC::GmAlloc/GmFree` | test_kernel.cpp:79-151 | CPU UT GM 分配/释放 |
| `AscendC::SetKernelMode(AIV_MODE)` | test_kernel.cpp:123 | CPU UT 核模式 |
| `ICPU_SET_TILING_KEY` | test_kernel.cpp:124 | CPU UT TilingKey 设置 |
| `ICPU_RUN_KF` | test_kernel.cpp:125 | CPU UT Kernel 执行 |

### 8.4 Tiling 侧 API

| API | 调用位置 | 用途 |
|-----|----------|------|
| `gert::TilingContext::GetPlatformInfo` | GetPlatformInfo:55 | 获取平台信息 |
| `gert::TilingContext::GetInputShape` | GetShapeAttrsInfo:67-73 | 获取输入 shape |
| `gert::TilingContext::GetInputDesc` | GetShapeAttrsInfo:96-133 | 获取输入 dtype |
| `gert::TilingContext::GetAttrs` | GetShapeAttrsInfo:142 | 获取属性 |
| `gert::TilingContext::GetWorkspaceSizes` | GetWorkspaceSize:151 | 获取 workspace |
| `gert::TilingContext::GetTilingData` | TilingFunc:218 | 获取 TilingData 指针 |
| `gert::TilingContext::SetBlockDim` | FillEleWiseTilingData:195 | 设置核数 |
| `platform_ascendc::PlatformAscendC::GetCoreNumAiv` | GetPlatformInfo:58 | 获取 AIV 核数 |
| `platform_ascendc::PlatformAscendC::GetCoreMemSize` | GetPlatformInfo:60 | 获取 UB 大小 |
| `ASCENDC_TPL_SEL_PARAM` | TilingFunc:234 | TilingKey 模板参数选择 |
| `Ops::Base::CeilAlign/CeilDiv/FloorAlign/FloorDiv` | FillEleWiseTilingData | 数学工具 |
| `memset_s` | TilingFunc:220 | TilingData 清零 |

---

## 9. 常量清单

### 9.1 Kernel 侧

| 常量 | 类型 | 值 | 文件:行 | 用途 |
|------|------|----|---------|------|
| g_castTraitB16ToB32 | constexpr CastTrait | {ZERO,UNKNOWN,ZEROING,UNKNOWN} | h:54 | FP16→FP32 Cast 特性 |
| g_castTraitB32ToB16 | constexpr CastTrait | {ZERO,NO_SAT,ZEROING,CAST_RINT} | h:57 | FP32→FP16 Cast 特性 |
| SCALAR_COUNT | constexpr int32_t | 3 | h:61 | 标量数量(lr/momentum/x2) |
| SCALAR_SLOT_BYTES | constexpr int32_t | 32 | h:62 | 标量槽位字节(DataCopyPad对齐) |
| oneRepeatSize | constexpr uint32_t | GetVecLen()/4 = 64 | h:294 | 单 repeat 元素数 |

### 9.2 Tiling 侧

| 常量 | 类型 | 值 | 文件:行 | 用途 |
|------|------|----|---------|------|
| WORKSPACE_NUM | constexpr size_t | 1 | tiling.cpp:33 | workspace 数量 |
| WS_SYS_SIZE | constexpr size_t | 0 | tiling.cpp:34 | workspace 大小(inplace) |
| IDX_VAR | constexpr size_t | 0 | tiling.cpp:37 | 输入索引 var |
| IDX_ACCUM | constexpr size_t | 1 | tiling.cpp:38 | 输入索引 accum |
| IDX_X1 | constexpr size_t | 3 | tiling.cpp:39 | 输入索引 x1 |
| IDX_VAR_COPY | constexpr size_t | 6 | tiling.cpp:40 | 输入索引 var_copy |
| MIN_TILING_BITS | constexpr int64_t | 32768 | tiling.cpp:43 | 每核最小 4KB |
| ELEM_ALIGN_FACTOR | constexpr int64_t | 512 | tiling.cpp:44 | 多核切分元素对齐 |
| ALIGN_256 | constexpr int64_t | 256 | tiling.cpp:45 | UB 对齐字节 |
| UB_RESERVE | constexpr int64_t | 1024 | tiling.cpp:46 | UB 预留裕量(字节) |
| BUF_TENSOR_COUNT | constexpr int64_t | 7 | tiling.cpp:50 | Buffer 张量数(4入+3出) |
| ELEM_BYTES | constexpr int64_t | 4 | tiling.cpp:51 | 每元素字节(保守FP32) |

### 9.3 Host 侧（InferShape）

| 常量 | 类型 | 值 | 文件:行 | 用途 |
|------|------|----|---------|------|
| IDX_VAR | constexpr size_t | 0 | infershape.cpp:32 | 输入索引 |
| IDX_ACCUM | constexpr size_t | 1 | infershape.cpp:33 | 输入索引 |
| IDX_X1 | constexpr size_t | 3 | infershape.cpp:34 | 输入索引 |
| IDX_VAR_COPY | constexpr size_t | 6 | infershape.cpp:35 | 输入索引 |
| OUT_VAR | constexpr size_t | 0 | infershape.cpp:37 | 输出索引 |
| OUT_VAR_COPY | constexpr size_t | 1 | infershape.cpp:38 | 输出索引 |
| OUT_ACCUM | constexpr size_t | 2 | infershape.cpp:39 | 输出索引 |

---

## 10. 高性能设计分析

### 10.1 流水线模式

| 特性 | 设计 | 说明 |
|------|------|------|
| 流水段 | CopyIn → Compute → CopyOut | 标准三段式 TQue 流水 |
| 缓冲深度 | depth=1（单缓冲） | 7 TQue 各 1 深度，保守设计，UB 占用可控 |
| 标量预加载 | LoadScalars 在 Process 开头一次性完成 | 循环内不再搬入标量，避免重复 MTE2 开销 |
| 同步 | TQue EnQue/DeQue 隐式 MTE2→V→MTE3；标量 MTE2_S 显式 | 标量搬入需 GetValue（S 域），必须等 MTE2 完成 |

### 10.2 切分策略

| 层级 | 对齐 | 计算 | 说明 |
|------|------|------|------|
| 多核 | 512 元素 | blockFormer = CeilAlign(CeilDiv(dim0,usedCore), 512) | 动态分核 usedCore=min(ceil(dim0*32/32768),coreNum) |
| UB 块 | 256B(64 FP32 元素) | ubFormer = FloorAlign((ubSize-1024)/(7*4), 64) | 7 Buffer 保守 FP32 估算 |
| 尾块 | — | loopNum-1 次满块 + 1 次尾块 | Process 自行计算，不依赖 ubLoop/ubTail 字段 |

### 10.3 Buffer 管理

| Buffer | 位置 | 数量 | 大小 | 用途 |
|--------|------|------|------|------|
| varInQue_ | VECIN | 1 | ubFormer*4 | var FP32 输入 |
| accumInQue_ | VECIN | 1 | ubFormer*sizeof(InT) | accum 输入 |
| x1InQue_ | VECIN | 1 | ubFormer*sizeof(InT) | x1 输入 |
| varCopyInQue_ | VECIN | 1 | ubFormer*sizeof(VarCopyT) | var_copy FP16 输入 |
| varOutQue_ | VECOUT | 1 | ubFormer*4 | var_out FP32 输出 |
| varCopyOutQue_ | VECOUT | 1 | ubFormer*sizeof(VarCopyT) | var_copy_out FP16 输出 |
| accumOutQue_ | VECOUT | 1 | ubFormer*sizeof(InT) | accum_out 输出 |
| scalarBuf_ | VECCALC | 1 | 3*32=96B | 3 标量(lr/momentum/x2) |

总 UB 占用 ≈ ubFormer * (4+sizeof(InT)+sizeof(InT)+sizeof(VarCopyT)+4+sizeof(VarCopyT)+sizeof(InT)) + 96B

### 10.4 VF 计算优化

| 优化点 | 设计 | 说明 |
|--------|------|------|
| RegBase 路线 | asc_vf_call + Reg::* | dav-3510 VF 寄存器级计算，禁止高层 LocalTensor 运算 |
| 计算域恒 FP32 | LoadUpcastF32 / StoreDowncast | 低精度输入升 FP32 计算，输出 Cast 回原 dtype |
| 尾 repeat 掩码 | UpdateMask<float>(sreg) | 处理不足 VL=64 的尾部元素 |
| var_copy 独立更新 | UpdateVarCopy 内联 | 减去 Cast(Δv) 而非 Cast(var_out)，避免二次精度损失 |
| __simd_callee__ 拆分 | Load/Store/UpdateVarCopy 独立 | VF 内合法调用，传 RegTensor 引用 |

---

## 11. 文件清单

| 文件路径 | 行数 | 侧别 | 功能 |
|----------|------|------|------|
| op_kernel/fused_mul_apply_momentum_extern_arch35.cpp | 71 | Kernel | Kernel 入口（NPU template / CPU UT extern "C"） |
| op_kernel/arch35/fused_mul_apply_momentum_extern.h | 363 | Kernel | Kernel 类 + VF 计算函数 + 辅助函数 |
| op_kernel/arch35/fused_mul_apply_momentum_extern_tiling_data.h | 34 | Kernel | TilingData 结构体（9 字段） |
| op_kernel/arch35/fused_mul_apply_momentum_extern_tiling_key.h | 37 | Kernel | TilingKey 模板参数（USE_NESTEROV） |
| op_host/fused_mul_apply_momentum_extern_def.cpp | 122 | Host | OpDef 算子定义（7 输入 / 3 输出 / 2 属性） |
| op_host/fused_mul_apply_momentum_extern_infershape.cpp | 78 | Host | InferShape 形状推导 |
| op_host/arch35/fused_mul_apply_momentum_extern_tiling_arch35.cpp | 249 | Tiling | Tiling 实现（EleWise 切分） |
| op_graph/fused_mul_apply_momentum_extern_proto.h | 68 | Graph | REG_OP GE IR 图模式原型 |
| examples/arch35/test_geir_fused_mul_apply_momentum_extern.cpp | 188 | Example | GEIR 图模式调用示例 |
| tests/assets/golden.py | 93 | Test | Golden 参考实现（float64 高精度） |
| tests/ut/op_host/test_fused_mul_apply_momentum_extern_infershape.cpp | 74 | UT | InferShape 单元测试 |
| tests/ut/op_host/arch35/test_fused_mul_apply_momentum_extern_tiling.cpp | 404 | UT | Tiling 单元测试（K0~K3 全 TilingKey） |
| tests/ut/op_kernel/test_fused_mul_apply_momentum_extern.cpp | 200 | UT | Kernel CPU UT（标准/Nesterov/尾块） |
| tests/ut/op_kernel/fused_mul_apply_momentum_extern_tiling_def.h | 48 | UT | UT 用 TilingData 复刻 + GET_TILING_DATA_WITH_STRUCT 宏 |
