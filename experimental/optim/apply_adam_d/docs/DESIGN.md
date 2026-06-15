# ApplyAdamD 详细设计文档（ascend910b SoC 扩展）

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本：基于 REQUIREMENTS + spec.yaml + SPEC_REVIEW，完成 ascend910b 原生 AscendC kernel + host tiling/def/infershape/proto 详细设计。普通 AscendC 向量原语 + 单 tiling 策略 + 3 dtype × useNesterov（6 TilingKey）。 | 2026-06-14 | zhaohujie |

> **真值源约定**（输入优先级与字段所有权）：dtype 矩阵 / shape 约束 / invariant / boundary / tolerance / determinism 一律以 `docs/spec.yaml` 为准；语义/接口对标以现有 `optim/apply_adam_d`（arch35 + def/infershape/proto）为准；运行环境/资源/性能/接口绑定的自然语言说明取自 `docs/REQUIREMENTS.md`。本文件**不重新解释** spec-owned 字段，仅承接（见 §8「spec.yaml 一致性映射」）。

---

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | ApplyAdamD（OpType=`ApplyAdamD`，目录/核函数入口 `apply_adam_d`，TilingData `ApplyAdamDTilingData`） |
| 算子类别 | Elementwise（同形张量 + 标量参数，逐元素独立计算） |
| 支持数据类型 | bfloat16 / float16 / float32（10 输入与 3 输出 dtype 必须与 var 一致；内部统一 FP32 计算） |
| **目标芯片** | Ascend910B（实测 910B3） |
| **目标架构** | arch22（DAV_2201，npu_arch=2201，SocVersion=ASCEND910B） |
| 编程框架 | 手写 AscendC（普通向量原语 Add/Sub/Mul/Muls/Adds/Div/Sqrt/Cast + TQue/TBuf 双缓冲流水） |
| 技术路线 | SIMD/MemBase（非 RegBase）。目标架构非 DAV_3510，按「架构优先」决策走通用 SIMD 路线；**不复用** arch35 的 atvoss ElementwiseSch + DAG/MicroAPI 范式 |
| 调用方式 | 仅 GE 图模式（`REG_OP(ApplyAdamD)`）；**无 aclnn**（CMakeLists `ACLNNTYPE aclnn_exclude`） |
| 难度评估 | Level 2（多输入 Elementwise + 标量参数 + 双分支 useNesterov + 三 dtype），预计 2-3 天 |

### 1.2 算子功能

根据 Adam 算法对参数张量 `var` 做单步更新。"_d" 变体与 `ApplyAdam` 计算逻辑相同，但**除原地更新 `var` 外，额外输出更新后的 `m`、`v`**（3 个 ref 输出与对应输入原地同址）。本任务仅补 ascend910b 端侧原生实现，沿用既有 IR（算子原型已标注 DEPRECATED，不扩展功能）。

### 1.3 数学公式

来源 = `spec.yaml.math_semantics.formula`（与 arch35 kernel / proto 注释 / golden 三方核对一致）：

```
lr_t      = lr * sqrt(1 - beta2_power) / (1 - beta1_power)
m_new     = m + (1 - beta1) * (grad - m)          ≡  beta1 * m + (1 - beta1) * grad
v_new     = v + (1 - beta2) * (grad*grad - v)     ≡  beta2 * v + (1 - beta2) * grad*grad
numerator = (m_new * beta1 + (1 - beta1) * grad)  if use_nesterov  else  m_new
var_new   = var - lr_t * numerator / (epsilon + sqrt(v_new))
```

> 两分支分母均使用**更新后**的 `v_new`（CP1 定稿；spec.formula 已正确表达）。

---

## 2. 架构设计

### 2.1 逻辑视图

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_host** | 算子原型注册（10in/3out/2attr，AddConfig("ascend910b")）、Shape/Dtype 推导、Tiling（多核切分 + UB 切分 + TilingKey 选择） | `apply_adam_d_def.cpp`, `apply_adam_d_infershape.cpp`, `apply_adam_d_tiling.cpp` |
| **op_kernel** | Kernel 侧 NPU 计算逻辑：标量读取、FP32 升精度计算、Cast 回写 | `apply_adam_d.cpp`, `apply_adam_d.h`, `apply_adam_d_tiling_data.h`, `apply_adam_d_tiling_key.h` |
| **op_graph** | 图模式 IR 原型（`REG_OP(ApplyAdamD)`，10in/3out/2attr，DynamicShape/DynamicRank） | `apply_adam_d_proto.h`（自现有 `optim/apply_adam_d` 原样承接，不改 IR） |
| **op_api** | 不适用（无 aclnn，`aclnn_exclude`） | — |

**模块依赖**：

```
GE 图编译期: op_graph(proto) → op_host(_def 注册 / infershape / tiling 生成 TilingData + TilingKey)
GE 运行期:   加载按 TilingKey 实例化的 kernel 二进制 → op_kernel(apply_adam_d) 读 TilingData + 10 GM 输入 → 原地写 3 GM 输出
```

### 2.2 开发视图（experimental 落地结构，flat op_host，对标 `experimental/optim/apply_adamax`）

```
experimental/optim/apply_adam_d/
├── CMakeLists.txt                       # set(SUPPORT_COMPUTE_UNIT "ascend910b") + TILING_DIR op_host + add_modules_sources(... aclnn_exclude ...)
├── README.md                            # 算子说明（1.x 补；可对标 optim/apply_adam_d/README.md）
├── docs/                                # REQUIREMENTS / spec.yaml / SPEC_REVIEW / DESIGN(本文) / PLAN / aclnnApplyAdamD / LOG
├── op_host/
│   ├── apply_adam_d_def.cpp             # OpDef：10 输入(var,m,v,beta1_power,beta2_power,lr,beta1,beta2,epsilon,grad) / 3 输出(var,m,v) / 2 属性(use_locking,use_nesterov)，AddConfig("ascend910b")
│   ├── apply_adam_d_infershape.cpp      # InferShape4ApplyAdamD（var/m/v 各拷贝对应输入 shape）+ InferDataType
│   └── apply_adam_d_tiling.cpp          # ApplyAdamDTilingFunc：多核切分 + UB 切分 + SelectTilingKey
├── op_kernel/
│   ├── apply_adam_d.cpp                 # __global__ 入口 apply_adam_d，模板<D_T, USE_NESTEROV> 实例化
│   ├── apply_adam_d.h                   # ApplyAdamD<T, USE_NESTEROV> 类（Init/Process/CopyIn/Compute/CopyOut/LoadScalars）
│   ├── apply_adam_d_tiling_data.h       # struct ApplyAdamDTilingData
│   └── apply_adam_d_tiling_key.h        # ASCENDC_TPL_ARGS_DECL：D_T(3 dtype) × USE_NESTEROV(0,1)
├── op_graph/
│   └── apply_adam_d_proto.h             # REG_OP(ApplyAdamD)（承接现有，不改）
└── tests/.gitkeep                       # 1.4 测试设计/工程填充
```

> 说明：采用 flat `op_host/`（非 arch22 子目录），单 SoC（ascend910b），单 tiling 文件；与相邻 `apply_adamax`/`apply_adadelta` 一致，降低工程复杂度。

### 2.3 运行视图

**数据流（单 tile）**：

```
GM(var,m,v,grad)  --DataCopyPad-->  UB(in queues, T)
GM(6 scalars[1])  --DataCopyPad-->  UB(scalar bufs) --GetValue+ToFloat--> 标量寄存器(float)  [仅 Init 一次]
  │
  ├─ FP32 路径(T=float): reinterpret 直接计算
  └─ FP16/BF16 路径: Cast(T→fp32) → 计算 → Cast(fp32→T, RINT)
  │
  │ 向量计算(Muls/Mul/Adds/Add/Sub/Sqrt/Div) 全程 FP32
  ▼
UB(out queues, T)  --DataCopyPad-->  GM(var,m,v)  [原地/ref 同址]
```

**执行流程**：

```
GE 图编译: InferShape(var/m/v=对应输入shape) → InferDataType(=输入dtype) → Tiling(GetCoreNumAiv 多核切分 + UB 切分 + 读 use_nesterov attr 选 TilingKey)
GE 运行:   按 TilingKey 选 <D_T,USE_NESTEROV> 实例 → Init(读 6 标量+预计算 lr_t) → Process(逐 tile CopyIn→Compute→CopyOut)
```

### 2.4 分支场景覆盖表

| 维度 | 取值 | 处理策略 |
|------|------|---------|
| dtype | float32 | TilingKey D_T=C_DT_FLOAT；reinterpret 为 float 直接 FP32 计算，无 Cast |
| dtype | float16 | TilingKey D_T=C_DT_FLOAT16；Cast-up→FP32 计算→Cast-down(RINT) |
| dtype | bfloat16 | TilingKey D_T=C_DT_BF16；Cast-up→FP32 计算→Cast-down(RINT) |
| useNesterov | false | `if constexpr(USE_NESTEROV==0)` numerator = m_new |
| useNesterov | true | `if constexpr(USE_NESTEROV==1)` numerator = m_new*beta1 + (1-beta1)*grad |
| shape rank | 0/1/2..8 | Elementwise 按元素总数 `GetShapeSize()` 拍平为 1D；rank=0 标量经 EnsureNotScalar 视作 [1] |
| 空 Tensor | totalNum=0 | tiling 设 usedCoreNum=1、blockLength=0；kernel `Process` 早退（输出空） |
| 对齐 | 对齐/非对齐尾块 | 统一 DataCopyPad（按字节 blockLen，自动处理非 32B 对齐尾块），无需 K_ALIGN 分支 |

> 6 个 TilingKey 组合 = 3 dtype × 2 useNesterov，覆盖完整 dtype × 分支矩阵；尾块/空 tensor/rank 退化由 tiling + kernel 运行时处理，不增设额外 TilingKey。

---

## 3. 实现方案

### 3.1 模板划分总览

**模板参数定义（`op_kernel/apply_adam_d_tiling_key.h`）**：

| 参数 | 类型 | 取值范围 | 说明 |
|-----|------|---------|------|
| `D_T` | DataType | {C_DT_FLOAT16, C_DT_BF16, C_DT_FLOAT} | var 数据类型（=所有 10 输入/3 输出 dtype），绑定 `ASCENDC_TPL_INPUT(0)` |
| `USE_NESTEROV` | UINT | {0, 1} | 是否 Nesterov 更新（编译期分支） |

```cpp
// apply_adam_d_tiling_key.h
#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(ApplyAdamD,
    ASCENDC_TPL_DATATYPE_DECL(D_T, C_DT_FLOAT16, C_DT_BF16, C_DT_FLOAT, ASCENDC_TPL_INPUT(0)),
    ASCENDC_TPL_UINT_DECL(USE_NESTEROV, 8, ASCENDC_TPL_UI_LIST, 0, 1)
);
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T, C_DT_FLOAT16), ASCENDC_TPL_UINT_SEL(USE_NESTEROV, ASCENDC_TPL_UI_LIST, 0, 1)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T, C_DT_BF16),    ASCENDC_TPL_UINT_SEL(USE_NESTEROV, ASCENDC_TPL_UI_LIST, 0, 1)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T, C_DT_FLOAT),   ASCENDC_TPL_UINT_SEL(USE_NESTEROV, ASCENDC_TPL_UI_LIST, 0, 1))
);
```

**模板划分表（6 组合，单一 tiling 策略）**：

| 组合 | D_T | USE_NESTEROV | 计算路径 | 语义对齐 arch35 TilingKey |
|-----|-----|--------------|---------|---------------------------|
| K(fp16,0) | C_DT_FLOAT16 | 0 | Cast-up + 非nesterov | 101 + useNesterov=0 |
| K(fp16,1) | C_DT_FLOAT16 | 1 | Cast-up + nesterov | 101 + useNesterov=1 |
| K(bf16,0) | C_DT_BF16 | 0 | Cast-up + 非nesterov | 102 + useNesterov=0 |
| K(bf16,1) | C_DT_BF16 | 1 | Cast-up + nesterov | 102 + useNesterov=1 |
| K(fp32,0) | C_DT_FLOAT | 0 | reinterpret + 非nesterov | 103 + useNesterov=0 |
| K(fp32,1) | C_DT_FLOAT | 1 | reinterpret + nesterov | 103 + useNesterov=1 |

> 验证：每个 (shape, dtype, use_nesterov) 输入恰好命中 1 个 TilingKey，无遗漏、无重叠（dtype 三档互斥 × nesterov 二值互斥）。tiling 读 `var` dtype 选 D_T、读 `use_nesterov` attr 选 USE_NESTEROV。

### 3.2 TilingData 结构体

**文件**：`op_kernel/apply_adam_d_tiling_data.h`

```cpp
struct ApplyAdamDTilingData {
    int64_t totalNum    = 0;   // var 元素总数（= GetShapeSize，rank 拍平后）
    int64_t blockFactor = 0;   // 每核元素数（按 32B/sizeof(T) 对齐）
    int64_t ubFactor    = 0;   // 单次 UB loop 元素数（tileLen）
};
```

> 6 个标量参数（beta1_power/beta2_power/lr/beta1/beta2/epsilon）**不进 TilingData**——它们是运行期 GM 张量输入，host tiling 无法读其数值，由 kernel 在 GM 侧读取（见 §3.4 LoadScalars）。`use_nesterov` 仅用于选 TilingKey（编译期模板参数），不必落 TilingData。TilingData struct 名 host↔kernel 一致（`REGISTER_TILING_DEFAULT(ApplyAdamDTilingData)` / `GET_TILING_DATA_WITH_STRUCT`）。

### 3.3 Host 侧 Tiling（单一策略：元素总数多核切分 + UB 切分）

**文件**：`op_host/apply_adam_d_tiling.cpp`，对标 `experimental/optim/apply_adamax/op_host/apply_adamax_tiling.cpp`。

**步骤**：
1. **GetPlatformInfo**：`platform_ascendc::PlatformAscendC` → `GetCoreNumAiv()` 取 coreNum（**禁止写死核数**）、`GetCoreMemSize(UB, ubSize)`。
2. **GetShapeAttrsInfo**：取 `var` dtype + `GetShapeSize()`（经 `EnsureNotScalar`：0-dim→[1]）。校验 dtype ∈ {DT_FLOAT, DT_FLOAT16, DT_BF16}，否则 `GRAPH_FAILED`（对应 spec error_code `dtype_not_supported`）。
2.5. **CheckInputContract（轻量输入契约校验）**：在计算任何 GM 偏移前置校验 kernel `Init` 所依赖的契约（kernel 用 var 的 `totalNum` 给 m/v/grad 设 GM 长度，契约被违反将导致 kernel OOB 读 GM）——
   - **张量同形**：m(1)/v(2)/grad(9) 的 storage shape 与 var 完全相同（同 rank 同各维），否则 `GRAPH_FAILED`（spec `shape_mismatch`）；
   - **标量 size==1**：beta1_power(3)/beta2_power(4)/lr(5)/beta1(6)/beta2(7)/epsilon(8) 的 `GetShapeSize()==1`（兼容 rank-0 `[]` 与 `[1]`），否则 `GRAPH_FAILED`（spec `shape_mismatch`）；
   - **同 dtype**：10 个输入 dtype 与 var 一致（var dtype 已在步 2 校验 ∈ {fp32,fp16,bf16}），否则 `GRAPH_FAILED`（spec `dtype_not_supported`）。
   纯只读比对，对合法输入零行为变化（tiling 输出逐字节不变，不改变 6 TilingKey 选择与 blockDim/blockFactor 计算）；契约被违反时 tiling 失败 → 不下发 kernel → 杜绝 OOB。
3. **多核切分（含 min-work-per-core 限核，性能优化 v3.2）**：`alignElem = 32B / sizeof(T)`（fp32:8，fp16/bf16:16）。先按每核最小元素下限求期望核数 `wantCore = clamp(CeilDiv(totalNum, MIN_ELEM_PER_CORE=2048), 1, coreNum)`，再 `blockFactor = CeilAlign(CeilDiv(totalNum, wantCore), alignElem)`、`usedCoreNum = CeilDiv(totalNum, blockFactor)`、`SetBlockDim(usedCoreNum)`。空 tensor（totalNum=0）：usedCoreNum=1、blockFactor=0（kernel 早退）；`totalNum < alignElem`：单核。**限核动因**：小 shape 摊到全部 AIV 核时，每核 launch/标量加载/同步固定开销主导（builtin n=4096 仅用 2–4 核），故按每核≥2048 元素 cap 核数；大/中 shape（≥ coreNum×2048）仍占满 coreNum，不影响其带宽并行度。不改变 6 TilingKey 语义与精度，仅调 blockDim/blockFactor 派发。
4. **UB 切分**：`availableUb = ubSize - RESERVED_UB`；`ubFactor = FloorAlign(availableUb / bytePerElem, 256)`，下限 `alignElem`。`bytePerElem` = 64（fp32）/ 52（fp16/bf16）（推导见 §3.7 UB 预算表）。`RESERVED_UB = 48KB`（系统预留 + 标量 buffer + 同步开销，对标 adamax）。
5. **SelectTilingKey**：`D_T` = dtype→{C_DT_FLOAT16/C_DT_BF16/C_DT_FLOAT}；`USE_NESTEROV` = `GetAttrs()->GetAttrPointer<bool>(use_nesterov idx)`（attr 顺序：use_locking=0、use_nesterov=1）；`ASCENDC_TPL_SEL_PARAM(context, dtypeKey, useNesterov)`。
6. **Workspace**：`GetWorkspaceSizes(1)[0] = 0`（仅系统预留，无额外算子 workspace；对应 spec/REQUIREMENTS §8.2）。

> `IMPL_OP_OPTILING(ApplyAdamD).Tiling(ApplyAdamDTilingFunc).TilingParse<...>(...)`。OpType `ApplyAdamD` 与 def/proto/ascendc_config 逐字节一致。

### 3.4 Kernel 侧设计（`op_kernel/apply_adam_d.{cpp,h}`）

#### 3.4.1 入口（`apply_adam_d.cpp`）

GM_ADDR 布局固定 = 10 输入 + 3 输出 + workspace + tiling（与 arch35 入口、proto 10in/3out 一致）：

```cpp
template <typename D_T, int USE_NESTEROV>
__global__ __aicore__ void apply_adam_d(
    GM_ADDR var, GM_ADDR m, GM_ADDR v,
    GM_ADDR beta1_power, GM_ADDR beta2_power, GM_ADDR lr,
    GM_ADDR beta1, GM_ADDR beta2, GM_ADDR epsilon, GM_ADDR grad,
    GM_ADDR varOut, GM_ADDR mOut, GM_ADDR vOut,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ApplyAdamDTilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyAdamDTilingData, tilingData, tiling);
    NsApplyAdamD::ApplyAdamD<D_T, USE_NESTEROV> op;
    op.Init(var, m, v, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad,
            varOut, mOut, vOut, &tilingData);
    op.Process();
}
```

#### 3.4.2 类设计（`apply_adam_d.h`）

```cpp
template <typename T, int USE_NESTEROV>
class ApplyAdamD {
    static constexpr int32_t BUFFER_NUM = 2;                 // double buffer
    static constexpr bool IS_FP16 = !AscendC::IsSameType<T, float>::value;  // fp16/bf16 → 需 Cast
public:
    __aicore__ inline void Init(...);   // 见 3.4.3
    __aicore__ inline void Process();   // for tile: CopyIn → Compute → CopyOut
private:
    __aicore__ inline void LoadScalars(...);  // GM 读 6 标量 + 预计算 lr_t 等
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

    TPipe pipe;
    TQue<QuePosition::VECIN,  BUFFER_NUM> inQueVar, inQueM, inQueV, inQueGrad;   // 4 输入张量队列
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueVar, outQueM, outQueV;          // 3 输出张量队列
    TBuf<TPosition::VECCALC> tmpABuf, tmpBBuf;                                  // 2 fp32 中间缓冲
    TBuf<TPosition::VECCALC> castVarBuf, castMBuf, castVBuf, castGradBuf;       // 仅 IS_FP16：4 fp32 Cast-up 缓冲
    TBuf<TPosition::VECCALC> scalarBuf;                                         // 32B：标量 GM 读取暂存（草图，实际见下注）
    GlobalTensor<T> varGm, mGm, vGm, gradGm, varOutGm, mOutGm, vOutGm;
    // 标量（FP32，Init 读入）：
    float lrT_=0, beta1_=0, beta2_=0, eps_=0, oneMinusBeta1_=0, oneMinusBeta2_=0;
    int64_t blockLength_=0, ubLength_=0;
};
```

> **实现差异（草图 vs 落地）**：本节为蓝图草图；标量暂存 buffer 的实际落地为 `scalarBufT`（6×32B，承 6 个 dtype 原值）+ `scalarBufF`（fp32，承向量 Cast 升精度结果），lr_t 的 sqrt 与标量读取方式亦有微调。**实际实现以 `apply_adam_d.h` 为准，偏差原因逐项见 [INTEGRATION_REPORT.md §6 偏差表](INTEGRATION_REPORT.md)（#1 标量 sqrt / #2 标量 Cast vs ToFloat）。**

#### 3.4.3 Init + LoadScalars（标量按标量读取处理）

- 多核 offset：`blockLength_ = min(blockFactor, totalNum - blockFactor*GetBlockIdx())`（<0 归 0）；`offset = blockFactor*GetBlockIdx()`；7 个张量 GM `SetGlobalBuffer(ptr+offset, blockLength_)`。
- `InitBuffer`：4 入队列 + 3 出队列各 `BUFFER_NUM * ubFactor * sizeof(T)`；`tmpA/tmpB` 各 `ubFactor*sizeof(float)`；IS_FP16 时再开 4 个 `ubFactor*sizeof(float)` Cast 缓冲；`scalarBuf` 32B。
- **LoadScalars（每核 Init 一次，off 热路径）**：6 个标量是 GM 上的 [1] 张量。逐个 `gmScalar.SetGlobalBuffer((__gm__ T*)ptr, 1)` → `DataCopyPad` 到 `scalarBuf`（blockLen=`sizeof(T)`）→ MTE2→S 同步（`SetFlag/WaitFlag<HardEvent::MTE2_S>`）→ `LocalTensor<T>::GetValue(0)` → `ToFloat()`（bf16/fp16）或直接（fp32）转 float。
  - 预计算：`oneMinusBeta1_ = 1 - beta1`；`oneMinusBeta2_ = 1 - beta2`；`beta1_/beta2_/eps_` 存原值。
  - `lr_t = lr * sqrt(1 - beta2_power) / (1 - beta1_power)`：标量 `*`、`/` 走标量单元；`sqrt(1-beta2_power)` 用 1 元素向量 Sqrt 求标量（`Duplicate(1-beta2_power)` 到 `scalarBuf` fp32 → `Sqrt` → MTE/V→S 同步 → `GetValue(0)`），对标 `apply_adam_w_v2_fp.h::ScalarPow`（1-block 向量算 + GetValue）。**落地差异（L1）**：实际改用 device 标量 `sqrt(float)`（主仓先例可用、更简洁、var max_rel=0），见 [INTEGRATION_REPORT.md §6 #1](INTEGRATION_REPORT.md)。`ToFloat()`（上一条）落地改向量 `Cast`，见 §6 #2。
  - 与 arch35/TBE/golden 一致：不对 `(1-beta1_power)`、`v_new` 做零分母/负值兜底（依赖外部合法输入，已诚实声明于 README §约束 / spec extreme_inputs）；可选 epsilon 下限 floor（对标 adamax，避免 0/0，不改变正常数值结果）——实测 max_rel=0，未加（见 [INTEGRATION_REPORT.md §6](INTEGRATION_REPORT.md)）。

> **API 黑名单规避**：不用 `GlobalTensor::GetValue()`（黑名单，效率极低，热路径禁用）；改用 `DataCopyPad` 搬入 UB + `LocalTensor::GetValue()` 读取（UB 读取允许；且仅 Init 一次性 6 标量，非热路径）。`apply_adam_w_v2_fp.h` 直接用 `GlobalTensor::GetValue(0)` 作为一次性标量读，可作备选，但本设计默认走 DataCopyPad 以符合最佳实践。

#### 3.4.4 Compute（FP32 内部计算，逐元素映射 §1.3 公式）

设 `n = currentNum`，工作张量均为 fp32（FP32 路径 reinterpret，FP16/BF16 路径先 `Cast(fp32, T, CAST_NONE, n)` 升精度到 castVar/castM/castV/castGrad）：

| # | 计算步骤 | 公式 | AscendC API 序列（count-based level-2） |
|---|---------|------|------------------------------------------|
| 1 | m_new | `beta1*m + (1-beta1)*grad` | `Muls(tmpA, m, beta1_, n)`; `Muls(tmpB, grad, oneMinusBeta1_, n)`; `Add(m_out_f, tmpA, tmpB, n)` |
| 2 | v_new | `beta2*v + (1-beta2)*grad²` | `Mul(tmpA, grad, grad, n)`; `Muls(tmpA, tmpA, oneMinusBeta2_, n)`; `Muls(tmpB, v, beta2_, n)`; `Add(v_out_f, tmpA, tmpB, n)` |
| 3a | numerator (USE_NESTEROV==0) | `m_new` | 直接用 m_out_f（不写脏，见步 5 先 Muls 到 tmp） |
| 3b | numerator (USE_NESTEROV==1) | `m_new*beta1 + (1-beta1)*grad` | `Muls(tmpA, m_out_f, beta1_, n)`; `Muls(tmpB, grad, oneMinusBeta1_, n)`; `Add(tmpA, tmpA, tmpB, n)` → num∈tmpA |
| 4 | denom | `epsilon + sqrt(v_new)` | `Sqrt(tmpB, v_out_f, n)`; `Adds(tmpB, tmpB, eps_, n)` |
| 5 | var_new | `var - lr_t * num / denom` | `Muls(numScratch, num, lrT_, n)`; `Div(numScratch, numScratch, tmpB, n)`; `Sub(var_out_f, var_f, numScratch, n)` |

- 非nesterov：步 5 的 `numScratch = tmpA`，`Muls(tmpA, m_out_f, lrT_, n)` 使 m_out_f 保持 m_new 不被污染（m_out_f 需原样写出）。
- nesterov：num 已在 tmpA（步 3b），步 4 复用 tmpB（grad*oneMinusBeta1 已被 Add 消费），步 5 `Muls(tmpA, tmpA, lrT_, n)`。
- FP16/BF16 路径：m_new→castM、v_new→castV、var_new→castVar 原位计算，末尾 `Cast(mOut, castM, CAST_RINT, n)` / `Cast(vOut, castV, CAST_RINT, n)` / `Cast(varOut, castVar, CAST_RINT, n)` 降回 T。
- 队列同步：CopyIn/Compute/CopyOut 经 TQue `EnQue/DeQue` 管理 MTE2/V/MTE3 跨阶段事件；Compute 内依赖串行的向量算子之间按 `auto_sync` 策略或显式 `PipeBarrier<PIPE_V>` 保序（取决于 ascendc_config 的 auto_sync，详见 §5.1 风险）。

#### 3.4.5 CopyIn / CopyOut / Process

- CopyIn：`DataCopyPad(local, gm[progress*ubFactor], DataCopyExtParams{1, currentNum*sizeof(T),0,0,0}, DataCopyPadExtParams<T>{false,0,0,0})`，4 个输入张量；`EnQue`。
- CopyOut：`DeQue` → `DataCopyPad(gm[progress*ubFactor], local, DataCopyExtParams{1, currentNum*sizeof(T),0,0,0})`，3 个输出张量原地写回；`FreeTensor`。
- Process：`if (blockLength_<=0) return;`（空 tensor/越界核早退）；`loopCount = CeilDiv(blockLength_, ubFactor)`；尾 loop `currentNum = blockLength_ - ubFactor*i`。

### 3.5 dtype 支持方案

| dtype | TilingKey D_T | 存储 T | 内部计算 | Cast 策略 |
|-------|---------------|--------|---------|-----------|
| float32 | C_DT_FLOAT | float | FP32 直接 | 无 Cast（reinterpret LocalTensor<float>） |
| float16 | C_DT_FLOAT16 | half | FP32 | Cast-up `CAST_NONE`，Cast-down `CAST_RINT` |
| bfloat16 | C_DT_BF16 | bfloat16_t | FP32 | Cast-up `CAST_NONE`，Cast-down `CAST_RINT` |

三档与 arch35（`ApplyAdamDDagFusion<T, U=float>`：`Cast<U,T,CAST_MODE_NONE>` 升 / `Cast<T,U,CAST_MODE_RINT>` 降，bf16/fp16 标量 `ToFloat`）+ golden（bf16/fp16 `astype(float32)` 计算后转回）一致。内部 FP32 计算是满足社区精度阈值（§8）的关键。

### 3.6 API 映射与验证记录

> 取证语料根 `ASCEND_RETRIEVAL_ROOT=/home/zhj-container/repo/Personal/retrieval-system`。arch 支持事实见 `corpus/arch-facts.json`：Atlas A2/A3（ascend910b, npu_arch=2201）支持 `half / bfloat16_t / float`。签名取自 `corpus/signatures/`（asc-devkit 头），例代码取自相邻 oplib 算子。

| 计算步骤 | API | 参数签名（count-based level-2） | 平台(DAV_2201) | 取证出处 |
|---------|-----|--------------------------------|----------------|---------|
| 加 | `Add` | `Add(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, const int32_t& count)` | ✅ | signatures/`basic_api__kernel_operator_vec_binary_intf.h`；例：`apply_adamax.h`、`apply_adadelta.h` |
| 减 | `Sub` | `Sub(dst, src0, src1, count)` | ✅ | 同上 binary_intf；例：adamax/adadelta、`apply_adam_w_v2_fp.h` |
| 乘 | `Mul` | `Mul(dst, src0, src1, count)` | ✅ | 同上 binary_intf；例：adadelta（grad²） |
| 除 | `Div` | `Div(dst, src0, src1, count)` | ✅ | 同上 binary_intf（count 重载）；例：adamax/adadelta |
| 标量乘 | `Muls` | `Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src, const U& scalarValue, const int32_t& count)` | ✅ | signatures/`basic_api__kernel_operator_vec_binary_scalar_intf.h`；例：adamax/adadelta |
| 标量加 | `Adds` | `Adds(const LocalTensor<T>& dst, const LocalTensor<T>& src, const U& scalarValue, const int32_t& count)` | ✅ | 同上 binary_scalar_intf；例：adamax(`+epsilon`)、adadelta |
| 开方 | `Sqrt` | `Sqrt(const LocalTensor<T>& dst, const LocalTensor<T>& src, const int32_t& count)` | ✅ | signatures/`basic_api__kernel_operator_vec_unary_intf.h`；例：adadelta、`ops-math/math/sqrt.md` |
| 精度转换 | `Cast` | `Cast(const LocalTensor<T>& dst, const LocalTensor<U>& src, const RoundMode& roundMode, const uint32_t count)` | ✅ | signatures/`basic_api__kernel_operator_vec_vconv_intf.h`；bf16↔fp32 例：`apply_adam_w_v2`（910b builtin，bf16 TilingKey 101/102） |
| 标量广播填充 | `Duplicate` | `Duplicate(dst, scalar, count)`（仅 lr_t 标量 sqrt 辅助，1 元素） | ✅ | signatures/`basic_api__kernel_operator_vec_duplicate_intf.h`；例：`apply_adam_w_v2_fp.h::ScalarPow` |
| GM↔UB 搬运 | `DataCopyPad` | 入：`DataCopyPad(LocalTensor<T>&, GlobalTensor<T>&, DataCopyExtParams&, DataCopyPadExtParams<T>&)`；出：`DataCopyPad(GlobalTensor<T>&, LocalTensor<T>&, DataCopyExtParams&)` | ✅ | 例：`apply_adamax.h`(185-192/293-297)、`apply_adadelta.h`(154-164/278-286)（同 experimental 树，同 target） |
| 标量 GM 读 | `GlobalTensor::SetGlobalBuffer` + `LocalTensor::GetValue` | `SetGlobalBuffer(__gm__ PrimType*, uint64_t)` + UB `GetValue(0)` | ✅ | signatures/`basic_api__kernel_tensor.h`(SetGlobalBuffer)；标量读例：`apply_adam_w_v2_fp.h`(95-96) |
| 队列/缓冲 | `TQue`/`TBuf`/`TPipe` | `TQue<QuePosition,BufNum>`、`TBuf<TPosition::VECCALC>`、`pipe.InitBuffer(...)` | ✅ | 例：adamax/adadelta（VECIN/VECOUT/VECCALC 双缓冲） |

**验证检查清单**：
- [x] 已确认各 API 在 ascend910b（DAV_2201）可用：基础 Add/Sub/Mul/Div/Muls/Adds/Sqrt/Cast 无 `__ASC_USE_RESERVED_UBUF__` 架构限制（限制仅见于 AddRelu/MulAddRelu 等 3510 融合算子）；bf16/fp16/fp32 均在 A2/A3 dtype 支持表内。
- [x] 已确认支持所需 dtype（fp32 直接；fp16/bf16 经 Cast 到 fp32 计算）。
- [x] 已确认参数签名与 asc-devkit 头一致（count-based level-2 重载）。
- [x] 已确认对齐/约束：DataCopyPad 按字节 blockLen 处理非 32B 对齐尾块（无需 Compare 类 256B 约束）；UB 预算见 §3.7。
- [⚠] bf16 在 ascend910b 上的 Cast 与全链路：arch-facts 标 A2/A3 支持 bf16 且 `apply_adam_w_v2`(910b) 有 bf16 路径；相邻 910b/950 标准原语样例仅跑过 fp16/fp32，**bf16 全链路在迭代一穿刺中 smoke 验证**（见 PLAN）。
- 替代方案：若标量 `DataCopyPad`+UB `GetValue` 在某 dtype 上行为异常，回退 `apply_adam_w_v2` 的 `GlobalTensor::GetValue(0)` 一次性读。

### 3.7 内存管理与 UB 预算

**单元素 UB 占用推导（含双缓冲）**：

| 缓冲 | 数量 × 倍数 | FP32(T=4B) | FP16/BF16(T=2B) |
|------|-------------|------------|-----------------|
| 输入队列 var/m/v/grad | 4 × BUFFER_NUM(2) × sizeof(T) | 32 B | 16 B |
| 输出队列 var/m/v | 3 × 2 × sizeof(T) | 24 B | 12 B |
| Cast-up 缓冲(仅 fp16/bf16) | 4 × 1 × 4B | — | 16 B |
| 中间 tmpA/tmpB | 2 × 1 × 4B | 8 B | 8 B |
| **每元素合计 bytePerElem** | | **64 B** | **52 B** |

**UB 容量验证（DAV_2201，UB=192KB）**：

| 平台 | 总 UB | RESERVED_UB | availableUb | ubFactor(fp32) | ubFactor(fp16/bf16) | 峰值占用 | 结论 |
|------|-------|-------------|-------------|----------------|---------------------|---------|------|
| DAV_2201 | 192 KB | 48 KB | 144 KB | `FloorAlign(147456/64,256)=2304` | `FloorAlign(147456/52,256)=2816` | fp32: 2304×64=144KB；fp16: 2816×52≈143KB | ≤192KB ✅ |

- 标量 scalarBuf（32B×按需）+ 同步事件开销 < RESERVED_UB(48KB)，余量充足。
- **Workspace**：0（仅系统预留，无额外算子 workspace）。
- 核数：`GetCoreNumAiv()` 动态获取（禁止写死），`SetBlockDim(usedCoreNum)`。

### 3.8 host/kernel 文件清单与命名一致性

| 交付件 | 路径 | 关键标识（须逐字节一致） |
|--------|------|--------------------------|
| 算子定义 | `op_host/apply_adam_d_def.cpp` | `class ApplyAdamD : public OpDef` + `OP_ADD(ApplyAdamD)`；`AddConfig("ascend910b", cfg)`；`ExtendCfgInfo("opFile.value","apply_adam_d")` |
| InferShape | `op_host/apply_adam_d_infershape.cpp` | `IMPL_OP_INFERSHAPE(ApplyAdamD)` + `IMPL_OP(ApplyAdamD).InferDataType(...)` |
| Tiling | `op_host/apply_adam_d_tiling.cpp` | `IMPL_OP_OPTILING(ApplyAdamD)`；`REGISTER_TILING_DATA_CLASS` 经 `REGISTER_TILING_DEFAULT(ApplyAdamDTilingData)`（kernel 侧） |
| TilingData | `op_kernel/apply_adam_d_tiling_data.h` | `struct ApplyAdamDTilingData`（host↔kernel 同名） |
| TilingKey | `op_kernel/apply_adam_d_tiling_key.h` | `ASCENDC_TPL_ARGS_DECL(ApplyAdamD, ...)`（OpType 名一致） |
| Kernel 入口 | `op_kernel/apply_adam_d.cpp` | `__global__ __aicore__ void apply_adam_d(...)`（snake_case = OpType） |
| Kernel 实现 | `op_kernel/apply_adam_d.h` | `namespace NsApplyAdamD { class ApplyAdamD<T,USE_NESTEROV> }` |
| IR 原型 | `op_graph/apply_adam_d_proto.h` | `REG_OP(ApplyAdamD)`（承接现有，10in/3out/2attr，不改） |

**跨组件不变量**：OpType `ApplyAdamD`（PascalCase，大小写敏感）在 def(`OP_ADD`)/tiling(`IMPL_OP_OPTILING`)/proto(`REG_OP`)/ascendc_config(`"name"`) 处逐字节一致；核函数入口 `apply_adam_d`（snake_case），`ExtendCfgInfo("opFile.value","apply_adam_d")` 与 kernel 文件名一致；`ApplyAdamDTilingData` host↔kernel 同名。

### 3.9 CMakeLists 与注册要点

**`experimental/optim/apply_adam_d/CMakeLists.txt`**（对标 `apply_centered_rms_prop` flat op_host + ascend910b 单芯片，1:1 锁步）：

```cmake
set(SUPPORT_COMPUTE_UNIT "ascend910b")
set(SUPPORT_TILING_DIR "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE apply_adam_d ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR} DISABLE_IN_OPP TRUE)
```

- `ACLNNTYPE aclnn_exclude`：不生成 aclnn 公共头（图模式算子，无 aclnn），与相邻 adamax/adadelta + 现有 optim/apply_adam_d 一致。
- `DISABLE_IN_OPP TRUE`：不并入已部署 OPP。
- COMPUTE_UNIT(ascend910b) : TILING_DIR(op_host) 严格 1:1。
- op_graph 子目录（proto）：随 OPTYPE 编译图原型（承接现有 `optim/apply_adam_d/op_graph` 模式）。

**kernel 二进制注册（`scripts/kernel/binary_config/ascendc_config.json`）**：
- 现有第 139 行：`{"name":"ApplyAdamD", "compute_units":["ascend950"], "auto_sync":false, "compile_options":{"ascend950":["--cce-simd-vf-fusion=true","--cce-simd-at-voss=true"]}, "impl_mode":""}`。
- 本任务需让 ApplyAdamD 在 **ascend910b** 也能出二进制：为 ascend910b 增补编译单元。**注意**：`--cce-simd-vf-fusion/at-voss` 为 arch35(atvoss)专用，标准 AscendC 路径不得带；ascend910b 的 compile_options 应为空或仅通用项。
- ⚠ **OpType 共用 + auto_sync 冲突**为关键工程风险，见 §5.1，于迭代一穿刺敲定具体写法（独立条目 / per-SoC compile_options / auto_sync 取值）。

---

## 4. 性能优化

### 4.1 并行策略
- 按元素总数多核切分，`GetCoreNumAiv()` 动态取核数，负载均衡（`blockFactor` 对齐 32B，尾核处理余量）。
- **min-work-per-core 限核（v3.2 性能优化）**：每核最小元素下限 `MIN_ELEM_PER_CORE=2048`，`wantCore = clamp(CeilDiv(totalNum,2048),1,coreNum)`。小 shape 不再摊到全部 AIV 核，削减启动/同步固定开销（对标 builtin n=4096 用 2–4 核）；大/中 shape 仍占满 coreNum。详见 §3.3 步骤 3。
- 纯逐元素，无跨核依赖、无 Reduce、无原子累加。

### 4.2 流水线设计
- TQue 双缓冲（BUFFER_NUM=2）：CopyIn(MTE2) / Compute(V) / CopyOut(MTE3) 三级流水重叠。
- UB 单次处理 ubFactor 元素（fp32≈2304 / fp16≈2816），分 loop 覆盖整核数据。
- 标量仅 Init 读一次，不入热路径。
- 带宽受限 Elementwise：性能软目标 ≤ 0.6× builtin 基线（REQUIREMENTS §7，非门禁，1.x/验收阶段实测上报）。

---

## 5. 风险评估

### 5.1 工程/构建风险
- **OpType `ApplyAdamD` 共用 + ascendc_config auto_sync 冲突**（HIGH）：主仓 arch35 条目用 `auto_sync:false` + atvoss 编译选项；910b 标准 AscendC 路径需 auto_sync 行为不同。应对：迭代一穿刺确认 910b 编译单元的 auto_sync/compile_options；若 auto_sync=false，Compute 内依赖向量算子加显式 `PipeBarrier<PIPE_V>`（对标 `apply_adam_w_v2_fp.h`），标量 GM 读加 `HardEvent::MTE2_S` 同步。experimental 与主仓为互斥构建模式（ENABLE_EXPERIMENTAL on/off），不在同一次构建重复注册 OpType。
- **experimental kernel 注册路径**（MED）：相邻 adamax/adadelta 无 op_kernel/CMakeLists.txt 且未进 ascendc_config；本算子沿用主仓 `op_kernel/CMakeLists.txt::add_kernel_sources(COMPUTE_UNITS ascend910b)` 或 ascendc_config 条目，二者择一于穿刺确认能出 910b 二进制。

### 5.2 精度风险
- **bf16 社区阈值较宽（2⁻⁷）**（MED）：依赖内部 FP32 计算保证；迭代一 bf16 穿刺 smoke 验证 Cast 全链路。
- **lr_t 标量 sqrt 实现**（LOW）：蓝图用 1 元素向量 Sqrt + GetValue（对标 apply_adam_w_v2 ScalarPow）；**实际落地改用 device 标量 `sqrt(float)`**（主仓 910b 先例已证可用，更简洁，var max_rel=0），见 [INTEGRATION_REPORT.md §6 #1](INTEGRATION_REPORT.md)。
- **零分母/负 v**（LOW）：与 TBE/arch35/golden 一致不兜底（依赖合法输入，已诚实声明于 README §约束 / spec extreme_inputs）；epsilon 可选 floor 防 0/0，不改变正常数值——实测 max_rel=0，未加（[INTEGRATION_REPORT.md §6](INTEGRATION_REPORT.md)）。

### 5.3 测试侧提示（移交 1.4，非本设计实现项）
- 现有 `optim/apply_adam_d/tests/assets/golden.py` 第 69 行 nesterov 分支误用未定义 `v_hat`（应 `v_new`，会 NameError）。spec.formula 已正确用更新后 v；**1.4 测试设计须修正 golden 为 `np.sqrt(v_new)`**，勿照搬旧 golden。

---

## 6. 交付件清单

**必需**：`CMakeLists.txt`、`op_host/{_def,_infershape,_tiling}.cpp`、`op_kernel/{apply_adam_d.cpp,apply_adam_d.h,_tiling_data.h,_tiling_key.h}`、`op_graph/apply_adam_d_proto.h`、`README.md`、`tests/`（1.4 填充）、`scripts/kernel/binary_config/ascendc_config.json` 的 ascend910b 注册增补。

**可选**：`examples/test_geir_apply_adam_d.cpp`（图模式调用示例，对标主仓）；`docs/aclnnApplyAdamD.md`（已存在，说明无 aclnn）。

---

## 7. 迭代规划（详见 PLAN.md）

| 迭代 | 目标 | 代码开发 | UT/穿刺 |
|------|------|---------|---------|
| 迭代一 | 骨架 + 穿刺 | 1 主线 TilingKey K(fp16,0) 全链路 + 穿刺其余 dtype/nesterov 分支 | 主线核心路径 UT + 3 穿刺（bf16/fp32 Cast、nesterov 分支、空/边界） |
| 迭代二 | 整合 | 全 6 TilingKey 整合（3 dtype × 2 nesterov 模板化） | Tiling 分支 + dtype 全覆盖 UT |
| 迭代三 | 全覆盖 | 边界/极值处理收口 + 性能调优 | 全 dtype + 边界(空/rank0/高rank) + 极值(NaN/全零/极小eps) UT/ST |

---

## 8. spec.yaml 一致性映射

> 逐项列出 spec-owned 字段在本设计的承接位置；未承接项说明原因。**无任何字段从 REQUIREMENTS 重新解释后覆盖 spec。**

| spec.yaml 字段 | spec 取值 | DESIGN 承接位置 | 一致性 |
|----------------|-----------|-----------------|--------|
| `op.category` / `op.paradigms` | elementwise / [Elementwise] | §1.1 算子类别、§2.4 分支、单 tiling 策略 | ✓ |
| `op.platform_constraints.supported_chips` | [Ascend910B] | §1.1 目标芯片、§3.9 AddConfig("ascend910b") | ✓ |
| `inputs`（10 个，dtype_set [bf16,fp16,fp32]，张量 ...a / 标量 [1]） | var,m,v,beta1_power,beta2_power,lr,beta1,beta2,epsilon,grad | §3.4.1 入口 10 GM 入参、§3.4.3 标量按 [1] 读取、§3.8 def 10 输入 | ✓ |
| `attributes` | use_locking(bool,false) / use_nesterov(bool,false) | §3.3 USE_NESTEROV 模板参数、§3.8 def 2 属性；use_locking 端侧不改数值（保留接口位） | ✓ |
| `outputs` + `outputs[].shape_rule`（var/m/v.shape = grad.shape） | 3 输出原地 inplace_with | §3.4.5 原地写回、§3.8 infershape 拷贝 var/m/v shape | ✓ |
| `outputs[].dtype_rule`（=grad.dtype） | 同输入 dtype | §3.5 dtype 方案、infershape InferDataType=输入 dtype | ✓ |
| `shape_constraints`（同形 + 标量 [1] + rank≤8） | global_constraints notes | §2.4（rank 0..8 拍平、标量 EnsureNotScalar）、§3.3 步 2.5 CheckInputContract（同形 + 标量 size==1，`shape_mismatch`） | ✓ |
| `dtype_policy.supported_combinations`（3 组合，10 输入与 3 输出同 dtype） | fp32/fp16/bf16 | §3.1 模板表（D_T 三档）、§3.5 dtype 方案、§3.3 步 2 var dtype 校验 + 步 2.5 CheckInputContract 跨输入同 dtype（`dtype_not_supported`） | ✓ |
| `broadcast.kind: numpy`（标量广播，张量间无广播） | — | §3.4 标量读为单值经 Muls/Adds 标量广播；张量同形无广播 | ✓ |
| `math_semantics.formula` | lr_t/m_new/v_new/numerator/var_new 双分支 | §1.3 + §3.4.4 逐步 API 映射（步 1-5） | ✓ |
| `math_semantics.reference_oracle.absent: true` | numpy 手写 oracle | 语义由 §3.4.4 公式 + 1.4 golden 覆盖（见 §5.3 golden 修正提示） | ✓ |
| `numerical_tolerance.per_dtype`（fp32 1.22e-4 / fp16 9.77e-4 / bf16 7.81e-3，max_relative） | 浮点社区标准 | §3.5 内部 FP32 计算保证；§5.2 精度风险；1.4 按此阈值判定 | ✓ |
| `boundary_conditions`（rank2 / rank1[1] / rank0[] / 空[0] / 高rank[2,3,4,5]） | 5 case | §2.4 分支表（拍平/EnsureNotScalar/空 tensor 早退）、§3.3 tiling、§3.4.5 Process 早退 | ✓ |
| `extreme_inputs`（grad全0 / eps极小 / beta1_power近 / grad含NaN传播） | 4 case | §3.4.4 FP32 自然计算（NaN 经 Muls/Add/Sqrt/Div 传播）、§5.2（eps floor 可选不改正常值） | ✓ |
| `determinism`（required:true, accumulation_order:none, bitwise_reproducible:true） | 纯 Elementwise | §4.1 无 Reduce/原子累加，相同输入必同输出 | ✓ |
| `numerical_stability`（required:false, techniques:[]） | — | 无需稳定化技术（无上溢/下溢敏感归约） | ✓ |
| `op.error_codes`（null_input / shape_mismatch / dtype_not_supported） | — | §3.3 步 2.5 CheckInputContract：同形/标量 size==1→`shape_mismatch`、跨输入同 dtype→`dtype_not_supported`（均 GRAPH_FAILED）；步 2 var dtype 校验；空指针经 OP_CHECK_NULL（tiling/infershape） | ✓ |

**结论**：spec-owned 字段全部承接，无冲突、无覆盖。
