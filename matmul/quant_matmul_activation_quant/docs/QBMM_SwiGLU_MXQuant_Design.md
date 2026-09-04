# QuantMatmulActivationQuant 支持 QBMM SwiGLU MXQuant 设计

## 1. 结论与范围

本文设计在现有 `QuantMatmulActivationQuant` 原型中新增 **QBMM + SwiGLU + MXFP8 动态量化**能力。目标是把量化 BatchMatMul、bias、SwiGLU 和输出 MXQuant 合并为一个 `MIX_AIC_1_2` kernel，避免将完整 MatMul 结果写回 GM 后再由独立 SwiGLU/MXQuant 算子读回。

实现不新增算子原型、输入或输出；复用当前 `QuantMatmulActivationQuant` 的双输出接口和 MX 输入 scale 约束，只扩展 `activation_type`。首期支持 MXFP8 和 `scale_alg=0`。`scale_alg=1` 只有在 Blaze 的 `BlockEpilogueSwigluMxQuant` 明确提供对应参数、且通过与 `swiglu_mx_quant` BLAS golden 的一致性验证后才开放。`scale_alg=2` 是当前 FP4 dynamic-dtype-range 语义，不属于本设计范围。

本文中的 QBMM 是 `QuantBatchMatmulV3`/`MatmulWithScaleMx` 提供的量化 BatchMatMul，而非 MoE GroupedMatmul。

### 1.1 现状与改造点

| 层次 | 当前 GELU 实现 | 目标 SwiGLU 实现 |
|---|---|---|
| 图原型 | `activation_type` 仅 `gelu_tanh`、`gelu_erf` | 增加 `swiglu`，保持其余 attr 不变 |
| 输出宽度 | `N` | `H=N/2` |
| epilogue | `BlockEpilogueGeluMxQuant` | `BlockEpilogueSwigluMxQuant`，或等价的受验证适配器 |
| Cube | `KernelMmadWithScaleMxActivationQuant` | 优先复用；集成验证其能将原始 `2H` 输出交给 SwiGLU epilogue |
| 输出 MX scale | `[... , M, ceil(N/64), 2]` | `[... , M, ceil(H/64), 2]`，等价于 `[... , M, ceil(N/128), 2]` |
| Tensor API tile | `baseN` 按 32 对齐 | 原始 N 只要求为偶数；split 后的 N tail 在同一模板内按 `Align64(H_tile)` 处理 |

当前原型和 kernel 组装位置：

- `op_graph/quant_matmul_activation_quant_proto.h`
- `op_host/op_tiling/quant_matmul_activation_quant_helper.cpp`
- `op_host/op_tiling/quant_matmul_activation_quant_mx_tiling.cpp`
- `op_kernel/arch35/quant_matmul_activation_quant.h`

SwiGLU 的向量/MX 数值参考来自 `quant/swiglu_mx_quant/op_kernel/arch35`；其是独立 AIV 算子，不应将 GM 搬运和 core 切分逻辑照搬进 QBMM epilogue。

## 2. 数学语义与数据布局

### 2.1 QBMM

记 batch 前缀为 `B...`，逻辑矩阵维度为：

```text
x1       : [B..., M, K]                 （transpose_x1=false）
x2       : [B..., K, 2H]                （transpose_x2=false）
C        : [B..., M, 2H]
```

转置只改变 M/K/N 的解释和 scale 维度次序，不改变以下 SwiGLU 的最后一维语义。对每个 batch，MX 反量化后的 QBMM 为：

```text
C[m,n] = sum_j sum_k (
    x1_q[m,k] * x1_scale[m, floor(k/64), k_mod_2]
  * x2_q[k,n] * x2_scale[floor(k/64), n, k_mod_2]
) + bias[n]
```

其中最后一维的 `2` 表示一个 64 元素 scale 组内的两个 32 元素半组。bias 在 Cube 输出的完整 `2H` 宽度上相加，因此 SwiGLU 场景的 bias 长度必须是 `2H`，而不是最终输出的 `H`。

### 2.2 SwiGLU

令 Cube 原始输出宽度为 `N_raw=2H`，按最后一维连续 split：

```text
A = C[..., 0:H]
B = C[..., H:2H]
Y_fp = SiLU(A) * B
     = A / (1 + exp(-A)) * B
```

固定约定为“前半 A 是激活支，后半 B 是线性支”。不得以常见框架中 `gate/up` 名称差异为由交换两半。测试必须使用前后半数值不同的输入验证该约定。

`activation_type="swiglu"` 固定表示标准、连续 split-layout 的 SwiGLU：前半为激活支，后半为线性支。接口不新增 `activate_left`、`swiglu_mode`、`clamp_limit`、`glu_alpha` 或 `glu_bias`，也不支持交织输入、限幅、alpha/bias 等 SwiGLU 变体。QBMM 的 FP32 bias 仍在原始 `2H` 宽度的 Cube 输出上相加，不是 SwiGLU 内部参数。

### 2.3 输出 MXFP8

对每个输出行的每个 32 元素半组 `V={v_i}`，先计算 scale，再量化：

```text
shared_exp = floor(log2(max_i(abs(v_i)))) - emax
scale       = 2 ^ shared_exp                       # E8M0
half_scale  = 1 / scale
y_q[i]      = SaturateCastFP8(v_i * half_scale, rint)
```

`scale_alg=0` 使用上述 OCP MX 语义。FP8 输出只允许 `round_mode="rint"`。量化转换采用饱和模式；这不是用户可选属性，FP8 的范围外有限数钳制到目标格式最大有限值。

输出布局：

```text
y       : [B..., M, H]                  FP8 E4M3FN 或 E5M2
y_scale : [B..., M, ceil(H / 64), 2]    FP8 E8M0
```

对 `H` 的最后一个不足 64 元素块，逻辑数据按有效元素写出；scale 计算把 padding 视为零。`y_scale` 的最后一维 `2` 不能删除：它存放每个 64 元素块中两个 32 元素半组的 E8M0 scale。

## 3. 接口与约束

### 3.1 原型演进

复用 `QuantMatmulActivationQuant`，仅变更 `activation_type` 的枚举值和说明：

```text
gelu_tanh | gelu_erf | swiglu
```

不新增 `qbmm_swiglu_mxquant` 原型，原因如下：

1. 输入 `x1/x2/x1_scale/x2_scale/bias`、输出 `y/y_scale`、transpose、group size 和 MX 量化属性均与现有原型相同；
2. `activation_type` 已是选择 Cube epilogue 的正交属性；
3. 新原型会重复 ACLNN、infer-shape、tiling、dtype/shape 校验和测试矩阵，并增加图侧兼容成本。

需要同步修改的接口层如下。

| 文件 | 修改 |
|---|---|
| `op_graph/..._proto.h` | 补充 `swiglu` 文档与约束 |
| `op_host/..._def.cpp` | 原型 metadata 保持 attr，更新描述/版本说明 |
| `op_api/quant_matmul_activation_quant_check.cpp` | 接受 `swiglu`，校验输出 H 与 scale 形状 |
| `op_host/..._infershape.cpp` | `swiglu` 时将 y 的 N 改为 `N/2`，据此推导 y_scale |
| `op_api/quant_matmul_activation_quant.cpp` | L0 输出 tensor 按 `H` 分配；不得继续按原始 N 分配 |
| tiling/kernel | 将 enum 和 epilogue 分派扩展到 SwiGLU |

### 3.2 输入、dtype 与形状约束

首期准入条件：

| 项目 | 约束 |
|---|---|
| 架构 | DAV_3510 / Ascend 950 对应当前 MX Basic API 路径 |
| quant_mode | 固定为 `mx` |
| x1/x2 | 同为 MXFP8：E4M3FN 或 E5M2；允许现有已支持的 FP8 组合 |
| x1_scale/x2_scale/y_scale | `FLOAT8_E8M0`，ND |
| y | `FLOAT8_E4M3FN` 或 `FLOAT8_E5M2`；由既有 `y_dtype` 规则确定 |
| group_size | 最终值必须 `[1, 1, 32]` |
| K | 继承 QBMM 的 MX 约束，要求 `K % 64 == 0` |
| 原始 N | 必须为正偶数，`N_raw=2H` |
| bias | 可空或 FP32；最后一维必须为 `N_raw` |
| round_mode | 固定 `rint` |
| scale_alg | 首期仅 `0`；后续验证通过后可放开 `1` |

MX 输入 scale 仍遵循现有的每 64 元素/尾维 2 布局。以非转置、无 batch 简化表示：

```text
x1       [M, K]       x1_scale [M, ceil(K/64), 2]
x2       [K, 2H]      x2_scale [ceil(K/64), 2H, 2]
y        [M, H]       y_scale  [M, ceil(H/64), 2]
```

有 batch 时在上述固定尾维前保留并广播 batch 前缀；转置场景中 M/K/N 对应维交换，沿 K 的 scale 逻辑不变。

### 3.3 必须拒绝的组合

1. `activation_type="swiglu"` 且原始 N 为奇数；
2. y 形状不是 `[..., M, N_raw/2]`，或 y_scale 不是 `[..., M, ceil((N_raw/2)/64), 2]`；
3. y 与 y_scale 仍按 GELU 的原始 N 形状传入；
4. `swiglu` + FP4，或 `swiglu` + `scale_alg=2`；这两项不在首期范围；
5. FP8 + 非 `rint`；
6. bias 最后一维不是原始 `N_raw`；
7. 原始 N 为奇数。本设计统一走 Tensor API 模板；偶数但非 128 对齐的 N 由同一模板的 vector 尾块处理。

### 3.4 saturate 与 overflow mode

不新增“饱和模式”参数。`swiglu_mx_quant_common.h` 中 FP32 到 FP8 的 CastTrait 使用 `SatMode::SAT`，应作为本算子的固定数值语义。暴露开关会使不同调用者对相同接口得到不兼容的 Inf/饱和结果，也无法由当前原型表达。

kernel 要保留如下环境保护：

```text
saved = GetCtrlSpr(FLOAT_OVERFLOW_MODE_CTRL)
SetCtrlSpr(..., 0)
执行 QBMM + SwiGLU + MXQuant
SetCtrlSpr(..., saved)
```

它保证当前 kernel 的 VF cast/异常处理不继承前序 kernel 的控制寄存器状态，并防止本 kernel 的设置泄漏至后序 kernel。保存和恢复必须处于同一 kernel 的所有退出路径之外；不能只“置零不恢复”。

## 4. Kernel 设计

### 4.1 模板组装

当前 GELU kernel 的核心是：

```cpp
using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueGeluMxQuant<OutType, float>;
using DispatchPolicy = Blaze::Gemm::MatmulWithScaleMx<
    FULL_LOAD_MODE, false, Blaze::Gemm::KernelMmadWithScaleMxActivationQuant, 1>;
using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, ...>;
using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<...>;
using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
```

SwiGLU 路径按同一骨架组装，差异仅为 epilogue：

```cpp
using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueSwigluMxQuant<
    OutType, float, AscendC::fp8_e8m0_t>;
```

上述类模板的可见仓库仅有 GroupedMatmul 的使用实例，内部实现位于外部 Blaze 头文件。因此集成前必须编译验证以下接口契约，而不能假设其与 GELU 参数完全一致：

1. 输入 C tile 的原始宽度是否为 `2H`；
2. epilogue 是否输出 H 宽度数据及对应 y_scale；
3. 是否只支持 OCP scale；
4. `baseM/baseN` 的含义是否仍是原始 Cube tile 宽度；
5. AIC/AIV 同步和 UB buffer 是否由 `GemmUniversal` 内部管理。

如果 `BlockEpilogueSwigluMxQuant` 的接口不满足这些条件，新增一个薄适配 epilogue；不要在 QBMM wrapper 中插入独立 GM->UB->GM 的 AIV kernel。

### 4.2 一个 tile 的执行顺序

```text
MX scale load/dequant + Cube MMAD（输出 [m_tile, 2H_tile] float）
  -> AIC 通知 AIV：C tile 可读
  -> AIV 将前半/后半 C 视作 A/B
  -> SiLU(A) * B，生成 [m_aiv, H_tile]
  -> 每 32 元素求 max exponent 或 amax
  -> 生成 E8M0 scale 与 reciprocal half-scale
  -> FP8 rint + saturate，写 y 和 y_scale
  -> AIV 通知 AIC：C/UB tile 可复用
```

关键点：SwiGLU 的 split 在 UB/C tile 内完成，不能先把 `[M,2H]` 的 C 写入 GM。Cube 的 bias 也必须在 split 前完成。

### 4.3 AIC/AIV 同步与 buffer 生命周期

当前 tiling key 固定选择 `MIX_AIC_1_2`，即一个 AIC 与两个 AIV 协作。每个 tile 的正确复用关系为：

```text
AIC  WaitVector(previous tile done)
AIC  MMAD tile t -> C local
AIC  NotifyVector(tile t ready)

AIV  WaitCube(tile t ready)
AIV  SwiGLU + scale + quant + GM store
AIV  NotifyCube(tile t consumed)
```

通知必须覆盖两个 AIV 对各自行分片的完成状态。若仅等待其中一个 AIV，AIC 可能在另一个 AIV 仍读取 A/B 时覆盖 C local。`swiglu_mx_quant` 独立算子的 `TQue` depth=2 不可作为这里的同步替代：它是 AIV-only 的 GM 搬运队列，没有 Cube/AIV 跨核依赖。

## 5. Vector 处理设计

### 5.1 VF tile 与寄存器粒度

独立 `swiglu_mx_quant` 的 axis-last 实现使用：

```text
一次量化数据块：256 个输出元素
一次输入块：    512 个元素（A 256 + B 256）
FP32 VF 宽度：   64 个元素
MX 半尺度组：    32 个元素
MX 存储组：      64 个元素 = 2 个 E8M0 scale
```

QBMM epilogue 可复用这些计算粒度，但输入来自 C local，不再调用 `CopyIn`。每行的 VF 过程为：

1. 从 C local 的 offset `0` 和 `H_tile` 读取 A、B；
2. 将 A、B 转 FP32；
3. `negA=-A`，`exp=Exp(negA)`，`silu=A/(1+exp)`；
4. `S=silu*B`；
5. 将 S 写入计算临时区，并在 H tail 的 padding 位置写零；
6. 对 S 执行每 32 元素 reduction，生成 `maxExp`；
7. 从 `maxExp` 生成 E8M0 `scale` 与量化所用 `halfScale`；
8. `S*halfScale` 后执行 FP8 rint/saturate cast，写 y；写两个 32 元素组的 scale 到 y_scale。

标准 SwiGLU 对应独立算子的 V1 向量语义；仅复用其连续 split-layout 的计算、尾块、MX scale 和 FP8 量化处理。

### 5.2 尾块

真实 vector 输出宽度为 `H_tile=baseN_raw/2`，不是 Cube 原始宽度 `baseN_raw`。接口只保证 `H_tile` 为整数；在 N tail 或非 128 对齐 shape 下，统一 Tensor API 模板按如下方式处理：

```text
H_align = AlignUp(H_tile, 64)
valid   = H_tile
```

主循环使用全 mask，尾循环以 `valid` mask 执行 A/B load、SiLU 和量化，并将 `[H_tile,H_align)` 置零，保证 MX reduction 和 scale 不读取无效数据。GM 写回只写 H 的有效数据及 `ceil(H/64)*2` 个 scale 字节。M 方向尾块同样按实际有效行数处理。

### 5.3 scale_alg

`swiglu_mx_quant` 的 FP8 路径已展示两种内部算法：

```text
scaleAlg=0: ComputeVfMaxExpVfLast -> ComputeScaleLast
scaleAlg=1: ComputeVfMaxExpVfBLASLast -> ComputeScaleBLASLast
```

可将其作为数值和 golden 参考，但不能据此宣称 QBMM 的 Tensor API epilogue 已支持 BLAS 算法。当前可见的 GroupedMatmul `BlockEpilogueSwigluMxQuant` 参数未携带 `scaleAlg`。故本设计的分期为：

| 阶段 | 可见接口行为 | kernel 要求 |
|---|---|---|
| P0 | `scale_alg=0` | 固定 OCP，调用已有/适配的 SwiGLU epilogue |
| P1 | `scale_alg=1` | Blaze epilogue 新增并消费 QuantAlg，或适配器显式实现 BLAS helper |
| 不支持 | `scale_alg=2` | 对 SwiGLU + MXFP8 报参数错误 |

## 6. Tiling 与 UB 空间分配

### 6.1 tile 参数的两套宽度

tiling 必须显式区分：

```text
baseN_raw : QBMM/Cube 输出宽度
baseH     : baseN_raw / 2，SwiGLU/量化输出宽度
baseM     : Cube M tile
m_aiv     : 单 AIV 实际处理行数，MIX_AIC_1_2 下约 ceil(baseM/2)
```

`baseN_raw` 用于 B 数据、bias 和 Cube offset；`baseH` 用于 A/B split offset、vector buffer、y/y_scale stride。二者混用会导致后半 B 读错、y 覆盖或 y_scale 跨行。

### 6.2 统一 Tensor API 模板

本设计只注册和选择 Tensor API SwiGLU 模板，不按“高性能/通用”再分模板，也不回退至 CGMCT 或独立 vector 算子。host 在参数检查阶段统一执行：

```text
N_raw > 0
N_raw % 2 == 0
```

tiling 的主 N tile 可优先选择 128 对齐以减少尾块开销；N tail 和任意偶数 N 仍由**同一个** Tensor API 模板按 `H_align=AlignUp(H,64)` 执行 mask、零填充和 scale 写回。只有奇数 N 返回参数错误，不会切换另一份 kernel 模板。

### 6.3 建议的 UB 容量模型

Blaze `BlockEpilogueSwigluMxQuant` 的 UB 切片源码不在当前仓库，以下是实现者必须满足的容量模型，而非对外部库内部布局的断言。令：

```text
Q = m_aiv * AlignUp(baseH, 64)
S = ceil(baseH / 64) * 2             # 每行有效 scale 字节数
```

MXFP8 目标 epilogue 的峰值 live buffer 至少包括：

| buffer | 数量 | 建议字节数 | 生命周期 |
|---|---:|---:|---|
| A/B 的 float C 视图或独立缓冲 | `2Q` | `2Q*4` | SwiGLU 完成前 |
| SwiGLU 临时（BF16） | `Q` | `Q*2` | scale 和 quant 完成前 |
| FP8 输出临时 | `Q` | `Q` | GM y 写回前 |
| max exponent | `Q/32` | `Q/32*2` | scale 生成前后 |
| reciprocal half-scale | `Q/32` | `Q/32*2` | quant 完成前 |
| 紧凑 E8M0 scale | `Q/32` | `Q/32` | y_scale 写回前 |
| scale 行写回重排 | `m_aiv` | `m_aiv*AlignUp(S,32)` | 若 GM store 要求 32 B 行对齐 |

因此 tiling 中应使用：

```text
UB_required = 所有同时存活 buffer 字节数 + queue/event 对齐开销
UB_required <= 单 AIV 可用 UB
```

不要沿用 GELU 的 UB 常数作为 SwiGLU 的证明。SwiGLU 同时依赖两半 C 和 S 临时，峰值通常高于单输入激活。建议 P0 先令 `baseM` 不大于 GELU 当前保守上界，再由 profiler 的 UB high-watermark 调整。

### 6.4 独立 SwiGLU 算子的可复用空间逻辑

`SwigluMxQuantAxisLast::Init` 的实际 AIV-only 分配可用作 vector 子过程的空间参考：

```text
inQuex       : depth=2，factorSize * 512 * sizeof(T)
swigluBuffer : factorSize * 256 * sizeof(T)
outQuey      : depth=2，FP8 为 factorSize * 256 B
maxExpBuffer : factorSize * 8 * sizeof(uint16_t)，32 B 对齐
halfScale    : 同 maxExpBuffer
outQueScale  : depth=2，factorSize * 8 B，64 B 对齐
```

其中 `factorSize=maxBasicNumUbDim1*maxBasicNumUbDim2`。这说明“512 输入 -> 256 输出 -> 每 32 元素一 scale”的空间关系；但 QBMM epilogue 不应创建 `inQuex` 做 GM `CopyIn`，C 结果已经由 Cube 放在片上。

### 6.5 tiling 数据与路由

当前 tiling data 只有：

```cpp
GeluAlg activationType;
QuantAlg scaleAlg;
MX_QUANT_ROUND_MODE roundMode;
float dstTypeMax;
```

建议将 `GeluAlg` 改为语义更一般的 `ActivationAlg`：

```cpp
enum class ActivationAlg : uint8_t {
    GELU_TANH = 0,
    GELU_ERF = 1,
    SWIGLU = 2,
};
```

不要仅在 host 用字符串判断而继续将 `SWIGLU` 强转为 `GeluAlg`。device kernel 根据该 enum 选择 `BlockEpilogueGeluMxQuant` 或 `BlockEpilogueSwigluMxQuant`，两条路径分别实例化，避免把不兼容的 epilogue 参数塞进一个运行时 if。

template key 的 `KERNELTYPE` 已定义为：

```text
0 = TPL_NO_FULLLOAD
1 = TPL_FULLLOAD
```

它表示 A 是否适合 full-load，并非 GELU/SwiGLU 的功能编号，也不由 `activation_type` 直接决定。SwiGLU 继续复用该维度；如需标识 epilogue，使用 tiling data 中的 `ActivationAlg` 或增加单独的 key 维度。

## 7. 实施步骤

1. **原型与检查**：扩展 `activation_type`；加入 `N_raw>0 && N_raw%2==0`、bias=2H、y=H、y_scale=ceil(H/64)*2、FP8/rint/scale_alg=0 的校验。
2. **InferShape/L0 输出**：在 `swiglu` 分支中先推导原始 N，再将 y 最后一维改为 H；基于 H 推导 y_scale。同步修改 L0 `AllocTensor`，并确保使用 `y_dtype` 而非无条件使用 x1 dtype。
3. **Tiling**：保留 QBMM 的 MX base tiling；主 N tile 优先按 128 对齐，N tail 仍使用同一个 Tensor API 模板，并把 split 后 H 的 buffer 容量和 scale 写回按 `Align64(H)` 计算。
4. **Kernel**：为 `ActivationAlg::SWIGLU` 实例化 SwiGLU epilogue，传递 y/y_scale、raw baseN、quant 参数。确认外部 Blaze API 后再决定是否新增适配器。
5. **环境保护**：在包含 vector cast 的 kernel 入口增加 overflow mode save/set/restore；禁止仅依赖调用方状态。
6. **scale_alg 扩展**：P0 固定 OCP；在 adapter/Blaze 对 `QuantAlg::BLAS` 的入参与 golden 经验证后开放 1。

## 8. 测试与验收

### 8.1 功能用例

- `M` 主块与尾块，`K=64/128/...`，`N_raw=2/66/128/256/384/...`；
- `transpose_x1/x2`、ND/NZ（仅复用路径已支持的格式）；
- 无 bias、1D bias、已有支持的 batch bias；
- 反例：奇数 `N_raw`、错误 y/y_scale、错误 bias 宽度、FP8 非 rint、SwiGLU + scale_alg=2；
- 前后半非对称输入，验证 `SiLU(C[:H])*C[H:]` 的顺序；
- `0`、最大有限值、正负极大值、NaN、Inf，检查 y 饱和和 y_scale。

### 8.2 Golden

golden 以 FP32 顺序实现：MX dequant QBMM -> bias -> split -> SiLU/mul -> 每 32 元素 OCP E8M0 scale -> reciprocal -> FP8 rint/saturate。不得以“先独立量化 A/B，再做 SwiGLU”的实现充当 golden。

### 8.3 性能与资源验收

- profile 确认没有 `[M,2H]` 中间 C 的 GM 落盘和回读；
- 日志记录 `baseM`、`baseN_raw`、`baseH`、`m_aiv`、`Q`、预计 UB 字节数；
- 验证 AIC/AIV event 无死锁、无 C local 覆盖；
- 比较融合 kernel 与 `QBMM -> SwiGLU -> DynamicMxQuant` 三 kernel 基线；
- 覆盖 full-load 和 no-full-load 两个 kernel type，不将其误判为不同激活实现。

## 9. 风险与待验证项

| 风险 | 影响 | 处理 |
|---|---|---|
| Blaze SwiGLU epilogue 的参数/scaleAlg 能力不可见 | 直接替换可能无法编译或数值语义不符 | 先编译探针和 OCP golden；不满足则实现薄适配器 |
| 误用原始 N 与 H | y/y_scale 越界、A/B 读错 | tiling data 与日志同时保存 raw N、H；所有 offset 单位注明 |
| GELU UB 上界被直接复用 | UB 溢出或性能保守 | 以 Q 和 live-buffer 公式独立建模，profiler 复核 |
| scale_alg=1 被接口提前放开 | 不同实现产生不一致 scale | P0 拒绝，验证后再开放 |
| overflow 控制位泄漏 | 后续 kernel 数值异常 | 保存、设置、恢复，覆盖早退路径 |

## 10. 代码证据索引

- 当前 GELU QBMM 组装：`op_kernel/arch35/quant_matmul_activation_quant.h`
- 当前 MX tiling 与 baseN 对齐：`op_host/op_tiling/quant_matmul_activation_quant_mx_tiling.cpp`
- 当前 attr/dtype/scale 校验：`op_host/op_tiling/quant_matmul_activation_quant_helper.cpp`
- 当前 y/y_scale shape 推导：`op_host/quant_matmul_activation_quant_infershape.cpp`
- full-load/no-full-load key：`op_kernel/arch35/quant_matmul_activation_quant_tiling_key.h`
- SwiGLU vector、OCP/BLAS scale 与饱和 cast：`quant/swiglu_mx_quant/op_kernel/arch35/swiglu_mx_quant_axis_last.h`、`swiglu_mx_quant_common.h`
- 已有 Tensor API SwiGLU epilogue 使用方式：`gmm/grouped_matmul_swiglu_quant_v2/op_kernel/arch35/grouped_matmul_tensor_api_swiglu_quant_v2_mxfp8_kernel.h`
