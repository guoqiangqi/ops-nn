# DynamicMxQuant 算子架构与实现分析报告

> 适用平台：Ascend 950PR / Ascend 950DT（arch35）
> 分析对象：`quant/dynamic_mx_quant`
> 文档目的：系统说明该算子的功能、算法、分支体系与 tiling 设计，便于维护与扩展。

---

## 1. 概述

DynamicMxQuant 是一个 **动态微缩量化（Dynamic Microscaling Quantization）** 算子，遵循 OCP（Open Compute Project）MX（Microscaling Formats）规范。其核心作用是：沿输入张量的指定 axis，按 `blocksize` 个元素为一组，动态计算该组的块缩放因子 `mxscale`（FLOAT8_E8M0），再用每个元素除以该 scale 并按指定舍入模式转换成低精度浮点类型（FP4 / FP8），实现高精度（FP16/BF16）→ 低精度（FP4/FP8）的量化压缩。

量化结果包含两部分：
- **y**：与输入同 shape 的量化后数据
- **mxscale**：每个分组的缩放尺度，rank 比输入多 1，且在量化轴上按 block 对（group）组织

该算子是自定义算子，Caffe/ONNX/TensorFlow/PyTorch 中均无对应实现。

---

## 2. 算子定义与接口规范

### 2.1 输入输出

| 张量 | 方向 | 数据类型 | 格式 | 说明 |
|:---|:---|:---|:---|:---|
| x | 输入 | FLOAT16 / BFLOAT16 | ND | 待量化数据，1–7 维 |
| y | 输出 | FLOAT4_E2M1 / E1M2 / FLOAT8_E4M3FN / E5M2 | ND | 量化结果，shape 与 x 一致 |
| mxscale | 输出 | FLOAT8_E8M0 | ND | 每个分组的量化尺度 |

### 2.2 属性

| 属性 | 类型 | 默认值 | 约束 |
|:---|:---|:---|:---|
| axis | Int | -1 | `[-rank(x), rank(x))` |
| round_mode | String | "rint" | FP4：rint/floor/round；FP8：仅 rint |
| dst_type | Int | FLOAT4_E2M1 | 35=E5M2, 36=E4M3FN, 40=E2M1, 41=E1M2 |
| blocksize | Int | 32 | 32 的倍数，范围 (0, 1024] |
| scale_alg | Int | 0 | 0=OCP MX，1=cuBLAS，2=Dynamic Dtype Range |
| dst_type_max | Float | 0.0 | 仅 scale_alg=2 生效；**dst_type_max=4 触发 per-block 4/6 自适应**（选 var 小者，见 §14）；合法值 = {0, 4} ∪ [6.0, 12.0]（仅单独放行 4，其余 (0,6) 仍拒） |

> dtype 组合约束：scale_alg=2 仅用于 FP4 且 blocksize 必须 32；scale_alg=1 仅用于 FP8；FP4 输入 x 的最后一维必须为偶数。

### 2.3 Shape 约束与 InferShape

`mxscale` 的 shape 满足（见 `op_host/dynamic_mx_quant_infershape.cpp:85-95`）：
- `rank(mxscale) = rank(x) + 1`
- `axis_change = axis if axis >= 0 else axis + rank(x)`
- `mxscale.shape[axis_change] = ceil(ceil(x.shape[axis] / blocksize) / 2)`（块数向上对齐到偶数）
- `mxscale.shape[-1] = 2`（末尾追加维度，每两个 scale 成一对）

`y.shape` 与 `x.shape` 完全一致。

---

## 3. 量化算法原理

### 3.1 通用计算流程

对 axis 上每个含 `blocksize` 个元素的块 `{V_i}_{i=1}^{blocksize}`，统一执行三步：

```
步骤1  求 maxExp     —— 求块内最大幅值的指数
步骤2  算 scale       —— 由 maxExp 推 shared_exp，得 mxscale 与 recipScale
步骤3  量化           —— y = cast(x * recipScale, round_mode)
```

三种 `scale_alg` 的差异主要体现在 **步骤1（如何求 maxExp）** 和 **步骤2（如何由 maxExp 得到 scale）**。

### 3.2 三种 scale_alg

#### 场景 1：scale_alg = 0（OCP MX 规范，全部类型）

```
shared_exp = floor(log2(max_i|V_i|)) - emax
mxscale    = 2 ^ shared_exp                （输出为 E8M0）
P_i        = cast_to_dst(V_i / mxscale, round_mode)
```

其中 `emax` 为目标类型的最大正则数指数：E2M1=2，E1M2=0，E4M3FN=8，E5M2=15。

实现：`ComputeMaxExp`（`tail_axis.h:295`）提取每个元素的指数位后 `ReduceMaxWithDataBlock`；`ComputeScale`（`tail_axis.h:458`）中 `sharedExp = maxExp - emax`，再右移取指数作为 E8M0 的 scale。

#### 场景 2：scale_alg = 1（NVIDIA cuBLAS，仅 FP8）

```
Amax = max(|V_i|)
S_fp32 = Amax / Amax(DType)              （DType 能表示的最大值）
```

将 `S_fp32` 转成 FP8 可表示的缩放值 `S_ue8m0`：从 `S_fp32` 提取无偏指数 `E_int` 与尾数 `M_fixp`，为防溢出对指数**向上取整**：

```
E_int += 1   当 S 为正规数且 E_int < 254 且 M_fixp > 0
E_int += 1   当 S 为非正规数且 M_fixp > 0.5
```

最终 `S_ue8m0 = 2^E_int`，块转换因子 `R = 1 / fp32(S_ue8m0)`，`y = DType(V_i * R)`。

实现：`ComputeMaxExpcuBLAS`（`tail_axis.h:423`）直接对绝对值 reduce max；`ComputeScalecuBLASFP4` 负责指数向上取整。

#### 场景 3：scale_alg = 2（Dynamic Dtype Range，仅 FP4）

在 scale_alg=0 基础上，允许通过 `dst_type_max` 自定义目标数据类型的最大值（默认取 FP4E2M1 最大值 6.0）。`dst_type_max` 决定 `invDstTypeMax`（倒数）和一组位操作魔法常量 `subNumForScale`（见 `tiling_arch35.cpp:387-396`）：
- max=0 或 6.0 → `subNumForScale = 0x000000c1`
- max=7.0 → `subNumForScale = 0x000000e1`
- 其它 [6,12] 取值 → calcMode=3，走另一套常量

实现：`ComputeMaxExpDynamicDtypeRange`（`tail_axis.h:363`）取绝对值后提指数。

### 3.3 round_mode 舍入

| round_mode | 编码 | 含义 |
|:---|:---|:---|
| rint | 4 | 就近舍入（四舍五入到偶），FP8 唯一支持 |
| round | 0 | 四舍五入 |
| floor | 1 | 向下取整 |

kernel 中通过模板参数 `AscendC::RoundMode::CAST_RINT / CAST_ROUND / CAST_FLOOR` 在编译期实例化（见 `dynamic_mx_quant.cpp:187` 等优化模板入口）。

---

## 4. 整体架构与目录结构

```
dynamic_mx_quant/
├── op_graph/dynamic_mx_quant_proto.h          # GE 算子注册（REG_OP）
├── op_host/
│   ├── dynamic_mx_quant_def.cpp               # OpDef（dtype/format/属性/平台配置）
│   ├── dynamic_mx_quant_infershape.cpp        # InferShape / InferDataType
│   └── arch35/
│       ├── dynamic_mx_quant_tiling_arch35.{h,cpp}       # 顶层 tiling + 默认主模板
│       ├── dynamic_mx_quant_optimize_tiling_arch35.cpp  # 非尾轴高性能优化 tiling
│       ├── dynamic_mx_quant_tail_axis_tiling_arch35.cpp # 尾轴负载均衡 tiling
│       └── config/ascend950/dynamic_mx_quant_binary.json # 编译期 dtype 实例化配置
├── op_kernel/
│   ├── dynamic_mx_quant.cpp                   # kernel 入口（tilingKey 分流）
│   └── arch35/
│       ├── dynamic_mx_quant_common.h          # 共享：常量、CalcElement 等算法原语
│       ├── dynamic_mx_quant_post.h            # scale post 交织回写
│       ├── dynamic_mx_quant_not_tail_axis*.h  # 非尾轴各路径（base/optimize/fp8/high_perf_*）
│       ├── dynamic_mx_quant_tail_axis*.h      # 尾轴路径（含 fp8）
│       └── dynamic_mx_quant_tilingdata.h      # kernel 侧 tiling 数据结构
├── tests/                                     # UT（infershape / tiling / kernel）
└── docs/                                      # 接口文档与本报告
```

---

## 5. Host 侧 Tiling 设计

### 5.0 合轴模型:preAxis / quantAxis / postAxis(术语预备)

合轴是理解整个 tiling 设计的钥匙。`BaseCalc`（`tiling_arch35.cpp:400-436`）把任意 N 维输入按 `axis` 连续融合成三维 `[preAxis, quantAxis, postAxis]`：

| 名称 | 含义 | 代码来源 |
|:---|:---|:---|
| **quantAxis**（量化轴） | 用户指定的 `axis` 这一维本身，量化就发生在它上面 | `quantAxisSize = dimSize = xShape.GetDim(axis)` |
| **preAxis**（前轴） | axis **之前**所有维度的连乘积 | `for i < axis: preAxisSize *= dim[i]` |
| **postAxis**（后轴 / 融合尾轴） | axis **之后**所有维度的连乘积 | `for i > axis: postAxisSize *= dim[i]` |

```
原始 x: [d0, ..., axis, ..., dN-1]   ──连续融合──►   [preAxis, quantAxis, postAxis]
                                                     (axis前连乘) (axis本身) (axis后连乘)
```

- **尾轴场景**：axis 为最后一维 → `postAxis = 1` → `isTailAxis = true`
- **非尾轴场景**：axis 为中间维 → `postAxis > 1`

**端到端例子**（blocksize = 32）：

| 输入 shape | axis | preAxis | quantAxis | postAxis | isTailAxis | 尾类 |
|:---|:---:|:---:|:---:|:---:|:---:|:---|
| `[2, 3, 128]` | -1 | 6 | 128 | 1 | ✓ | 尾轴 |
| `[2, 128, 64]` | 1 | 2 | 128 | 64 | ✗ | 小尾（postAxis ≤ 128） |
| `[2, 64, 256]` | 1 | 2 | 64 | 256 | ✗ | 大尾（postAxis > 128） |

**内存布局视角**：合轴后数据按 `[preAxis, quantAxis, postAxis]` 行主序连续排列。沿 quantAxis 每 `blocksize` 个元素为一组算 1 个 scale，但每个元素背后拖着 `postAxis` 长的一段连续数据：

```
单个量化 block 的内存大小 = blocksize × postAxis × sizeof(T)
总 scale 数             = preAxis × ceil(quantAxis / blocksize)
```

以 `[2, 128, 64]`、axis=1、blocksize=32 为例：

```
preAxis=0 ┌ block0(32×64) block1(32×64) block2(32×64) block3(32×64) ┐  ← 4 个 scale
          │                                                         │
preAxis=1 │ block0        block1        block2        block3        │  ← 再 4 个 scale
          └─────────────────────────────────────────────────────────┘
总 scale 数 = 2 × 4 = 8
```

这决定了 UB 切分、DataCopy 的 stride，以及 **postAxis 越大、单 block 越胖、UB 越难一次放下**——这正是"大尾"路径需要 5-buffer、需要二次切分的根本原因。

**对 tiling 路径的决定作用**（路径选择详见附录 A/B）：
- `postAxis == 1` → 尾轴路径
- `postAxis ≤ 128` → 小尾 / `postAxis > 128` → 大尾
- `ceil(quantAxis / blocksize)` 奇偶 → 是否需要 Scale Post 交织

> 细节：`DoTiling` 中 `preAxisSize *= blockSizeNumInAxis`（`tiling_arch35.cpp:517`），把 preAxis 再乘上 quantAxis 方向的 block 数，得到"以 block 为单位的外层总量"，用于核间切分。故 tiling 后期 `preAxis` 语义变为"外层 block 总数"，但概念根源仍是"axis 前的融合维"。

一句话总结：**quantAxis 是量化方向（沿它每 blocksize 个算一个 scale），postAxis 是量化块在内存里的横向宽度（决定单块大小与大/小尾分支），preAxis 是重复该结构的批次数（决定核间切分粒度）**。

### 5.1 顶层分流逻辑

`Tiling4DynamicMxQuant`（`tiling_arch35.cpp:638`）按三个判据层层分流：

```
            ┌─ IsOptForNotLastQuantAxis? ──→ DynamicMxQuantOptimzieTiling（优化模板）
            │   条件：非尾轴 && postAxis≤128 && blockSize=32 && 能放进 UB
入门校验 ───┼─ IsTailAxisAndBlockSize32? ──→ DynamicMxQuantTailAxisTiling（尾轴模板）
            │   条件：尾轴 && blockSize=32
            └─ 否则 ────────────────────→ DoTiling（默认主模板）
```

三套 tiling 分别针对不同的访存与并行模式，互斥使用。

### 5.2 TilingKey 编码规则

kernel 入口完全依赖 tilingKey 选择计算路径。设计原则：**dtype 不参与 tilingKey，由编译期 `DTYPE_X/DTYPE_Y` 宏固化**，从而控制路径组合爆炸。

| Key 范围 | 模板 | 编码含义 |
|:---|:---|:---|
| `10 / 11 / 12` | 尾轴 block32 | = scaleAlg |
| `100 / 101` | 尾轴主路径 | 101 需 scale post |
| `110 / 111` | 非尾轴大尾 | postAxisSize 大，111 需 post |
| `120 / 121` | 非尾轴小尾优化 | 121 需 post |
| `10000–19999` | 高性能小尾优化 | 万位 1（小尾）+ 十位 round + 个位 calcMode |
| `20000–29999` | 高性能大尾优化 | 万位 2（大尾）+ 十位 round + 个位 calcMode |

- 默认模板的奇偶判断（`tiling_arch35.cpp:362-365`）：**偶数 block 数 + 尾轴** → 可直接写回 mxscale（key 不带 odd）；其余都需先写 workspace，再由 post 交织（key 带 odd）。
- 优化模板的 key = `万位(1/2) × 10000 + 十位(roundMode) × 10 + 个位(calcMode)`，共 24 个组合（`optimize_tiling.cpp:165-173`）。

### 5.3 三套 tiling 详细设计

#### 5.3.1 默认主模板 `DoTiling`（`tiling_arch35.cpp:400-553`）

通用兜底路径，核心是「合轴 → UB 切块 → 切核均衡」。

1. **合轴**（`BaseCalc:400-436`）：多维 shape 折叠为 `preAxis × quantAxis × postAxis`，量化轴索引转非负。
2. **UB 切分 `SpliteUB`**（`:471-500`）：
   - 可用空间 `maxUbAvailable = (ubSize - 2KB预留) / 2(双缓冲) / 输入字节 / 3(节点) / blockSize`。
   - postAxis 太大放不下 → `ubDim=2`（post 轴再切两段），得到 `ubFactor`、`tailUbFactor`、`uo`（切分轴循环数）。
3. **二次优化**（`:533-544`）：`IsMinUbFactor` + `multiples`，在核数充裕时缩小 ubFactor 提高并行度。
4. **切核**（`:545-551`）：`usedCoreNum`、`blockFactor`（单核循环数）、`tailBlockFactor`（尾核循环数）。
5. 奇数 block 时 `SetScheduleMode(1)`（batch mode，所有核同启，配合 post）。
6. workspace = `workspaceSize + CeilAlign(mxScaleSize, 512)`（给 post 预留）。

#### 5.3.2 高性能优化模板 `OptimizeTiling`（`optimize_tiling.cpp`）

针对**非尾轴且形状规整**场景，引入 **group（竖直相邻 2 个 block = 1 个 scale 对）** 概念，提升计算与 scale 写出的交织效率。

- **小尾**（postAxis ≤ 128）：以 group 为单位切核
  ```
  totalGroupNum = preAxis × mAlignGroupCount × nAlignBlockCount
  groupPerCore  = ceil(totalGroupNum / totalCoreNum)
  blockNumPerTask = groupPerUb × 2
  ```
- **大尾**（postAxis > 128）：以 `ubRowLen × ubRowCount` 为 batch 切核
  ```
  ubRowLen = vfLen / 输入字节          （一行能放多少元素）
  ubRowCount = groupPerUb × 2 × blockSize
  totalTaskNum = preAxis × blockCountPerBatch
  ```

- **分核**（`SplitCore:79-133`）：分别计算量化轴对齐 block 数、尾轴对齐元素数、group 数等。

#### 5.3.3 尾轴负载均衡模板 `TailAxisTiling`（`tail_axis_tiling.cpp`）

仅尾轴 + blockSize=32。把 shape 合成二维 `rowNum × colNum`：

1. **切片选择**（`:182-185`）：colNum 默认按 256 切；若 `rowNum × ceil(colNum/512) ≤ totalCoreNum × 0.75` 则用 512 切（负载均衡阈值 0.75）。
2. **切核组合搜索 `AutoTiling`**（`:100-156`）：
   - `FindSplitCombo` 枚举所有 `m × n`（row × col）核切分组合。
   - 计算每种组合的 `delta`（负载不均衡量：因不能整除导致的尾核空转）。
   - 按 `(delta 最小, 优先切 M)` 排序，选最优组合——保证尾核不拖后腿。
3. **UB 容量 `maxUbBlockNum`**（`:209-220`）：按 FP4 / FP8 不同的输入输出字节精确估算 UB 能放下的 1×32 block 数，再 ×8 转 1×32 单位。

---

## 6. Kernel 侧分支与计算流程

### 6.1 入口路径映射

`dynamic_mx_quant.cpp:151` 的 `dynamic_mx_quant` kernel 函数，依据 tilingKey 调度到对应模板：

| tilingKey | 调用 | Kernel 类 | Tiling 数据结构 |
|:---|:---|:---|:---|
| 100/101/110/111 | `RunMainQuantPath` | `DynamicMxQuantNotTailAxis`（+FP8 变体） | `DynamicMxQuantTilingData` |
| 120/121 | `RunSmallTailQuantPath` | `DynamicMxQuantNotTailAxisOptimize`（+FP8） | 同上 |
| 10000–19999 | 直接实例化 | `DynamicMxQuantNotTailAxisOptimizeHighPerf`（小尾） | `DynamicMxQuant4OptimizeTilingData` |
| 20000–29999 | 直接实例化 | `DynamicMxQuantHP2000`（大尾） | 同上 |
| 10/11/12 | `RunTailAxisBlock32Path` | `DynamicMxQuantTailAxis`（+FP8） | `DynamicMxQuantTailAxisTilingData` |

kernel 入口对 arch35（3510）额外保存/恢复浮点溢出模式寄存器（`FLOAT_OVERFLOW_MODE_CTRL=60`），并在量化期间设为 0（`dynamic_mx_quant.cpp:167-169`）。

### 6.2 dtype 二级分流

`RunMainQuantPath` / `RunSmallTailQuantPath` 用 `IsFp8Type<TY>()`（`dynamic_mx_quant.cpp:81`）在 FP4 / FP8 两套 kernel 类间选择：
- FP8（E4M3FN / E5M2）→ `DynamicMxQuantNotTailAxisFP8` 等
- FP4（E2M1 / E1M2）→ `DynamicMxQuantNotTailAxis` 等

此外 `UseInterleavedScalePath<TY>()`（`:87`）对 E2M1 和 E4M3FN 启用 scale 交织路径。

### 6.3 核心计算实现（以尾轴模板为例）

`DynamicMxQuantTailAxis::Compute`（`tail_axis.h:861`）是算法主干，按 `scale_alg` 与 dtype 分支：

```
if (E1M2 || (E2M1 && scaleAlg==0)):
    ComputeMaxExp            →  ComputeScale           →  ComputeData(Optimize)
elif (E2M1 && scaleAlg==2):
    if dstTypeMax ∈ {0,6,7}: ComputeMaxExpDynamicDtypeRange → ComputeScaleDynamicDtypeRange → ComputeData
    else:                    ComputeMaxExpcuBLAS       → ComputeScalecuBLASFP4    → ComputeData
```

- **`ComputeMaxExp*`**：求块内最大指数。OCP 版提指数位、cuBLAS 版直接对绝对值 reduce max、DynamicDtypeRange 版取绝对值后提指数。
- **`ComputeScale*`**：由 maxExp 得 `sharedExp`，写 E8M0 的 mxscale，并算出 `recipScale = 1/mxscale`（以 BF16 指数形式，便于后续乘法）。
- **`ComputeData`**：`x * recipScale` 后按 `round_mode` cast 到目标类型。FP8 输出在 `common.h:255` 的 `CalcElement` 重载中处理。

FP4-E2M1 的 cast 走特殊定点化路径（`common.h:225-242`）：因 scale 已分离为指数，故分别计算 exp 与尾数，避免直接浮点除法的精度损失。

---

## 7. Scale Post 处理（`dynamic_mx_quant_post.h`）

当 tilingKey 带 `_ODD_SCALE`（101/111/121）时，量化阶段把 scale 先写到 **workspace**，再由 `DynamicMxQuantPost` 做后处理写回 mxscale。

**为什么需要 post？** E8M0 的 mxscale 要求：①两两成对（group）；②块数为奇数时需补零对齐。`DynamicMxQuantPost` 负责**两行交织（interleave）**与补零。

- **执行方式**：`Init` 中 `SyncAll()` 同步后，仅 `blockIdx==0` 单核执行 post（`post.h:96-99`）。
- **路径分支**（`Process:184-196`）：
  - 尾轴且 `lastSize < 16` → `TailAxisOptCompute`（scatter 补零）
  - 尾轴 → `TailAxisCompute`（DataCopyPad 补零）
  - 非尾轴 → `NonTailAxisCompute`，再按 axis 奇偶分四档：
    - `NON_ZERO`：axis 偶数，无需补零
    - `ZERO_LARGE / ZERO_MEDIUM / ZERO_SMALL`：axis 奇数，按 UB 能放下的行数分档补零
- **交织实现**（`ComputeInterleaveVF:457`）：用 `MicroAPI::Interleave` 指令把两行 scale 交错写回。

---

## 8. 关键数据结构

三套 tiling 对应三套 kernel 侧结构（`op_kernel/arch35/dynamic_mx_quant_tilingdata.h`）：

| 结构 | 用途 | 关键字段 |
|:---|:---|:---|
| `DynamicMxQuantTilingData` | 默认主模板 + 小尾优化 | `usedCoreNum`, `blockFactor/tailBlockFactor`, `ubFactor/tailUbFactor`, `ubDim`, `uo`, `blockSize`, `scaleAlg`, `calcMode`, `subNumForScale`, `dstTypeMax/invDstTypeMax` |
| `DynamicMxQuant4OptimizeTilingData` | 高性能优化模板 | `quantAxisSize`, `nAlignSize`, `mAlignGroupCount`, `totalGroupNum`, `groupPerUb`, `totalTaskNum`, `blockNumPerTask`, `ubRowLen/ubRowCount`, `quantAxisIsOdd` |
| `DynamicMxQuantTailAxisTilingData` | 尾轴模板 | `rowTileNum/colTileNum`, `rowNum/colNum`, `colNormalBlockNum/colTailLen`, `rowNormalBlockNum/rowTailLen`, `maxUbBlockNum` |

Host 侧统一参数结构 `DynamicMxQuantTilingParam`（`tiling_arch35.h:36`）汇集了所有 tiling 中间量。

---

## 9. 性能优化要点

1. **编译期 dtype 实例化**：dtype 不进 tilingKey，由 binary 配置（`config/ascend950/dynamic_mx_quant_binary.json`）的 `DTYPE_X/DTYPE_Y` 宏在编译期固化，避免运行期分支，同时控制路径组合数量。
2. **三套 tiling 适配不同访存模式**：
   - 尾轴 → 二维切核 + 负载均衡搜索（适合规整大向量）
   - 非尾轴规整 → group 交织（计算与 scale 写出重叠）
   - 非尾轴大尾 → batch 切核（按 UB 行长切分）
3. **UB 双缓冲（DB_BUFFER=2）**：所有队列都用 2 buffer，搬数与计算流水重叠。
4. **scale 分离定点化**：FP4-E2M1 把除法转成指数分离的定点运算，规避浮点除法精度与性能开销。
5. **MicroAPI 指令级优化**：`ReduceMaxWithDataBlock`、`Interleave`、`LoadAlign(DIST_DINTLV_B16)` 等专用指令直接操作向量寄存器。
6. **尾核均衡**：尾轴模板的 `AutoTiling` 用 delta 最小化保证尾核不空转；默认模板的 `tailBlockFactor` 精确处理尾核。
7. **寄存器溢出模式控制**：arch35 上临时切换 `FLOAT_OVERFLOW_MODE_CTRL` 保证量化数值行为确定。

---

## 10. 总结

DynamicMxQuant 的设计精髓在于 **一套 dtype-无关的 tilingKey 体系 + 编译期 dtype 实例化** 来管理路径爆炸：

- **算法层**：三种 scale_alg（OCP / cuBLAS / 自定义范围）对应三种块缩放策略，核心均为「maxExp → shared_exp → scale & recipScale → 乘后 cast」。
- **性能层**：按「尾轴 vs 非尾轴」「blockSize 是否 32」「postAxis 大小」三维度选 3 套 tiling，每套针对特定访存模式优化。
- **正确性层**：奇数 block 场景用 `DynamicMxQuantPost` + workspace 做两行 interleave 补零，保证 E8M0 mxscale 的两两成对与偶数对齐约束。

整个算子是 arch35 平台上 FP4/FP8 低比特量化训练与推理的关键基础算子，其 tiling 与 kernel 的多分支设计兼顾了形状泛化性与极致性能。

---

## 11. 各路径 UB（Unified Buffer）使用分析

> 约定：`DB_BUFFER = 2`（双缓冲，实际占用 = 2 × size）；`sizeof(T) = 2`（FP16/BF16）；`GetUbBlockSize() = 32B`；`GetVRegSize()` 为向量寄存器宽度；`SCALE_BUFFER_SIZE = 16KB`。所有 buffer 大小均 `CeilAlign` 到 32B。

### 11.1 各路径 UB 分配总览

| 路径 | tilingKey | inQueue(DB) | outQueue(DB) | scaleQueue(DB) | 临时 buffer | maxExp | UB 设计要点 |
|:---|:---|:---|:---|:---|:---|:---|:---|
| 默认主模板 | 100/101/110/111 | `bufSize_` | `bufSize_` | `bufSize_` | — | TBuf·VReg | 3 队列复用同尺寸，支持 ubDim 两段切分 |
| 小尾优化 | 120/121 | `ubF·bs·post·2` | 同 | 同 | — | TBuf·VReg | 同主模板结构，走 group 优化 |
| 高性能小尾 | 10000–19999 | `bnpt·nAlign·bs·2` | `bnpt·nAlignOut·bs` | `bnpt·nAlign` | — | 内联 | 以 task 为粒度，无独立 maxExp |
| 高性能大尾 | 20000–29999 | `rowLen·rowCount·2` | `rowLen·rowCount` | `rowLen·scaleRow` | tmpBuf+tmpScaleBuf | 内联 | **唯一 5-buffer 路径**，多 2 个中间量 |
| 尾轴 block32 | 10/11/12 | `maxUb·bs·2` | `maxUb·bs·/2或1` | `maxUb·1` | recipScale·2 | maxExp·2 | **精确填充 UB**，利用率最高 |
| Scale Post | 101/111/121 | 见下 | 见下 | 见下 | offsetBuf×2 | — | 单核执行，3 种配置 |

> 缩写：`ubF`=ubFactor，`bs`=blockSize，`post`=postAxisSize，`bnpt`=blockNumPerTask，`nAlign`=alignedPostAxisSize，`nAlignOut`=alignedOutputPostAxisSize，`rowLen`=ubRowLen，`rowCount`=ubRowCount，`scaleRow`=scaleUbRowCount，`maxUb`=maxUbBlockNum。

### 11.2 默认主模板 / 小尾优化（100–121）

```cpp
bufferSize_ = ubFactor_ * blockSize_ * sizeof(T);              // 尾轴分支 (ubDim_==DIM2)
bufferSize_ = ubFactor_ * blockSize_ * postAxisSize_ * sizeof(T); // 非尾轴分支
bufferSize_ = CeilAlign(bufferSize_, GetUbBlockSize());
InitBuffer(inQueue_,    DB_BUFFER, bufferSize_);   // ×2
InitBuffer(mxScaleQueue_,DB_BUFFER, bufferSize_);  // ×2
InitBuffer(outQueue_,   DB_BUFFER, bufferSize_);   // ×2
InitBuffer(maxExpBuf_,  GetVRegSize());            // ×1
```
- **总占用** ≈ `6 × bufferSize_ + VRegSize`
- **特征**：3 个队列统一用 `bufferSize_`，牺牲少量冗余（scale/out 实际更小）换取模板统一；支持 `ubDim_=2` 的 post 轴两段切分与任意 blockSize/pad。

### 11.3 高性能小尾（10000–19999，`NotTailAxisOptimizeHighPerf`）

```cpp
InitBuffer(inQueue_,     DB_BUFFER, blockNumPerTask_ * alignedPostAxisSize_  * blockSize_ * sizeof(X));
InitBuffer(outQueue_,    DB_BUFFER, blockNumPerTask_ * alignedOutputPostAxisSize_ * blockSize_); // FP4:/2, FP8:1
InitBuffer(mxScaleQueue_,DB_BUFFER, blockNumPerTask_ * alignedPostAxisSize_);
```
- **无独立 maxExp buffer**（maxExp 在向量寄存器内联完成，不落 UB）
- **以 task 为粒度**：每核每次处理 `blockNumPerTask_` 个 block，UB 占用与 task 大小强绑定。

### 11.4 高性能大尾（20000–29999，`HP2000`）—— 唯一 5-buffer 路径

```cpp
scaleUbRowCount   = CeilDiv(ubRowCount_, 2*blockSize_) * 2;
inBufferSize_     = ubRowLen_ * ubRowCount_   * sizeof(X);     // 输入
mxScaleBufferSize_= ubRowLen_ * scaleUbRowCount;               // scale
outBufferSize_    = ubRowLen_ * ubRowCount_;                   // 输出
tmpBufferSize_    = ubRowLen_ * scaleUbRowCount * sizeof(X);   // 1/scale 中间量
tmpScaleBufferSize_ = mxScaleBufferSize_;                      // scale interleave 中间量
InitBuffer(inQueue,     DB_BUFFER, inBufferSize_);     // ×2
InitBuffer(mxScaleQueue,DB_BUFFER, mxScaleBufferSize_);// ×2
InitBuffer(outQueue,   DB_BUFFER, outBufferSize_);     // ×2
InitBuffer(tmpBuf,              tmpBufferSize_);       // ×1
InitBuffer(tmpScaleBuf,         tmpScaleBufferSize_);  // ×1
```
- **为什么多 2 个 buffer？** post 轴很大时，scale 的 `1/scale`（fp16）和交织（interleave）无法在寄存器内完成，必须落 UB；用 UB 换取大尾场景的计算密度。
- **总占用** ≈ `2×(in+scale+out) + tmp + tmpScale`，是所有路径中最高的。

### 11.5 尾轴 block32（10/11/12，`TailAxis`）—— 精确填充

```cpp
InitBuffer(inQueue_,       DB_BUFFER, maxUbBlockNum_ * blockSize_ * sizeof(T));
InitBuffer(outQueue_,      DB_BUFFER, maxUbBlockNum_ * blockSize_ / 2 (FP4) 或 1 (FP8));
InitBuffer(mxScaleQueue_,  DB_BUFFER, maxUbBlockNum_ * 1);
InitBuffer(maxExpBuffer_,            maxUbBlockNum_ * sizeof(uint16));
InitBuffer(recipScaleBuffer_,        maxUbBlockNum_ * sizeof(uint16));
```
- **`maxUbBlockNum_` 由 host 精确计算**（`tail_axis_tiling.cpp:209-220`），按 FP4/FP8 不同字节估算"UB 恰好能放下的 1×32 block 数"，再 ×8 转 1×32 单位——**UB 利用率最高的路径**。
- 代价：仅支持尾轴 + blockSize=32 的规整场景。

### 11.6 Scale Post（post.h，101/111/121 触发）

`SyncAll()` 后仅 `blockIdx==0` 单核执行，3 种配置：

| 触发条件 | buffer 配置 | UB 占用 |
|:---|:---|:---|
| 尾轴 & `lastSize < 16`（TailAxisOptCompute） | inQueue1(2×16K) + outQueue(2×16K) + offsetBuf(64K) + offsetTmpBuf(64K) | **192 KB** |
| 尾轴 & `lastSize ≥ 16`（TailAxisCompute） | inQueue(2×16K) | 32 KB |
| 非尾轴（NonTailAxisCompute） | inQueue1(2×16K) + inQueue2(2×16K) + scaleQueue(2×2×16K) | **128 KB** |

### 11.7 UB 设计哲学对比

| 路径 | buffer 数 | UB 利用率 | 灵活性 | 适用 |
|:---|:---:|:---:|:---:|:---|
| 默认主模板 | 4 | 中 | ★★★ 任意 shape/blockSize/pad | 兜底 |
| 小尾优化 | 4 | 中 | ★★ 规整小尾 | 中等性能 |
| 高性能小尾 | 3 | 高 | ★ 小尾规整 | 高性能小尾 |
| 高性能大尾 | 5 | 中（换密度） | ★ 大尾 | 高性能大尾 |
| 尾轴 block32 | 5 | **最高** | ★ 仅尾轴 bs32 | 高性能尾轴 |

规律：**buffer 越少/越精确 → UB 利用率越高，但适用场景越窄**。算子用"通用兜底 + 多级特化"实现泛化性与性能的折中。

---

## 12. dst_type_max 取值约束分析（下界已放宽至 4，4 触发自适应）

### 12.1 校验规则（已更新）

`tiling_arch35.cpp:241-245` 限定 `dst_type_max ∈ {0, 4} ∪ [6.0, 12.0]`（**仅单独放行 4**，其余 (0,6) 仍报错，**已实施**）。其中 **`dst_type_max=4` 被重载为 per-block 4/6 自适应触发器**（见 §14），不再表示"固定 D=4 量化"。该属性仅在 `scale_alg=2`（Dynamic Dtype Range）+ FP4_E2M1 时生效。

### 12.2 根本原因：6.0 是 FP4_E2M1 的物理最大正常值

FP4_E2M1（1 符号 + 2 指数 + 1 尾数）能表示的最大 normal 数 = `1.5 × 2² = 6.0`（代码 `FP4E2M1_MAX = 6.0`，`FP4_E2M1_BF16_MAX_EXP = 0x0100` 对应 emax=2）。

`dst_type_max` 的语义是 **"量化归一化时假定的目标最大值"**，scale 公式为：

```
scale = max|x| / dst_type_max      →      y = x / scale = x * dst_type_max / max|x|
```

- 若 `dst_type_max < 6`：scale 偏大，归一化后 `y` 会**超出 FP4_E2M1 的可表示范围** → 量化结果饱和溢出；同时 FP4 的 6.0 码点永远无法被映射到，**语义自相矛盾**（声明了一个比 dtype 物理上限还小的"最大值"）。
- 因此 **6.0 是不可逾越的下界**，它就是输出 dtype 本身的最大值。

### 12.3 实现层面：按 dst_type_max 分档走不同 scale 计算路径

kernel 中（`tail_axis.h:139-143` 与 `Compute:896-926`）按 dst_type_max 选择路径与位运算常量：

| dst_type_max | addValueBit | subNumForScale(host) | scale 计算路径 | 说明 |
|:---:|:---:|:---:|:---|:---|
| 0（默认） | 0x003f | 0x000000c1 | `ComputeScaleDynamicDtypeRange` | 等价于 6.0 |
| 6.0 | 0x003f | 0x000000c1 | 同上 | 标准 FP4E2M1 范围 |
| 7.0 | 0x001f | 0x000000e1 | 同上 | 扩展一档（FP6_E3M2 max=7） |
| (7, 12] | — | — | `ComputeScalecuBLASFP4`（通用浮点） | 用 invDstTypeMax 浮点除法 |
| **(0, 6)** | — | — | **无实现路径** | **报错** |

位运算原理（`ComputeScaleDynamicDtypeRange:559-568`）：
```cpp
vdMaxExpAdd = vdMaxExp + addValueBit;          // BF16 指数域进位补偿
vdMaxExpAdd = clamp(vdMaxExpAdd, FP4_E2M1_BF16_MAX_EXP);
sharedExp   = vdMaxExpAdd - FP4_E2M1_BF16_MAX_EXP;
```
`addValueBit`（0x003f / 0x001f）是把 maxExp 对齐到 dst_type_max 对应指数的**尾数进位补偿值**，等价于 `shared_exp = floor(log2(max|x|)) − floor(log2(dst_type_max))`。这些补偿值是针对 emax ∈ {2, 3}（即 dst_type_max ∈ {6, 7}）预计算的，**无法表达 dst_type_max < 6（emax < 2）的情形**。

### 12.4 上界 12.0 的由来

上界 12 对应可表示指数范围上限：`log2(12) ≈ 3.58`，emax=3，即 FP6_E3M2 类（max≈7）到 FP6_E2M3 类（max≈12）的动态范围。超过该范围，FP4 的 2 位指数位无法覆盖，硬件位运算常量也不再适用，故设 12 为上界。

### 12.5 结论（已更正）

> **更正**：早期分析称"dst_type_max<6 会溢出"**不准确**。实际上 dst_type_max<6 并不溢出（量化后 y_max 落入 [D, 2D)，经饱和夹到 FP4 的 6）。dst_type_max=4 与 6 各有优势（4 避免大值饱和、6 小值精度高，非退化，见 §14.3），故 **4 已被重载为 4/6 自适应触发器**。

当前约束 `dst_type_max ∈ {0, 4} ∪ [6.0, 12.0]`：
1. `=0`：哨兵值，用 FP4E2M1 默认最大值 6.0；
2. `=4`：per-block 4/6 自适应（§14），**仅尾轴 + blocksize=32**（host 在 BaseCalc 后校验，非尾轴/非 bs32 直接报错，确保"输入 4 才走自适应"）；
3. `∈{6,7}`：位运算快速路径（DynamicDtypeRange）；`(6,12]` 其余值走浮点路径（cuBLAS）；
4. `(0,6) 且 ≠4` 不支持：仅单独放行 4（占作自适应触发器），其余 (0,6) 值无实现需求。

`dst_type_max = 0` 是哨兵值，表示"用 dtype 默认最大值"（FP4E2M1 → 6.0）。

---

## 附录 A：TilingKey 分支决策树

```
              入口: Tiling4DynamicMxQuant
              (校验 dtype/attr/shape；取 coreNum/ubSize/vfLen)
                          │
                BaseCalc: 合轴 → preAxis × quantAxis × postAxis
                          │
        ┌─────────────────┼───────────────────────┐
        ▼                 ▼                       ▼
 [非尾轴 & 规整?]     [尾轴 & bs==32?]          [else 默认]
 IsOptForNotLast-    IsTailAxisAnd-              │
 QuantAxis           BlockSize32                 DoTiling
 (postAxis≤128 &     (尾轴 & bs=32)              │
  bs==32 & 能进UB)        │                CalcTilingKey:
        │                 │                 ┌─────┴─────┐
        ▼                 ▼               尾轴?       非尾轴
  OptimizeTiling     TailAxisTiling          │           │
        │                 │               100/101   postAxis>vReg
  SetTilingKey:      key = 10/11/12                  或 bs>320?
  postAxis≤128?      (scaleAlg)                       ├ 是→110/111
  ├ ≤128 → 1?????                              (大尾) └ 否→120/121
  └ >128 → 2?????                                    (小尾优化)
  (万位 1=小尾 / 2=大尾)
  ┌────────┴────────┐
  小尾 → HighPerf    大尾 → HP2000
  (10000-19999)      (20000-29999)

  奇数 block 数(key 末位 odd=1) → 量化写 workspace + Post 交织回写
```

## 附录 B：各路径适用场景图

```
输入 x: shape[..., quantAxis, postAxis...]
                    ↑ axis
      preAxis ──────┘        └──── postAxis (axis 之后所有维融合)

┌──────────────────────────────────────────────────────────────────┐
│ ① 尾轴量化  (axis = -1,  postAxis = 1)                            │
│      x:  ╔══╤══╤══╤══╤══╗  ← preAxis 行                          │
│           ║b0│b1│b2│..│p ║     每行 N 个元素，沿 N 按 bs 分块     │
│           ╚══╧══╧══╧══╧══╝                                       │
│   bs==32 ─────────► 尾轴 block32 (key 10/11/12)        ★最优     │
│   bs>32 或 N 不整除 ─► 默认主路径尾轴 (key 100/101)               │
├──────────────────────────────────────────────────────────────────┤
│ ② 非尾轴 + 小尾  (postAxis ≤ 128)                                 │
│      x:  quantAxis 方向 (每格 1 block)                            │
│           ╔══╗╔══╗╔══╗   postAxis 较短（≤128）                   │
│           ╚══╝╚══╝╚══╝                                           │
│   规整(bs==32) ─────► 高性能小尾优化 (key 10000-19999)  ★最优     │
│   否则 ────────────► 小尾优化 (key 120/121)                      │
├──────────────────────────────────────────────────────────────────┤
│ ③ 非尾轴 + 大尾  (postAxis > 128)                                 │
│      x:  ╔══════════════════╗  postAxis 很长                     │
│           ╚══════════════════╝                                   │
│   ──────────────► 高性能大尾优化 (key 20000-29999)    ★最优      │
│   或 默认主路径大尾 (key 110/111)                                │
└──────────────────────────────────────────────────────────────────┘

  选路三要素：① axis 是否尾轴  ② blockSize 是否 32  ③ postAxis 大小

---

## 13. dst_type_max=4 的实现（校验放宽已实施；4 重载为 4/6 自适应触发）

> **实施状态（2026-06-18）**：方案 A（host 校验下界 6→4）**已实施**于 `tiling_arch35.cpp:242,244`；同时 `dst_type_max=4` 的语义已**重载**为 per-block 4/6 自适应触发器（非固定 D=4 量化），kernel 侧 `tail_axis.h` 已加入 `ComputeAdaptive46` 路由与蓝图（见 §14）。

> 需求：让 `dst_type_max=4`（当前校验拒绝的 (0,6) 区间）可用。结论：**数学合法、不溢出，最小改动只需放宽 host 校验 1 处，kernel 零改动**。

### 13.1 可行性结论（不溢出证明）

`scale_alg=2` 公式：`shared_exp = floor(log2(max|x|)) − emax`，`emax = floor(log2(dst_type_max))`。

- `floor(log2(4)) = 2`，与 `floor(log2(6)) = 2` **相同**，两者 emax 一致
- 量化后最大幅值 `y_max = round(M·2^(emax−p)) ∈ [4, 8)`，FP4_E2M1 正向最大值=6，**饱和舍入下夹到 [−6,6]**，与默认 dst_type_max=6 的最坏区间完全相同 → 不比 6 更易溢出
- 浮点路径（calcMode=3）用 `amax × invDstTypeMax`，**与 dst_type_max 数值解耦**，对任意正倒数成立

### 13.2 当前不支持的根因（三层，仅第一层是硬阻塞）

| 层 | 位置 | 对 dst_type_max=4 的影响 |
|:---|:---|:---|
| **A. host 校验** | `tiling_arch35.cpp:241-245` 拒绝 (0,6) | **唯一硬阻塞**，4 在此被 OP_LOGE 拦截，进不了 kernel |
| B. calcMode 路由 | 两处 `SetCalcMode`（`:374-381` / optimize`:141-148`）+ 尾轴 kernel `tail_axis.h:897` | 4 不在 {0,6,7} → **自动落 calcMode=3 浮点路径**（恰好正确） |
| C. 位运算常量 | `subNumForScale` 仅 6→0xc1、7→0xe1 | 4 走浮点路径**根本不读这组常量**，非阻塞 |

关键：**kernel 侧已就绪**，问题只在 host 入口校验。

### 13.3 方案 A（推荐）：放宽校验，4 走浮点路径

`op_host/arch35/dynamic_mx_quant_tiling_arch35.cpp:241-245`：

```cpp
// 改前：dstTypeMax < 6 被拒
OP_CHECK_IF(
    tilingParam.dstTypeMax < 0 || (tilingParam.dstTypeMax > 0 && tilingParam.dstTypeMax < 6) ||
        tilingParam.dstTypeMax > 12,
    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(..., "[6, 12] or equal to 0"), return ge::GRAPH_FAILED);
// 改后：仅单独放行 4（合法集 {0,4}∪[6,12]，其余 (0,6) 仍拒）
OP_CHECK_IF(
    tilingParam.dstTypeMax < 0 ||
        (tilingParam.dstTypeMax > 0 && tilingParam.dstTypeMax < 6 &&
         !Ops::Base::IsFloatEqual(tilingParam.dstTypeMax, NUM_FOUR_FLOAT)) ||
        tilingParam.dstTypeMax > 12,
    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(..., "0, 4, or [6, 12]"), return ge::GRAPH_FAILED);
```

**无需改动**（确认即可）：`invDstTypeMax`（`:234-236`，4 非零自动算 0.25）、`SetCalcMode`（4 落 MODE_THREE）、所有 kernel 的 calcMode=3 浮点路径、`dstTypeMax==0` 默认仍 1/6（`:237-238`）。

### 13.4 方案 B（可选）：位运算快速路径常量

若希望 4 也享受 calcMode=2 位运算加速，推导出的精确常量（用 6/7 反推公式验证）：

```
addValueBit    = 0x7F − mant(dst_type_max)     → 4: 0x7F − 0x00 = 0x7F
subNumForScale = 0x80 + mant(dst_type_max) + 1 → 4: 0x80 + 0 + 1 = 0x81
（mant = dst_type_max 的 BF16 低 7 位尾数：6→0x40, 7→0x60, 4→0x00）
```

需在两处 `SetCalcMode` 白名单加 `IsFloatEqual(dstTypeMax,4)`、两处 `subNumForScale` 加 `0x00000081` 分支、kernel `Init` 加 `addValueBit=0x7f` 分支。改动多、维护性差，**仅当 4 是高频值才考虑**。

### 13.5 风险与 UT

- 精度：`|x|∈(4,6]` 区间用更粗 scale，UT 需覆盖横跨 (4,6]、恰好 4、恰好 6 的用例
- host UT：`dst_type_max=4` 通过、`3` 仍拒、校验 calcMode=MODE_THREE、`invDstTypeMax≈0.25`
- 回归：`{0,6,7,8,10,12}` 既有用例全绿

---

## 14. dst_type_max=4：per-block 4/6 自适应量化（var 判据，已实现，待编译验证）

> **实施状态（2026-06-18）**：kernel 已完整实现于 `tail_axis.h` —— `ComputeAdaptive46` 主函数 + 3 helper：
> - `ComputeScaleDdr46`（**优化版**）：由 maxExp（|x| 含尾数）与 addValueBit 派生 E8M0 scale + recipScale，**复用 `ComputeScaleDynamicDtypeRange` 位运算**（addValueBit 尾数进位实现 ceil(log2(max/D))，纯 Add+And，比 cuBLAS 浮点 Mul+Cast 快）；D=6 用 `0x3f`、D=4 用 `0x7f`（新增常量 `ADD_VALUE_FOR_BF16_D4`）。max 改用 `ComputeMaxExpDynamicDtypeRange`（产含尾数的 |x|，供 addValueBit 进位）
> - `ComputeVarForCand46`：双候选各做 量化→反量化→误差→`ReduceSumWithDataBlock` 得 per-block Σe/Σe²（双搬两路 e0/e1 分别归约后相加）
> - `CompareSelect46`：var 比较（var=Σe²/n−(Σe/n)²），Select 写出最终 mxScale/recipScale
>
> 以下 MicroAPI 点已在代码内 ⚠ 标注、需编译环境验证：
> 1. `Cast<float,U>`（FP4→fp32 反量化，dequant 回算依赖）
> 2. per-block recipScale/scale 广播到块内 32 元素
> 3. `Reg::ReduceSumWithDataBlock` 签名与 8 段粒度（与已用的 `ReduceMaxWithDataBlock` 同构）
> 4. `scaleFp32 = E8M0<<23` 位构造 + reinterpret 为 FP32
> 5. DC/均匀块 var 平局：首版按严格小于判，mse 决断从略（可后续补）

> **设计演进说明**：本方案最初以 `scale_alg=3` 为触发器、floor/ceil 双候选设计。经与需求对齐，最终改为 **`dst_type_max=4` 触发**（4 与 6 是用户指定的两个候选目标最大值），双候选为 `scale_4=2^floor(log2(M/4))` 与 `scale_6=2^floor(log2(M/6))`，判据为 `var(x−dequant)`。数学上 `scale_4 ∈ {scale_6, 2·scale_6}`，与 floor/ceil 等价；`dst_type_max=4` 不再表示固定 D=4 量化，而是自适应模式的触发值。

> 需求：per-block 在 `2^floor` 与 `2^ceil` 两个 scale 候选间，按量化误差方差 `var(x−dequant)` 选优。新增 `scale_alg=3`，仅 FP4_E2M1、blocksize=32。
>
> ⚠️ 本章算法结论经独立复核修正：自动化分析的"s_lo 更优"反例数值有误，真实非退化窗口比初判更窄（见 14.3）。

### 14.1 背景与动机

标准 `scale_alg=2` 固定用 ceil scale（无饱和，网格粗）。但不同 block 数据分布对 scale 方向偏好不同：

- **大值稀疏 + 小值密集**的 block（典型 NN 激活）：细网格（floor scale）让小值更精确，即便最大值饱和，整体误差方差可能更低
- **大值聚集**的 block：粗网格（ceil scale）避免大面积饱和，更优

`scale_alg=3` 让每个 block 自适应选择，`s_hi` 候选恒等于 `scale_alg=2` 的 ceil → **alg=3 是 alg=2 的超集**，选 s_hi 时行为与 alg=2 完全一致，仅选 s_lo 时不同。

### 14.2 算法定义

对每个 block（blocksize=32，y=FP4_E2M1，D=6）：

```
1. M = max|x_i|
2. 候选（相邻 2 的幂）:
     s_lo = 2^floor(log2(M/D))        # 细网格，值域 [0, 2D), M 处饱和到 D
     s_hi = 2^ceil(log2(M/D)) = 2·s_lo # 粗网格，值域 [0, D], 无饱和 (= scale_alg=2 的 ceil)
     特例: M/D 恰为 2 的幂 → s_lo=s_hi，跳过比较
3. 对每个候选 s:
     q_i   = cast_fp4(x_i / s)
     dequant_i = q_i · s
     e_i   = x_i − dequant_i
     var_s = (Σe_i²)/n − ((Σe_i)/n)²      # n=32
4. s* = argmin(var_s)
   输出 y_i = cast_fp4(x_i / s*),  mxscale = s* (E8M0)
```

### 14.3 非退化性分析（独立复核修正）

**复核结论：算法非完全退化，但 s_lo 更优的窗口较窄，收益须用真实数据验证。**

**(a) 自动化分析的 CASE1 数值有误（已复核纠正）**

原分析举例 block=16×0.3+16×3.5 (M=3.5) 声称 s_lo 更优。重算：

| 候选 | 误差构成 | var |
|:---|:---|:---|
| s_lo=0.5 | 16×(0.05) + 16×(0.5) | 4.04/32 − (8.8/32)² = **0.0506** |
| s_hi=1.0 | 16×(−0.2) + 16×(−0.5) | 4.64/32 − (−11.2/32)² = **0.0225** ← 原分析误为 0.123 |

实际 **var_hi < var_lo，s_hi 更优**。该反例不成立。

**(b) 真实 s_lo 更优的窄窗口（独立验证）**

block = 31×0.3 + 1×M，**M 略超 6**（M=6.01），s_lo=1 / s_hi=2：

| | s_lo=1 | s_hi=2 |
|:---|:---|:---|
| 小值 0.3 | →0.5, e=−0.2 | →0, e=+0.3 |
| M=6.01 | 饱和→6, e=+0.01 | →3×2=6, e=+0.01 |
| **var** | **0.00133** | 0.00254 |

s_lo 更优 ✓。机理：M 刚略超 6·s_lo 时饱和损失极小（0.01），31 个小值在 s_lo 细网格精度更高（0.2 vs 0.3）累积占优。

**真实边界**：s_lo 更优 ⟺ `M ∈ [6·s_lo, ~7.2·s_lo)` 且 block 小值密集。M 越大越倾向 s_hi（饱和损失主导）。

**(c) 几何解释**

s_lo 网格 = s_lo×{0,0.5,1,1.5,2,3,4,6}（低段步长 0.5·s_lo，8 点覆盖 [0,6·s_lo]）
s_hi 网格 = 2·s_lo×码点 = s_lo×{0,1,2,3,4,6,8,12}（低段步长 s_lo，6 点覆盖 [0,6·s_lo]）

**s_hi 网格是 s_lo 网格在 [0,6·s_lo] 内的子集** → 对 v<6·s_lo 的小值，s_lo 误差 ≤ s_hi 误差；对 v≥6·s_lo 的值，s_lo 饱和（大误差）、s_hi 不饱和。var 权衡即"小值段精度收益 vs 饱和段损失"。

**(d) 判据边界（必须显式处理）**

| 边界 | 问题 | 对策 |
|:---|:---|:---|
| **DC/常数块** | var=E[e²]−E[e]² 对"全块误差相同"失明（32×5.0 两候选 var 都 0，但 mse 差 4×） | `|Δvar|<ε` 时用 mse 决断（Σe² 小者胜） |
| **全零块** M=0 | log2(0)=−∞，1/s 未定义，整链 NaN | 前置特判：直接输出 y=0、mxscale=E8M0 最小值 |
| **幂边界** M/D=2^k | s_lo=s_hi，双算浪费 | 检测尾数==0 跳过（连续数据 P≈0，是正确性保险非性能优化） |

### 14.4 输出格式自洽性

- `mxscale`：E8M0，per-block 1 字节，指数已区分 s_lo/s_hi（差 1），复用现有 `mxScaleQueue_`/CopyOut
- `y`：FP4_E2M1，复用现有 `ComputeDataOptimize` 写出
- 反量化 `y·mxscale` 与 var 比较中所选 scale 严格一致（前提：dequant 与最终 y 用同一 cast 路径、同一 roundMode）
- **无新增标志位**，三个 tilingData 结构（`tilingdata.h:20/48/80`）均无需新增字段

### 14.5 数据流（尾轴 block32 模板扩展）

```
CopyIn(x, pad)
   │
   ▼
ComputeMaxExpcuBLAS  ──► maxExp[]   (M 复用, 1×, 沿用 tail_axis.h:423)
   │
   ▼
ComputeScaleCandidates  ◄── 新增
   │  由 maxExp 同时派生:
   │    s_lo (floor) / recipScaleLo
   │    s_hi (ceil)  / recipScaleHi   (= recipScaleLo 指数 −0x0080)
   │    equalMask (尾数==0, s_lo==s_hi 短路)
   ▼
ComputeQuantVarDual  ◄── 新增 (先 lo 后 hi 时分复用寄存器)
   │  lo 路: x·recipLo→cast_fp4 q_lo→dequant=q_lo·s_lo→e=x−dequant
   │         →e²→ReduceSumWithDataBlock→ΣeLo, ΣeSqLo
   │  hi 路: 同理 →ΣeHi, ΣeSqHi
   ▼
ComputeVarSelectAndStore  ◄── 新增
   │  var_lo=ΣeSqLo/32−(ΣeLo/32)²,  var_hi 同理
   │  loBetter = (var_lo<var_hi); equalMask 处强制; |Δvar|<ε 走 mse
   │  Select 出 finalMxScale / finalRecipScale
   ▼
ComputeDataOptimize<roundMode>(x, finalRecipScale → y)   (复用现有, line 743-858)
   │
   ▼
CopyOut(y, mxScale)   (复用现有)
```

### 14.6 kernel 实现伪代码（`tail_axis.h`，SCALE_ALG==3 分支）

```cpp
// P1.4 双候选 scale 派生（复用 ComputeScalecuBLASFP4 的 exp32/man32/p0 推导）
ComputeScaleCandidates(maxExp, mxScaleLo, recipLo, mxScaleHi, recipHi, equalMask):
    exp32  = floor(log2(M/D))        // ShiftRights(M·invMax, 23)
    man32  = M·invMax & MAN_MASK
    p0     = (exp32>0 && exp32<254 && man32>0)   // 需进位 = 尾数非零 = s_lo≠s_hi
    equalMask = !p0
    mxScaleLo  = exp32;          recipLo  = bias − (exp32<<7)
    mxScaleHi  = exp32 + p0;     recipHi  = recipLo − 0x0080   // s_hi=2·s_lo ⇒ 1/s_hi 指数−1
    // NaN/INF/全零沿用 cmpResult/zeroMask 兜底

// P1.5 双候选量化+方差归约（严格先 lo 后 hi，复用同一组寄存器）
ComputeQuantVarDual(x, recipLo, recipHi, ΣeLo, ΣeSqLo, ΣeHi, ΣeSqHi):
    for cand in {lo, hi}:
        x_fp32 = Cast(x)
        q      = x_fp32 · recipCand → ComputeFP4FromHalf → cast_fp4   // 复用 line 967-1009
        deq    = q · 2^expCand                                          // exp<<23 构造 2 的幂
        e      = x_fp32 − deq
        e2     = e · e
        ΣeCand    = ReduceSumWithDataBlock(e)        // block 粒度必须=32, 见风险 b
        ΣeSqCand  = ReduceSumWithDataBlock(e2)
        StoreUnAlign → varBuffer_

// P1.6 方差比较与选择
ComputeVarSelectAndStore(ΣeLo, ΣeSqLo, ΣeHi, ΣeSqHi, mxScaleLo/Hi, recipLo/Hi):
    var_lo = ΣeSqLo·invN − (ΣeLo·invN)²      // invN=1/32 编译期常量
    var_hi = ΣeSqHi·invN − (ΣeHi·invN)²
    loBetter = Compare(var_lo, var_hi, LT)
    loBetter |= equalMask                     // 幂边界强制 lo（等价）
    if |var_lo−var_hi| < eps:                  // DC 盲点：改 mse 决断
        loBetter = (ΣeSqLo < ΣeSqHi)
    finalMxScale   = Select(mxScaleLo, mxScaleHi, loBetter)
    finalRecip     = Select(recipLo,    recipHi,    loBetter)
    StoreAlign → 覆盖 recipScaleBuffer_/scaleLocal
```

**Compute 分发**（`tail_axis.h:896` 后新增 else if，`:926` 前）：

```cpp
} else if constexpr (IsSame<U, fp4x2_e2m1_t>::value && SCALE_ALG == DIGIT_THREE) {
    ComputeMaxExpcuBLAS(xLocalAddr, maxExpLocalAddr, LoopNum2VF);
    ComputeScaleCandidates(...);
    ComputeQuantVarDual(...);
    ComputeVarSelectAndStore(...);
    // 按 roundMode 走标准 ComputeDataOptimize 写最终 y
}
```

### 14.7 host 改动（P0，file:line 级）

| 文件 | 行 | 改动 |
|:---|:---|:---|
| `tiling_arch35.cpp` | 205-208 | `scaleAlg > 2` → `> 3`，错误信息加 3 |
| `tiling_arch35.cpp` | 228 后新增 | `scale_alg==3 && yDtype!=DT_FLOAT4_E2M1` 报错（仅 E2M1） |
| `tiling_arch35.cpp` | 228 后新增 | `scale_alg==3 && blockSize!=32` 报错 |
| `tiling_arch35.cpp` | 368-398 | SetCalcMode 加 `scaleAlg==3 → calcMode=MODE_FOUR=4`（顶部加 `NUM_THREE=3; MODE_FOUR=4;`） |
| `optimize_tiling_arch35.cpp` | 135-163 | 同上（顶部补 `NUM_THREE`/`MODE_FOUR`，else 报错信息加 3） |
| `optimize_tiling_arch35.cpp` | DoTiling 入口 | **拦截 scaleAlg==3**（强制非优化/走尾轴），避免 calcMode=4 产生悬挂 tilingKey |
| `tail_axis_tiling_arch35.cpp` | 158-163 | `DIGIT_TEN+scaleAlg` 自动得 13，仅更新注释 |
| `optimize_tiling_arch35.cpp` | 165-174 | 个位 `digit=calcMode` 自动落 4，仅更新注释 |
| `dynamic_mx_quant.cpp` | 73/164/315 后 | 新增 `#define ..._SCALE_ALG_THREE 13`，REGISTER range `<=13`，新增 key 13 分支 |

`invDstTypeMax` 默认逻辑（`:234-239`）对 alg=3 正确（dstTypeMax=0→1/6）。dstTypeMax 范围校验（241-245）保持不变。tilingData 三个结构**均无需新增字段**。

### 14.8 高性能模板 fallback（P2）

高性能模板（small_tail/large_tail）**首版不直接实现** scale_alg=3，理由：

1. 现有 `calcMode==ModeThree` 在 `small_tail.h:629` / `large_tail.h:258,271` 是 `ModeOne` 的别名（走 cuBLAS/Ocp 单 scale），非双候选
2. 两文件 **0 个 Reduce 指令**，per-row 布局下 32 元素跨多行分散，无块归约基础设施
3. `small_tail` 单 Compute 已声明 38+18 个 RegTensor，再叠双候选必 spill

**做法**：host 在 optimize `DoTiling` 入口拦截 scaleAlg==3，使 alg=3 只产生尾轴 tilingKey=13，高性能模板完全不触碰。若产品要求非尾轴也支持，需新建独立 fallback kernel，**首版限定 alg=3 仅尾轴 + blockSize==32**。

### 14.9 开销分析

| 维度 | 估算 | 说明 |
|:---|:---|:---|
| **计算** | ~3.3× 指令 / 1.8–2.5× wall-clock | 双 cast（最重）+ 双 dequant + 4 个 ReduceSumWithDataBlock（瓶颈，吞吐低于 ALU）。GM 读 x 仍 1×（memory-bound），掩盖部分计算放大 |
| **UB** | +18 B/block（<1.5%） | 新增 `recipScaleHiBuffer_`（2B）+ `varBuffer_`（4×4B FP32）。`maxUbBlockNum_` 缩 ~10% 吸收，不触上限 |
| **寄存器** | 峰值 +4–6 个 | 严格**先 lo 后 hi 时分复用**避免翻倍；双 recipScale + Σ累加器可尽早 StoreUnAlign 释放，不 spill |
| **GM 带宽** | 不变 | 这是开销可控的根本 |

**缓解手段**：幂边界 skip（零成本安全快路径）；复用被选中候选的 q（cast 段 2×→1.5×）；dequant 用 BF16 近似（P3，省 ~40%，首版用 FP32 保正确性）。

### 14.10 风险与 UT 设计

| # | 风险 | UT |
|:---|:---|:---|
| a | **饱和语义**：s_lo 必饱和最大点，var 对 DC/均匀块失明 | UT1：32×5.0 均匀块断言两 var≈0、走 mse 选 s_hi（mse 4.0 vs 1.0） |
| b | **var reduce 精度**：BF16 累加丢精度；`ReduceSumWithDataBlock` block 粒度未确认 | **必须 FP32 reduce**。P1 第 0 步写 reduce-sum PoC 验证粒度=32。UT3：31×0.3+M=6.01 块断言选 s_lo |
| c | **dequant 自洽**：var 用的 dequant 须与最终 y 同 q 同 roundMode | dequant 复用 `ComputeFP4FromHalf` 输出 q，不二次 cast。UT4：RINT/ROUND/FLOOR 三模式断言 `y·mxscale ≈ dequant` bit-exact |
| d | **幂边界误判**：全 0 / INF / NaN block 的 man32==0 误判 | equalMask 复用 cmpResult/zeroMask 兜底。UT5：全 0 块 y=0 不 NaN；INF 块走 NaN 路径 |
| e | **s_hi recipScale 下溢** | clamp 到 0，与 zeroMask 一致。UT6：s_lo 极大块不异常 |
| f | **与 alg=2 共存** | UT7：聚集块同输入 alg=2 与 alg=3 的 y/mxscale bit-exact；bulk+离群块 alg=3 var 更低 |
| g | **calcMode=4 悬挂 key** | optimize DoTiling 拦截 scaleAlg==3。UT8：alg=3+非尾轴断言走 fallback 或报错，不静默跳过 |
| h | **host 校验收紧** | UT9：alg=3 + E1M2/FP8/blockSize=64 断言 OP_LOGE。UT10：三路 tilingKey 断言（尾轴=13） |

**golden**：`tests/assets/golden.py` 新增 alg=3 三类用例（幂边界 / lo 更优 / hi 更优），含每块 s_lo/s_hi/var/mse/最终 s*/期望 y。

### 14.11 实施路径与建议

**分阶段**：P0 host 放行（~0.5d，零 kernel 风险）→ P1 尾轴 alg=3 跑通（核心，~3-5d）→ P2 高性能 fallback（~0.5d）→ P3 精度/吞吐调优（~2d）。

**最大不确定点（需 PoC 先行）**：
1. `Reg::ReduceSumWithDataBlock` 是否存在且 block 粒度=32（P1 第 0 步必须验证）
2. P0 calcMode=4 悬挂 key（建议 P0 即在 optimize 拦截）
3. DC 盲点 ε 阈值（UT1 标定）

**前置建议（强烈）**：s_lo 更优窗口窄（M∈[6,~7.2]·s_lo + 小值密集），实现前**先用真实模型激活/权重离线统计** s_lo 更优 block 的占比与 var 相对收益，用数据判断 ~3× 开销是否划算。若占比低，alg=2（纯 ceil）已是单选最优；若占比可观，alg=3 作为可选高精度模式值得做。
```
