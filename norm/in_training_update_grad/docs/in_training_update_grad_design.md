# INTrainingUpdateGrad 算子设计文档（arch35 / Ascend 950）

> 本文档为**描述/逆向析出型设计文档**：基于 `norm/in_training_update_grad` 仓库现有源码梳理算子架构、算法、Tiling、kernel 实现与数据流，用于理解而非从零开发。所有结论均有 `file:line` 源码佐证，未臆测源码中不存在的内容。
>
> 代码路径前缀约定：`op_host` = `op_host/`，`kernel` = `op_kernel/`，`tiling` = `op_host/arch35/in_training_update_grad_tiling_arch35.*`。

---

## 1. 概述

### 1.1 功能

`INTrainingUpdateGrad` 是 **InstanceNorm 训练反向传播的第一阶段**（"对空间维归约、保留 per-(N, C) 的部分和"）算子。它接收反向传回的梯度 `dy` 与正向输入 `x`，结合每组 instance 的 `mean` / `variance` 统计量，先对 `x` 做归一化得到 `x_norm`，再沿空间维（D、H、W）分别归约 `dy * x_norm` 与 `dy`，输出 `res_gamma` 与 `res_beta` 两个 per-(N, C1, C0) 的部分和。

**关键定位**：该算子**不对 N 归约**。对 N 的最终归约由下游独立算子 `INTrainingUpdateGradGammaBeta` 完成（`README.md:16`、`op_graph/in_training_update_grad_proto.h:23-25`）。

### 1.2 应用场景

InstanceNorm 训练反传链中的第一阶段计算。两个输出 `res_gamma` / `res_beta` 是 `gamma` / `beta` 的梯度部分和，后续由下游算子跨 N 归约得到最终 `dgamma` / `dbeta`。

### 1.3 调用方式与支持平台

- **仅支持图（GE）模式调用**，无 aclnn / e2e / tf / onnx 通路（`tests/assets/golden.py:172-175`、`README.md:91`（调用说明仅 GE 图模式））。
- arch35（`op_host/CMakeLists.txt:12-13`：`SUPPORT_COMPUTE_UNIT "ascend950" "ascend350"`、`SUPPORT_TILING_DIR "arch35" "arch35"`）；op_kernel 亦为 `ascend950 ascend350`（`op_kernel/CMakeLists.txt:12`）。两 SoC 同为 dav_3510 架构，共享 arch35 内核与 tiling。
- README 中产品支持表列出的 A2/A3 等为通用模板文案；实际本仓代码（def / tiling / kernel）为 arch35 双 SoC（ascend950 / ascend350）实现，`in_training_update_grad_def.cpp:62-63` 各自 `AddConfig("ascend950"/"ascend350", aicoreConfig)`。

---

## 2. 数学定义与公式

以 `(n, c)` 为 instance 单位，`ε = 1e-6`（编译期常量，非属性，`op_graph/in_training_update_grad_proto.h:40`；`tiling:64` `DEFAULT_EPSILON`）：

$$
x\_norm = (x - mean) \cdot \frac{1}{\sqrt{variance + \varepsilon}} = (x - mean) \cdot rstd
$$

$$
res\_gamma = \sum_{spatial (D,H,W)} dy \cdot x\_norm \quad(\text{keepdims})
$$

$$
res\_beta = \sum_{spatial (D,H,W)} dy \quad(\text{keepdims})
$$

- `mean` / `variance` 沿 D、H、W 广播到与 `dy` 同形（`README.md:95` 形状语义；`kernel` `AccumulateGroupC0` 按列广播，见 §5.5）。
- 空归约（R = D·H·W = 0）时，两个输出都为 **0.0**（空集求和语义，`kernel/in_training_update_grad_reduce_empty.h:13-14`、`tests/assets/golden.py:36`）。这与 `instance_norm` 的 ReduceEmpty（写 NaN）不同。
- 精度注意：variance 上直接加 `ε` 后求 `1/sqrt(variance+ε)`，种子按 **sqrt-first** 次序（先 `Sqrt` 后 `Div`，`kernel/in_training_update_grad_common.h:153-154`）——先做 `1/var` 会在 var 接近 FLT_MAX 时落入 fp32 次正规被清零、var 极小时上溢。守卫以 `RSTD_POS_INF`（FLT_MAX 字面量）为哨兵：`var==0 → rstd=FLT_MAX`（inf 语义）、`var==哨兵值 → rstd=0`（`common.h:167-170`）；实际 `+inf` 输入经 sqrt-first 数学路径自然得 0。

---

## 3. 输入输出与数据布局

### 3.1 参数表（`op_host/in_training_update_grad_def.cpp:26-55`）

| 名称 | 方向 | 数据类型 | 格式 | 说明 |
|---|---|---|---|---|
| `dy` | 输入 | FLOAT16 / FLOAT32 | NDC1HWC0 | 反向梯度，含完整空间维 |
| `x` | 输入 | FLOAT16 / FLOAT32（同 `dy`） | NDC1HWC0 | 正向输入 |
| `variance` | 输入 | FLOAT32（恒） | NDC1HWC0 | per-instance 方差，空间维 1 |
| `mean` | 输入 | FLOAT32（恒） | NDC1HWC0 | per-instance 均值，空间维 1 |
| `res_gamma` | 输出 | FLOAT32（恒） | NDC1HWC0 | `sum(dy·x_norm)`，空间维 1 |
| `res_beta` | 输出 | FLOAT32（恒） | NDC1HWC0 | `sum(dy)`，空间维 1 |

混合精度要点（`def.cpp:19-21`）：`dy`/`x` 为 fp16 或 fp32 之一，而 `variance`/`mean` 与两个输出**恒为 fp32**。

### 3.2 布局（NDC1HWC0，6 维）

- `dy` / `x` 全维度存储形状：`(N, D, C1, H, W, C0)`（`tiling:29-34`）。
- 统计量 / 输出期望形状：`(N, 1, C1, 1, 1, C0)`，即 D、H、W 三个归约轴折叠为 1（`tiling:192-199`）。
- **存储布局推导的关键量**（`tiling:244-252`）：
  - `numHW = H * W`
  - `reduceR = D * H * W`（空间归约元素总数，即**行数**）
  - `groupNum = N * C1`（instance 数，即多核并行任务数）
  - `blockLenElem = H * W * C0`（单个 D-slice 的连续元素数）
- NDC1HWC0 下，内存中按 `(n, d, c1, hw, c0)` 排列；同一 `(n,c1)` 组内，D-slice `d` 的基址偏移为 `n*D*C1*HW*C0 + d*C1*HW*C0 + c1*HW*C0`；`(n,c1)` 组的 `spatialBase = (n*D*C1 + c1) * blockLenElem`（`kernel/full_load.h:85`、`kernel/stream.h:93`）。

### 3.3 约束 / 校验

Host 侧（tiling 门 + infershape 门）严格校验：

- `dy` 必须 6 维且 `N, C1, C0 > 0`；空间维 `D, H, W >= 0`（`tiling:163-170`）。
- `x` shape == `dy` shape（`tiling:185`；infershape `op_host/in_training_update_grad_infershape.cpp:132`）。
- `variance` / `mean` / `res_gamma` / `res_beta` 必须 == `(N,1,C1,1,1,C0)`（`tiling:221`）。
- 格式须为 NDC1HWC0（取 storage format 的 primary 再比较，`tiling:142`）；dtype 门（`tiling:92-135`）。
- **内核包络门**（`tiling:231-252`）：
  - `C0 <= MAX_C0_LANES(64)`：arch35 单 fp32 向量寄存器 64 lane，C0 超过会静默截断 lane 或抛设备 aivec 错误，故入口拒绝（`tiling:54,231-236`）。
  - 各维度乘积须 `<= UINT32_LIMIT`：TilingData / DataCopyExtParams 字段是 uint32，超限会在窄化 cast 时回绕（`tiling:57,237-252`）。
- 空归约（任一个 `D/H/W == 0`）不拒尽，走 ReduceEmpty 写 0（§5.3）。
- C0 无 `==16` 强校验（`tiling:26-28` 注释说明 C0 非 16 时按实际 C0 布局计算仍正确）。

---

## 4. 算法设计

### 4.1 数学恒等 / 计算安排

算法把空间归约重写为**按行（row）的纵向累积**（C0 为保持轴，垂直归约）：

```
x_norm[r, c0] = (x[r,c0] - mean[c0]) * rstd[c0]
accGamma[c0] += x_norm[r,c0] * dy[r,c0]     // 逐行累加
accBeta[c0]  += dy[r,c0]                     // 逐行累加
```

其中 `r` 遍历空间行 `r ∈ [0, reduceR)`，`c0 ∈ [0, C0)`。这一安排**不做横向 ReduceSum**：C0 每个 lane 独立累积，天然保留 per-C0 结果，归约发生在"逐行 register 加"这一维度（`kernel/in_training_update_grad_common.h:247-253` 详细注释）。

### 4.2 数学等价性

- `(x - mean) * rstd` 与 `(x-mean)/sqrt(var+eps)` 在浮点语义上等价（rstd 用 `rsqrt` + Newton-Raphson 迭代逼近，见 §6.3）。
- `mean`/`var` 按行广播与按列广播数学等价。
- 归约顺序不同（纵向 vs 横向）可能导致浮点结果的微小差异，但在精度判据（cross_check）内可接受；Kahan 补偿把误差控制在 `~eps` 量级（§4.4）。

### 4.3 精度提升链（fp16 → fp32）

- **所有中间量都在 fp32 完成**。fp16 输入经 `DIST_UNPACK_B16` + `Cast` 提升为 fp32（`LoadTensorT`，kernel/common.h:102）；只有最外层 `dy`/`x` 以 T_DY 原生类型从 GM 读入。
- 输出恒为 fp32，无窄回（`README.md:77-85`；`tests/assets/golden.py:84-99`）。
- `_work_dtype`（golden）语义：f16 → f32 加宽，f32 不再加宽；仅当任一输入已是 f64（三方 Promote）时全部上抬 f64（`golden.py:54-64`）。这与内核"fp16 抬 fp32、fp32 不抬"保持一致。

### 4.4 Kahan 补偿求和（核心精度决策）

空间归约 `R` 可至数万（如 D=66000 用例），且 `dy·x_norm`、`dy` 正负项会相互对消（`Sum|terms|/|result| ~ 1e4-1e5`）。朴素 fp32 累积误差 `~eps*N`，比 pairwise 竞争实现差约 5 倍；Kahan 把误差控制在 `~eps` 与 N 无关（`kernel/common.h:211-224` 注释）。

实现（`kernel/common.h:255-280`）：

```
y = term - c;  t = sum + y;  d = t - sum;  c = d - y;  sum = t
```

**重要**：补偿量 `cGamma`/`cBeta` 与累积量 `accGamma`/`accBeta` **同样在 chunk 间持久化**（Stream 路径切多 chunk，若每 chunk 重置补偿会把大归约退化回朴素误差；实测 bigD=66000 时差 50~96 倍）。仅当 `initAcc == false`（Stream 复用）时从 UB 重载，见 §5.5。

**非有限守卫**：对 inf/nan 输入，运行和饱和为 ±inf 时，Kahan 补偿 `(t-sum)-y` 变为 nan 或 ±inf；±inf 补偿会经 `y = term-(±inf) = ∓inf`、`t = sum+y = nan` 污染下一行（仅拦 nan 的旧守卫拦不住 ±inf）。故每行后以 `(c-c)==0` 判有限（inf-inf 与 nan-nan 均为 nan），非有限（nan 或 ±inf）→ 0，保持 sum 为 ±inf——与 golden 的 fp32 舍入（真值超界 → ±inf）对齐（`kernel/common.h:266-268,275-277`）。

---

## 5. Tiling 设计

Tiling 采用 **`TilingRegistry` 模板注册表**多模板分流机制：三个模板类分别注册不同 priority（`tiling:508-510`）：

| 模板 | priority | TilingKey | 分流条件 |
|---|---|---|---|
| `InTrainingUpdateGradReduceEmptyTiling` | 5000 | 50000 | `reduceR == 0` |
| `InTrainingUpdateGradFullLoadTiling` | 9000 | 100000 | `reduceR > 0` 且容量满足 |
| `InTrainingUpdateGradStreamTiling` | 15000 | 200000 | `reduceR > 0`（补齐兜底） |

`DoTilingImpl` 依 priority 顺序尝试各模板的 `IsCapable`，命中即用该模板填充 TilingData（`tiling:466-471`，注册见 520-522）。

### 5.1 平台信息

- `GetTilingPrepare` 把平台常量写入 `CompileInfo`（`tiling:489-518`）：`coreNum = GetCoreNumAiv()`、`ubSize = GetCoreMemSize(UB)`、`ubBlockSize = GetUbBlockSize()`（32B）、`vectorLength = GetVRegSize()`（arch35 = 256B）。
- `GetPlatformInfo`（`tiling:73-94`）：`vlfp32 = vectorLength/4 = 64`（每 fp32 向量寄存器的 lane 数）、`blockDim = AIV 核数`、`ubSize`。
- **归一化参数**（§3.2 的 `numN/numD/numC1/numH/numW/numC0/reduceR/numHW/groupNum/blockLenElem`）。

### 5.2 三种 TilingKey 的分类策略

Host 侧按运行时几何条件把执行分流到三种 Tiling 实现，kernel 侧以 `TILING_KEY` 分发（`kernel.cpp:30-51`，取值定义为共享宏 `tiling_data.h:26-28`，入口以 `TILING_KEY_IS(IN_UG_TILING_KEY_*)` 消费——预编译阶段只接受宏/数字字面量）。三个实现均为**纯 AIV 向量路径**（`kernel.cpp:34` `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`），且共享 `common.h` 的 RegBase 计算辅助（`AccumulateGroupC0`、`ComputeRstd`、`CopyInRowsPadded`、`RowStrideElems` 等，见 §6.3）。

**三者差异的本质是「一次把多少数据放上 UB」**：空间维可整组放得下 UB 的走一次性整块归约（FullLoad），放不下的大形状切成行 chunk 流式处理（Stream），而无空间可归约的空形状直接置零（ReduceEmpty）。Host 分流顺序按模板注册优先级（`tiling:520-522`，priority 5000 / 9000 / 15000）依次尝试 `IsCapable`（`tiling:474` `DoTilingImpl`）：先 ReduceEmpty（空）→ 再 FullLoad（容量）→ 最后 Stream（兜底）。

| 维度 | **ReduceEmpty** | **FullLoad** | **Stream** |
|---|---|---|---|
| TilingKey | `50000` | `100000` | `200000` |
| 触发条件 | `reduceR_ == 0`（D/H/W 任一为 0，空空间维，`tiling:269`） | `reduceR_ > 0` 且整组 `(R×C0)` 放得下 UB（`IsCapable`，`tiling:348-374`）；并须通过共享门（C0≤64、uint32 边界，§3.3）及 `numD≤65535`、聚合 `srcStride≤uint32` 等 | `reduceR_ > 0`（补兜底，大 R·C0 / 大 D 放不下，`tiling:418`） |
| 一句话定位 | 空归约置零 | 小形状整块一次算 | 大形状分块流式 |
| 思路 | 无归约，直接把 `res_gamma`/`res_beta` 写 0.0 | 整组一次搬入 + 一次 `AccumulateGroupC0` 寄存器归约 | 把 R×C0 切成行 chunk（`streamTileRows`），双缓冲流式处理多 chunk |
| 数据搬入 | 不搬 dy/x/var/mean，仅驻留一个 0 常量块复用 | 聚合 `DataCopyPad`（对齐行）或逐 D-slice `CopyInRowsPadded`（填充行），整块一次 | 每 chunk（`min(streamTileRows, 余量)` 行）双缓冲搬入，chunk 不跨 D-slice |
| 计算方式 | `Duplicate(0)` 置零 + 循环 `CopyOut`（每 `N*C1*C0` 元素，`reduce_empty.h:57-84`） | `AccumulateGroupC0(initAcc=true)` 一次寄存器纵向归约 + `CopyOut`（`full_load.h:149-178`） | `AccumulateGroupC0(initAcc=false)` 逐 chunk 从 UB reload 累加器继续累积（`common.h:253-258`） |
| Kahan 处理 | 无（无归约） | 一次性归约，补偿无需跨 chunk 持久化（`initAcc=true` 就地初始化） | `cGamma`/`cBeta` 跨 chunk 持久化（`initAcc=false` 时 reload），保证大归约精度（`common.h:215-219`） |
| UB 缓冲 | 最小：单个 `outQueue`（`perLoopElements*4` 字节，`reduce_empty.h:54`） | 整组 `(R×C0)` + 寄存器 pad + Kahan 缓冲，须整体放得下（`tiling:365-373`） | 扣减 overhead 后按 `avail` 反推 `streamTileRows`，dy/x 双缓冲（`tiling:433-447`） |

#### ReduceEmpty（`tiling:271`）

`IsCapable() { return reduceR_ == 0; }`，即存在 D/H/W 为 0。此时只写 0 到两个输出（`N*C1*C0` 元素各一份）。

#### FullLoad（`tiling:348-374`）

```
若 reduceR <= 0 → false
若 numD > MAX_BLOCK_COUNT(65535) → false   // 聚合拷贝 blockCount 是 uint16
若 (numC1-1)*blockLenElem*elemSize > UINT32_LIMIT → false  // 聚合 srcStride 是 uint32 字节间隙
need = 2*(spatialBytes + regPad)*2                    // dy + x（双缓冲, register 填充）
     + 2*(numC0*4 + regPad)                           // variance + mean
     + 2*(numC0*4)*2                                  // res_gamma + res_beta（masked 写）
     + (numC0*4 + regPad)                             // rstd（全寄存器重载, 填充）
     + 2*(numC0*4 + regPad)                           // Kahan cGamma + cBeta（重载, 填充）
spatialBytes = reduceR * CeilAlign32(numC0*elemSize)   // 填充后行步长
need <= ubSize → true
```

要点：
- 容量按**填充后行距** `CeilAlign32(numC0*elemSize)` 核算（非原始 C0 足迹），因为 kernel 以 32B 对齐填充行距布局 UB 行（`tiling:50`）。若按紧凑足迹误判 FullLoad，kernel 逐行寄存器加载会因行地址未 32B 对齐在设备上崩（UT `tilingkey_stream_when_padded_rows_exceed_ub` 注释，`tests/ut/op_host/arch35/test_in_training_update_grad_tiling.cpp:214-220`）。
- `regPad = vectorLength = 256B`：每个需全寄存器（256B）重载的缓冲追加一个 VReg 宽度填充，避免读越界。
- 容量公式计入 **Kahan 缓冲**（`tiling:367-372`）。修复前漏计 cGamma/cBeta 及 rstd/补偿的寄存器填充，边界输入会超 UB 至多 128B+（UT 注释 `tilingkey_stream_when_kahan_buffers_exceed_ub`，`test_in_training_update_grad_tiling.cpp:250-257`）。
- `MAX_BLOCK_COUNT = 65535`：FullLoad 聚合拷贝用单个 DataCopyExtParams，`blockCount` 是 uint16（`tiling:46`）。
- 归一化 FullLoad 边界（对 C0=16、已知平台）：`tiling` 容量公式推导，fp32 `R <= ~980`、fp16 `R <= ~1960`（精确值随平台 ubSize 而异，见 §9 备注中的 gen 脚本差异说明）。

#### Stream（`tiling:414`）

`IsCapable() { return reduceR > 0; }`——在 ReduceEmpty 与 FullLoad 均不命中时兜底（large R*C0 或 large D）。

```
overhead = 2*(numC0*4 + regPad)                       // variance + mean
         + 2*(numC0*4 + regPad)*2                     // res_gamma + res_beta（重载）
         + (numC0*4 + regPad)                         // rstd（重载）
         + 2*(numC0*4 + regPad)                       // Kahan cGamma + cBeta（重载）
         + 2*regPad*2                                 // dy+x 的寄存器填充预留
avail = ubSize - overhead
perRowBytes = CeilAlign32(numC0*elemSize)
streamTileRows = max(1, avail / (2*perRowBytes*2))    // 双缓冲 dy 与 x
streamTileRows = min(streamTileRows, numHW)           // 不超 H*W
```

### 5.3 TilingData 结构

三种 TilingKey 各对应一个 TilingData 结构（`kernel/in_training_update_grad_tiling_data.h`）：

- **FullLoad**（`tiling_data.h:39-50`）：`numC1 numD numHW numC0 reduceR groupNum usedCoreNum perCoreGroups blockLenElem epsilon`。
- **Stream**（`tiling_data.h:53-65`）：同上 + `streamTileRows`。
- **ReduceEmpty**（`tiling_data.h:69-78`）：`perCoreElements lastCoreElements perCoreLoops perCorePerLoopElements perCoreLastLoopElements lastCoreLoops lastCorePerLoopElements lastCoreLastLoopElements`（按 lo.last 双规格切片，pattern 同 instance_norm）。

### 5.4 多核切分策略

按 **groupNum（instance 数）在核间切分**，非按字节切分：

```
perCoreGroups = ceil(groupNum / blockDim)
blockNum      = ceil(groupNum / perCoreGroups)
```

（`tiling:375,420`）。`usedCoreNum_ = blockNum_` 写入 TilingData；实际使用核数 `blockNum_`（可能小于 AIV 总数）。kernel 侧：

```
startGroup = blockIdx * perCoreGroups_
endGroup   = min(startGroup + perCoreGroups_, groupNum_)
for g in [startGroup, endGroup): 处理一个 (n,c1) 组
```

（`kernel/full_load.h:70-88`、`kernel/stream.h:71-83`）。每核职责 = 若干连续 `(n,c1)` 组，组内全量计算；**组间无跨核依赖**（每个组独立产出输出的 `C0` 个元素），不需核间同步/归约。

ReduceEmpty 的切分按**输出元素数** `N*C1*C0` 切片（`tiling:270-323`）：

```
blockNum = min(ceil(totalBytes / 32KB), aivNum)   // SINGLE_AIV_THRESHOLD_BYTES
perCoreElements = ceil(totalLength / blockNum)
```

并再按 UB 容量切成 loop（`perCorePerLoop`、`perCoreLoops`），每 loop 以 32B 对齐（`alignUnit = ubBlockSize/4 = 8 fp32 元素`，`tiling:278`）。`lastCore*` 字段处理非整除的尾核。

### 5.5 关键参数语义（kernel 侧）

| 参数 | 语义 |
|---|---|
| `numC0` | C0（=16），即每行 lane 数、保持轴（`tiling_data.h:43`） |
| `reduceR` | D·H·W，即空间**行数**（FullLoad 一次装入的行数） |
| `numHW` | H·W，D-slice 内行数（Stream 内切片的上限单位） |
| `blockLenElem` | H·W·C0，一个 D-slice 的连续元素数（D 间聚合步长单位） |
| `streamTileRows` | Stream 每 chunk 的行数（行单位，H·W 度量） |
| `c0Stride` | 填充后行步长（元素），`RowStrideElems(c0, sizeof(T))`，== numC0 当已 32B 对齐（kernel/common.h:66） |

---

## 6. Kernel 实现设计

### 6.1 入口与分发（`kernel/in_training_update_grad.cpp`）

单个 `__global__` 核函数 `in_training_update_grad`：

```
KERNEL_TASK_TYPE_DEFAULT(AIV_ONLY)   // 仅 AIV
REGISTER_TILING_DEFAULT(FullLoadTilingData)  // 默认结构
按 TILING_KEY 分发（取值定义为共享宏 `IN_UG_TILING_KEY_*`，见 `tiling_data.h:26-28`）：
  100000 → InTrainingUpdateGradFullLoad <DTYPE_DY>
  200000 → InTrainingUpdateGradStream    <DTYPE_DY>
  50000  → InTrainingUpdateGradReduceEmpty（无 dtype 模板）
```

- `DTYPE_DY` 是编译期 dtype 宏（`-DDTYPE_DY=half|float`，标准 ascendc dtype 模板二进制机制；`op_kernel/CMakeLists.txt` 走 `add_kernel_sources`，两个二进制由 `binary.json` 的 fp16/fp32 两配置给出）。
- 三个实现类共享 `InTrainingUpdateGradCommon.h` 的 RegBase 辅助函数。

### 6.2 UB Buffer 规划

#### FullLoad（`kernel/full_load.h:51-65`）

```
dyQueue    VECIN  BUFFER_NUM(2)   reduceR*c0Stride*sizeof(T) + 256   // 双缓冲
xQueue     VECIN  BUFFER_NUM(2)   同上
varQueue   VECIN  1               numC0*4 + 256
meanQueue  VECIN  1               numC0*4 + 256
gammaOutQueue VECOUT BUFFER_NUM(2) numC0*4
betaOutQueue  VECOUT BUFFER_NUM(2) numC0*4
rstdBuf    VECCALC TBuf           numC0*4 + 256
cGammaBuf  VECCALC TBuf           numC0*4 + 256
cBetaBuf   VECCALC TBuf           numC0*4 + 256
```

- dy/x 块按"`reduceR` 个填充行 + 1 个向量寄存器"分配，保证 C0 宽的全寄存器加载落在缓冲内（`full_load.h:51-56` 注释）。
- rstd 与 Kahan 补偿缓冲被 `AccumulateGroupC0` 全寄存器重载，各 +256B pad（`full_load.h:61-62`）。

#### Stream（`kernel/stream.h:54-67`）

与 FullLoad 类似，但 dy/x 队列按 **chunk**（`streamTileRows` 填充行 + 256）而非整组分配；`gammaOutQueue`/`betaOutQueue` 也为 BUFFER_NUM(2) 且 +256 pad（因为作为累积器被全寄存器重载，`stream.h:59-62`）。

#### ReduceEmpty（`kernel/reduce_empty.h:54`）

`outQueue` VECOUT 1，`perLoopElements*4` 字节，仅装一个全 0 常量块供循环复用。

### 6.3 计算流程（RegBase 寄存器实现）

#### 共享辅助（`kernel/common.h`）

- **`RowStrideElems(c0, elemSize)`**（common.h:66）：UB 行距（元素）= `CeilAlign32(c0*elemSize)/elemSize`。
- **`CopyInRowsPadded`**（common.h:78）：把 `rows` 个连续的 GM 行（每行 `c0` 元素）拷入 UB 填充行布局。`DataCopyPad` 每 block 目标前进 `CeilAlign(blockLen,32B)` == 填充行距，故 `dstStride=0` 而第 r 行落在 `r*rowStride` 元素处。`blockCount` 是 uint16 → 以 65535 行分块（Max 行循环）。
- **`LoadTensorT`**（common.h:102）：从 UB 偏移加载一个 `T` 寄存器，fp16 走 `DIST_UNPACK_B16` + `Cast`（提升 fp32），fp32 直载。
- **`ComputeRstd`**（common.h:115）：`rstd = rsqrt(var + eps)`。Newton-Raphson 迭代（抄自 instance_norm `CalculateRstd`），种子按 sqrt-first 次序（先 `Sqrt(var)` 后 `Div(1,·)`，common.h:153-154）。守卫以 `RSTD_POS_INF`（FLT_MAX 字面量，common.h:44）为哨兵（common.h:167-170）：`var==FLT_MAX → rstd=RSTD_ZERO(0)`、`var==RSTD_ZERO(0) → rstd=RSTD_POS_INF(FLT_MAX，inf 语义)`；实际 `+inf` 输入经 sqrt-first 数学路径 `1/sqrt(+inf)=0` 自然得 0，`var` 为负时 `sqrt` 产生 NaN。按 `ceil(count/VL_FP32)` 分 loop，逐 VL 处理，`UpdateMask` 处理尾数。
- **`ZeroC0`**（common.h:177）：把 C0 宽的 fp32 累积器清零。
- **`AccumulateGroupC0`**（common.h:197）：核心，见 §5.5/§4.4。外层 `__VEC_SCOPE__` 内用 RegTensor；`initAcc` 语义：true = 就地 `Duplicate(0)` 初始化累加器与补偿；false = 从 UB 重载（Stream chunk 复用）。逐 r 行：`LoadTensorT` 载 dy/x → `Sub(x, mean)` → `Mul(xNorm, rstd)` → Kahan 累积 gamma（`Mul(term=xNorm*dy)` 后 4 步 Kahan）→ Kahan 累积 beta（直接 `dy`）→ 每步带 nan 守卫 → 末尾写回 UB。

#### FullLoad 每组流程（`kernel/full_load.h`）

`Process` → 每 `(n,c1)` 组：`CopyIn`（搬 dy/x 整块 + variance/mean）→ `Compute`（`ComputeRstd` + `AccumulateGroupC0(initAcc=true)`）→ `CopyOut`（把 gammaOut/betaOut 各 C0 个 fp32 写回 GM `scalarOffset`）。

**CopyIn 的两种路径**（`full_load.h:98-124`）：
- `c0Stride == numC0`（行已 32B 对齐）：**单个 strided 聚合** DataCopyPad，把本组 D 个 slice 拼成一个连续 (R,C0) 块。每 slice 连续 `blockLenElem`，相邻 slice 相隔 `numC1*blockLenElem`（dst 侧），故 `srcStride = (numC1-1)*blockLenElem*sizeof(T)`、`blockCount = numD`（受 65535 限制）。
- 否则（填充行）：按 D-slice 逐 slice 调 `CopyInRowsPadded`，每 slice `numHW` 行。

#### Stream 每组流程（`kernel/stream.h`）

`ProcessGroup(g)`：
1. 载 variance/mean（驻留整组）。
2. `ComputeRstd` 得 rstd。
3. **累积器初始化**：`ZeroC0` gammaOut/betaOut/cGamma/cBeta（累积器直接放在输出 UB tensor 中，`stream.h:121-133`）。
4. 双重循环：`for d in [0,numD)` `for c in [0,loops)`（`loops = CeilDiv(numHW, streamTileRows)`）：
   - 每 chunk 调 `AccumulateChunk`：搬 `rows = min(streamTileRows, 余量)` 行（对齐路径同 §6.3 CopyIn 判断），`AccumulateGroupC0(initAcc=false)`（重载累加器继续累积）。
5. `EnQue` 输出 → `CopyOut`（写回 GM）。

Stream 的 chunk 永不跨越 D-slice（chunk 在 H·W 内），保证 GM 源连续、可用单条聚合或行块搬移（`stream.h:173-178`）。

#### ReduceEmpty 流程（`kernel/reduce_empty.h`）

- `Init` 由 TilingData 取本核的 `perCore*` / `lastCore*` 规格，`SetGlobalBuffer` 从偏移 `perCoreElements*blockIdx` 起（注意：所有非尾核按 `perCoreElements_` 定偏移，与 tiling 的 `perCoreElements` 一致）。
- `Process`：`Duplicate(0)` 一个零块 → 循环 `CopyOut`（每 loop 以 `perLoopElements` 为步长把 0 写回 res_gamma/res_beta 对应片段）。

### 6.4 数据搬移与对齐处理总结

- **32B 行距填充**（`RowStrideElems` / `CopyInRowsPadded`）保证每一个 UB 行首地址 32B 对齐，满足 RegTensor `DataCopy` 的 256B 全寄存器加载要求（未对齐会触发设备 aivec errcode 340，`common.h:36-40`）。
- GM 侧读到 UB 侧：对齐行 → 聚合/连续 DataCopyPad；非对齐行 → 逐行块搬移。
- 输出写回：`scalarOffset = g * numC0`，每个 (n,c1) 组只写 C0 个 fp32，连续块拷贝。
- DataCopyPad 的 `srcStride` 是 uint32 字节间隙 → FullLoad `numD > 65535` 或聚合 stride 超 uint32 时禁止（§5.2）。

### 6.5 Workspace 申请

`GetWorkspaceSize()` 仅返回 `GetLibApiWorkSpaceSize()`（`tiling:259-264`）；三个模板 `PostTiling` 都把 `workspaceSize_` 写入 `workspaceSizes[0]`（`tiling:328,398,462`）。kernel 核函数虽声明 `workspace` 形参，但实际计算**不使用** workspace（仅为框架 API workspace 预留）。没有任何额外算子私有 workspace。

---

## 7. 各实现路径的完整数据流

### 7.1 FullLoad（TilingKey 100000）

```
GM dy/x (n,c1)组 R×C0
   │ CopyIn (聚合 strided 或 逐slice行块)
   ▼
UB dyQueue/xQueue (双缓冲, 填充行距 + 256 pad)
   │ variance/mean → ComputeRstd → rstd
   ▼
AccumulateGroupC0(initAcc=true)  ── RegTensor 逐行, 纵向累加, Kahan+nan守卫
   │
   ▼
gammaOutQueue/betaOutQueue (C0 fp32)
   │ CopyOut (blockLen=numC0*4)
   ▼
GM res_gamma[g*C0] / res_beta[g*C0]
```

（dy/x 双缓冲与 Compute 由 TQue 流水交叠；每核串行处理 `perCoreGroups` 个组。）

### 7.2 Stream（TilingKey 200000）

```
GM variance/mean[g*C0] → UB var/meanQueue → ComputeRstd → rstd   (驻留整组)
ZeroC0 输出/补偿缓存
for d in [0,numD):
  for c in [0,ceil(numHW/streamTileRows)):
    GM dy/x chunk (rows=min(streamTileRows,remain) 行)
       → dy/xQueue (双缓冲) → AccumulateGroupC0(initAcc=false) [累加器驻留在输出UB]
GM res_gamma/res_beta  ← CopyOut (每组 C0 fp32)
```

累积器与 Kahan 补偿跨 chunk 持久化，保证大规约精度。

### 7.3 ReduceEmpty（TilingKey 50000）

```
Duplicate(0) → UB outQueue ·循环· CopyOut → GM res_gamma/res_beta 全写 0
```

不搬 dy/x/variance/mean（R==0，无需计算）。

---

## 8. 代码结构（文件清单与职责）

```
in_training_update_grad/
├── CMakeLists.txt                        # 顶层：遍历子目录（tests 按开关裁剪）
├── README.md                             # 功能/参数/约束/调用说明
├── op_graph/
│   ├── CMakeLists.txt                    # add_graph_plugin_sources()
│   └── in_training_update_grad_proto.h   # REG_OP 定义（6 输入输出、tensor 类型、eps 常量注记）
├── op_host/
│   ├── CMakeLists.txt                    # ascend950+ascend350 / arch35；依赖 norm_common；ACLNN 排除
│   ├── in_training_update_grad_def.cpp   # OpDef 注册（AICore config ascend950 + ascend350）
│   ├── in_training_update_grad_infershape.cpp  # InferShape + InferDataType（Host 图构建门校验）
│   ├── arch35/
│   │   ├── in_training_update_grad_tiling_arch35.h   # 三个 Tiling 模板类声明 + CompileInfo
│   │   ├── in_training_update_grad_tiling_arch35.cpp # 平台/几何/dtype 门 + 三模板 tiling + 注册
│   │   └── in_training_update_grad_tiling_data.h     # (在 op_kernel 侧，被 host tiling include)
│   ├── config/ascend950/in_training_update_grad_binary.json  # fp16 / fp32 两个二进制配置
│   └── config/ascend350/in_training_update_grad_binary.json  # 同内容（同架构）
├── op_kernel/
│   ├── CMakeLists.txt                    # add_kernel_sources ascend950+ascend350；cce-no-dcache-flush
│   ├── in_training_update_grad.cpp       # __global__ 入口，TilingKey 分发，DTYPE_DY 模板化
│   └── arch35/
│       ├── in_training_update_grad_tiling_data.h   # 三种 TilingData 结构（kernel/host 共享）
│       ├── in_training_update_grad_common.h        # RegBase 共享：行距/搬移/rstd/Kahan/纵向累积
│       ├── in_training_update_grad_full_load.h     # FullLoad 实现
│       ├── in_training_update_grad_stream.h        # Stream 实现
│       └── in_training_update_grad_reduce_empty.h  # ReduceEmpty 实现
├── examples/test_geir_in_training_update_grad.cpp  # GE 构图直调样例（唯一调用通路）
└── tests/
    ├── CMakeLists.txt                    # 遍历子目录
    ├── assets/
    │   ├── golden.py                     # TTK spec + golden(f64)/三方(torch,fp32)/容差/nonfinite 注入
    │   └── gen_generalization.py         # 泛化用例生成器（三条 TilingKey 路由 + dtype 边界）
    ├── st/arch35/ttk_kernel_..._st.csv   # 手写 ST 用例（单/多核、fp16/fp32、stream、reduce_empty）
    └── ut/
        ├── op_host/
        │   ├── CMakeLists.txt
        │   ├── test_in_training_update_grad_infershape.cpp  # shape/dtype 门校验
        │   └── arch35/test_in_training_update_grad_tiling.cpp # tiling 分流/边界/拒绝用例
```

---

## 9. 关键设计与已知约束 / 边界

### 9.1 核心设计要点

1. **三种 TilingKey 的寄存器/UB 容量驱动分流**：FullLoad（整组装入）→ Stream（chunk 流式）→ ReduceEmpty（空归约写 0），容量按**填充后行距 + 寄存器 pad + Kahan 缓冲**精确建模（§5.2）。
2. **C0 保持的纵向归约**：不做横向 ReduceSum，C0 每个 lane 独立累积，配合 RegTensor 逐行、全寄存器 256B 加载（§4.1、§6.3）。
3. **Kahan 补偿 + 跨 chunk 持久化 + nan 守卫**：大规约精度的三重保证（§4.4）。
4. **32B 行距填充对齐**（`RowStrideElems` / `CopyInRowsPadded`）统一了 32B 对齐与未对齐行两种 GM→UB 布局（§6.2、§6.4）。
5. **多核按 groupNum 切分**，组间无依赖、无跨核同步（§5.4）。

### 9.2 已知约束 / 边界

- `C0 <= 64`（单 fp32 向量寄存器 lane 上限）；`N/C1/C0 > 0`；各维度乘积 `<= uint32`。
- `numD > 65535` 的 FullLoad 被禁止（聚合拷贝 blockCount 是 uint16）→ 大 D 走 Stream。
- C0 无 `==16` 强校验（布局自洽即可）。
- dy/x 必须同 dtype；variance/mean 与输出恒 fp32。
- 空归约输出 0.0（区别于 instance_norm 的 NaN）。
- 右下界：`ceil(1*H*W)` 至少 1 行时仍可工作；只要 `R>=1` 且容量满足即可。

### 9.3 备注：测试生成器与源码容量公式的对应关系

- `tests/assets/gen_generalization.py` 的 `full_load_fits()` 与源码 `IsCapable` 公式**已同步**（含 rstd/Kahan 寄存器填充项），使用 `UB_SIZE=245760`（与 UT 夹具及运行期 `GetCoreMemSize(UB)` 一致）。其边界值为「fp32 R<=948 / fp16 R<=1897」（C0=16）。该脚本自身标注 "documentation only; predicate is authoritative"。**实际判定 FullLoad/Stream 以 `tiling:348-374` 源码公式为准**（ubSize 取自运行期平台查询，可能因 SoC 变体而异）。

---

## 附：公式/参数速查

| 名称 | 定义 | 出处 |
|---|---|---|
| `rstd` | `rsqrt(var + 1e-6)`，Newton-Raphson，sqrt-first + FLT_MAX 哨兵守卫 | `common.h:43-45,115-175` |
| `x_norm` | `(x - mean) * rstd` | `README.md:20`、`common.h:252-253` |
| `res_gamma` | `Σ_{D,H,W} dy·x_norm`（keepdims） | `README.md:24`、`golden.py:77` |
| `res_beta` | `Σ_{D,H,W} dy`（keepdims） | `README.md:24`、`golden.py:78` |
| `reduceR` | `D·H·W` | `tiling:229` |
| `numHW` | `H·W` | `tiling:228` |
| `groupNum` | `N·C1` | `tiling:230` |
| `blockLenElem` | `H·W·C0` | `tiling:231` |
| `streamTileRows` | Stream chunk 行数 | `tiling:424-430` |
| `c0Stride` | 填充后行步长（元素） | `common.h:66` |
| TilingKey | 50000 / 100000 / 200000 | `tiling_data.h:26-28`（宏，kernel/host 共享） |
