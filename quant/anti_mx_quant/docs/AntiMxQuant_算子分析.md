# AntiMxQuant 算子分析

## 修订记录

| 版本 | 日期 | 修改人 | 修改内容 |
| ----- | ----- | ------- | --------- |
| 1.0 | 2026-11-25 | - | 基于当前 master 分支代码（commit b660b1ed3）创建算子分析文档 |
| 2.0 | 2026-11-25 | - | 深化版本：补齐寄存器级计算链、tiling/UB 公式与数值示例、dstType 映射、失败模式与精度语义细节 |

> 本文所有行号引用均对应当前 master 分支代码。

---

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
| ----- | ---- |
| 算子名称 | AntiMxQuant |
| 算子类别 | Conversion（反量化，DynamicMxQuant 的逆过程） |
| 算子目录 | `quant/anti_mx_quant` |
| 目标芯片 | Ascend 950PR&950DT 系列产品 |
| 目标架构 | arch35（DAV_3510 / DAV_9201，`op_host/anti_mx_quant_def.cpp:74-75`；**未注册 DAV_9202**，与 DynamicMxQuant 的 3510/9201/9202 三架构覆盖不同） |
| 接口形态 | aclnn 两段式接口 `aclnnAntiMxQuant`（单一版本）+ GE 图模式（op_graph）+ **仓库内自带 op_api 实现**（DynamicMxQuant 无 op_api 目录） |
| 执行单元 | AIV 纯向量核（`KERNEL_TYPE_AIV_ONLY`，`op_kernel/anti_mx_quant.cpp:38`） |
| 配套算子 | [DynamicMxQuant](../../dynamic_mx_quant/docs/DynamicMxQuant_算子分析.md)，正逆配对关系详见[配对分析](../../dynamic_mx_quant/docs/DynamicMxQuant_AntiMxQuant_配对分析.md) |

### 1.2 功能定位

AntiMxQuant 是 DynamicMxQuant 的**逆运算**：将量化得到的低精度 Tensor（FLOAT4_E2M1 / FLOAT4_E1M2 / FLOAT8_E4M3FN / FLOAT8_E5M2，由 `aclnnDynamicMxQuant(V2/V3)` 产出）连同块尺度 mxscale 一起，反量化为高精度输出 `y`（FLOAT16 / BFLOAT16 / FLOAT32）。mxscale 支持 FLOAT8_E8M0（OCP MX，block32）与 FLOAT8_E4M3FN（NVFP4，block16，仅与 FLOAT4_E2M1 组合）。

反量化公式（`README.md:20-24`）：

$$X_{dq} = X_q \times 2^{sf - 127}$$

- `sf`：缩放因子字节，由输入 mxscale 提供；
- `bias = 127`：E8M0 指数偏置。E8M0 编码下字节 `b` 即表示数值 `2^(b-127)`，因此**"减 bias"完全由 E8M0→BF16 的硬件 Cast 语义内建完成**（`Cast<bfloat16_t, fp8_e8m0_t>`），kernel 中不存在任何显式指数运算；
- `y.shape = x.shape`；mxscale 只读不写。

**关键精度事实**：反量化乘法在硬件中不引入附加误差——FP4×E8M0 的乘积 ≤3 位有效尾数，在 BF16（8 位尾数）中可精确表示；FP8×E8M0 的乘积 ≤5 位有效尾数，在 FP32 中精确表示。因此 `X_dq` 的全部误差来自**量化侧的一次舍入**，FP32 输出路径可逐比特精确还原 `X_q × 2^(sf-127)`（详见配对分析第 2 节）。

### 1.3 能力边界（与 DynamicMxQuant 产物空间的对应）

AntiMxQuant 当前**只覆盖 DynamicMxQuant 产物空间的一个子集**——"尾轴 + blocksize=32 + E8M0 scale"：

| DynamicMxQuant 能力 | AntiMxQuant 是否支持 | 拒绝方式 |
| ------------------ | -------------------- | -------- |
| 尾轴 + blocksize=32，E8M0 scale | **支持（唯一路径）** | - |
| 非尾轴量化产物 | 不支持 | tiling 强校验 `axis == dimNum-1`，报错"only the tail axis is supported"（`anti_mx_quant_tiling_arch35.cpp:180-184`） |
| blocksize ≠ 32 的产物 | 不支持 | mxscale 形状按 /32 推导全量比对，形状不符报 161002（`:206-218`） |
| NVFP4 产物（E4M3FN scale，scale_alg=3） | 支持（E2M1 + E4M3FN scale，block16） | E4M3FN scale 与其它 x dtype 组合报错 |
| 输入非连续 | FP8 支持（aclnn 自动转连续）；FP4 不支持（打包半字节流无法安全重排，`op_api/aclnn_anti_mx_quant.cpp:193-198`） | 161002 |

接口文档参数表将 axis 写作 [-D, D-1]，但实现仅接受尾轴；文档只在"使用说明"中以"需要和 DynamicMxQuant 的输出保持一致"隐含表达，接入方需显式保证。

---

## 2. 接口定义与规格约束

### 2.1 aclnn 接口

```cpp
aclnnStatus aclnnAntiMxQuantGetWorkspaceSize(
  const aclTensor *x, const aclTensor *mxscale,
  int64_t axis, int64_t dstType,
  const aclTensor *y,
  uint64_t *workspaceSize, aclOpExecutor **executor)
aclnnStatus aclnnAntiMxQuant(void *workspace, uint64_t workspaceSize,
                             aclOpExecutor *executor, aclrtStream stream)
```

### 2.2 参数规格（docs/aclnnAntiMxQuant.md）

| 参数 | 方向 | 数据类型 | 约束 |
| ---- | ---- | -------- | ---- |
| x | 输入 | E2M1 / E1M2 / E4M3FN / E5M2 | ND，rank 1-7；FP4 时尾轴必须偶数（两元素一字节）；FP4 必须连续、FP8 支持非连续；支持空 Tensor |
| mxscale | 输入 | FLOAT8_E8M0 / FLOAT8_E4M3FN | ND，rank 2-8；仅当 x 为空时允许为空；E4M3FN 仅与 FLOAT4_E2M1 组合；shape 见 2.4 |
| axis | 输入 | INT64 | [-D, D-1]，**当前实现仅尾轴** |
| dstType | 输入 | INT64 | {0: FLOAT32, 1: FLOAT16, 27: BFLOAT16}，必须与 y 实际 dtype 一致 |
| y | 输出 | FP16 / BF16 / FP32 | shape 与 x 完全一致 |

**空 Tensor 语义**：x 为空 ⇒ y、mxscale 必须同为空，部分为空报 161002；空 Tensor 时 GetWorkspaceSize 直接短路返回成功（`aclnn_anti_mx_quant.cpp:186-190`）。

### 2.3 dstType 枚举映射（易混淆点）

| 算子 | dst_type 取值 | 指向 | 本质 |
| ---- | ------------- | ---- | ---- |
| DynamicMxQuant | 35 / 36 / 40 / 41 | **量化目标**类型（E5M2/E4M3FN/E2M1/E1M2） | ge::DataType 枚举值 |
| AntiMxQuant | 0 / 1 / 27 | **输出精度**类型（FP32/FP16/BF16） | 同为 ge::DataType 枚举值 |

两者是**同一枚举体系的不同角色**，二次封装时必须建立映射并防呆，不得直通。

### 2.4 mxscale 形状约束

`axis_change = axis if axis >= 0 else axis + rank(x)`，host 全量比对（`anti_mx_quant_tiling_arch35.cpp:206-218`）：

```
blocksize = 32 (E8M0) / 16 (E4M3FN)
mxscale.shape[axis_change] = (ceil(x.shape[axis] / blocksize) + 1) / 2   # 块数向上取半
mxscale.shape[-1]          = 2
rank(mxscale) = rank(x) + 1，其余维度与 x 一致
```

与 DynamicMxQuant 尾轴 + blocksize=32 时的输出形状公式 `ceil(ceil(dim/32)/2)` 完全一致（互为镜像）。E8M0 的偶对齐 pad 字节 0x00 表示 2^-127（非 NaN），与本算子的读取方式兼容。

数值示例：`x.shape = [2, 6]`，axis=-1 → 块数 1 → `mxscale.shape = [2, 1, 2]`，每行 2 字节 `(s_block0, 0x00_pad)`，与量化侧输出逐字节相等。

### 2.5 dtype 二进制组合

`op_host/config/ascend950/anti_mx_quant_binary.json` 注册 **15 个 binary**：12 个 {E2M1, E1M2, E5M2, E4M3FN} × {FP16, BF16, FP32}（mxscale E8M0），加 3 个 NVFP4 组合（E2M1 x + E4M3FN mxscale，FP16/BF16/FP32 输出）。dtype 组合经 `DTYPE_X/DTYPE_Y` 编译期固化（`anti_mx_quant.cpp:14-20` 注释）。

### 2.6 错误码

| 返回码 | 错误码 | 场景 |
| ------ | ------ | ---- |
| ACLNN_ERR_PARAM_NULLPTR | 161001 | 必选输入/输出空指针 |
| ACLNN_ERR_PARAM_INVALID | 161002 | dtype/shape/维度/属性非法、dstType 与 y 不对应、部分输入为空、FP4 非连续 |
| ACLNN_ERR_RUNTIME_ERROR | 361001 | 平台不支持 |

确定性计算：默认确定性实现（E8M0→BF16 Cast、E2B 广播、Mul 均为确定性指令）。

---

## 3. 数学原理与数据布局

### 3.1 计算链

对每个量化块（32 个元素）：

1. 取该块的 E8M0 scale 字节 `sf`；
2. `scale = 2^(sf-127)`（硬件 `Cast<bfloat16_t, fp8_e8m0_t>` 一步完成，特殊值语义：0x00→2^-127、0xFF→NaN）；
3. `X_dq = X_q × scale`：
   - **FP8 路径**：`Cast<float, fp8_*>`（4 layout×2 组覆盖 512 元素）升 FP32 → FP32 域 `Mul`；
   - **FP4 路径**：`DIST_UNPACK4_B8` 硬件解包 + `Cast<bfloat16_t, fp4x2_*>` 升 BF16 → BF16 域 `Mul`；
4. 按输出类型收尾：FP32 直存（FP8 路径）/ `Cast<float, bfloat16_t>` 精确拓宽（FP4 路径）；BF16/FP16 经 `Cast(roundMode=CAST_RINT, SatMode=SAT)`（`anti_mx_quant_common.h:103-126`）。

### 3.2 特殊值与饱和语义

| 场景 | 行为 |
| ---- | ---- |
| scale = 0x00（2^-127，含 pad 字节） | 乘 0 元素得 0；乘非 0 元素得极小值（不 NaN） |
| scale = 0xFF（NaN 块，OCP 规范） | Cast 产生 NaN，`Mul` 使整块 32 元素变 NaN——与量化侧"shared_exp 超界置 NaN"语义闭环 |
| 输出 FP16/BF16 溢出 | `SatMode::SAT` 饱和而非报错（原 FP32 输入量化后反量化到 FP16 可能越界） |
| 输出 FP32 | 合法量化产物范围内不溢出（原始值本身 FP32 可表示） |

### 3.3 FP4 打包与解包契约

两元素共一字节、**偶下标低 nibble、奇下标高 nibble**（与 DynamicMxQuant 的 `StoreAlign DIST_PACK4_B32` 及 golden NVFP4 参考一致）；本算子用 `LoadAlign ... DIST_UNPACK4_B8` 硬件解包（每次 64 字节 → 128 值，4 次覆盖 512 值，`anti_mx_quant_tail_axis.h:649-656` 带有逐字节注释）。

### 3.4 端到端数值示例

沿用 DynamicMxQuant 的量化示例（`docs/aclnnDynamicMxQuant.md:420-425`）：原始 BF16 (0, 8, 64, 512) 经 OCP+E4M3FN 量化得 y = (0, 4, 32, 256)，mxscale 字节 128（=2^1）。反量化（dstType=27→BF16）：

- scale 解码：E8M0 128 → BF16 = 2.0；
- `X_dq = (0×2, 4×2, 32×2, 256×2) = (0, 8, 64, 512)`——**逐比特精确还原原始值**（量化值恰在 BF16 网格上、乘积 ≤5 位尾数在 BF16 精确）。

一般地，round-trip 误差仅来自量化侧一次舍入：`|x' − x| ≤ 0.5 ulp(FP4/FP8) × scale`（rint 模式）。

---

## 4. Host 侧实现分析

### 4.1 算子注册（op_host/anti_mx_quant_def.cpp）

- 12 组 dtype/格式组合（`:24-40`）：x/y 互为镜像集合、mxscale 恒 E8M0；
- 属性仅 2 个：`axis`（默认 -1）、`dst_type`（默认 27=BF16，与 proto `ATTR dst_type, Int, DT_BF16` 一致）；
- AICore 配置（DAV_3510/9201）：`DynamicCompileStaticFlag(true)`、`DynamicRankSupportFlag(true)`、`DynamicShapeSupportFlag(true)`、`PrecisionReduceFlag(true)`，另通过 `ExtendCfgInfo("opFile.value", "anti_mx_quant")` 声明 opFile 关联（`:66-76`）；
- x/mxscale 注册 `AutoContiguous()`。

### 4.2 InferShape / InferDataType（op_host/anti_mx_quant_infershape.cpp）

- rank 校验 [1,7]（`:51-55`）；UnknownRank 置 (-2,)（`:57-61`）；
- `y.shape = x.shape`（`:64`）；
- InferDataType：dst_type ∈ {FP16, BF16, FP32} 且作为 y dtype（`:70-86`）；
- **mxscale 形状校验不在 infershape 完成**（图模式下它是输入），统一延后到 tiling 阶段。

### 4.3 Tiling 流程（op_host/arch35/anti_mx_quant_tiling_arch35.cpp:245-266）

```
Tiling4AntiMxQuant
 ├─ CheckDtype（x/mxscale/y 三白名单，:100-132）
 ├─ GetAttr（axis、dstType 与 y dtype 对应性校验；blockSize 硬编码 32，:65-98）
 ├─ CheckShape（:155-221）
 │    ├─ rank x ∈ [1,7]
 │    ├─ FP4 输入尾轴必须偶数（:171-176）
 │    ├─ axis 必须为尾轴（:180-184，唯一的路径约束）
 │    ├─ y.shape == x.shape（:190-194）
 │    └─ mxscale rank ∈ [2,8] 且按 2.4 公式全量比对（:200-218）
 ├─ GetPlatInfo（AIV 核数 / UB / VRegSize，:223-243，失败走 EZ1008 预定义上报）
 └─ AntiMxQuantTailAxisTiling.DoTiling()（唯一 tiling 路径）
```

### 4.4 尾轴 tiling（anti_mx_quant_tail_axis_tiling_arch35.cpp）

- **二维合并**：`rowNum = ∏x.shape[:-1]`、`colNum = x.shape[-1]`（`:189-195`）；
- **固定切片**：行 SPLIT_M=1、列 SPLIT_N=512（`:28-29`；无 DynamicMxQuant 的 512/256 自适应）；
- **切核搜索 AutoTiling**（`:88-145`）：与 DynamicMxQuant 尾轴 tiling 同构——`FindSplitCombo` 枚举 `usedCoreNum = min(totalCore, rowNum×ceil(colNum/512))` 的因子对（上界 √n+1），对每个 (m,n) 计算"空块不均衡量 delta"（精确扣除整除部分），按 `(delta 升序, 行切分 m 降序)` 取最优；
- **尾块参数**：`rowTailLen = rowNum − rowNormal×(rowTile−1)`、`colTailLen = colNum − colNormal×512×(colTile−1)`（`:213-221`）；
- **maxUbBlockNum 反推**（`CalcBytesPerBlock :147-179` + `:223-226`），UB 记账按 dtype 组合精确到字节：

| 输入 | 输入字节/512 元素 | 输出 | 输出字节/512 元素 | scale | 额外缓冲 | bytesPerBlock |
| ---- | ----------------- | ---- | ----------------- | ----- | -------- | ------------- |
| FP4 | 256 | FP16/BF16 | 1024 | 16 | 16×2（uint16 倒数） | 2×(256+1024+16)+32 = 2608 |
| FP4 | 256 | FP32 | 2048 | 16 | 32 | 2×(256+2048+16)+32 = 4672 |
| FP8 | 512 | FP16/BF16 | 1024 | 16 | 16×4（uint32/FP32 倒数） | 2×(512+1024+16)+64 = 3168 |
| FP8 | 512 | FP32 | 2048 | 16 | 64 | 2×(512+2048+16)+64 = 5184 |

  `maxUbBlockNum = (ubSize / bytesPerBlock) × 16`（一个 512 切片 = 16 个 1×32 块，`NUM_OF_BLOCKSIZE_PER_512=16`）；
- **tilingKey 极简**：模板仅一个参数 axisMode（0=尾轴，1=非尾轴预留），当前恒为 TPL_AXIS_TAIL，`GET_TPL_TILING_KEY(axisMode)` 有效 key 只有 1 个（`:181-187`）；
- **workspace = 0**：尾轴直写、无 Post 中转（`:237`）。

### 4.5 TilingData（op_kernel/arch35/anti_mx_quant_tilingdata.h:21-35）

12 个字段：ubSize、dstType、totalCoreNum/usedCoreNum、rowTileNum/colTileNum、rowNum/colNum、colNormalBlockNum/colTailLen/rowNormalBlockNum/rowTailLen、maxUbBlockNum——全部为尾轴二维切分所需，无 calcMode/roundMode（反量化不感知量化算法与舍入模式）。

---

## 5. Kernel 侧实现分析（arch35）

### 5.1 入口（op_kernel/anti_mx_quant.cpp:35-57）

```cpp
template <uint64_t axisMode>
__global__ __aicore__ void anti_mx_quant(GM_ADDR x, GM_ADDR mxScale, GM_ADDR y,
                                         GM_ADDR workspace, GM_ADDR tiling)
```

- `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` + `REGISTER_TILING_DEFAULT(AntiMxQuantTilingData)`；
- 与 DynamicMxQuant 相同的 `FLOAT_OVERFLOW_MODE_CTRL=60` SPR 保存/恢复守卫（仅 3510/9201，`:44-56`）；
- `axisMode == TPL_AXIS_TAIL` 时实例化 `AntiMxQuantTailAxis<DTYPE_X, DTYPE_Y>`；非尾轴分支预留未实现（与 host 强校验呼应，struct.h 注释"reserved"）；
- 尾轴路径不使用 workspace（`(void)workspace`，`:42`）。

### 5.2 模板总体数据流（op_kernel/arch35/anti_mx_quant_tail_axis.h）

```
Init（:111-162）
  ParseTilingData → GetGmParams → GetUbParams
  → InitBuffer（按 FP8/FP4 两分支精确记账）：
      FP8: xBuf = maxUbBlockNum×32×1B
           scaleBuf = CeilAlign(maxUbBlockNum,32)×1B
           yBuf = maxUbBlockNum×32×sizeof(U)
           scaleComputeBuf = ceil(maxUbBlockNum/256)×256×4B   ← FP32 scale
      FP4: xBuf = maxUbBlockNum×32/2 B（半字节流）
           其余同上，scaleComputeBuf 按 2B（BF16 scale）
  → SetGlobalBuffer：FP4 的 x 指针偏移 /2（字节流寻址）
GetGmParams（:184-193）
  coreIdx → coreRowIdx/coreColIdx
  xGmOffset = rowIdx×rowNormal×colNum + colIdx×colNormal×512
  scaleColNum = ceil(ceil(colNum/32)/2)×2        ← 偶对齐行宽，与量化侧 pad 契约一致
  scaleGmOffset = rowIdx×rowNormal×scaleColNum + colIdx×colNormal×16
GetUbParams（:195-228）
  列块数 = 尾核(colTailLen 对齐) 或 colNormal×16
  ubFactorColLoopNum = ceil(列块数/maxUbBlockNum)（列方向 UB 循环）
  ubFactorColNormalBlockNum 均衡后强制偶对齐（“fits the FP8/scale 16-bit-pair layout”，:218-219）
  行方向按剩余 UB 容量切（ubFactorRowNormalNum = maxUbBlockNum/列块数）
Process（:233-262）：行/列双层循环，normal/tail 四象限展开
  { CopyIn → Compute → CopyOut }
```

### 5.3 搬运细节（CopyIn :267-306 / CopyOut :311-340）

**CopyIn**：

- x 按 uint8 字节流搬运。FP8：blockLen=colNum 字节，右侧 pad 到 32B 对齐；**奇数块场景 `dstStride=scaleIsNotOdd`**——列方向奇数个 32 块时每行额外跳 1 字节，为后续 16bit-pair 处理保留对齐空间。FP4：blockLen=colNum/2 字节（天然偶对齐，无需跳块）；
- scale：**Compact 模式**搬运，`scaleNum = ceil(列块数/2)×2`（偶对齐），srcStride 跳行尾——mxscale 行内 `(s_even, s_odd)` 成对布局与 padding 字节被原样读入。

**CopyOut**：

```cpp
srcStride = scaleIsNotOdd × sizeof(U) + anotherStride
// scaleIsNotOdd=1：FP8 搬入时跳过的 32 元素块，对应输出侧 sizeof(U)×32 字节不搬出
// anotherStride：尾块内补到 32 对齐的膨胀元素（(ceil到32 − 实际)×sizeof(U)/32B块数）不搬出
```

搬入补齐的 0 与搬出精确跳过的 stride 一一配对，**膨胀字节绝不泄漏到输出**（`:316-338` 注释详细解释了 FP8 跳块与 FP4 字节膨胀两种成因）。

### 5.4 ComputeScale——E8M0 解码（:385-470）

FP8 输入（scale 存 FP32）与 FP4 输入（scale 存 BF16）两版本，核心序列相同：

1. `LoadAlign` 256 字节 E8M0；
2. `Interleave(vdScale0, vdScale1, vdScale0, 0)`：与零寄存器交织，把字节流展宽成 16bit 粒度；
3. `Cast<bfloat16_t, fp8_e8m0_t>`（ZERO/ONE 双 layout）×2 → **E8M0 数值语义（2^(sf-127)）在此一步进入 BF16**；
4. FP8 路径继续 `Cast<float, bfloat16_t>`（双 layout）×2 → `Interleave` 恢复 FP32 顺序 → `StoreAlign` 写 scaleBuffer（4 个 FP32 寄存器/循环）；
   FP4 路径直接 `StoreAlign` 写 scaleBuffer（2 个 BF16 寄存器/循环）。

256 字节/循环的吞吐与 VF_LEN_8=256 对齐。

### 5.5 ComputeData——FP8 输入（:475-624）

每次循环处理 512 元素（= 16 块，与 tiling 的 512 切片对齐）：

| 步骤 | 指令 | 说明 |
| ---- | ---- | ---- |
| 1 | `LoadAlign DIST_DINTLV_B8` | 一次加载 512 字节并解交织到两个 u8 寄存器（vfLen8Double=512） |
| 2 | `Interleave` | 恢复相邻对顺序 |
| 3 | `Cast<float, T>` ×8（4 layout × 2 组） | FP8 → FP32，每寄存器 64 lane |
| 4 | `LoadAlign<float, DIST_E2B_B32>(..., elementAfterReduce_=8)` ×2 | **E2B 广播**：一次加载 8 个 FP32 scale，每个复制 32 份（8×8=64 lane），恰好覆盖一个 32 元素块的 scale |
| 5 | `Mul` ×8 | FP32 域乘 scale |
| 6 | 第一级 `Interleave` ×4 | 跨对恢复（0+2、1+3），注释给出完整的寄存器元素序演变（`:519-528`） |
| 7a | FP32 输出 | 第二级 `Interleave` ×4 恢复全序 → `StoreAlign DIST_NORM_B32` ×8 |
| 7b | BF16 输出 | `Cast(ZERO)+Cast(ONE)+Add` ×4 组拼接顺序流——双 layout Cast+Add 替代 Interleave+单 Cast，**消除 WAW 依赖最大化 ILP**（`:555-590` 注释） |
| 7c | FP16 输出 | 与 BF16 同构（`:591-621`） |

### 5.6 ComputeData——FP4 输入（:629-755）

每次循环处理 512 值：

| 步骤 | 指令 | 说明 |
| ---- | ---- | ---- |
| 1 | `LoadAlign DIST_UNPACK4_B8` ×4 | 硬件解包 4bit：每次 64 字节 → 128 值（注释给出逐字节布局，`:649-656`） |
| 2 | `Cast<bfloat16_t, fp4x2_*>` ×4 | FP4 → BF16（各覆盖 128 值：0-127/128-255/256-383/384-511） |
| 3 | `LoadAlign<bfloat16_t, DIST_E2B_B16>` ×2 | E2B 广播 8 个 BF16 scale（各复制 16 份成 128 lane？两路共覆盖 16 块） |
| 4 | `Interleave` ×2 | 把两路广播 scale 组装成 4 组 128-lane（`[0×32 1×32 ...]` 注释，`:669-672`） |
| 5 | `Mul` ×4 | BF16 域乘（乘积 ≤3 位尾数，精确） |
| 6a | FP32 输出 | `Cast<float,bfloat16_t>`（双 layout）+ `Interleave` 精确拓宽 ×4 组（`:680-723`） |
| 6b | BF16 输出 | 直接 `StoreAlign` ×4（`:724-732`） |
| 6c | FP16 输出 | `Cast<half, bfloat16_t>` ×4（`:733-752`） |

### 5.7 Compute 主框架（:345-380）

- `colBlockNum` 先偶对齐（`:348`），`totalScaleNum = rowBlockNum × colBlockNum`——**奇数块会多算一个 dummy 块**（消费偶对齐读入的 pad scale 0x00 与清零 x），但 CopyOut 的 srcStride 保证其输出不被搬出，与量化侧的偶对齐 pad 完成闭环；
- `loopNum2VF = ceil(totalBlockNum/16)`：每循环 16 块 = 512 元素；
- 按 FP8/FP4 分支选择 FP32/BF16 版本的 ComputeScale + ComputeData。

### 5.8 关键工程细节汇总

| 主题 | 说明 | 位置 |
| ---- | ---- | ---- |
| E8M0 解码零开销 | "减 127"内建在 `Cast<bfloat16_t, fp8_e8m0_t>` 硬件语义中 | 5.4 |
| E2B 广播加载 | 单条 load 完成 1→32 复制（B32）/1→16（B16），无手动 BroadCast 指令 | 5.5/5.6 |
| 双 layout Cast+Add 拼 ILP | BF16/FP16 输出用 3 指令替代 Interleave+Cast，消除 WAW | 5.5 步骤 7b |
| scale 行宽契约 | `scaleColNum` 偶对齐复刻量化侧 pad 规则 | 5.2 |
| 膨胀字节防泄漏 | CopyIn 补 0 与 CopyOut srcStride 精确配对 | 5.3 |
| UB 记账按 dtype 精确到字节 | 4 种 bytesPerBlock 组合 | 4.4 |

---

## 6. op_api 层（本算子特有）

与 DynamicMxQuant 不同，本算子仓库内自带完整 aclnn 实现（`op_api/aclnn_anti_mx_quant.cpp`，224 行）：

- `CheckParams` 四级校验（`:154-170`）：空指针 → dstType 枚举 → dtype（x/mxscale/y + dstType 对应性）→ shape；
- 空 Tensor 短路：`x->IsEmpty()` 直接返回成功（`:186-190`）；
- FP4 非连续直接报 161002，其余 dtype 经 `l0op::Contiguous` 自动转连续（`:193-204`）；
- 计算链：`l0op::AntiMxQuant(x, mxscale, axis, dstType)` → 非连续出参经 `l0op::ViewCopy` 回写 y（`:207-212`）；
- 带 `L2_DFX_PHASE_1` 打点。

图模式原型（`op_graph/anti_mx_quant_proto.h:48-53`）：双输入单输出，ATTR 默认 axis=-1、dst_type=DT_BF16，与 OpDef 一致。

---

## 7. 测试与验证资产

| 资产 | 内容 | 说明 |
| ---- | ---- | ---- |
| UT | `tests/ut/op_api/test_aclnn_anti_mx_quant.cpp`（aclnn 入参/空 Tensor/非连续校验）、`tests/ut/op_host/test_anti_mx_quant_infershape.cpp`（shape/dtype 推导）、`tests/ut/op_host/arch35/test_anti_mx_quant_tiling.cpp`（尾轴 tiling 分支与边界）、`tests/ut/op_kernel/test_anti_mx_quant.cpp`（kernel 路径） | 四层 UT 齐备 |
| ST（TTK） | **无**（无 tests/st 目录、无 golden 资产） | 与 DynamicMxQuant（115 条 ST + 逐比特 golden）形成明显差距 |
| 示例 | `examples/arch35/test_aclnn_anti_mx_quant.cpp` | 两段式调用样例 |

精度验证建议（配对分析第 7 节同步给出）：直接复用 DynamicMxQuant 的 `golden.py` 做 round-trip 基线——`dequant(quant(x)) ≈ x` 按块内相对误差断言；对 NaN scale（0xFF）、全 0 块（0x00）、FP16/BF16 饱和边界等特殊值场景目前无逐比特基线，建议随 ST 一并补齐。

---

## 8. 设计亮点与注意事项

**亮点**

1. **极简分派**：单 tiling 路径 + 单 tilingKey 参数（有效 key 仅 1 个）+ workspace=0 + 无 Post，复杂度与验证面远小于量化侧；
2. **硬件语义复用**：E8M0→BF16 Cast 内建 2^(sf-127)、FP4 用 `DIST_UNPACK4_B8` 硬件解包、scale 广播用 E2B 专用 load 距离模式，全程几乎无标量分支与位运算；
3. **ILP 友好的输出拼接**：双 layout Cast + Add 三指令替代 Interleave，注释明确以消除 WAW 依赖为目标；
4. **字节级记账**：UB 预算按 dtype 组合精确到 16B 粒度，搬运补 0 与跳写 stride 一一配对；
5. **与量化侧布局契约闭环**：偶对齐 scale 行宽、dummy 块"算了不写"、膨胀字节跳写，量化侧的每一条 pad 规则都有对应消费逻辑。

**注意事项 / 潜在风险**

1. **能力缺口未显式声明**：接口文档 axis 写作 [-D, D-1] 但实现仅尾轴；DynamicMxQuant 的 blocksize≠32、非尾轴、NVFP4 产物均无法反量化，README 仅以 /32 公式隐含表达，接入方需自行保证产物来源；
2. **dstType 枚举易混淆**：本算子 0/1/27 与 DynamicMxQuant 的 35/36/40/41 同为 ge 枚举但角色不同，二次封装必须映射防呆（2.3）；
3. **def 未注册 DAV_9202**、kernel 宏守卫仅 3510/9201：随 DynamicMxQuant 扩展到 9202 时需同步修改两处；
4. **缺 ST/golden**：无逐比特精度基线，NaN/pad/饱和语义未纳入回归；
5. **FP4 输入不支持非连续**：源于半字节流无法安全重排，torch_npu 接入时须保证 FP4 tensor 连续（FP8 无此限制）；
6. **scale NaN 传播为隐式行为**：0xFF → NaN → 整块 NaN 依赖 Cast/Mul 的 NaN 语义，无显式分支，修改 Cast trait（SatMode/MaskMergeMode）时需回归该场景。

---

## 8.1 E4M3 mxscale（NVFP4）扩展

在原有 E8M0/block32 路径之外新增 `scaleMode=1` 分支（tilingKey 位域新增 1 bit）：

- **Host**：`CheckDtype` 允许 mxscale=FLOAT8_E4M3FN 且要求 x=FLOAT4_E2M1；`GetAttr` 按 mxscale dtype 选择 blockSize=16；mxscale 形状公式与 UB 记账改用 `512/blockSize` 个 scale/切片。E4M3 路径预留 16KB UB 余量，避免 TPipe/vector-scope 记账挤占。
- **Kernel**：模板参数 `<T, U, scaleMode>`，`blockSize/blocksPerSlice` 由 scaleMode 编译期确定；E4M3 解码为 `fp8_e4m3fn_t -> float`（ZERO/ONE/TWO/THREE 四 layout）+ 两级 Interleave + DeInterleave 恢复顺序；FP4 数据按 128 元素 = 8 个 block16 分组，用 4 次 `DIST_E2B_B16` 广播乘 BF16 scale（乘积 ≤6 位有效尾数，BF16 精确）。
- **尾块**：block16 下 FP4 行按 32B 补齐后的 UB 行距不再等于 block 对齐行距，E4M3 路径对最后一个列尾块逐行处理，避免多行共用 UB 时行错位。
- **精度**：E2M1（≤2 位有效位）× E4M3FN（≤4 位有效位）在 BF16 中逐位精确，FP32 输出为精确拓宽；NaN scale 传播与 E8M0 路径一致。

## 9. 关联算子

| 算子 | 关系 |
| ---- | ---- |
| `quant/dynamic_mx_quant` | 正向量化算子，产物契约（y + mxscale 形状/dtype）的来源，正逆配对关系详见 [DynamicMxQuant_AntiMxQuant_配对分析.md](../../dynamic_mx_quant/docs/DynamicMxQuant_AntiMxQuant_配对分析.md) |
| `quant/ascend_anti_quant` / `ascend_anti_quant_v2` | 逐层（per-tensor/per-channel）反量化，非 MX 块尺度 |
| `quant/anti_hi_f4_quant` | HiF4 反量化变体 |
| `experimental/quant/ascend_anti_quant_v2` | 实验目录下的反量化版本 |

aclnn 接口文档：[aclnnAntiMxQuant.md](./aclnnAntiMxQuant.md)（英文版对应 `_en.md`）。
