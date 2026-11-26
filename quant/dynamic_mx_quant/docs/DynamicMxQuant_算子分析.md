# DynamicMxQuant 算子分析

## 修订记录

| 版本 | 日期 | 修改人 | 修改内容 |
| ----- | ----- | ------- | --------- |
| 1.0 | 2026-11-25 | - | 基于当前 master 分支代码（commit b660b1ed3）创建算子分析文档 |
| 2.0 | 2026-11-25 | - | 深化版本：补齐各 kernel 模板的寄存器级数据流、tiling 全量公式、tilingKey 全表、算法位级细节与数值示例 |

> 本文所有行号引用均对应当前 master 分支代码。

---

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
| ----- | ---- |
| 算子名称 | DynamicMxQuant |
| 算子类别 | Conversion（MX 动态量化，类型转换 + 块内归约求 scale） |
| 算子目录 | `quant/dynamic_mx_quant` |
| 目标芯片 | Ascend 950PR&950DT 系列产品 |
| 目标架构 | arch35（DAV_3510 / DAV_9201 / DAV_9202，见 `op_host/dynamic_mx_quant_def.cpp:83-85`） |
| 接口形态 | aclnn 两段式接口（V1 / V2 / V3 三代）+ GE 图模式（op_graph）+ e2e（`torch_npu.npu_dynamic_mx_quant`） |
| 执行单元 | AIV 纯向量核（`KERNEL_TYPE_MIX_AIV_1_0`，`op_kernel/dynamic_mx_quant.cpp:149`） |

### 1.2 功能定位

DynamicMxQuant 实现 OCP MX（Microscaling）规范的**动态块量化**：输入 `x`（FP16/BF16/FP32，ND 格式，1-7 维）沿指定轴 `axis` 按 `blocksize` 个元素分块，为每块计算一个块共享尺度 `mxscale`（FLOAT8_E8M0；NVFP4 场景为 FLOAT8_E4M3FN），块内每个元素除以该 scale 后按 `round_mode` 舍入到目标低精度类型（FLOAT4_E2M1 / FLOAT4_E1M2 / FLOAT8_E4M3FN / FLOAT8_E5M2），同时输出量化结果 `y` 与块尺度 `mxscale`。

该算子是大模型推理量化（MxFP4 / MxFP8 / NVFP4 权重与激活量化）的基础算子，仓库中的衍生算子（`rms_norm_dynamic_mx_quant`、`add_rms_norm_dynamic_mx_quant`、`dynamic_mx_quant_with_dual_axis`、`grouped_dynamic_mx_quant` 系列、`dynamic_block_mx_quant`、`dynamic_dual_level_mx_quant`）均以其量化内核为基础能力扩展；`anti_mx_quant` 为其逆运算（反量化）。

### 1.3 接口版本演进

| 版本 | 接口 | 相对上一版新增 | 主要动机 |
| ---- | ---- | -------------- | -------- |
| V1 | `aclnnDynamicMxQuant` | - | 基础 MX 量化：`axis / roundMode / dstType / blocksize / scaleAlg` |
| V2 | `aclnnDynamicMxQuantV2` | `dstTypeMax`（double） | scale_alg=2 时支持自定义 `Amax(DType)`（0.0 或 6.0-12.0），即"动态 dtype range"算法 |
| V3 | `aclnnDynamicMxQuantV3` | `maxLowBound`（double）；scale_alg=3 | scale_alg=1 的块 Amax 下界钳位；新增 NVFP4（scale_alg=3，block16 + E4M3FN scale） |

图模式原型只有一份 `DynamicMxQuant`（`op_graph/dynamic_mx_quant_proto.h:75`），通过带版本标记的可选属性实现三代共用：`dst_type_max` 标记 `Version(2)`、`max_low_bound` 标记 `Version(3)`（`op_host/dynamic_mx_quant_def.cpp:73-74`）。

---

## 2. 接口定义与规格约束

### 2.1 V3（全集）函数原型

```cpp
aclnnStatus aclnnDynamicMxQuantV3GetWorkspaceSize(
  const aclTensor *x, int64_t axis, char *roundModeOptional,
  int64_t dstType, int64_t blocksize, int64_t scaleAlg,
  double dstTypeMax, double maxLowBound,
  const aclTensor *yOut, const aclTensor *mxscaleOut,
  uint64_t *workspaceSize, aclOpExecutor **executor)
```

V1 删除 `dstTypeMax/maxLowBound`；V2 仅删除 `maxLowBound`。

### 2.2 参数规格

| 参数 | 方向 | 数据类型 | 约束 |
| ---- | ---- | -------- | ---- |
| x | 输入 | FLOAT16 / BFLOAT16 / FLOAT | ND，rank 1-7；FP4 目标时尾轴必须为偶数（两元素一字节）；FP32 输入时 blocksize 必须为 32 且量化轴长度 ≥ 32；支持非连续（OpDef 注册 `AutoContiguous()`） |
| axis | 输入 | INT64 | [-D, D-1]；scale_alg=3 时必须为尾轴 |
| roundModeOptional | 输入 | STRING | y 为 FP8 时仅 `rint`；y 为 FP4 时支持 `rint/round/floor`；空指针默认 `rint` |
| dstType | 输入 | INT64 | {35: FLOAT8_E5M2, 36: FLOAT8_E4M3FN, 40: FLOAT4_E2M1, 41: FLOAT4_E1M2}（ge::DataType 枚举值），必须与 yOut 实际 dtype 一致 |
| blocksize | 输入 | INT64 | (0, 1024] 且为 32 的倍数；scale_alg=2 / FP32 输入时必须为 32；scale_alg=3 时固定 16 |
| scaleAlg | 输入 | INT64 | {0, 1, 2, 3}，与 dstType 的关联约束见 2.3 |
| dstTypeMax | 输入 | DOUBLE | 0.0 或 [6.0, 12.0]；仅 scale_alg=2（E2M1 + blocksize=32）生效，0.0 表示取目标类型最大值 6.0 |
| maxLowBound | 输入 | DOUBLE | ≥ 0（scale_alg=3 时还要求有限值）；仅 scale_alg=1 / 3 生效（代码 `dynamic_mx_quant_tiling_arch35.cpp:306-317`），其余场景必须为 0 |
| yOut | 输出 | FP4/FP8 四种 | shape 与 x 一致 |
| mxscaleOut | 输出 | FLOAT8_E8M0（scale_alg=3 为 FLOAT8_E4M3FN） | 见 2.4 |

**文档与代码的差异点**：V3 接口文档参数表将 `maxLowBound` 描述为"仅支持 scale_alg=1"，但 tiling 代码实际允许 scale_alg=1 **和** 3（NVFP4 同样消费该钳位值，golden `_nvfp4_reference` 也接收 `max_low_bound`）。以代码为准。

### 2.3 scaleAlg 与 dstType 的关联约束矩阵

校验位于 `op_host/arch35/dynamic_mx_quant_tiling_arch35.cpp` 的 `GetAttr()`（173-320 行）：

| dstType \ scaleAlg | 0（OCP） | 1（Ceil） | 2（动态范围） | 3（NVFP4） |
| ------------------ | :------: | :-------: | :-----------: | :--------: |
| FLOAT4_E1M2 (41) | √ | × | × | × |
| FLOAT4_E2M1 (40) | √ | × | √（须 blocksize=32） | √（仅 FP16/BF16、尾轴、ND、dstTypeMax=0） |
| FLOAT8_E4M3FN (36) | √ | √ | × | × |
| FLOAT8_E5M2 (35) | √ | √ | × | × |

NVFP4（scale_alg=3）附加校验：x/mxscale/y 必须为 ND 存储格式（`:217-225`）、axis 必须为尾轴（`:386-388`，infershape 侧 `:89-94`）、blocksize 必须 16、x 为 FP16/BF16、dstTypeMax 必须 0（`:283-286`）。

### 2.4 mxscale 形状与布局

设 `axis_change = axis if axis >= 0 else axis + rank(x)`（infershape 实现：`op_host/dynamic_mx_quant_infershape.cpp:82-105`）：

```
mxscale.shape[axis_change] = ceil( ceil(x.shape[axis] / blocksize) / 2 )   # 块数向上偶对齐后减半
mxscale.shape[-1]          = 2
其余维度与 x 一致；rank(mxscale) = rank(x) + 1
```

布局语义（三级）：

1. **字节语义**：每块 1 个 scale 字节（E8M0：字节值 b 表示 2^(b-127)；E4M3FN 同理 1 字节）；
2. **偶对齐 pad**：块数为奇数时补 1 个 dummy scale 字节 0x00（E8M0 下即 2^-127，非 NaN），使每行 scale 数为偶；
3. **交织（仅非尾轴）**：尾轴场景 scale 顺序成对存放（`[..., n/2, 2]` 直接展开）；**非尾轴**场景两两交织（golden `tests/assets/golden.py:264-295` 的 `_interleave`，即 [s0,s1,s2,s3,...] 重排为按对交织布局），由 kernel 内交织路径或 Post 阶段完成（见 5.8/5.9）。

数值示例：`x.shape = [2, 6]`，axis=-1，blocksize=32 → 块数 = ceil(6/32) = 1 → 偶对齐为 2 → `mxscale.shape = [2, 1, 2]`，每行 2 字节 `(s_block0, 0x00_pad)`。

### 2.5 dtype 二进制组合

`op_host/config/ascend950/dynamic_mx_quant_binary.json` 注册 **14 个 binary**：

- 12 个 legacy 组合：{FP16, BF16, FP32} × {E2M1, E1M2, E4M3FN, E5M2}，mxscale 均为 E8M0；
- 2 个 NVFP4 组合：`DynamicMxQuant_float16_nvfp4` / `DynamicMxQuant_bfloat16_nvfp4`（FP16/BF16 → E2M1，mxscale 为 **E4M3FN**）。

dtype 组合在 binary 编译期通过 `DTYPE_X/DTYPE_Y` 宏固化，**不参与 tilingKey 编码**——host 只需区分算法路径（见 4.7）。

### 2.6 错误码

| 返回码 | 错误码 | 场景 |
| ------ | ------ | ---- |
| ACLNN_ERR_PARAM_NULLPTR | 161001 | 必选输入/输出空指针 |
| ACLNN_ERR_PARAM_INVALID | 161002 | dtype/shape/维度/属性值/属性组合不合法 |
| ACLNN_ERR_RUNTIME_ERROR | 361001 | 平台不支持 |

确定性计算：aclnn 接口默认确定性实现（全量 golden 可逐比特复现）。

---

## 3. 数学原理与位级实现要点

### 3.1 scale_alg = 0：OCP MX 算法（全 dtype）

对每 k=blocksize 个元素 $\{V_i\}$：

$$shared\_exp = floor(log_2(max_i(|V_i|))) - emax,\quad mxscale = 2^{shared\_exp},\quad P_i = cast(V_i / mxscale,\ round\_mode)$$

emax 为目标类型最大正规数指数：E2M1=2，E1M2=0，E4M3FN=8，E5M2=15。

**位级实现要点**（尾轴模板，5.5 节详述）：`floor(log2(max|V|))` 不用对数指令——BF16/F16 路径直接 `And` 掩码 `0x7f80`（BF16_MAX_EXP）提取指数域；FP32 路径掩码 `0x7f800000` 后 `>>16` 打包成 uint16。`2^(shared_exp)` 与其倒数 `2^(-shared_exp)` 均以 **BF16 位模式**直接构造（`Sub 0x7f00` 完成指数取负，`>>7` 得 E8M0 字节），全程无浮点除法/对数。

### 3.2 scale_alg = 1：向上取整算法（仅 FP8）

$$Amax = max_i|d_i|,\quad S_{fp32} = Amax / Amax(DType),\quad E = \begin{cases} E+1, & 正规数\ 且\ M>0\ 且\ E<254 \\ E+1, & 非正规数\ 且\ M>0.5LSB \\ E, & 否则 \end{cases},\quad S_{ue8m0} = 2^E,\quad d^i = DType(d_{fp32}^i \cdot 1/fp32(2^E))$$

V3 新增：`maxLowBound > 0` 时先钳位 `Amax = max(Amax, maxLowBound)`。目的：避免小值块 scale 塌缩到极小指数（常见于校准场景的防下溢策略）。

### 3.3 scale_alg = 2：动态 dtype range（仅 FP4_E2M1，blocksize=32）

- **dstTypeMax ∈ {0.0, 6.0, 7.0}**（取 0 表示类型最大值 6.0）：`shared_exp = ceil/floor(log2(max)) - emax` 的判定由 BF16 尾数高位 bit 直接给出——向 maxexp 加魔数 `0x003f`（dstTypeMax∈{0,6}）或 `0x001f`（=7.0）后若进位到指数域则等价 ceil（kernel `ComputeScaleDynamicDtypeRange`，`dynamic_mx_quant_tail_axis.h:864-931`；魔数由 host `subNumForScale=0x000000c1/0x000000e1` 家族控制）；
- **dstTypeMax ∈ (7.0, 12.0]**：与 3.2 相同的 ceil 框架，但 `Amax(DType)` 替换为传入的 `dstTypeMax`（`invDstTypeMax = 1/dstTypeMax` 由 host 预计算，`:287-292`）。

**精度路由**（`SetCalcMode`，`dynamic_mx_quant_tiling_arch35.cpp:445-479`）：dstTypeMax∈{0,6,7} 时仅 **BF16 输入**可走 MODE_TWO 快速路径（该路径把 max 降到 BF16 精度再选指数，FP16/FP32 源精度更高会引入偏差），FP16/FP32 一律走 MODE_THREE（全精度 ceil）。

### 3.4 scale_alg = 3：NVFP4（仅 FP16/BF16 → E2M1，尾轴，block16）

两级量化（golden `_nvfp4_reference`，`tests/assets/golden.py:580-658` 与 kernel 一致）：

1. `amax = max(|x_block16|)`（NaN 不传播，全 NaN 块 scale 编 127）；`maxLowBound>0` 时 `amax = max(amax, maxLowBound)`，但**全 0 块保持 0 scale**（钳位不得把 0 变非 0）；
2. `scale32 = min(amax × (1/6), 448)`，按**最近邻可表示值**编码为 **FP8_E4M3FN**（127 项全量查表语义）；
3. `inv = 1/fp32(scale)`（FP32 精度，保边界乘法）；
4. `y = nearest_fp4(x × inv)`，支持 rint/round/floor（tie 到偶/远离零/向零取整语义各有实现）；
5. 打包：偶元素低 nibble、奇元素高 nibble；scale 输出布局按偶对齐成对排布，奇数块行插 0、末对空闲成员清零（kernel `ProcessScale/InsertZeroScale`）。

### 3.5 端到端数值示例（OCP + E4M3FN）

取 aclnn 文档示例（`docs/aclnnDynamicMxQuant.md:420-425`）：x = BF16 (0, 8, 64, 512)，blocksize=32（4 个有效值补 0 到 32），dstType=36（E4M3FN），scaleAlg=0：

- max|V| = 512 → floor(log2 512) = 9 → shared_exp = 9 − 8 = 1 → mxscale = 2^1，E8M0 字节 = 1+127 = **128 (0x80)**；
- y = rint(V/2) = (0, 4, 32, 256)，E4M3FN 字节 (0x00, 0x48, 0x60, 0x78)；
- mxscaleOut 形状 [1,1,2]，字节 (128, 0x00)——第二个字节即偶对齐 pad。

---

## 4. Host 侧实现分析

### 4.1 算子注册（op_host/dynamic_mx_quant_def.cpp）

- 输入 x、输出 y/mxscale 各注册 14 组 dtype/格式组合（`def.cpp:32-67`）：12 legacy + 2 NVFP4（mxscale 后两组合为 E4M3FN）；
- 7 个可选属性及默认值：axis=-1、round_mode="rint"、dst_type=40（E2M1）、blocksize=32、scale_alg=0、dst_type_max=0.0（Version 2）、max_low_bound=0.0（Version 3）；
- AICore 配置（DAV_3510/9201/9202，`def.cpp:76-85`）：`DynamicCompileStaticFlag(true)`、`DynamicRankSupportFlag(true)`、`DynamicShapeSupportFlag(true)`、`NeedCheckSupportFlag(false)`、`PrecisionReduceFlag(true)`。

### 4.2 InferShape / InferDataType（op_host/dynamic_mx_quant_infershape.cpp）

- rank 校验 [1, 7]（`:63-67`）；UnknownRank 直接置 (-2,)（`:69-74`）；
- `y.shape = x.shape`；mxscale：axis 维 → `CeilDiv(dim, blocksize)` 再 `CeilDiv(·, 2)`，append dim 2（`:96-105`）——注意量化轴为 -1 时 blocksize 未知维按 -1 传导；
- NVFP4 校验：尾轴 + blocksize=16 + 量化轴偶数（`:89-94`）；
- InferDataType：y 取 dst_type；mxscale 在 NVFP4 时为 E4M3FN，否则 E8M0；NVFP4 强校验"FP16/BF16 输入 + E2M1 输出"（`:113-135`）。

### 4.3 Tiling 总控流程（op_host/arch35/dynamic_mx_quant_tiling_arch35.cpp:709-791）

```
Tiling4DynamicMxQuant
 ├─ CheckDtype（x/y/mxscale dtype 白名单 + NVFP4 的 mxscale=E4M3FN 联动，:322-353）
 ├─ GetAttr（axis/roundMode/dstType/blocksize/scaleAlg/dstTypeMax/maxLowBound 全量校验，:173-320）
 ├─ CheckShape（rank/axis 范围/FP4 尾轴偶数/y==x/mxscale 形状全量比对，:355-422）
 ├─ 平台信息：GetCoreNumAiv / UB size / GetVRegSize / GetLibApiWorkSpaceSize（:724-739）
 ├─ BaseCalc（合轴与基础量，:481-522）
 ├─ ① IsTailAxisQuantTemplate：isTailAxis 且 (isBlockSize32 或 scale_alg==3)
 │     → DynamicMxQuantTailAxisTiling（尾轴专用，4.5）
 ├─ ② IsOptForNotLastQuantAxis：非尾轴 且 groupPerUb>0（小尾轴额外要求 blockSize==32）
 │     → DynamicMxQuantOptimzieTiling（非尾轴高性能，4.6）
 └─ ③ DoTiling（主模板兜底，4.4）
       └─ blockSizeNumInAxis 为奇数时 SetScheduleMode(1)（batch mode 全核同启）
```

分派优先级有意让"尾轴 block32/NVFP4"先于 optimize 判断，避免尾轴 case 被误路由产生 `isTailAxisQuant + SMALL_TAIL_OPTI` 的非法 key 组合（`:751-754` 注释明确说明）。

`BaseCalc`（`:481-522`）产出：

| 量 | 公式 | 说明 |
| -- | ---- | ---- |
| isTailAxis | axis == rank-1 | 决定模板族 |
| preAxisSize / postAxisSize | 前缀积 / 后缀积 | 合轴为 (pre, quant, post) 三维逻辑视图 |
| blockSizeNumInAxis | ceil(dimSize / blockSize) | 量化轴块数 |
| tailBlockSize / isPad | dimSize % blockSize | 尾块大小、是否需 pad |
| nAlignNum | vfLen / inputDtypeSize | 一次 VF 可处理的元素数（fp16/bf16=128，fp32=64，`:520`） |
| blockSize 收缩 | dimSize < blockSize 时 blockSize=dimSize | 小轴适配（`:494-500`） |

### 4.4 主模板 tiling（DoTiling，`:588-644`）

主模板服务两类场景：**尾轴 + blocksize≠32**（key 4096/8192）与**非尾轴普通/多行模板**（key 4098/4099）。

- **UB 容量估算**：`bytesPerElem = fp32 ? 6 : 2`（fp32 输入需额外 2B/元素的 bf16 中转 buffer）；`maxUbAvailable = (ubSize − 2KB) / 2(double-buffer) / bytesPerElem / 3(队列数) / blockSize`（`:609-614`）；
- **SpliteUB**（`:557-586`）：postAxisSize > 可用容量 → `ubDim=2`，沿 post 轴切（ubFactor 偶对齐），`uo = ceil(postAxis/ubFactor)`；否则 `ubDim=0`，一次性容纳整个 post 轴、沿 pre 轴切；
- **核间均衡**：`spliteCoreData = ubDim==2 ? uo × preAxis(block 数) : uo`；若 `spliteCoreData ≤ totalCore/2` 且非最小 UB 因子，则收缩 UB 因子重切一次以提高并行度（`IsMinUbFactor/multiples`，`:540-555/:617-635`）；随后 `coreData = ceil(spliteCoreData/totalCore)`，得到 `usedCoreNum / blockFactor(头核循环数) / tailBlockFactor(尾核循环数)`（`:636-639`）；
- **calcMode 决策**（`SetCalcMode`，`:445-479`）：alg0→0，alg1→1，alg2→(dstTypeMax∈{0,6,7} 且 BF16 输入 ? 2 : 3)；MODE_TWO 时下发魔数 `subNumForScale=0x000000c1`（dstTypeMax∈{0,6}）或 `0x000000e1`（=7）及 FP16 变体 `0x00c00001/0x00e00001`；
- **workspace**：`workspace[0] = libApiWorkSpace + CeilAlign(mxScaleSize, 512)`（`:785-787`），供 ODD_SCALE 场景 Post 中转（5.9）；
- **batch mode**：`blockSizeNumInAxis` 奇数时 `SetScheduleMode(1)`（`:779-781`），所有核同启以配合 Post 的单核接力语义。

### 4.5 尾轴 tiling（dynamic_mx_quant_tail_axis_tiling_arch35.cpp）

适用：尾轴 且（blockSize=32 或 NVFP4 block16）。产出 `DynamicMxQuantTailAxisTilingData`（13 个核心字段）。

- **二维合并**：`rowNum = ∏x.shape[:-1]`，`colNum = x.shape[-1]`（`:173-179`）；
- **列切片自适应**：基准 512；当 `rowNum × ceil(colNum/512) ≤ totalCore × 0.75`（负载不足 75% 核）时降为 256 细粒度切片提升并行度（`:190-196`，`LOAD_BALANCE_THRESHOLD=0.75`）；
- **切核搜索 AutoTiling**（`:89-161`）：
  1. `usedCoreNum = min(totalCore, rowNum × ceil(colNum/slice))`；
  2. `FindSplitCombo`：枚举 usedCoreNum 的全部因子对（上界 √n+1）；
  3. 对每个 (m=行切分, n=列切分) 计算"空块不均衡量 delta"——精确扣除整除部分、只计尾核空跑块数；
  4. **NVFP4 delta 重估**（`:127-142`）：block16 下 512 列切片与短尾工作量不等价，按"该切分下实际最大块数"（非对齐行按 4-block 粒度向上取整）重算 delta；
  5. 按 `(delta 升序, 行切分 m 降序)` 排序取最优——优先负载均衡、其次尽量大切行（行方向切分对搬运友好）；
- **maxUbBlockNum 反推**（`:212-236`）：按 UB 预算公式
  `maxUbBlockNum × 256 × (输入双缓冲字节 + 输出双缓冲字节) + maxUbBlockNum/32 块 × 2 × (maxExp 类型 + scale 字节 + 倒数字节) ≤ ubSize − 2KB`，
  其中输入双缓冲 = 2×dtypeSize（fp32 为 8）、输出 = FP4 ? 1（2 元素 1B×双缓冲）: 2（1B/元素×双缓冲）、倒数字节 = NVFP4 ? 4（FP32）: 2（uint16）——**按 dtype 组合精确记账**；
- **tilingKey**：`CalcTilingKeyForTail` 只编码 scaleAlg（33/65/97/161 对应 alg 0/1/2/3，roundMode 运行时从 TilingData 读取、dtype 由 binary 固化，`:163-171`）。

### 4.6 非尾轴 optimize tiling（dynamic_mx_quant_optimize_tiling_arch35.cpp）

进入条件（`IsOptForNotLastQuantAxis`，`dynamic_mx_quant_tiling_arch35.cpp:667-690`）：非尾轴；`GetNotAxisGroupPerUb` 按 UB 记账（输入+输出+scale，postAxis > nAlignNum 时额外加 1/scale 与交织临时 buffer，`:646-665`）得到的 `groupPerUb > 0`；小尾轴（postAxis ≤ nAlignNum）额外要求 blockSize=32。

以 **Group = 量化轴上竖直相邻 2 个 block** 为调度单位（E8M0 scale 天然按对交织，2 块恰是一组）：

- **小尾轴**（postAxis ≤ nAlignNum：fp16/bf16 为 128、fp32 为 64）——`SplitCore :80-113`：
  `totalGroupNum = preAxis × ceil(quantAxis/(blockSize×2)) × ceil(postAxis/nAlignNum)`；`groupPerCore = ceil(totalGroup/totalCore)`；`blockNumPerTask = min(groupPerUb×2, ceilAlign(totalBlock/usedCore, 2))`；`needPadPostAxis = postAxis % nAlignNum != 0`（尾轴补 0 标记）；
- **大尾轴**（`:114-135`）：按行块切 batch——`ubRowLen = vfLen/输入字节`（fp16 2B→128、fp32 4B→64）、`ubRowCount = groupPerUb×2×blockSize`（UB 内量化轴行数）；`nAlignBlockCount/mAlignBlockCount` 按 ubRowLen/ubRowCount 重算；`totalTaskNum = preAxis × 两者之积`；`loopNumPerHeadCore/TailCore` 分别记录头/尾核循环数；
- `quantAxisIsOdd = ceil(quantAxis/blockSize) % 2`：量化轴奇块标记（kernel 据此插 dummy 0 scale）；
- **tilingKey**（`SetTilingKey :175-184`）：optiMode = 小尾轴 idx4 / 大尾轴 idx5，scaleAlg 槽编码 **calcMode**（0/1/2SPEC/2OTHERS），roundMode 槽编码 rint/round/floor → 24 个 key（292-901，见 4.7）。

### 4.7 tilingKey 编码与全量 key 表（op_kernel/arch35/dynamic_mx_quant_struct.h:45-146）

编码为 4 段位域：`key = optiMode_idx + scaleAlg_idx<<5 + roundMode_idx<<8 + isOddScale_idx<<12`（idx 为各参数在 `ASCENDC_TPL_UINT_DECL` 值表中的序号，非宏值）。合法 key 共 **32 个**：

| 组 | 场景 | 生成处 | key | 语义 |
| -- | ---- | ------ | --- | ---- |
| 1（4 个） | 尾轴 + block32 / NVFP4 | `CalcTilingKeyForTail` | **33 / 65 / 97 / 161** | scaleAlg 0/1/2/3；尾轴专用模板，scale 直写，无 Post |
| 2（2 个） | 尾轴 + block≠32 | 主 `CalcTilingKey` | **8192 / 4096** | EVEN（块数偶，scale 直写）/ ODD（奇，写 workspace + Post 回写） |
| 3（24 个） | 非尾轴 optimize | optimize `SetTilingKey` | **292-900（小尾轴）**：alg0×{292,548,804}、alg1×{324,580,836}、alg2SPEC×{356,612,868}、alg2OTH×{388,644,900}（列序 rint/round/floor）；**293-901（大尾轴）**：alg0×{293,549,805}、alg1×{325,581,837}、alg2SPEC×{357,613,869}、alg2OTH×{389,645,901} | SMALL/LARGE_OPTI 高性能模板，核内完成 scale 交织，无 Post |
| 4（2 个） | 非尾轴普通/多行模板 | 主 `CalcTilingKey` | **4099 / 4098** | NOT_TAIL_OPTI（多行处理）/ NOT_TAIL_NORMAL；恒 ODD_SCALE → workspace + Post |

### 4.8 TilingData 结构（op_kernel/arch35/dynamic_mx_quant_tilingdata.h）

| 结构 | 服务模板 | 关键字段 |
| ---- | -------- | -------- |
| `DynamicMxQuantTilingData`（26 字段，:20-47） | 尾轴 block≠32 + 非尾轴主/多行模板 | uo/ubDim/ubFactor/tailUbFactor（UB 切分）、blockFactor/tailBlockFactor（核间均衡）、roundMode/dstType/blockSize/scaleAlg 运行期参数、calcMode/subNumForScale/dstTypeMax/invDstTypeMax/maxLowBound |
| `DynamicMxQuant4OptimizeTilingData`（:49-80） | SMALL/LARGE_OPTI | quantAxisSize/postAxisSize/nAlignSize、m/nAlignBlockCount、mAlignGroupCount/totalGroupNum/groupPerUb、ubRowLen/ubRowCount、quantAxisIsOdd/needPadPostAxis、blockNumPerTask/totalTaskNum/loopNumPerHead/TailCore |
| `DynamicMxQuantTailAxisTilingData`（:82-101） | 尾轴 block32/NVFP4 | rowTileNum/colTileNum（二维切核）、rowNum/colNum、colNormalBlockNum/colTailLen/rowNormalBlockNum/rowTailLen（核间均衡）、maxUbBlockNum |

---

## 5. Kernel 侧实现分析（arch35）

### 5.1 入口与编译期分发（op_kernel/dynamic_mx_quant.cpp:145-172）

```cpp
template <uint64_t optiMode, uint64_t scaleAlg, uint64_t roundMode, uint64_t isOddScale>
__global__ __aicore__ void dynamic_mx_quant(GM_ADDR x, GM_ADDR y, GM_ADDR mxScale,
                                            GM_ADDR workspace, GM_ADDR tiling)
```

- 模板 4 参数由 tilingKey 驱动编译期特化；dtype 由 binary 的 `DTYPE_X/DTYPE_Y` 宏固化；`REGISTER_TILING_DEFAULT(DynamicMxQuant4OptimizeTilingData)` + `GET_TILING_DATA_WITH_STRUCT` 解析；
- 全路径以 `GetCtrlSpr/SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL=60>` 保存/恢复浮点溢出模式（量化位操作期间需确定性下溢/饱和行为，`:151-171`）；
- 分发表：

| optiMode | 处理函数（行号） | 实例化 |
| -------- | ---------------- | ------ |
| TAIL_AXIS_QUANT_OPTI | `RunTailAxisBlock32Path`（:88-107） | alg3→`DynamicMxQuantTailAxisNvfp4`（仅 FP16/BF16→E2M1 实例化）；FP8→`TailAxisFP8`；FP4→`TailAxis` |
| NOT_TAIL_AXIS_QUANT_SMALL_OPTI | `RunNotTailAxisSmallTailOptiPath`（:122-130） | `NotTailAxisOptimizeSmallTail<DTYPE_X, DTYPE_Y, getRoundMode(), scaleAlg>` |
| NOT_TAIL_AXIS_QUANT_LARGE_OPTI | `RunNotTailAxisLargeTailOptiPath`（:132-141） | `NotTailAxisOptimizeLargeTail` |
| TAIL_AXIS_QUANT_NORMAL | `RunMainQuantPath<isTailAxis=true>`（:45-64） | FP8→`NotTailAxisFP8`，FP4→`NotTailAxis`（ISTAIL=true） |
| NOT_TAIL_AXIS_QUANT_OPTI | `RunSmallTailQuantPath`（:66-86） | FP8→`NotTailAxisOptimizeFP8`，FP4→`NotTailAxisOptimize`（E2M1/E4M3FN 启用交织 scale 变体） |
| 其余（NOT_TAIL_NORMAL） | `RunMainQuantPath<false>` | `NotTailAxis`（ISTAIL=false） |

- **isOddScale 机制**：`RunMainQuantPath/RunSmallTailQuantPath` 中 ODD_SCALE 时把 scaleOut 重定向到 workspace（`:49/:71`），主流程结束后追加 `DynamicMxQuantPost`（5.9）回写 mxScale。第 3 组（SMALL/LARGE_OPTI）与第 1 组（尾轴专用）**不经过 Post**。

### 5.2 公共基础设施（op_kernel/arch35/dynamic_mx_quant_common.h）

- 寄存器容量常量：`VF_LEN_8/16/32 = GetVRegSize()/1B|2B|4B`（256/128/64）、`ELEMENT_AFTER_REDUCE_ = VRegSize/32B = 8`（一次 ReduceDataBlock 归约的块数）、`FP4_OUT_ELE_PER_BLK=64 / FP8_OUT_ELE_PER_BLK=32`；
- 位掩码/魔数表（节选，`:63-124`）：

| 常量 | 值 | 用途 |
| ---- | -- | ---- |
| BF16_MAX_EXP / FP32_MX_MAX_EXP | 0x7f80 / 0x7f800000 | 指数域掩码（OCP maxexp 提取） |
| BF16_ABS_MASK / FP32_ABS_MASK | 0x7fff / 0x7fffffff | ceil 算法取绝对值 |
| FP16_INVALID | 0x7c00 | FP16 Inf/NaN 检测（转 BF16 前拦截） |
| BF16_NAN_CUSTOM / FP32_NAN_CUSTOM | 0x7f81 / 0x7f810000 | 倒数 buffer 的 NaN 占位 |
| BF16_SPECIAL_EXP_THRESHOLD | 0x0040 | BF16 位模式 2^-127（全 0 块的倒数下限） |
| FP8_E4M3/E5M2_MAX_FLOAT_BITS | 1/448 / 1/57344 的 FP32 位模式 | ceil 算法倒数（FP8 目标类型最大值倒数） |
| FP8_E4M3/E5M2_INV_MAX | 1/448 / 1/57344 | 非尾轴 FP8 模板使用（`not_tail_axis_fp8.h:486-488`） |
| FP4_E2M1/E1M2_SPECIAL_VALUE + FP4_NEW_MANTISSA | 0x00ff / 0x007f + 0x0008 | FP16 rint 场景预进位（见 5.5） |

- `CalcElement`（`:216-285`）：单寄存器内完成"乘倒数 → FP4 值域适配（按块指数缩放防 Truncate 下溢）→ 舍入 → 负零清洗（FP32_NEG_ZERO_BITS 比较保留 -0）→ Cast + Pack"，是 FP4 量化最内层原子操作。

### 5.3 尾轴 FP4 模板总体数据流（dynamic_mx_quant_tail_axis.h）

```
Init（:172-207）
  ParseTilingData → GetGmParams（rowTile×colTile 核间偏移）
  → GetUbParams（列方向 maxUbBlockNum 均衡切 UB 且偶对齐，行方向按剩余容量切）
  → InitBuffer：inQueue = maxUbBlockNum×blockSize×sizeof(T)
               outQueue = 同长 /2（FP4 半字节流）
               mxScaleQueue = CeilAlign(maxUbBlockNum,128)×1B
               maxExpBuffer = maxUbBlockNum×sizeof(T)×2
               recipScaleBuffer = maxUbBlockNum×2B×2
Process（:285-318）：行/列双层循环，normal/tail 四象限展开
  { CopyIn → Compute → CopyOut }
CopyIn（:320-377）
  DataCopyPad：行数=ubFactorRowNum，blockLen=ubFactorColNum×sizeof(T)
  padRightNum 规则：colNum%32==0→0；%32>16→32-%；否则补 16（保证补到下一个 32B 对齐边界）
  奇 scale 块（ubFactorColBlockNum%2==1）预先 Duplicate 清零 x buffer，杜绝 pad 区参与 max
  FP32 输入：先整块清零 + padRight 对齐 FLOAT_PER_UB_BLOCK(8)，dstStride 精确跳 dummy
CopyOut（:379-409）
  y：blockLen = colNum/2 字节（64 元素对齐 32B），dstStride 跳过行尾
  scale：Compact 模式，blockLen = ubFactorColBlockNum + scaleIsNotOdd（奇块多写 1 字节 0）
```

### 5.4 Compute 三段流水（`:1532-1582`）

`Compute(行块数, 列块数)` 先把列块数偶对齐，`totalBlockNum = 行×列`，三个循环粒度：

| 循环 | 粒度 | 用途 |
| ---- | ---- | ---- |
| loopNum2VF | ceil(totalBlockNum/8) | 数据量化（8 块 = 256 元素 = 2 个 128-lane VF） |
| loopNum1VF | ceil(totalBlockNum/128) | scale 计算（每 VF 128 个块） |
| loopNumHalfVF | ceil(totalBlockNum/64) | ceil 算法 scale（每 VF 64 个块，FP32 域） |

分派（`:1561-1576`）：E1M2 或（E2M1 + alg0）→ `ComputeOcp`；（E2M1 + alg2）→ BF16 且 dstTypeMax∈{0,6,7} ? `ComputeCeilAlgFp4Opti`（快速）: `ComputeCeilAlgFp4`（全精度）。

### 5.5 三段流水逐函数详解

**(a) ComputeMaxExp\*——块内 max 指数提取**（`:411-793`）

| 变体 | 输入 | 关键序列 |
| ---- | ---- | -------- |
| OcpHalf（:413-466） | FP16 | `DIST_DINTLV_B16` 双载 256 元素 → `And 0x7c00` 检测 FP16 Inf/NaN → `Cast→BF16(CAST_TRUNC)` → `And 0x7f80` 提指数 → `Select`（非法值替换为 BF16_MAX_EXP）→ `Max` → `ReduceDataBlock`（32 归 1）→ `StoreUnAlign` 每块写 1 个 uint16 |
| OcpBf16（:468-500） | BF16 | 同上但直接提指数（无需非法值处理） |
| OcpFp32（:502-555） | FP32 | 双 `DINTLV_B32` 载 512 → `DeInterleave` 恢复顺序 → `And 0x7f800000` → `Max`+reduce → `>>16` 提指数高半字 → `Pack` 成 uint16 |
| CeilAlgHalf/Bf16（:691-751） | FP16/BF16 | `And 0x7fff` 取绝对值（保留完整尾数，ceil 需要）→ Max/reduce |
| CeilAlgFp32（:753-793） | FP32 | 同上 FP32 版，max 保持 uint32 全字（尾数信息完整） |
| DynDtypeRange\*（:557-688） | 三种 | alg2 快速路径：绝对值 + FP16 非法值处理后**保留 max 的 BF16 全字**（后续加进位魔数） |

**(b) ComputeScale\*——shared_exp → E8M0 字节 + 倒数**（`:795-1021`）

- `ComputeScaleOcp`（:797-862），maxexp 为 BF16 位模式：
  1. `Compare NE expMask(0x7f80)` 标记 Inf/NaN（cmpResult）；`Compare LE f4Emax` 标记需 clamp 的值；
  2. `Select` clamp → `Sub f4Emax` 得 sharedExp 的 **BF16 位模式**（= mxscale 的值 2^shared_exp）；
  3. `ShiftRights 7` 得 **E8M0 字节**，`StoreAlign DIST_PACK_B16`（128 个 uint16 打包成 128 字节 scale）；
  4. 倒数：`halfScale = 0x7f00 − sharedExp`（BF16 位模式减法 = 指数取负，即 2^-shared_exp）；三个 `Select` 修正：Inf/NaN→0x7f81（BF16 NaN）、sharedExp==0→0（scale=1 倒数仍 1，但 Select zeroMask 置 0 是配合 Mul 语义）、sharedExp==0x7f00（指数域满，值为全 0 块极小）→0x0040（= 2^-127）；`StoreAlign` 写 recipScaleBuffer。
- `ComputeScaleCeilAlg`（:934-1021），maxexp 为 FP32 绝对值：
  1. `Mul invDstTypeMax`（S_fp32 = Amax/Amax(DType)）→ `>>23` 提 exp32、`And 0x007fffff` 提 man32；
  2. 进位判定 `p0 = (exp>0) & (exp<254) & (man>0)` → `exp+1` 否则 exp（**正规数进位**；FP16/FP32 输入的非正规分支由 Inf/NaN 与 0 的 Select 兜底）；
  3. Inf/NaN（max32 ≥ 0x7f800000）→ E8M0 字节 0xff（NaN scale）；全 0 块 → 字节 0；
  4. 倒数 = `0x7f00 − (E<<7)` 同样以 BF16 位模式构造。
- `ComputeScaleDynamicDtypeRange`（:864-931）：`xMaxExp + addValue(0x003f/0x001f)` 后重提指数域——若尾数加法进位则指数 +1，等价"尾数高位 1/2 位为 1 则 ceil"判定。

**(c) ComputeData\*——数据乘倒数 + FP4 编码**（`:1023-1384`）

| 变体 | 输入 | 关键序列 |
| ---- | ---- | -------- |
| ComputeDataBf16（:1083-1124） | BF16 | `DIST_E2B_B16` 广播加载 1 个倒数×32 份 → `Mul`（BF16 域）→ `Interleave` 恢复元素序 → `Cast<U>(roundMode)` 到 FP4 → `StoreAlign DIST_PACK4_B32`（64 元素→32B 打包半字节流） |
| ComputeDataHalf（:1026-1079） | FP16 | rint 模式先 `ComputeFP4FromHalf`：对 `And FP4_E2M1_SPECIAL_VALUE(0x00ff)` 结果 ∈(0, 0x0008) 的元素 `Or 0x0008`——FP16→BF16(CAST_TRUNC) 会把 FP4 表示域内的 tie 值截断，预加尾数最低位实现**舍入方向修正**；随后同 Bf16 路径 |
| ComputeDataOptimizeHalf/Bf16（:1128-1291） | FP16/BF16 | rint/round 高精度路径：升 FP32 乘倒数 → `ComputeFP4FromFp32` range-fit → 降 BF16 → Interleave → Cast |
| ComputeDataFloatToFP4（:1294-1384） | FP32 | 直接从 fp32 buffer 读（绕过 bf16 中转，避免非对齐 colNum 的 VEC_ERROR，`:93-97` 注释）→ FP32 乘倒数 → `ComputeFP4FromFp32` → 降 BF16 → 双级 Interleave → Cast |

`ComputeFP4FromFp32` range-fit 原理（`:1614-1657`，与 common.h `CalcElement` 同构）：E2M1 分支取 `e = max(floor(log2|x|)−1, 0)`，构造 `2^-e` 与 `2^e` 的 FP32 位模式，`x×2^-e → Truncate(roundMode) → ×2^e`——把 FP4 尾数域（3 位）对齐到整数域完成精确舍入，规避小值 Truncate 全 0、边界值饱和问题；E1M2 分支用 ×4/Truncate/×0.25（其尾数间隔为 2 的幂）。最后对"负值舍入到 0"和 `-0` 输入统一清洗为 `FP32_NEG_ZERO_BITS`（保留符号零）。

### 5.6 尾轴 FP8 模板（dynamic_mx_quant_tail_axis_fp8.h）

结构与 FP4 尾轴模板完全同构（Init/Process/CopyIn/CopyOut、三段流水），差异点：

- emax 常量：`f8Emax_ = FP8_E4M3_MAX_EXP(0x0400) / FP8_E5M2_MAX_EXP(0x0780)`（BF16 位模式下的目标类型最大正规数，`:143-147`）；
- ceil 算法目标类型最大值倒数直接用 `FP8_E4M3/E5M2_MAX_FLOAT_BITS`（1/448、1/57344 的 FP32 位模式，`:144-147`）；
- y 输出 1 字节/元素（outQueue 全长），`ComputeData` 用 `Cast<fp8_t>(roundMode)`，roundMode 恒 rint（host 已校验）；
- FP16→BF16 转换的 CAST_TRUNC 用于 maxexp 提取路径与 FP4 版一致。

### 5.7 NVFP4 模板（dynamic_mx_quant_tail_axis_nvfp4.h）

- 尾轴二维切核复用尾轴 tiling（NVFP4 时 blockSize 复位 16，`dynamic_mx_quant_tiling_arch35.cpp:697-701`）；
- `recipScaleBuffer_` 按 **FP32** 分配（`maxUbBlockNum×sizeof(float)×2`，`:132-139` 注释：保边界乘法需 FP32 精度）；
- 计算链（`ComputeNvfp4`，:64-67 声明）：`ComputeMaxExpNvfp4`（abs→max→宽化 FP32，NaN 规则与 golden 一致）→ `ComputeScaleNvfp4<colNumIs16>`（amax→clamp(maxLowBound，全 0 块除外)→×1/6→min(448)→E4M3FN 最近邻编码→FP32 倒数）→ `ComputeDataNvfp4<roundMode>`（x×inv→E2M1 最近邻→nibble 打包）；
- scale 输出布局修正：`ProcessScale`（紧凑化 padded 行 + 末对空闲成员清零）与 `InsertZeroScale`（奇数块行原地展宽、行尾插 0，count 需 < 65536，`:51-56` 注释）——对应 mxscale `[..., ceil(blocks/2), 2]` 的成对布局；
- 标准 256 元素切片（`NVFP4_UB_SLICE_SIZE=256`）。

### 5.8 非尾轴模板族

**(a) 主模板 `DynamicMxQuantNotTailAxis`（not_tail_axis.h，827 行）**——服务"尾轴 block≠32"与"非尾轴普通"场景（key 4096/8192/4098），同时承担 `ISTAIL` 模板参数两种实例化：

- **ubDim=2 路径**（postAxis 超 UB，沿 post 切，`Process :127-144`）：每次循环搬 `dataLen=ubFactor/tailUbFactor` 列 × `blockCount`（=blockSize 或尾块 tailBlockSize，由 `IsNeedPadAndTailInAxis` 判定）行，`SplitPostAxisCompute` 对该整段做"逐块 max → scale → 量化"；`isPad` 时 GM offset 按 `fullBlocks×blockSize + tailBlockSize` 非均匀寻址（`Init :73-88`）；
- **ubDim=0 路径**（沿 pre 轴切，`:145-166`）：每次搬 `ubFactor 个 block × postAxis` 的二维块，`SplitPreAxisCompute` 内循环 ubFactor 次，对每 block 独立做三段流水（每块数据长度 = postAxisSize）；
- calcMode 分派（`SplitPostAxisCompute :195-221`）：MODE_ZERO/MODE_TWO → `ComputeOcp<...,calcMode>`（MODE_TWO 带 subNumForScale 魔数做 BF16 快速指数）；否则 `ComputeCeilAlg`（FP32 全精度 ceil，用 tiling 的 `invDstTypeMax_`）；FP16 输入内部升 FP32 计算（`calcType = float`，`:55`）；
- scale 输出目标由 `RunMainQuantPath` 决定：EVEN 直写 mxScale，ODD 写 workspace（等 Post）。

**(b) 多行模板 `DynamicMxQuantNotTailAxisOptimize`（not_tail_axis_optimize.h，563 行）**——key 4099（NOT_TAIL_AXIS_QUANT_OPTI）：

- 仅沿 pre 轴切分（无 ubDim=2 分支），数据布局 `ubFactor×blockSize×postAxis`；
- 模板参数 `useInterleavedScalePath`（E2M1/E4M3FN y 为 true）：kernel 内直接按**交织后布局**组织 scale 写出，减轻 Post 阶段负担（`dynamic_mx_quant.cpp:40-43`）；
- 三段流水与主模板共用 Base 类（not_tail_axis_base.h）的搬运原语。

**(c) 高性能小尾轴 `DynamicMxQuantNotTailAxisOptimizeSmallTail`（high_perf_small_tail.h，2137 行）**——key 292-900（SMALL_OPTI）：

- **RegBase 风格**：TPipe 由外部传入（`RunNotTailAxisSmallTailOptiPath` 中栈上构造），任务调度以 `ProcessOneTask(blockIdx, blockCount)` 为单位，每 task 处理一组（2 块）或 blockNumPerTask 块；
- **dummy/tail 块处理**（`ComputeAll :447-466`）：`needPadBlock_` 时量化轴最后一个 block 为 dummy（scale 全 0、y 不写、ubRowOffset 不推进）；尾块 rows=tailBlockSize；
- **scale 计算分派**（`ComputeScaleOcp :491-511`）：calcMode 1/3 → `ComputeScaleCeilAlg`；否则按输入 dtype 调 `ComputeScaleOcpBf16/Half/Fp32`（多行二分 max，`:486-489` 注释）——即该模板已覆盖全部合法 calcMode（文件头 "first cut only implements BF16 OCP" 的注释已过时，以代码为准）；
- **核内交织**（`:469-478`）：`ComputeAll` 末尾按 Group 把两块 scale `Interleave` 后直写 mxScale——**该模板完全不需要 Post**；
- 编译器 workaround：`Fp32ToFp4RangeFit` 以 `__attribute__((noinline))` 提出模板类作用域（bisheng 后端 "Unsupported Inst must be hoisted" on fp16→e1m2，`:39-41` 注释）。

**(d) 高性能大尾轴 `DynamicMxQuantNotTailAxisOptimizeLargeTail`（high_perf_large_tail.h，1139 行）**——key 293-901（LARGE_OPTI）：大尾轴场景按 `ubRowLen×ubRowCount` 行块组织 `ProcessOneLoop`；`InitParams` 按 DTYPE_Y 选择目标类型最大值倒数（E4M3→1/448、E5M2→1/57344、E2M1→tiling 的 invDstTypeMax，`:159-169`）；同样核内完成交织、无 Post。

### 5.9 Post 交织（dynamic_mx_quant_post.h，483 行）

`DynamicMxQuantPost` 仅在主模板/多行模板 ODD_SCALE 场景接力（单核完成）：

- `Init`（:91-181）：`SyncAll()` → 仅 block 0 继续 → **`InitOutput(mxScaleGm_, 0)` 先把整个 mxScale 输出清零**（所有 pad/dummy 字节由此保证为 0x00）→ `PipeBarrier` → 按 `firstSize/lastSize` 推导行列循环参数（`rowPerLoop_ = 16KB/lastSize`，放不下整行则按列分块）；
- 模式选择（`Process :183-195`）：

| 模式 | 条件 | 实现 |
| ---- | ---- | ---- |
| TailAxisOptCompute | isTailAxis 且 lastSize<16 | `CreateVecIndex/Div/Add` 构造 Scatter 索引 → `Duplicate` 清零 → `Scatter` 把紧凑 scale 插入含 0 布局（奇数块插 0，`:225-267`） |
| TailAxisCompute | isTailAxis 其余 | 纯搬运：workspace→UB→按 `dstStride=lastPadSize−lastSize` 写回（偶 pad 差距），`:197-223` |
| NonTailAxisNonZero | 量化轴块数偶 | workspace 两行分别 `DataCopy`（NdDma 2 维）→ `Reg::Interleave` 交织 → 写回，`:269-286` |
| NonTailAxisZeroLarge/Medium/Small | 量化轴块数奇 | 在 NonZero 基础上 `CopyInPaddingZero` 为奇数块补 dummy 0 行（三种子模式按 rowPerLoop 与轴规模的组合选择，`:288-360`）——量化轴奇块 ⇒ 某组必有一个全 0 dummy scale 块参与交织 |

`ComputeInterleaveVF`（:455-480）为交织核心：两路 u8 寄存器 `Interleave` 后按 2×VL 交错写出。

### 5.10 关键工程细节汇总

| 主题 | 说明 | 位置 |
| ---- | ---- | ---- |
| 浮点溢出模式守卫 | SPR 60 保存/恢复包裹全部 kernel 主体（3510/9201/9202） | `dynamic_mx_quant.cpp:151-171` |
| scale 的"除法"消除 | 全部路径以"倒数 × 乘法"实现除法；倒数用 BF16 位模式减法（OCP）或 1/fp32(2^E)（ceil）构造 | 5.5(b) |
| FP16 舍入修正 | FP16→BF16 用 CAST_TRUNC，rint 场景以 0x0008 预进位修正 tie | `tail_axis.h:1584-1612` |
| FP4 打包 | `StoreAlign DIST_PACK4_B32`，偶元素低 nibble（与 golden/AntiMxQuant 一致） | 5.5(c) |
| FP32 输入三重适配 | UB 6B/元素记账、强制 blocksize=32、FP4 尾轴直接读 fp32 绕过中转 | 4.4 / 5.3 / 5.5(c) |
| scale 偶对齐 | 尾轴 Compact 搬运 blockLen+scaleIsNotOdd；Post InitOutput 全量清零兜底 | 5.3 / 5.9 |
| batch mode | 主模板奇块时 SetScheduleMode(1) 全核同启，配合 Post 单核 SyncAll 语义 | 4.4 / 5.9 |
| 编译器 workaround | Fp32ToFp4RangeFit noinline 外提 | `high_perf_small_tail.h:39-41` |

---

## 6. 测试与验证资产

| 资产 | 规模 | 覆盖 |
| ---- | ---- | ---- |
| ST：`tests/st/arch35/ttk_kernel_dynamic_mx_quant_nvfp4.csv` | 102 例 | 90 例 scale_alg=3（NVFP4 各形状/尾块/maxLowBound）+ 12 例 scale_alg=1 |
| ST：`ttk_kernel_dynamic_mx_quant_st.csv` | 5 例 | alg 0/1，fuzz 形状（1-7 维、正负 axis、blocksize 224/64/128 等） |
| ST：`ttk_kernel_dynamic_mx_quant_tail_store_mask.csv` | 8 例 | 尾轴奇偶块直写/掩码场景（scale 偶对齐正确性） |
| UT：`tests/ut/op_host/test_dynamic_mx_quant_tiling.cpp` | arch35 | tiling 三路径分支与边界 |
| UT：`test_dynamic_mx_quant_infershape.cpp` / `test_dynamic_mx_quant_nvfp4_infershape.cpp` | - | shape/dtype 推导与 NVFP4 约束 |
| UT：`tests/ut/op_kernel/test_dynamic_mx_quant.cpp` | - | kernel 路径 |
| Golden：`tests/assets/golden.py` | 1123 行 | numpy 参考实现：OCP（`_mx_calculate_share_exp`）、NV 算法（`_mx_calculate_share_exp_nv`，含 dstTypeMax/maxLowBound）、NVFP4 逐比特参考（`_nvfp4_reference`，E4M3/E2M1 全量查表最近邻）；注册 kernel/aclnn V1/V2/V3/e2e 五类 TestSpec；处理 TTK Promote 模式（FP32 承载的 FP16/BF16 源） |
| 示例 | 2 个 | `examples/arch35/test_aclnn_dynamic_mx_quant.cpp`（V1）、`test_aclnn_dynamic_mx_quant_v3.cpp`（V3） |

精度策略：legacy 算法 y 按 FP4/FP8 展开数值比较、scale 按 E8M0 数值比较；NVFP4 y 与 scale 均可逐比特比对。

---

## 7. 设计亮点与注意事项

**亮点**

1. **模板分而治之**：按"尾轴/非尾轴 × block32 与否 × 大/小尾轴 × 奇偶 scale"划分 6 条 kernel 路径、32 个 tilingKey，tiling 侧全自动路由，主流 shape 均命中高吞吐模板；
2. **dtype 与路径解耦**：dtype 固化进 14 个 binary，tilingKey 只编码算法路径，key 空间与 host 判定逻辑极小；
3. **寄存器级位操作**：指数提取、ceil 进位、2^k 及其倒数构造、FP4 range-fit 全部位运算完成，无除法/对数/查表访问，适合向量满流水；
4. **除法消除**：量化侧"除以 scale"统一为"乘以倒数"，倒数以 BF16 位模式减法 O(1) 构造；
5. **交织位置优化**：高性能模板（尾轴专用 + SMALL/LARGE_OPTI）在核内完成 scale 交织，仅兜底模板付出 workspace+Post 的单核代价；
6. **逐比特可验证**：NVFP4 与 golden 共享"最近邻可表示值"语义，E4M3/E2M1 全量查表保证 bit-exact。

**注意事项 / 潜在风险**

1. **文档-代码差异**：① `dynamic_mx_quant_tiling_arch35.cpp:87-91` 的 tilingKey 注释（100/110/120 等）为旧编码残留，以 struct.h 现行表为准；② V3 接口文档称 maxLowBound 仅支持 scale_alg=1，代码实际允许 1 和 3；③ `high_perf_small_tail.h:22-23` 的 "first cut only implements BF16 OCP" 注释已过时（实际已分派 Half/Fp32/CeilAlg）；
2. **MODE_TWO 精度前提**：alg2 快速路径把极值降到 BF16 精度选指数，仅限 BF16 源输入；新增输入 dtype 时必须保持该约束（`:452-460` 注释）；
3. **workspace 容量耦合**：主模板 `workspace = libApi + CeilAlign(mxScaleSize, 512)`；修改 mxscale 形状规则（偶对齐）需同步校验该估算与 Post 的行循环参数；
4. **NVFP4 约束三处同步**：GetAttr / CheckShape / infershape 各自校验（ND、尾轴、block16、偶 K、dstTypeMax=0），修改约束需三处联动；
5. **FP4 尾轴偶数不变量**：`AddRmsNormDynamicMxQuant` 等融合算子复用本 kernel 时必须保持"尾轴偶数"（打包半字节流前提）；
6. **FP8 ceil 的倒数常量来源不一致**：尾轴 FP8 模板用 common.h 位模式常量，非尾轴 FP8 模板用 `FP8_*_INV_MAX` 浮点常量（`not_tail_axis_fp8.h:486-488`），调整目标类型最大值定义时两处需同步。

---

## 8. 关联算子

| 算子 | 关系 |
| ---- | ---- |
| `quant/anti_mx_quant` | **反量化配对算子**，与本算子构成正逆运算对，详见 [DynamicMxQuant_AntiMxQuant_配对分析.md](./DynamicMxQuant_AntiMxQuant_配对分析.md) |
| `norm/rms_norm_dynamic_mx_quant`、`norm/add_rms_norm_dynamic_mx_quant` | RMSNorm + MX 量化融合，复用本算子量化内核 |
| `quant/dynamic_mx_quant_with_dual_axis` | 双轴（行/列）尺度版本 |
| `quant/grouped_dynamic_mx_quant(_with_dual_axis)` | Group 场景（MoE 专家分组）版本 |
| `quant/dynamic_block_mx_quant`、`quant/dynamic_dual_level_mx_quant` | 块级/两级尺度变体 |

aclnn 接口文档：[aclnnDynamicMxQuant.md](./aclnnDynamicMxQuant.md) / [aclnnDynamicMxQuantV2.md](./aclnnDynamicMxQuantV2.md) / [aclnnDynamicMxQuantV3.md](./aclnnDynamicMxQuantV3.md)（英文版对应 `_en.md`）。
