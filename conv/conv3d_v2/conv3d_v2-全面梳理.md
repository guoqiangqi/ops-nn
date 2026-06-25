# Conv3D V2 算子全面梳理

> 基于 `conv/conv3d_v2/` 目录源码，面向 Ascend NPU（910B / 910_93 / 950）的三维卷积前向算子实现分析。

---

## 一、整体架构概览

```
conv3d_v2/
├── op_host/          ← Host 侧：算子定义、Infershape、Tiling 决策
│   ├── conv3d_v2_def.cpp                 # 算子注册（输入/输出/属性/数据类型/格式）
│   ├── CMakeLists.txt
│   ├── config/                           # 各 SoC 的二进制配置 & runtime knowledge base
│   │   ├── ascend910b/
│   │   ├── ascend910_93/
│   │   └── ascend950/
│   └── op_tiling/                        # Tiling 决策算法（核心）
│       ├── conv3d_tiling_engine.{h,cpp}  # ⭐ 解耦后的 Tiling Engine（决策+检查）
│       ├── conv3d_api_tiling_base.{h,cpp}      # Tiling 基类
│       ├── conv3d_api_tiling_algorithm.{h,cpp} # L1/L0/UB 分块搜索算法
│       ├── conv3d_api_tiling_algorithm_hw_mode.{h,cpp}
│       ├── conv3d_api_tiling_algorithm_pointwise.{h,cpp}
│       ├── conv3d_api_tiling_utils.{h,cpp}
│       ├── conv3d_base_tiling.{h,cpp}          # 旧版 tiling 路径
│       ├── conv3d_tiling.cpp                    # 入口桩
│       ├── conv3d_tuning_tiling.{h,cpp}         # tuning 接口
│       ├── conv3d_common_utils.h
│       └── arch35/                              # 架构 3.5（950/910_93）专用路径
│           ├── conv3d_v2_base_tiling.{h,cpp}    # ⭐ V2 架构 Tiling 主控
│           ├── conv3d_v2_api_tiling.{h,cpp}     # V2 架构 API Tiling
│           ├── conv3d_v2_tiling.h               # Tiling 数据注册
│           ├── conv3d_v2_tiling_utils.h
│           ├── conv3d_v2_tuning_tiling.{h,cpp}
│           ├── conv3d_v2_base_tiling_check_*.cpp   # 属性/输入/限制检查
│           ├── conv3d_v2_base_tiling_cache.cpp     # Tiling 缓存
│           ├── conv3d_v2_base_tiling_repo.cpp      # Tiling 仓库
│           ├── conv3d_v2_base_tiling_fast_tiling.cpp
│           ├── conv3d_v2_base_tiling_print.cpp
│           └── conv3d_v2_base_tiling_template_tilingkey.{h,cpp}
│
├── op_kernel/        ← Device 侧：AI Core 内核实现
│   ├── conv3d_v2.cpp                     # ⭐ Kernel 入口（编译期分发）
│   ├── conv3d_v2_kernel_dispatch.h       # ⭐ 运行时分发（Pre-Arch35 路径）
│   ├── conv3d_v2_template.h              # 模板化 kernel 入口
│   ├── conv3d_v2_tiling_data.h           # ⭐ Tiling 数据结构定义
│   ├── conv3dv2_tiling_key.h             # Tiling Key（编译选项映射）
│   ├── conv3dv2.h                        # ⭐ Base Kernel 类（Pre-Arch35）
│   ├── conv3dv2_hw_mode.h                # HW-Mode Kernel
│   ├── conv3dv2_pointwise.h              # Pointwise Kernel（1×1×1）
│   ├── conv3dv2_with_groups.h            # Group Conv Kernel
│   ├── conv3d/                           # 通用 Conv3D API 库（Pre-Arch35）
│   │   ├── conv3d_api.h
│   │   ├── conv3d_api_impl.h
│   │   ├── conv3d_intf.h
│   │   ├── conv3d_config.h
│   │   ├── conv3d_util.h
│   │   └── conv3d_common_*.h
│   ├── arch35/                           # ⭐ Arch3.5 架构（新路径）
│   │   ├── conv3d_v2.h                   # ⭐ Conv3dV2Base 主类
│   │   ├── conv3d_v2_group.h             # GroupConv3dV2
│   │   ├── conv3d_v2_api.h               # Conv3d API 注册
│   │   ├── conv3d_v2_api_impl.h          # API 实现
│   │   ├── conv3d_v2_intf.h              # Conv3dIntf 接口层
│   │   ├── conv3d_v2_config.h            # Conv3dCfg 配置
│   │   ├── conv3d_v2_common_func.h       # 初始化/形状设置函数
│   │   ├── conv3d_v2_util.h              # 工具函数
│   │   ├── conv3d_v2_instr.h             # 指令层
│   │   ├── conv3d_v2_instr_base_impl.h   # 指令基础实现
│   │   ├── conv3d_v2_instr_dequant_impl.h # 反量化指令实现
│   │   ├── conv3d_v2_dequant_impl.h      # 反量化实现
│   │   └── conv3d_v2_tilingkey.h          # Tiling Key
│   └── impl/                             # 子 API 实现
│       ├── conv3d_sub_api.h
│       ├── conv3d_hw_mode_sub_api.h
│       ├── conv3d_pointwise_sub_api.h
│       ├── conv3d_groupopt_sub_api.h
│       └── conv3d_mte{1,2}_*_sub_api.h
│
└── CMakeLists.txt
```

---

## 二、核心数据结构

### 2.1 Tiling Data（`conv3d_v2_tiling_data.h`）

所有 Tiling 决策结果通过 `Conv3DV2TilingData` 从 Host 传递到 Device：

```cpp
struct Conv3DV2TilingData {
    TConv3DTiling convApiTiling;   // Tiling 决策参数（~100个字段）
    Conv3DRunInfo convRunInfo;     // 运行信息（形状+分块维度）
};
```

**TConv3DTiling** 关键字段分类：

| 类别 | 字段 | 含义 |
|------|------|------|
| **原始形状** | `orgDo/Ho/Wo/Di/Hi/Wi`, `orgCi/Co` | 完整输出/输入尺寸 |
| **单核任务量** | `singleCoreBatch/Do/M/Ho/Wo/Co/Ci/Groups` | 每个 AI Core 处理的子块大小 |
| **卷积属性** | `stride{H,W,D}`, `dilation{H,W,D}`, `pad{Head,Tail,Top,Bottom,Left,Right}` | 卷积参数 |
| **L1 分块** | `kAL1/kBL1/mAL1/nBL1/kAL1Tail/kBL1Tail` | L1 Cache 分块尺寸 |
| **L0 分块** | `mL0/kL0/nL0/woL0/hoL0` | L0 Cache（寄存器）分块尺寸 |
| **UB 分块** | `mUB/nUB` | Unified Buffer 分块 |
| **控制标志** | `bl1BypassFlag/iterateMNOrder/outputOrder/quantType` | 算法模式选择 |
| **量化参数** | `offsetx/roundMode/hasScale/hasBias` | 量化场景 |
| **辅助计算** | `kL0xorgCoAlignN0/kernelHxkernelW/cin1xOriHixOriWixk0` | 预计算地址偏移 |

**Conv3DRunInfo** 关键字段：

| 字段 | 含义 |
|------|------|
| `batch/cin/din/hin/win`, `cout/kd/kh/kw/dout/hout/wout` | 完整卷积形状 |
| `batchDim/doDim/mDim/wDim/nDim/groupDim/hoDim` | 各维度的分块数（总核数 = 各维度之积） |
| `cinOpt/coutOpt/groupOpt` | Group 卷积优化参数 |

---

## 三、Host 侧：算子注册与 Tiling 决策

### 3.1 算子定义（`conv3d_v2_def.cpp`）

**注册的算子名称**: `Conv3DV2`

**输入/输出**:
| 端口 | 名称 | 类型 | 说明 |
|------|------|------|------|
| Input 0 | `x` | REQUIRED | 输入特征图 |
| Input 1 | `filter` | REQUIRED | 卷积核权重 |
| Input 2 | `bias` | OPTIONAL | 偏置 |
| Input 3 | `scale` | OPTIONAL | 量化缩放 |
| Input 4 | `offset` | OPTIONAL | 量化偏移 |
| Input 5 | `offset_w` | OPTIONAL | 权重量化偏移 |
| Output 0 | `y` | REQUIRED | 输出特征图 |

**属性**:
- `strides` (REQUIRED, ListInt): 步长 [D, H, W]
- `pads` (OPTIONAL, ListInt, 默认 [0,0,0,0,0,0]): 填充 [head,tail,top,bottom,left,right]
- `dilations` (OPTIONAL, ListInt, 默认 [1,1,1,1,1]): 膨胀率
- `groups` (OPTIONAL, Int, 默认 1): 分组数
- `data_format` (OPTIONAL, String, 默认 "NCDHW")
- `offset_x` (OPTIONAL, Int, 默认 0): 输入量化偏移
- `pad_mode` (OPTIONAL, String, 默认 "SPECIFIC")
- `enable_hf32` (OPTIONAL, Bool, 默认 false): TF32 模式

**支持的数据类型组合**（Ascend 910B / 910_93）:
| 场景 | Fmap | Weight | Output |
|------|------|--------|--------|
| BF16 | BF16 | BF16 | BF16 |
| FP32 | FLOAT | FLOAT | FLOAT |
| FP16 | FLOAT16 | FLOAT16 | FLOAT16 |
| INT8量化 | INT8 | INT8 | BF16/FP16 |

**支持的数据格式**:
| 场景 | Fmap | Weight | Output |
|------|------|--------|--------|
| 5HD格式 | NDC1HWC0 | FRACTAL_Z_3D | NDC1HWC0 |
| NCDHW | NCDHW | NCDHW | NCDHW |

**Ascend 950 额外支持**: HIFLOAT8 输入、NDHWC 格式、DHWCN 权重格式

### 3.2 Tiling 决策系统

Tiling 系统负责将一个大的 3D 卷积切分到多个 AI Core 上并行执行。有两条主要路径：

#### 路径 A：Conv3dTilingEngine（解耦引擎，`conv3d_tiling_engine.{h,cpp}`）

**核心类**: `Conv3dTilingEngine`（~1800 行实现）

**工作流程**:
```
1. Init() → 从 PlatformAscendC 获取硬件信息（L1/L0A/L0B/L0C/UB/BT 大小、AI Core 数量）
2. Set*() → 设置卷积描述信息（形状、属性、数据类型、格式等）
3. GetConv3DV2TilingData() → 执行完整 Tiling 决策流水线
```

**决策流水线核心步骤**:
```
GetConv3DV2TilingData()
  ├── CheckAllParams()           # 参数合法性检查
  │   ├── CheckStrideLegal()
  │   ├── CheckDilationLegal()
  │   ├── CheckPadLegal()
  │   ├── CheckFmapShape()
  │   ├── CheckWeightShape()
  │   ├── CheckParamsDtype()
  │   ├── CheckInputFormat()
  │   ├── CheckLoad3DLimits()    # Load3D 指令限制检查
  │   └── CheckParamsOverflow()
  │
  ├── InitOutputOrder()          # 决定输出模式（M_Mode vs HW_Mode）
  │
  ├── GetGroupConvOpt()          # Group 卷积优化决策
  │
  ├── GetNumBlocksRange()        # 计算各维度分块候选范围
  │   ├── NumBlocksRangesFilter()    # 过滤不合法分块
  │   └── NumBlocksFactorMix()       # 因子组合
  │
  ├── GetNumBlocksInit()         # 初始化分块搜索
  │
  ├── NumBlocksDecision()        # ⭐ 核心：搜索最优分块方案
  │   ├── CoreNumBlocksDecision()    # 单核决策
  │   ├── CalcTotalCost()            # 代价函数评估
  │   └── NumBlocksDecisionBackTrack() # 回溯搜索
  │
  └── ComputeApiTiling()         # 计算 L1/L0/UB 分块参数
      └── GetConv3dApiTiling()       # 调用 Conv3dTiling 算法库
```

**分块决策核心思想**:
- 总核数 = `batchDim × doDim × mDim × nDim × groupDim`
- 搜索目标：最小化 `CalcTotalCost()`（基于 L2 带宽和计算量的代价模型）
- `doDim` 阈值（`DO_DIM_FILTER_THRESHOLD=6`）：当 doDim > 6 时使用过滤后的块维度，避免空闲核

**Output Order 选择**:
- **M_Mode**（默认）: 将 Ho×Wo 展平为 M 维度，适合通用卷积
- **HW_Mode**: 保持 Ho/Wo 分离，适合特定形状
- **PointWise**: 1×1×1 卷积专用路径

#### 路径 B：Conv3dBaseTilingV2（Arch35 路径，`arch35/conv3d_v2_base_tiling.{h,cpp}`）

- 继承自 `TilingBaseClass`，走 GERT 框架的标准 Tiling 流程
- 支持 **Tiling 缓存**（`Conv3dTilingCache`）和 **Tiling 仓库**（Repo）
- 核心方法：`DoOpTiling()` → `GetConv3dOpsTiling()` → `GetConv3dApiTiling()`
- 包含 Tiling Key 机制（`GetTilingKey()`），用于编译缓存匹配

---

## 四、Device 侧：AI Core 内核实现

### 4.1 双架构编译分发（`conv3d_v2.cpp`）

```cpp
#if (__CCE_AICORE__ > 300)
  // Arch3.5 路径（910_93, 950）
  #include "arch35/conv3d_v2.h"
  #include "arch35/conv3d_v2_group.h"
#else
  // Pre-Arch3.5 路径（910B）
  #include "conv3dv2.h"
  #include "conv3d_v2_kernel_dispatch.h"
#endif
```

### 4.2 格式编译期确定（`conv3d_v2.cpp`）

**Arch3.5 路径**:
| 条件 | fmapFormat | filterFormat | outputFormat |
|------|-----------|-------------|-------------|
| X=NCDHW, F=NCDHW, Y=NCDHW | NCDHW | NCDHW | NCDHW |
| X=NCDHW, F=NCDHW, Y=NDHWC | NCDHW | NCDHW | NDHWC |
| X=NDHWC, F=DHWCN, Y=NDHWC | NDHWC | DHWCN | NDHWC |

**Pre-Arch3.5 路径**:
| 条件 | aFormat | bFormat | cFormat |
|------|---------|---------|---------|
| X/F/Y 均为 NCDHW | NCDHW | NCDHW | NCDHW |
| 非 INT8（默认） | NDC1HWC0 | FRACTAL_Z_3D | NDC1HWC0 |
| INT8 量化 | NDC1HWC0 | FRACTAL_Z_3D | NCDHW |

### 4.3 Pre-Arch3.5 运行时分发（`conv3d_v2_kernel_dispatch.h`）

```
DispatchConv3DV2Kernel()
  ├── NCDHW 格式 + BYPASS_OFF + NoGroup + M_Mode
  │   └── KernelConv3DV2PointWise    # 1×1×1 点卷积
  │
  ├── GroupConv_Weight_Gfz
  │   └── KernelConv3DV2WithGroups   # 分组卷积
  │
  ├── OutputOrder == HW_Mode
  │   └── KernelConv3DV2HwMode       # HW 分离模式
  │
  └── else
      └── KernelConv3DV2             # 通用基础模式
```

每个 Kernel 类都遵循 **Init → Process** 模式：
1. `Init()`: 解析 Tiling 数据 → 计算单核任务 → 初始化 GM Buffer
2. `Process()`: 调用 `Conv3DV2KernelImpl()` 执行卷积计算

### 4.4 Kernel 基类 `KernelConv3DV2`（Pre-Arch3.5，`conv3dv2.h`）

**Init 流程**:
```
Init()
  ├── InitTilingData()     # 解析 Conv3DV2TilingData
  ├── InitC1N1()           # 计算 C1/C0 对齐参数
  ├── InitSingleCoreData() # 根据 blockIdx 确定单核任务
  │   ├── InitSingleCoreDataWithBatch()  # Batch 维度分配
  │   ├── InitSingleCoreDataWithDout()   # D_out 维度分配
  │   ├── InitSingleCoreDataWithCout()   # C_out（N维度）分配
  │   └── InitSingleCoreDataWithM()      # M（Ho×Wo）维度分配
  └── InitBuffer()         # 计算 GM 起始地址，设置 GlobalTensor
```

**维度分配算法 `CountIdxTail()`**:
```
输入: dataPerDim, dim, wholeDim, realWholeDim
输出: singleCoreDim, dimIdxStart, isDimTail

dimIdx = (blockIdx / dataPerDim) % dim
maxDimPerCore = ceil(wholeDim / dim)
realDim = ceil(wholeDim / maxDimPerCore)
isDimTail = (dimIdx == realDim - 1)
singleCoreDim = isDimTail ? (realWholeDim - (realDim-1)*maxDimPerCore) : maxDimPerCore
dimIdxStart = dimIdx * maxDimPerCore
```

**Process 流程 `Conv3DV2KernelImpl()`**:
```
1. conv.Init(conv3dApiTiling)        # 初始化 Conv3D API
2. 如果是尾块: conv.SetSingleOutputShape(...)
3. conv.SetFmapStartPosition(...)    # 设置输入起始位置
4. conv.SetWeight(filterGm)          # 设置权重
5. conv.SetBias(biasGm)             # 设置偏置（可选）
6. [量化场景: SetWorkspace/VecScale/SubBlockIdx/LoadTotalCoreChannel]
7. for batchIter in singleCoreBatch:
     conv.SetFmap(fmapGm[...])
     conv.IterateAll(outputGm[...]) # ⭐ 执行全部迭代
     conv.End()
```

### 4.5 Arch3.5 路径（`arch35/conv3d_v2.h`）

**核心类**: `Conv3dV2Base<FMAP_TYPE, WEIGHT_TYPE, OUTPUT_TYPE, BIAS_TYPE, SCALE_TYPE, CONV_CFG>`

**与 Pre-Arch3.5 的主要差异**:
- 使用新的 `Conv3d<FMAP, WEIGHT, OUTPUT, BIAS, SCALE, CFG>` API（5 类型模板）
- 支持 M_Mode 和 HW_Mode 两种输出遍历顺序
- 通过 `ConvCommon` / `ConvGroupCommon` 公共组件复用逻辑
- 模板参数 `Conv3DV2Param<FmapTiling, WeightTiling, L1PingPong, L0PingPong, OutputOrder, IterOrder, GroupType>`

**Init 流程**:
```
Conv3dV2KernelInit()
  ├── convCommon.Init()        # 公共初始化
  ├── conv.Init(tilingData)    # Conv3D API 初始化
  ├── InitSingleCoreData()     # 根据 outputOrder 选择分块方式
  │   ├── M_Mode: blockPerNDim=mDim, blockPerMDim=1
  │   └── HW_Mode: blockPerHoDim=1, blockPerNDim=nDim
  └── InitBuffer()             # 根据格式选择地址计算方式
```

**Group Conv（`conv3d_v2_group.h`）**:
- `GroupConv3dV2` 继承 `Conv3dV2Base`
- 额外处理：`groupIdxStart`, `singleGroups`, `ciPerGroup`, `coPerGroup`
- 支持原始分组（`ORI_GROUP_CONV`）和优化分组（`OPT_GROUP_CONV`）

### 4.6 Conv3d API 层次结构（Arch3.5）

```
Conv3dIntf（接口层，conv3d_v2_intf.h）
  └── 提供 Init/SetFmap/SetWeight/SetBias/SetScale/IterateAll/End 等 API
      └── 通过 CONV_CHECK_FUN 宏静态分发到 Impl

Conv3dApiImpl（实现层，conv3d_v2_api_impl.h）
  └── 注册各功能实现（CONV_REG_IMPL 宏）
  └── ContextData 持有:
      ├── LoadAL1Tools（M_Mode/HWmode）
      ├── LoadBL1Tools
      ├── LoadAL0Tools（M_Mode/HWMode）
      ├── LoadBL0Tools
      ├── MMadTools
      ├── CopyOutTools（M_Mode/HWMode）
      ├── LoadChannelWiseL1Tools（bias/scale）
      ├── OptGroup*Tools
      └── DeQuantL0C2UBTools

Conv3dCfg（配置层，conv3d_v2_config.h）
  └── 继承 ConvConfig，定义 ContextData
```

**数据流**:
```
GM (x/filter/bias) → L1 (A1/B1) → L0 (A0/B0) → MAD → L0C → UB → GM (y)
                    ↑LoadAL1/BL1   ↑LoadAL0/BL0  ↑MMad  ↑CopyOut
```

---

## 五、Tiling 算法详解

### 5.1 L1/L0/UB 分块搜索（`conv3d_api_tiling_algorithm.{h,cpp}`，~1050 行）

**搜索空间**:
```
L1 层级:
  ├── kAL1: A 矩阵 K 方向 L1 分块
  ├── kBL1: B 矩阵 K 方向 L1 分块
  ├── mAL1: A 矩阵 M 方向 L1 分块
  └── nBL1: B 矩阵 N 方向 L1 分块

L0 层级:
  ├── mL0: M 方向 L0 分块
  ├── kL0: K 方向 L0 分块
  ├── nL0: N 方向 L0 分块
  └── hoL0/woL0: HW-Mode 专用

UB 层级:
  ├── mUB: M 方向 UB 分块
  └── nUB: N 方向 UB 分块
```

**L1 Tiling 模式**:
| 模式 | 含义 |
|------|------|
| FULL_LOAD_BL1 | B 矩阵完整加载到 L1 |
| FULL_LOAD_AL1 | A 矩阵完整加载到 L1 |
| ALL_FULL_LOAD | A/B 均完整加载 |
| NONE_FULL_LOAD | 均不完整加载 |

**Double Buffer 控制**:
- `pbAL1/pbBL1/pbAL0/pbBL0`: 各层 Ping-Pong Buffer 开关
- 由 Tiling 算法根据内存预算自动决定

### 5.2 HW-Mode 专用算法（`conv3d_api_tiling_algorithm_hw_mode.cpp`，~380 行）

- 将 M 维度拆分为 Ho × Wo，分别进行 L0 分块
- 适用于 Ho/Wo 较大的场景
- 增加 `hoL0`, `woL0`, `hoL1` 等分块参数

### 5.3 Pointwise 专用算法（`conv3d_api_tiling_algorithm_pointwise.cpp`，~260 行）

- 仅用于 1×1×1 卷积（kd=kh=kw=1）
- 简化 K 方向处理，无膨胀/步长/填充
- NCDHW 格式直接矩阵乘

---

## 六、关键设计决策与模式

### 6.1 输出模式选择

| 模式 | 条件 | 特点 |
|------|------|------|
| **M_Mode** | 默认 | Ho×Wo 展平为 M，标准 GEMM 模式 |
| **HW_Mode** | Tiling 判断有利时 | 保持 Ho/Wo 分离，L0 分块更灵活 |
| **PointWise** | kd=kh=kw=1 且 NCDHW 格式 | 简化为矩阵乘 |

### 6.2 Group 卷积支持

| 模式 | 说明 |
|------|------|
| NORMAL_CONV | 普通卷积（groups=1） |
| ORI_GROUP_CONV | 原始分组（每组独立计算） |
| OPT_GROUP_CONV | 优化分组（合并计算，减少开销） |

### 6.3 量化支持

| QuantType | 说明 |
|-----------|------|
| NO_QUANT | 浮点卷积 |
| PER_CHANNEL_NO_OFFSET | INT8 per-channel 量化（无偏移） |

量化路径额外处理：
- `SetWorkspace()`: 中间结果 workspace
- `SetVecScale()`: per-channel 缩放因子
- `LoadTotalCoreChannel()`: 加载全通道参数
- `BeginSetCrossFlag()` / `EndWaitCrossFlag()`: 跨核同步

### 6.4 HF32（TF32）支持

- `hf32Enable`: 启用 TF32 计算模式
- `hf32TransMode`: 转换模式选择

---

## 七、地址计算与数据布局

### 7.1 Pre-Arch3.5 地址计算

**NDC1HWC0 格式**（5HD）:
```
fmapOneBatchSize = din × c1In × hin × win × c0In
fmapStartAddr = batch × fmapOneBatchSize
              + max(diIdxStart, 0) × c1In × hin × win × c0In
              + max(hiIdxStart, 0) × win × c0In

weightStartAddr = nIdxStart × c0K

outputStartAddr = batch × outputOneBatchSize
                + doIdx × c1Out × hout × wout × c0Out
                + nIdx × hout × wout
                + mIdx × c0Out
```

其中 `c0In = 32B / sizeof(A_T)`, `c0K = 32B / sizeof(B_T)`, `c0Out = 32B / sizeof(C_T)`

### 7.2 Arch3.5 地址计算

通过 `ConvCommon` 的多个 `CalcStartAddr*` 方法处理：
- `CalcStartAddrMMode()`: M_Mode + NCDHW
- `CalcStartAddrHWode()`: HW_Mode + NCDHW
- `CalcStartAddrMModeHWC()`: M_Mode + NDHWC
- `CalcStartAddrHWodeHWC()`: HW_Mode + NDHWC
- `CalcStartAddrDeQuant()`: 反量化场景

---

## 八、Tiling 缓存与优化

### 8.1 Tiling 缓存（`conv3d_v2_base_tiling_cache.cpp`）

- `Conv3dTilingCache`: 单例缓存，避免重复 Tiling 计算
- 基于 Tiling Key 匹配
- `CheckSupportCacheTiling()`: 判断是否可用缓存

### 8.2 Tiling 仓库（`conv3d_v2_base_tiling_repo.cpp`）

- `GetTilingFromRepo()`: 从预计算的 Tiling 仓库获取
- `TranslateRepoTiling()`: 将仓库格式转换为运行时 Tiling 数据

### 8.3 Fast Tiling（`conv3d_v2_base_tiling_fast_tiling.cpp`）

- 快速 Tiling 路径，跳过部分搜索

### 8.4 Runtime Knowledge Base（`config/` 目录）

- 各 SoC 的 `.json` 文件包含硬件参数（L1 大小、Core 数等）
- `conv3d_v2_binary.json`: 编译好的 kernel 二进制信息

---

## 九、编译模板参数

### 9.1 Arch3.5 模板参数

```cpp
template<int8_t FmapTiling, int8_t WeightTiling, int8_t L1PingPong, int8_t L0PingPong,
         int8_t OutputOrder, int8_t IterOrder, int8_t GroupType>
```

| 参数 | 含义 |
|------|------|
| FmapTiling | 特征图分块策略 |
| WeightTiling | 权重重分块策略 |
| L1PingPong | L1 Ping-Pong 模式 |
| L0PingPong | L0 Ping-Pong 模式 |
| OutputOrder | 0=M_Mode, 1=HW_Mode |
| IterOrder | 0=M优先, 1=N优先 |
| GroupType | 0=Normal, 1=OriGroup, 2=OptGroup |

### 9.2 Pre-Arch3.5 模板参数

```cpp
template<uint8_t ConvL0PingPongT, uint8_t BL1ByPassFlagT, uint8_t GroupConvTypeT, uint8_t OutputOrderT>
```

---

## 十、关键源文件索引

| 文件 | 行数 | 职责 |
|------|------|------|
| `op_kernel/conv3d_v2.cpp` | 177 | Kernel 入口，编译期分发 |
| `op_kernel/conv3d_v2_kernel_dispatch.h` | 84 | Pre-Arch35 运行时分发 |
| `op_kernel/conv3d_v2_tiling_data.h` | 169 | Tiling 数据结构定义 |
| `op_kernel/conv3dv2.h` | 316 | Pre-Arch35 基类（维度分配+地址计算+执行） |
| `op_kernel/conv3dv2_hw_mode.h` | 173 | HW-Mode 变体 |
| `op_kernel/conv3dv2_pointwise.h` | 84 | Pointwise 变体 |
| `op_kernel/conv3dv2_with_groups.h` | 252 | Group Conv 变体 |
| `op_kernel/arch35/conv3d_v2.h` | 310 | Arch3.5 Conv3dV2Base 主类 |
| `op_kernel/arch35/conv3d_v2_group.h` | 256 | Arch3.5 Group Conv |
| `op_kernel/arch35/conv3d_v2_intf.h` | 230 | Arch3.5 接口层 |
| `op_kernel/arch35/conv3d_v2_api_impl.h` | 154 | Arch3.5 实现层 |
| `op_kernel/arch35/conv3d_v2_common_func.h` | 311 | Arch3.5 公共函数 |
| `op_host/op_tiling/conv3d_tiling_engine.cpp` | 1814 | ⭐ Tiling Engine 主实现 |
| `op_host/op_tiling/conv3d_tiling_engine.h` | 206 | Tiling Engine 头文件 |
| `op_host/op_tiling/conv3d_api_tiling_algorithm.cpp` | 1051 | L1/L0/UB 分块搜索算法 |
| `op_host/op_tiling/conv3d_api_tiling_base.cpp` | 980 | Tiling 基类实现 |
| `op_host/op_tiling/conv3d_base_tiling.cpp` | 844 | 旧版 Tiling 路径 |
| `op_host/op_tiling/arch35/conv3d_v2_api_tiling.cpp` | 847 | Arch3.5 API Tiling |
| `op_host/op_tiling/arch35/conv3d_v2_base_tiling.cpp` | 371 | Arch3.5 Base Tiling |
| `op_host/conv3d_v2_def.cpp` | 188 | 算子注册 |
| **总计（核心代码）** | **~12,000** | |

---

## 十一、执行流程总结

```
[用户调用 Conv3DV2 算子]
        │
        ▼
[Host: conv3d_v2_def.cpp] ← 算子注册，数据类型/格式匹配
        │
        ▼
[Host: Tiling Decision]
  ├── Conv3dTilingEngine 或 Conv3dBaseTilingV2
  ├── 检查参数合法性
  ├── 决定 outputOrder (M_Mode / HW_Mode / PointWise)
  ├── 决定 groupType
  ├── 搜索最优 numBlocks 分配
  ├── 计算 L1/L0/UB 分块参数
  └── 填充 Conv3DV2TilingData
        │
        ▼
[Device: conv3d_v2.cpp] ← Kernel 入口
        │
        ├── Arch3.5: Conv3dV2Base / GroupConv3dV2
        │   ├── Init: convCommon → conv.Init → InitSingleCoreData → InitBuffer
        │   └── Process: Conv3dV2KernelImpl
        │       ├── conv.SetFmapStartPosition / SetWeight / SetBias / SetScale
        │       ├── conv.SetFmap → conv.IterateAll → conv.End
        │       └── [内部: LoadAL1 → LoadBL1 → LoadAL0 → LoadBL0 → MMad → CopyOut]
        │
        └── Pre-Arch3.5: DispatchConv3DV2Kernel
            ├── PointWise / HW_Mode / Group / Base
            ├── Init: InitTilingData → InitSingleCoreData → InitBuffer
            └── Process: Conv3DV2KernelImpl
                ├── conv.Init → SetFmapStartPosition → SetWeight → SetBias
                └── for batch: SetFmap → IterateAll → End
```
