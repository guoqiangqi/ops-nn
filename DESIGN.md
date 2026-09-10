# Conv3DTransposeV2 1-D Split-M / Local-W 设计文档

## 文档信息

| 项目 | 内容 |
|---|---|
| 文档版本 | V2.0（可读性重排版，技术内容与代码 `1d_splitM@f5de30d9b` 逐项核对） |
| 设计日期 | 2026-09-03 |
| 代码真源 | `/home/hexinhui/ops-nn`，分支 `1d_splitM`，HEAD `f5de30d9bcc108773b0d2c282aaf311da6f8b543` |
| 对比基线 | `master` / `8c8cebbd0b2745474a63623808f72595dc31c589` |
| 目标平台 | Ascend 950（`DAV_3510`） |
| 主要算子 | `Conv3DTransposeV2`（共用底座：`Conv3DBackpropInputV2` arch35 inner-product / RowC kernel） |

分支四个提交与机制的对应关系：

| 提交 | 主题 | 对应机制 |
|---|---|---|
| `7d63635bd` | convdt 1d splitM：checked 整数工具、local-W provider、dynamic-W、balanced-M（搜索版）、kernel 局部窗口、key 注册 | M1 / M2 / M3 |
| `aa24325ce` | tiling 均衡分核：既有 provider 接入 balanced-M 重写（API / small-shape / bank） | M2 |
| `d33756905` | 切 M bias group=1 准入：group=1 BF16 bias 可选、去除 `Kw=4 && strideW=2` 固定条件 | M1 |
| `f5de30d9b` | change W：`SelectBalancedMSplit` 从遍历 q 改为单次闭式 `qTarget` | M2 |

---

## 0. 一页速览

**做什么**：为退化为 1-D 的 Conv3D 反卷积（`D=H=Kd=Kh=1`、长 W）提供三个性能机制，并保证既有规格零回归。

| 机制 | 一句话描述 | 改动范围 | 是否换模板 key |
|---|---|---|---|
| **M1 local-W provider** | 新模板：A1 只加载局部 W 窗口 + halo，退出运行时 HKWK，完整 Kw 合入 K，W 变为核间任务 | tiling 语义 + kernel 模板 + key | 是（`loadB1=5`） |
| **M2 balanced-M** | 闭式公式一次算出最优 M 切分数，重写已选 provider 的 `singleCoreM` | 仅 `singleCoreM`（schedule-only） | 否 |
| **M3 dynamic-W** | depthwise HKWK 场景的 W 任务切分（M1 的前身，作为兜底保留） | 仅 `singleCoreM`（schedule-only） | 否 |

**M1 的收益来源**（四项叠加，缺一不可）：

1. W 切成多个核间任务，batch/group/channel 小时也能打满核；
2. `baseM` 从 HKWK 的 256 上限提升到最大 1024；
3. 完整 `Kh*Kw` 合入 K 轴，消除逐 WK 的细粒度 K 循环（地址计算 / 搬运 / Cube 启动重复开销）；
4. A1 从"整行 W"改为"`baseM + Keff - 1` 局部窗口"，长 W 不再受 L1 容量约束。

> 已归档实测参考（depthwise 目标 case，同一设备二进制 A/B）：H001/H002/H003 加速比 7.88x / 8.32x / 6.28x，几何均值 7.44x，精度与 memory check 全部 PASS。详见同工程 `PERFORMANCE_REPORT.md`。

**安全边界**（全机制共用）：

- 所有重写仅在"预测关键路径严格变短"（M2 还要求达到理论下界）时提交，否则保持原 tiling；
- 任一步失败（容量、收益、key、整数溢出）原子恢复尝试前状态；
- 无 case 名 / 完整 shape / 固定 q 白名单，准入全部由拓扑与资源关系决定；
- 不改 launch ABI、不新增 workspace、不在 Host 侧转置或改写输入、不改输出布局与精度标准。

**阅读路线**：性能评审读第 0/2/3 章；Host 开发读 4.2/5.2/6/7 章；Kernel 开发读 4.3 章；测试读第 9 章。

---

## 1. 符号表

| 符号 | 含义 | 代码对应 |
|---|---|---|
| `W` | 输出（dedx）的 W；因 `H=1`，Cube 的 M 轴 `M = Hi*Wi = W` | `runInfo_.dedx_w` |
| `Wo` | 源（dedy）的 W | `runInfo_.dedy_w` |
| `Kw` / `strideW` / `dilationW` | 卷积核宽 / W 步长 / W 膨胀 | `runInfo_.kernel_w / stride_w / dilation_w` |
| `Keff` | 有效核宽 `(Kw-1)*dilationW + 1` | 代码内 `kwDilation` |
| `bpPadLeft` / `bpPadRight` | W 两侧 backprop pad | `backprop_pad_l` / 推导值（见 4.1） |
| `expandedW` | 源点扩张宽度 `(Wo-1)*strideW + 1` | kernel 内展开 |
| `m0` / `n0` / `k0` | M / N / K 对齐粒度（16-bit 时 m0=16） | `tilingRunInfo_.m0/n0/k0` |
| `baseM` / `baseN` / `baseK` | L0 基本块尺寸 | `l0Params` |
| `tileW` / `tileM` | 单个 M task 承担的 W 长度，最终写入 `singleCoreM` | `coreParams.singleCoreM` |
| `mCnt` | M task 数 `ceil(W / tileW)` | kernel 由同一公式重算 |
| `q` | 目标 M 切分数。**仅为推导中间量，不下发**；kernel 只看 `singleCoreM` | `localWSplitQ_` |
| `P` | M 外并行工作量 `batch_n * real_g * ceil(cin_g/baseN)` | `parallelWork` |
| `C` | 物理核数 | `coreNum_` |
| `criticalWork` | 预测单核关键路径 `波次 rounds * 块数 tileWork` | `DynamicWSplitChoice` |
| `TPL_GM_TO_L1_LOCAL_W` | local-W 模板身份，值 5 | `loadB1Condition_` |

---

## 2. 背景与问题

### 2.1 目标 workload

D/H 及 Kd/Kh 均为 1 的 Conv3D 反卷积，唯一计算轴是输出 W。命名约定：`runInfo_.dedx_w` 即本文 `W`（待生成结果），`runInfo_.dedy_w` 即 `Wo`（源）。

### 2.2 问题一：HKWK 整 W 约束（M1 的动机）

长 W 无法整体放入 A1/L1 时，Host 选择 `TILING_HK_WK`，随后：

- `singleCoreM` 被设为整行 W，`baseM` 被限制到 256；
- W 不能产生额外核间任务，batch/group/channel 小时 blockDim 很小；
- `Kw` 被拆成多个细粒度 K 循环，重复发生地址计算、搬运与 Cube 启动；
- A1 按整行或 HKWK 子点组织，长 W 场景无法同时获得大 `baseM` 与良好核间并行。

### 2.3 问题二：既有 provider 的 M 分核不均衡（M2 的动机）

即使 kernel 已支持按 `singleCoreM` 划分 M，原始 tile 仍可能使任务波次与每任务内 `baseM` 循环数失衡。此前的 `SelectBalancedMSplit` 通过遍历多个 q 搜索 tile，能改善负载，但执行多轮 Host 搜索。

### 2.4 问题三：group=1 准入过窄（M1 扩展的动机）

早期 group=1 local-W 方案只面向"带 bias、`Kw=4 && strideW=2`"的目标形态，限制过强。本需求改为拓扑与资源约束驱动：

- group=1 BF16 支持 bias 存在或为空；
- 不再要求 `Kw=4`、`strideW=2`；
- 安全性由 effective-Kw、stride、padding、L1、tiling 状态和模板 key 等可证明条件保证。

### 2.5 非目标

- 不扩展到 D/H > 1 的通用 Conv3D；
- 不支持 NDHWC local-W provider；
- 不与 KernelSplit、Split-K、C04、full-load、vec-trans、量化 scale/offset 叠加；
- 不按 case 名、完整 shape 或固定 q 建白名单；
- 不改变算子数学定义、输出布局和精度标准。

---

## 3. 方案总览

### 3.1 运行时决策流程

```mermaid
flowchart TD
    A[Host tiling 入口] --> B{Knowledge bank 命中?}
    B -- 否 --> C{M1: TryJointLocalWSplit}
    C -- 成功 --> D[local-W payload<br/>loadB1=5 + 新模板 key]
    C -- 失败 --> E[原 inner-product tiling 流水]
    E --> F["SetSingleCoreInfo（HKWK 模式时内嵌 M3: ApplyDynamicWSplit）"]
    F --> G[SetTilingCondition]
    G --> H["M2: ApplyBalancedMSplit（闭式 q）"]
    H --> I[SetTilingData → 提交]
    B -- 是 --> J[保存 API 态 → 加载 bank 态]
    J --> K{从 API 态重算 M1}
    K -- 成功 --> D
    K -- 失败 --> L[完整恢复 bank 态]
    L --> M["M2: ApplyBalancedMSplitFromRepo"]
    M --> N["M3: ApplyDynamicWSplitFromRepo"]
    N --> O[bank payload（原样或重写后）]
```

两条运行时路径的本质区别：

1. **local-W（M1）**：Host 切换 tiling 语义和模板 key，Kernel 使用局部 A1 W 窗口——完整 provider 重算，不是打补丁；
2. **balanced-M / dynamic-W（M2/M3）**：保持原模板 key 与 kernel 数据流，仅调整 `singleCoreM` 与任务数——schedule-only 重写。

### 3.2 三机制选择关系

| | M1 local-W | M2 balanced-M | M3 dynamic-W |
|---|---|---|---|
| 前置 tiling 状态 | 初始为 `TILING_HK_WK` | 最终为 `NO_TILING_HWK` + `loadB1=TPL_GM_TO_L1` | 仍处于 `TILING_HK_WK` |
| 目标分支 | depthwise 无 bias；group=1 BF16 bias 可选 | origin g=1 带 bias；group-enlarge depthwise 无 bias | depthwise（groups>1，cinG=coutG=1） |
| tile 选择算法 | `SelectDynamicWSplit`（q 域搜索） | `SelectBalancedMSplit`（闭式单候选） | `SelectDynamicWSplit`（q 域搜索） |
| 提交条件 | 严格优于整 W + L1 合法 + key 匹配 | 达理论下界 + 严格改善 | 严格改善 |
| 优先级 | 最高（先尝试） | M1 失败后的同 key 重写 | M1 失败后的同 key 重写（仅 depthwise HKWK） |

### 3.3 通用安全原则

- **严格改善才提交**：任一候选的预测关键路径不优于当前值即放弃；
- **原子恢复**：所有可变 tiling 状态在尝试前快照，失败逐字段恢复；tilingData 本体在全部检查通过前不落盘（`SetTilingData` 是唯一提交点）；
- **fail closed**：零除、`uint64_t` 溢出等整数异常一律判候选失败，不影响原 tiling。

---

## 4. 机制 M1：local-W provider

### 4.1 准入条件（`IsJointLocalWSplitCapable`）

#### 4.1.1 公共准入

记：

```text
Keff       = (Kw - 1) * dilationW + 1
bpPadRight = W - ((Wo - 1) * strideW + 1) + Keff - 1 - bpPadLeft
```

以下条件必须**全部**成立：

| 类别 | 条件 |
|---|---|
| 维度拓扑 | `dedx_d = dedy_d = Kd = 1`，`dedx_h = dedy_h = Kh = 1` |
| D/H 属性 | `strideD = strideH = 1`，`dilationD = dilationH = 1`，D/H 两侧 backprop pad 均为 0 |
| W 基本条件 | `Kw > 1`，`strideW > 1`，`dilationW > 0`，`W > 1024`，`Wo > 0` |
| Load3D 值域 | `strideW <= 255`，`Keff <= 255`，`Keff >= strideW` |
| W padding | `bpPadLeft`、`bpPadRight` 均在 `[0, 255]` 且均严格小于 `Keff` |
| 格式 | out-backprop / filter / y 的 storage format 均为 NCDHW |
| 触发状态 | 初始 `tilingHkWkMode == TILING_HK_WK` |
| 互斥能力 | 未启用 C04、full-load、vec-trans、KernelSplit、Split-K |
| group 模式 | `groupConvMode == ORIGIN`，`kernelSplitMode == NO_SPLIT_KERNEL` |
| 量化/融合 | 无 scale，`offsetX == 0` |
| Cube block | `blockSize_ == 16` |
| 动态收益 | `SelectDynamicWSplit` 必须找到严格优于整 W 的 tile |
| 容量与 key | local-W A1/B1/bias 容量合法；最终 B2 为 transpose+reverse 或 reverse-only；最终 LoadB1 为 local-W |

两个关键设计说明：

- **`Keff >= strideW` + pad < Keff** 共同保证：任何非空 basic M block 至少与一个真实 Wo 源点相交（不会出现空窗口）；
- **`output_padding` 无独立白名单**：它通过最终 `W` 和 `bpPadRight` 的关系间接参与准入。

#### 4.1.2 两条业务分支（满足其一）

| 分支 | 条件 | bias |
|---|---|---|
| **depthwise 兼容** | `groups > 1`，`real_g = groups`，`dedx_cin = dedy_cout = groups`，`dedx_cin_g = dedy_cout_g = 1` | 必须为空 |
| **group=1 BF16（新增能力）** | `groups = real_g = enlarge = 1`，`dedx_cin_g = dedx_cin`，`dedy_cout_g = dedy_cout`，x/filter/y 均为 BF16，`dilationW = 1` | **可选**（存在或为空） |

group=1 分支的 bias 语义：

- 准入只检查**计算三张量**为 BF16（`isBf16`），不读 bias 是否存在；
- bias 的存在性只影响三处：Host L1 容量中的 bias 空间、tiling 中的 `isBiasFullLoad`、Kernel 运行时是否绑定 bias GM 并执行加 bias；
- 注意边界：这是 M1 的 group=1 分支；M2 的 origin 分支（见 5.4）**当前仍要求 bias 存在**，两者不要混淆。

#### 4.1.3 W 参数关系（group=1，`dilationW=1` 时化简）

```text
2 <= strideW <= Kw <= 255
0 <= bpPadLeft  < Kw
0 <= bpPadRight < Kw
```

代码中不存在 `Kw==4` 或 `strideW==2` 判断；`(4,2)` 只是众多合法组合之一。

#### 4.1.4 回退原则

- 静态准入不满足：不尝试新方案，走原流水；
- 动态收益不足、L1 不合法、B2/key 不匹配或任一整数计算失败：恢复尝试前状态；
- bank 场景 local-W 失败：恢复完整 bank payload，再尝试同模板内的 M2/M3 重写（见第 7 章）。

### 4.2 Host：联合重算（`TryJointLocalWSplit`）

#### 4.2.1 思路

不在旧 HKWK payload 上打补丁，而是**完整构造一个新 provider**：

```text
tilingHkWkMode = NO_TILING_HWK          # 退出运行时 HKWK
lenHkWkC0      = Kh * Kw * K0           # 完整 Kw 进 K
kValue         = dedy_cout1_g * lenHkWkC0
enableSplitK    = false
useUbAccumForSplitK = false
initOutputFlag  = 0
```

随后按普通 `NO_TILING_HWK` 流水重算 L0/L1/core。初始 L0 候选：`baseM = 1024`（`MAX_BASE_MN`），`baseN = n0`，`baseK = k0`，再经既有 `AdjustBaseMNK`、L1 step 计算与 legal protection。

#### 4.2.2 伪代码

```text
function TryJointLocalWSplit():
    if not IsJointLocalWSplitCapable(): return false

    snapshot 所有可变 tiling 状态            # tilingRunInfo_/loadB1/B2/... 
    enableLocalWSplit = true
    HKWK 状态 → NO_TILING_HWK（完整 Kh*Kw 进 K），关 Split-K
    (void)CalcKSegment()                    # 保持与通用 API 路径一致的状态迁移

    l0 = InitBaseMNK()                      # baseM=1024, baseN=n0, baseK=k0
    if l0 invalid: restore; return false

    P = batch * realGroup * ceil(cinG / l0.baseN)
    if not chooseTile(l0.baseM): restore; return false
        # chooseTile: SelectDynamicWSplit(W, baseM, m0, P, C)
        #            且 GetLocalWSplitL1Width(baseM) != 0

    l1 = InitL1Params(l0); SetSingleCoreInfo(core, l0); CalStepK(l1, l0)
    if L1 invalid: LegalProtection(l1, l0)
    if still invalid: restore; return false

    if baseM changed:                       # legal protection 收缩过基本块
        re-chooseTile + 重算 core/stepK     # 用新 baseM 重选 tile，保持 payload 一致
        if invalid: restore; return false

    SetTilingCondition(core, l1, l0)
    if loadB1 != LOCAL_W or B2 未注册: restore; return false

    SetTilingData(core, l1, l0)             # 唯一提交点
    return true
```

要点：

- `SetSingleCoreInfoCore` 的 local-W 分支：`singleCoreCin = baseN`，`singleCoreM = tileW`；防御性地，若 `tileW < baseM` 则把 `baseM` 收缩到 `align_up(tileW, m0)`；
- 失败路径统一走入口处建立的 restore lambda，逐字段还原快照（含 `enableLocalWSplit_` 等 q/tile 状态）。

#### 4.2.3 L1 容量模型（local-W 专属）

```text
localL1WMax = baseM + Keff - 1                     # A1 局部窗口上界
coutNum     = max(stepKa * baseK / (Kh * Kw), 1)   # 当前 K step 覆盖的通道数
a1PixelNum  = localL1WMax * coutNum
aL1Size     = a1PixelNum * dtypeByteL0a * al1Pbuffer
L1Used      = aL1Size + CalcBL1Size(...) + biasSize + scaleSize
             < platformL1
```

- `biasSize`：有 bias 时按 64B 对齐计入（kernel 侧 InitBiasTque 按 64B 分配），无 bias 时为 0；
- `scaleSize`：准入已禁止 scale，恒为 0。

#### 4.2.4 最终 payload

```text
singleCoreM   = tileW
mCnt          = ceil(W / tileW)                  # kernel 侧同公式重算
singleCoreCin = baseN
blockDim      = min(batch * realGroup * mCnt * nCnt, physicalCoreNum)
loadB1        = TPL_GM_TO_L1_LOCAL_W (5)
B2            = transpose+reverse 或 reverse-only
```

### 4.3 Kernel：局部 A1 窗口

#### 4.3.1 每个 basic M block 的窗口推导（`UpdateLocalWLoadInfo`）

对当前 basic M block 记：

```text
globalMStart = curMStart + curMIdx * baseM       # 本 block 在 W 轴上的起点
baseUseM     = 本 block 真实 M（尾块可小于 baseM）
```

它需要的 expanded-W 半开区间：

```text
needStart = globalMStart - bpPadLeft
needEnd   = globalMStart + baseUseM - bpPadLeft + Keff - 1
```

裁剪到真实源域并映射回 Wo 下标：

```text
clippedStart = max(needStart, 0)
clippedEnd   = min(needEnd, expandedW)
firstWo      = ceil(clippedStart / strideW)
lastWo       = ceil(clippedEnd / strideW)        # exclusive
realWo       = lastWo - firstWo
```

（另有防御性钳位：`firstWo <= wo-1`、`lastWo <= wo`、`lastWo >= firstWo+1`，保证至少一个源点。）

局部坐标：

```text
expandedOrigin = firstWo * strideW               # 本窗口在 expanded-W 上的锚点
localL1W       = (realWo - 1) * strideW + 1      # A1 内真实数据宽度
localPadLeft   = max(expandedOrigin - needStart, 0)
localPadRight  = max(needEnd - expandedOrigin - localL1W, 0)
```

**不变量**：`localL1W + localPadLeft + localPadRight <= baseUseM + Keff - 1 <= baseM + Keff - 1`，与 Host 容量模型一致。

```text
expanded-W 轴（源坐标系）
0 ────────────────── firstWo ──── ... ──── lastWo ────────────── expandedW
                       └──── GM 实际加载的源点 [firstWo, lastWo) ────┘

A1 局部行（L1 坐标系，mStartPt = 0）
┌───────────┬────────────────────────────┬───────────┐
│ localPadLeft │   localL1W（真实数据）     │ localPadRight │
└───────────┴────────────────────────────┴───────────┘
              总宽 ≤ baseM + Keff - 1
```

#### 4.3.2 算例

设 `Wo=1000, strideW=2, Kw=3`（`Keff=3`），`bpPadLeft=1, W=2000`，`baseM=256`。
校验：`bpPadRight = 2000 - 1999 + 2 - 1 = 2 < Keff`，合法；`expandedW = 1999`；`tileW=256 → mCnt=8`。

**头部块**（task 0：`globalMStart=0, baseUseM=256`）：

| 量 | 计算 | 值 |
|---|---|---:|
| needStart / needEnd | `0-1` / `0+256-1+2` | -1 / 257 |
| clipped 区间 | `[-1,257] → [0,257]` | [0, 257] |
| firstWo / lastWo | `ceil(0/2)` / `ceil(257/2)` | 0 / 129 |
| realWo / localL1W | `129-0` / `(129-1)*2+1` | 129 / 257 |
| localPadLeft / Right | `0-(-1)` / `257-0-257` | 1 / 0 |

A1 行宽 = `1 + 257 + 0 = 258 = baseM + Keff - 1`（上限恰好取等）；GM 加载源点 `[0, 129)`。

**尾部块**（task 7：`globalMStart=1792, baseUseM=208`）：

| 量 | 计算 | 值 |
|---|---|---:|
| needStart / needEnd | `1792-1` / `1792+208-1+2` | 1791 / 2001 |
| clippedEnd | `min(2001, 1999)` | 1999 |
| firstWo / lastWo | `ceil(1791/2)` / `ceil(1999/2)` | 896 / 1000 |
| realWo / localL1W | `1000-896` / `(104-1)*2+1` | 104 / 207 |
| localPadLeft / Right | `1792-1791` / `2001-1792-207` | 1 / 2 |

A1 行宽 = `1 + 207 + 2 = 210 = baseUseM + Keff - 1`（上限取等）；GM 只加载源点 `[896, 1000)`，W 偏移 = 原偏移 + `localWoStart=896`。

可以看到：头部块的 `localPadLeft` 来自 `bpPadLeft`，尾部块的 `localPadRight` 来自源域右边界裁剪，中间块两者通常为 0 或 1。

#### 4.3.3 GM → A1 搬运局部化（`conv_bp_sub_func_load_gm_to_l1a.h`）

| 参数 | local-W 取值 | 原语义 |
|---|---|---|
| `load3d.padLeft / padRight` | `localPadLeft_ / localPadRight_` | 全局 bp pad |
| `load3d.padTop` | 0 | - |
| `load3d.mStartPt` | 0 | 可能非 0 |
| `loadToA1HLoop` | 1 | 可能多行 |
| `out2A1DstAddrOffset` | 0 | 按行偏移 |
| `woExpand` | `localL1W_` | 整行 expanded W |
| GM W 起点 | DN2NZ：`woOffset += localWoStart_`；ND2NZ：`woOffset = localWoStart_ * cout` | 全局 0 基 |

GM 的全局行 stride 不变；first / middle / tail tile 使用相同局部 L1 坐标，不改变输出地址和所有权。

#### 4.3.4 计算入口、K 语义与 bias

- local-W 的 `singleShapeK` 与普通 `TPL_GM_TO_L1` 相同，包含完整 `Cout * Kh * Kw`（`conv3d_dx_rowc_block.h` 中 `TPL_GM_TO_L1_LOCAL_W` 与 `TPL_GM_TO_L1` 同支）；
- 计算入口复用 `ComputeForNoTilingHWk`，不再进入逐 HK/WK 的 `ComputeForTilingHkWk`；
- **A1 buffer 按最坏情况分配**（与 Host 模型一致）：`(baseM + Keff - 1) * channelsInCurrentKStep * sizeof(A)`；每块实际加载宽度是动态的 `localL1W_`；
- bias 走既有运行时判空分支：指针非空 → bias-aware IterateAll；为空 → no-bias IterateAll。W tile 只改变输出区间所有权，每个输出元素仍由唯一 task 写回，bias 在该元素完成 reduction 后只应用一次，不因 halo / K step / tile 边界重复。

#### 4.3.5 API 与资源变化

- 不引入新 Ascend C intrinsic，不改接口签名；复用现有队列初始化、GM→A1 DataCopy、Load3D/FMatrix、Cube 计算、Fixpipe 写回链路；
- kernel context 新增 4 个标量：`localWoStart_`、`localL1W_`、`localPadLeft_`、`localPadRight_`；
- 不新增 UB buffer、不新增 workspace、不改输出 tensor 布局。

---

## 5. 机制 M2：balanced-M 单次闭式 q（`SelectBalancedMSplit`）

### 5.1 代价模型

当前 tiling 的预测关键路径：

```text
currentCritical = ceil(P * ceil(W / currentTileM) / C)   # 波次 rounds
                 * ceil(currentTileM / baseM)             # 每任务的 baseM 块数
```

其中 `P = batch_n * real_g * ceil(nValue / singleCoreCin)`，`C = physicalCoreNum`。

### 5.2 闭式计算（替代 `for q=1..qLimit` 搜索）

```text
输入: W, baseM, m0, P, C, currentTileM

qLimit   = min(ceil(W / baseM), C)            # q 域上界；< 2 直接放弃
qWave    = min(qLimit, max(1, C / P))         # 目标：一波内打满核
waveTile = align_up(ceil(W / qWave), m0)
waveWork = ceil(waveTile / baseM)             # 把产生相同块数的 q 压缩为同一容量
qTarget  = clamp(ceil(W / (waveWork * baseM)), 1, qLimit)

tileM    = align_up(ceil(W / qTarget), m0)
candidate = ceil(P * ceil(W / tileM) / C) * ceil(tileM / baseM)
lowerBound = ceil(P * ceil(W / baseM) / C)    # 理论下界：全部按 baseM 切
```

提交条件（全部满足才改写）：

```text
qLimit >= 2
baseM <= tileM < W
candidate == lowerBound          # 达到理论下界
candidate < currentCritical      # 且严格优于当前
```

**设计意图**：`qTarget` 同时依赖 `W`、`baseM`、`m0`、`P`、`C`，是输入相关的，不是固定常量；`waveWork` 把所有产生相同 `ceil(tileM/baseM)` 的 q 压缩为同一计算容量，`qTarget` 再选出达到该容量所需的最小切分数——因此只需评估**一个**候选即可替代全搜索。

### 5.3 算例（全部经代码公式手算验证）

| W | baseM | m0 | P | C | qTarget | tileM | 结果 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 7202 | 256 | 16 | 1 | 36 | 29 | 256 | 提交：critical 29→1，恰达下界 1（单波 29 任务 < 36 核） |
| 3603 | 256 | 16 | 1 | 36 | 15 | 256 | 提交；q 随 W 变化 |
| 7202 | 256 | 16 | 2 | 36 | 15 | 496 | 提交：P 翻倍后单块容量需 2×256，q 减半；q 随 P 变化 |
| 28830 | 1024 | 16 | 48 | 36 | 1 | 28832 | 不提交：`tileM >= W`，保持原 payload |

### 5.4 准入（`IsBalancedMSplitCapable`）与接线

公共条件：严格 1-D（D/H/Kd/Kh=1，D/H stride/dilation=1，D/H pad=0）、`W>0`、三张量 NCDHW、`tilingHkWkMode == NO_TILING_HWK`、`loadB1Condition == TPL_GM_TO_L1`、未启用 C04/full-load/vec-trans/KernelSplit/Split-K、无 scale、`offsetX==0`。

只接受两个既有模板身份：

| 分支 | 附加条件 |
|---|---|
| origin group=1 bias | `groupConvMode=origin`，B2=transpose+reverse，`groups=real_g=enlarge=1`，**必须有 bias** |
| group-enlarge depthwise | `groupConvMode=enlarge`，B2=reverse-only，`groups>1`，`real_g<groups`，`real_g*enlarge=groups`，`Cin=Cout=groups`，组内通道=enlarge，无 bias |

接线差异：

- 普通 API tiling / small-shape：只改 `coreParams.singleCoreM`，随后 `SetTilingData` 按最终 M task 数重算 `coreNum`；
- bank tiling：改 `tilingData.singleCoreM` 并显式 `set_coreNum(min(P*mCnt, C))`；
- `baseM/baseN/baseK/stepKa/stepKb` 与模板 key 均不变。

---

## 6. 机制 M3：dynamic-W schedule 重写

M3 是 M1 的前身，作为 depthwise 场景的兜底保留，触发面比 M1 窄：

- **对象**：depthwise（`groups>1`，`real_g=groups`，`Cin=Cout=groups`，`cinG=coutG=1`）且仍处于 `TILING_HK_WK` 的既有 provider；
- **API 路径**：`SetSingleCoreInfoCore` 在 HKWK 模式下调用 `ApplyDynamicWSplit`，用 `SelectDynamicWSplit` 在 `q ∈ [1, min(ceil(W/baseM), C)]` 域内搜索，仅当预测关键路径严格改善时改写 `singleCoreM`；
- **bank 路径**：`ApplyDynamicWSplitFromRepo` 额外校验 bank payload 身份（origin/basic/no-split/HKWK、`singleCoreM==W`、`baseM<=256`、单组单 batch 单 Din 等）后，改写 `singleCoreM` 并重算 `coreNum`；
- **与 M1 的关系**：M1 优先尝试且语义互斥；M1 成功时不会进入 M3。M1 失败（如 L1 放不下）时，M3 仍可提供低风险的 schedule 级改善。

`SelectDynamicWSplit` 搜索要点（M1 与 M3 共用）：q=1 即整 W 任务作为基准；候选要求 `baseM <= tileW < W`；只有 `criticalWork` 严格更小才接受。

---

## 7. Knowledge bank 一致性与状态管理

### 7.1 bank 命中后的处理（`GetTilingFromRepo`）

bank 的旧 key 不能与 local-W 的新 L1/baseM 字段拼接。处理时序：

```text
1. 保存 bank 加载前的 API 状态
2. 加载 bank payload，保存完整 bank 状态
3. 恢复 API 状态，尝试完整 local-W 重算（TryJointLocalWSplit）
4. 成功 → 直接提交 local-W
5. 失败 → 完整恢复 bank 状态，只执行不改变模板语义的
   ApplyBalancedMSplitFromRepo → ApplyDynamicWSplitFromRepo
```

fromRepo 版本在公共准入之外还校验 bank payload 自身身份（key 字段、组关系、`coreNum<=C` 等），不匹配则原样保留 bank payload。

### 7.2 对象复用（`Reset()`）

`Reset()` 同时清理 `isGetTilingFromRepo`、`enableLocalWSplit_`、`localWSplitQ_`、`localWSplitTileW_`，避免 tiling 对象跨 case 复用时，上一个 case 的 bank 命中或 local-W 状态抑制 / 污染下一个 case 的正常 API tiling。

---

## 8. 修改文件清单（分支相对 master，共 9 个文件）

| 文件 | 侧别 | 修改内容 |
|---|---|---|
| `conv3d_backprop_input_v2_inner_product_tiling.cpp` | Host | checked 整数工具；`SelectDynamicWSplit`/`SelectBalancedMSplit`；local-W 能力门与联合重算；group=1 BF16 可选 bias 准入；L1 局部窗口模型；bank 双路径回退；M2/M3 接线 |
| `conv3d_backprop_input_v2_inner_product_tiling.h` | Host | M1/M2/M3 方法声明；`enableLocalWSplit_`、q/tileW 状态字段 |
| `conv3d_backprop_input_v2_small_shape_tiling.cpp` | Host | small-shape tiling 完成后接入 M2 重写 |
| `conv3d_dx_rowc_block.h` | Kernel | `TPL_GM_TO_L1_LOCAL_W` 视为完整 HKWK 的 K 语义（与 `TPL_GM_TO_L1` 同支），复用 RowC basic-block 调度 |
| `conv3d_bp_func_arch35.h` | Kernel | `UpdateLocalWLoadInfo`（局部窗口推导）；A1 bytes 局部模型；路由到 `ComputeForNoTilingHWk` |
| `conv3d_bp_impl_base.h` | Kernel | kernel context 新增 4 个 local-W 标量字段 |
| `conv_bp_sub_func_load_gm_to_l1a.h` | Kernel | local-W pad、A1 extent、DN2NZ/ND2NZ 的 GM W 起点适配 |
| `conv3d_backprop_input_v2_arch35_tiling_key.h` | Kernel key | `Conv3DBackpropInputV2` 声明并注册 `TPL_GM_TO_L1_LOCAL_W=5` 的两个 B2 组合 |
| `conv3d_transpose_v2_arch35_tiling_key.h` | Kernel key | `Conv3DTransposeV2` 同步注册 |

**模板 key 注册组合**（两个算子一致）：

| B2 模式 | KernelSplit | GroupMode | Basic | LoadB1 |
|---|---|---|---|---|
| transpose+reverse | none | origin | true | local-W=5 |
| reverse-only | none | origin | true | local-W=5 |

launch 参数与 tiling data ABI 不变；局部 W 信息在每个 basic M block 开始时由现有 tiling 字段动态计算。

**边界说明**：`ExtendConvTranspose` 继承该 Host tiling 类，可能经过共用逻辑，但本分支未修改其模板 key 注册文件，也未纳入验收集，不作为本需求声明的交付接口。

---

## 9. 测试设计

### 9.1 分层

| 层级 | 目标 | 主要观测项 |
|---|---|---|
| Host 选择函数单测 | q、tile、收益模型、整数边界 | enabled、q、tileW、mCnt、criticalWork |
| Host tiling 白盒 | 准入、回退、payload、key | tilingKey、singleCoreM、baseM/N/K、stepKa/Kb、coreNum、L1 占用 |
| Kernel 定向 | 局部窗口与边界地址 | first/middle/tail 输出、GM/L1 越界、bias 次数 |
| TTK 功能测试 | 端到端精度与内存 | precision、memory、runtime、binary match |
| A/B 性能测试 | 收益与非目标回归 | bin_perf_us、key、blockDim、逐 case speedup |

### 9.2 Host 准入覆盖（单因子变化矩阵）

以一个稳定产生 local-W 收益的 BF16/NCDHW、group=1、长 W 基础 case 为中心：

1. **bias**：同 shape 分别传合法 bias 和 null，均应准入 M1 group=1 分支；非法 bias 由算子公共校验拦截；
2. **W 参数正例**：`(Kw,strideW)` 覆盖 `(4,2)`、`(6,3)`、`(8,4)`、`(12,2)`，证明无固定 4/2 白名单；
3. **W 参数反例**：`Kw=1`、`strideW=1`、`strideW>Keff`、`strideW=256`、`Keff=256` 回退；
4. **W 长度边界**：`W=1024` 不准入；`W=1025` 仅在动态收益与容量检查同时通过时准入；
5. **padding**：左右 0 / 中间合法值 / `Keff-1` 为正例；负值、等于 `Keff`、大于 255 为反例；
6. **output padding**：多个取值使 `bpPadRight` 分别落在合法区间与非法边界，验证间接约束；
7. **dtype**：group=1 的 BF16 正例；FP16/FP32/8-bit 不得误入 group=1 分支；
8. **格式与维度**：NDHWC、D>1、H>1、Kd>1、Kh>1 分别回退；
9. **互斥状态**：C04、full-load、vec-trans、KernelSplit、Split-K、scale、`offsetX!=0` 分别回退；
10. **depthwise 兼容**：FP16/BF16、groups=Cin=Cout、无 bias 保持准入；带 bias 或非 depthwise 通道关系回退。

### 9.3 balanced-M 闭式 q 单测

建议把整数模型拆为纯函数直接单测：

- 固定 W/baseM 改 P → q 变化；固定 W/P 改 C → q 变化；改 W 至少得到两个不同 `qTarget`（证明非常量）；
- 边界：`qLimit<2`、`tileM<baseM`、`tileM>=W` 返回 disabled；
- 提交语义：candidate 与 current 持平不提交；严格改善但未达 lowerBound 不提交；等于 lowerBound 且严格改善才提交；
- fail closed：零输入、ceil-align 上溢、乘法上溢；
- 确定性模型样例直接复用 5.3 算例表；
- 对旧搜索实现建离线 oracle：代表性规格集上比较闭式与全搜索的最终 payload，闭式允许"不改写"，但不得产生比当前 payload 更差的预测关键路径。

### 9.4 payload 与回退

local-W 正例检查：

```text
tilingHkWkMode = NO_TILING_HWK
loadB1Condition = 5
tilingKey ∈ {local-W transpose+reverse, local-W reverse-only}
singleCoreM = aligned tileW
mCnt = ceil(W / singleCoreM)
baseM <= 1024
L1Used < platformL1
blockDim = min(totalTasks, physicalCoreNum)
```

M2 正例检查：key、baseM/N/K、stepKa/Kb 均不变，仅 `singleCoreM` 与相应 `coreNum` 变化。

回退测试：保存尝试前 payload，验证以下失败后 key/payload 逐字节不变——local-W 动态收益不足；L1 首次不合法且 legal protection 仍失败；legal protection 改 baseM 后重选 tile 失败；最终 B2 模式未注册；bank local-W 重算失败。

对象复用：同一 tiling 对象连续处理"bank 命中 case → 普通 case → local-W case"，验证 `Reset()` 无状态串扰。

### 9.5 Kernel 边界与精度

围绕每个 M task 内的 basic block 组合因子：task 位置（first/middle/last）× 尾块（完整 `baseM` / 不足）× `W%tileW`（0、1、m0-1、m0+1）× 左右 pad（0、非零、`Keff-1`）× 多组 `(Kw,strideW)` × bias on/off × DN2NZ/ND2NZ。

每用例验证：

1. `[0,W)` 输出完整覆盖且 task 间无重叠；
2. local GM 区间始终在 `[0,Wo)` 内；
3. `localL1W <= baseM+Keff-1`；
4. first/last block 的局部 padding 与 golden 一致；
5. 每个输出元素完成完整 Kw reduction；
6. bias 存在时每输出只加一次，无 bias 时不访问 bias GM；
7. memory check 无 GM/L1 越界。

### 9.6 端到端与性能

1. 复用现有 48 条 `Conv3DTransposeV2` 冻结 CSV 全量复放（输入/Golden/设备/二进制加载方式一致）；
2. 现有 5 条 group=1+bias local-W 目标 case 各生成同 shape no-bias 对偶用例；
3. 追加至少 3 组非 `Kw=4/strideW=2` 的 group=1 BF16 正例及单因子反例；
4. 保留 depthwise/no-bias、balanced-M、group-enlarge 与不支持规格作为回归集；
5. A/B 记录每 case 的 tiling key、完整 payload、blockDim、precision、memory、`bin_perf_us`，按 testcase_name 配对；同设备、同 CSV、同预生成输入/Golden、串行采集、完整预跑后正式计时；
6. 报告逐 case speedup、总耗时比、几何平均、最差回退与全部低于 1.0x 的 case，不得只报总耗时；
7. 闭式 q 版本与搜索 q 版本对比最终 payload，确认目标用例分 M 状态不变或满足新的严格提交条件。

> 当前分支差异不含上述新增测试代码，用例作为合入前补充项；本文档生成过程未执行编译或上板验证。

---

## 10. 支持规格汇总

| 项目 | 支持范围 |
|---|---|
| 交付算子 | `Conv3DTransposeV2`；`Conv3DBackpropInputV2` key 已同步注册、共用实现 |
| 平台 | `DAV_3510`，当前验收平台 Ascend 950 |
| 格式 | A、B、Y 均为 NCDHW |
| M1 group=1 dtype | x/filter/y = BF16；bias 可空，存在时遵循算子原有 dtype/shape 约束（当前目标用例为 FP32 bias） |
| M1 depthwise dtype | 16-bit Cube block（`blockSize_==16`，FP16/BF16），无 bias |
| M2 dtype | 不新增能力，继承已选 basic key 的 dtype 支持；origin 分支当前仍要求 bias，enlarge 分支要求无 bias |
| 形状 | 严格 1-D（D=H=Kd=Kh=1），M1 另要求 `W>1024` |
| W 参数（M1 group=1） | `2 <= strideW <= Kw <= 255`，`0 <= 左右 pad < Kw`（代码无 `Kw=4/strideW=2` 判断） |
| Host 技术路线 | 复用现有 SIMD/Cube、MemBase、RowC；不切换 Blaze/RegBase |
| 不支持 | NDHWC、D/H>1、量化 scale/offset、C04/full-load/vec-trans/KernelSplit/Split-K 叠加、case/shape/固定 q 白名单 |
