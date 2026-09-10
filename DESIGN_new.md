# Conv3DTransposeV2 1-D Split-M / Local-W 设计文档

| 项目 | 内容 |
|---|---|
| 代码真源 | `/home/hexinhui/ops-nn`，分支 `1d_splitM`，HEAD `f5de30d9b`（基线 `master@8c8cebbd0`） |
| 平台 / 算子 | Ascend 950（`DAV_3510`）；`Conv3DTransposeV2`（共用 `Conv3DBackpropInputV2` arch35 底座） |

记号：`W` = 输出宽（`dedx_w`），`Wo` = 源宽（`dedy_w`），`Keff = (Kw-1)*dilationW + 1`。目标 workload 为退化为 1-D 的反卷积：`D=H=Kd=Kh=1`，Cube 的 M 轴即 W 轴。

## 1. 问题

1. **HKWK 整 W 约束**：长 W 放不进 L1 时 Host 选 `TILING_HK_WK`，`singleCoreM`=整行 W、`baseM`≤256。后果：W 无法核间并行（小 batch/group 时 blockDim 极小）、`Kw` 被拆成细粒度 K 循环（地址计算/搬运/Cube 启动重复）、A1 按整行组织导致 `baseM` 与并行度不可兼得。
2. **M 分核不均衡**：kernel 已支持按 `singleCoreM` 切 M，但旧 `SelectBalancedMSplit` 靠遍历多个 q 搜索 tile，多轮 Host 开销。
3. **group=1 准入过窄**：早期方案只收"带 bias、`Kw=4 && strideW=2`"，限制过强。

## 2. 方案总览

三个机制，优先级 M1 > M2 > M3：

| 机制 | 一句话描述 | 改动范围 | 换 key？ |
|---|---|---|---|
| **M1 local-W provider** | A1 只加载局部 W 窗口+halo，退出 HKWK，完整 Kw 合入 K | tiling 语义 + kernel 模板 | 是（`loadB1=5`） |
| **M2 balanced-M** | 闭式公式一次算出最优 M 切分数，重写 `singleCoreM` | 仅 `singleCoreM` | 否 |
| **M3 dynamic-W** | depthwise HKWK 的 W 任务切分（M1 前身，兜底保留） | 仅 `singleCoreM` | 否 |

```mermaid
flowchart TD
    A[Host tiling 入口] --> B{bank 命中?}
    B -- 否 --> C{M1: TryJointLocalWSplit}
    C -- 成功 --> D[local-W payload<br/>loadB1=5 + 新 key]
    C -- 失败 --> E[原 inner-product tiling<br/>（HKWK 内嵌 M3）]
    E --> F[M2: ApplyBalancedMSplit] --> G[提交]
    B -- 是 --> H[从 API 态重算 M1]
    H -- 成功 --> D
    H -- 失败 --> I[恢复 bank 态<br/>+ M2/M3 同 key 重写] --> G
```

**通用安全原则**：所有重写仅在预测关键路径严格变短（M2 还要求达理论下界）时提交；任一步失败原子恢复原状态；无 case/shape/固定 q 白名单；不改 launch ABI、不新增 workspace、不改输出布局与精度。

## 3. M1：local-W provider

### 3.1 思路

不在旧 HKWK payload 上打补丁，而是**完整重算一个新 provider**：

- `tilingHkWkMode` 改为 `NO_TILING_HWK`，完整 `Kh*Kw` 合入 K 轴（消除逐 WK 细粒度循环）；
- `baseM` 提升到 1024（HKWK 上限 256）；
- **A1 局部窗口**：每个 basic M block 只加载 `baseM + Keff - 1` 宽的窗口，长 W 不再受 L1 约束，W 切成 `ceil(W/tileW)` 个核间任务。

**准入要点**（`IsJointLocalWSplitCapable`，全部由拓扑/资源关系决定）：

- 严格 1-D（D/H/Kd/Kh=1），三张量 NCDHW，初始模式为 `TILING_HK_WK`，`W > 1024`；
- `Kw>1, strideW>1, strideW<=Keff<=255`，左右 backprop pad ∈ [0, Keff)——保证每个非空 M block 至少与一个真实源点相交；
- 互斥：无 C04/full-load/vec-trans/KernelSplit/Split-K/scale/offsetX；
- 两条业务分支：**depthwise**（groups>1、Cin=Cout=groups、无 bias）或 **group=1 BF16**（bias 可选，不要求 `Kw=4/strideW=2`，`dilationW=1` 下即 `2<=strideW<=Kw<=255`）。

### 3.2 Host 伪代码

```text
function TryJointLocalWSplit():
    if not IsJointLocalWSplitCapable(): return false
    snapshot 可变 tiling 状态

    enableLocalWSplit = true
    HKWK → NO_TILING_HWK（完整 Kw 进 K），关 Split-K
    l0 = InitBaseMNK()                        # baseM=1024, baseN=n0, baseK=k0
    P = batch * realGroup * ceil(cinG / baseN)

    tileW = SelectDynamicWSplit(W, baseM, m0, P, coreNum)   # 无严格收益则失败
    l1/core/stepK 按新模型重算
    if L1 超限: LegalProtection 收缩 baseM → 用新 baseM 重选 tileW 重算

    SetTilingCondition()
    if loadB1 != LOCAL_W 或 B2 未注册: restore; return false

    SetTilingData()                           # 唯一提交点
    # singleCoreM=tileW, loadB1=5, blockDim=min(P*mCnt*nCnt, C)
```

L1 容量按局部窗口估算：`A1 = (baseM + Keff - 1) * coutNum * dtype字节 * pbuffer`，加上 B1 与（可选的 64B 对齐）bias 后须小于平台 L1。

### 3.3 Kernel：局部窗口推导

每个 basic M block 开始时（`UpdateLocalWLoadInfo`）计算本块所需的源区间，映射为 A1 局部坐标：

```text
needStart = globalMStart - bpPadLeft
needEnd   = globalMStart + baseUseM - bpPadLeft + Keff - 1
[firstWo, lastWo) = 把 [needStart, needEnd) 裁剪到 [0, expandedW) 后映射回源下标

localL1W     = (lastWo - firstWo - 1) * strideW + 1   # A1 内真实数据宽
localPadLeft = firstWo*strideW - needStart            # 左侧补零
localPadRight = needEnd - firstWo*strideW - localL1W  # 右侧补零
# 不变量: localL1W + 左右 pad <= baseM + Keff - 1（与 Host 容量模型一致）
```

搬运参数随之局部化：`padLeft/padRight` 用局部值、`mStartPt=0`、GM W 起点加 `localWoStart`（DN2NZ/ND2NZ 同理），`woExpand = localL1W`。计算入口复用 `ComputeForNoTilingHWk`，`singleShapeK` 含完整 `Cout*Kh*Kw`；bias 走既有运行时判空分支，每输出元素只加一次。

新增模板身份 `TPL_GM_TO_L1_LOCAL_W = 5`，两个 B2 组合（transpose+reverse / reverse-only）同时注册到 `Conv3DBackpropInputV2` 与 `Conv3DTransposeV2`；ABI 不变。

## 4. M2：balanced-M 单次闭式 q

### 4.1 思路

代价模型：`criticalWork = 波次 × 每任务块数 = ceil(P*mCnt/C) * ceil(tileM/baseM)`。旧实现遍历 q 搜索；闭式方案一次算出输入相关的 `qTarget`：

```text
qWave    = min(qLimit, max(1, C / P))            # 目标一波打满核
waveTile = align_up(ceil(W / qWave), m0)
waveWork = ceil(waveTile / baseM)                 # 相同块数的 q 压缩为同一容量
qTarget  = clamp(ceil(W / (waveWork * baseM)), 1, qLimit)

tileM     = align_up(ceil(W / qTarget), m0)
candidate = ceil(P * ceil(W/tileM) / C) * ceil(tileM / baseM)
lowerBound = ceil(P * ceil(W/baseM) / C)          # 理论下界
```

**提交条件**（全部满足才改写 `singleCoreM`，否则保持原 payload）：

```text
qLimit >= 2；baseM <= tileM < W；
candidate == lowerBound（达下界）且 candidate < currentCritical（严格改善）
```

### 4.2 接线

准入面向两个既有 basic key：origin group=1 带 bias（transpose+reverse）、group-enlarge depthwise 无 bias（reverse-only）；公共条件为严格 1-D + NCDHW + `NO_TILING_HWK` + `loadB1=TPL_GM_TO_L1` + 无互斥能力。API/small-shape 路径只改 `coreParams.singleCoreM`；bank 路径改 `tilingData.singleCoreM` 并重算 `coreNum`。baseM/N/K、stepK 与 key 均不变。

## 5. M3：dynamic-W 兜底

M1 的前身，保留给 depthwise + 仍处 `TILING_HK_WK` 的场景。`SetSingleCoreInfoCore` 在 HKWK 模式下调用 `SelectDynamicWSplit`（q 域搜索，严格改善才改写）；bank 路径额外校验 payload 身份后同样只改 `singleCoreM`。M1 成功时不会进入 M3；M1 失败（如 L1 放不下）时 M3 仍提供 schedule 级改善。

## 6. bank 一致性与状态管理

bank 命中后**不把旧 key 与 local-W 字段拼接**：先保存 API 态 → 加载并保存 bank 态 → 恢复 API 态重算 M1 → 成功提交，失败则完整恢复 bank 态再跑 M2/M3 的 fromRepo 版本。`Reset()` 清理 `isGetTilingFromRepo`/`enableLocalWSplit_`/q/tileW，防止 tiling 对象跨 case 复用串扰。

## 7. 修改文件清单（相对 master，9 个文件）

| 文件 | 侧别 | 修改 |
|---|---|---|
| `conv3d_backprop_input_v2_inner_product_tiling.cpp/.h` | Host | M1/M2/M3 全部逻辑、checked 整数工具、bank 回退 |
| `conv3d_backprop_input_v2_small_shape_tiling.cpp` | Host | 接入 M2 |
| `conv3d_dx_rowc_block.h` | Kernel | local-W 视为完整 HKWK 的 K 语义 |
| `conv3d_bp_func_arch35.h` | Kernel | `UpdateLocalWLoadInfo`、A1 局部容量、no-HKWK 路由 |
| `conv3d_bp_impl_base.h` | Kernel | context 新增 4 个局部 W 标量 |
| `conv_bp_sub_func_load_gm_to_l1a.h` | Kernel | pad/A1 extent/GM W 起点局部化 |
| `conv3d_backprop_input_v2 / conv3d_transpose_v2 _arch35_tiling_key.h` | Key | 注册 `TPL_GM_TO_L1_LOCAL_W=5` 两个 B2 组合 |

测试与验收计划见同目录 `PLAN.md`；实测参考（depthwise 目标 case 7.44x 几何均值）见工程根 `PERFORMANCE_REPORT.md`。
