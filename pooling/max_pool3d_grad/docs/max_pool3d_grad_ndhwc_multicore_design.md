# P0-39 MaxPool3DGrad NDHWC 多核平面切分设计

## 1. 背景与目标

### 1.1 现状定量（2026-09-11 实测统计，85 case）

| 核数 | case 数 | 占比 |
|---|---|---|
| 1 | 67 | 79% |
| 2-4 | 12 | 14% |
| 8 | 2 | 2% |
| 40 | 4 | 5% |

并行度仅存在于 N 轴与 C 轴（`totalBlocks = nX × ceil(cX/chunk)`），D/H/W 平面
内不切。目标家族（N=1、小 C、计算重平面）100% 落在单核组——**2.5% 核利用率**。
SIMT 对照路径拿全部核，架构性劣势无需采数证明。

### 1.2 目标

- N=1 小 C 计算重平面：核利用率 1/40 → **≥ 32/40**（pOuter 按 40 核切）
- 顺带解锁：y-tile 从整平面缩到感受野 → UB 预算松绑 → 部分现在掉 SIMT 的
  大平面进多核路径
- 非目标（本次不做）：非 overlap 支持、branch③ mergec、per-element 级调优

## 2. 架构总览

```
tiling：平面按 D/H/W 切 pOuter 份（贪心选 halo 占比最小的轴）
        totalBlocks = nX × cOutputOuter × pOuter → 铺满 40 核

每核（block = 一份 pooled 子平面）：
  ┌─ 前向 ────────────────────────────────────────────┐
  │ 感受野驻留：owned pooled 区 + 两侧 halo (k-1)      │
  │   （现有 CopyInMultiRows_3D/ForwardWholeTile 复用， │
  │     tile 尺寸从"整平面"变为"感受野"）               │
  │ argmax：只算 owned pooled 位置（零计算重复）        │
  │   扫描代码零改动——halo 窗口自然读到驻留 tile 内     │
  └───────────────────────────────────────────────────┘
  ┌─ 反向 ────────────────────────────────────────────┐
  │ grad 搬入 owned pooled 区（机制不变）               │
  │ UB y-tile scatter 累加（tile = 感受野，机制不变）   │
  └───────────────────────────────────────────────────┘
  ┌─ 写出 ────────────────────────────────────────────┐
  │ SetAtomicAdd + 整 tile 稠密块加 → GM               │
  │   相邻核感受野交叠区（恰为 halo 区）被原子加正确求和 │
  └───────────────────────────────────────────────────┘
```

### 2.1 正确性论证（核心一条）

任意输入位置 q 的真值 = 所有"argmax 落在 q"的窗口的 grad 之和。这些窗口
分属 q 所在感受野覆盖的各核；每核在 UB 内正确累加自己窗口的贡献，原子加
合并后总和正确。**halo 区恰好就是多核贡献的交叠区**——原子加不是妥协，
是这个分解下贡献合并的精确形式。逐窗口 argmax 语义（首现/NaN/inf）完全
不变。

## 3. 库内参照表（全部机制有先例，无自创）

| 机制 | 库内参照 | 位置 |
|---|---|---|
| **原子整 tile 块加 + IsOverlap 门** | adaptive_max_pool3d_grad_normal.h（同为 3D grad 算子） | :505-525 `SetAtomicAdd→DataCopyPad(tile)→SetAtomicNone` |
| **y 零初始化 + 跨核栅栏** | 同上 | :85-97 block0 `InitGlobalMemory` + `SyncAll()` |
| **fp16/bf16 累加精度 + 原子粒度** | 同上 | fp32 workspace 累加 → 尾遍 cast 到 y |
| 切分阶梯 tiling | pool_3d small kernel tiling | TrySplitAlignD/H/W + halfInput 界 |
| 首块直写免原子优化 | avg_pool3d split_w/c/multi_w 全家 | atomicAddNum 启发式（phase-2 优化项） |
| 感受野/halo 驻留 | 本算子 ForwardWholeTile 既有机制 | tile 语义从整平面推广到子平面 |

## 4. 关键设计决策

### 4.1 切分轴选择

halo 代价：轴 a 切 p 份的额外输入暂存占比 ≈ `(p-1)×(k_a-1)/dim_a`。
**贪心选 `dim_a/(k_a-1)` 最大的轴**（目标家族=深 D 时通常选 D）。逐轴切到
pOuter×nX×cOuter ≥ 40 为止；单轴不够再切次优轴。tile 约束：owned pooled
区间 ≥ 1（感受野自动覆盖窗口延伸）。

### 4.2 与单平面路径的关系：严格超集

pOuter==1 时逐字节退化为现状（85 case 全量回归即保护网）。tiling 侧
`dOutputInner=dX` 的硬编码改为阶梯搜索；kernel 侧 ScalarCompute 的五级
分解**本来就支持** dOutputInner<dX——这是既有设施，不是新代码。

### 4.3 驻留判定的 tile 化修正

`inputBufferSize == wholeTileBytes` 驻留判定中的 wholeTileBytes 现按
`base.dOutput×hOutput×wOutput`（整平面）计算——多核下必须改为**本 tile
实际尺寸**（dOutputActual_ 等，ScalarCompute 内已有）。尾 tile/边 tile
照旧等值失败→逐窗回退，语义不变。

### 4.4 UB 预算（感受野口径）

| buffer | 公式（tile=owned pooled，RF=感受野） |
|---|---|
| input 驻留 | RF × cAligned × bytes × 2(双缓冲) |
| argmax | tile × cChunk × 4 |
| grad | tile × cAligned × bytes |
| y（fp32） | RF × cAligned × 4 × 2 |

阶梯降级：驻留装不下 → 逐窗（inputBufferSize=kv×cAligned×bytes 口径不变）。
**注意 y 从"整平面×fp32×双缓冲"变为"感受野×fp32×双缓冲"——这是大平面
进门的钥匙。**

### 4.5 写出三档

1. b16 + overlap：fp32 workspace 原子加 → 尾遍 cast 写 y（参照 adaptive）
2. fp32 + overlap：y 直接原子加
3. 任意 dtype + pOuter==1：现有 CopyOut 直写（不动）
首块直写免原子（avg_pool3d 的 atomicAddNum 招）留作 perf 阶段优化。

## 5. 风险与前置

| 风险 | 缓解 |
|---|---|
| **P0-26 未破案**（N>1 驻留精度损失）：多核=每核多 loop=同一雷区 | **动工前排查**；若短期不破，多核路径 loop 间全量状态重置并加专项 case |
| 原子加吞吐（重叠区 2-3 核竞争） | halo 占比小（设计目标 <15%）；首块直写优化兜底 |
| SyncAll() 依赖全部核到齐 | blockDim 必须 = usedCoreNum 精确值（现架构已保证） |
| 32B 对齐（b16 原子） | 走 fp32 workspace（4.5 档 1），b16 不直接原子 |

## 6. 实施计划

| 步骤 | 内容 | 量级 |
|---|---|---|
| 0 | P0-26 排查（多核前置） | 1-2 天 |
| 1 | tiling：阶梯切分 + 感受野预算 + pOuter 字段 | 1-2 天 |
| 2 | kernel：驻留判定 tile 化 + 原子 CopyOut + 零初始化 + fp32 workspace | 2-3 天 |
| 3 | UT：切分字段钉死（pOuter/halo/感受野 buffer）+ pOuter==1 回归 | 1 天 |
| 4 | ST：多核 case（深 D 大 kv 家族 × 原子三档）+ 85 全量回归 | 1-2 天 |
| 5 | 采数：单核 vs 多核 vs SIMT 三方 ms（验收数字） | 0.5 天 |

## 7. 验收标准

1. 既有 85 case 全绿（pOuter==1 路径零变化）
2. 新增多核 case 全绿（含 halo 交叠区累加正确性：构造 argmax 落在 halo 区
   的数据——grads range 已天然随机覆盖，补深 D 形状 ≥3 条）
3. 核利用率：目标家族 case 的 blockDim ≥ 32（ST 日志 tiling 字段断言）
4. 三方 ms 对比：多核 vs SIMT 不劣；vs 单核路径显著优（数字进 review 文档）

## 8. M1 实施记录（2026-09-11）

### 8.1 落地范围

- tiling：pooled-D 切分决策块（防护门：dArgmax≥8 且 blocksBefore<coreNum 且
  每 tile≥2 窗；pTarget=min(byCore, byWindow, dArgmax)）；buffer 改 RF/pooled
  口径（预算不变量已证：切分三 buffer ≤ 整平面口径，无需 UB 回退循环）；
  驻留覆写仅在未切分时生效；GetWorkspaceSize：b16 切分申请 fp32 workspace；
  决策链全量 OP_LOGI（"P039 split ON/OFF" + workspace 日志，plog 可查）。
- kernel：五级分解第三级复用为 pooled tile 索引（dOuter 位置，未切分恒 1 与
  历史恒等）；dArgmaxActualStart_/End_ 语义升级为"本核 pooled 区间"（前向
  窗口循环/CopyInGrad/BackwardCompute 全链复用零改动）；rfDStart_/rfDEnd_
  承载感受野（flatBase 重定基 + CopyOut gmOff 同源使用，P0-26 风险点）；
  驻留门加 !isPlaneSplit_；CopyOut 三分支（非切分原样保留/分裂 fp32 直原子/
  分裂 b16 原子加 workspace）；Init 零初始化（block0 InitGlobalMemory +
  SyncAll，Init 移除 usedCoreNum 早退防死锁）；Process 尾 b16 尾遍 cast
  （block0 独占，helpBuf_ 1024 元素分块）。
- 正确性核心：pooled 窗口归属唯一（不重复计算）；halo 交叠区贡献由原子加
  精确合并；b16 走 fp32 workspace 免多次 fp16 舍入（容差打不过 fp16 ULP）。

### 8.2 验证状态

- UT 40/40（37 回归 + 3 新增：fp16 切分手推全字段钉死 / fp32 无 workspace /
  dArgmax=7 防护门不切分）
- kernel 三 dtype bisheng 编译通过（DataCopyPad UB→GM 方向 3 参、
  原子分支编译期类型安全两坑已排）
- ST 待验 case 88-92：fp16 切分（6 核真 halo 竞争）/bf16 workspace 路径/
  fp32 直原子/（32,16,6,6,32）192 blocks 多 loop×切分×halo 组合/
  stride2 切分。全部 86 存量 case 无一触发切分（dArgmax 全部 <8）——
  全量回归即零变化保护网。
- M1 已知边界（M2 解）：IsCapable 仍按整平面预算判 UB——整平面装不下但
  RF 装得下的大 shape 仍走 SIMT；切分 tile 前向走逐窗（halo 驻留 M2 做）。

## 9. M1 ST 终态：91/91 全绿（2026-09-12 真机闭环）

- 7 个切分 case 全绿：88-92（新，6~192 blocks 含多 loop×切分×halo）+
  **存量 10/65 免费升级多核**（深 D case 自动获益——case 65 手推 5 核
  dArgmax=9/pTarget=5/pDInner=2，stride=2 的 rfD 数学同批真机验证）
- 84 个不切分 case 零回归（防护门 dArgmax<8 全部正确拦截，plog
  split OFF 可查）
- 上机零 debug 迭代——首跑预估 80-85% 命中，§11 库内形态纪律兑现
  （尾遍 ProcessCast 化/逐行原子/GetUserWorkspace 核实三项过堂的价值）

**多核项目 M1 完成**。M2（halo 驻留 + RF 预算解锁大 shape）前置：
先证预算不等式（半天纯数学）再动码。

## 10. M2-0 预算不等式证明（2026-09-12，动码前置）

设 D/H/W=输入维度，dA=dArgmax（pooled D），s/kD=步长/核深，
rfWorst(pDInner) = min(D, (pDInner-1)·s+kD)（满 tile 感受野，边界 clip 只减不增）。

**命题 1（M1 已用）**：切分 RF 口径 ≤ 整平面口径。
output: rfWorst≤D ✓；grad/argmax: pDInner≤dA ✓。整平面过门 ⟹ RF 过门。

**命题 2（预算随 pTarget 单调不增）**：pDInner=⌈dA/pTarget⌉ 随 pTarget 不增；
rfWorst 随 pDInner 不增；grad/argmax 随 pDInner 不增 → 全部分量单调不增。
**推论**：升级循环（预算不过→增大 pTarget）良定义且有限终止（上限 pDInner=1，
rfWorst=min(D,kD)=kD；kD·H·W·cA·8 + 边项仍超 UB → SIMT 回退正确）。

**命题 3（驻留档 ≥ 逐窗档）**：驻留 input = rfWorst·H·W·cA·bytes ≥
kD·kH·kW·cA·bytes = kv·cA·bytes = 逐窗 input（因 rfWorst≥kD, H≥kH, W≥kW）。
→ 三级阶梯：驻留(性能优) → 逐窗 → 增大 pTarget 重试 → SIMT，每级预算被
上级包含，无死区。

**命题 4（per-tile 实际 ≤ 预算）**：任一 tile rfD ≤ rfWorst（满 tile 窗口跨度
(pDInner-1)·s+kD clip 后即 rfWorst；尾 tile pDActual≤pDInner 跨度更小）；
grad/argmax per-tile ≤ pDInner 口径 ✓。

**工程推论（命题 5）**：M2 后 IsCapable 也需算切分 → 切分决策提为
**公共纯函数**（IsCapable/DoOpTiling 同源调用），消除双算漂移——
IsCapable 验过的预算与 kernel 实拿的 buffer 严格一致。

**P0-26 纪律（命题 6，驻留前向寻址）**：驻留 tile 布局 [rfD][H][W][cAligned]，
扫描寻址 = tile 本地 flat（全局 origin − rfDStart·inHw）；argmax 存储值 =
全局 flat（反向依赖）。**寻址本地化、索引值全局化**——A3 路径两套量并存
（pat=本地寻址模式，flat=全局索引模式），是最危险改动点，手推钉死。

## 11. M2 实施记录（2026-09-12）

- **M2-0 不等式**（§10 六命题）先行落盘：RF≤整平面 / 预算随 pTarget
  单调不增（升级循环良定义）/ 驻留档≥逐窗档（rfWorst·H·W ≥ kv）/
  per-tile≤rfWorst / IsCapable 与 DoOpTiling 同源（TryPlaneSplit 纯函数，
  命题5——实施中即抓到"不切分分支预算自查缺失"真 bug，同源化价值即证）/
  寻址本地化与索引全局化分离（命题6，A3 的 tileElemBase/flatBase 本就是
  分离参数——P0-38 重构的红利）
- **tiling**：TryPlaneSplit 纯函数（pTarget→pD*→RF buffer→驻留/逐窗档
  编码进 inputBufferSize→预算判定）；IsCapable 升级循环（整平面超 UB →
  加切分直到过或到顶 SIMT）；hwPlane 门切分时按 pDInner 口径
- **kernel**：驻留判定两档等值（整平面 or 本 tile RF）；ForwardWholeTile
  RF 化（DMA loopD=rfD、GM 基址 +rfDStart_、窗口寻址三处本地化
  `(curOriginIndex - rfBase)`，argmax 值保持全局）
- **解锁效果**：整平面超 UB 的深 D shape（如 (1,32,6,6,32)：整平面 302k >
  191488 → 原 SIMT）现走 14 核 RF 路径（65k 预算）
- 验证：UT 42/42（升级解锁/到顶 SIMT/驻留档翻转钉死）+ ST case 93-97
  （fp16/fp32/bf16 升级解锁、pad×切分驻留、N=4×升级组合）待上机

## 12. M3 实施记录（2026-09-14）

- **M3-1 tiling**：TryPlaneSplit 三轴贪心化（pooled 维降序逐轴分配 needed，
  每轴 cap=(pooled+1)/2 且 ≥8 门；D-only 场景贪心全给 D —— M2 行为保真，
  42 存量 UT 零回归验证）。升级循环改总量步进（每次 totalTry+1 重跑贪心）。
  totalBlocks = N×cOuter×pD×pH×pW。
- **M3-2 kernel**：五级分解 N→C→P_D→P_H→P_W；三轴 pooled 区间 override +
  三维 RF（rfXStart_/rfXEnd_ ×3）；y 布局 [rfD][rfH][rfW][cAligned]；
  flatBase/gmOff/驻留 DMA 基址三维同源（P0-26 偏移单位律：D×inHw、H×inW）。
  **CopyInMultiRows_3D 零改动**——LoopMode 行距/平面距是周期量，与切片
  起点无关（H/W 切分下原值天然正确）。
- **M3-3 首块直写**：D 向独占行 = 本 tile RF 与相邻 tile RF 均不交叠的区间
  [prevRfEnd, nextRfStart)（首 tile 前界 0、末 tile 后界 rfD）；独占行直写
  免原子、前后 halo 行原子加。H/W 切分时保守全原子（二维交叠判断留 M3+）。
  实施中修掉第一版的真 bug：非末 tile 误把前向 halo 计入独占（与前一 tile
  的原子写竞争——独占区间必须从 prevRfEnd 起算而非 rfDStart_）。
- UT 44/44（H/W 宽平面 70 blocks + 三轴混合 72 blocks 手推钉死；tri_axis
  首版 shape 踩 H/W<8 门 → 改 (11,11,11) 全轴过门）；ST case 98-101。
- 排查过程抓到 M2 注释错误（totalTry=1 实为默认启发式而非整平面）——
  行为正确注释撒谎，已修正。

## 13. M3 库内对照复审（2026-09-14，§11 纪律执行）

用户要求逐项对照库内写法复审，抓到并修复：

- **A3 内部布局量未 tile 化（真 bug，第四案"未切分隐形"）**：
  ComputeMultiWindowArgmax 内部重算的 rowStride/planeStride 原用全平面
  inW/hOutput——D-only 切分时 rfW==wOutput 隐形，H/W 切分下 gather 寻址
  错位。修复为 rfW/rfH（与 ForwardWholeTile 同源）。A3 的 pat（窗口间
  wStride 间距）与 flat（全局 argmax 值）两套量审计确认无需改——前者是
  W 方向 1:1 相对寻址（与 rfW 无关），后者必须保持全局。
- **独占区间跨 tile 不相交已证**：excl_k = [rfDEnd_{k-1}, rfDStart_{k+1})，
  相邻独占区间交 = [rfDEnd_k, rfDStart_{k+1}) 在 overlap 模式下恒空
  （rfDStart_{k+1} < rfDEnd_k ⟺ kD > s）；halo 区双方均原子 ✓。
- **贪心轴序 vs 库风格**：库（pool_3d NCDHW DoUBTilingSingle）是固定
  阶梯 N→D→H→W（外层优先、保 W 连续）；本实现是 pooled 维降序贪心
  （tie-break D>H>W）。差异理由：库的动机是搬运连续性（正向逐窗读），
  我们的 LoopMode 3D DMA 切 W 不破坏段内连续性，贪心按 halo 占比
  （(k-1)/pooledInner 最小者先切）更优。avg_pool3d 的形状驱动模式选择
  （split_w/c/multi_w/reduce_d）是"形状驱动选路"的库内先例。
- 首块直写 = avg_pool3d atomicAddNum 思想（静态独占判断，非动态首写者）；
  升级循环线性 +1 vs 库的二分（CalcSplitMaxRows）——线性最坏 1e6 次纯
  算术 host 侧毫秒级，保守保留（二分依赖贪心分布单调性，未证）。

## 14. M3 ST 终态：全绿（2026-09-14 三案闭环）

M3 上机三轮迭代，三个"未切分隐形"案全部指纹定位-一行级修复-复测闭环：

| 案 | 位置 | 隐形条件 | 指纹 |
|---|---|---|---|
| M3a（A3 布局量） | ComputeMultiWindowArgmax rowStride/planeStride | rfW==wOutput（D-only） | H/W 切分 gather 错位 |
| M3b（winBase flat 减法） | ForwardWholeTile 三处 winBase/tileElemBase | rfH==hOutput && rfW==wOutput | 97.6%→99.9%，grad 整份错位 |
| M3c（CopyOut GM 行映射） | CopyOut 六处行地址 + CopyInGrad loop 结构 | rfH==hOutput（D-only） | 99.9%→100%，(d,h+rfH)↔(d+1,h) |

**坑账第七定律（本案族总结论）：tile 本地 ↔ GM 映射禁止线性假设与 flat 算术，
必须显式逐轴分解**——布局量（stride/origin）和映射量（行地址/区间）都要按
tile 实际三维 RF 重算。A3 布局量/winBase/CopyOut 行映射三次不同表象同一根源。

- case 98-101 全绿（H/W 切分 64 核 / 三轴混合 72 blocks）
- 二分方法论（A3 关闭 debug 分支）一次锁定 M3c 在 backward/CopyOut
- 验证矩阵终态：101 case（0-101，历史缺口 14/44）
