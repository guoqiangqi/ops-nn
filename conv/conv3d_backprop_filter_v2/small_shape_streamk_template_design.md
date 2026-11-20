# 小shape核间切K模板（TPL_SMALL_SHAPE_STREAMK）设计总结

| 项目 | 内容 |
| --- | --- |
| 算子 | Conv3DBackpropFilterV2（DW权重梯度，dW） |
| 目标架构 | arch35（Ascend 950PR/950DT 系列 dav_3510、Ascend 960 系列共用同源） |
| 基线分支 | small_shape @ 40438ca97（驻留批版小shape kernel：LoadIn按批装载 min(stepKa,stepKb) 个 baseK 分块、批内子块迭代） |
| 模板ID | TPL_SMALL_SHAPE_STREAMK = 5（新分配；1/2/3/4 已被 STREAM_K/MN_STREAM_K/DLOAD/SMALL_SHAPE 占用） |
| host实现 | **不新增文件**：单类双模式，直接在 `conv3d_backprop_filter_v2_small_shape_tiling.cpp` 内实现 |
| 核心机制 | **复用 DoStreamKTiling 的核间切K结果**（streamkType=STREAMK_BATCHDOUT/STREAMK_HWOUT 且 coreStreamK=2），2个cube核按既有分核策略各算同一tile的一部分，块尾各自 fixpipe 直接搬出到 GM 随路（atomic）累加——**kernel 无 vector 核间累加、无跨核同步、无 workspace** |

---

## 1. 需求与准入

- 需求：在小shape模板基础上增加核间切K模板；tiling 侧复用 `DoStreamKTiling` 的核间切K结果
  （`coreStreamK=2` 且 `streamkType=STREAMK_BATCHDOUT/STREAMK_HWOUT` 两种分核策略），
  kernel 不进行核间累加，2个cube核分核计算后直接搬出到GM随路累加。
- 准入放宽：**H/W 向 pad ∈ {0,1}、H/W 向 stride ∈ {1,2}**（D 向 pad 保持 0、stride 保持 1；
  见 §9 放宽机制）；dilation 恒 1。
- 属性准入完全继承小shape模板（group=1、累加轴≤65536、wo≤512、
  fp16/bf16、x/dedy/y 均为 NCDHW、baseN 为 hk*wk*16 整倍、isSplitKernelHW=false、splitWo=wo；
  **原"多块场景 wo|baseK"gate 已移除**，kernel 侧漂移适配见 §10）。

### 准入判定（DoOpTiling 精确 gate，位于通用链与既有小shape gate之后）

```
准入 ⟺ DoStreamKTiling() 产出 streamkType ∈ {STREAMK_BATCHDOUT, STREAMK_HWOUT} 且 coreStreamK == 2
```

- 通用链执行序：`InitSplitWOI → MultiCoreSplitMN → AdjustSmallCaseBaseBlock → DoStreamKTiling`
  （`IsSplitBatchDoutBetter` 在两种策略中选择，`DoStreamkByBatchDout/DoStreamkByHWout` 写入切分参数）；
- `coreStreamK = core_num / (totalCnt % core_num)`：coreStreamK==2 等价于
  `totalCnt ∈ (core_num/3, core_num/2]`（蕴含需求条件 totalCnt ≤ core_num/2）；
  `CalcUsedCoreNum` 已算出 `usedCoreNum = min(core_num, 2*totalCnt)` 作为 blockDim（**直接沿用，不覆盖**）；
- 奇数核自洽：core_num=31、totalCnt=15 时 coreStreamK=2、blockDim=30 ≤ coreNum，kernel 守卫通过；
- 其余情形维持原小shape行为：streamkType=0 → 不切K（blockDim=totalCnt）；
  coreStreamK≠2 的 streamk 场景 → `GRAPH_PARAM_INVALID` 回退既有模板链。
- **gate 顺序保证**：模式判定看到的是 HWOUT 收缩后的 baseK
  （`DoStreamkByHWout` 将 baseK 收缩为 `CeilAlign(min(origBaseK, singleCoreK), 16)`）；
  wo∤baseK 场景已放开准入，切K区间内批首 wo 对齐由 kernel 侧 LCM 钳位保证（见 §10）。

### 模式判定语义

| DoStreamKTiling 结果 | 模式 | blockDim | tiling key |
| --- | --- | --- | --- |
| streamkType∈{1,2} 且 coreStreamK==2 | **核间切K**（新增） | 2*totalCnt | TPL_SMALL_SHAPE_STREAMK(key=4) |
| streamkType==0 | 不切K（原小shape） | totalCnt | TPL_SMALL_SHAPE(key=3) |
| streamkType∈{1,2} 且 coreStreamK≠2 | 拒绝 → INVALID | — | 回退 DLoad→Winograd→StreamK |

## 2. 两种分核策略（与通用 StreamK 语义一致）

| 策略 | streamkType | host 切分参数（DoStreamkBy* 产出、经 tilingData 下发） | kernel 核 j（j=block_idx&1）计算范围 |
| --- | --- | --- | --- |
| 切BatchDout | STREAMK_BATCHDOUT=1 | `singleCoreBatchDout = Ceil(bd/2)`；singleCoreK=ho*wo 全量 | bd 段 `[j*singleCoreBatchDout, +len)`（尾核截断到 bd）；K(howo) 全量 |
| 切HWout | STREAMK_HWOUT=2 | `singleCoreK = Ceil(ho/2)*wo`（wo 对齐）；baseK/stepKa/Kb 随之收缩（含 `AdjustStepKForL1` 兜底） | K 段 `[j*singleCoreK, +len)`（尾核截断到 howo）；batchDout 全量 |

- 策略选择复用 `IsSplitBatchDoutBetter()`（MTE2 次数建模 + 尾块比例），既有决策逻辑零改动；
- 退化自洽：bd<2 时 BatchDout（streamkBatchDim==1）、ho<2 时 HWout（streamkHWoutDim==1）均由
  `DoStreamkBy*` 内部回退 NO_STREAMK_CALC，gate 不会误命中；`AdjustStepKForL1` 失败同样恢复全量参数。

## 3. Host侧设计（仅改 `conv3d_backprop_filter_v2_small_shape_tiling.cpp`）

### 3.1 DoOpTiling 模式判定

```cpp
if (blockTiling_.streamkType != NO_STREAMK_CALC && blockTiling_.coreStreamK == 2) {
    blockTiling_.coreBindDirection = TPL_SMALL_SHAPE_STREAMK;
    // usedCoreNum=2*totalCnt 已由 DoStreamKTiling 的 CalcUsedCoreNum 算出；
    // 切分参数 singleCoreBatchDout/singleCoreK 已写入 blockTiling_ 并经 DoLibApiTiling 下发
} else {
    if (blockTiling_.streamkType != NO_STREAMK_CALC) {
        return ge::GRAPH_PARAM_INVALID;      // 原gate，行为不变
    }
    blockTiling_.coreBindDirection = TPL_SMALL_SHAPE;
}
```

### 3.2 GetTilingKey 改读 coreBindDirection

`DoTiling` 执行序中 `GetTilingKey` 晚于 `DoOpTiling`（基类同款机制）：

```cpp
return GET_TPL_TILING_KEY(blockTiling_.coreBindDirection, 0, 0, TPL_WINOGRAD_DISABLE, 0);
```

`IsCapable()`/`GetWorkspaceSize()` 零改动（两种模式 workspace 均为0）。

## 4. Kernel侧设计（无新文件，7处既有文件小改，基于驻留批版小shape模块）

### 4.1 Tiling Key（conv3d_backprop_filter_v2_tiling_key.h）

- `#define TPL_SMALL_SHAPE_STREAMK 5`；UI_LIST 与 SEL 各尾部追加1组合 → **14→15 key，既有编码零变化**。

### 4.2 驻留批模块的切K改造（kSplit2Core 模板参，默认 false；策略运行时按 tilingData 解释）

| 文件 | 改动 |
| --- | --- |
| conv_bp_small_shape_config.h | 常量 `SS_STREAMK_BATCHDOUT=1/SS_STREAMK_HWOUT=2`；config + `streamkType/singleCoreBatchDout/singleCoreK`；ctx + `kOffset/kLenTotal/bdStart/bdLenTotal`；`BatchKLen(residencyK, bStart, kEnd)` 端界参数化（原以 howo 为界） |
| conv_bp_small_shape.h | `template <SrcT, bool kSplit2Core=false>`；`DeriveBlock`：`blockIdx=block_idx>>1`（2核共享基本块）、`kCoreIdx=block_idx&1`，按策略分派（§2表）；`Process`：bd 循环 `[bdStart, +bdLenTotal)`、驻留批循环 `[kOffset, kOffset+kLenTotal)`（kEnd 界）、`kLenTotal==0 \|\| bdLenTotal==0` 防御跳过 |
| conv_bp_small_shape_compute.h | 子块尾界 `howo → ctx.kOffset+ctx.kLenTotal`（本核K区间终点；不切时=howo 行为不变） |
| conv_bp_small_shape_load.h | **零改动**：A源 `dyRoundOff+bStart`、B行起点 `srcHo=bStart/wo` 均以绝对K位置计算，天然支持切分区间 |
| conv_bp_small_shape_store.h | **零改动**：两核同 tile 各一次 fixpipe+atomic |
| wrapper | config 装配 `streamkType/singleCoreBatchDout/singleCoreK`（dwTiling 直传）；`<SrcT, kSplit2Core>` 模板参透传 |
| 入口 arch35.h | `TPL_SMALL_SHAPE_STREAMK` 分支在 InitOutput 清零后实例化 `<DTYPE_X, true>` |

### 4.3 与驻留批机制的正确性衔接（关键论证）

1. **批首 wo 对齐不变式**：驻留批 walk/patch 公式含漂移项后由 LCM 钳位+角落行尾钳位保证
   （见 §10）；HWOUT 切分下批首基准 `kOffset = j*singleCoreK`（`singleCoreK = Ceil(ho/2)*wo`）
   恒 wo 对齐 ✓；
   - mStartPt = `(bStart%wo) + j*baseK`，与通用路径公式 `(batchStartK%wo) + kbIdx*baseK` 同源
     （批首对齐时退化为 j*baseK；子块偏移 j*baseK 可 mid-row——walk 为扁平位置计数，任意起点合法）。
2. **B 窗口不越界**：末批 `bStart+bKLen = kOffset+kLenTotal ≤ howo` → `srcHo+hoRows ≤ ho`，
   `+hk-1 ≤ hi`（pad=0/stride=1/dilation=1）恒成立；切分点邻域窗尾重叠仅只读；
3. **BATCHDOUT 无 K 路径变化**：kOffset=0/kLenTotal=howo，驻留批循环与不切K完全一致，
   仅 bd 循环边界改为本核段——A/B 源地址由绝对 bd→(bIdx,oIdx) 展开直接支持；
4. **L1/L0 足迹不变**：批长上界 residencyK 与批窗口行数均按批内相对量计算，与切分无关；
   tiling 的 L1 预算按（HWOUT 收缩后的）stepKa/stepKb/baseK 校验，kernel 消费同一组值；
5. **每核 isFirstMmad 独立 + 块尾单次 fixpipe**：同一 tile 在 GM 上恰 2 次 atomic 加法；
   每核 L0C 累加深度减半（任一策略都将累加轴对半 ≤ 32768），精度优于不切K。

## 5. 正确性论证（承袭穿刺验证结论，见 streamk_puncture_deterAddCoreNum2_direct_fixpipe.md）

1. **双核同 tile 写冲突**：两核统一 `SetAtomicAdd` 包裹 fixpipe，硬件按地址原子 read-modify-write，
   只求和不丢写；唯一危险形态"一核 atomic 一核普通写"不存在；
2. **初值安全**：入口 `Conv3dDwInitOutput` 清零 + `VEC_FALG_ID` 跨核同步先于任何 AIC 计算；
3. **逐位确定**：每 tile 恰 2 个加数（各核块尾单次写），fp32 加法满足交换律 → 逐位确定；
4. **无 flag 溢出风险**：纯 Cube 模块、事件全部核内成对（MTE2/MTE1/M/FIX），无 AIC↔AIV 跨核
   flag——不存在通用 StreamK 路径的 CrossCoreSetFlag 计数器溢出问题（穿刺阶段仿真曾暴露）；
5. **退化安全**：任一核 kLenTotal/bdLenTotal 为 0 时零写，另一核单写即终值；
6. **AIV 行为**：与原小shape一致，仅入口清零阶段工作。

## 6. 验证结果（非A5环境，编译级；small_shape分支 @ 40438ca97 基线）

| 判据 | 结果 |
| --- | --- |
| host tiling 编译（`make ophost_nn_tiling_obj`，改动cpp重编） | 通过，0 error |
| opkernel 编译（ascend950，36个dtype/format实例 asc_opc 全部 rc=0） | 通过 |
| tiling key 实例数 14 → 15（key=4 = TPL_SMALL_SHAPE_STREAMK 在位） | 通过：36实例 .json 均含15个 tilingKey |
| 既有14个 key 编码零变化 | 通过：[0,1,2,3,256,257,512,513,768,769,1024,2048,263168,264192] 与改动前一致 |
| 编译日志错误扫描（36实例） | 0 error |
| pad≤1/stride≤2 放宽后回归（pad=0/stride=1 行为等价性） | 钳位量=0/跨度公式退化一致：CalBHWindow在pad=0时clamp恒0、bRows在strideH=1时=旧公式、D向dinIdx=oIdx+dkIdx无跳过 |

## 7. 上卡/仿真验证建议（待A5环境）

1. 构造 `totalCnt ∈ (core_num/3, core_num/2]` 的小shape用例（DoStreamKTiling 产出 coreStreamK=2），
   覆盖两种策略（如 batch*dout≥2 偏 BATCHDOUT、ho 较大偏 HWOUT 的 shape 各一）：
   - 期望 tiling key=4、`blockDim=2*totalCnt`、`streamkType=1或2`、`coreStreamK=2`、
     `singleCoreBatchDout=Ceil(bd/2)` 或 `singleCoreK=Ceil(ho/2)*wo`（baseK 同步收缩）；
2. 精度：与 golden 带容差比对，并与改前（通用 StreamK 路径）基线比对（应一致）；
3. 性能：对比"通用StreamK+vector核间累加"与"切K模板直出GM累加"的耗时；
4. 确定性：多次运行比对输出逐位一致性（每tile恰2加数，理论上逐位确定）；
5. HWOUT 多批场景（singleCoreK > residencyK）重点验证批内子块 mStartPt 游走与末批尾子块收缩；
6. **pad/stride 放宽专项**：覆盖 pads=[0,0,1,1,1,1]（H/W向1、D向0）、stride=[1,2,2]、
   stride=2+pad=1 组合，重点验证：H 向首/末批钳位装载（padList[2]/[3] 零填充正确性）、
   strided walk 边界窗口（首行/末行/首列/末列）、与 golden 比对（边界窗口含虚拟零贡献）。

## 8. 已知限制与后续

- 准入域为 `totalCnt ∈ (core_num/3, core_num/2]`；更小规格（coreStreamK>2）本期不承接，
  后续如需可扩展为按 coreStreamK=N 泛化 kernel；
- **角落场景（sK*baseK < LCM(wo,16) 且 wo∤sK*baseK）MTE2 代价**：批序列在[全长批,行尾批]间交替，
  命令数约为 LCM 钳位场景的~2×（仅 odd-wo 小 span 命中）；后续可按预算松弛度
  （GetHiCal 非整除分支的+2行余量）放行多行漂移批进一步收敛；
- host UT 存量期望值过期（小shape合法抢占 key 0/1→3 的用例）不在本次范围；
  切K模板可能进一步抢占部分原 key=0/1 用例为 key=4，UT/ST 期望值更新待后续统一处理。

## 9. pad/stride 准入放宽机制（H/W向pad∈{0,1}、H/W向stride∈{1,2}；D向pad=0/stride=1不变）

### 9.1 host 侧（CheckSmallShapeAttrs）

| gate | 取值 | 说明 |
| --- | --- | --- |
| pad（D向 pad_f/pad_b） | == 0 | 保持原准入：dinIdx=oIdx+dkIdx∈[0,di) 恒有效，kernel 无 D 向跳过/偏移逻辑 |
| pad（H/W向 pad_u/d/l/r） | ≤ 1 | 原 pad=0 放宽；kernel 经 load3d padList 虚拟零填充支持 |
| stride（D向 stride_d） | == 1 | 保持原准入（同上） |
| stride（H/W向 stride_h/w） | ≤ 2 | 原 stride=1 放宽；kernel 经 load3d strideH/W 硬件 strided walk 支持 |
| dilation | == 1 | 不放宽 |
| 退化排除 | `kh==1 && (pad_u \|\| pad_d)` | H向窗口整行退化：首/末批实装行数为0无法装载（W向同类场景经 padList[0] 虚拟零列计算为0，无装载问题，不需排除） |

### 9.2 kernel 侧机制（均与通用路径同源，参数来源一致）

| 方向 | 机制 | 通用路径参照 |
| --- | --- | --- |
| W 向 | `padList[0]/[1] = padL/padR`（全宽 wi 装载，左右虚拟零列；walk 每行容量 = (padL+wi+padR-wk)/strideW+1 = wo 恒成立） | InitSetFmatrixParams（conv_bp_filter_sub_func.h:190-191） |
| H 向 | 行跨度 `(hoRows-1)*strideH+hk`；`CalBHWindow` 对 [0,hi) 顶/底钳位：顶部钳位量→`padList[2]` 虚拟零行、GM 起始行 `max(0, srcHo*strideH-padU)`；底部截断到 hi，`padList[3]=255` 兼容值提供底部虚拟零行 | CalB1HiCopyParams（load_b1.h:155-191）钳位逻辑逐行对应 |
| 步进 | `load3d.strideW/strideH = tiling 步长`（硬件原生 strided walk；≤63 硬件限制内） | InitParams（conv_bp_filter_sub_func.h:186-187） |
| D 向 | 零改动：D向pad=0/stride=1准入下 dinIdx=oIdx+dkIdx 恒有效（最大值 dout+dk-2 < di），无须跳过与守卫逻辑 | — |
| A 向 | dedy 按输出位置索引，stride/pad 不影响（零改动） | — |

### 9.3 正确性与预算论证

1. **walk 映射不变式**：窗口顶（左）padded 坐标 = `(p/wo)*strideH`（`(p%wo)*strideW`）——与 padUpClamp
   无关（推导：window_top_padded = (r-r0)*strideH，顶部虚拟行与 GM 起始行偏移相消），
   `mStartPt=j*baseK`（wo 对齐批首）公式对 stride/pad 不变；
2. **L1 预算 stride 感知**：host `GetHiCal` 行跨度公式 `(hoCal-1)*stride_h+(kh-1)*dil_h+1` 与 kernel
   `bRows=(Ceil(residencyK,wo)-1)*strideH+hk` 一致——既有"sK≤min(stepKa,stepKb) ⟹ 批足迹≤AL1/BL1预算"
   证明对 stride=2 自动成立（钳位装载只减不增）；
3. **uint16 界**：B 侧单命令 `nValue = loadRows*wi` ≤ BL1预算/ci16 ≤ L1B/(2*16) < 65535
   （L1 物理上限锚定，无需新增 clamp）；`l1H=loadRows`、`mStartPt<residencyK≤SS_BATCH_K_MAX` 同理；
4. **底部零填充**：`padList[3]=255` 虚拟零行覆盖 padD≤1 的消费窗口与 16 填充尾部越界读
   （通用路径生产验证同款机制）；
5. **切K(HWOUT) 交互**：`singleCoreK=Ceil(ho/2)*wo` wo 对齐，核1 首批 `srcHo=kOffset/wo≥1`
   无顶部钳位；核0 末批不达图像底部无底部钳位——钳位只发生在全局首/末批，逻辑与切分正交。

## 10. wo|baseK 准入移除与 kernel 漂移适配

原 gate（`baseK % wo != 0 && ho*wo > baseK` 拒绝）保护三个驻留批不变量：walk 起点（mStartPt）、
批覆盖行数（hoRows）、B 侧 L1 足迹。移除后 kernel 侧按下表适配（批首漂移 r = bStart%wo）：

| # | 位置 | 改动 | 说明 |
| --- | --- | --- | --- |
| 1 | 串联类 DeriveBlock | residencyK 增加 `LCM(wo,16)` 向下钳位（`sK*baseK≥LCM` 时） | 批首恒 wo 对齐（漂移消除）且 16 对齐（A 侧布局证明 `aMax=mLen16×Ceil(residencyK,16)*16` 无 pad、≤AL1 预算；wo 倍数但非 16 倍数会引入 ≤15×mLen16 元素 pad 越预算）；钳位只缩小批足迹，L1/L0 校验结论自动保持 |
| 2 | 串联类 Process 批循环 | 角落场景（`residencyK%wo≠0`，即 `sK*baseK<LCM` 且 `wo∤sK*baseK`）仅漂移批（bStart 非行首）钳位到行尾 | 漂移批覆盖行数恒 1（B 预算恒安全：1≤GetHiCal 下界）；行首对齐批放行全长（行数≤ceil(residencyK/wo)≤hoCal，bRows 公式已覆盖）；批序列[全长批,行尾批]交替，MTE2 代价~2×（仅 odd-wo 小 span 命中）；循环推进改为 `bStart += bKLen` |
| 3 | MmadCompute | `mStartPt = (bStart%wo) + j*baseK` | 与通用路径 `(batchStartK%wo)+kbIdx*baseK` 公式同源；r=0 退化为原值；子块偏移 j*baseK 可 mid-row（walk 为扁平位置计数，任意起点合法——通用路径生产验证） |
| 4 | 搬入模块 + MmadCompute | `hoRows = (bStart%wo + bKLen-1)/wo + 1` | 漂移感知的批覆盖输出行数；r=0 退化为 `(bKLen-1)/wo+1`（两模块同步修改） |

**不需适配的部分及证明**：
- A 侧（dedy 装载/布局/load2d）：按 K 位置扁平寻址天然无漂移；`bKLen≤residencyK` 恒成立
  （BatchKLen 先钳 residencyK、行尾钳位只减），`Kpad=Ceil(bKLen,16)*16 ≤ residencyK`（16 对齐）；
- `bRows`/`bMaxBytes_` 公式：非角落行数 ≤ ceil(residencyK/wo)（r=0）、角落 = 1——均 ≤
  `(CeilDiv(residencyK,wo)-1)*strideH+hk` 的覆盖范围，公式不变；
- B 侧 L1 预算：非角落 `ceil(residencyK/wo) ≤ hoCal`（divisible 分支 = kAl1Size/wo、
  非整除分支 = floor+2，均 ≥ ceil(kAl1Size/wo) ≥ ceil(sK*baseK/wo)）；角落恒 1 行 ≤ hoCal≥1；
- uint16 界：mStartPt < max(residencyK, 2·wo) ≤ 65520（角落 bKLen≤wo-r ⟹ r+j*baseK<wo）；
  `nValue=bKLen ≤ residencyK ≤ SS_BATCH_K_MAX` 不变；
- StoreOut / HWOUT-BATCHDOUT 切分 / pad-stride 机制：与漂移正交，零改动。

**Host 侧**：仅删除该 gate（约 10 行），无其它改动。

## 附录：文件变更清单

| 操作 | 文件 | 变更 |
| --- | --- | --- |
| 修改 | `op_host/op_tiling/arch35/conv3d_backprop_filter_v2_small_shape_tiling.cpp` | DoOpTiling 模式判定（复用DoStreamKTiling结果）+ GetTilingKey 改读 coreBindDirection + pad≤1/stride≤2/退化组合准入放宽 |
| 修改 | `op_kernel/arch35/conv3d_backprop_filter_v2/conv3d_backprop_filter_v2_tiling_key.h` | TPL_SMALL_SHAPE_STREAMK=5；UI_LIST/SEL 尾部各+1 |
| 修改 | `op_kernel/arch35/conv3d_backprop/small_shape/conv_bp_small_shape_config.h` | SS_STREAMK_* 常量；config +streamkType/singleCoreBatchDout/singleCoreK/stride/pad；ctx +kOffset/kLenTotal/bdStart/bdLenTotal；BatchKLen 端界参数化 + CalBHWindow 钳位助手 |
| 修改 | `op_kernel/arch35/conv3d_backprop/small_shape/conv_bp_small_shape.h` | kSplit2Core 模板参 + DeriveBlock 按BATCHDOUT/HWOUT策略派生 + Process bd/批循环边界与退化防御 + bRows stride感知 |
| 修改 | `op_kernel/arch35/conv3d_backprop/small_shape/conv_bp_small_shape_compute.h` | 子块尾界改用本核K区间终点 + load3d strideH/W/padList四向参数化（l1H=钳位后实装行数） |
| 修改 | `op_kernel/arch35/conv3d_backprop/small_shape/conv_bp_small_shape_load.h` | B侧按CalBHWindow钳位装载（stride感知行跨度、顶/底钳位、GM起始行偏移） |
| 修改 | `op_kernel/arch35/conv3d_backprop_filter_v2/conv3d_dw_v2_basic_block_small_shape_arch35.h` | config 装配切K/stride/pad参数 + 模板参透传 |
| 修改 | `op_kernel/arch35/conv3d_backprop_filter_v2_arch35.h` | TPL_SMALL_SHAPE_STREAMK 分发分支 |
| 新增 | `conv/conv3d_backprop_filter_v2/small_shape_streamk_template_design.md` | 本文档 |

回退方式：kSplit2Core 默认 false 使不切K路径行为不变；GetTilingKey 在 coreBindDirection=TPL_SMALL_SHAPE 时编码与改动前一致，存量场景零影响。
