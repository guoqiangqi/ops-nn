# Conv3DBackpropFilterV2 小Shape模板（Small Shape Template）详细设计

| 项目 | 内容 |
| --- | --- |
| 算子 | Conv3DBackpropFilterV2（DW权重梯度，dW） |
| 目标架构 | arch35（Ascend 950PR/950DT 系列 dav_3510、Ascend 960 系列 dav_9201/dav_9202） |
| 模板ID | TPL_SMALL_SHAPE = 4（新分配，1/2/3 已被 STREAM_K/MN_STREAM_K/DLOAD 占用） |
| 注册优先级 | 7（抢占 DLoad=8 / Winograd=9 / StreamK=10） |
| 搬出策略 | 保守方案：保留输出清零（Conv3dDwInitOutput）+ atomic 累加（Fixpipe 直出） |
| kernel实现 | **v3**：`op_kernel/arch35/conv3d_backprop/small_shape/` 独立模块（LoadIn/MmadCompute/StoreOut
  纯原语实现，无 dw_ 模板链依赖），缓冲乒乓按 tiling pbuffer 联动（§13/§14） |

> **版本演进**：v1 为复用 dw_ 通用链的首版（§8 保留历史设计）；v2 脱离模板链重构为 small_shape
> 独立模块并收窄准入（§13）；v3 按 tiling pbuffer 开启 double buffer（§14）。当前代码为 v3。

---

## 1. 背景与目标

### 1.1 背景

arch35 上 Conv3DBackpropFilterV2 的 DW 主路径由 `Conv3DBackpropFilterV2StreamKTiling`（host，优先级10）+
kernel 侧 `Conv3dDwBasicBlockMNStreamK` / `Conv3dDwBasicBlockStreamK`（`op_kernel/arch35/conv3d_backprop_filter_v2/conv3d_dw_v2_basic_block_arch35.h`）承接。
该路径为通用规格设计，包含大量对小 shape 无意义的分层开销：

1. **calRound 多轮循环**：`CalBasicBlock()`（conv3d_dw_v2_basic_block_arch35.h:313）按 `calRound_ = Ceil(totalCnt, usedCoreNum)` 轮循环处理基本块；
2. **核内 GM 累加**：`CalSingleBasicBlock()`（conv3d_dw_v2_basic_block_arch35.h:337）将 batch*dout 与 ho 按
   `CalcReduceSegments()`（:393）分段，多段之间通过 `IterateAll(y, 1)`（atomic）在 GM 上累加；
3. **streamk 尾轮与确定性计算**：尾块核间切 K（STREAMK_BATCHDOUT/STREAMK_HWOUT）、workspace 清零、AIC↔AIV 跨核同步；
4. **全核启动**：`usedCoreNum = core_num`，totalCnt < coreNum 时空闲核仍被拉起；
5. **输出清零 + 全核同步**：`Conv3dDwInitOutput` 在 kernel 头部执行（本设计保守保留，见 §12 二期优化）。

对满足"小 shape"约束的场景，上述 1~4 均可裁剪：每核只做**一轮搬入、一轮计算、一轮搬出**，
累加全部在 L0C 内完成，核间不切 K，不申请 workspace。

### 1.2 设计目标

- 生成一套**独立的小 shape 模板**：host 侧独立 `REGISTER_TILING_TEMPLATE`，kernel 侧独立类定义（类似 `Conv3dDwBasicBlockMNStreamK` 的兄弟类）；
- kernel 侧将执行体拆分为 **`LoadIn()`（搬入）/ `MmadCompute()`（mmad 计算）/ `StoreOut()`（搬出）** 三个独立函数，参数固定，无通用路径的标志位分支；
- 不改变既有 13 个 tiling key 的编码（模板列表尾部 append 保序），不影响非小 shape 场景的模板选择。

### 1.3 非目标

- 不做性能调优的档位穷举（复用现有基本块 L1 配比算法）；
- 不改动 arch22（Atlas A2）路径；
- 不改动 streamk/winograd/dload 模板自身逻辑；
- 二期前不启用"免清零直写"（见 §12）。

---

## 2. 术语

| 术语 | 含义 |
| --- | --- |
| 基本块（basic block） | 一核一次 `IterateAll` 处理的 M×N×K 数据块，由 `singleCoreM/N/K` 界定 |
| calRound | 每核处理的基本块轮数，`calRound_ = Ceil(totalCnt, usedCoreNum)` |
| totalCnt | 基本块总数，`totalCnt = mCnt * nCnt * dk * realGroup` |
| m/n/k | mmad 语义矩阵维度：`m = co`，`n = ci * kh * kw`，`k = ho * wo`（group=1） |
| 核内 GM 累加 | batch*dout / ho 分段循环间通过 atomic 在 GM 上累加部分和 |
| 头开销（head overhead） | kernel 启动后、有效计算前的固定开销：清零同步、索引计算、workspace 检查、多轮循环框架、空闲核拉起等 |
| SINGLE_BLOCK_ADD_THRESHOLD | 单块累加轴阈值 65536（kernel `conv3d_dw_v2_basic_block_arch35.h:28`，host `conv3d_backprop_filter_v2_stream_k_tiling.cpp:37` 双侧同值） |

---

## 3. 现状分析

### 3.1 模板注册与选择机制

- 注册宏 `REGISTER_TILING_TEMPLATE(op, class, priority)`（`common/inc/op_host/tiling_templates_registry.h:513`）；
  **priority 越小优先级越高**（:495 注释），按 `std::map<int32_t, TilingClassCase>` 升序遍历。
- `TilingBaseClass::DoTiling()`（`common/inc/op_host/tiling_base.h:70`）执行顺序：
  `GetShapeAttrsInfo → GetPlatformInfo → IsCapable → DoOpTiling → DoLibApiTiling → GetWorkspaceSize → PostTiling → SetTilingKey(GetTilingKey)`。
  `IsCapable()` 返回 false → 返回 `GRAPH_PARAM_INVALID` → 继续尝试下一个优先级的模板。
- 当前注册（arch35 构建内）：DLoad=8（`conv3d_backprop_filter_v2_dload_tiling.cpp:194`）、Winograd=9（`conv3d_backprop_filter_v2_winograd_tiling.cpp:296`）、StreamK=10（`conv3d_backprop_filter_v2_stream_k_tiling.cpp:447`）。
  arch22 的 0/1 档在 arch35 SoC 上因 `IsArchAfter35()` 检查不生效。
- 模板参数（tiling key）由 `op_kernel/arch35/conv3d_backprop_filter_v2/conv3d_backprop_filter_v2_tiling_key.h` 的
  `ASCENDC_TPL_ARGS_DECL`/`ASCENDC_TPL_SEL` 声明，host 侧 `GET_TPL_TILING_KEY(conv3DDWTemplateId, isSplitKernelHW, groupEnlarge, winogradTilingFlag, winogradResidentFlag)` 生成 tiling key；
  编译系统按 SEL 列表为每个组合实例化 kernel。现有 13 个组合（8 个 streamk/mn_streamk × isSplitKernelHW × groupEnlarge、4 个 winograd、1 个 dload）。

### 3.2 kernel 主路径执行流程（改造前）

```
conv3d_backprop_filter_v2_arch35.h 入口
 ├─ workspace 检查（streamk 时需要 user workspace）
 ├─ Conv3dDwInitOutput（AIV 清零 y + 全核同步）            ← 头开销
 └─ Conv3dDwBasicBlockMNStreamK::Process
     ├─ CalBasicBlockCnt（mCnt/nCnt/ciTail/totalCnt/calRound_）
     ├─ CalBasicBlock: for calRound_ 轮                    ← 多轮循环
     │   ├─ CalSingleBasicBlock
     │   │   ├─ CalcReduceSegments → batchdout/ho 分段      ← 分段循环 + 每段 CalcOffset/ReCal
     │   │   └─ for batchDoutIdx / for hoIdx: dw_.IterateAll(yGm_[offsetC_], 1)  ← GM atomic 累加
     │   └─ CalcStreamK（尾轮核间切K + 确定性计算 + 跨核同步） ← 尾轮开销
     └─ dw_.End()
```

---

## 4. 总体设计

### 4.1 设计原则

1. **host 定界、kernel 受益**：小 shape 的全部判定（准入、分核、calRound=1、无 GM 累加）在 host tiling 完成；
   kernel 不做任何通用性判断，执行体即 LoadIn/MmadCompute/StoreOut 三个固定模块。
2. **host 充分复用、kernel 独立精简**：host 复用 L1 配比（`MultiCoreSplitMN`/`SetStepK4SplitMN`/
   `IsCurBlockL1Invalid`）与基本块框架；kernel 自 v2 起脱离 `dw_` 模板链，按准入恒定式直译原语
   （Dn2Nz/LoadData2D/LoadData3D/Mmad/Fixpipe），消除非本模板分支（§13）。
3. **二进制兼容**：模板 ID 列表尾部 append，新增 1 个 tiling key 组合，既有 13 个组合编码不变。
4. **可回退**：准入不满足或 tiling 不可行时返回 `GRAPH_PARAM_INVALID`，自然回退到既有模板链（DLoad→Winograd→StreamK）。

### 4.2 模块结构（v3 现状）

```
op_host/op_tiling/arch35/
 ├─ conv3d_backprop_filter_v2_basic_block_tiling_arch35.h/.cpp   [复用] 基类：属性检查/runInfo/基本块L1配比
 ├─ conv3d_backprop_filter_v2_stream_k_tiling.cpp                [不动] priority=10
 └─ conv3d_backprop_filter_v2_small_shape_tiling.h/.cpp          [新增] priority=7
      Conv3DBackpropFilterV2SmallShapeTiling : Conv3DDWV2BasicBlockTilingArch35

op_kernel/arch35/
 ├─ conv3d_backprop_filter_v2/conv3d_backprop_filter_v2_tiling_key.h  [修改] +TPL_SMALL_SHAPE=4，+1个SEL组合
 ├─ conv3d_backprop_filter_v2/conv3d_dw_v2_basic_block_small_shape_arch35.h  [新增] op级薄wrapper（tiling→config+纯Cube守卫）
 ├─ conv3d_backprop_filter_v2_arch35.h                          [修改] +TPL_SMALL_SHAPE分发分支
 └─ conv3d_backprop/small_shape/                                [新增] kernel独立模块（§13.2）
      ├─ conv_bp_small_shape_config.h    config/ctx/常量（含5个pbuffer字段）
      ├─ conv_bp_small_shape_load.h       LoadIn（GM→L1双Dn2Nz）
      ├─ conv_bp_small_shape_compute.h    MmadCompute（L1→L0+Mmad，L0C全量累加）
      ├─ conv_bp_small_shape_store.h      StoreOut（fixpipe NCDHW直出+atomic）
      └─ conv_bp_small_shape.h            串联类（pbuffer联动缓冲乒乓+事件链）
```

---

## 5. 小Shape定义与准入条件

### 5.1 准入条件（IsCapable，host 侧）

`GetShapeAttrsInfo()` 先于 `IsCapable()` 执行（arch35 下已填充 `runInfo_`/`format_`），故准入直接基于 `runInfo_`：

| # | 条件 | 判定 | 依据 |
| --- | --- | --- | --- |
| C1 | 架构 | `IsArchAfter35()` | 仅 arch35 |
| C2 | 数据类型 | a/b ∈ {FP16, BF16}（dtypeByte 2） | kernel 精简实现排除 fp32 全套特判（§13.3）；排除 HIF8 |
| C3 | group | `runInfo_.groups == 1` | 需求约束；同时排除扩维（groupEnlarge 恒 false） |
| C4 | pad | `pad_f/b/u/d/l/r == 0` | 需求约束 |
| C5 | stride | `stride_d/h/w == 1` | 需求约束 |
| C6 | dilation | `dilation_d/h/w == 1` | 需求约束 |
| C7 | 累加轴 | `batch * dout * ho * wo <= 65536`（SINGLE_BLOCK_ADD_THRESHOLD） | 保证核内 batchdout/hoOffset 各只循环 1 次 + 浮点累加精度（推导见 5.2.1） |
| C8 | 单轮 W 搬入 | `wo <= 512`（SPLIT_WO_THRESHOLD） | 不触发 splitW 多轮；wo>512 的极端细长 shape 收益有限，保守排除 |
| C9 | calRound=1 可达 | `CeilDiv(co,256) * Ceil(ci*kh*kw,256) * kd <= core_num`（粗估） | 256 为基本块 MN 上限；不可达则交由 StreamK（精确判定在 DoOpTiling，见 7.3） |
| C10 | 布局 | x/dedy/y 均为 NCDHW | kernel 精简实现仅覆盖单套搬入/fixpipe（§13.3）；NDHWC/DHWCN 回退 StreamK |
| C11 | baseN 整除 | `blockBaseN % (hk*wk*16) == 0`（DoOpTiling 精查） | 保证 singleCoreN==baseN：核内无 n 子块迭代、nLen 恒 hwK 整倍、fixpipe 单路径（§13.3）；hwK>16（如 5x5）回退 StreamK |

说明：
- C3~C6 为用户明确的硬约束；C7/C8 为"每核一轮搬入/计算/搬出 + 核内无 GM 累加"的等价充分条件；
- C9 为粗过滤，精确的 `totalCnt <= core_num` 校验在 `DoOpTiling()` 尾部执行，失败返回 `GRAPH_PARAM_INVALID` 回退。

### 5.2 条件推导

#### 5.2.1 C7 ⟺ 核内 batchdout / hoOffset 各只循环 1 次

现有 kernel `CalcReduceSegments(nd=batch*dout, ho, wo)`（conv3d_dw_v2_basic_block_arch35.h:393）：

```
segmentsNDH = Ceil(65536, wo)
segmentsH   = min(segmentsNDH, ho)
segmentsND  = min(Ceil(segmentsNDH, segmentsH), nd)
batchdout 循环次数 = Ceil(nd, segmentsND)
ho      循环次数 = Ceil(ho, segmentsH)
```

两循环各 1 次 ⟺ `segmentsH >= ho` 且 `segmentsND >= nd`。取充分条件：

- `ho * wo <= 65536` ⇒ `segmentsH = ho`（ho 循环 1 次）；
- `nd * ho * wo <= 65536` ⇒ `Ceil(segmentsNDH, ho) >= nd` ⇒ `segmentsND = nd`（batchdout 循环 1 次）。

统一为 `batch * dout * ho * wo <= 65536`，同时与 kernel 侧累加精度阈值（SINGLE_BLOCK_ADD_THRESHOLD，
fp32 L0C 累加精度经验值）对齐：新模板单轮 L0C 累加深度 = `batch*dout*ho*wo`，不超过现有分段单段深度上限。

#### 5.2.2 C4/C5/C6 ⟹ 省略 pad/越界有效性判断

`Conv3dDw::ReCalDkCinSingleCoreShape` → `ReCalcSingleCoreBatchDout`（conv3d_backprop_filter_v2.h:241）
逐个检查 `dinCurIdx = doutCurIdx*strideD + dkIdx*dilationD` 是否落在 `[padFront, di+padFront)` 内。
在 pad=0/stride=1/dilation=1 下，`di = dout + kd - 1`（卷积尺寸关系），
`dinCurIdx = doutCurIdx + dkIdx ∈ [0, dout-1+kd-1] = [0, di-1]` **恒有效**，判断可整体省略；
同理 H/W 方向 `hiIdx = hoIdx*strideH - padUp = hoIdx` 无 pad 裁剪，`singleShapeNInCurrentHo_/singleShapeMInCurrentHo_`
恒等于 `singleShapeN_/singleShapeM_`。group=1（C3）下 `ReCalSingleShapeWithGroup`（:272）亦不进入。

#### 5.2.3 calRound=1 与核间不切 K

- 新模板 host 强制 `streamkType = NO_STREAMK_CALC`、`coreStreamK = 0` ⇒ kernel 无尾轮 streamk、
  无确定性计算、无 workspace、无 AIC↔AIV 跨核同步（**核间切 K 不准入**）；
- `totalCnt = mCnt * nCnt * dk <= core_num` ⇒ `calRound_ = Ceil(totalCnt, usedCoreNum) = 1`；
  进一步取 `usedCoreNum = totalCnt` 且 `blockDim = totalCnt` ⇒ 每核恰好 0 或 1 个基本块，无空闲核拉起。

---

## 6. 模板ID与TilingKey设计

修改 `op_kernel/arch35/conv3d_backprop_filter_v2/conv3d_backprop_filter_v2_tiling_key.h`：

```cpp
#define TPL_STREAM_K 1
#define TPL_MN_STREAM_K 2
#define TPL_DLOAD 3
#define TPL_SMALL_SHAPE 4          // [新增]

// ASCENDC_TPL_ARGS_DECL 的 conv3DDWTemplateId UI_LIST 尾部追加 TPL_SMALL_SHAPE（append 保序，
// 既有组合的编码索引不变，既有 13 个 tiling key 零变化）

// ASCENDC_TPL_SEL 尾部追加第 14 个组合：
// (conv3DDWTemplateId=TPL_SMALL_SHAPE, isSplitKernelHW=0, groupEnlarge=0,
//  winogradTilingFlag=TPL_WINOGRAD_DISABLE, winogradResidentFlag=0)
```

要点：

- 小 shape 模板 `isSplitKernelHW`/`groupEnlarge` 恒为 false（C3 排除扩维；超大 kernel 走 StreamK），仅注册 1 个组合，
  kernel 实例数 +1；
- host 侧 `GetTilingKey()` 返回 `GET_TPL_TILING_KEY(TPL_SMALL_SHAPE, 0, 0, 0, 0)`，
  经模板参数校验后映射到新组合；
- `conv3DDWTemplateId` 复用 `coreBindDirection` 通道下发（与 StreamK 的 STREAM_K=1/MN_STREAM_K=2 同通道，
  见基类 `GetTilingKey()` conv3d_backprop_filter_v2_basic_block_tiling_arch35.cpp:1070）。

---

## 7. Host侧详细设计

### 7.1 类设计

新建 `op_host/op_tiling/arch35/conv3d_backprop_filter_v2_small_shape_tiling.h`：

```cpp
class Conv3DBackpropFilterV2SmallShapeTiling : public Conv3DDWV2BasicBlockTilingArch35 {
public:
    explicit Conv3DBackpropFilterV2SmallShapeTiling(gert::TilingContext* context)
        : Conv3DDWV2BasicBlockTilingArch35(context) { Reset(); }
    ~Conv3DBackpropFilterV2SmallShapeTiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;          // 小shape分核 + 填核调整
    ge::graphStatus GetWorkspaceSize() override;    // workspace = 0
    uint64_t GetTilingKey() const override;         // TPL_SMALL_SHAPE

private:
    bool CheckSmallShapeAttrs() const;              // C3~C8
    bool CheckSmallShapeSize() const;               // C9 粗估
    void InitSingleWoSplit();                       // splitWo=wo/splitWi=wi/tail=0
    void AdjustBaseBlock4FillCore();                // 填核调整
    uint64_t CalTotalCnt() const;                   // mCnt*nCnt*kd*realGroup
};
```

继承关系与 `Conv3DBackpropFilterV2StreamKTiling` 平行（同基类），不与 StreamK 发生类耦合；
`GetShapeAttrsInfo`/`DoLibApiTiling`/`PostTiling`/`CheckVectorCoreNum` 等全部复用基类。

### 7.2 IsCapable()

```text
IsCapable():
  if (!IsArchAfter35())                        return false;   // C1
  if (!CheckSmallShapeAttrs())                 return false;   // C2~C8, C10
  if (!CheckSmallShapeSize())                  return false;   // C9
  return true;

CheckSmallShapeAttrs():                        // 全部基于 runInfo_/format_
  groups == 1
  && pad_f == pad_b == pad_u == pad_d == pad_l == pad_r == 0
  && stride_d == stride_h == stride_w == 1
  && dilation_d == dilation_h == dilation_w == 1
  && (uint64_t)batch * dout * ho * wo <= SINGLE_SHAPE_ADD_THRESHOLD
  && wo <= SPLIT_WO_THRESHOLD
  && dtypeByte ∈ {BF16, FP16}                                   // C2（fp32排除，§13.3）
  && fmap/dedy/filter(y) 均为 FORMAT_NCDHW                      // C10（§13.3）

CheckSmallShapeSize():                         // C9 粗估
  mValue = co;  nValue = ci * kh * kw;         // group=1
  totalCntMin = CeilDiv(mValue, 256) * CeilDiv(nValue, 256) * kd;
  return totalCntMin <= platformInfo_.core_num;
```

注：C11（`blockBaseN % (hk*wk*16) == 0`）在 DoOpTiling 填核调整后精查（§7.3 步骤 4.5）。

### 7.3 DoOpTiling()

```text
DoOpTiling():
  // 1. 单轮 W 搬入：置 splitWo=wo、splitWi=wi、tail=0（等价 InitSplitWOI 的 wo<=阈值分支）。
  //    CalAL1Bound 对 splitWo==wo 走"不切"原生分支，L1 估算与通用路径一致。
  InitSingleWoSplit();

  // 2. 复用基类基本块计算（InitBaseMNK + SetStepK4SplitMN + L1 收缩兜底 + UpdateSingleCoreInfo）。
  //    checkLargeSpecs 约束下只走 tryNormalTiling 分支（C4~C6 使超大 kernel 场景基本不重叠，
  //    若仍失败则 MultiCoreSplitMN 返回 false，本模板返回 GRAPH_PARAM_INVALID 回退）。
  if (!MultiCoreSplitMN()) return GRAPH_PARAM_INVALID;

  // 3. 填核调整（见 7.3.1）：缩小 singleCoreM/N 提升 totalCnt 至 <= coreNum 的最大值。
  AdjustBaseBlock4FillCore();

  // 4. 精确校验 calRound=1 可达。
  if (CalTotalCnt() > platformInfo_.core_num) return GRAPH_PARAM_INVALID;

  // 4.5 kernel精简实现约束（C11）：baseN须为hk*wk*16整倍（保证singleCoreN==baseN，
  //     核内无n子块迭代、nLen恒hwK整倍、fixpipe单路径），否则回退streamk。
  if (blockTiling_.blockBaseN % (kh * wk * BLOCK_CUBE) != 0) return GRAPH_PARAM_INVALID;

  // 5. 小 shape 专属 tiling 取值。
  blockTiling_.streamkType         = NO_STREAMK_CALC;   // 核间不切 K
  blockTiling_.coreStreamK         = 0;
  blockTiling_.coreBindDirection   = TPL_SMALL_SHAPE;   // 模板 ID 下发通道
  blockTiling_.singleCoreBatchDout = batch * dout;      // 核内 batchdout 一轮
  blockTiling_.usedCoreNum         = CalTotalCnt();     // 每核恰好一个基本块，blockDim=totalCnt
  return GRAPH_SUCCESS;
```

后续 `DoLibApiTiling()`（基类，conv3d_backprop_filter_v2_basic_block_tiling_arch35.cpp:1031）将 `blockTiling_`
映射进 `tilingData_.dwTiling`（singleCoreM/N/K、baseM/N/K、stepKa/Kb、dbL1A/B/L0C、al1/bl1Bound、
singleCoreCout=singleCoreM、singleCoreCin=ceil(singleCoreN/(kh*kw*16))*16、splitWo 等），
其中 `singleCoreK` 已是全量 `kValue = ho*wo`、`singleCoreHo = ho`，满足核内 ho 一轮。

#### 7.3.1 填核调整 AdjustBaseBlock4FillCore()

问题：`MultiCoreSplitMN()` 产出的基本块面向通用规格（尽量大块），小 shape 下 `totalCnt` 可能远小于 `core_num`
（极端时 1 个基本块），核利用率低。参照 StreamK 的 `AdjustSmallCaseBaseBlock`（conv3d_backprop_filter_v2_stream_k_tiling.cpp:200）
去掉 streamk 分核约束后的简化版：

```text
AdjustBaseBlock4FillCore():
  if (blockTiling_.groupEnlarge) return;              // 准入下不可达，防御
  if (CalTotalCnt() >= core_num) return;              // 已有足够任务

  best = {totalCnt=CalTotalCnt(), baseM, baseN}       // 当前配置为初始最优
  for singleCoreM in [CeilAlign(min(mValue,256),16) .. 16, 步长16]:        // M 候选：16 对齐、从大到小
    for singleCoreN in [对齐(kh*kw*16) 粒度的 N 候选, 从大到小]:             // N 候选：hk*wk*16 对齐
      mCnt = CeilDiv(mValue, singleCoreM); nCnt = CeilDiv(nValue, singleCoreN);
      totalCnt = mCnt * nCnt * kd;
      if (totalCnt > core_num)                        continue;   // 违反 calRound=1
      if (totalCnt <  best.totalCnt)                  continue;   // 分核数劣化
      if (totalCnt == best.totalCnt && singleCoreM*singleCoreN <= best.baseM*best.baseN)
                                                      continue;   // 同分核数取大块（减少 A/B 重复搬运）
      if (singleCoreM * singleCoreN * DB_ON * 4 > l0c_size) continue;  // L0C 约束（4B: L0C fp32）
      // 试算并校验 L1：临时生效候选 → GetBaseK → SetStepK4SplitMN（内部含 L1 阶梯配比 + 收缩兜底）
      if (!TryBlockConfig(singleCoreM, singleCoreN))  continue;
      best = {totalCnt, singleCoreM, singleCoreN};
  ApplyBlockConfig(best);                              // 以最优配置重跑 GetBaseK + SetStepK4SplitMN
```

要点：

- `singleCoreM = blockBaseM`、`singleCoreN = ceil(blockBaseN/(kh*kw*16))*(kh*kw*16)`（`UpdateSingleCoreInfo` 语义），
  N 候选按 `kh*kw*16` 粒度对齐保证核内 `mIter_ = nIter_ = 1`（单子块，StoreOut 严格一轮）；
- 候选规模 ≤ 16×16，每候选一次 L1 估算（`CalAL1Bound/CalBL1Bound` 纯标量），tiling 耗时可忽略；
- `TryBlockConfig` 内部临时修改 `blockTiling_` 后调用 `GetBaseK(blockBaseM, blockBaseN)` + `SetStepK4SplitMN()`
  （含 `dbL1A/B/L0C`、`stepKa/Kb`、`depthA1/B1` 阶梯衰减与 `ShrinkBaseBlock` 兜底），再以 `IsCurBlockL1Invalid()` 判定；
  失败需回滚候选值；
- 与 StreamK `AdjustSmallCaseBaseBlock` 的差异：无 `core_num % blockTotalCnt == 0` 整除约束、
  无 `batch*dout/ho >= splitCoreNum` 前置门槛（小 shape 禁止切 K，填核只能依赖 M/N）。

### 7.4 GetTilingKey / GetWorkspaceSize / PostTiling

```cpp
uint64_t Conv3DBackpropFilterV2SmallShapeTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(TPL_SMALL_SHAPE, 0, 0, 0, 0);
}

ge::graphStatus Conv3DBackpropFilterV2SmallShapeTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = 0;   // 无 streamk / 无确定性计算 / 无 libapi 预转置（对齐 DLoad 模板，960 亦为 0）
    return ge::GRAPH_SUCCESS;
}
```

`PostTiling()` 复用基类：`SetBlockDim(usedCoreNum=totalCnt)`、`SetScheduleMode(1)`（batchmode，
保留 `Conv3dDwInitOutput` 的 CrossCoreSetFlag 模式 0 语义所需）。

### 7.5 TilingData 取值一览（小 shape 专属字段）

| 字段（dwTiling.*） | 取值 | 通用 StreamK 路径取值 | 说明 |
| --- | --- | --- | --- |
| usedCoreNum | totalCnt（≤ core_num） | core_num | blockDim=totalCnt，无空闲核 |
| streamkType | 0（NO_STREAMK_CALC） | 0/1/2 | 核间不切 K |
| singleCoreBatchDout | batch*dout | 可能切分 | 核内 batchdout 一轮 |
| singleCoreK / singleCoreHo | ho*wo / ho | 可能切分 | 核内 ho 一轮 |
| singleCoreM / singleCoreN | 填核调整后的 blockBaseM / 对齐 N | 初始基本块 | mCnt*nCnt*kd ≤ core_num |
| splitWo / splitWi / tail* | wo / wi / 0 | 可能 128/512 切分 | 单轮 W 搬入 |
| baseM/N/K、stepKa/Kb、al1/bl1/cl0Pbuffer、al1/bl1Bound、singleCoreCin/Cout | 基类 DoLibApiTiling 映射（同通用） | — | L1 配比复用 |

### 7.6 注册

```cpp
REGISTER_TILING_TEMPLATE("Conv3DBackpropFilterV2", Conv3DBackpropFilterV2SmallShapeTiling, 7);
```

优先级 7 < DLoad(8) < Winograd(9) < StreamK(10)：小 shape 域内独占。
与 DLoad 域不相交（pad 0 vs pad 全 1）；与 Winograd 域相交（2D 3x3、stride=1、pad 对称=0），
**小 shape 2D 3x3 用例将优先走本模板**（已确认为期望行为）。

新文件由 `add_modules_sources` 的 `file(GLOB)` 自动纳入编译（op_host/CMakeLists.txt:10），无需改构建脚本。

---

## 8. Kernel侧详细设计（v1历史版，已被§13/§14取代）

> **注**：本节为 v1 设计（复用 `dw_` 通用模板链的 `UpdateMNIdx/Compute/GetTensorC`），保留供追溯。
> 当前实现见 §13（v2 脱离模板链的 small_shape 独立模块）与 §14（v3 pbuffer 联动 double buffer）；
> §8.6/§8.7 的差异分析与正确性论证对当前版本依然成立（三函数执行序、索引展开与尾块公式不变）。

### 8.1 类定义（v1）

新建 `op_kernel/arch35/conv3d_backprop_filter_v2/conv3d_dw_v2_basic_block_small_shape_arch35.h`：

```cpp
template <typename xType, int xFormat, typename dedyType, int dedyFormat, typename yType, int yFormat>
class Conv3dDwBasicBlockSmallShape
    : public Conv3dDw<xType, xFormat, dedyType, dedyFormat, yType, yFormat,
                      /*isSplitKernelHW=*/false, /*groupEnlarge=*/false> {
public:
    __aicore__ inline Conv3dDwBasicBlockSmallShape() {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR dedy, GM_ADDR y,
                                const conv_bp_v2_kernel::Conv3DBackpropFilterV2TilingData* tilingData);
    __aicore__ inline void Process();

protected:
    __aicore__ inline void InitSmallShapeTilingData(...);   // 常量派生：mCnt_/mTail_/nCnt_/nTail_/ciTail_/totalBatchdout_/usedCoreNum_
    __aicore__ inline void CalcBasicBlockIdx();             // 单轮基本块索引
    __aicore__ inline void LoadIn();                        // 搬入
    __aicore__ inline void MmadCompute();                   // mmad 计算
    __aicore__ inline void StoreOut();                      // 搬出

    uint64_t mCnt_; uint64_t mTail_;
    uint64_t nCnt_; uint64_t nTail_;
    uint64_t ciTail_;
    uint64_t totalBatchdout_;    // batch * dout
    uint64_t usedCoreNum_;       // = totalCnt
};
```

与 `Conv3dDwBasicBlockMNStreamK` 平行的兄弟类；模板参数收敛为 6 个（isSplitKernelHW/groupEnlarge 恒 false 固化）。

### 8.2 Init / Process

```text
Init(x, dedy, y, tilingData):                 // 注意：无 workSpace 参数
  InitSmallShapeTilingData(tilingData);        // 基类 InitTilingData + 单轮派生量
  xGm_/dedyGm_/yGm_.SetGlobalBuffer(...);
  dw_.Init(&tilingData->dwTiling);             // 高阶API初始化（TQue、mmad参数、hf32等）

Process():
  if (block_idx >= usedCoreNum_) return;       // blockDim=totalCnt，正常不触发，防御保留
  CalcBasicBlockIdx();                         // 单轮：本核唯一基本块的 m/n/dk 索引
  LoadIn();                                    // 1. 搬入
  MmadCompute();                               // 2. mmad 计算（内部逐子块 StoreOut）
  this->dw_.End();                             // 事件/队列回收（AIC、AIV 均执行，同现有 Process 语义）
```

`InitSmallShapeTilingData`（对应通用类 `CalBasicBlockCnt` 去掉 streamk/calRound 分支）：

```text
mCnt_  = Ceil(m_, singleShapeM_);  mTail_  = m_ - (mCnt_-1)*singleShapeM_;
nCnt_  = Ceil(n_, singleShapeN_);  nTail_  = n_ - (nCnt_-1)*singleShapeN_;
ciTail_ = tiling_->cin1G - (nCnt_-1)*tiling_->singleCoreCin;      // group=1: cin1G=ceil(ci/16)语义
totalBatchdout_ = batch * dout;
usedCoreNum_    = tiling_->usedCoreNum;                            // = totalCnt
```

`CalcBasicBlockIdx`（与 `CalBasicBlock` 的索引展开一致，realGroup=1）：

```text
basicBlockIdx = block_idx;                     // < usedCoreNum_ = totalCnt
dkIdx        = basicBlockIdx % dk;
nCoreIndx_   = (basicBlockIdx / dk) % nCnt_;
cinCoreIndx_ = nCoreIndx_;                     // group=1: cin 与 n 同核
mCoreIndx_   = basicBlockIdx / (nCnt_ * dk);
```

### 8.3 LoadIn() —— 搬入

一次性完成源地址、形状与起始索引设置（无循环、无标志位）：

```text
LoadIn():
  // 尾块实际计算量（group=1，无 pad/组尾修正，推导见 5.2.2）
  mCoreUse  = (mCoreIndx_ == mCnt_-1) ? mTail_  : singleShapeM_;
  nCoreUse  = (nCoreIndx_ == nCnt_-1) ? nTail_  : singleShapeN_;
  ciCoreUse = (nCoreIndx_ == nCnt_-1) ? ciTail_ : tiling_->singleCoreCin;

  // 偏移：batchIdx=doutIdx=groupIdx=hoCal=0（C矩阵偏移与 batch/dout 无关；A/B 起点由 API 内部按
  // batchDoutStartIdx 步进，见 ComputeNormal→UpdateSrcAddrBaseOnBatchDoutIdx）
  this->CalcOffset(0, 0, 0, dkIdx, 0);         // 复用基类（conv3d_backprop_filter_v2.h:232），NCDHW/NDHWC/DHWCN 通用

  this->dw_.SetOutBackprop(this->dedyGm_[this->offsetA_]);   // A 矩阵源（dedy）
  this->dw_.SetFmap(this->xGm_[this->offsetB_]);             // B 矩阵源（fmap）
  this->dw_.SetSingleShape(mCoreUse, nCoreUse, k_, ciCoreUse, totalBatchdout_);
      // k_ = ho*wo（基类 InitTilingData 派生）：核内 K 全量、batchDout 全量
      // → ctx.singleShapeHo_=ho、kIter_=Ceil(ho*wo, baseK)、singleShapeBatch_=batch*dout
  this->dw_.SetStartIdx(0, 0, dkIdx);           // batchDoutStartIdx=0、hoStartIdx=0
```

### 8.4 MmadCompute() —— mmad 计算

复用高阶 API 的核内 m/n 子块迭代（L0C 容量约束下子块需逐块搬出，无法整体先算后搬；
填核调整保证 N 对齐 `kh*kw*16`、`singleCoreM=blockBaseM`，故常见形态 `mIter_=nIter_=1`，
即严格单子块 LoadIn→Compute→StoreOut 顺序流）：

```text
MmadCompute():
  ConvolutionBackpropFunc::Out2L1ScalarParams params;   // 默认构造，无手工置位：
      // 首轮 GM→L1 载入标志由 UpdateMNIdxFirstIterate 自动置位（conv_bp_filter_sub_func.h:335），
      // 后续轮次由 singleShapeBatch_>1 / kIter 与 stepK*Pbuffer 关系自动推导（conv_bp_func_arch35.h:262-276）
  while (this->dw_.UpdateMNIdx(params)) {     // m/n(含dk)子块游标，越界返回 false
      this->dw_.Compute(params);              // GM→L1→L0 搬入 + Mmad，K 轴累加于 L0C（ComputeLoop）
      StoreOut();                             // 当前子块 L0C→GM
  }
  this->dw_.ctx.isFirstIter_ = true;          // 与 IterateAll 尾部复位语义对齐
```

内部流水（`dw_.Compute` → `ComputeNormal`，conv_bp_func_arch35.h:59）在小 shape 下的形态：

- `batchDout` 循环：`singleShapeBatch_ = batch*dout` 全量，**1 轮**（API 内 `UpdateSrcAddrBaseOnBatchDoutIdx` 步进 A/B 源地址）；
- `splitWo` 循环：`splitWo = wo`，**1 轮**；
- `kIter_` 循环：按 `baseK` 分块载入 L0A/L0B，Mmad 以 `cmatrixInitVal` 首块清零、后续累加 —— 属片内流水，非"轮"概念；
- K 轴跨子块的 L0C 累加深度 ≤ `batch*dout*ho*wo ≤ 65536`（C7 约束精度）。

### 8.5 StoreOut() —— 搬出

```text
StoreOut():
  this->dw_.GetTensorC(this->yGm_[this->offsetC_], 1);   // enAtomic=1，enSequentialWrite=false
```

- `enAtomic=1` 与通用主路径 `IterateAll(yGm_[offsetC_], 1)`（conv3d_dw_v2_basic_block_arch35.h:388）完全一致：
  fixpipe 对齐尾块可能多写相邻核区域（`conv_bp_filter_sub_func_store_l0c.h:132` 注释），atomic + 入口清零保证正确；
- `offsetC_` 仅与 `mCoreIndx_/cinCoreIndx_/dkIdx` 相关（`CalcBlockOffsetC`），循环内不变，一次计算多次使用。

### 8.6 与通用路径差异（头开销削减点）

| 开销项 | 通用 MN_STREAM_K 路径 | 小 shape 模板 |
| --- | --- | --- |
| calRound 多轮循环 | `for (calRound_)` + 每轮索引重算 | 单轮，无循环 |
| streamk 尾轮分支 | `CalcStreamK`（切K/确定性/跨核同步/防溢出 Barrier） | 无（编译期剔除） |
| batchdout/ho 分段循环 | 双层 `for` + 每段 `CalcOffset`/`ReCalDkCinSingleCoreShape` | 无循环，偏移一次计算 |
| pad/组尾有效性判断 | `ReCalcSingleCoreBatchDout`/`ReCalSingleShapeWithGroup` 逐段执行 | 恒真，整体省略（5.2.2） |
| workspace 检查/绑定 | streamk 时申请 `2*coreNum*l0c` 并绑定 GM | 0，入口短路 |
| 空闲核 | blockDim=coreNum，空闲核拉起后空转（含 Barrier 节流逻辑） | blockDim=totalCnt，不拉起 |
| kernel 指令形态 | 通用参数（Out2L1ScalarParams 标志、splitWo/iterateOrder 分支） | 独立精简类，路径固定 |
| 输出清零 | 保留 | **保留**（保守决策；二期免清零直写见 §12） |

### 8.7 正确性论证

1. **每输出元素恰写一次 GM**：calRound=1 + batchdout/ho 单轮 ⇒ 每核对其基本块的输出区域仅一次
   `GetTensorC` 序列；原子写与清零配合下与通用路径语义一致；
2. **无丢算**：`totalCnt = mCnt*nCnt*dk` 个基本块覆盖 `(co) × (ci*kh*kw) × kd` 全量输出（m/n/dk 三轴无损切分，
   与通用路径相同的覆盖性论证）；k 轴（batch*dout*ho*wo）在核内 L0C 全量累加；
3. **索引一致**：`CalcBasicBlockIdx` 是 `CalBasicBlock`（:317-330）在 realGroup=1 下的精确展开，
   `LoadIn` 的尾块公式是 `CalcSingleShape`/`CalSingleBasicBlock`（:339-341、:373-385）在无 pad/无 group 下的精确退化；
4. **AIV 行为**：`groupEnlarge=false` 路径下 AIV 不参与计算与同步（与通用 `CalSingleBasicBlock` 一致），
   仅入口清零阶段工作（`Conv3dDwInitOutput` 在类外执行）；
5. **dtype/format**：走 `Conv3dDw` 基类同一条 `dw_` 实现链（NCDHW/NDHWC/DHWCN、fp16/bf16/fp32(+hf32)），
   模板实例化时由编译器特化，无运行时分支新增。

---

## 9. Kernel入口分发

修改 `op_kernel/arch35/conv3d_backprop_filter_v2_arch35.h`，在 DLOAD 分支（:70-73）之后、
通用 `Conv3dDwInitOutput`+STREAM_K 段（:74-85）之前插入：

```cpp
if constexpr (conv3DDWTemplateId == TPL_SMALL_SHAPE) {
    Conv3dDwInitOutput<DTYPE_Y> opInitOutput;      // 保守决策：保留输出清零（atomic 写正确性依赖）
    opInitOutput.Init(y, &tilingData);
    opInitOutput.Process();
    opInitOutput.Destroy();

    Conv3dDwBasicBlockSmallShape<DTYPE_X, FORMAT_X, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP,
                                 DTYPE_Y, FORMAT_Y> op;
    op.Init(x, out_backprop, y, &tilingData);      // 无 workSpace
    op.Process();
    return;
}
```

- `needUserWorkspace` 逻辑（:47-52）无需修改：`TPL_SMALL_SHAPE` 不命中 winograd/streamk 条件，恒 false，
  入口对 `user1` 无要求；
- `KERNEL_TASK_TYPE_DEFAULT`（:57-61）沿用入口统一设置（3510→MIX_AIC_1_2、9201/9202→MIX_AIC_1_1）。

---

## 10. 兼容性与回退

| 场景 | 结果 |
| --- | --- |
| 准入不满足（非小 shape 属性/规格） | IsCapable=false → 依优先级落至 DLoad(8)/Winograd(9)/StreamK(10)，行为与现状一致 |
| 准入满足但 `totalCnt > core_num`（粗估漏网） | DoOpTiling 返回 `GRAPH_PARAM_INVALID` → StreamK 承接 |
| 填核调整后 L1 不可行 | 调整内部跳过该候选；全体候选失败时保持 `MultiCoreSplitMN` 初始配置（仍受第 4 步 totalCnt 校验） |
| 既有 13 个 tiling key | 编码不变（UI_LIST/SEL 尾部 append），存量二进制与下发逻辑零影响 |
| repo/知识库 tiling（GetTilingFromRepo） | 小 shape 模板不查询 repo（知识库档位面向 StreamK 模板，coreBindDirection=2）；
  若 shape 命中小 shape 准入且存在 repo 记录，将优先走本模板 —— 已确认可接受，后续如有性能回退可补充 repo 查询前置判断 |

---

## 11. 验证方案与结果（编译验证 + host UT 诊断）

```bash
# host tiling 编译（任一 arch35 目标 soc）
./build.sh --ops=conv3d_backprop_filter_v2 --soc=<ascend950系列soc> ophost

# kernel 编译（生成含 TPL_SMALL_SHAPE 组合的 kernel 实例）
./build.sh --ops=conv3d_backprop_filter_v2 --soc=<ascend950系列soc> opkernel
```

编译实测（ascend950 / dav_3510，本地 CANN cann-9.2.0，v2/v3 均已复验）：

| 判据 | 结果 |
| --- | --- |
| ophout 产物包含新增 `conv3d_backprop_filter_v2_small_shape_tiling.cpp` 编译单元（GLOB 自动纳入） | 通过：`.o` 生成并链入 `libophost_nn.so`（无告警无错误） |
| opkernel 产物中 `conv3d_backprop_filter_v2` 的 tiling key 实例数 13 → 14 | 通过：22 个 binary json 全部构建成功，每个含 14 个 tilingKey（key=3 在位） |
| `GET_TPL_TILING_KEY(TPL_SMALL_SHAPE, 0, 0, 0, 0)` 通过 SEL 合法性校验 | 通过：新增 tilingKey=3（追加于 DLOAD=2 之后），既有 key（0/1/2/256/257/512/513/768/769/1024/2048/263168/264192）编码零变化 |
| kernel 实例任务类型 | taskRation 1:2（MIX_AIC_1_2，3510）符合 ASCENDC_TPL_MIX_AIC_VALUE 设定 |

host UT 诊断（120核，`tests/ut/op_host/arch35/test_..._arch35_tiling.cpp` 内 `ttk_diag_*` 用例）：

| 用例 | tiling结果 | 结论 |
| --- | --- | --- |
| TTK上报原始 case（pads=[0,0,1,1,1,1]，bf16 NCDHW） | key=1（MN_STREAM_K），baseN=144/singleCoreCin=16/splitWo=8 | pads 非全 0 被准入正确拒绝，回退 StreamK；正确 tiling 下 B 搬入 dValue=16（非 1），dValue=1 系 TTK 侧 tiling 数据非本代码产出 |
| pads=0 变体（x=[16,512,1,10,10]） | key=3，block_dim=96，baseM=240/baseN=144（144%144==0）、singleCoreCin=16、al1/bl1/al0/bl0=2、cl0=1 | 小 shape 准入生效；v3 kernel 实际启用 L1 双集+L0 双半区+L0C 全区视图 |

说明：ascend960pr 在本地工具链不受支持（`config.cmake` 支持列表无 ascend960pr），9201/9202 宏路径与 3510 共用同一
kernel 源，由既有模板同等覆盖；如需 960 编译验证需在支持的工具链环境执行。
构建日志中其他算子（如 conv3d_transpose_v2）的 binary 失败为该工作区存量问题，与本设计无关（git status 确认无改动）。

遗留事项：6 个存量 UT 用例期望过期（合法抢占致 key 0/1→3：`convPlan1_000002_deterministic`、`3DDW_all_1`、
`DilationMin/Max`、`StrideMin`），期望 tilingKey/tilingData 待更新（准入收窄后已由 9 例收敛至 6 例）。

后续补充验证建议（非本期）：

- 更新上述 6 例期望值并补充正反例用例（小 shape → key=3、streamkType=0、usedCoreNum=totalCnt、
  singleCoreBatchDout=batch*dout；pad≠0/group≠1/累加轴超限 → 落 StreamK key）；
- ST：`tests/st/arch35/ttk_kernel_conv3d_backprop_filter_v2.csv` 增补小 shape 用例（如
  `co=64,ci=64,kd/kh/kw=1或3,batch=1,ho=wo=16,pad=0,stride=1,dil=1,group=1`）。

---

## 12. 风险与二期优化

| 项 | 说明 | 缓解 |
| --- | --- | --- |
| 填核调整的分核数选择 | 纯启发式（totalCnt 最大化 + 同分核数取大块），未做 M/N 重搬代价精确建模 | 候选规模小、规则保守；后续可按 MTE2 次数建模（参照 `CalcMte2CountPerCore`） |
| atomic 写依赖清零 | 保守保留 `Conv3dDwInitOutput`，清零+全核同步仍是最大固定头开销 | 二期"免清零直写"：`GetTensorC(y, 0)` + 入口跳过清零；前置条件为逐一验证
  `LoadL0c2Gm` 各路径（NCDHW/NDHWC/DHWCN × dk 分核）`nSize` 取真实值、无跨核对齐越界写，必要时叠加
  M/N 对齐准入（如 `co%16==0 && ci%16==0`），并以 UT/ST 全量回归护航 |
| 与 Winograd 的域重叠 | 小 shape 2D 3x3 pad=0 用例改走本模板 | 已确认接受；若性能回退可将本模板优先级调至 Winograd 之后（需腾挪档位） |
| 累加精度 | 单轮 L0C 累加深度 ≤ 65536，与通用分段单段深度上限一致 | C7 已硬约束 |
| 960 workspace | DLoad 同为 0，判定 dw_ 路径无 16M libapi 依赖 | 对齐 DLoad；若 960 实测异常，比照 StreamK 补 `WORKSIZE` |

---

## 附录A：文件变更清单（v3 现状）

| 操作 | 文件 | 变更 |
| --- | --- | --- |
| 新增 | `op_host/op_tiling/arch35/conv3d_backprop_filter_v2_small_shape_tiling.h` | 小 shape tiling 类声明 |
| 新增 | `op_host/op_tiling/arch35/conv3d_backprop_filter_v2_small_shape_tiling.cpp` | IsCapable（含 C2/C10 收窄与 C11 整除校验）/DoOpTiling/填核调整/GetTilingKey/GetWorkspaceSize + `REGISTER_TILING_TEMPLATE(..., 7)` |
| 新增 | `op_kernel/arch35/conv3d_backprop/small_shape/conv_bp_small_shape_config.h` | config（形状/块档/5个pbuffer字段）+ 三模块共享 ctx + 常量 |
| 新增 | `op_kernel/arch35/conv3d_backprop/small_shape/conv_bp_small_shape_load.h` | LoadIn：A/B 双 Dn2Nz（GM→L1） |
| 新增 | `op_kernel/arch35/conv3d_backprop/small_shape/conv_bp_small_shape_compute.h` | MmadCompute：LoadData2D/LoadData3D + Mmad（L0C 全量累加） |
| 新增 | `op_kernel/arch35/conv3d_backprop/small_shape/conv_bp_small_shape_store.h` | StoreOut：fixpipe NCDHW 两变体直出 + atomic |
| 新增 | `op_kernel/arch35/conv3d_backprop/small_shape/conv_bp_small_shape.h` | 串联类：pbuffer 联动缓冲乒乓（L1集/L0半区/L0C视图）+ 自管理事件链 |
| 新增 | `op_kernel/arch35/conv3d_backprop_filter_v2/conv3d_dw_v2_basic_block_small_shape_arch35.h` | op 级薄 wrapper：dwTiling→config 装配 + 纯 Cube 守卫（无 dw_ 依赖） |
| 新增 | `docs/Conv3DBackpropFilterV2SmallShapeDesign.md` | 本设计文档 |
| 修改 | `op_kernel/arch35/conv3d_backprop_filter_v2/conv3d_backprop_filter_v2_tiling_key.h` | `TPL_SMALL_SHAPE=4`；UI_LIST 与 SEL 各尾部追加 1 项 |
| 修改 | `op_kernel/arch35/conv3d_backprop_filter_v2_arch35.h` | include 新头文件；新增 TPL_SMALL_SHAPE 分发分支（保留入口清零） |
| 修改 | `tests/ut/op_host/arch35/test_conv3d_backprop_filter_v2_arch35_tiling.cpp` | +120 核 compile_info 常量、DiagOneCase 诊断函数、2 个 TTK 复现 diag 用例 |

## 附录B：TilingKey组合表（现有 13 + 新增 1）

| # | conv3DDWTemplateId | isSplitKernelHW | groupEnlarge | winogradTilingFlag | winogradResidentFlag | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| 1~8 | STREAM_K / MN_STREAM_K | 0/1 | 0/1 | DISABLE | 0 | 既有 |
| 9~12 | STREAM_K | 0 | 0 | TILE_1/TILE_2 | FMAP/DY | 既有（winograd） |
| 13 | DLOAD | 0 | 0 | DISABLE | 0 | 既有 |
| **14** | **SMALL_SHAPE(4)** | **0** | **0** | **DISABLE** | **0** | **新增** |

---

## 13. Kernel侧v2重构：脱离dw_模板链的精简实现（small_shape目录）

### 13.1 重构目标

v1版小shape kernel类仍复用 `dw_` 通用模板链（`UpdateMNIdx/Compute/GetTensorC`），
其 `ComputeNormal/ComputeLoop` 携带大量对小shape恒假的分支（streamk尾轮、splitWo多轮、
pad/组尾跳算、n/m子块游标、stepKa/Kb预取状态机、groupEnlarge路径等）。v2按tiling策略
重写为独立的 LoadIn / MmadCompute / StoreOut 三模块子函数，**不调用任何dw_模板函数**，
消除非本模板的冗余计算与分支。

### 13.2 文件归档（op_kernel/arch35/conv3d_backprop/small_shape/）

| 文件 | 职责 |
| --- | --- |
| `conv_bp_small_shape_config.h` | `SmallShapeConfig`（tiling直传形状/块档）+ `SmallShapeCtx`（三模块共享上下文：量纲派生、本核段长、GM/L1/L0视图）+ 公共常量（SS_C0=16、mmad小块barrier阈值2550、事件id分配） |
| `conv_bp_small_shape_load.h` | **LoadIn**：GM→L1双条Dn2Nz。A(dedy)=[本轮K分块howo行×cout段]；B(fmap)=[分块窗口覆盖hi行patch(含hk-1窗尾)×ci段]，NZ目的布局与load3d的fmatrix视图[c1g][h][w][c0]一致 |
| `conv_bp_small_shape_compute.h` | **MmadCompute**：L1→L0+Mmad。A走LoadData2D转置（kStep=dstStride=Ceil(mLen,16)、mStep=srcStride=Kpad/16）；B走LoadData3D单命令（l1H=patch行数、mStartPt=块起点行内wo偏移、channelSize=Ceil(nLen,hk·wk·16)·16、repeat={0,1,0,Ceil(nLen,16)}）；Mmad(m=mLen==1?16:mLen, n=nLen, k=kLen)，cmatrixInitVal仅首块，小块补PIPE_M |
| `conv_bp_small_shape_store.h` | **StoreOut**：L0C→GM fixpipe单次。dhwK==1走ROW_MAJOR（(ci,co)→(co,ci)，dstStride=cin）；否则COLUMN_MAJOR（baseN整除保证单路径，dnNum=mLen、mSize=hwK、nSize=ciSlice真实段长截断尾组garbage）；atomic包裹 |
| `conv_bp_small_shape.h` | 串联类：Init（事件预置+本核基本块派生）/Process（batch·dout外轮×K分块内轮，末轮M_FIX后块尾单次StoreOut）/End（对称消费残留Set） |
| `../conv3d_backprop_filter_v2/conv3d_dw_v2_basic_block_small_shape_arch35.h` | op级薄wrapper：dwTiling→config装配 + 纯Cube守卫（AIV跳出；无dw_、无Conv3dDw基类），模板参仅SrcT |

### 13.3 准入收窄（配合精简实现，host侧）

在原准入（group=1/pad=0/stride=1/dilation=1、累加轴≤65536、wo≤512、totalCnt≤coreNum）之上追加：

| 条件 | 理由 |
| --- | --- |
| dtype∈{fp16,bf16}（排除fp32） | 排除fp32全套特判（channelSize=8、LoadL12L0bFp32重复搬运、A1NZ规格差异） |
| x/dedy/y 均为 NCDHW | 排除NDHWC/DHWCN双套搬入（Nd2Nz）与fixpipe布局分支；非NCDHW回退streamk |
| `blockBaseN % (hk·wk·16) == 0` | 保证singleCoreN==baseN（核内nIter_=1、nLen恒hwK整倍）；fixpipe恒走COLUMN_MAJOR单路径；5x5等hwK>16规格回退streamk |

### 13.4 缓冲与事件（自管理，无dw_/TQue依赖）

- **L1**：单缓冲连续布局，B区[0,bMax)+A区[bMax,bMax+aMax)（按本核段长取分块占用上界；
  tiling的L1校验保证AL1+BL1界和≤L1）。事件对 MTE2_MTE1/MTE1_MTE2 = id2；
  MTE2(k+1)与M(k)天然重叠（MTE1(k)读毕即释放L1）
- **L0A/L0B**：双半区ping-pong（M_MTE1/MTE1_M = id0/1），MTE1(k+1)与M(k)重叠；
  分块占用=Ceil(段长,16)·16×Ceil(kLen,16)，由GetBaseK的L0半区约束保证不越界
- **L0C**：全区单视图（CO1），M_FIX=id0单次同步（末个Mmad→fixpipe）
- **End**：对称消费Init预置与末轮残留Set，防flag污染同核后续kernel
- **AIV**：不触碰任何事件（Init/Process/End均在AIC守卫内成对执行）

### 13.5 与v1（dw_链）对照

| 项 | v1（dw_链） | v2（small_shape模块） |
| --- | --- | --- |
| 模板函数调用 | UpdateMNIdx/Compute/GetTensorC/End | 无（纯原语Dn2Nz/LoadData2D/LoadData3D/Mmad/Fixpipe） |
| 分支 | ComputeNormal/ComputeLoop携带splitWo/pad跳算/子块游标/预取状态机等 | 全部按准入证明为恒假，直接展开 |
| 事件/队列 | dw_.Init的TQue体系 | 自管理SetFlag/WaitFlag成对链 |
| 基类 | Conv3dDw（携带dw_通用ctx） | 无基类，独立config/ctx |

### 13.6 验证结果（ascend950编译+UT）

- 全部22个dtype/format binary以v2代码重编通过（14 tilingKey含key=3，0失败）；
- host UT诊断用例（120核）：
  - 用户TTK原case（pads=[0,0,1,1,1,1] bf16 NCDHW）：tiling key=1（MN_STREAM_K），
    baseN=144/singleCoreCin=16/splitWo=8——与收窄前一致（pads非全0正确回退）；
  - pads=0变体（x=[16,512,1,10,10]）：key=3（小shape），block_dim=96，
    baseN=144（144%144==0）、singleCoreM=240（填核mCnt=3×nCnt=32=96）、singleCoreCin=16——
    v2 kernel取值与v1完全一致，可据此推B矩阵搬入dValue=16（非1）。
- 存量UT期望值过期（合法抢占致key 0/1→3）由9例收敛至6例（NDHWC/fp32例已回退streamk）：
  `convPlan1_000002_deterministic`、`3DDW_all_1`、`DilationMin/Max`、`StrideMin`，
  待更新期望tilingKey=3与tilingData。

---

## 14. Kernel侧v3：按tiling pbuffer开启double buffer

### 14.1 联动开关

| tiling字段 | v2行为 | v3行为 |
| --- | --- | --- |
| `al1Pbuffer`/`bl1Pbuffer` | L1单缓冲（MTE2(k+1)需等MTE1(k)读毕） | **L1缓冲集乒乓**，深度`l1Db=min(al1,bl1)`收敛[1,2]：双缓冲时MTE2(k+1)仅等MTE1(k-1)，形成MTE2/MTE1/M三级流水 |
| `al0Pbuffer`/`bl0Pbuffer` | L0A/L0B固定双半区 | 半区乒乓按`l0Db=min(al0,bl0)`开关（=1单区/=2半区），MTE1(k+1)与M(k)重叠 |
| `cl0Pbuffer` | L0C全区单视图（忽略） | 视图按cl0Pbuffer分半（=2取L0C/2）；**无乒乓对象**——单子块全核L0C累加+块尾单次fixpipe，不存在可重叠的下一计算 |

### 14.2 L1集布局与容量

- 集s：B区`[s*setStride, +bMax)` + A区`[+bMax, +aMax)`；`setStride=bMax+aMax`（bMax/aMax按本核段长取分块占用上界，32B对齐）
- 容量安全：tiling的L1校验为`dbL1A*AL1+dbL1B*BL1 ≤ L1`（元素×dtype），`l1Db=min`下集足迹
  `l1Db*(aMax+bMax) ≤ min(dbA,dbB)*(AL1+BL1)*dtype ≤ L1`恒成立
- A/B同轮装载（LoadIn双Dn2Nz）同轮消费（MmadCompute双装载），故深度取min——单侧开双缓冲无收益

### 14.3 事件协议（不同HardEvent对id空间独立，参照DLoad S9）

| 事件对 | id | 语义 |
| --- | --- | --- |
| `MTE2_MTE1`/`MTE1_MTE2` | L1集索引0/1 | 集数据就绪/集空闲（供l1Db轮后的MTE2） |
| `M_MTE1`/`MTE1_M` | L0半区索引0/1 | 半区空闲/半区数据就绪 |
| `M_FIX` | 0 | 末个Mmad→块尾fixpipe单次同步 |

- Init预置：仅**在用**集/半区Set（未用者不预置不消费，防End空等死锁）
- 乒乓序：`chunkSeq`跨batch·dout轮持续递增取`& (db-1)`，保证严格交替
- End：对称消费各在用集/半区末轮残留Set + 未用半区/集的Init预置

### 14.4 验证（ascend950）

- 22个binary全部重编通过（14 tilingKey含key=3，0失败）；
- UT诊断（120核pads0变体）：tiling不变——`al1Pbuffer=2/bl1Pbuffer=2/al0Pbuffer=2/bl0Pbuffer=2/cl0Pbuffer=1`，
  即v3 kernel实际启用L1双集+L0双半区+L0C全区视图；
- 存量UT失败仍为已知6例期望过期（合法抢占key 0/1→3），与本改动无关。
