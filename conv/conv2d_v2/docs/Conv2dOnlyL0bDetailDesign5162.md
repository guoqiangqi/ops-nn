# Conv2d only_l0b 详细设计（Ascend 5162 · 阶段 3）

> 上游：`Conv2dOnlyL0bDesign5162.md`（设计方案 + §9 自评审记录）。本文给出实现级细节：模块结构、函数清单、调用流程、布局与偏移公式、事件序列、边界处理、分发集成。

## 1. 模块结构

| 文件（新增） | 内容 |
|---|---|
| `conv/conv2d_v2/op_kernel/arch5162/conv2d_only_l0b.h` | 模板类 `Conv2dOnlyL0b` 全量实现（单文件自足，公共助手从 arch35 conv_util.h 复用） |
| `conv/conv2d_v2/tests/ut/op_kernel/conv2d_only_l0b_tiling_def.h` | 测试 tiling 数据构造（阶段 5 ST 用） |

改动文件（host 薄层 + 分发，见 §10）：`conv2d_v2.cpp`、`conv2d_v2_tilingkey.h`、`conv_tilingkey.h`、`conv2d_v2_base_tiling_tilingkey.cpp`、`conv2d_v2_5162_def.cpp`。

## 2. 模板与类结构

```cpp
template <typename FmapT, typename WeightT, typename BiasT, typename OutT,
          bool IsNHWCin, bool IsNHWCout>          // a16w16: half/half/half/half; a8w8: int8×4
class Conv2dOnlyL0b {
public:
    __aicore__ inline Conv2dOnlyL0b() = default;
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y, GM_ADDR tiling);
    __aicore__ inline void Process(GM_ADDR y, GM_ADDR x);
private:
    // —— Init 一次量（成员，≤20 个）——
    const Conv2DTilingData* tiling_;
    GlobalTensor<FmapT> fmapGm_;   GlobalTensor<WeightT> filterGm_;
    GlobalTensor<BiasT> biasGm_;   GlobalTensor<OutT> yGm_;
    GlobalTensor<float> reluGm_;   GlobalTensor<uint64_t> scaleGm_;   // SCALAR 场景 Init 读一次
    float reluScalar_;  uint64_t deqScalar_;                          // GM 标量读缓存
    // L1 偏移链（字节）
    uint32_t al1Off_, bl1Off_, biasOff_, scaleOff_, reluOff_;
    uint32_t al1Bytes_, bl1Bytes_, biasBytes_;
    // 派生常量（Init 算齐）
    uint32_t kTotal_, kIters_, kL0_, nL0_, hoL0_, woL0_, mChunks_;
    uint32_t hoTail_, woTail_, nTail_, cinTail_, kL0Tail_;
    uint32_t hiLoad_, wiLoad_, padT_, padB_, padL_, padR_;
    uint32_t mStepAlign_, cinBlkElems_;      // mAlign、k0×hiLoad×wiLoad（A1 cin 块步长）
    bool isL0BFullLoadable_, hasBias_, allPad_[MAX_MCHUNKS];  // allPad 按 chunk 预计算
};
```

- 上下文传递：热路径函数以**少量标量参数**（nOff/curN/curM/curWo/kIter/b2Buf/resBuf）+ 成员 const 读取，无 22 参数结构体（成员已收敛至 Init 一次量，读成员等价读常量）。
- `TileCtx` 结构体取消：成员即 chunk 不变量（单 chunk 场景），避免双层间接。

## 3. tiling 数据消费清单（复用 `Conv2DTilingData` 字段）

| 字段 | 语义（only_l0b 约定） | Init 用法 |
|---|---|---|
| `kAL1` | = `kTotalAlign`（A1 全载，host 保证） | 校验 |
| `kBL1`/`nBL1` | = `kTotalAlign`/`Co`（B1 全载） | 校验 + B1 字节数 |
| `kL0` | = `k0×kW×kH`（PR 5162 语义） | K 块步进 |
| `nL0` | N tile 宽度（B2 容量内） | N tile 循环 |
| `hoL0`/`woL0` | M chunk 尺寸 | M chunk 循环 |
| `aL1SpaceSize` | A1 字节数（host 算） | L1 布局校验 |
| `singleCoreHo/Wo/Co/Ci` | 单核=全局（groups=1, 单核） | 尾块 |
| `orgHi/Wi/Ho/Wo`、`strideH/W`、`dilationH/W`、`kernelH/W`、`padT/B/L/R` | 卷积属性 | 窗口/配置 |
| `hasBias`、`quantMode0`、`reluMode0`、`clipMode0`、`offsetx`、`deqScaleValue`（如有） | 后处理 | 路径选择 |

## 4. 函数清单

| 函数 | 签名要点 | 职责 |
|---|---|---|
| `Init` | `(x, filter, bias, y, tiling)` | tiling 解析与派生量计算、L1 偏移链、GM 标量读缓存、`SetConvFMatrix/SetConvPadding/SetFixPipeReluAlpha/SetFixPipeClipRelu` 全局一次配置 |
| `SetupL1Layout` | `()` | 计算 §5 偏移链 + 容量断言（≤512KB） |
| `LoadFmapFull` | `(batchIdx)` | NHWC：Dn2Nz 单块（`dnNum=1, nValue=hiLoad×wiLoad, dValue=cinAlign, srcDValue=orgHi×orgWi`）；NCHW：Nd2Nz（参考 arch35 `LoadFmapL1HwMode` NCHW 分支）；`Set<MTE2_M>(EVT_A1_DONE)` |
| `LoadWeightFull` | `()` | FZ 全载 B1（整块 DataCopyPad 或跨 n1 strided，镜像 PR `LoadBL1FZ`） |
| `LoadBiasScaleReluL1` | `()` | bias/scale/relu 逐段 GM→B1（`DataCopyPad` + 右 pad，**免 InitConstValue 清区**——消费端按实际长度读）；完成后 `Set<MTE2_M>` |
| `LoadBiasToBT` | `(nOff, curN)` | `Wait<MTE2_M>(EVT_BIAS_DONE)` → DataCopy L1→BT（块长 `curN×sizeBias/32B`）→ `Set<MTE1_M>(EVT_BIAS_L1)` |
| `LoadScaleReluFB` | `(nOff, curN)` | vector 场景：L1→FB（`postProcBufBlock=PRE_QUANT/PRE_RELU`，块对齐 128B/64B）+ `SetFixPipeConfig(preQuantAddr=phyAddr/128, preReluAddr=phyAddr/64, shiftValue=42, restorationCtrl=1)` |
| `RunTile` | `(mChunk, nOff, curM, curN)` | 单 (M,N) tile 的 K 块循环 + ConvFix 累加 + 末块直出（§7 伪代码） |
| `DoConvFix` | `(kIter, b2Buf, resBuf, curN, biasOn, isLast)` | 组装 `ConvFixBitModeParams`（Cin=cinTail/常规、BiasMatrixInitVal/Broadcast、DependEnable、末块 PreQuant/PreRelu）+ `Wait<FIX_M>` → ConvFix → `Set<M_FIX>` |
| `DoLoadBL0` | `(kIter, nOff, b2Buf, curN)` | `Wait<M_MTE1>` → `LoadData<B2,B1>`（mStartPos=nOff/16、mStep=curNAlign/16、kStart/kStep 按 k0 块）→ `Set<MTE1_M>+Wait<MTE1_M>` |
| `FullLoadBL0` | `(nOff, curN)` | 一次 `LoadData<B2,B1>` 全量（`isL0BFullLoadable_` 时 N tile 级一次，M chunk 循环零 B2 搬运） |
| `DoFixpipe` | `(mChunk, nOff, curM, curN)` | `FixpipeParamsV516` 组装（§8）+ `Fixpipe<OutT,OutT,cfg>` → `Set<FIX_M>` |
| `CalcOutOffset` | `(mChunk, nOff)` | NCHW：`cOff×HoWo + hOff×orgWo + wOff`（+batch 基址）；NHWC：待 O6 |
| `Drain` | `()` | 收尾：等齐 CO1 两半区 `FIX_M/M_FIX` 往返（§6 序列 ⑦） |

## 5. L1 布局与偏移公式

```
L1 512KB 预算：[A1: AlignB(cinAlign, k0Fmap)×hiLoad×wiLoad×sizeF] 
              → [B1: AlignB(Co,16)×kTotalAlign×sizeW]
              → [bias: AlignB(Co×sizeBias,32)] → [scale0: …] → [relu0: …]
偏移链 Init 一次生成；容量断言 sum ≤ 524288。
CO1(256KB) 框架位置；res 半区 = flag&1 × 128KB，int32 视图/末块 b16 视图同址。
```

- A1 NZ 布局：`[cin0 块: hiLoad×wiLoad][cin1 块: …]`，cin 块步长 `cinBlkElems_ = k0×hiLoad×wiLoad`（元素）。
- B1 FZ 布局：`[k0 块 × 32B 行 × n1×16]`，`nL1DivBlockSize = AlignB(Co,16)/16`（N 块 stride）。

## 6. 事件序列

```
Init 后:  Set<MTE1_M>(EVT_B2_BUF0/1)                       ① priming（两半区初始可用）
Stage:    Wait<MTE2_M>(A1/B1/BiasDone) → BT/FB 装载
稳态(每 tile):
  ② Wait<M_MTE1>(b2Ev) → LoadBL0 → Set<MTE1_M>(b2Ev) → Wait<MTE1_M>(b2Ev)
  ③ Wait<FIX_M>(resEv)[非首两 tile] → ConvFix → Set<M_FIX>(resEv) → Set<M_MTE1>(b2Ev)
  ④ Fixpipe → Set<FIX_M>(resEv)
A1 覆写(多 batch): Wait<M_MTE2>(EVT_A1_DONE) → LoadFmapFull → Set<MTE2_M>   ⑤
收尾: 两半区各 Wait<FIX_M> ↔ Set<M_FIX> 一轮                                  ⑥
```

> ③ 的 `Wait<FIX_M>` 仅在 res 半区被前序 tile 的 Fixpipe 占用时发生（首两个 tile 免等）；O5：PR 中 `Mad` 尾块的 `Set+Wait<M_FIX>` 自握手语义待核实，若为必需则照抄进 `DoConvFix`。

## 7. 核心循环（N tile 外层 → M chunk → K 块）

```cpp
// N 在外：FullLoadBL0 时 B2 每 N tile 仅载一次，M chunk 全复用
for (uint32_t nOff = 0, nTile = 0; nOff < co; nOff += nL0_, nTile++) {
    uint32_t curN = min(nL0_, co - nOff);                 // nTail 循环外预算
    SetConvKernelNum(curN);                               // 增量：仅 KernelNum
    LoadBiasToBT(nOff, curN);
    if (vectorQuant || vectorRelu) LoadScaleReluFB(nOff, curN);
    if (isL0BFullLoadable_) FullLoadBL0(nOff, curN);      // N tile 级一次
    for (uint32_t mc = 0; mc < mChunks_; mc++) {
        uint32_t curM = …; uint32_t curWo = …;            // ho/woTail 预算表
        if (mc 影响窗口) UpdateFMatrixStepPos(mc);         // h/wStartPos 增量
        if (!isL0BFullLoadable_) { /* B2 乒乓在 RunTile 内 */ }
        RunTile(mc, nOff, curM, curN);                    // K 块循环 + ConvFix
        DoFixpipe(mc, nOff, curM, curN);                  // 与下 tile 的 LoadBL0 重叠
    }
}
Drain();
```

`RunTile` 内 K 块循环：`kIters_ = kTotalAlign / kL0_`（尾块 `cinTail_ = cinAlign % k0`，为 0 取 k0）；A1 读偏移 `kIter × cinBlkElems_`；B2 chunk 偏移（FullLoad 时）`kIter × curNAlign × kL0_`。

## 8. Fixpipe 参数（NCHW 输出，PR 语义）

```cpp
FixpipeParamsV516 fp;
fp.nSize = curN;  fp.mSize = (woL0_ < wo) ? curWo : curM;   // W 分裂: mSize=curWo
fp.srcStride = mStepAlign_;                                  // CO1 行对齐步长
fp.dstStride = orgHo_ * orgWo_;                              // NCHW: N 块间 Ho×Wo
fp.params.ndNum     = (woL0_ < wo) ? curHo : 1;              // W 分裂 Dn 数
fp.params.srcNdStride = (woL0_ < wo) ? curWo : 0;
fp.params.dstNdStride = (woL0_ < wo) ? singleCoreWo : 0;     // NCHW: W 方向 stride
Fixpipe<OutT, OutT, CFG_COLUMN_MAJOR_FIXED_POINT>(yGm_[CalcOutOffset(mc,nOff)], l1Res, fp);
```

## 9. 边界与尾块清单

| 项 | 处理 |
|---|---|
| cin 尾块（cinAlign % k0 ≠ 0） | `ConvFixParams.SetCin(cinTail_)`（末 K 块）；A1 已按 k0Fmap 对齐零填 |
| nL0 尾块（co % nL0 ≠ 0） | `curN`、`SetKernelNum(curN)`、BT/FB 按.curN 长度、`mStep=AlignB(curN,16)/16` |
| ho/woL0 尾块 | `curM/curWo` 预算表（Init 一次算齐数组），fmatrix StepPos 增量 |
| allPad chunk（窗口全 padding） | Init 预计算 `allPad_[mc]`；该 chunk 跳过 ConvFix，Fixpipe 前置零——简化：直接照常计算（A1 对应窗口为零值区，SetConvPadding 保证），仅跳过越界告警路径 |
| a8w8 | `SetConvPadding(offsetx)`、PreQuant=REQS8、k0=32（kIters/cinBlk 相应变化） |
| 无 bias | ConvFix 首块用无 bias 变体（`BiasMatrixInitVal=true`） |
| batch>1 | 顺序：外层 batch 循环 + ⑤ A1 覆写同步；B1/bias/scale 不重载 |

## 10. 分发集成（D2 薄层）

**已落地（本地 master，纯增量、零共享代码修改）**：
1. `conv_tilingkey.h`：仅新增 `#define CONV_ONLY_L0B 3`（2bit 内；供 conv2d_v2.cpp 5162 分支引用）。
2. `conv2d_v2.cpp`：5162 守卫下 `SmallKernel == CONV_ONLY_L0B` → `Conv2dOnlyL0b<DTYPE_X, DTYPE_FILTER, biasType::T, DTYPE_Y, isNHWCin>` 分发（含 include）。位于 `CONV2D_V2_ASWT_FULL_MN_DISPATCH()`（非 9201/9202 为空操作）之后、small kernel 分发链之前。
3. `op_kernel/arch5162/conv2d_only_l0b.h`：模板实现（a16w16/a8w8 × NCHW/NHWC 输入，NCHW 输出）。
4. 本地语法验证：dav-c310 + 9.2 API stub（`/tmp/opencode/ol0b2`，真机编译前兜底手段）4 组实例全量编译通过。

**关键决策**：SmallKernel 取值表（`ASCENDC_TPL_UINT_DECL/SEL`）**不在共享 tilingKey 结构上扩展**——该结构多芯片公用，在共享宏里引入 `__NPU_ARCH__ == 5162` 分支或重写取值行，会给其他芯片引入无意义的文字性变更与维护摩擦；且 PR 合入前 5162 并非注册构建目标、扩展无收益。当前 `CONV_ONLY_L0B` 分支在无取值表扩展时为 constexpr 死分支（所有实例 SmallKernel ≠ 3，编译期消除），零代价。

**待 PR #9914 合入后落地（host + 5162 专属选择宏）**：
1. `conv2d_v2_tilingkey.h` 的 5162 专属 `CONV2D_CONV_TO_L1_SEL`（PR 引入，仅 5162 编译参与）：`SmallKernel` 维从固定 `NOT_SMALL` 扩展 `NOT_SMALL / ONLY_L0B` 两值——只改 5162 宏，不碰共享结构。
2. `conv2d_v2_base_tiling_tilingkey.cpp` 的 `GetSmallKernelVal()` 加 5162 分支（`NpuArch::DAV_5162` 判据，本地枚举无此值故不能预置）：
```cpp
if (opInfo_->npuArch == NpuArch::DAV_5162 && <only_l0b 条件>) { return CONV_ONLY_L0B; }
// only_l0b 条件：groups==1 && batch 顺序可接受 && fmap 全载(kAL1==kTotalAlign)
//   && weight 全载(kBL1==kTotalAlign && nBL1==Co) && FZ weight
//   && dtype∈{fp16×fp16,int8×int8} && 输入/输出 NCHW && 非 disContinuous
```
3. `conv2d_v2_5162_def.cpp`：按 O2/O6 结论补 a8w8 dtype 组合；NHWC 输出组合待 O6。

**ST 用例**：`tests/st/arch5162/ttk_kernel_conv2dv2_only_l0b_st.csv`（15 例，覆盖 singleK 直出 / K 累加 / N tile / nL0 尾块 / cin 尾块 / M chunk+W 分裂 / stride+dilation / 无 pad / 多 batch / B2-slab 快路径 / kIters=16 乒乓压力 / a8w8×3）。全部 NCHW-in + FZ + NCHW-out；每例已验证 L1 预算（A1+B1 ≤ 512KB）。容量临界例 ol0b_008（A1+B1≈378KB）观察 tiling 边界。

## 11. 开放问题（进入阶段 4 前需关闭）

| 编号 | 问题 | 关闭方式 |
|---|---|---|
| O4 | ConvFix 单次 K 跨度（`SetCin` 与 B2 内容关系） | 对照 PR `ReduceOneK` + 9.2 头文件；影响 `RunTile` 是否可合并 K 块 |
| O5 | `SetDependEnable` 链、`Mad` 尾块 `Set+Wait<M_FIX>` 自握手 | 同上；影响 §6 序列 ③ |
| O6 | **NHWC 输出**：PR 5162 `CopyOut` 的 `dstStride=HoWo/dstNdStride=singleCoreWo` 为 NCHW 语义，NHWC 分支无偏移计算，疑似未完成 | 与 PR 作者/9.2 头文件确认 `FixpipeParamsV516` 的 ROW_MAJOR 语义（`dstStride` 应为 effectiveCout、`dstNdStride` 应为 singleCoreWo×cout？）；关闭前 stage 1 ST 以 NCHW 输出为准 |
| O7 | NCHW fmap 输入的 Nd2Nz 在 5162 的可用性 | arch35 同型 API 平移，编译期验证；不可用则 stage 1 仅 NHWC 输入（def 组合调整） |

## 12. 实现状态（阶段 4 完成记录）

| 项 | 状态 |
|---|---|
| `conv2d_only_l0b.h`：Init/L1 布局/全载搬运（NCHW-in Dn2Nz + NHWC-in Nd2Nz，NCHW-out） | ✅ |
| K 块循环 + ConvFix 累加（singleK 直出/首块 bias/尾块 PreQuant）+ Fixpipe | ✅ |
| bias/BT 路径（scalar restore deq=1.0；quant/relu/clip 属 extend_conv2d，见 §4 范围修正） | ✅ |
| a8w8（offsetx padding、REQS8、k0=32） | ✅（def 侧 dtype 待 O2） |
| 尾块（cin/nL0/ho/wo）+ stride/dilation 窗口 + 多 batch 顺序 | ✅ |
| B2 供给双模式：slab 全载快路径 + 8KB 乒乓（kIter&1） | ✅ |
| 分发：tilingKey 值/取值表/conv2d_v2.cpp 分支（5162 守卫） | ✅（host 薄层待 PR，§10） |
| 本地语法验证（dav-c310 + 9.2 stub，4 实例全量编译） | ✅ |
| 真机编译 + ST | 用户执行（用例见 §10；重点观察 O4/O5/O6 标注点） |

**范围修正记录**：conv2d_v2 kernel 入口为 `(x, filter, bias, y, nullptr)`，scale/relu 张量仅存在于 extend_conv2d——阶段 1 量化/激活收窄为"bias + 标量复原（deq=1.0）"，VECTOR/SCALAR quant-relu/clip 的 FB 机制随 extend_conv2d 接入时补（原 §4"做"清单对应项移出）。

**阶段更新（ExtendConv2D + scale 适配）**：Process 新增 `const ExtendParams*` 参数（conv2d_v2 传 nullptr，extend_conv2d 传真实张量）。SCALAR_QUANT 读 scale GM 值覆盖 deq 默认 1.0；VECTOR_QUANT 全载 scale 到 L1（新增 scaleOff_/reluOff_ L1 槽位），per-N-tile 从 L1 切片拷 FB（ppbuf，PRE_QUANT 块模式）并重设 SetFixPipeConfig(preQuantAddr)；SCALAR_RELU / VECTOR_RELU / clip 同理。PreQuantMode 升级为支持 Vector/Scalar 两态。所有 BT/FB 拷贝严格排在首块 B2 供给之后（MTE1 顺序队列，B2 长 BT 短）。extend_conv2d.cpp 已接 ONLY_L0B 分发（与 conv2d_v2.cpp 同构，多传 &extendParams）。全载改切分（Cin-split）将作为独立第三模板落地，不与现有模板混编（避免热路径分支增大 scalar bound）。

## 13. PR #9914 接口/指令参数对照审计记录（真机编译前）

逐项核对 PR 5162 实现与本地模板，**修正 5 处**后通过 stub 编译复验：

| 项 | 结论 |
|---|---|
| ConvFix 3/4 型变体、C 操作数半区交替、末块 OutT 同址视图、InitVal/Broadcast/Cin/DependEnable/PreQuant 语义 | ✅ 与 PR 一致 |
| SetConvKernel（含每 N tile KernelNum 增量）/SetConvFMatrix（HFmap=载入行数、pad 为虚拟 pad，GM 自 hiStart=0 起载）/SetConvFMatrixStepPos/SetConvStridePara（×2 因子+末块覆写）/SetConvPadding(offsetx) | ✅ |
| SetFixPipeConfig(shift=42, restorationCtrl=1)、SetFixpipePreQuantFlag（=DEQ_SCALAR_ONE 1065353216 编码一致）、FixpipeParamsV516（srcStride 取原始 currentML0_、dstStride=HoWo、W 分裂 ndNum/srcNdStride/dstNdStride）、CFG_COLUMN_MAJOR_FIXED_POINT | ✅ |
| LoadData<B2,B1>（mStart=nOff/16、mStep、kStart/kStep 按 k0 块、srcStride=coAlign/16）；BT 块长 32B 单位；B2 乒乓 kIter&1；CO1 FIX_M 等待条件；M_FIX 栅栏 | ✅ |
| **F-A1 挂死级**：pingpong 首次 B2 装载缺 MTE2→MTE1 依赖 | ✅ 已修：Set+Wait<MTE2_MTE1> 移至 Process（MTE1 队列头阻塞），删 BT/FullLoad 内重复 Wait |
| **F-A2 功能级**：BT 块长尾 tile 整除为 0 | ✅ 已修：改 curNAlign（PR 用 currentNL0Align 同源） |
| **F-A3 对齐语义**：fixpipe srcStride 误用 m0 对齐值 | ✅ 已修：改原始 curM（PR 语义） |
| **F-A4 默认值**：PreReluMode 未显式设置 | ✅ 已修：显式 cast 设置 + Init 断言 relu/quant/clip==0、窗口非退化 |
| **F-A5 挂死级**（搬运时序走查发现）：`Wait<MTE2_M>(B1_DONE)` 逐 N tile 执行，但 Set 仅装载时发一次——第二 tile 起等已消费事件挂死 | ✅ 已修：删除该 Set/Wait 对——ConvFix 所等的 `MTE1_M(BT/B2)` 在 MTE1 队列头被 `MTE2_MTE1` 门（weight+bias 落地）挡住，事件到达即传递保证 weight 已落地，无需单独事件 |

真机首跑观察项：① NHWC-in 的 Nd2Nz 重载在 9.2/5162 可用性（PR 仅 Dn2Nz/NCHW-in，若编译报错则 ST 先行 NCHW-in）；② O4/O5/O6 维持开放。
