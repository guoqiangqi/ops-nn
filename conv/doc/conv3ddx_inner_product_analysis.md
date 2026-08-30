# Conv3DDX 内积模板（Inner Product）实现分析

> 分析对象：`conv/conv3d_backprop_input_v2`（ops-nn 仓），arch35（DAV_3510 / Ascend950）路径。
> 内积模板是 Conv3DDX 全部 tiling 模板的基座：small_kernel / fullLoad / kernel_split / small_shape 均继承或复用本文的方法。
>
> 关键文件：
> - tiling 侧：`op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.{h,cpp}`（注册优先级 101，兜底模板）
> - tiling 数据结构：`op_host/op_tiling/conv3d_backprop_input_v2_tiling_data_arch35.h`
> - kernel 侧：`op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func_arch35.h`、`conv3d_bp_common_func.h`、`impl/conv_bp_sub_func_load_gm_to_l1a.h`（A 矩阵）、`impl/conv_bp_input_sub_func_load_gm_to_l1.h`（B 矩阵）、`impl/conv_bp_input_sub_func_load_l1_to_l0.h`（L1→L0）、`impl/conv_bp_input_sub_func_store_l0c.h`（fixpipe）
> - 块级调度：`op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_block_base.h`、`conv3d_dx_rowc_block.h`

---

## 1. 问题定义与 Cube 映射

Conv3DDX（conv3d_backprop_input，反卷积/转置卷积的输入梯度）：

```
dx[N, Cin,  Di, Hi, Wi] = Σ_{co∈Cout, kd, kh, kw} dedy[N, co, od, oh, ow] × filter[co, Cin, kd, kh, kw]
其中 (id + padFront - kd*dilD) = od*strideD（对 D 同理 H/W），不满足整除/边界的位置贡献为 0
```

昇腾 Cube 的矩阵映射（**内积视角**，一次 MMAD 的形状 baseM×baseN×baseK）：

| 矩阵 | GM 来源 | M/N/K 含义 |
|------|---------|-----------|
| A（左） | dedy（out_backprop） | M = **Hi×Wi**（dx 空间展平）；K = **Cout1 × HkWk × C0**（单层 kd 内） |
| B（右） | filter | N = **Cin**；K 与 A 相同 |
| C | dx | M × N |

- **Dk 是 MMAD 之外的独立归约循环**：`kValue = Hk × Wk × Cout1G × k0`（`kernel_d` 不算在 L0 的 K 值里），每个 `kd` 单独做一轮完整 K 归约，结果累加进同一块 L0C（`cmatrixInitVal` 只在首个有效 kd 置真）。
- **stride 的插零不搬数据**：dedy 以"行间隔"的方式进入 L1（NZ 布局中 `dstNzNStride=strideW` 留洞），再由 `Load3D` 的 padList/kStartPt 在 L1→L0A 阶段完成类 im2col 排布。
- 分形常量：`m0 = n0 = 16`，`k0 = blockSize = 16`（fp16）/ 8（fp32，Cout0=16 但 c0=8 时 cout1 按 C0 对齐）。

tilingRunInfo 三个核心量（`GetShapeAttrsInfo`）：

```cpp
mValue     = CeilAlign(Hi*Wi, m0)          // M 总长
nValue     = CeilAlign(CinG, n0)           // N 总长
kValue     = Hk*Wk*Cout1G*k0               // 单层 kd 的 K 总长（NO_TILING_HWK 时）
lenHkWkC0  = Hk*Wk*k0                      // B1 每个 Cout 分形的长度
```

## 2. 模板注册与调度框架

`REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DDXV2InnerProductTiling, 101)`：优先级数字越大越晚被选中，**101 是所有 arch35 模板中最大的，即内积模板是最终兜底**（kernel_split=98、kernel_split_fullLoad=97、fullLoad=96、small_kernel=95、small_shape=94 等）。每个模板实现 `IsCapable()` 自判准入，失败则框架取下一个。

生命周期（TilingBaseClass 七步）：

```
IsCapable → GetPlatformInfo → GetShapeAttrsInfo → DoOpTiling → DoLibApiTiling → GetTilingKey → GetWorkspaceSize → PostTiling
```

内积模板中 `GetPlatformInfo/DoOpTiling` 为空实现，实际工作全部在 `DoLibApiTiling`。

## 3. Tiling 侧方法逐个解析

### 3.1 信息获取与准入

| 方法 | 作用 | 原理要点 |
|------|------|---------|
| `IsCapable()` | 架构门禁 + 知识库查询 | 仅 DAV_3510/FUSE 放行；先查 `knowledge_tiling` 仓（QueryBank），命中则跳过全部在线求解（`isGetTilingFromRepo`） |
| `GetShapeFormatInfo()` | 取三个张量 format | ConvTransposeV2 场景 A/B 角色互换（filter 当 A），否则 dedy 当 A、filter 当 B |
| `AnalyzeDtype()/ComputeDtypeFlags()` | dtype 组合校验 | 枚举 f16/bf16/f32/int8/f8/a16w8 等 flag；FUSE 架构收敛到 {f16,int8} |
| `SetCoreMemSizeInfo()` | 读平台容量 | L0A/B、L0C、L1、UB（arch35: L0AB=64KB×2? 实际按 PlatformAscendC 查询，L1=512KB, L0C=256KB, UB=256KB） |
| `GetPublicShapeAttrsInfo()` | 公共入参解析 | `SetRunInfoToV2` 解析 shape/stride/pad/dilation 到 runInfo_；设置 `blockSize_=32/b_dtype_bytes`（fp16→16）、`dtypeByteL0a_/b_/c_`、coreNum、quantMode、fixedShiftVal（FUSE int8 场景） |

### 3.2 大 HkWk 降级模式（GetLargeHkWkTilingMode）

三级模式，本质是**当 B1 无法在 L1 放下完整 HkWk 时，把部分 kernel 维度从 K 轴剥出去变成独立循环**：

| 模式 | 触发条件 | kValue | lenHkWkC0 | L1→L0A 的 Load3D filter 形状 |
|------|---------|--------|-----------|------------------------------|
| `NO_TILING_HWK(0)` | minA1+minB1 ≤ L1 且 backprop pad/dilation ≤ 255 | `Hk*Wk*Cout1G*k0` | `Hk*Wk*k0` | Hk×Wk |
| `TILING_HK(1)` | 完整 Hk 放不下 | `Wk*Cout1G*k0` | `Wk*k0` | 1×Wk（Hk 逐层循环） |
| `TILING_HK_WK(2)` | Wk 也放不下 | `Cout1G*k0` | `k0` | 1×1（HkWk 双层循环） |

`CalFmapH(mL1Size, isL1SplitHk)` 是这里的几何核心：给定 L1 内 M 方向能容纳的元素数（baseM），推算需要加载的 dedy 行数 `hoCal`：
- `hiCal = CeilDiv(mL1Size, Wi)`（M 展平后占的 dx 行数，不能整除补 2 行防跨界）
- `hoCal = (hiCal-1) + khDilation`（反卷积滑窗反向：dx 每行对应 dedy 一行 + kernel 膨胀头部）
- `min(hoCal, hoExpand)`，其中 `hoExpand=(ho-1)*stride+1` 是 dedy 实际需要的行数上界——**stride>1 时 dx 行数远多于 dedy 行数，hoExpand 起截断作用**

### 3.3 L0 基本块初始化（InitBaseMNK）

经验驱动的初始值（后续由 AdjustBaseMNK 收敛）：

| 场景 | baseM | baseN | baseK | 理由 |
|------|-------|-------|-------|------|
| kernel=1（DkHkWk==1） | 256 | 256 | 128/B | 纯带宽型，用计算访存比最高的 256×256 方块 |
| kernel>1 | 512 | 128 | 64/B | 右矩阵（filter）格式转换/逆序是瓶颈，**M 大 N 小**，用更长的 MMAD 掩盖 LoadToB2 |

- L0A/L0B 乒乓默认 DB_ON；FUSE（耦合）架构统一关闭（scalar bound 严重，pingpong 无收益）。
- 特判：Hk=Wk=3 且 baseM=512 且 `totalCnt∈[10,45]×coreNum` 时降到 256——该区间切小 M 可提升负载均衡。
- `AdjustBaseMNK → AdjustBaseMNCommon`：baseN≤nValue、baseM≤align(mValue)、baseK≤kValue 的钳位；baseN 被钳小后再 `AdjustBaseMWhenSmallN`（受 L0C 容量 `L0C/4B/baseN/n0` 与 `MAX_BASE_MN` 限制，反向同理）。`CalculateOptimalBaseK` 从 L0A 容量上限往下找第一个满足 **baseK % (Wk*k0)==0 或 % (Hk*k0)==0 或 % lenHkWkC0==0** 的值——保证 L1→L0 搬运按 HkWk 分形对齐，避免跨分形撕裂。
- `AdjustBaseKForSplitK`：开启 SplitK 后 baseK 需对齐 `kValueSegment` 或 `lenHkWkC0`（每段 K 恰好装整数个 Cout 分形）。

### 3.4 L1 stepK 搜索（CalStepK / EqualL1MatchStepMNK / LadderMatchStepMNK）

`stepKa/stepKb` 是 **L1 一次驻留的 baseK 基本块个数**（Ping-Pong 下即 A/B 各自的流水深度）。两种策略竞争取优：

- `EqualL1MatchStepMNK`（对半分）：L1 平分给 A1/B1（`l1/2/al1Pbuffer`），各自算出能容纳的 Cout 分形数 `cout1A1/cout1B1`，再 `AlignCout1` 对齐二者（保证 K 循环同拍），换算成 stepKa/stepKb = ceil(cout1X × lenHkWkC0 / baseK)。负载均衡细节：cout1×Pbuffer ≥ Cout1G 时按 `CeilDiv(Cout1G, Pbuffer)` 压缩，防止单 buffer 装载过慢。
- `LadderMatchStepMNK`（阶梯降级）：从最大 stepK（受 Cout1G×lenHkWkC0 与 L1 上限）出发同步递减 stepKa=stepKb，直到 `IsL1ParamsValid`。
- 取 `stepKa+stepKb` 大者（基本块个数多 = 单次装载算得更多）。

`IsL1ParamsValid` 的容量模型（**内积模板最核心的物理约束**）：

```
bL1Size = bl1Pbuffer × B字节 × baseN × copyLine × lenHkWkC0      // copyLine≈ceil(stepKb*baseK/lenHkWkC0)
aL1Size = CalFmapH(baseM, isSplitHk) × Wo × strideW × coutNum × A字节 × al1Pbuffer
         其中 coutNum = max(stepKa*baseK/kernelHW, 1)              // TILING_HK 时 kernelHW=Wk；HK_WK 时 a1PixelNum=256*coutNum（无需整行 Wo）
aL1Size + bL1Size + biasSize(64B对齐) + scaleSize < L1_SIZE
且 (stepKa*baseK) 与 lenHkWkC0 需整除对齐（IsHkWkAligned）
```

### 3.5 L1 合法性兜底（LegalProtection）

四级降级链：`IsL1ParamsValid` 失败 → ① `ShrinkBasicBlock`（先 `ShrinkBaseK`：以 k0 为步长降 baseK 并重搜 stepK；再 `ShrinkBaseMN`：baseK 先降到 k0，baseM/baseN 以 m0/n0 步长交替收缩）→ ② 逐级关 L1 乒乓（BL1→AL1，注意组合枚举）→ ③ 仍失败报错。入口的准入（`IsCapable` 链上游）已保证大多数形状能命中合法解。

### 3.6 核间切分（SetSingleCoreInfo / SetSingleCoreInfoCore）

内积模板**核间不切 K**（`singleCoreCout=CoutG` 全载、`singleCoreDin=1`），只在 M/N/Din（batch/group）三个维度切：

```
totalCnt = batch × group × CeilDiv(Di, singleCoreDin=1) × CeilDiv(hwI, singleCoreM) × CeilDiv(nValue, singleCoreCin)
coreNum  = min(totalCnt, 核数)
```

负载均衡微调（`SetSingleCoreInfoCore`）：
- `totalCnt ≤ coreNum`（分不满核）或 nCnt 是核数因子时：把 baseN 重排为 `CeilAlign(nValue/nCnt, n0)`——避免尾块 N 只有 16 造成的长尾。
- 分不满核时 `singleCoreM = CeilAlign(hwI/mCnt, Wi)`——M 方向按**整行（Wi）对齐**切块，因为 L1 的 fmap 装载以行为单位。
- 大核场景 `singleCoreM` 也对齐 `alignedWiAl1`（防 L1 A1 加载跨界多搬行）。
- `TILING_HK_WK` 时 baseM 强制 ≤256、singleCoreM=Wi（load3d pad 上限 255 的指令约束）。

### 3.7 SplitK（K 轴分段，CalcKSegment）

当 `kValue = Cout1G × lenHkWkC0 ≥ 阈值`（NO_TILING_HWK 用 32768；切 HkWk 用 8192；fp32+双 ND 用 2048）时，把 **Cout 归约轴切成 kSegment 段**，每段独立算到 workspace 再累加：
- `coutThreshold = FloorAlign(65536 / HkWk, k0)`（65536 = uint16 事件/步长上限保护）
- `kValueSegment = CeilAlign(kSegment × HkWk, k0)`
- fp16/bf16 用 `useUbAccumForSplitK`（workspace 存 fp32 中间结果，AIV cast 累加），fp32 直接 atomic 到 GM。
- 拦截条件：C04、group>1、int8 输出禁用。

### 3.8 特性开关与路由（SetTilingCondition）

- `enableVecTransFlag`（CheckVecTransEnable）：filter 为 NCDHW 且 kernelDHW>1 时，用 AIV 核**前置把 filter 转成 NZ 布局**，让 AIC 的 LoadToB1 走免转换路径。准入含一组经验公式：cin≥16/32、`Cin > HkWk`（DN2NZ 效率）、UB 需容纳 `n0×Dk×Hk×Wk×2B×2`、B 矩阵重复加载次数 ≥ cube 总块数才回本、`isMultiLoadToB1 && isMmadCoverMte2(baseM≥512)` 时反而关闭等。
- `loadB1Condition`（GetLoadB1Condition）：C04 / TILING_HK / TILING_HK_WK / smallKernel 四种 L1→L0B 特化，0 = 完整 HkWk。
- `loadB2Condition`（GetLoadB2Condition）：B1→L0B 的搬运模式，按 format/kernel 选 `B2_TRANSPOSE_AND_REVERSE`（NCDHW filter 默认：转置+逆序）、`B2_REVERSE_ONLY`（NDHWC filter 且 baseN≥HkWk 的性能分支；DHWCN；fp32/hi8；enlarge；vecTrans）、`B2_TRANSPOSE_ONLY`（kernel=1 无需逆序）、`B2_NO_TRANSPOSE_NO_REVERSE`（C04/FRACTAL_Z）。**逆序 = 反卷积的 filter 翻转（correlation→convolution），转置 = OI→IO 的 K/N 角色换位**。

### 3.9 落盘（SetTilingData / PostTiling / GetWorkspaceSize）

- `SetTilingData`：`singleIterateDk = kernel_d`（Dk 全载进一轮 MMAD 归约）、coreNum 取 min(totalCnt, 物理核)、`enableVecTrans` 时 coreNum 还要与 AIV 需求 `CeilDiv(Cout×Cin1, CV比)` 取大。
- `GetWorkspaceSize`：16MB 框架预留 + vecTrans workspace（`Cout×Dk×Hk×Wk×Align(Cin,n0)×B字节`）+ SplitK workspace（`coreNum × 1×singleCoreCin×singleCoreM×4B`）。
- `PostTiling`：tiling 8B 对齐校验、`dstStride=baseM/blockSize ≤ 65535` 截断保护、`SetBlockDim(coreNum)`、`SetScheduleMode(1)`（batch mode，CrossCoreSetFlag 模式 0 需独占核，否则多流死锁）。

### 3.10 TilingKey

`GET_TPL_TILING_KEY(loadB2Condition, 0, groupConvMode, true, loadB1Condition)`——kernel 侧按 (loadB2, kernelSplit, group, loadB1) 四元组做**编译期模板特化**，tiling 运行期只填数字。

## 4. Kernel 侧最通用实现（inner product 路径）

### 4.1 类层次与编译期配置

```
conv3d_backprop_input_v2<loadB2Condition, kernelSplitMode, groupConvMode, isBaseBlockTiling, loadB1Condition>  (入口)
  └─ Conv3dDxKsBlock / Conv3dDxOswBlock / ... (块级调度：核间循环、offset 计算)
       └─ Conv3DBackpropInput<...> (dedx_：流水引擎)
            └─ Convolution3DBackpropFunc::* (自由函数：Init/Iterate/Compute/GetTensorC/End)
```

`Conv3dConfig{loadB2Condition, kernelSplitMode, groupMode, loadB1Condition, enableC04Flag}` 全部是编译期常量，`if constexpr` 分派；内积路径 = `kernelSplitMode=TPL_NO_SPLIT_KERNEL, loadB1Condition=TPL_GM_TO_L1`。

### 4.2 Init 流程（Init → InitParams → InitTque）

1. `InitSingleShapeParams`：`singleShapeHWk_` 按 loadB1Condition 收缩（完整 HkWk / 只 Wk / 1）。
2. `InitParamsForNormal`：`channelSize_ = min(Ceilm(stepKa×baseK/HkWk), AlignUpC0(singleCoreCout))`——L1 A1/B1 单次装载的 Cout 通道数；`curHoSize_ = CalFmapH(min(baseM, singleCoreM))`。
3. L0 乒乓地址、`enableL0PingPong_ = (al0Pbuffer-1)&(bl0Pbuffer-1)`。
4. `InitTque`（`CalcMatrixByteSize`）：
   - A1 矩阵字节数 = `CalFmapH(baseM) × Wo × strideW × DivHkWk(stepKa×baseK) × sizeof(A)`（TILING_HK_WK 时 = `baseM × coutNum × sizeof(A)`）
   - B1 矩阵字节数 = `baseN × stepKb × baseK × sizeof(B)`
   - `pipe_.InitBuffer(inQueL1A_, al1Pbuffer, aBytes)` / `inQueL1B_`（TQue），L0A/L0B 用 TBuf 整块，L0C 按 cl0Pbuffer 切 Ping/Pong。

### 4.3 块级调度（Conv3dDxBase / OSW Block）

- `CalBasicBlockCnt`：mCnt/nCnt/dinCnt/totalCnt/usedCoreNum/calRound/tailCnt（与 tiling 3.6 对应；totalCnt < blockNum 时 usedCoreNum 收缩，尾部轮次均摊到前面的核）。
- `InitBasicBlockLoopDirect`：遍历方向选择 `LOOP_MDN`（dk>1，优先复用 D 滑窗 overlap）/ `LOOP_DMN`（HkWk/stride>1 或 mCnt>nCnt）/ `LOOP_DNM`。
- `CalBasicBlockIdx` 解码 + `InitBlockStride/CalcBlockOffset` 计算 A（dedy）/B（filter）/C（dx）三个 GM 基址：NCDHW 下 `offsetA = batch×DoutHoWo×Cout + cout×DoutHoWo + hoStart×Wo`，`offsetC = batch×DiHiWi×Cin + cin×DiHiWi + mStart`。
- 每个基本块：`SetSingleShape`（触发 InitStepM/N/KParams）→ `SetStartIdx` → `dedx_.IterateAll`。

### 4.4 单块计算主循环（Iterate → Compute → ComputeForNoTilingHWk → ComputeForKIter）

```
Iterate:                                // 一次 = (Din, mIdx, nIdx) 的一个 baseM×baseN
  AdvanceIterIndices                    // M→N→Din 轮转
  UpdateL1ComputeInfo                   // baseUseM/N（尾块）、UpdateCurHoSize（curHoIdx/滑窗范围、越界置 needComputeFlag=false）
  Compute:
    ComputeStart                        // InitMmadParams、AllocTensor L0C（Ping/Pong）、CrossCoreSetHead
    ComputeForNoTilingHWk:
      for kd in [curDkIdx, curDkIdx+singleIterateDk):
        dTmp = DinIdx + padFront - kd*dilD
        valid = 0 ≤ dTmp < Dout*strideD 且 (strideD==1 || dTmp%strideD==0)   // D 轴稀疏性：跳过无效 kd
        ComputeForKIter(ksCoutFullLoad):
          for kIdx in [0, kIter_):
            ComputeL1A/ComputeL1B       // GM→L1（DataCopy Dn2Nz/Nd2Nz），Ping-Pong 时预取下一块（*PreLoad）
            ComputeBTBias               // bias→BT（非全载时）
            ComputeL0A                  // DeQue A1 → Load3D(L1→L0A)
            ComputeL0B                  // LoadToB2(L1→L0B, 逆序/转置由 loadB2Condition 决定)
            MmadLocal                   // MMAD 累加（首个有效 kd 用 cmatrixInitVal 清零）
            CalcL0KIdx                  // l0aKIdx/l0bKIdx 在 stepKa/stepKb 内轮转（L1 多基本块 → L0 单块）
    ComputeEnd                          // EnQue L0C、CrossCoreWaitTail（AIV fixpipe 同步）
```

**L1/L0 双层 K 循环**：外层 kIdx 走 kIter_（K 总长/baseK），内层 l0aKIdx 在 stepKa 内轮转——L1 一次驻留 stepKa×baseK 的数据，L0A/L0B 逐块消费，A1/B1 队列在 `l0aKIdx==0` DeQue、`==stepKa-1` FreeTensor，形成 MTE2（GM→L1）与 MTE1（L1→L0）与 M（MMAD）三级流水。

### 4.5 A 矩阵装载（GM→L1→L0A，反卷积插零的核心）

**GM→L1（LoadToA1，conv_bp_sub_func_load_gm_to_l1a.h）**：
- dedy NCDHW → `DataCopy Dn2Nz`；NDHWC → `DataCopy Nd2Nz`。参数（`CalcLoadToA1Dn2NzParams`）：
  - strideH×strideW>1 时按行搬（`dnNum=loadToA1HLoop=ceil(curHoSize/strideH)` 行，`srcDnMatrixStride=Wo` 跨行），**`dstNzNStride=strideW` 在 L1 的 NZ 布局里给 W 方向留 stride-1 宽的"洞"**——插零由地址空洞实现，不搬零；
  - stride 全 1 时一次连续搬 `curHoSize×Wo`；
  - `dstNzMatrixStride = strideH×woExpand << c0Bits`：H 方向行距 = strideH×woExpand（同样留洞）。
- `woExpand = (Wo-1)×strideW+1`：A1 每行的逻辑长度（含洞）。尾块用 `CalcOutToA1DstAddr` 处理 hoStart 不对齐 stride 的 skip 行。

**L1→L0A（LoadToA2 = Load3D）**：
- `Load3DParams`：`filterH/W = Hk/Wk`、`dilationFilterH/W = dilation`、`padList = [left, right, up, 255]`（backprop pad，负 pad 时取 abs 或收缩 woExpand）、`mStartPt`（当前 M 块在展开 fmap 中的 W 向起点）、`kStartPt = l0aKIdx×baseK`、`mExtension=baseUseM`、`channelSize=cout 分形数`、`strideH/W=1`（**stride 已经在 GM→L1 的洞里体现了，Load3D 只处理 dilation 和 pad**）。
- Load3D 一条指令完成"滑窗展开 + NZ→Zz 分形重排"，把 A1 的 (ho, wo, cout) 重排成 L0A 的 (M=HiWi, K=Cout×HkWk) ZZ 分形。

### 4.6 B 矩阵装载（GM→L1→L0B）

- GM→L1（LoadToB1）：filter NCDHW→Dn2Nz、NDHWC→Nd2Nz、DHWCN→Nd2Nz（spatial-major 视图），加载 `baseN(Cin 块) × curStepKb×baseK(K)`。
- L1→L0B（LoadToB2 = Load2d v2）：`B2_TRANSPOSE_AND_REVERSE` 时 ifTranspose=1 + 负 srcStride 逆序；`REVERSE_ONLY` 走 `LoadToB2ReverseOnlyCommon`：以 HkWk 分形为单位逐组逆序（`mStartPosition = (curHkWkEnd-1-kStart)×blockBaseN` 倒着取行），**跨 baseK 的 HkWk 组要拆多条指令**；`NO_TRANSPOSE_NO_REVERSE` 直接整块 LoadData。kernel_split 场景的 `UpdateLoadToB2ParamsKForKernelSplit` 用 `mStartPosition` 直接从 B1 全载缓存里挑当前子 kernel 的行。

### 4.7 输出（GetTensorC → LoadL0c2Gm）

L0C（fp32 累加）→ Fixpipe（`FixpipeParamsArch3510<COLUMN_MAJOR>`，NCDHW 输出；NDHWC 用 ROW_MAJOR）→ GM。`srcStride=AlignUp16(baseUseM)`、`dstStride` 按 C 布局跨行；支持 enAtomic（SplitK/GM 累加）、quant/dequant、enRelu、fixpipe 清零尾巴等。

### 4.8 事件拓扑

- 核内：`MTE1_M / M_MTE1`（L0 装载与 MMAD 乒乓握手，按 l0PingPongFlag 区分 Ping/Pong 通道）、`MTE2_V / V_MTE3`（vecTrans/SplitK 的 AIV 协作）。
- 跨核（Cube↔Vector，混合核场景）：`CrossCoreSetHead/WaitTail`（Init/End 成对）、`CvCrossCoreSet/Wait`（fixpipe 前后握手，FLAG_FIXP_ID / FLAG_MTE2_VEC_ID）。`Init()` 先空下一个 `CrossCoreSetFlag` 保证 `End()` 的 Wait 成对（kernel split/Dk 切分/C04 都有此防御）。

## 5. 与其他模板的关系（衍生物）

| 模板 | 继承 | 关键差异 |
|------|------|---------|
| fullLoad | InnerProduct | A1 或 B1 在 calRound 间驻留 L1 不重复加载（`isA1FullLoadFlag_/isB1FullLoadFlag_`） |
| kernel_split | InnerProduct | kernel H×W 拆成 stride² 个子 kernel，见 [Conv3DDX kernel split 分析](conv3ddx_kernel_split_analysis.md) |
| kernel_split_fullLoad | KernelSplit | + Cout 全载（kSCoutFullLoad），L0C 常驻 |
| small_kernel | InnerProduct | 小 kernel 特化（baseN 全载 + B1 复用） |
| small_shape | InnerProduct | 小 shape 的轻量块划分 |

## 6. 可复用要点（抽取为 best practice 的素材）

1. **反卷积三段式数据通路**：GM→L1 用 NZ DataCopy 的 stride 洞实现插零；L1→L0A 用 Load3D 完成 im2col 重排（pad/dilation）；L1→L0B 用逆序 Load2d 完成 filter 翻转。三条通路都是"搬运即变换"，无额外 vector kernel。
2. **M=Hi×Wi、K=Cout×HkWk、N=Cin、Dk 外置**的内积映射 + `kValue/lenHkWkC0` 双变量是所有容量公式的基础。
3. **CalFmapH 几何**：M 块 ↔ dedy 行数的换算（`hiCal + khDilation - 1`，上限 hoExpand）是 A1 容量估算的通用公式。
4. **baseM/baseN 经验初始值**（kernel>1 → 512/128，kernel=1 → 256/256）+ baseK 对齐 HkWk 分形 + L1 对半分/阶梯降级两套 stepK 搜索 + 四级 LegalProtection 兜底。
5. **核间只切 MN（+Din/batch/group）不切 K**，负载均衡对齐 Wi 行；K 过长才启用 SplitK（workspace 累加）。
6. **tiling key 四元组编译期特化**（loadB2/kernelSplit/group/loadB1）+ 运行期数字，tiling 与 kernel 的唯一契约是 TilingData POD。
