# L2NormalizeGrad arch35 设计文档

<!--
九节固定骨架。范围:纯 A5(arch35 / Ascend950 / DAV_3510 / regbase),GE-only,无 op_api/aclnn。
上游契约见同目录 01_requirement.md、00_spec.md;A2 仅作语义基线,不照抄 TBE-DSL 代码。
-->

## 1. 范式与模板选型

- **范式:regbase(SIMT/MicroAPI + `__VEC_SCOPE__` + `RegTensor`)**。理由:本算子是"沿单轴两次归约 → keepdims 广播回 → 逐元素合成"的 norm 家族反向,与 `rms_norm_grad` 的 dx 路径同构;归约+广播+cast 用 regbase 的 `ReduceSum<float, Pattern::Reduce::AR>` / `LoadAndCast` / `Maxs` 组合即可高效表达,无需 membase 也无需 DAG 图(DAG 更适合纯 elementwise 广播,如 `mse_loss_grad`)。A2 是 TBE-DSL auto_schedule(非手写 C),故 arch35 **从零手写 AscendC 内核**,仅沿用数学/归约语义。

- **主参照(compute 骨架):`/workspace/zl_tmp/ops-nn/norm/rms_norm_grad/` 的 arch35 dx 路径**
  - 复用:
    - `op_kernel/arch35/rms_norm_grad_regbase_dx_full_load.h` —— 行整载:按行 `DataCopyPad` → `__VEC_SCOPE__` 内逐 repeat `LoadAndCast` + `Mul` 写 reduceBuf → `MultiReduceSum`(`ReduceSum AR`)→ 第二个 `__VEC_SCOPE__` 广播标量做 elementwise → `Cast` 出参 → `CopyOutDx`。
    - `op_kernel/arch35/rms_norm_grad_regbase_dx_split_d.h` —— D 超 UB 时沿 D 切,多级二分归约(`FormerProcess`/`WholeReduceSum`/`ComputeMultiLevel*`),两遍扫 D(第一遍求和、第二遍写 dx)。
    - `op_kernel/arch35/rms_norm_grad_regbase_common.h` —— `LoadAndCast`、`CopyInRstdCommon`、`castTraitB162B32/B322B16`、`ReduceSumImpl`、`V_LENGTH/FLOAT_NUM_2VL` 等 idiom。
    - `op_host/rms_norm_grad_regbase_tiling.cpp` + `rms_norm_grad_tiling.h` —— regbase rows/cols/blockFactor 核间切分 + `full_load`(cols≤`DX_UB_FACTOR`)vs `split_d`(cols>阈值)选择。
  - **差异(剥掉的部分,见 §5)**:删掉全部 gamma/dgamma 机制(`gammaGm_`/`gammaBuf_`/`_dgamma*`/`RmsNormGrad_x001/x011` dgamma-split key/`BigM` 模板/dgamma 输出与其 tiling 字段);删掉 `rstd` 输入(rms 把 `1/rms` 作为**输入**传入,本算子无此输入,须在核内**自算** `Σx²`);删掉 `avgFactor=1/cols`(本算子是纯 `sum` 非 `mean`)。
  - **新增(相对 rms)**:多一路**第二次归约**——rms 只有一次行内归约(用预置 rstd),本算子有 `Σx²`(算范数)与 `Σ(y·dy)`(算校正项)**两次**;多一个同形输入 `y`(rms 无);分母 `max(sqrt(Σx²), eps)` 的 `sqrt`+`Maxs` clamp 在核内完成(rms 的 rstd 已在上游算好)。

- **arch35-only 结构参照:`/workspace/zl_tmp/ops-nn/loss/mse_loss_grad/`**(单 `AddConfig("ascend950")`、`op_kernel/<op>.cpp` 入口 + `op_kernel/arch35/` 头、`op_host/arch35/` tiling、`op_host/config/ascend950/`、op-level CMake `SUPPORT_COMPUTE_UNIT ascend950 / SUPPORT_TILING_DIR arch35`、`op_kernel/CMakeLists.txt` 单 `add_kernel_sources(COMPUTE_UNITS ascend950 …)`)。

- **声明:不照抄 A2 arch22/TIK/TBE-DSL**(`ops/built-in/tbe/impl/l2_normalize_grad.py` 仅用于提取 dx 数学式与 clamp 语义)。

## 2. 算法到 arch35 的映射(方案总述)

### 2.1 数学(源自 01 §2 / 00 §2)
沿属性 `dim` 指定的**单个归一化轴**归约(keepdims + 广播回全形):
```
sq[grp] = Σ_dim( x·x )                          # 每组标量(范数平方)
n[grp]  = max( sqrt(sq[grp]), eps )             # 分母下限,== A2 vmaxs / torch clamp_min
s[grp]  = Σ_dim( y·dy )                          # 每组标量(校正项)
dx      = ( dy − y·s[grp] ) / n[grp]            # 广播回全形后逐元素
```
fp16 全程 cast 到 fp32 做归约+计算再 cast 回 fp16(**arch35 同样 fp32 累加**,对齐 A2 `l2_normalize_grad.py:70-101`)。

### 2.2 归约模型:`[outer, D, inner]` 分解(已核实 A2 = ND、golden `np.sum(x²,dim)`)
把 x/y/dy(同形 ND)按 `dim` 拆成三段乘积:
- `outer` = `dim` 之前所有维乘积(= 归约组数的外层);
- `D` = `shape[dim]`(被归约/归一化轴长);
- `inner` = `dim` 之后所有维乘积。

一个归约组 = 固定 `(o, k)`(`o∈[0,outer)`,`k∈[0,inner)`),组内沿 `d∈[0,D)` 归约。内存下标 `idx = o·(D·inner) + d·inner + k`。归约组共 `outer×inner` 个,每组产出 `sq`、`s` 两个标量。

**两条路径(由 `inner` 分流):**

- **`inner == 1`(末轴 / 2D `[N,C]` dim=1 / NC dim=last —— 主场景,快路)**
  组内元素在内存**连续**:`idx = o·D + d`。直接映射 `rms_norm_grad` dx 的"每行末轴归约"——`row = o`(共 `outer` 行),`cols = D`。按行 `DataCopyPad` 整载(或 `split_d` 沿 D 切),`Σx²`/`Σy·dy` 走 `ReduceSum<float, Pattern::Reduce::AR>`(末轴归约),标量 `sq`/`s` 用 `DIST_BRC_B32` 广播回行内 elementwise。**这就是 rms dx 骨架的直接复用面。**

- **`inner > 1`(`dim` 在中间轴,如 4D NCHW 的 dim=1 —— 一般路径,标较慢)**
  组内元素沿 `d` **跨步** `inner`,不连续,不能做行内末轴 reduce。改为**沿 D 外层循环做逐元素向量累加**(把跨步归约转成"对 outer/major 轴累加"):对每个 `o`,取 `[D, inner]` 连续切片(内存连续 `D·inner` 元素),用两个 `inner` 宽的 fp32 累加寄存器/buffer,`for d in [0,D): acc_sq += x_d·x_d; acc_s += y_d·dy_d`(`x_d` = 切片第 d 行,长 `inner`)。累加完 `n = max(sqrt(acc_sq), eps)`;第二遍 `for d: dx_d = (dy_d − y_d·acc_s)/n`。`inner` 过大时对 `inner` 再做列 tiling。**无跨 lane 归约、纯 elementwise 累加**,实现干净但需两遍扫 D(数据量翻倍搬运)→ 标记为较慢的通用支持路径。

- **不做 5HD 的 `dim=[1,4]`**:910B baseline 已确认为 ND(00 §3),`dim=[1,4]` 是 NC1HWC0(5HD)对 C 轴的历史拆分。arch35 走 ND-only,**多轴 `dim` 不实现**(单轴归约,对齐 A2 实证支持面 `dim=1`);是否需 5HD 待 A2 owner 确认(01 §6.4),默认不扩。

### 2.3 关键难点
1. **两次归约**:同一行(inner=1)/同一切片(inner>1)内并行算 `Σx²` 与 `Σy·dy`,复用同一份已载入的 x/y/dy,避免二次搬运;两条归约各自一个 reduce buffer / 累加器。
2. **分母 clamp 在核内**:`n = max(sqrt(sq), eps)`,`sqrt` 作用于归约后标量,`Maxs(nReg, sqrtReg, eps, mask)` 对齐 A2 `vmaxs`;随后取 `1/n`(标量 `Reciprocal`)转成一次 `Mul`,对齐 rms 用 rstd 相乘的写法(比逐元素 `Div` 省)。
3. **无 rstd 输入**:相对 rms 少一个输入张量、少一路 `CopyInRstd`,但多一路核内 `Σx²`+`sqrt`+`Maxs`。

## 2.4 `dim` 规范化与归约范式(本轮重构新增)

**为什么这段要写在算子里**:A2 的折负/去重/排序由平台 DSL 归约 API(`tbe.dsl.reduce_sum` → `reduce_axis_check`,130 个 A2 算子共用)完成;A5 走 AscendC 不经 DSL,**平台不提供这层兜底**。功能未变、维护边界从平台移到算子,故在 `ResolveDimAndShape` 里显式实现:

```
读 attr → 长度 >20 拒收(GetSize 为 O(1),不遍历)
        → 逐元素范围校验 [-rank, rank-1](报原始值,不报折算值)
        → 折负(value+rank) → uint64 位掩码去重(天然有序,零分配、无排序)
        → 连续区间判据 hi-lo+1 == popcount
        → 折成 [outer, D, inner];空集特判 outer=totalNum, D=1, inner=1
```

**归约范式**:把轴序列按"归约 R / 保留 A"标记、相邻同类合并,得到交替串(段数 ≤ rank ≤ 8)。决定模板的是 **R 段个数**:

| 范式 | R 段数 | 含义 | 模板 |
|---|---|---|---|
| `A` | 0 | 不归约(空 dim) | 折成 D=1 → full load |
| `R` / `AR` | 1 | 全规约 / 尾部归约 | full load(7000)或 split-D(7010) |
| `RA` / `ARA` | 1 | 头部 / 中间归约 | strided(7020)或 strided-split(7030) |
| `RAR` / `ARAR` / … | ≥2 | **非连续** | 当前不支持(显式拒收) |

即:**R 段数 = 1 ⇔ 归约轴连续 ⇔ 可折成单根等效轴 ⇔ 现有模板全覆盖**。故 1R 全档零内核改动,判据只需 `hi-lo+1 == popcount`,不必引入段结构(段结构留给未来支持 ≥2R 时再用)。

## 2.5 大 D 沿归约轴分块(TilingKey 7030,本轮重构新增)

**问题**:strided(7020)把 `[D, colTile]` 整段常驻 UB;而 `DataCopyPad(dstStride=0)` 让每行至少占 32B,tile 下限就是 `D × block`。原实现在预算装不下时把列宽钳回 `block`(`if (maxCol < block) maxCol = block;`),**等于突破预算** → kernel 自开的 `InitBuffer(tileElems)` 越界;另有 `blockCount` 为 uint16 而 `D` 无上界保护,`D > 65535` 会静默截断。

**方案**:新增 7030,沿归约轴分块,结构与 split-D(7010)的 Former/Latter 同构:

- Pass 1 逐块载入 x/y/dy,逐元素求 `x²`/`y·dy` 落进 fp32 中间量 tile,用平台
  `ReduceSum<Pattern::Reduce::RA>` **按列**规约出本块列和;结果先写进**槽位数组**的一格,
  而不是立刻累进总和(累加器必须常驻 UB —— 寄存器活不过分块间的 DataCopy,这是与 7020 唯一的结构性差别)
- 一组槽位满(或 D 走完)时,沿**槽位轴**再做一次 `ReduceSum<RA>` 做**树形规约**,组结果才累进每列和。
  组数 = `ceil(numChunks / chunkSlots)`,顺序累加链因此缩短 `chunkSlots` 倍
- Pass 2 逐块重载 y/dy,用 `n=max(sqrt(accSq),eps)`、`s=accS` 合成 dx 写回

> **为什么要树形而不是顺序累加**:`Σx²` 全正、条件好,三种累加方案误差完全相同;
> 但 `s=Σ(y·dy)` 会**对消**(实测 ~400x)。D=70000(约 94 个分块)时顺序累加相对误差 4.6e-7,
> 树形 3.8e-8 —— 好一个量级。槽位额只占 tile 的 ~1.7%(`K_MAX_CHUNK_SLOTS=64`),
> 由 host 按剩余 UB 解出;**解不出时逐级减半直至 `chunkSlots=1`,退化为原顺序累加,严格不劣于改动前**。
> 手写 Kahan 补偿已全部删除,归约一律走平台接口。

**代价**:y/dy 各多读一遍 GM(3 读 1 写 → 5 读 1 写),只在这一档发生。**预算与位宽由构造保证**:`dFactor × AlignUp(colFactor, block) ≤ 每 buffer 元素数`,且 `dFactor ≤ 65535`;7020 快路径一行未动。

## 3. 调度结构与 TilingKey

入口 `op_kernel/l2_normalize_grad.cpp`:`GET_TILING_DATA` → 按 `TILING_KEY_IS(...)` 分发到 `arch35/` 下模板类(`Init`+`Process`)。**dtype 不进 runtime key**——沿用 rms_norm_grad 约定,fp16/fp32 由编译期宏 `DTYPE_X` 决定(per-dtype 双 binary,codegen 分别编译),模板类以 `<T_X>` 特化。runtime TilingKey 仅区分 载入方式 / 归约形态 / 空张量。

| TilingKey | 模板类 / 文件 | 适用条件 |
|---|---|---|
| 8000 | `L2NormalizeGradEmpty` / `arch35/l2_normalize_grad_empty.h` | 空张量:`x.numel()==0`(任一维为 0) |
| 7000 | `RegbaseDxFullLoad` / `arch35/l2_normalize_grad_regbase_dx_full_load.h` | `inner==1` 且整行按 **1VL** 对齐后装得进 `ubFactorElems`(`AlignUp(D, VL) ≤ DeriveUbFactor(ubSize)`;ascend950 实测 = `D ≤ 6080`) |
| 7010 | `RegbaseDxSplitD` / `arch35/l2_normalize_grad_regbase_dx_split_d.h` | `inner==1` 且整行装不下 → 沿 D 切、分块规约进槽位数组(`+10` 沿用 rms `DX_SPLIT_KEY` 语义) |
| 7020 | `RegbaseDxStrided` / `arch35/l2_normalize_grad_regbase_dx_strided.h` | `inner>1` 且整段 `[D, colTile]` 可常驻 UB:`dim` 在中间轴,跨步归约(`ReduceSum<RA>` 按列) |
| 7030 | `RegbaseDxStridedSplit` / `arch35/l2_normalize_grad_regbase_dx_strided_split.h` | `inner>1` 且整段 D 常驻不下 → 沿归约轴分块 + 槽位树形规约(§2.5,本轮新增) |

- 选择判据(host tiling 计算):先判空(→8000);否则由 `[outer,D,inner]` 求 `inner`:`inner==1` 再按 `D` 与 UB 阈值二选(7000/7010);`inner>1` 时按 UB 预算二选:整段 D 可常驻 → **7020**,否则沿归约轴分块 → **7030**(见 §2.5)。
- **dtype × 上述**:两套 binary(fp16/fp32)× {8000,7000,7010,7020,7030}。这是任务要求"dtype × full_load/split_d × 空张量"的落地形态——dtype 维度落在编译期 binary 集(与 rms 一致),而非 tiling-key 数字位;若后续偏好 dtype 入 key,仅是加一位数字的平凡改动,但本设计遵从参照算子的编译期方案。

## 4. Tiling 设计

host tiling 放 `op_host/arch35/l2_normalize_grad_tiling.{cpp,h}`(arch35-only,`SUPPORT_TILING_DIR = arch35`)。流程沿用 `TilingBaseClass`:`GetPlatformInfo`(取 UB size / AIV 核数 / VL)→ `GetShapeAttrsInfo`(校验:x/y/dy 同形同 dtype∈{fp16,fp32};读 `dim`、`eps`;解析 `[outer,D,inner]`)→ `DoOpTiling`(定 key、切核、反推 UB)→ `GetWorkspaceSize` → `PostTiling`。

- **`[outer,D,inner]` 解析(本轮重构改写,见 §2.4)**:长度上限 → 逐元素范围校验(报原始值)→ 折负 → 位掩码去重 → 连续区间判据 → `outer = Π shape[0..lo)`,`D = Π shape[lo..hi]`,`inner = Π shape[hi+1..]`;空集特判 `outer=totalNum, D=1, inner=1`(不归约)。非连续轴集显式拒收。
- **核间切分**:一律**按 `outer` 切**(归约组的外层)。`blockFactor = CeilDiv(outer, aivCoreNum)`,`usedCoreNum = CeilDiv(outer, blockFactor)`;每核连续 `blockFactor` 个 outer 组,末核收尾。`inner>1` 时同样按 outer 切(每核负责若干完整 `[D,inner]` 切片),组内 `inner×D` 完整落在本核 → 无跨核归约、无 workspace 归约、天然确定。
- **UB 反推(full_load 7000)**:一次处理 `ubFactorN` 行 × `colsAlignVL = AlignUp(D, 1VL)`。所需 buffer(均按 fp32 计):`x`+`y`+`dy` 三输入(fp16 时载入后 cast fp32)+ `reduceBufSq`(Σx² 展开)+ `reduceBufS`(Σy·dy 展开)+ `dx` 出 + `tmpSumSq`/`tmpSumS` 两标量 buf,`DB_NUM=2` 双缓冲。
  **阈值不是写死常量**:`DeriveUbFactor(ubSize, isSplitD=false, vlElems)` 从平台实际 `ubSize` 解出 `ubFactorElems`
  (占用 40B/元素 = 4 队列×双缓冲×4B + 2×reduceBuf,再扣两个 tmp buf,结果向下对齐到 1VL);
  判据 `AlignUp(D, VL) ≤ ubFactorElems`,不满足则落 `split_d`(7010)。
  ascend950(`ub_size=253952`、VL=64 fp32 lane)解得 `ubFactorElems=6080`,即 `D ≤ 6080` 走 7000。
  > 行宽由 2VL 收窄到 **1VL**:VF 循环恰好铺满整行,`Mul` 默认 `MaskMergeMode::ZEROING` 已把尾部 lane 清零,
  > 用 `CreateMask<float>()` 全掩码整 VL 写出即可 —— 清零成了计算的副产品,`Duplicate` 全部删除。
- **UB 反推(split_d 7010)**:`ubFactorElems` 同式解出(`isSplitD=true`,另扣两个 `K_SPLIT_D_MAX_CHUNKS` 槽),
  沿 D 分 `numChunks = CeilDiv(D, ubFactorElems)` 块,每块 `ReduceSum<AR>` 出块和写进槽位数组,
  满组再沿槽位轴 `ReduceSum<AR>` 归约,两遍扫 D。**无 `bodyPart`、无手写二分**。
- **UB 反推(strided 7020)**:一次处理 `inner` 宽的列 tile(过大再切),整段 D 常驻;按 outer 逐组、组内逐 D 累加。⚠️ **列宽不可钳回 `block`**:`DataCopyPad(dstStride=0)` 使每行至少占 32B,tile 下限 `D×block`;装不下时钳位 = 突破预算 → UB 越界(原实现缺陷,本轮已修)。
- **UB 反推(strided-split 7030)**:先给 D 留 `MIN_D_TILE=128` 行余量定列宽,再用剩余预算切 D:`dFactor = budgetElems / AlignUp(colFactor, block)`,并 `dFactor ≤ 65535`(`DataCopyExtParams::blockCount` 为 uint16,不可截断)。预算与位宽由构造保证,内核不自行放大。
- **TilingData(`L2NormalizeGradTilingData`,五条模板共用一份,含空张量 8000)**:按用途分三组 ——

  | 组 | 字段 |
  |---|---|
  | 形状与切核 | `outer`、`dimLen`、`inner`、`blockFactor`、`usedCoreNum`、`colFactor`、`dFactor` |
  | **UB 缓冲字节数**(host 一次算准,内核只透传) | `qBufBytes`、`reduceBufBytes`、`accumBufBytes`、`tmpBufBytes`、`midBufBytes`、`sumBufBytes`、`slotBufBytes`、`ubFactorElems` |
  | **对齐后的量**(host 算好,内核不再 AlignUp/除法) | `colsAlignBlock`、`colsAlignVL`、`ubFactorN`、`numChunks`、`colFactorAlign`、`tailColTile`、`tailColAlign`、`colFactorAlignF32`、`tailColAlignF32`、`accElems`、`accVLs`、`chunkSlots`、`slotStride` |

  另有 `float eps`。**不再存 resolved 单轴 `dim`** —— 连续轴集已在 host 折成 `[outer,dimLen,inner]`,内核不需要知道原始轴号。
  > 后两组是本轮 code-check `G2-kernel-initbuffer-selfsized`(30 处)的整改产物:**host 预算与内核分配必须同源**,
  > 各算一套就会像原实现那样少算一个通道而 UB 越界。做法对齐同批交付的 `instance_norm_grad`。
  > 相对 rms `RmsNormGradRegbaseDxTilingData{rows,cols,blockFactorDx,bodyPart,usedCoreNumDx}`:`rows→outer`、`cols→dimLen`,
  > 新增 `inner`、`eps` 与上述两组;删除全部 dgamma 字段与 `BigM`/`Empty(dgamma)` 变体。

## 5. Kernel 实现要点 / 改造点

四条 DX 模板(full_load / split_d / strided / strided_split)的**核内任务划分 + GM 绑定 + 四条队列 + 二维搬入搬出**
完全相同,统一收在基类 `arch35/l2_normalize_grad_regbase_base.h`(`RegbaseDxBase<T_X>`:`InitCommon` / `InitQueues` /
`CalcOuterNum` / `CopyIn2D` / `CopyOut2D`),组织方式对齐同批交付的 `instance_norm_grad`;派生类只留计算与切分策略。
> 模板基类的成员不在非依赖名字查找里,派生类用 `using Base::xxx;` 逐个引入(比满篇 `this->` 可读)。
> ⚠️ 抽基类时**极易漏掉某条模板的初始化**:编译过、UT 过,只在真机某一档全红 —— 本轮就栽过一次,
> 判据是"某个 TilingKey 全过、其它档大红 = 选路相关的初始化缺失"。

数据流(full_load 7000,逐条对照 `rms_norm_grad_regbase_dx_full_load.h`):

1. **Init**:GM buffer 只挂 `xGm_/yGm_/dyGm_/dxGm_`(**删 `rstdGm_`/`gammaGm_`/`dgammaGm_`**),按 `coreIdx*blockFactor*D` 偏移。`InitBuffer`:`inQueueX_/inQueueY_/inQueueDy_`(VECIN,DB)、`outQueueDx_`(VECOUT,DB)、`reduceBufSq_`+`reduceBufS_`(`ubFactorN*colsAlign2VL`)、`tmpSumSq_`+`tmpSumS_`。**删 `gammaBuf_`、`inQueueRstd_`**。`colsAlignBlock_ = AlignUp(D, block)`(GM 行宽)、`colsAlignVL_ = AlignUp(D, 1VL)`(UB 行宽)——**两者都由 host 下发,内核不再 AlignUp**。**删 `avgFactor1_`**。
2. **CopyIn**:三输入各一次 `DataCopyPad`(`blockCount=calcRow`,`blockLen=D*sizeof(T)`)。⚠️ `rightPadding` 走 `{true,0,0,0}` 让搬运层补零到 **32B(block)对齐**(不是 VL 对齐)——归约轴 `D` 任意宽,非 32B 对齐会触发 device `VEC_ERROR`(deep_norm 实际踩过,00 §7)。
3. **第一遍 `__VEC_SCOPE__`(两路归约展开)**:逐 row × repeat,`LoadAndCast(xReg,…)`→`Mul(sqReg, xReg, xReg)`→ 写 `reduceSqAddr`;`LoadAndCast(yReg)`+`LoadAndCast(dyReg)`→`Mul(sReg, yReg, dyReg)`→ 写 `reduceSAddr`。**对照 rms**:rms 是 `dy*gamma` 与 `x*rstd` 相乘再相乘成一路;这里换成 `x*x` 与 `y*dy` **两路独立** reduce buffer。全程 `RegTensor<float>`,fp32 累加。
4. **两次平台 `AscendC::ReduceSum<float, Pattern::Reduce::AR, true>`**:`reduceSq→tmpSumSq`、`reduceS→tmpSumS`,`srcShape = {calcRowNum, colsAlignVL_}`、`srcInnerPad=false`。得每行 `sq`、`s`。
   > 不再走 rms 的 `MultiReduceSum` + 手写补零:行宽按 1VL 铺满后尾部 lane 由 `Mul` 的 ZEROING 语义天然为 0。
   > ⚠️ `srcInnerPad` 形参在 CANN 9.2 实现里**从未被引用**,是死参数,别指望它处理 pad(权威用法见 `confusion_softmax_grad`)。
5. **分母 clamp(核内新增,rms 无)**:对 `sq` 标量:`Sqrt(nReg, sqReg)` → `Maxs(nReg, nReg, eps_, mask)`(clamp,对齐 A2 `vmaxs`;`Maxs` 是标量-max MicroAPI)。每行一个标量,由 `DIST_BRC_B32` 广播。
   > **用 `Div` 直接除,不做 `Reciprocal`+`Mul`**:倒数乘法会引入 1 ulp 级偏差(整除档会掉一档),除法是正确写法。
   > 注意 memory `ascendc-regbase-vf-gotchas`:VF 必须 `__VEC_SCOPE__` 包裹;此处只用 `Maxs`(标量 max)不用 `CompareScalar`,无需 `CMPMODE` 模板;若改用比较-选择实现 clamp 才需带 `CMPMODE::GT`。
6. **第二遍 `__VEC_SCOPE__`(elementwise 合成)**:广播 `s`(`DIST_BRC_B32`,`sAddr+r`)与 `n`;逐 repeat:`Mul(ysReg, yReg, sReg)`→`Sub(subReg, dyReg, ysReg)`→`Div(dxReg, subReg, nReg)`;fp32 直存,fp16 `Cast<T_X,float,castTraitB322B16>`+`DIST_PACK_B32` 存。**对照 rms**:结构同(广播标量→`Mul`/`Sub`/`Div`→cast 存),但用 `dy − y·s` 而非 `dy*gamma − x*rstd*mean`,末除 `n` 而非 rms 的乘 `rstd`。**删 avgFactor `Muls`**。
7. **CopyOutDx**:同 rms `DataCopyPad` 出参。

**split_d(7010)改造点**:结构沿用 `rms_norm_grad_regbase_dx_split_d.h` 的 `FormerProcess`(沿 D 分块累加)/ `LatterProcess`(第二遍写 dx),但归约改走平台 `ReduceSum<AR>`:每块出块和写进**槽位数组**,满组再沿槽位轴 `ReduceSum<AR>` 归约进 `tmpSum` —— **不再有 `WholeReduceSum` + 手写多级二分**。两路(`sq`、`s`)各一套槽位与 `tmpSum`,删 gamma/rstd,分母 clamp 同 §5.5。

**strided(7020)要点**:按 §2.2,对每 outer `o` 载 `[D, colTile]` 连续切片。① 逐元素求 `x²`、`y·dy` 落进两块 fp32 中间量 tile(fp16 载入时顺带 cast);② 沿首轴 D 用 `ReduceSum<Pattern::Reduce::RA>` **按列**规约出 `Σx²`、`Σy·dy`(`srcShape={D, rowStrideF32}`);③ 逐 `inner` 元素 `Sqrt`+`Maxs`,第二遍 `for d` 算 `dx_d=(dy_d−y_d·s)/n` 并存。
   > RA 是**按列独立**规约,pad 列残值只污染 pad 列的输出,而后续计算被 mask 限制在 `colTile` 车道内,那些输出不被读取 —— 故此处**不需要**对 pad 清零;full_load/split_d 用的 AR 把 pad 落在被规约轴内,那里才必须清零。
   > 中间量 tile 的行距按 **fp32** block 对齐(`colFactorAlignF32`),与载入 tile 的 `T_X` block 行距是两个值,均由 host 下发。

## 6. 支持范围(对齐 A2)

呼应 01 §3/§5、00 §3。**只写支持面,实现细节见 §2-5。**

- **dtype**:`float16` / `float32` 二选一,x/y/dy/dx **同 dtype**;**无 bf16**(对齐 A2 `check_dtype(("float16","float32"))`;不新增)。
- **shape / format**:ND,1D–8D;`x == y == dy` 同形(host 强制,不等报错);`dx` 同形同 dtype(infershape 取 x)。
- **attr**:`dim`(ListInt,**OPTIONAL**,proto/def 默认 **`{}`**)—— 归约轴**集合**,按 A2 **GE 通路**语义对齐(取证见 01 §6.2):
  **不传 / 传空数组 = 不归约**(逐元素式,非 `dim=1`);单轴与**连续多轴**(含全轴)均支持,折负→去重→排序后生效;
  **轴号不相邻的轴集不支持**(显式结构化拒收),数组长度 ≤ 20。逐档差异表见 01 §5,DFX 声明见 §6.x。
  `eps`(Float,**OPTIONAL**,默认 **`1e-4`**,以 proto 为准)—— 分母下限,`max(‖x‖, eps)`。
- **边界守卫**:dtype/format/同形不满足 → `OP_LOGE_FOR_INVALID_DTYPE/SHAPE/…`(参照 `norm/add_layer_norm`,非裸 `OP_LOGE`)返回失败。
- **通路**:仅 GE 图(proto + infershape + geir example);**无 aclnn / 无 tf / onnx / caffe / torch 单算子**(GE 梯度图内部反向算子,01 §3.3)。

### 6.x DFX / 边界与异常输入支持声明

| 项 | 声明 |
|---|---|
| 确定性 | **确定**。每个输出组由单核完成,fp32 累加顺序固定(行内 `ReduceSum AR` 或逐 D 累加均确定),**无跨核归约 / 无 atomic / 无 workspace 累加**,多核输出逐 bit 稳定。 |
| 空 tensor | `x.numel()==0`(任一维为 0)→ 独立 **TilingKey 8000**,输出 dx 为空、不进 compute;不报错。 |
| inf / nan | **不特殊处理,按 IEEE 传播**,对齐 A2(TBE-DSL `vmul/vsum/vsqrt/vmaxs/vdiv` 无 nan 守卫):`Σx²` 含 inf→inf、`sqrt(inf)=inf`、`dy/inf=0` 等自然结果;`nan` 透传。判读用 00 §7 裁决规则。 |
| 近零行 clamp | `‖x‖ < eps` 区取 `n=eps`(`Maxs` clamp),闭式解保留 `y·s` 项,与 torch autograd(该区 `dx=dy/eps`)**发散**——这是 A2 语义(01 §6.1),非 bug;golden 用正常尺度输入避开(见 §9)。 |
| `dim` 支持面 | 空集(不归约)/ 单轴 / 连续多轴(含全轴)全支持,重复·乱序·正负混写折算去重后等价;**非连续轴集不支持**(显式拒收),数组长度 ≤ 20。越界或非法元素拒收并结构化上报(带参数名/原始值/期望区间)。与 A2 的差异见 01 §5。 |
| 非连续输入(内存布局) | **不涉及**:本算子为 GE 梯度图专用、无 aclnn(`ACLNNTYPE aclnn_exclude`),不走 nnopbase 的非连续入参通道;def 不声明 `.AutoContiguous()`,GE 图上游保证传入连续 ND 张量。(code-check G16 曾按"资料声明支持非连续"判不一致,系资料原表述含混,已改。) |
| -1/-2 动态 shape | 支持(`DynamicShapeSupportFlag/DynamicRankSupportFlag` on)。infershape 用 `*dx_shape = *x_shape` 整体拷贝,x 为 `[-2]`(未知秩)时 dx 同为 `[-2]`,未知秩正确传播且全程不调 `GetDim`——因此**不需要**额外的 `IsUnknownRank/SetUnknownRank` 分支(加了是等价冗余)。`dim/eps` 为运行期 attr,tiling 期解析实 shape。 |

## 7. 交付物(arch35)

现代约定(**非 `_apt`**),放 `/workspace/zl_tmp/ops-nn/norm/l2_normalize_grad/`:

- **入口**:`op_kernel/l2_normalize_grad.cpp`(`extern "C" __global__ __aicore__`,`GET_TILING_DATA` + `TILING_KEY_IS` 分发)。
- **kernel 头**:`op_kernel/arch35/l2_normalize_grad_regbase_dx_full_load.h`、`_dx_split_d.h`、`_dx_strided.h`、`_dx_strided_split.h`、`_empty.h`、`_regbase_common.h`。
- **CMake 接线**:`op_kernel/CMakeLists.txt` 单 `add_kernel_sources(COMPUTE_UNITS ascend950 AUTO_SYNC false OPTIONS "--cce-no-dcache-flush")`;op-level `CMakeLists.txt` `SUPPORT_COMPUTE_UNIT=ascend950`、`SUPPORT_TILING_DIR=arch35`、`ACLNNTYPE aclnn_exclude`、`DISABLE_IN_OPP TRUE`(照 `mse_loss_grad`)。
- **host**:`op_host/l2_normalize_grad_def.cpp`(单 `AddConfig("ascend950", aicoreConfig)`,I/O dtype `{fp16,fp32}` 无 bf16,attr `dim`/`eps`;**不碰 A2 共享内核/构建**,红线 R2)、`op_host/l2_normalize_grad_infershape.cpp`(dx = x 形状/dtype)、`op_host/arch35/l2_normalize_grad_tiling.{cpp,h}`。
- **proto/config**:`op_graph/l2_normalize_grad_proto.h`;`op_host/config/ascend950/l2_normalize_grad_binary.json`(fp16/fp32 两条,ND,`shape:[-2]`,attr `dim`/`eps`)。
- **通路**:GE(proto+infershape+geir example);无 aclnn(`aclnn_exclude`)、无 tf/onnx/caffe plugin。
- **tests**:`tests/ut/op_host/arch35/`(tiling UT)、`tests/ut/op_host/`(infershape UT)、`tests/st/arch35/`(ttk kernel st csv)、`tests/assets/`(golden + input)。
- **交付件**:本目录 `04_golden/` + `05_test_result/` 四档结果表(CSV) + 06 算子信息表 + 07 自验证报告表。

## 8. 风险与已解决

- **近零行 clamp 区与 torch 发散(已澄清,非 bug)**:`‖x‖<eps` 时闭式解保留 `y·s` 校正项而真 autograd 无此项(01 §6.1、00 §2)。结论:这是 A2 定义,arch35 忠实复刻;golden 用正常尺度输入使 `‖x‖>eps`,泛化"golden~1e-6 附近 >10% 相对误差"按 00 §7 判伪告警。
- **跨步归约(inner>1)性能**:两遍扫 D + 逐 D 累加,搬运翻倍、无向量末轴 reduce,吞吐低于 inner==1 快路。结论:作为一般支持路径(7020),不作性能承诺;主场景(NC/末轴,inner==1)走快路。若实测 A2 owner 确认中间轴用法不落地,可退化为仅 inner==1。
- **归约轴对齐(已知坑,已规避)**:`DataCopyPad.rightPadding` 须补到 **32B(block)对齐**而非 VL 对齐,`D` 任意宽时非对齐会 device `VEC_ERROR`(deep_norm 踩过,00 §7)→ CopyIn 统一 `{true,0,0,0}`。
- **fp16 精度(已规避)**:全程 fp32 累加(`Σx²`/`Σy·dy`/`sqrt`/`clamp`/合成),仅出参 cast fp16,对齐 A2。
- **UB 溢出(已规避)**:full_load 前 tiling 有 UB 容量守卫,`D` 超阈值落 split_d(7010),避免整行 overflow。
- **红线 R2(不碰 A2)**:arch35-only 独立 def/kernel/tiling/config,A2 的 canndev TBE-DSL 实现完全不动;ops-nn 内本算子为全新 arch35-only 算子(无 A2 共享内核),天然隔离。

## 9. 测试与精度验证建议

- **精度判据(per-dtype,CANN 混合判据 isclose)**:fp16 双千分之一(atol=rtol=1e-3)、fp32 双万分之一(1e-4)+ atol 地板 + percent;无 bf16。**泛化 ttk 用 `--compare close`(isclose)**,不用默认 stat_rel_err(纯相对 mare 对含小值域元素[dx 梯度过零点]的输出假阳性)。l2 归约(`Σx²`/`Σy·dy`)全程 fp32 累加 + 平台 `ReduceSum` 即达标(泛化 **1238/1238** PASS,precision/perf/memory_oob 三项全 PASS),**无需手写 Kahan 补偿或 nan-guard**。
  > 唯一敏感的是 7030 跨分块的 `s=Σ(y·dy)`(带对消):顺序累加在 D=70000 时相对误差 4.6e-7,改槽位树形规约后 3.8e-8。`Σx²` 全正、条件好,三种累加方案误差完全相同。
- **golden(双腿)**:功能腿竞品(torch autograd,**不 numpy 重推**):`y=F.normalize(x,p=2,dim,eps)`、`y.backward(dy)` 取 `x.grad`;`clamp_min(eps)==vmaxs`。**新精度腿 fp64**(`tests/assets/golden.py` 走 fp64 闭式 `dx=(dy−y·s)/n`)。GPU 浮点输出 cast 到 NPU 输出 dtype。
- **新精度三方**:NPU/fp64/A100 GPU + ratio≤10(dx=(dy−y·s)/n 含相减相消,归约重 case 聚焦)。
- **覆盖矩阵**:dtype{fp16,fp32} × 各 TilingKey 交叉:
  - 7000 full_load(inner==1):2D `[N,C]` dim=1、末轴 dim=-1;小/中 `D`;`outer` 覆盖单核/多核/末核尾块;`D` 覆盖 32B 对齐 与 **非对齐**(misalign,验 rightPadding)。
  - 7010 split_d(inner==1):整行装不下的大 `D`(含 2^n 与非 2^n);**边界逐格** `D = ubFactorElems`(→7000)与 `+1`(→7010)。
  - 7020 strided(inner>1):4D NCHW dim=1(中间轴)、多种 `inner`(对齐/非对齐/带尾块)。
  - 7030 strided-split(inner>1 且整段 D 常驻不下):大 `D` × 大 `inner`,含 `D > 65535` 的 blockCount 边界档。
  - 8000 empty:含 0 维 shape,0 出现在 outer / D / inner 三种位置。
  - **属性缺省档**:`dim` 不传、`eps` 不传、两者都不传(走 proto 默认值,R2 必测)。
- **DFX 测法**:空 tensor(返回码 + 空输出)、inf/nan 输入(与 A2/torch 对齐传播,非近零区)、-1/-2 动态 shape(tiling 期解析)、`dim` 负轴/重复/乱序等价、轴号不相邻的 `dim` 守卫报错、`eps` 生效(极小 vs 1e-4)。多核确定性:同输入多次跑逐 bit 一致。
- **踩坑沉淀**:泛化走**部署 binary**(`--binary=release`)非 JIT(memory `ttk-binary-mode-for-generalization`);裁决用 00 §7(REAL bug = golden 有限 且 >1% 元素 joint `|g−o|>atol+rtol·|g|`;近零 `>10%` 相对误差为伪告警);先锚 torch/A2 真值再判改码(memory `dont-fix-code-to-match-wrong-test`);验证前时间戳+diff 证明被测=当前源码(memory `always-verify-latest-artifact`)。
