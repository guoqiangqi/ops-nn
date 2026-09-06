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

## 3. 调度结构与 TilingKey

入口 `op_kernel/l2_normalize_grad.cpp`:`GET_TILING_DATA` → 按 `TILING_KEY_IS(...)` 分发到 `arch35/` 下模板类(`Init`+`Process`)。**dtype 不进 runtime key**——沿用 rms_norm_grad 约定,fp16/fp32 由编译期宏 `DTYPE_X` 决定(per-dtype 双 binary,codegen 分别编译),模板类以 `<T_X>` 特化。runtime TilingKey 仅区分 载入方式 / 归约形态 / 空张量。

| TilingKey | 模板类 / 文件 | 适用条件 |
|---|---|---|
| 8000 | `L2NormalizeGradEmpty` / `arch35/l2_normalize_grad_empty.h` | 空张量:`x.numel()==0`(任一维为 0) |
| 7000 | `RegbaseDxFullLoad` / `arch35/l2_normalize_grad_regbase_dx_full_load.h` | `inner==1` 且整行 `D`(2VL 对齐)可载入 UB(`D ≤ DX_UB_FACTOR`) |
| 7010 | `RegbaseDxSplitD` / `arch35/l2_normalize_grad_regbase_dx_split_d.h` | `inner==1` 且 `D > DX_UB_FACTOR` → 沿 D 切、二分归约(`+10` 沿用 rms `DX_SPLIT_KEY` 语义) |
| 7020 | `RegbaseDxStrided` / `arch35/l2_normalize_grad_regbase_dx_strided.h` | `inner>1`:`dim` 在中间轴,跨步归约(§2.2 逐 D 累加,一般路径,较慢) |

- 选择判据(host tiling 计算):先判空(→8000);否则由 `[outer,D,inner]` 求 `inner`:`inner==1` 再按 `D` 与 UB 阈值二选(7000/7010);`inner>1` → 7020。
- **dtype × 上述**:两套 binary(fp16/fp32)× {8000,7000,7010,7020}。这是任务要求"dtype × full_load/split_d × 空张量"的落地形态——dtype 维度落在编译期 binary 集(与 rms 一致),而非 tiling-key 数字位;若后续偏好 dtype 入 key,仅是加一位数字的平凡改动,但本设计遵从参照算子的编译期方案。

## 4. Tiling 设计

host tiling 放 `op_host/arch35/l2_normalize_grad_tiling.{cpp,h}`(arch35-only,`SUPPORT_TILING_DIR = arch35`)。流程沿用 `TilingBaseClass`:`GetPlatformInfo`(取 UB size / AIV 核数 / VL)→ `GetShapeAttrsInfo`(校验:x/y/dy 同形同 dtype∈{fp16,fp32};读 `dim`、`eps`;解析 `[outer,D,inner]`)→ `DoOpTiling`(定 key、切核、反推 UB)→ `GetWorkspaceSize` → `PostTiling`。

- **`[outer,D,inner]` 解析**:归一化 `dim`(处理负数、取单元素;多元素 = 5HD 用法 → 本 arch35 不支持,报错守卫,待 owner 确认);`outer = Π shape[0..dim)`,`D = shape[dim]`,`inner = Π shape[dim+1..]`。
- **核间切分**:一律**按 `outer` 切**(归约组的外层)。`blockFactor = CeilDiv(outer, aivCoreNum)`,`usedCoreNum = CeilDiv(outer, blockFactor)`;每核连续 `blockFactor` 个 outer 组,末核收尾。`inner>1` 时同样按 outer 切(每核负责若干完整 `[D,inner]` 切片),组内 `inner×D` 完整落在本核 → 无跨核归约、无 workspace 归约、天然确定。
- **UB 反推(full_load 7000)**:一次处理 `ubFactorN` 行 × `ubFactorD = AlignUp(D, 2VL)`。所需 buffer(均按 fp32 计):`x`+`y`+`dy` 三输入(fp16 时载入后 cast fp32)+ `reduceBufSq`(Σx² 展开)+ `reduceBufS`(Σy·dy 展开)+ `dx` 出 + `tmpSumSq`/`tmpSumS` 两标量 buf,`DB_NUM=2` 双缓冲。`processSize` 反推确保 `Σbuffer ≤ ubSize − UB_RESERVED`;`D` 超此上限(经验阈值同 rms `DX_UB_FACTOR=6144` elements)→ 落 `split_d`(7010)。
- **UB 反推(split_d 7010)**:固定 `ubFactorD`(如 4096),沿 D 分块二分累加(`bodyPart` = 小于 D 的最大二次幂,给二分归约用),两遍扫 D。
- **UB 反推(strided 7020)**:一次处理 `inner` 宽的列 tile(过大再切),两个 `inner` 宽 fp32 累加 buf + x/y/dy 载入 buf;按 outer 逐组、组内逐 D 累加。
- **TilingData 字段(`L2NormalizeGradRegbaseDxTilingData`)**:
  `int64_t dim`(resolved 单轴)、`int64_t outer`、`int64_t D`、`int64_t inner`、`float eps`、`int64_t blockFactor`、`int64_t usedCoreNum`、`int64_t bodyPart`(仅 7010)。空张量另用精简 `L2NormalizeGradEmptyTilingData`(usedCoreNum/totalNum 等)。
  > 相对 rms `RmsNormGradRegbaseDxTilingData{rows,cols,blockFactorDx,bodyPart,usedCoreNumDx}`:`rows→outer`、`cols→D`,新增 `inner`、`eps`、`dim`;删除全部 dgamma/`RmsNormGradRegbaseTilingData` dgamma 字段与 `BigM`/`Empty(dgamma)` 变体。

## 5. Kernel 实现要点 / 改造点

数据流(full_load 7000,逐条对照 `rms_norm_grad_regbase_dx_full_load.h`):

1. **Init**:GM buffer 只挂 `xGm_/yGm_/dyGm_/dxGm_`(**删 `rstdGm_`/`gammaGm_`/`dgammaGm_`**),按 `coreIdx*blockFactor*D` 偏移。`InitBuffer`:`inQueueX_/inQueueY_/inQueueDy_`(VECIN,DB)、`outQueueDx_`(VECOUT,DB)、`reduceBufSq_`+`reduceBufS_`(`ubFactorN*colsAlign2VL`)、`tmpSumSq_`+`tmpSumS_`。**删 `gammaBuf_`、`inQueueRstd_`**。`colsAlignBlock_ = AlignUp(D, 8或16)`,`colsAlign2VL_ = AlignUp(D, 128)`。**删 `avgFactor1_`**。
2. **CopyIn**:三输入各一次 `DataCopyPad`(`blockCount=calcRow`,`blockLen=D*sizeof(T)`)。⚠️ `rightPadding` 走 `{true,0,0,0}` 让搬运层补零到 **32B(block)对齐**(不是 VL 对齐)——归约轴 `D` 任意宽,非 32B 对齐会触发 device `VEC_ERROR`(deep_norm 实际踩过,00 §7)。
3. **第一遍 `__VEC_SCOPE__`(两路归约展开)**:逐 row × repeat,`LoadAndCast(xReg,…)`→`Mul(sqReg, xReg, xReg)`→ 写 `reduceSqAddr`;`LoadAndCast(yReg)`+`LoadAndCast(dyReg)`→`Mul(sReg, yReg, dyReg)`→ 写 `reduceSAddr`。**对照 rms**:rms 是 `dy*gamma` 与 `x*rstd` 相乘再相乘成一路;这里换成 `x*x` 与 `y*dy` **两路独立** reduce buffer。全程 `RegTensor<float>`,fp32 累加。
4. **两次 `MultiReduceSum`**:`reduceSq→tmpSumSq`、`reduceS→tmpSumS`,各自 `Pattern::Reduce::AR`,尾列补零(`colsAlign2VL_-colsAlignBlock_`)沿用 rms `MultiReduceSum` 补零逻辑。得每行 `sq`、`s`。
5. **分母 clamp(核内新增,rms 无)**:对 `sq` 标量:`Sqrt(normReg, sqReg)` → `Maxs(nReg, normReg, eps, mask)`(clamp,对齐 A2 `vmaxs`;`Maxs` 是标量-max MicroAPI)→ `Reciprocal(nInvReg, nReg)` 得 `1/n`(每行一个标量,`DIST_BRC_B32` 广播)。
   > 注意 memory `ascendc-regbase-vf-gotchas`:VF 必须 `__VEC_SCOPE__` 包裹;此处只用 `Maxs`(标量 max)不用 `CompareScalar`,无需 `CMPMODE` 模板;若改用比较-选择实现 clamp 才需带 `CMPMODE::GT`。
6. **第二遍 `__VEC_SCOPE__`(elementwise 合成)**:广播 `s`(`DIST_BRC_B32`,`sAddr+r`)与 `nInv`;逐 repeat:`Mul(ysReg, yReg, sReg)`→`Sub(subReg, dyReg, ysReg)`→`Mul(dxReg, subReg, nInvReg)`;fp32 直存,fp16 `Cast<T_X,float,castTraitB322B16>`+`DIST_PACK_B32` 存。**对照 rms**:结构同(广播标量→`Mul`/`Sub`/`Mul`→cast 存),但用 `dy − y·s` 而非 `dy*gamma − x*rstd*mean`,末乘 `1/n` 而非 rms 的 `rstd`。**删 avgFactor `Muls`**。
7. **CopyOutDx**:同 rms `DataCopyPad` 出参。

**split_d(7010)改造点**:照搬 `rms_norm_grad_regbase_dx_split_d.h` 的 `FormerProcess`(沿 D 分块 → `WholeReduceSum` → 多级二分)与 `LatterProcess`(第二遍写 dx),但 **两路累加**(`sq`、`s` 各一套 level buffer 与 `tmpSum`),删 gamma/rstd,分母 clamp 同 §5.5。

**strided(7020)要点**:按 §2.2,对每 outer `o` 载 `[D,inner]` 连续切片;两个 `inner` 宽 fp32 累加 buffer,`for d: Mul+Add` 累加 `Σx²`、`Σy·dy`;累加后逐 `inner` 元素 `Sqrt`+`Maxs`+`Reciprocal`;第二遍 `for d` 算 `dx_d=(dy_d−y_d·acc_s)·nInv` 并存。无跨 lane 归约。

## 6. 支持范围(对齐 A2)

呼应 01 §3/§5、00 §3。**只写支持面,实现细节见 §2-5。**

- **dtype**:`float16` / `float32` 二选一,x/y/dy/dx **同 dtype**;**无 bf16**(对齐 A2 `check_dtype(("float16","float32"))`;不新增)。
- **shape / format**:ND,1D–8D;`x == y == dy` 同形(host 强制,不等报错);`dx` 同形同 dtype(infershape 取 x)。
- **attr**:`dim`(ListInt,契约默认 `[1]`)—— **单归一化轴**(对齐 A2 实证 `dim=1`;负轴归一化到正);多轴(5HD `[1,4]`)**不支持**、报错守卫,待 A2 owner 确认。`eps`(Float,默认 **`1e-4`**,以 proto 为准)—— 分母下限,`max(‖x‖, eps)`。
- **边界守卫**:dtype/format/同形不满足 → `OP_LOGE_FOR_INVALID_DTYPE/SHAPE/…`(参照 `norm/add_layer_norm`,非裸 `OP_LOGE`)返回失败。
- **通路**:仅 GE 图(proto + infershape + geir example);**无 aclnn / 无 tf / onnx / caffe / torch 单算子**(GE 梯度图内部反向算子,01 §3.3)。

### 6.x DFX / 边界与异常输入支持声明

| 项 | 声明 |
|---|---|
| 确定性 | **确定**。每个输出组由单核完成,fp32 累加顺序固定(行内 `ReduceSum AR` 或逐 D 累加均确定),**无跨核归约 / 无 atomic / 无 workspace 累加**,多核输出逐 bit 稳定。 |
| 空 tensor | `x.numel()==0`(任一维为 0)→ 独立 **TilingKey 8000**,输出 dx 为空、不进 compute;不报错。 |
| inf / nan | **不特殊处理,按 IEEE 传播**,对齐 A2(TBE-DSL `vmul/vsum/vsqrt/vmaxs/vdiv` 无 nan 守卫):`Σx²` 含 inf→inf、`sqrt(inf)=inf`、`dy/inf=0` 等自然结果;`nan` 透传。判读用 00 §7 裁决规则。 |
| 近零行 clamp | `‖x‖ < eps` 区取 `n=eps`(`Maxs` clamp),闭式解保留 `y·s` 项,与 torch autograd(该区 `dx=dy/eps`)**发散**——这是 A2 语义(01 §6.1),非 bug;golden 用正常尺度输入避开(见 §9)。 |
| 非连续 / -1/-2 动态 shape | 非连续由 def `AutoContiguous` 在图层规整;动态 shape 支持(`DynamicShapeSupportFlag/DynamicRankSupportFlag` on)——`dim/eps` 为运行期 attr,tiling 期解析实 shape。 |

## 7. 交付物(arch35)

现代约定(**非 `_apt`**),放 `/workspace/zl_tmp/ops-nn/norm/l2_normalize_grad/`:

- **入口**:`op_kernel/l2_normalize_grad.cpp`(`extern "C" __global__ __aicore__`,`GET_TILING_DATA` + `TILING_KEY_IS` 分发)。
- **kernel 头**:`op_kernel/arch35/l2_normalize_grad_regbase_dx_full_load.h`、`_dx_split_d.h`、`_dx_strided.h`、`_empty.h`、`_regbase_common.h`。
- **CMake 接线**:`op_kernel/CMakeLists.txt` 单 `add_kernel_sources(COMPUTE_UNITS ascend950 AUTO_SYNC false OPTIONS "--cce-no-dcache-flush")`;op-level `CMakeLists.txt` `SUPPORT_COMPUTE_UNIT=ascend950`、`SUPPORT_TILING_DIR=arch35`、`ACLNNTYPE aclnn_exclude`、`DISABLE_IN_OPP TRUE`(照 `mse_loss_grad`)。
- **host**:`op_host/l2_normalize_grad_def.cpp`(单 `AddConfig("ascend950", aicoreConfig)`,I/O dtype `{fp16,fp32}` 无 bf16,attr `dim`/`eps`;**不碰 A2 共享内核/构建**,红线 R2)、`op_host/l2_normalize_grad_infershape.cpp`(dx = x 形状/dtype)、`op_host/arch35/l2_normalize_grad_tiling.{cpp,h}`。
- **proto/config**:`op_graph/l2_normalize_grad_proto.h`;`op_host/config/ascend950/l2_normalize_grad_binary.json`(fp16/fp32 两条,ND,`shape:[-2]`,attr `dim`/`eps`)。
- **通路**:GE(proto+infershape+geir example);无 aclnn(`aclnn_exclude`)、无 tf/onnx/caffe plugin。
- **tests**:`tests/ut/op_host/arch35/`(tiling UT)、`tests/ut/op_host/`(infershape UT)、`tests/st/arch35/`(ttk kernel st csv)、`tests/assets/`(golden + input)。
- **交付件**:本目录 `04_golden/` + 泛化/精度/性能 xlsx + 06 算子信息表 + 07 自验证报告表。

## 8. 风险与已解决

- **近零行 clamp 区与 torch 发散(已澄清,非 bug)**:`‖x‖<eps` 时闭式解保留 `y·s` 校正项而真 autograd 无此项(01 §6.1、00 §2)。结论:这是 A2 定义,arch35 忠实复刻;golden 用正常尺度输入使 `‖x‖>eps`,泛化"golden~1e-6 附近 >10% 相对误差"按 00 §7 判伪告警。
- **跨步归约(inner>1)性能**:两遍扫 D + 逐 D 累加,搬运翻倍、无向量末轴 reduce,吞吐低于 inner==1 快路。结论:作为一般支持路径(7020),不作性能承诺;主场景(NC/末轴,inner==1)走快路。若实测 A2 owner 确认中间轴用法不落地,可退化为仅 inner==1。
- **归约轴对齐(已知坑,已规避)**:`DataCopyPad.rightPadding` 须补到 **32B(block)对齐**而非 VL 对齐,`D` 任意宽时非对齐会 device `VEC_ERROR`(deep_norm 踩过,00 §7)→ CopyIn 统一 `{true,0,0,0}`。
- **fp16 精度(已规避)**:全程 fp32 累加(`Σx²`/`Σy·dy`/`sqrt`/`clamp`/合成),仅出参 cast fp16,对齐 A2。
- **UB 溢出(已规避)**:full_load 前 tiling 有 UB 容量守卫,`D` 超阈值落 split_d(7010),避免整行 overflow。
- **红线 R2(不碰 A2)**:arch35-only 独立 def/kernel/tiling/config,A2 的 canndev TBE-DSL 实现完全不动;ops-nn 内本算子为全新 arch35-only 算子(无 A2 共享内核),天然隔离。

## 9. 测试与精度验证建议

- **精度判据(per-dtype,CANN 混合判据 isclose)**:fp16 双千分之一(atol=rtol=1e-3)、fp32 双万分之一(1e-4)+ atol 地板 + percent;无 bf16。**泛化 ttk 用 `--compare close`(isclose)**,不用默认 stat_rel_err(纯相对 mare 对含小值域元素[dx 梯度过零点]的输出假阳性)。l2 归约(`Σx²`/`Σy·dy`)为逐行、规模有限,全程 fp32 累加即达标(泛化 1018/1018 PASS、三方全 PASS),无需 Kahan/nan-guard。
- **golden(双腿)**:功能腿竞品(torch autograd,**不 numpy 重推**):`y=F.normalize(x,p=2,dim,eps)`、`y.backward(dy)` 取 `x.grad`;`clamp_min(eps)==vmaxs`。**新精度腿 fp64**(`tests/assets/golden.py` 走 fp64 闭式 `dx=(dy−y·s)/n`)。GPU 浮点输出 cast 到 NPU 输出 dtype。
- **新精度三方**:NPU/fp64/A100 GPU + ratio≤10(dx=(dy−y·s)/n 含相减相消,归约重 case 聚焦)。
- **覆盖矩阵**:dtype{fp16,fp32} × 各 TilingKey 交叉:
  - 7000 full_load(inner==1):2D `[N,C]` dim=1、末轴 dim=-1;小/中 `D`;`outer` 覆盖单核/多核/末核尾块;`D` 覆盖 32B 对齐 与 **非对齐**(misalign,验 rightPadding)。
  - 7010 split_d(inner==1):`D > DX_UB_FACTOR`(大 D,含 2^n 与非 2^n)。
  - 7020 strided(inner>1):4D NCHW dim=1(中间轴)、多种 `inner`;若 owner 确认不落地则跳过。
  - 8000 empty:含 0 维 shape。
- **DFX 测法**:空 tensor(返回码 + 空输出)、inf/nan 输入(与 A2/torch 对齐传播,非近零区)、-1/-2 动态 shape(tiling 期解析)、非连续输入(AutoContiguous)、`dim` 负轴/单轴、多轴 `dim` 守卫报错、`eps` 生效(极小 vs 1e-4)。多核确定性:同输入多次跑逐 bit 一致。
- **踩坑沉淀**:泛化走**部署 binary**(`--binary=release`)非 JIT(memory `ttk-binary-mode-for-generalization`);裁决用 00 §7(REAL bug = golden 有限 且 >1% 元素 joint `|g−o|>atol+rtol·|g|`;近零 `>10%` 相对误差为伪告警);先锚 torch/A2 真值再判改码(memory `dont-fix-code-to-match-wrong-test`);验证前时间戳+diff 证明被测=当前源码(memory `always-verify-latest-artifact`)。
