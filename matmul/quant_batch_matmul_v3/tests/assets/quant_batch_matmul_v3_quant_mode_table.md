# 量化模式判定条件与入参dtype完整对照表 — Ascend 950

> 基于 `aclnnQuantMatmulV5.md` 950约束表 + 950 binary JSON交叉验证整理
> **对齐op_tiling代码判定逻辑**: 双轴(x1+x2)独立判定 → 组合映射 → 输出dtype变体
> **列顺序 = QuantBatchMatmulV3算子入参顺序**: x1(idx0) → x2(idx1) → scale(idx2) → offset(idx3) → bias(idx4) → pertoken_scale(idx5) → y(out0)
> **V5→算子映射**: x2Scale→scale, x2Offset→offset, x1Scale→pertoken_scale, out→y; **yScale/x1Offset/yOffset不传入V3算子**
> binary验证: ✓=md+binary均有, ✗=md有但binary无(预留), ⚠=binary有但原表缺失(已补入)
> binary中offset/bias/pertoken_scale均为optional, 同一binary可覆盖pertoken=null(T-C动态)与pertoken=FP32(K-C)两种场景
> FP8×FP4 mx伪量化已去除; T-CG伪量化已去除

---

## 量化模式判定流程（对齐op_tiling代码）

> 判定流程分三步: Step1判x2(scale侧) → Step2判x1(pertoken侧) → Step3组合映射+输出变体
> 代码来源: `quant_batch_matmul_v3_tiling_base.cpp` SetX2QuantMode()/SetX1QuantMode()/SetQuantMode()

### Step 1 — X2量化模式判定(scale侧)

> 代码: `SetX2QuantMode()`, 优先级从P1到P4依次匹配

| P | 条件 | x2QuantMode | 对应场景 |
|---|---|---|---|
| P1 | `scaleDtype == DT_FLOAT8_E8M0` (IsMicroScaling) | MX_PERGROUP | mx(G-G) |
| P2 | `isFp8Hif8Input` ∧ `scaleDtype == DT_FLOAT` ∧ `scaleShapeLen > 1` ∧ `(scaleShapeLen > 2 ∨ scaleShape[0] != 1 ∨ groupSizeN > 1)` | PERBLOCK | B-B(G-B走V4) |
| P3 | `scaleShape[-1] == 1` (scale last dim == 1) | PERTENSOR | T-T静态/T-T动态 |
| P4 | `scaleShape[-1] == nSize` (scale last dim == n) | PERCHANNEL | T-C静态/K-C |

> `LAST_FIRST_DIM_INDEX = 1`, `SCALE_PERGROUP_MIN_DIM_NUM = 2`
> `isFp8Hif8Input = (aDtype ∈ {FP8_E4M3FN, FP8_E5M2, HIFLOAT8})`; INT8/INT4不满足此条件 → INT8/INT4永远不会走P2(PERBLOCK)
> P2条件展开: scale至少2维, 且满足(3维以上 ∨ 首维非1 ∨ groupSizeN>1) — 排除shape=(1,1)这种2维单元素scale
> P3/P4: scale无论是UINT64/INT64/FP32/BF16, 只要shape[-1]==1就走PERTENSOR, shape[-1]==n就走PERCHANNEL
> P3/P4不检查scaleDtype — UINT64 scale的shape=(1,)走PERTENSOR(T-T静态), shape=(n,)走PERCHANNEL(T-C静态)

### Step 2 — X1量化模式判定(pertoken侧)

> 代码: `SetX1QuantMode()`, 优先级从P0到P4依次匹配

| P | 条件 | x1QuantMode | 对应场景 |
|---|---|---|---|
| P0 | `pertokenShape == nullptr` | skip(DEFAULT) | pertoken不参与: T-C静态/T-C动态INT8/INT4 |
| P1 | `scaleDtype == DT_FLOAT8_E8M0` (IsMicroScaling) | MX_PERGROUP | mx(G-G) |
| P2 | `isFp8Hif8Input` ∧ `perTokenScaleDtype == DT_FLOAT` ∧ `pertokenLen > 1` | PERBLOCK | B-B |
| P3 | `isFp8Hif8Input` ∧ `pertokenLen == 1` ∧ `pertoken[-1] == 1` | PERTENSOR | isDoubleScale(T-T动态) |
| P4 | `pertokenLen == 1` ∧ `pertoken[-1] == mSize` | PERTOKEN | K-C/T-C动态 |

> P0: pertoken=null时x1QuantMode保持DEFAULT, 不设任何flag — 对应md的pertoken=null场景(T-C静态/动态)
> P2: 仅FP8/HIF8可走PERBLOCK; INT8的pertokenLen>1不会走此路径(INT8不在isFp8Hif8Input中)
> P3: 仅FP8/HIF8 + pertoken.shape=(1,) → isDoubleScale=true — md新增场景T-T动态
> P4: pertoken.shape=(m,) → isPertoken=true — FP8/HIF8走T-C动态, INT8/INT4走K-C

### Step 3 — 组合映射(x1+x2 → 量化场景 + 公式)

> 代码: `SetQuantMode()` 将x1/x2结果映射到boolean flags, 再由tiling template选择kernel
> isPerChannel=(x2==PERCHANNEL), isPerTensor=(x2==PERTENSOR), isDoubleScale=(x1==PERTENSOR), isPertoken=(x1==PERTOKEN), isMxPerGroup=(x1==MX∧x1==x2), isPerBlock=(x1==PERBLOCK)

| x1QuantMode | x2QuantMode | boolean flags | 量化场景 | 公式 | 备注 |
|---|---|---|---|---|---|
| MX_PERGROUP | MX_PERGROUP | isMxPerGroup | **mx(G-G)** | 预乘scale到输入, matmul后不乘scale | x1==x2必须一致 |
| PERBLOCK | PERBLOCK | isPerBlock | **B-B** | block级分K轴matmul×scale | groupSizeM=1→G-B(V4); groupSizeM=128→B-B(V3) |
| PERTOKEN | PERCHANNEL | isPertoken+isPerChannel | **K-C** | out = matmul×scale×pertoken [+bias] | scale.shape=(n,), pertoken.shape=(m,) |
| PERTOKEN | PERTENSOR | isPertoken+isPerTensor | **T-C动态FP8/HIF8** | out = matmul×scale×pertoken+bias | scale.shape=(1,), pertoken.shape=(m,); 仅FP8/HIF8 |
| PERTENSOR | PERTENSOR | isDoubleScale+isPerTensor | **T-T动态**(isDoubleScale) | out = matmul×scale×pertoken+bias | scale.shape=(1,), pertoken.shape=(1,); 仅FP8/HIF8 |
| DEFAULT(skip) | PERTENSOR | isPerTensor | **T-T静态**(per-tensor deq_scale) | out = (matmul+bias)×deq_scale | pertoken=null, scale=UINT64, scale.shape=(1,) |
| DEFAULT(skip) | PERCHANNEL | isPerChannel | **T-C静态**(per-channel deq_scale) | out = (matmul+bias)×deq_scale | pertoken=null, scale=UINT64/INT64, scale.shape=(n,) |
| PERTOKEN | PERCHANNEL | isPertoken+isPerChannel | **K-C(INT8/INT4)** | out = matmul×scale×pertoken [+bias] | INT8/INT4, pertoken.shape=(m,), scale.shape=(n,) |
| PERTOKEN | PERTENSOR | isPertoken+isPerTensor | **T-T动态INT8/INT4** | out = matmul×scale×pertoken+bias | INT8/INT4, scale.shape=(1,), pertoken.shape=(m,) |

> **K-C与T-C动态FP8/HIF8公式相同**: out = matmul×scale×pertoken[+bias], 区别仅在于scale/pertoken的shape
> **T-T动态(isDoubleScale)公式与T-C动态相同**: 两者都是pertoken参与计算, 区别仅在于pertoken.shape=(1,)vs(m,)
> **T-T静态 vs T-C静态**: 公式相同 out=(matmul+bias)×deq_scale, 区别仅在于scale.shape=(1,)vs(n,)
> **代码不区分T-C静态中scale=UINT64和scale=FP32**: 只要scale.shape[-1]==1就走PERTENSOR; 但binary中UINT64 scale和FP32 scale是不同的binary entry
> **T-C动态INT8/INT4的bias位置**: md标注"bias后加"(与T-C静态"bias前加"相反), 但代码tiling不显式区分bias位置, 由kernel内部处理

### 输出dtype变体（y-dtype不影响量化模式判定）

> 代码`SetQuantMode()`不看y dtype, y=INT32/INT8不改变x1/x2判定结果
> 输出变体在量化模式判定完成后, 由tiling data传递给kernel处理

| y dtype | 影响的量化场景 | 公式修改 | binary特征 |
|---|---|---|---|
| **y=INT32(纯整数)** | T-T静态(scale=UINT64), T-C静态(scale.shape=(n)), T-C动态INT8(scale=FP32/BF16) | **scale不参与计算**: out = matmul+bias | INT8×INT8专用INT32 binary; 仅3个ND binary + 3个NZ binary |
| **y=INT8(requant)** | T-T静态(INT8×INT8 + scale=UINT64 + offset=null或FP32) | **clip量化**: f32_2_s9(matmul×deq_scale)+f32_2_s9(offset) → clip[-128,127] | INT8×INT8专用INT8 binary; ND_ND_int8_int8_int8 |
| y=FP16/BF16/FP32 | 所有场景 | 正常公式(见Step3) | 标准binary |

> **纯整数(y=INT32)**: 仅INT8×INT8支持, 不影响x1/x2量化模式判定; scale被传入但不参与计算; tiling仍按原量化模式走(isPerTensor/isPerChannel等)
> **requant(y=INT8)**: 仅INT8×INT8+UINT64 scale支持; offset可以为null或FP32(单独传入,非uint64内嵌)
> **T-C动态FP8/HIF8/K-C不支持y=INT32和y=INT8**: binary中没有FP8/HIF8的INT32/INT8输出entry

### K-G(INT4 pergroup) — 走V4算子, 不在V3判定流程中

> V3 tiling代码没有K-G判定路径; K-G在V5层面通过isA4W4PergroupNonSymmetric分流到V4
> V3 binary中offset=float32(opt), K-G需要offset=FP16 → dtype不匹配, 故走V4

| x1 | x2 | scale(x2Scale) | offset(x2Offset) | bias | pertoken_scale(x1Scale) | y | groupSize | bin(V4) |
|---|---|---|---|---|---|---|---|---|
| INT4 | INT4 | FLOAT32(opt) | FLOAT16(opt) | BFLOAT16(opt) | FLOAT32(opt) | BF16 | [1,1,256] | V4_ND_ND_int4_int4_bf16 |
| INT4 | INT4 | FLOAT32(opt) | FLOAT16(opt) | BFLOAT16(opt) | FLOAT32(opt) | FP16 | [1,1,256] | V4_ND_ND_int4_int4_fp16 |

> K-G走V4而非V3: V3 binary中offset=float32, K-G需要offset=float16 → dtype不匹配
> groupSize=[1,1,256]; k=1024的倍数, n=256的倍数; transposeX1=false, transposeX2=true
> V4 binary中x2_offset=float16(opt), 完全匹配K-G的offset=FP16需求

---

## 各量化场景入参dtype完整组合表（算子入参顺序）

> 每行对应一个具体的dtype组合, 列出binary filename供逐项核对
> bin列省略 `QuantBatchMatmulV3_` 前缀; `(opt)` 表示binary中该参数dtype为optional(运行时可传null)
> `pertoken=null` 表示运行时pertoken_scale传null(使用binary中float32(opt)的entry); `pertoken=FP32` 表示运行时传入

### mx(G-G) — x1=MX_PERGROUP + x2=MX_PERGROUP

| x1 | x2 | scale | offset | bias | pertoken_scale | y | bin |
|---|---|---|---|---|---|---|---|
| FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT8_E8M0 | null(opt) | null/FLOAT32(opt) | FLOAT8_E8M0 | FP16 | mxfp8e4m3_mxfp8e4m3_float8_e8m0_fp16 |
| FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT8_E8M0 | null(opt) | null/FLOAT32(opt) | FLOAT8_E8M0 | BF16 | mxfp8e4m3_mxfp8e4m3_float8_e8m0_bf16 |
| FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT8_E8M0 | null(opt) | null/FLOAT32(opt) | FLOAT8_E8M0 | FP32 | mxfp8e4m3_mxfp8e4m3_float8_e8m0_fp32 |
| FLOAT8_E4M3FN | FLOAT8_E5M2 | FLOAT8_E8M0 | null(opt) | null/FLOAT32(opt) | FLOAT8_E8M0 | FP16 | mxfp8e4m3_mxfp8e5m2_float8_e8m0_fp16 |
| FLOAT8_E4M3FN | FLOAT8_E5M2 | FLOAT8_E8M0 | null(opt) | null/FLOAT32(opt) | FLOAT8_E8M0 | BF16 | mxfp8e4m3_mxfp8e5m2_float8_e8m0_bf16 |
| FLOAT8_E4M3FN | FLOAT8_E5M2 | FLOAT8_E8M0 | null(opt) | null/FLOAT32(opt) | FLOAT8_E8M0 | FP32 | mxfp8e4m3_mxfp8e5m2_float8_e8m0_fp32 |
| FLOAT8_E5M2 | FLOAT8_E4M3FN | FLOAT8_E8M0 | null(opt) | null/FLOAT32(opt) | FLOAT8_E8M0 | FP16 | mxfp8e5m2_mxfp8e4m3_float8_e8m0_fp16 |
| FLOAT8_E5M2 | FLOAT8_E4M3FN | FLOAT8_E8M0 | null(opt) | null/FLOAT32(opt) | FLOAT8_E8M0 | BF16 | mxfp8e5m2_mxfp8e4m3_float8_e8m0_bf16 |
| FLOAT8_E5M2 | FLOAT8_E4M3FN | FLOAT8_E8M0 | null(opt) | null/FLOAT32(opt) | FLOAT8_E8M0 | FP32 | mxfp8e5m2_mxfp8e4m3_float8_e8m0_fp32 |
| FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT8_E8M0 | null(opt) | null/FLOAT32(opt) | FLOAT8_E8M0 | FP16 | mxfp8e5m2_mxfp8e5m2_float8_e8m0_fp16 |
| FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT8_E8M0 | null(opt) | null/FLOAT32(opt) | FLOAT8_E8M0 | BF16 | mxfp8e5m2_mxfp8e5m2_float8_e8m0_bf16 |
| FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT8_E8M0 | null(opt) | null/FLOAT32(opt) | FLOAT8_E8M0 | FP32 | mxfp8e5m2_mxfp8e5m2_float8_e8m0_fp32 |
| FLOAT4_E2M1 | FLOAT4_E2M1 | FLOAT8_E8M0 | null(opt) | null/FLOAT32(opt) | FLOAT8_E8M0 | FP16 | mxfp4e2m1_mxfp4e2m1_float8_e8m0_fp16 |
| FLOAT4_E2M1 | FLOAT4_E2M1 | FLOAT8_E8M0 | null(opt) | null/FLOAT32(opt) | FLOAT8_E8M0 | BF16 | mxfp4e2m1_mxfp4e2m1_float8_e8m0_bf16 |
| FLOAT4_E2M1 | FLOAT4_E2M1 | FLOAT8_E8M0 | null(opt) | null/FLOAT32(opt) | FLOAT8_E8M0 | FP32 | mxfp4e2m1_mxfp4e2m1_float8_e8m0_fp32 |

> mx binary: scale和pertoken_scale均为float8_e8m0(opt), offset=float32(opt), bias=float32(opt)
> FP8×FP4伪量化已去除

### B-B — x1=PERBLOCK + x2=PERBLOCK

> B-B(FP8/HIF8): groupSize=[128,128,128], 走V3算子
> G-B(INT8): 走V4算子(isA8W8Perblock=true) — INT8不在isFp8Hif8Input中, 代码P2条件排除INT8
> 代码判定条件: x1: isFp8Hif8Input ∧ perTokenScaleDtype==FP32 ∧ pertokenLen>1; x2: isFp8Hif8Input ∧ scaleDtype==FP32 ∧ scaleShapeLen>1 ∧ (scaleShapeLen>2 ∨ scaleDim0!=1 ∨ groupSizeN>1)
> Checker约束: groupSizeM∈{1,128}, groupSizeK==128, groupSizeN==128; B-B不支持bias(bias必须null)
> B-B与K-C/T-C动态共享同一组binary, 区别仅groupSize=[128,128,128] vs 0

**B-B(FP8/HIF8) — 走V3算子**

| x1 | x2 | scale | offset | bias | pertoken_scale | y | groupSize | bin(V3) |
|---|---|---|---|---|---|---|---|---|
| FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT32 | null(opt) | null(opt) | FLOAT32 | FP16 | [128,128,128] | ND_ND_fp8e4m3_fp8e4m3_fp32_fp16 |
| FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT32 | null(opt) | null(opt) | FLOAT32 | BF16 | [128,128,128] | ND_ND_fp8e4m3_fp8e4m3_fp32_bf16 |
| FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT32 | null(opt) | null(opt) | FLOAT32 | FP32 | [128,128,128] | ND_ND_fp8e4m3_fp8e4m3_fp32_fp32 |
| FLOAT8_E4M3FN | FLOAT8_E5M2 | FLOAT32 | null(opt) | null(opt) | FLOAT32 | FP16 | [128,128,128] | ND_ND_fp8e4m3_fp8e5m2_fp32_fp16 |
| FLOAT8_E4M3FN | FLOAT8_E5M2 | FLOAT32 | null(opt) | null(opt) | FLOAT32 | BF16 | [128,128,128] | ND_ND_fp8e4m3_fp8e5m2_fp32_bf16 |
| FLOAT8_E4M3FN | FLOAT8_E5M2 | FLOAT32 | null(opt) | null(opt) | FLOAT32 | FP32 | [128,128,128] | ND_ND_fp8e4m3_fp8e5m2_fp32_fp32 |
| FLOAT8_E5M2 | FLOAT8_E4M3FN | FLOAT32 | null(opt) | null(opt) | FLOAT32 | FP16 | [128,128,128] | ND_ND_fp8e5m2_fp8e4m3_fp32_fp16 |
| FLOAT8_E5M2 | FLOAT8_E4M3FN | FLOAT32 | null(opt) | null(opt) | FLOAT32 | BF16 | [128,128,128] | ND_ND_fp8e5m2_fp8e4m3_fp32_bf16 |
| FLOAT8_E5M2 | FLOAT8_E4M3FN | FLOAT32 | null(opt) | null(opt) | FLOAT32 | FP32 | [128,128,128] | ND_ND_fp8e5m2_fp8e4m3_fp32_fp32 |
| FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT32 | null(opt) | null(opt) | FLOAT32 | FP16 | [128,128,128] | ND_ND_fp8e5m2_fp8e5m2_fp32_fp16 |
| FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT32 | null(opt) | null(opt) | FLOAT32 | BF16 | [128,128,128] | ND_ND_fp8e5m2_fp8e5m2_fp32_bf16 |
| FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT32 | null(opt) | null(opt) | FLOAT32 | FP32 | [128,128,128] | ND_ND_fp8e5m2_fp8e5m2_fp32_fp32 |
| HIFLOAT8 | HIFLOAT8 | FLOAT32 | null(opt) | null(opt) | FLOAT32 | FP16 | [128,128,128] | ND_ND_hif8_hif8_fp32_fp16 |
| HIFLOAT8 | HIFLOAT8 | FLOAT32 | null(opt) | null(opt) | FLOAT32 | BF16 | [128,128,128] | ND_ND_hif8_hif8_fp32_bf16 |
| HIFLOAT8 | HIFLOAT8 | FLOAT32 | null(opt) | null(opt) | FLOAT32 | FP32 | [128,128,128] | ND_ND_hif8_hif8_fp32_fp32 |

> B-B: 不支持INT8输入, 不支持bias; bias=null, offset=null(均使用binary中的optional参数传null)
> PerBlock template中: groupSizeM==1 → x1QuantMode=PERGROUP_MODE(G-B走V4); groupSizeM==128 → x1QuantMode=PERBLOCK_MODE(B-B走V3)

**G-B(INT8) — 走V4算子**

> G-B(INT8×INT8 block级): isA8W8Perblock=true → 调用QuantBatchMatmulV4, 不走V3
> V4 binary参数名与V3不同: V4用x2Scale/x1Scale/x2Offset, V3用scale/pertoken_scale/offset

| x1 | x2 | scale(x2Scale) | offset(x2Offset) | bias | pertoken_scale(x1Scale) | y | groupSize | bin(V4) |
|---|---|---|---|---|---|---|---|---|
| INT8 | INT8 | FLOAT32(opt) | BFLOAT16(opt) | FLOAT32(opt) | FLOAT32(opt) | BF16 | [1,128,128] | V4_ND_ND_int8_int8_bf16 |

> G-B走V4而非V3: 代码isFp8Hif8Input排除INT8, INT8无法走P2(PERBLOCK); 且V3 binary中INT8 bias=int32(opt), G-B需要bias=FP32 → dtype不匹配

### K-C — x1=PERTOKEN + x2=PERCHANNEL

> K-C(INT8/INT4/FP8/HIF8): pertoken.shape=(m,) + scale.shape=(n,)
> isPertoken=true + isPerChannel=true
> K-C与T-C动态FP8/HIF8公式相同: out = matmul×scale×pertoken[+bias]

**INT8×INT8 K-C**

| x1 | x2 | scale | offset | bias | pertoken_scale | y | scale.shape | pertoken.shape | bin |
|---|---|---|---|---|---|---|---|---|---|
| INT8 | INT8 | FLOAT32 | null(opt) | null/INT32(opt) | FP32 | FP16 | (n,) | (m,) | ND_ND_ND_int8_int8_fp32_fp16 |
| INT8 | INT8 | FLOAT32 | null(opt) | null/INT32(opt) | FP32 | BF16 | (n,) | (m,) | ND_ND_ND_int8_int8_fp32_bf16 |
| INT8 | INT8 | BFLOAT16 | null(opt) | null/INT32(opt) | FP32 | BF16 | (n,) | (m,) | ND_ND_ND_int8_int8_bf16_bf16 |

**INT4×INT4 K-C**

| x1 | x2 | scale | offset | bias | pertoken_scale | y | scale.shape | pertoken.shape | bin |
|---|---|---|---|---|---|---|---|---|---|
| INT4 | INT4 | FLOAT32 | null(opt) | null/INT32(opt) | FP32 | FP16 | (n,) | (m,) | ND_ND_int4_int4_fp32_fp16 |
| INT4 | INT4 | FLOAT32 | null(opt) | null/INT32(opt) | FP32 | BF16 | (n,) | (m,) | ND_ND_int4_int4_fp32_bf16 |
| INT4 | INT4 | BFLOAT16 | null(opt) | null/INT32(opt) | FP32 | BF16 | (n,) | (m,) | ND_ND_int4_int4_bf16_bf16 |

**FP8/HIF8 K-C** — 与T-C动态FP8/HIF8共享binary, dtype组合见下节T-C动态FP8/HIF8 dtype表

> INT8×INT8 K-C: bias=int32(opt); FP8/HIF8 K-C: bias=float32(opt); INT4×INT4 K-C: bias=int32(opt)
> K-C: pertoken_scale.shape=(m,), scale.shape=(n,); K-T: pertoken_scale.shape=(m,), scale.shape=(1,)(见T-T动态)

### T-C动态FP8/HIF8 — x1=PERTOKEN + x2=PERTENSOR (仅FP8/HIF8)

> pertoken.shape=(m,) + scale.shape=(1,), 仅x1∈{FP8,HIF8}
> isPertoken=true + isPerTensor=true
> 代码x1判定: isFp8Hif8Input ∧ pertokenLen==1 ∧ pertoken[-1]==mSize → PERTOKEN (P4)
> 代码x2判定: scaleShape[-1]==1 → PERTENSOR (P3)
> **注意**: 当pertoken.shape=(1,) + scale.shape=(1,)时, x1走P3(PERTENSOR)而非P4(PERTOKEN) → isDoubleScale(见T-T动态)

**FP8×FP8 T-C动态FP8/HIF8**

| x1 | x2 | scale | offset | bias | pertoken_scale | y | scale.shape | pertoken.shape | bin |
|---|---|---|---|---|---|---|---|---|---|
| FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT32 | null(opt) | null/FLOAT32(opt) | FP32 | FP16 | (1,) | (m,) | ND_ND_fp8e4m3_fp8e4m3_fp32_fp16 |
| FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT32 | null(opt) | null/FLOAT32(opt) | FP32 | BF16 | (1,) | (m,) | ND_ND_fp8e4m3_fp8e4m3_fp32_bf16 |
| FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT32 | null(opt) | null/FLOAT32(opt) | FP32 | FP32 | (1,) | (m,) | ND_ND_fp8e4m3_fp8e4m3_fp32_fp32 |
| FLOAT8_E4M3FN | FLOAT8_E5M2 | FLOAT32 | null(opt) | null/FLOAT32(opt) | FP32 | FP16 | (1,) | (m,) | ND_ND_fp8e4m3_fp8e5m2_fp32_fp16 |
| FLOAT8_E4M3FN | FLOAT8_E5M2 | FLOAT32 | null(opt) | null/FLOAT32(opt) | FP32 | BF16 | (1,) | (m,) | ND_ND_fp8e4m3_fp8e5m2_fp32_bf16 |
| FLOAT8_E4M3FN | FLOAT8_E5M2 | FLOAT32 | null(opt) | null/FLOAT32(opt) | FP32 | FP32 | (1,) | (m,) | ND_ND_fp8e4m3_fp8e5m2_fp32_fp32 |
| FLOAT8_E5M2 | FLOAT8_E4M3FN | FLOAT32 | null(opt) | null/FLOAT32(opt) | FP32 | FP16 | (1,) | (m,) | ND_ND_fp8e5m2_fp8e4m3_fp32_fp16 |
| FLOAT8_E5M2 | FLOAT8_E4M3FN | FLOAT32 | null(opt) | null/FLOAT32(opt) | FP32 | BF16 | (1,) | (m,) | ND_ND_fp8e5m2_fp8e4m3_fp32_bf16 |
| FLOAT8_E5M2 | FLOAT8_E4M3FN | FLOAT32 | null(opt) | null/FLOAT32(opt) | FP32 | FP32 | (1,) | (m,) | ND_ND_fp8e5m2_fp8e4m3_fp32_fp32 |
| FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT32 | null(opt) | null/FLOAT32(opt) | FP32 | FP16 | (1,) | (m,) | ND_ND_fp8e5m2_fp8e5m2_fp32_fp16 |
| FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT32 | null(opt) | null/FLOAT32(opt) | FP32 | BF16 | (1,) | (m,) | ND_ND_fp8e5m2_fp8e5m2_fp32_bf16 |
| FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT32 | null(opt) | null/FLOAT32(opt) | FP32 | FP32 | (1,) | (m,) | ND_ND_fp8e5m2_fp8e5m2_fp32_fp32 |

**HIFLOAT8×HIFLOAT8 T-C动态FP8/HIF8**

| x1 | x2 | scale | offset | bias | pertoken_scale | y | scale.shape | pertoken.shape | bin |
|---|---|---|---|---|---|---|---|---|---|
| HIFLOAT8 | HIFLOAT8 | FLOAT32 | null(opt) | null/FLOAT32(opt) | FP32 | FP16 | (1,) | (m,) | ND_ND_hif8_hif8_fp32_fp16 |
| HIFLOAT8 | HIFLOAT8 | FLOAT32 | null(opt) | null/FLOAT32(opt) | FP32 | BF16 | (1,) | (m,) | ND_ND_hif8_hif8_fp32_bf16 |
| HIFLOAT8 | HIFLOAT8 | FLOAT32 | null(opt) | null/FLOAT32(opt) | FP32 | FP32 | (1,) | (m,) | ND_ND_hif8_hif8_fp32_fp32 |

### T-T动态(isDoubleScale) — x1=PERTENSOR + x2=PERTENSOR (仅FP8/HIF8)

> pertoken.shape=(1,) + scale.shape=(1,), 仅x1∈{FP8,HIF8}
> isDoubleScale=true + isPerTensor=true
> 代码x1判定: isFp8Hif8Input ∧ pertokenLen==1 ∧ pertoken[-1]==1 → PERTENSOR (P3) ← **优先级高于P4(PERTOKEN)**
> 代码x2判定: scaleShape[-1]==1 → PERTENSOR (P3)
> **与T-C动态FP8/HIF8的区别**: pertoken.shape=(1,)而非(m,); 代码tiling路径不同(isDoubleScale vs isPertoken)
> 公式与T-C动态相同: out = matmul×scale×pertoken+bias (pertoken是per-tensor scale, 形状(1,)广播到(m,n))
> binary与T-C动态FP8/HIF8共享同一组, pertoken_scale在binary中为float32(opt)

> **binary无法区分T-T动态和T-C动态**: pertoken_scale在binary中为float32(opt), 传shape=(1,)为T-T动态(isDoubleScale), 传shape=(m,)为T-C动态(isPertoken)

FP8/HIF8的dtype组合与T-C动态FP8/HIF8完全相同(共享binary), 见上节dtype表

> Golden脚本需根据pertoken_scale.shape区分: shape=(1,) → T-T动态(isDoubleScale); shape=(m,) → T-C动态(isPertoken)

### T-C静态 — x1=DEFAULT(skip) + x2=PERTENSOR/PERCHANNEL

> pertoken=null(pertokenShape==nullptr) → x1QuantMode保持DEFAULT, 不设任何flag
> x2根据scale.shape判定: shape[-1]==1 → PERTENSOR(T-T静态); shape[-1]==n → PERCHANNEL(T-C静态)
> **公式相同**: out = (matmul+bias) × deq_scale, bias在反量化前加入
> **scale不区分UINT64/INT64/FP32/BF16**: 代码只看shape, dtype由binary匹配

**INT8×INT8 T-C静态**

| x1 | x2 | scale | offset | bias | pertoken_scale | y | scale.shape | x2Mode | 子路径 | bin |
|---|---|---|---|---|---|---|---|---|---|---|
| INT8 | INT8 | UINT64 | null(opt) | null/INT32(opt) | null(opt) | FP16 | (1,) | PERTENSOR(T-T) | 正常 | ND_ND_int8_int8_fp16 |
| INT8 | INT8 | UINT64 | null(opt) | null/INT32(opt) | null(opt) | BF16 | (1,) | PERTENSOR(T-T) | 正常 | ND_ND_int8_int8_bf16 |
| INT8 | INT8 | UINT64 | null(opt) | null/INT32(opt) | null(opt) | INT8 | (1,) | PERTENSOR | requant | ND_ND_int8_int8_int8 |
| INT8 | INT8 | UINT64 | **FP32** | null/INT32(opt) | null(opt) | INT8 | (1,) | PERTENSOR | requant+offset | ND_ND_int8_int8_int8(offset=FP32) |
| INT8 | INT8 | UINT64 | null(opt) | null/INT32(opt) | null(opt) | INT32 | (1,) | PERTENSOR | 纯整数(scale不参与) | ND_ND_int8_int8_int32 |

> INT8×INT8 bias=int32(opt); T-C静态中scale=UINT64仅支持scale.shape=(1,)即T-T静态(T-C静态需要scale.shape=(n,)但目前binary中没有INT8×INT8 UINT64 scale shape=(n,)的entry)
> y=INT8 → requant输出变体; y=INT32 → 纯整数输出变体(scale不参与计算)

**FP8/HIF8/INT4 T-C静态**

| x1 | x2 | scale | offset | bias | pertoken_scale | y | scale.shape | x2Mode | bin |
|---|---|---|---|---|---|---|---|---|---|
| FLOAT8_E4M3FN | FLOAT8_E4M3FN | UINT64 | null(opt) | null/FLOAT32(opt) | null(opt) | FP16 | (1,) | PERTENSOR | ND_ND_fp8e4m3_fp8e4m3_fp16 |
| FLOAT8_E4M3FN | FLOAT8_E4M3FN | UINT64 | null(opt) | null/FLOAT32(opt) | null(opt) | BF16 | (1,) | PERTENSOR | ND_ND_fp8e4m3_fp8e4m3_bf16 |
| FLOAT8_E4M3FN | FLOAT8_E4M3FN | UINT64 | null(opt) | null/FLOAT32(opt) | null(opt) | FP32 | (1,) | PERTENSOR | ND_ND_fp8e4m3_fp8e4m3_fp32 |
| FLOAT8_E4M3FN | FLOAT8_E5M2 | UINT64 | null(opt) | null/FLOAT32(opt) | null(opt) | FP16 | (1,) | PERTENSOR | ND_ND_fp8e4m3_fp8e5m2_fp16 |
| FLOAT8_E4M3FN | FLOAT8_E5M2 | UINT64 | null(opt) | null/FLOAT32(opt) | null(opt) | BF16 | (1,) | PERTENSOR | ND_ND_fp8e4m3_fp8e5m2_bf16 |
| FLOAT8_E4M3FN | FLOAT8_E5M2 | UINT64 | null(opt) | null/FLOAT32(opt) | null(opt) | FP32 | (1,) | PERTENSOR | ND_ND_fp8e4m3_fp8e5m2_fp32 |
| FLOAT8_E5M2 | FLOAT8_E4M3FN | UINT64 | null(opt) | null/FLOAT32(opt) | null(opt) | FP16 | (1,) | PERTENSOR | ND_ND_fp8e5m2_fp8e4m3_fp16 |
| FLOAT8_E5M2 | FLOAT8_E4M3FN | UINT64 | null(opt) | null/FLOAT32(opt) | null(opt) | BF16 | (1,) | PERTENSOR | ND_ND_fp8e5m2_fp8e4m3_bf16 |
| FLOAT8_E5M2 | FLOAT8_E4M3FN | UINT64 | null(opt) | null/FLOAT32(opt) | null(opt) | FP32 | (1,) | PERTENSOR | ND_ND_fp8e5m2_fp8e4m3_fp32 |
| FLOAT8_E5M2 | FLOAT8_E5M2 | UINT64 | null(opt) | null/FLOAT32(opt) | null(opt) | FP16 | (1,) | PERTENSOR | ND_ND_fp8e5m2_fp8e5m2_fp16 |
| FLOAT8_E5M2 | FLOAT8_E5M2 | UINT64 | null(opt) | null/FLOAT32(opt) | null(opt) | BF16 | (1,) | PERTENSOR | ND_ND_fp8e5m2_fp8e5m2_bf16 |
| FLOAT8_E5M2 | FLOAT8_E5M2 | UINT64 | null(opt) | null/FLOAT32(opt) | null(opt) | FP32 | (1,) | PERTENSOR | ND_ND_fp8e5m2_fp8e5m2_fp32 |
| HIFLOAT8 | HIFLOAT8 | UINT64 | null(opt) | null/FLOAT32(opt) | null(opt) | FP16 | (1,) | PERTENSOR | ND_ND_hif8_hif8_fp16 |
| HIFLOAT8 | HIFLOAT8 | UINT64 | null(opt) | null/FLOAT32(opt) | null(opt) | BF16 | (1,) | PERTENSOR | ND_ND_hif8_hif8_bf16 |
| HIFLOAT8 | HIFLOAT8 | UINT64 | null(opt) | null/FLOAT32(opt) | null(opt) | FP32 | (1,) | PERTENSOR | ND_ND_hif8_hif8_fp32 |
| INT4 | INT4 | UINT64 | null(opt) | null/INT32(opt) | null(opt) | FP16 | (1,) | PERTENSOR | ND_ND_int4_int4_uint64_fp16 |

> FP8/HIF8/INT4 T-C静态均为PERTENSOR(scale.shape=(1,)); binary中没有FP8/HIF8/INT4的scale.shape=(n,)即PERCHANNEL(T-C静态)entry
> requant+offset行: offset=FP32(V5:x2Offset→op:offset), 与requant行共用ND_ND_int8_int8_int8 binary

### T-C动态INT8/INT4 — x1=DEFAULT(skip) + x2=PERTENSOR/PERCHANNEL

> pertoken=null → x1QuantMode=DEFAULT(skip); x2由scale.shape判定
> 代码判定: pertokenShape==nullptr → skip(P0); scaleShape[-1]==1 → PERTENSOR(P3); scaleShape[-1]==n → PERCHANNEL(P4)
> **公式**: out = matmul × scale + bias, **bias在反量化后加入**(与T-C静态bias前加相反)
> y=INT32 → 纯整数输出变体(scale不参与)

| x1 | x2 | scale | offset | bias | pertoken_scale | y | scale.shape | x2Mode | bin |
|---|---|---|---|---|---|---|---|---|---|
| INT8 | INT8 | BFLOAT16 | null(opt) | null/INT32(opt) | null | BF16 | (n,) | PERCHANNEL | ND_ND_ND_int8_int8_bf16_bf16(pertoken=null) |
| INT8 | INT8 | FLOAT32 | null(opt) | null/INT32(opt) | null | FP16 | (n,) | PERCHANNEL ⚠ | ND_ND_ND_int8_int8_fp32_fp16(pertoken=null) |
| INT8 | INT8 | FLOAT32 | null(opt) | null/INT32(opt) | null | BF16 | (n,) | PERCHANNEL ⚠ | ND_ND_ND_int8_int8_fp32_bf16(pertoken=null) |
| INT8 | INT8 | FLOAT32 | null(opt) | null/INT32(opt) | null | INT32 | (n,) | PERCHANNEL | ND_ND_int8_int8_fp32_int32 |
| INT8 | INT8 | BFLOAT16 | null(opt) | null/INT32(opt) | null | INT32 | (n,) | PERCHANNEL | ND_ND_int8_int8_bf16_int32 |
| INT4 | INT4 | FLOAT32 | null(opt) | null/INT32(opt) | null | FP16 | (n,) | PERCHANNEL ⚠ | ND_ND_int4_int4_fp32_fp16(pertoken=null) |
| INT4 | INT4 | FLOAT32 | null(opt) | null/INT32(opt) | null | BF16 | (n,) | PERCHANNEL ⚠ | ND_ND_int4_int4_fp32_bf16(pertoken=null) |
| INT4 | INT4 | BFLOAT16 | null(opt) | null/INT32(opt) | null | BF16 | (n,) | PERCHANNEL ⚠ | ND_ND_int4_int4_bf16_bf16(pertoken=null) |

> ⚠: 原V5 API参数表缺失此行, 已从binary补入
> INT8×INT8 T-C动态的scale均为PERCHANNEL(scale.shape=(n,)); 暂无PERTENSOR(scale.shape=(1,))的INT8×INT8 T-C动态binary
> y=INT32行: 纯整数输出变体, scale不参与计算; 量化模式判定仍走PERCHANNEL, tiling按isPerChannel路径

---

## 纯整数(y=INT32)输出变体 — scale不参与计算

> 独立章节: 纯整数不是量化模式, 而是T-C静态/T-C动态的输出dtype变体
> 代码SetQuantMode()不看y, 量化模式判定流程不变, 仅kernel层scale不参与计算
> 仅INT8×INT8支持, FP8/HIF8/INT4没有y=INT32的binary

| x1 | x2 | scale | offset | bias | pertoken_scale | y | 所属量化场景 | scale.shape | bin |
|---|---|---|---|---|---|---|---|---|---|
| INT8 | INT8 | UINT64 | null(opt) | null/INT32(opt) | null(opt) | INT32 | T-T静态(PERTENSOR) | (1,) | ND_ND_int8_int8_int32 |
| INT8 | INT8 | FLOAT32 | null(opt) | null/INT32(opt) | null(opt) | INT32 | T-C动态(PERCHANNEL) | (n,) | ND_ND_int8_int8_fp32_int32 |
| INT8 | INT8 | BFLOAT16 | null(opt) | null/INT32(opt) | null(opt) | INT32 | T-C动态(PERCHANNEL) | (n,) | ND_ND_int8_int8_bf16_int32 |

> 三个binary的scale dtype不同(UINT64/FP32/BF16)但计算公式完全相同(scale不参与): out = matmul+bias
> 纯整数的tiling仍按原量化模式走(isPerTensor/isPerChannel), 但golden脚本不乘scale

---

## 关键互斥约束

1. **量化模式判定是双轴流程**: 先判x2(scale侧, P1-P4), 再判x1(pertoken侧, P0-P4), 不看y dtype
2. **纯整数(y=INT32)和requant(y=INT8)是输出dtype变体**: 不影响量化模式判定, 在判定完成后根据y dtype切换公式
3. **UINT64/INT64 scale仅出现在T-C静态(pertoken=null)**: 代码P3/P4不区分scale dtype, 只看shape; 但binary层面UINT64 scale是专用binary
4. **FLOAT8_E8M0 scale+pertoken_scale仅出现在mx(G-G)**: IsMicroScaling()判定优先级最高(P1)
5. **INT4+FP32 scale+FP16 offset仅出现在K-G(走V4)**: V3 tiling不处理K-G
6. **PerBlock(P2)仅对FP8/HIF8有效**: isFp8Hif8Input排除INT8, INT8×INT8永远不会走PERBLOCK
7. **isDoubleScale(PERTENSOR+PERTENSOR)**: pertoken.shape=(1,)的FP8/HIF8走P3而非P4, 代码优先级P3>P4 → isDoubleScale优先于isPertoken
8. **FP8/HIF8+UINT64 scale + pertoken=null = T-T静态**: 代码判定为PERTENSOR(P3), tiling走isPerTensor路径
9. **FP8/HIF8+FP32 scale + pertoken=null + scale.shape=(1,) = T-T动态FP8/HIF8**: 代码判定为PERTENSOR(P3), tiling走isPerTensor路径 — 但当前binary中没有这种entry
10. **B-B判定条件**: x1需pertokenLen>1 ∧ perTokenScaleDtype==FP32; x2需scaleShapeLen>1 ∧ (scaleShapeLen>2 ∨ scaleDim0!=1 ∨ groupSizeN>1); 不支持INT8/bias
11. **groupSize在V3 binary中为null(不参与binary匹配)**: 同一binary可覆盖K-C(groupSize=0)和B-B(groupSize=[128,128,128])
12. **V5→算子分叉: isA8W4/isA8W8Perblock/isA4W4PergroupNonSymmetric → V4; else → V3**

---

## 950 Binary完整dtype对照（按算子入参顺序）

> 以下列出950 binary JSON中所有118个entry的完整dtype, 供逐项核对
> 列: bin_filename | x1 | x2 | scale | offset | bias | pertoken_scale | y | 量化场景

### ND格式(无pertoken) — T-C静态/T-C动态INT8(pertoken=null)

| bin_filename | x1 | x2 | scale | offset | bias | pertoken_scale | y | 量化场景 |
|---|---|---|---|---|---|---|---|---|
| ND_ND_int4_int4_uint64_fp16 | int4 | int4 | uint64 | float32(opt) | int32(opt) | float32(opt) | float16 | T-T静态(PERTENSOR) |
| ND_ND_int4_int4_fp32_fp16 | int4 | int4 | float32 | float32(opt) | int32(opt) | float32(opt) | float16 | T-C动态INT4/K-C(pertoken=null/FP32) |
| ND_ND_int4_int4_fp32_bf16 | int4 | int4 | float32 | float32(opt) | int32(opt) | float32(opt) | bfloat16 | T-C动态INT4/K-C |
| ND_ND_int4_int4_bf16_bf16 | int4 | int4 | bfloat16 | float32(opt) | int32(opt) | float32(opt) | bfloat16 | T-C动态INT4/K-C |
| ND_ND_int8_int8_int32 | int8 | int8 | uint64 | float32(opt) | int32(opt) | float32(opt) | int32 | **纯整数**(T-T静态+y=INT32) |
| ND_ND_int8_int8_fp16 | int8 | int8 | uint64 | float32(opt) | int32(opt) | float32(opt) | float16 | T-T静态(PERTENSOR) |
| ND_ND_int8_int8_int8 | int8 | int8 | uint64 | float32(opt) | int32(opt) | float32(opt) | int8 | **requant**(T-T静态+y=INT8) |
| ND_ND_int8_int8_bf16 | int8 | int8 | uint64 | float32(opt) | int32(opt) | float32(opt) | bfloat16 | T-T静态(PERTENSOR) |
| ND_ND_int8_int8_bf16_int32 | int8 | int8 | bfloat16 | float32(opt) | int32(opt) | float32(opt) | int32 | **纯整数**(T-C动态+y=INT32) |
| ND_ND_int8_int8_fp32_int32 | int8 | int8 | float32 | float32(opt) | int32(opt) | float32(opt) | int32 | **纯整数**(T-C动态+y=INT32) |
| ND_ND_hif8_hif8_fp16 | hif8 | hif8 | uint64 | float32(opt) | float32(opt) | float32(opt) | float16 | T-T静态(PERTENSOR) |
| ND_ND_hif8_hif8_bf16 | hif8 | hif8 | uint64 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | T-T静态 |
| ND_ND_hif8_hif8_fp32 | hif8 | hif8 | uint64 | float32(opt) | float32(opt) | float32(opt) | float32 | T-T静态 |
| ND_ND_fp8e4m3_fp8e4m3_fp16 | fp8e4m3 | fp8e4m3 | uint64 | float32(opt) | float32(opt) | float32(opt) | float16 | T-T静态 |
| ND_ND_fp8e4m3_fp8e4m3_bf16 | fp8e4m3 | fp8e4m3 | uint64 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | T-T静态 |
| ND_ND_fp8e4m3_fp8e4m3_fp32 | fp8e4m3 | fp8e4m3 | uint64 | float32(opt) | float32(opt) | float32(opt) | float32 | T-T静态 |
| ND_ND_fp8e4m3_fp8e5m2_fp16 | fp8e4m3 | fp8e5m2 | uint64 | float32(opt) | float32(opt) | float32(opt) | float16 | T-T静态 |
| ND_ND_fp8e4m3_fp8e5m2_bf16 | fp8e4m3 | fp8e5m2 | uint64 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | T-T静态 |
| ND_ND_fp8e4m3_fp8e5m2_fp32 | fp8e4m3 | fp8e5m2 | uint64 | float32(opt) | float32(opt) | float32(opt) | float32 | T-T静态 |
| ND_ND_fp8e5m2_fp8e4m3_fp16 | fp8e5m2 | fp8e4m3 | uint64 | float32(opt) | float32(opt) | float32(opt) | float16 | T-T静态 |
| ND_ND_fp8e5m2_fp8e4m3_bf16 | fp8e5m2 | fp8e4m3 | uint64 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | T-T静态 |
| ND_ND_fp8e5m2_fp8e4m3_fp32 | fp8e5m2 | fp8e4m3 | uint64 | float32(opt) | float32(opt) | float32(opt) | float32 | T-T静态 |
| ND_ND_fp8e5m2_fp8e5m2_fp16 | fp8e5m2 | fp8e5m2 | uint64 | float32(opt) | float32(opt) | float32(opt) | float16 | T-T静态 |
| ND_ND_fp8e5m2_fp8e5m2_bf16 | fp8e5m2 | fp8e5m2 | uint64 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | T-T静态 |
| ND_ND_fp8e5m2_fp8e5m2_fp32 | fp8e5m2 | fp8e5m2 | uint64 | float32(opt) | float32(opt) | float32(opt) | float32 | T-T静态 |

### ND格式(有pertoken) — T-C动态FP8/HIF8/K-C/T-T动态

| bin_filename | x1 | x2 | scale | offset | bias | pertoken_scale | y | 量化场景 |
|---|---|---|---|---|---|---|---|---|
| ND_ND_ND_int8_int8_fp32_fp16 | int8 | int8 | float32 | float32(opt) | int32(opt) | float32(opt) | float16 | K-C(PERTOKEN+PERCHANNEL) |
| ND_ND_ND_int8_int8_fp32_bf16 | int8 | int8 | float32 | float32(opt) | int32(opt) | float32(opt) | bfloat16 | K-C |
| ND_ND_ND_int8_int8_bf16_bf16 | int8 | int8 | bfloat16 | float32(opt) | int32(opt) | float32(opt) | bfloat16 | K-C |
| ND_ND_hif8_hif8_fp32_fp16 | hif8 | hif8 | float32 | float32(opt) | float32(opt) | float32(opt) | float16 | K-C/T-C动态/T-T动态(pertoken.shape决定) |
| ND_ND_hif8_hif8_fp32_bf16 | hif8 | hif8 | float32 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | K-C/T-C动态/T-T动态 |
| ND_ND_hif8_hif8_fp32_fp32 | hif8 | hif8 | float32 | float32(opt) | float32(opt) | float32(opt) | float32 | K-C/T-C动态/T-T动态 |
| ND_ND_fp8e4m3_fp8e4m3_fp32_fp16 | fp8e4m3 | fp8e4m3 | float32 | float32(opt) | float32(opt) | float32(opt) | float16 | K-C/T-C动态/T-T动态 |
| ND_ND_fp8e4m3_fp8e4m3_fp32_bf16 | fp8e4m3 | fp8e4m3 | float32 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | K-C/T-C动态/T-T动态 |
| ND_ND_fp8e4m3_fp8e4m3_fp32_fp32 | fp8e4m3 | fp8e4m3 | float32 | float32(opt) | float32(opt) | float32(opt) | float32 | K-C/T-C动态/T-T动态 |
| ND_ND_fp8e4m3_fp8e5m2_fp32_fp16 | fp8e4m3 | fp8e5m2 | float32 | float32(opt) | float32(opt) | float32(opt) | float16 | K-C/T-C动态/T-T动态 |
| ND_ND_fp8e4m3_fp8e5m2_fp32_bf16 | fp8e4m3 | fp8e5m2 | float32 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | K-C/T-C动态/T-T动态 |
| ND_ND_fp8e4m3_fp8e5m2_fp32_fp32 | fp8e4m3 | fp8e5m2 | float32 | float32(opt) | float32(opt) | float32(opt) | float32 | K-C/T-C动态/T-T动态 |
| ND_ND_fp8e5m2_fp8e4m3_fp32_fp16 | fp8e5m2 | fp8e4m3 | float32 | float32(opt) | float32(opt) | float32(opt) | float16 | K-C/T-C动态/T-T动态 |
| ND_ND_fp8e5m2_fp8e4m3_fp32_bf16 | fp8e5m2 | fp8e4m3 | float32 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | K-C/T-C动态/T-T动态 |
| ND_ND_fp8e5m2_fp8e4m3_fp32_fp32 | fp8e5m2 | fp8e4m3 | float32 | float32(opt) | float32(opt) | float32(opt) | float32 | K-C/T-C动态/T-T动态 |
| ND_ND_fp8e5m2_fp8e5m2_fp32_fp16 | fp8e5m2 | fp8e5m2 | float32 | float32(opt) | float32(opt) | float32(opt) | float16 | K-C/T-C动态/T-T动态 |
| ND_ND_fp8e5m2_fp8e5m2_fp32_bf16 | fp8e5m2 | fp8e5m2 | float32 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | K-C/T-C动态/T-T动态 |
| ND_ND_fp8e5m2_fp8e5m2_fp32_fp32 | fp8e5m2 | fp8e5m2 | float32 | float32(opt) | float32(opt) | float32(opt) | float32 | K-C/T-C动态/T-T动态 |

> FP8/HIF8 binary无法区分K-C/T-C动态/T-T动态: 由运行时pertoken_scale.shape和scale.shape决定
> pertoken.shape=(m,) + scale.shape=(n,) → K-C; pertoken.shape=(m,) + scale.shape=(1,) → T-C动态; pertoken.shape=(1,) + scale.shape=(1,) → T-T动态

### mx(G-G) — scale=pertoken_scale=float8_e8m0

| bin_filename | x1 | x2 | scale | offset | bias | pertoken_scale | y |
|---|---|---|---|---|---|---|---|
| ND_ND_mxfp4e2m1_mxfp4e2m1_float8_e8m0_fp32 | float4_e2m1 | float4_e2m1 | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float32 |
| ND_ND_mxfp4e2m1_mxfp4e2m1_float8_e8m0_bf16 | float4_e2m1 | float4_e2m1 | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | bfloat16 |
| ND_ND_mxfp4e2m1_mxfp4e2m1_float8_e8m0_fp16 | float4_e2m1 | float4_e2m1 | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float16 |
| ND_ND_mxfp8e5m2_mxfp8e5m2_float8_e8m0_fp32 | float8_e5m2 | float8_e5m2 | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float32 |
| ND_ND_mxfp8e5m2_mxfp8e4m3_float8_e8m0_fp32 | float8_e5m2 | float8_e4m3fn | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float32 |
| ND_ND_mxfp8e4m3_mxfp8e4m3_float8_e8m0_fp32 | float8_e4m3fn | float8_e4m3fn | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float32 |
| ND_ND_mxfp8e4m3_mxfp8e5m2_float8_e8m0_fp32 | float8_e4m3fn | float8_e5m2 | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float32 |
| ND_ND_mxfp8e5m2_mxfp8e5m2_float8_e8m0_bf16 | float8_e5m2 | float8_e5m2 | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | bfloat16 |
| ND_ND_mxfp8e5m2_mxfp8e4m3_float8_e8m0_bf16 | float8_e5m2 | float8_e4m3fn | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | bfloat16 |
| ND_ND_mxfp8e4m3_mxfp8e4m3_float8_e8m0_bf16 | float8_e4m3fn | float8_e4m3fn | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | bfloat16 |
| ND_ND_mxfp8e4m3_mxfp8e5m2_float8_e8m0_bf16 | float8_e4m3fn | float8_e5m2 | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | bfloat16 |
| ND_ND_mxfp8e5m2_mxfp8e5m2_float8_e8m0_fp16 | float8_e5m2 | float8_e5m2 | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float16 |
| ND_ND_mxfp8e5m2_mxfp8e4m3_float8_e8m0_fp16 | float8_e5m2 | float8_e4m3fn | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float16 |
| ND_ND_mxfp8e4m3_mxfp8e4m3_float8_e8m0_fp16 | float8_e4m3fn | float8_e4m3fn | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float16 |
| ND_ND_mxfp8e4m3_mxfp8e5m2_float8_e8m0_fp16 | float8_e4m3fn | float8_e5m2 | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float16 |

### NZ格式(无pertoken) — 纯整数/T-C静态/T-C动态(pertoken=null)

| bin_filename | x1 | x2 | scale | offset | bias | pertoken_scale | y | 量化场景 |
|---|---|---|---|---|---|---|---|---|
| ND_NZ_int8_int8_int32 | int8 | int8(NZ) | uint64 | float32(opt) | int32(opt) | float32(opt) | int32 | **纯整数**(T-T静态+y=INT32) |
| ND_NZ_int8_int8_fp16 | int8 | int8(NZ) | uint64 | float32(opt) | int32(opt) | float32(opt) | float16 | T-T静态(PERTENSOR) |
| ND_NZ_int8_int8_int8 | int8 | int8(NZ) | uint64 | float32(opt) | int32(opt) | float32(opt) | int8 | **requant**(T-T静态+y=INT8) |
| ND_NZ_int8_int8_bf16 | int8 | int8(NZ) | uint64 | float32(opt) | int32(opt) | float32(opt) | bfloat16 | T-T静态 |
| ND_NZ_int8_int8_bf16_int32 | int8 | int8(NZ) | bfloat16 | float32(opt) | int32(opt) | float32(opt) | int32 | **纯整数**(T-C动态+y=INT32) |
| ND_NZ_int8_int8_fp32_int32 | int8 | int8(NZ) | float32 | float32(opt) | int32(opt) | float32(opt) | int32 | **纯整数**(T-C动态+y=INT32) |
| ND_NZ_hif8_hif8_fp16 | hif8 | hif8(NZ) | uint64 | float32(opt) | float32(opt) | float32(opt) | float16 | T-T静态 |
| ND_NZ_hif8_hif8_bf16 | hif8 | hif8(NZ) | uint64 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | T-T静态 |
| ND_NZ_hif8_hif8_fp32 | hif8 | hif8(NZ) | uint64 | float32(opt) | float32(opt) | float32(opt) | float32 | T-T静态 |
| ND_NZ_fp8e4m3_fp8e4m3_fp16 | fp8e4m3 | fp8e4m3(NZ) | uint64 | float32(opt) | float32(opt) | float32(opt) | float16 | T-T静态 |
| ND_NZ_fp8e4m3_fp8e4m3_bf16 | fp8e4m3 | fp8e4m3(NZ) | uint64 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | T-T静态 |
| ND_NZ_fp8e4m3_fp8e4m3_fp32 | fp8e4m3 | fp8e4m3(NZ) | uint64 | float32(opt) | float32(opt) | float32(opt) | float32 | T-T静态 |
| ND_NZ_fp8e4m3_fp8e5m2_fp16 | fp8e4m3 | fp8e5m2(NZ) | uint64 | float32(opt) | float32(opt) | float32(opt) | float16 | T-T静态 |
| ND_NZ_fp8e4m3_fp8e5m2_bf16 | fp8e4m3 | fp8e5m2(NZ) | uint64 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | T-T静态 |
| ND_NZ_fp8e4m3_fp8e5m2_fp32 | fp8e4m3 | fp8e5m2(NZ) | uint64 | float32(opt) | float32(opt) | float32(opt) | float32 | T-T静态 |
| ND_NZ_fp8e5m2_fp8e4m3_fp16 | fp8e5m2 | fp8e4m3(NZ) | uint64 | float32(opt) | float32(opt) | float32(opt) | float16 | T-T静态 |
| ND_NZ_fp8e5m2_fp8e4m3_bf16 | fp8e5m2 | fp8e4m3(NZ) | uint64 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | T-T静态 |
| ND_NZ_fp8e5m2_fp8e4m3_fp32 | fp8e5m2 | fp8e4m3(NZ) | uint64 | float32(opt) | float32(opt) | float32(opt) | float32 | T-T静态 |
| ND_NZ_fp8e5m2_fp8e5m2_fp16 | fp8e5m2 | fp8e5m2(NZ) | uint64 | float32(opt) | float32(opt) | float32(opt) | float16 | T-T静态 |
| ND_NZ_fp8e5m2_fp8e5m2_bf16 | fp8e5m2 | fp8e5m2(NZ) | uint64 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | T-T静态 |
| ND_NZ_fp8e5m2_fp8e5m2_fp32 | fp8e5m2 | fp8e5m2(NZ) | uint64 | float32(opt) | float32(opt) | float32(opt) | float32 | T-T静态 |

### NZ格式(有pertoken) — K-C/T-C动态FP8/HIF8/T-T动态

| bin_filename | x1 | x2 | scale | offset | bias | pertoken_scale | y | 量化场景 |
|---|---|---|---|---|---|---|---|---|
| ND_NZ_ND_int8_int8_fp32_fp16 | int8 | int8(NZ) | float32 | float32(opt) | int32(opt) | float32(opt) | float16 | K-C |
| ND_NZ_ND_int8_int8_fp32_bf16 | int8 | int8(NZ) | float32 | float32(opt) | int32(opt) | float32(opt) | bfloat16 | K-C |
| ND_NZ_ND_int8_int8_bf16_bf16 | int8 | int8(NZ) | bfloat16 | float32(opt) | int32(opt) | float32(opt) | bfloat16 | K-C |
| ND_NZ_hif8_hif8_fp32_fp16 | hif8 | hif8(NZ) | float32 | float32(opt) | float32(opt) | float32(opt) | float16 | K-C/T-C动态/T-T动态 |
| ND_NZ_hif8_hif8_fp32_bf16 | hif8 | hif8(NZ) | float32 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | K-C/T-C动态/T-T动态 |
| ND_NZ_hif8_hif8_fp32_fp32 | hif8 | hif8(NZ) | float32 | float32(opt) | float32(opt) | float32(opt) | float32 | K-C/T-C动态/T-T动态 |
| ND_NZ_fp8e4m3_fp8e4m3_fp32_fp16 | fp8e4m3 | fp8e4m3(NZ) | float32 | float32(opt) | float32(opt) | float32(opt) | float16 | K-C/T-C动态/T-T动态 |
| ND_NZ_fp8e4m3_fp8e4m3_fp32_bf16 | fp8e4m3 | fp8e4m3(NZ) | float32 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | K-C/T-C动态/T-T动态 |
| ND_NZ_fp8e4m3_fp8e4m3_fp32_fp32 | fp8e4m3 | fp8e4m3(NZ) | float32 | float32(opt) | float32(opt) | float32(opt) | float32 | K-C/T-C动态/T-T动态 |
| ND_NZ_fp8e4m3_fp8e5m2_fp32_fp16 | fp8e4m3 | fp8e5m2(NZ) | float32 | float32(opt) | float32(opt) | float32(opt) | float16 | K-C/T-C动态/T-T动态 |
| ND_NZ_fp8e4m3_fp8e5m2_fp32_bf16 | fp8e4m3 | fp8e5m2(NZ) | float32 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | K-C/T-C动态/T-T动态 |
| ND_NZ_fp8e4m3_fp8e5m2_fp32_fp32 | fp8e4m3 | fp8e5m2(NZ) | float32 | float32(opt) | float32(opt) | float32(opt) | float32 | K-C/T-C动态/T-T动态 |
| ND_NZ_fp8e5m2_fp8e4m3_fp32_fp16 | fp8e5m2 | fp8e4m3(NZ) | float32 | float32(opt) | float32(opt) | float32(opt) | float16 | K-C/T-C动态/T-T动态 |
| ND_NZ_fp8e5m2_fp8e4m3_fp32_bf16 | fp8e5m2 | fp8e4m3(NZ) | float32 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | K-C/T-C动态/T-T动态 |
| ND_NZ_fp8e5m2_fp8e4m3_fp32_fp32 | fp8e5m2 | fp8e4m3(NZ) | float32 | float32(opt) | float32(opt) | float32(opt) | float32 | K-C/T-C动态/T-T动态 |
| ND_NZ_fp8e5m2_fp8e5m2_fp32_fp16 | fp8e5m2 | fp8e5m2(NZ) | float32 | float32(opt) | float32(opt) | float32(opt) | float16 | K-C/T-C动态/T-T动态 |
| ND_NZ_fp8e5m2_fp8e5m2_fp32_bf16 | fp8e5m2 | fp8e5m2(NZ) | float32 | float32(opt) | float32(opt) | float32(opt) | bfloat16 | K-C/T-C动态/T-T动态 |
| ND_NZ_fp8e5m2_fp8e5m2_fp32_fp32 | fp8e5m2 | fp8e5m2(NZ) | float32 | float32(opt) | float32(opt) | float32(opt) | float32 | K-C/T-C动态/T-T动态 |

### mx(G-G) NZ格式 — 950专用

| bin_filename | x1 | x2 | scale | offset | bias | pertoken_scale | y |
|---|---|---|---|---|---|---|---|
| ND_NZ_mxfp4e2m1_mxfp4e2m1_float8_e8m0_fp32 | float4_e2m1 | float4_e2m1(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float32 |
| ND_NZ_mxfp4e2m1_mxfp4e2m1_float8_e8m0_bf16 | float4_e2m1 | float4_e2m1(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | bfloat16 |
| ND_NZ_mxfp4e2m1_mxfp4e2m1_float8_e8m0_fp16 | float4_e2m1 | float4_e2m1(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float16 |
| ND_NZ_mxfp8e5m2_mxfp8e5m2_float8_e8m0_fp32 | float8_e5m2 | float8_e5m2(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float32 |
| ND_NZ_mxfp8e5m2_mxfp8e4m3_float8_e8m0_fp32 | float8_e5m2 | float8_e4m3fn(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float32 |
| ND_NZ_mxfp8e4m3_mxfp8e4m3_float8_e8m0_fp32 | float8_e4m3fn | float8_e4m3fn(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float32 |
| ND_NZ_mxfp8e4m3_mxfp8e5m2_float8_e8m0_fp32 | float8_e4m3fn | float8_e5m2(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float32 |
| ND_NZ_mxfp8e5m2_mxfp8e5m2_float8_e8m0_bf16 | float8_e5m2 | float8_e5m2(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | bfloat16 |
| ND_NZ_mxfp8e5m2_mxfp8e4m3_float8_e8m0_bf16 | float8_e5m2 | float8_e4m3fn(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | bfloat16 |
| ND_NZ_mxfp8e4m3_mxfp8e4m3_float8_e8m0_bf16 | float8_e4m3fn | float8_e4m3fn(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | bfloat16 |
| ND_NZ_mxfp8e4m3_mxfp8e5m2_float8_e8m0_bf16 | float8_e4m3fn | float8_e5m2(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | bfloat16 |
| ND_NZ_mxfp8e5m2_mxfp8e5m2_float8_e8m0_fp16 | float8_e5m2 | float8_e5m2(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float16 |
| ND_NZ_mxfp8e5m2_mxfp8e4m3_float8_e8m0_fp16 | float8_e5m2 | float8_e4m3fn(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float16 |
| ND_NZ_mxfp8e4m3_mxfp8e4m3_float8_e8m0_fp16 | float8_e4m3fn | float8_e4m3fn(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float16 |
| ND_NZ_mxfp8e4m3_mxfp8e5m2_float8_e8m0_fp16 | float8_e4m3fn | float8_e5m2(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float16 |

### mx(G-G) NZ格式(有pertoken ND) — 950专用

| bin_filename | x1 | x2 | scale | offset | bias | pertoken_scale | y |
|---|---|---|---|---|---|---|---|
| ND_NZ_ND_mxfp8e4m3_mxfp8e4m3_float8_e8m0_fp32 | float8_e4m3fn | float8_e4m3fn(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float32 |
| ND_NZ_ND_mxfp8e4m3_mxfp8e4m3_float8_e8m0_bf16 | float8_e4m3fn | float8_e4m3fn(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | bfloat16 |
| ND_NZ_ND_mxfp8e4m3_mxfp8e4m3_float8_e8m0_fp16 | float8_e4m3fn | float8_e4m3fn(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float16 |
| ND_NZ_ND_mxfp4e2m1_mxfp4e2m1_float8_e8m0_fp32 | float4_e2m1 | float4_e2m1(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float32 |
| ND_NZ_ND_mxfp4e2m1_mxfp4e2m1_float8_e8m0_bf16 | float4_e2m1 | float4_e2m1(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | bfloat16 |
| ND_NZ_ND_mxfp4e2m1_mxfp4e2m1_float8_e8m0_fp16 | float4_e2m1 | float4_e2m1(NZ) | float8_e8m0 | float32(opt) | float32(opt) | float8_e8m0(opt) | float16 |
