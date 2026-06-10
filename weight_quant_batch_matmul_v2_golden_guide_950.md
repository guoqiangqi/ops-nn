# WeightQuantBatchMatmulV2 Golden计算方法 — Ascend 950专用版

> 本文档仅列出 **Ascend 950 (DAV_3510)** 平台支持的输入组合，
> 基于 `ascend950/weight_quant_batch_matmul_v2_binary.json` 的 **18** 个二进制配置项，
> 按量化类型分类给出计算流程和公式。

---

## Ascend 950平台特性

| 特性 | 说明 |
|---|---|
| 内部代号 | DAV_3510 |
| MSD | 950 **不支持** MSD (Multi-Stage Decomposition), 仅910B/910_93支持 |
| x transpose | 950 **不支持** x transpose |
| innerPrecise | 950 **不支持**, 参数不生效 |
| quantScale/quantOffset | 保留参数, 传nullptr |
| INT4 NZ存储 | 实际为 NZ_C0_2 格式 |

---

## 各dtype升精度方法汇总

> **核心原则:** dtype来源优先级 **en_dtypes > ml_dtypes > numpy原生**。
> 所有低精度dtype统一走 **两步流程**:
> 1. **存储解码(unpack):** sub-byte类型(fp4/int4)从packed uint8解码到原生dtype
> 2. **升精度(astype):** 原生dtype → 计算精度dtype

### dtype来源优先级

| dtype | 首选来源 |
|---|---|
| float4_e2m1 | **en_dtypes** |
| float8_e8m0 | **en_dtypes** |
| float8_e4m3fn | **ml_dtypes** |
| hifloat8 | **en_dtypes** |
| int4 | **ml_dtypes** |
| bfloat16 | **ml_dtypes** |
| int8 | **numpy** |
| float16 | **numpy** |

### 升精度方法汇总

| 原始dtype | 升精度目标 | 存储解码(unpack) | 升精度(astype) | 说明 |
|---|---|---|---|---|
| **float4_e2m1** (fp4) | float32 | `unpack_4bits(packed, en_dtypes.float4_e2m1)` | `.astype(np.float32)` | 2 fp4 packed进1 uint8 |
| **float8_e4m3fn** (fp8) | float32 | 不需要(itemsize=1) | `.astype(np.float32)` | 每值1字节 |
| **hifloat8** (hif8) | float32 | 不需要(itemsize=1) | `.astype(np.float32)` | en_dtypes原生dtype |
| **float8_e8m0** (MX scale) | float32 | 不需要(itemsize=1) | `.astype(np.float32)` | 纯指数, astype自动解码 |
| **int4** | int32 | `unpack_4bits(packed, ml_dtypes.int4)` | `.astype(np.int32)` | 2 int4 packed进1 uint8 |
| **int8** | int32 | 不需要(itemsize=1) | `.astype(np.int32)` | 符号位自动扩展 |
| **bfloat16** | float32 | 不需要(itemsize=2) | `.astype(np.float32)` | ml_dtypes原生dtype |
| **float16** | float32 | 不需要(itemsize=2) | `.astype(np.float32)` | numpy原生dtype |

---

## 模式判定优先级

```
判定优先级（从高到低）：
1. is_mx       ── antiquantScale==float8_e8m0
2. is_pergroup ── antiquantScale.shape[0]>1 (group_size∈[32,k-1], 32的倍数)
3. is_perchannel── antiquantScale.shape==(1,n) or (n,)
4. is_pertensor── antiquantScale.shape==(1,) or (1,1)
```

### 公共函数

```python
# unpack_4bits: sub-byte类型存储解码
def unpack_4bits(src: np.ndarray, dst_dtype):
    shift = np.array([0, 4], dtype=np.uint8)
    return np.bitwise_and(src.reshape([-1, 1]) >> shift, 0b00001111).view(dst_dtype).reshape([-1])

# 升精度函数 (详见上方升精度方法汇总)
def upcast_fp4(packed):    return unpack_4bits(packed, en_dtypes.float4_e2m1).astype(np.float32)
def upcast_int4(packed):   return unpack_4bits(packed, ml_dtypes.int4).astype(np.int32)
def upcast_int8(arr):      return arr.astype(np.int32)
def upcast_fp8_e4m3(arr):  return arr.astype(np.float32)  # dtype=ml_dtypes.float8_e4m3fn
def upcast_hif8(arr):      return arr.astype(np.float32)  # dtype=en_dtypes.hifloat8
def upcast_mx_scale(arr):  return arr.astype(np.float32)  # dtype=en_dtypes.float8_e8m0
def upcast_bf16(arr):      return arr.astype(np.float32)  # dtype=ml_dtypes.bfloat16
def upcast_fp16(arr):      return arr.astype(np.float32)
```

---

## A16W8量化 (int8 weight)

共 **4** 个950 binary配置, **3** 种Golden子模式。

### 核心公式

```
ANTIQUANT(weight) = (weight_int8 + antiquantOffset) * antiquantScale
out = x @ ANTIQUANT(weight) + bias → cast(out_dtype)
```

### Pertensor

**判定条件:** antiquantScale shape=(1,1)

**详细步骤:**
```
Step 1: 升精度 — x: upcast_fp16/bf16(arr); weight: upcast_int8(arr)
Step 2: 反量化: weight_fp32 = (weight_int32 + offset_fp32) * scale_fp32
                   或 weight_fp32 = weight_int32 * scale_fp32 (offset=None)
Step 3: matmul(x_fp32, weight_fp32) → out_fp32
Step 4: +bias_fp32 (如有)
Step 5: out.astype(out_dtype)
```

**流程图:**
```
x(fp16/bf16) ──[upcast_fp16/bf16: astype→fp32]──→ x_fp32 ──┐
                                                               ├──[matmul]──→ out_fp32 ──[+bias?]──→ ──[cast]──→ out_dtype
weight(int8) ──[upcast_int8: astype→int32]──→ weight_int32 ──[+(offset)?]──→ [× scale]──→ weight_fp32 ──┘

antiquantScale(fp16/bf16) ──[upcast_fp16/bf16: astype→fp32]──→ scale_fp32
antiquantOffset(fp16/bf16)? ──[upcast_fp16/bf16: astype→fp32]──→ offset_fp32
```

### Perchannel

**判定条件:** antiquantScale shape=(1,n) or (n,)

同 Pertensor 公式, scale按列广播: `weight[:,i] = (weight[:,i] + offset[:,i]) * scale[i]`

### Pergroup

**判定条件:** antiquantScale shape=(ceil(k/group_size), n), group_size∈[32,k-1]

**详细步骤:**
```
Step 1: 升精度 — x: upcast_fp16/bf16(arr); weight: upcast_int8(arr)
Step 2: 反量化(逐group):
  for g_idx in range(num_groups):
    weight[g_s:g_e,:] = (weight[g_s:g_e,:] + offset[g_idx,:]) * scale[g_idx,:]
Step 3: matmul(x_fp32, weight_fp32) → out_fp32
Step 4: +bias_fp32 (如有)
Step 5: out.astype(out_dtype)
```

**流程图:**
```
x(fp16/bf16) ──[upcast_fp16/bf16: astype→fp32]──→ x_fp32 ──┐
                                                               ├──[matmul]──→ out_fp32 ──[+bias?]──→ ──[cast]──→ out_dtype
weight(int8) ──[upcast_int8: astype→int32]──→ weight_int32 ──[逐group反量化]──→ weight_fp32 ──┘

逐group反量化: weight[g_s:g_e,:] = (weight_int32[g_s:g_e,:] + offset[g_idx,:]?) * scale[g_idx,:]
```

**950支持配置（4项）：**

| # | x | weight | weight_fmt | antiquantScale | antiquantOffset | bias | y |
|---|---|--------|------------|----------------|-----------------|------|---|
| 1 | float16 | int8 | ND | float16 | float16 | float16 | float16 |
| 2 | float16 | int8 | FRACTAL_NZ | float16 | float16 | float16 | float16 |
| 3 | bfloat16 | int8 | ND | bfloat16 | bfloat16 | bfloat16 | bfloat16 |
| 4 | bfloat16 | int8 | FRACTAL_NZ | bfloat16 | bfloat16 | float32 | bfloat16 |

---

## A16W4量化 (int4 weight)

共 **4** 个950 binary配置, **3** 种Golden子模式。

### 核心公式

```
ANTIQUANT(weight) = (weight_int4 + antiquantOffset) * antiquantScale
out = x @ ANTIQUANT(weight) + bias → cast(out_dtype)
```

同 A16W8 的 Pertensor/Perchannel/Pergroup 子模式, 仅 weight dtype=int4。

**详细步骤:**
```
Step 1: 升精度 — x: upcast_fp16/bf16(arr); weight: upcast_int4(packed) = unpack→int32
Step 2-5: 同 A16W8 各子模式
```

**流程图:**
```
x(fp16/bf16) ──[upcast_fp16/bf16: astype→fp32]──→ x_fp32 ──┐
                                                               ├──[matmul]──→ out_fp32 ──[+bias?]──→ ──[cast]──→ out_dtype
weight(int4_packed) ──[upcast_int4: unpack→astype→int32]──→ weight_int32 ──[逐group反量化]──→ weight_fp32 ──┘
```

**950支持配置（4项）：**

| # | x | weight | weight_fmt | antiquantScale | antiquantOffset | bias | y |
|---|---|--------|------------|----------------|-----------------|------|---|
| 1 | float16 | int4 | FRACTAL_NZ | float16 | float16 | float16 | float16 |
| 2 | float16 | int4 | ND | float16 | float16 | float16 | float16 |
| 3 | bfloat16 | int4 | FRACTAL_NZ | bfloat16 | bfloat16 | bfloat16 | bfloat16 |
| 4 | bfloat16 | int4 | ND | bfloat16 | bfloat16 | bfloat16 | bfloat16 |

---

## A16Fp8量化 (float8_e4m3fn weight)

共 **2** 个950 binary配置, **2** 种Golden子模式。

### 核心公式

```
ANTIQUANT(weight) = weight_fp8 * antiquantScale   (无offset!)
out = x @ ANTIQUANT(weight) + bias → cast(out_dtype)
```

**注意:** float8_e4m3fn 和 hifloat8 weight **不支持 antiquantOffset**, offset必须为None。

**详细步骤:**
```
Step 1: 升精度 — x: upcast_fp16/bf16(arr); weight: upcast_fp8_e4m3(arr)
Step 2: 反量化: weight_fp32 = weight_fp32 * scale_fp32 (按子模式广播)
Step 3: matmul(x_fp32, weight_fp32) → out_fp32
Step 4: +bias_fp32 (如有)
Step 5: out.astype(out_dtype)
```

**流程图:**
```
x(fp16/bf16) ──[upcast_fp16/bf16: astype→fp32]──→ x_fp32 ──┐
                                                               ├──[matmul]──→ out_fp32 ──[+bias?]──→ ──[cast]──→ out_dtype
weight(fp8_e4m3fn) ──[upcast_fp8_e4m3: astype→fp32]──→ weight_fp32 ──[× scale]──┘

antiquantScale(fp16/bf16) ──[upcast_fp16/bf16: astype→fp32]──→ scale_fp32
antiquantOffset = None (fp8 weight不支持offset)
```

**950支持配置（2项）：**

| # | x | weight | weight_fmt | antiquantScale | antiquantOffset | bias | y |
|---|---|--------|------------|----------------|-----------------|------|---|
| 1 | float16 | float8_e4m3fn | ND | float16 | float16 | float16 | float16 |
| 2 | bfloat16 | float8_e4m3fn | ND | bfloat16 | bfloat16 | bfloat16 | bfloat16 |

---

## A16Hif8量化 (hifloat8 weight)

共 **2** 个950 binary配置, 子模式同A16Fp8。

**详细步骤:**
```
Step 1: 升精度 — x: upcast_fp16/bf16(arr); weight: upcast_hif8(arr)
Step 2-5: 同 A16Fp8 (offset=None)
```

**流程图:**
```
x(fp16/bf16) ──[upcast_fp16/bf16: astype→fp32]──→ x_fp32 ──┐
                                                               ├──[matmul]──→ out_fp32 ──[+bias?]──→ ──[cast]──→ out_dtype
weight(hif8) ──[upcast_hif8: astype→fp32]──→ weight_fp32 ──[× scale]──┘
```

**950支持配置（2项）：**

| # | x | weight | weight_fmt | antiquantScale | antiquantOffset | bias | y |
|---|---|--------|------------|----------------|-----------------|------|---|
| 1 | float16 | hifloat8 | ND | float16 | float16 | float16 | float16 |
| 2 | bfloat16 | hifloat8 | ND | bfloat16 | bfloat16 | bfloat16 | bfloat16 |

---

## A16MxFp4量化 (float4_e2m1 weight + float8_e8m0 scale)

共 **4** 个950 binary配置, **1** 种Golden子模式(MX)。

### MX微缩放

**判定条件:** antiquantScale==float8_e8m0

**核心公式:**
```
out = x_fp32 @ (weight_fp32 × scale_fp32_broadcast) + bias_fp32 → cast(out_dtype)
```

**详细步骤:**
```
Step 1: 升精度
  x: upcast_fp16/bf16(arr) = arr.astype(np.float32)
  weight(fp4_packed): upcast_fp4(packed) = unpack_4bits(packed, en_dtypes.float4_e2m1).astype(np.float32)
  scale(fp8_e8m0): upcast_mx_scale(scale) = scale.astype(np.float32)
Step 2: Scale broadcast(每值对应32个weight元素)
  scale_br = repeat(scale_mx, 32, axis=-2)
Step 3: 反量化: weight' = weight_fp32 × scale_br
Step 4: matmul(x_fp32, weight') → out_fp32
Step 5: +bias_fp32 (如有)
Step 6: out.astype(out_dtype)
```

**关键:** MX的scale已预乘到weight上, matmul后不再乘scale; fp4需先unpack_4bits再astype

**流程图:**
```
x(fp16/bf16) ──[upcast_fp16/bf16: astype→fp32]──→ x_fp32 ──┐
                                                               ├──[matmul]──→ out_fp32 ──[+bias?]──→ ──[cast]──→ out_dtype
weight(fp4_packed) ──[upcast_fp4: unpack→astype→fp32]──→ weight_fp32 ──[× scale_br]──┘

antiquantScale(fp8_e8m0) ──[upcast_mx_scale: astype→fp32]──→ scale_fp32 ──[broadcast×32]──→ scale_br
```

**950支持配置（4项）：**

| # | x | weight | weight_fmt | antiquantScale | antiquantOffset | bias | y |
|---|---|--------|------------|----------------|-----------------|------|---|
| 1 | float16 | float4_e2m1 | ND | **float8_e8m0** | float16 | float16 | float16 |
| 2 | bfloat16 | float4_e2m1 | ND | **float8_e8m0** | bfloat16 | bfloat16 | bfloat16 |
| 3 | float16 | float4_e2m1 | FRACTAL_NZ | **float8_e8m0** | float16 | float16 | float16 |
| 4 | bfloat16 | float4_e2m1 | FRACTAL_NZ | **float8_e8m0** | bfloat16 | bfloat16 | bfloat16 |

---

## A16Fp4 PerGroup (float4_e2m1 weight + fp16/bf16 scale, NZ only)

共 **2** 个950 binary配置, PerGroup子模式。

**判定条件:** antiquantScale==float16/bf16, weight_fmt=FRACTAL_NZ

同 A16W4 PerGroup 公式, weight dtype=float4_e2m1。

**详细步骤:**
```
Step 1: 升精度
  x: upcast_fp16/bf16(arr)
  weight(fp4_packed): upcast_fp4(packed) = unpack_4bits(packed, en_dtypes.float4_e2m1).astype(np.float32)
Step 2: 反量化(逐group): weight[g_s:g_e,:] = weight_fp32[g_s:g_e,:] * scale[g_idx,:]
Step 3: matmul → out_fp32
Step 4: +bias_fp32?
Step 5: out.astype(out_dtype)
```

**流程图:**
```
x(fp16/bf16) ──[upcast_fp16/bf16: astype→fp32]──→ x_fp32 ──┐
                                                               ├──[matmul]──→ out_fp32 ──[+bias?]──→ ──[cast]──→ out_dtype
weight(fp4_packed) ──[upcast_fp4: unpack→astype→fp32]──→ weight_fp32 ──[× scale_br]──┘

antiquantScale(fp16/bf16) ──[upcast_fp16/bf16: astype→fp32]──→ scale_fp32 ──[broadcast per group]──→ scale_br
```

**950支持配置（2项）：**

| # | x | weight | weight_fmt | antiquantScale | antiquantOffset | bias | y |
|---|---|--------|------------|----------------|-----------------|------|---|
| 1 | float16 | float4_e2m1 | FRACTAL_NZ | float16 | float16 | float16 | float16 |
| 2 | bfloat16 | float4_e2m1 | FRACTAL_NZ | bfloat16 | bfloat16 | bfloat16 | bfloat16 |

---

## Bias处理位置汇总（950专用）

| bias_dtype | 加入位置 | 说明 |
|---|---|---|
| float16 | matmul结果后加 | (out+bias_fp32).astype(out) |
| bfloat16 | matmul结果后加 | (out+bias_fp32).astype(out) |
| float32 | matmul结果后加 | (out+bias_fp32).astype(out) |

---

## Format约束（950专用）

| weight格式 | 支持的weight dtype | 说明 |
|---|---|---|
| ND | int8, int4, float8_e4m3fn, hifloat8, float4_e2m1(MX) | 通用格式 |
| FRACTAL_NZ | int8, int4, float4_e2m1(MX和非MX) | float8_e4m3fn/hif8不支持NZ; int4 NZ实际为NZ_C0_2 |

> **NZ+MX约束:** NZ + float4_e2m1 MX → antiquantScale=float8_e8m0; NZ + int8/float4_e2m1非MX → antiquantScale=fp16/bf16