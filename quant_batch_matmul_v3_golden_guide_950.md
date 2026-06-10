# quant_batch_matmul_v3 Golden计算方法 — Ascend 950专用版

> 本文档仅列出 **Ascend 950 (DAV_3510)** 平台支持的输入组合，
> 基于 `ascend950/quant_batch_matmul_v3_binary.json` 的 **118** 个二进制配置项，
> 按量化类型 × Golden子模式分类给出计算流程和公式。
> 
> **重要说明：** bias和pertoken为可选输入，同一个binary配置项可支持多种Golden子模式，
> 具体取决于运行时是否提供pertoken/bias以及它们的shape。表中标注"pt:可选"表示
> pertoken既可以不提供(shape=None)也可以提供为指定dtype。

---

## Ascend 950平台特性

| 特性 | 说明 |
|---|---|
| 内部代号 | DAV_3510 |
| Checker | `CheckDtypeL0c2outOrL0c2ub()` — L0c2out + L0c2ub 双路径 |
| Format约束 | 仅x2和scale支持FRACTAL_NZ，其余仅ND |
| NZ对x2 dtype限制 | int4和float8_e5m2不支持NZ |
| NZ+scale约束 | NZ+hif8→scale=uint64/int64; NZ+fp8/fp4→scale/pertoken=float8_e8m0 |
| dtype_attr值 | 0→float32, 1→float16, 2→int8, 3→int32, 27→bfloat16 |

---

## 各dtype升精度方法汇总

> **核心原则:** dtype来源优先级 **en_dtypes > ml_dtypes > numpy原生**。
> 所有低精度dtype统一走 **两步流程**:
> 1. **存储解码(unpack):** sub-byte类型(fp4/int4)从packed uint8解码到原生dtype; 其他类型已是原生dtype,无需unpack
> 2. **升精度(astype):** 原生dtype → 计算精度dtype, 与fp8完全一致
>
> fp4/int4不再以"已是fp32表示"的方式跳过升精度步骤,
> 而是先unpack到原生dtype, 再astype升精度, 流程与fp8/fp16完全统一。

### dtype来源优先级

| dtype | en_dtypes | ml_dtypes | numpy | **首选来源** |
|---|---|---|---|---|
| float4_e2m1 | **float4_e2m1** | — | — | **en_dtypes** |
| float4_e1m2 | **float4_e1m2** | — | — | **en_dtypes** |
| float8_e8m0 | **float8_e8m0** | — | — | **en_dtypes** |
| hifloat8 | **hifloat8** | — | — | **en_dtypes** |
| float8_e4m3fn | — | float8_e4m3fn | — | **ml_dtypes** |
| float8_e5m2 | — | float8_e5m2 | — | **ml_dtypes** |
| int4 | — | **int4** | — | **ml_dtypes** |
| bfloat16 | — | bfloat16 | — | **ml_dtypes** |
| int8 | — | — | int8 | **numpy** |
| float16 | — | — | float16 | **numpy** |

### 升精度方法汇总

| 原始dtype | 升精度目标 | 升精度类型 | 存储解码(unpack) | 升精度(astype) | 说明 |
|---|---|---|---|---|---|
| **float4_e2m1** (fp4) | float32 | 浮点升精度 | `unpack_4bits(packed, en_dtypes.float4_e2m1)` | `.astype(np.float32)` | 2 fp4 packed进1 uint8; unpack→原生dtype→astype |
| **float8_e4m3fn** (fp8) | float32 | 浮点升精度 | 不需要(itemsize=1) | `.astype(np.float32)` | 每值1字节, 直接astype |
| **float8_e5m2** (fp8) | float32 | 浮点升精度 | 不需要(itemsize=1) | `.astype(np.float32)` | 每值1字节, 直接astype |
| **hifloat8** (hif8) | float32 | 浮点升精度 | 不需要(itemsize=1) | `.astype(np.float32)` | en_dtypes原生dtype, 直接astype |
| **float8_e8m0** (MX scale) | float32 | 浮点升精度 | 不需要(itemsize=1) | `.astype(np.float32)` | en_dtypes原生dtype; 纯指数e8m0, astype自动解码为2^(exp-127) |
| **int4** | int32 | 整数升精度 | `unpack_4bits(packed, ml_dtypes.int4)` | `.astype(np.int32)` | 2 int4 packed进1 uint8; unpack→原生dtype→astype |
| **int8** | int32 | 整数升精度 | 不需要(itemsize=1) | `.astype(np.int32)` | 符号位自动扩展 |
| **bfloat16** | float32 | 浮点升精度 | 不需要(itemsize=2) | `.astype(np.float32)` | ml_dtypes原生dtype |
| **float16** | float32 | 浮点升精度 | 不需要(itemsize=2) | `.astype(np.float32)` | numpy原生dtype |

### 各dtype升精度代码示例

```python
import numpy as np
import en_dtypes
import ml_dtypes

# ── 通用: sub-byte类型存储解码(unpack) ──
def unpack_4bits(src: np.ndarray, dst_dtype):
    """uint8 packed(2值/字节) → 原生dtype数组(1值/字节)"""
    shift = np.array([0, 4], dtype=np.uint8)
    return np.bitwise_and(src.reshape([-1, 1]) >> shift, 0b00001111).view(dst_dtype).reshape([-1])

# ── FP4 (float4_e2m1) 升精度: unpack → astype ──
def upcast_fp4(packed_uint8):
    """packed uint8 → unpack到en_dtypes.float4_e2m1 → astype→fp32"""
    fp4_arr = unpack_4bits(packed_uint8, en_dtypes.float4_e2m1)
    return fp4_arr.astype(np.float32)  # 与fp8.astype(fp32)完全一致

# ── FP8 升精度: 直接astype ──
def upcast_fp8_e4m3(fp8_arr):
    """float8_e4m3fn → fp32"""
    return fp8_arr.astype(np.float32)  # dtype = ml_dtypes.float8_e4m3fn

def upcast_fp8_e5m2(fp8_arr):
    """float8_e5m2 → fp32"""
    return fp8_arr.astype(np.float32)  # dtype = ml_dtypes.float8_e5m2

# ── HiFloat8 升精度: 直接astype ──
def upcast_hif8(hif8_arr):
    """hifloat8 → fp32"""
    return hif8_arr.astype(np.float32)  # dtype = en_dtypes.hifloat8

# ── FP8_e8m0 (MX scale) 升精度: 直接astype ──
def upcast_mx_scale(scale_arr):
    """float8_e8m0 → fp32"""
    return scale_arr.astype(np.float32)  # dtype = en_dtypes.float8_e8m0

# ── INT4 升精度: unpack → astype ──
def upcast_int4(packed_uint8):
    """packed uint8 → unpack到ml_dtypes.int4 → astype→int32"""
    int4_arr = unpack_4bits(packed_uint8, ml_dtypes.int4)
    return int4_arr.astype(np.int32)  # 与int8.astype(int32)完全一致

# ── INT8 升精度: 直接astype ──
def upcast_int8(int8_arr):
    """int8 → int32"""
    return int8_arr.astype(np.int32)  # 符号自动扩展

# ── BF16 升精度: 直接astype ──
def upcast_bf16(bf16_arr):
    """bfloat16 → float32"""
    return bf16_arr.astype(np.float32)  # dtype = ml_dtypes.bfloat16

# ── FP16 升精度: 直接astype ──
def upcast_fp16(fp16_arr):
    """float16 → float32"""
    return fp16_arr.astype(np.float32)
```

### 升精度流程对比图

```
sub-byte浮点升精度路径 (fp4):
  packed uint8 ──[unpack_4bits]──→ en_dtypes.float4_e2m1 ──[astype]──→ fp32 ──[matmul/scale]──→ fp32 ──[cast]──→ out_dtype

sub-byte整数升精度路径 (int4):
  packed uint8 ──[unpack_4bits]──→ ml_dtypes.int4 ──[astype]──→ int32 ──[matmul]──→ int32 ──[×deq_scale]──→ fp32 ──[cast]──→ out_dtype

标准浮点升精度路径 (fp8/hif8/bf16/fp16):
  原生dtype ──[astype]──→ fp32 ──[matmul/scale]──→ fp32 ──[cast]──→ out_dtype

标准整数升精度路径 (int8):
  np.int8 ──[astype]──→ int32 ──[matmul]──→ int32 ──[×deq_scale]──→ fp32 ──[cast]──→ out_dtype

MX scale升精度路径 (float8_e8m0):
  en_dtypes.float8_e8m0 ──[astype]──→ fp32 ──[broadcast×输入]──→ 预乘到输入上 ──[matmul]──→ fp32 ──[cast]──→ out_dtype
```

---

## 模式判定优先级

```
判定优先级（从高到低）：
1. is_mxFP      ── pertoken≠None ∧ scale==float8_e8m0 ∧ pertoken==float8_e8m0
2. out==int8    ── ReQuant: 反量化→再量化→clip[-128,127]
3. out==int32   ── 纯整数输出, 不做反量化
4. is_950_compat── out==bf16 ∧ x1==int8/int4 ∧ scale≠uint64 ∧ pertoken==None
5. is_perblock  ── fp8/hif8 ∧ scale==fp32 ∧ len(scale)>1 ∧ len(pertoken)>1
6. is_two_scale── pertoken≠None ∧ scale[0]==1 ∧ pertoken[0]==1
7. is_pertoken  ── pertoken≠None ∧ not mxFP ∧ not two_scale
8. Standard     ── PerTensor/PerChannel: out = matmul × deq_scale
```

### 公共函数

```python
# scale_generate: 高19位掩码(&0xFFFFE000), 模拟fixpipe精度截断
def scale_generate(fp32_array):
    u32 = np.frombuffer(fp32_array, np.uint32)
    u32 &= 0xFFFFE000
    return np.frombuffer(u32, np.float32)

# f32_2_s9: round到整数后clip到9bit有符号范围[-256,255]
def f32_2_s9(array):
    return np.clip(np.round(array), -256, 255)

# uint64 scale打包格式 (inputs.py中解包):
#   Bits[0:31] = fp32 deq_scale (高19位掩码)
#   Bits[37+:9bit] = s9 offset
#   Bit[46] = 1 (有offset标志)
# Golden从npy加载已解包的fp32 deq_scale和offset
```

---

## mxFP4量化

共 **9** 个950 binary配置, **1** 种Golden子模式。

### A. MX微缩放(mxFP)

**判定条件:** scale=float8_e8m0, pertoken=float8_e8m0 (必须提供)

**核心公式:**
```
out = (x1_fp32 × pertoken_broadcast) @ (x2_fp32 × deq_scale_broadcast) [+ bias_fp32]
     → cast(out_dtype)
```

**详细步骤:**
```
Step 1: 升精度
  x1,x2(fp4): upcast_fp4(packed) = unpack_4bits(packed, en_dtypes.float4_e2m1).astype(np.float32)
  scale/pertoken(fp8_e8m0): upcast_mx_scale(scale) = scale.astype(np.float32)
Step 2: mxFP专属transpose(swapaxes) + pertoken/deq_scale reshape
Step 3: Trim — ceil_div(K,32)%2!=0时去掉最后一行/列
Step 4: Scale broadcast(每值对应32个输入元素)
  pertoken_br = repeat(pertoken_mx, 32, axis=-1)
  deq_scale_br = repeat(deq_scale_mx, 32, axis=-2)
Step 5: 输入0-padding(匹配broadcast后的scale长度)
Step 6: x1' = x1_fp32 × pertoken_br;  x2' = x2_fp32 × deq_scale_br
Step 7: out = matmul(x1', x2') ← 不做deq_scale后乘!
Step 8: bias — 有: (out+bias_fp32).astype(out); 无: out.astype(out)
```
**关键:** mxFP的scale已在Step6预乘到输入上, matmul后不再乘scale

**流程图:**
```
x1(fp8) ──[upcast_fp8_e4m3/e5m2: astype]──→ x1_fp32 ──[× pertoken_br]──┐
                                                                          ├──→ x1'
x2(fp8) ──[upcast_fp8_e4m3/e5m2: astype]──→ x2_fp32 ──[× deq_scale_br]──┘    │
                                                                                │
pertoken(fp8_e8m0) ──[upcast_mx_scale: astype]──→ fp32 ──[reshape+broadcast×32]──→ pertoken_br
deq_scale(fp8_e8m0) ──[upcast_mx_scale: astype]──→ fp32 ──[reshape+broadcast×32]──→ deq_scale_br

                    x1' ──[matmul]──×── x2' ──→ out_fp32 ──[+bias_fp32?]──→ ──[cast]──→ out_dtype
                              ↑ 注意: matmul后不再乘scale!
```

**950支持配置（27项）：**

| # | x1 | x2 | scale | x1_fmt | x2_fmt | scale_fmt | bias可选 | pertoken | out | dattr |
|---|----|----|-------|--------|--------|-----------|----------|----------|-----|-------|
| 1 | float8_e4m3fn | float8_e4m3fn | float8_e8m0 | ND | FRACTAL_NZ | FRACTAL_NZ | float32 | 必须(float8_e8m0) | bfloat16 | 27 |
| 2 | float8_e4m3fn | float8_e4m3fn | float8_e8m0 | ND | FRACTAL_NZ | FRACTAL_NZ | float32 | 必须(float8_e8m0) | float16 | 1 |
| 3 | float8_e4m3fn | float8_e4m3fn | float8_e8m0 | ND | FRACTAL_NZ | FRACTAL_NZ | float32 | 必须(float8_e8m0) | float32 | 0 |
| 4 | float8_e4m3fn | float8_e4m3fn | float8_e8m0 | ND | FRACTAL_NZ | ND | float32 | 必须(float8_e8m0) | bfloat16 | 27 |
| 5 | float8_e4m3fn | float8_e4m3fn | float8_e8m0 | ND | FRACTAL_NZ | ND | float32 | 必须(float8_e8m0) | float16 | 1 |
| 6 | float8_e4m3fn | float8_e4m3fn | float8_e8m0 | ND | FRACTAL_NZ | ND | float32 | 必须(float8_e8m0) | float32 | 0 |
| 7 | float8_e4m3fn | float8_e4m3fn | float8_e8m0 | ND | ND | ND | float32 | 必须(float8_e8m0) | bfloat16 | 27 |
| 8 | float8_e4m3fn | float8_e4m3fn | float8_e8m0 | ND | ND | ND | float32 | 必须(float8_e8m0) | float16 | 1 |
| 9 | float8_e4m3fn | float8_e4m3fn | float8_e8m0 | ND | ND | ND | float32 | 必须(float8_e8m0) | float32 | 0 |
| 10 | float8_e4m3fn | float8_e5m2 | float8_e8m0 | ND | FRACTAL_NZ | FRACTAL_NZ | float32 | 必须(float8_e8m0) | bfloat16 | 27 |
| 11 | float8_e4m3fn | float8_e5m2 | float8_e8m0 | ND | FRACTAL_NZ | FRACTAL_NZ | float32 | 必须(float8_e8m0) | float16 | 1 |
| 12 | float8_e4m3fn | float8_e5m2 | float8_e8m0 | ND | FRACTAL_NZ | FRACTAL_NZ | float32 | 必须(float8_e8m0) | float32 | 0 |
| 13 | float8_e4m3fn | float8_e5m2 | float8_e8m0 | ND | ND | ND | float32 | 必须(float8_e8m0) | bfloat16 | 27 |
| 14 | float8_e4m3fn | float8_e5m2 | float8_e8m0 | ND | ND | ND | float32 | 必须(float8_e8m0) | float16 | 1 |
| 15 | float8_e4m3fn | float8_e5m2 | float8_e8m0 | ND | ND | ND | float32 | 必须(float8_e8m0) | float32 | 0 |
| 16 | float8_e5m2 | float8_e4m3fn | float8_e8m0 | ND | FRACTAL_NZ | FRACTAL_NZ | float32 | 必须(float8_e8m0) | bfloat16 | 27 |
| 17 | float8_e5m2 | float8_e4m3fn | float8_e8m0 | ND | FRACTAL_NZ | FRACTAL_NZ | float32 | 必须(float8_e8m0) | float16 | 1 |
| 18 | float8_e5m2 | float8_e4m3fn | float8_e8m0 | ND | FRACTAL_NZ | FRACTAL_NZ | float32 | 必须(float8_e8m0) | float32 | 0 |
| 19 | float8_e5m2 | float8_e4m3fn | float8_e8m0 | ND | ND | ND | float32 | 必须(float8_e8m0) | bfloat16 | 27 |
| 20 | float8_e5m2 | float8_e4m3fn | float8_e8m0 | ND | ND | ND | float32 | 必须(float8_e8m0) | float16 | 1 |
| 21 | float8_e5m2 | float8_e4m3fn | float8_e8m0 | ND | ND | ND | float32 | 必须(float8_e8m0) | float32 | 0 |
| 22 | float8_e5m2 | float8_e5m2 | float8_e8m0 | ND | FRACTAL_NZ | FRACTAL_NZ | float32 | 必须(float8_e8m0) | bfloat16 | 27 |
| 23 | float8_e5m2 | float8_e5m2 | float8_e8m0 | ND | FRACTAL_NZ | FRACTAL_NZ | float32 | 必须(float8_e8m0) | float16 | 1 |
| 24 | float8_e5m2 | float8_e5m2 | float8_e8m0 | ND | FRACTAL_NZ | FRACTAL_NZ | float32 | 必须(float8_e8m0) | float32 | 0 |
| 25 | float8_e5m2 | float8_e5m2 | float8_e8m0 | ND | ND | ND | float32 | 必须(float8_e8m0) | bfloat16 | 27 |
| 26 | float8_e5m2 | float8_e5m2 | float8_e8m0 | ND | ND | ND | float32 | 必须(float8_e8m0) | float16 | 1 |
| 27 | float8_e5m2 | float8_e5m2 | float8_e8m0 | ND | ND | ND | float32 | 必须(float8_e8m0) | float32 | 0 |

---

## FP8量化

共 **48** 个950 binary配置, **2** 种Golden子模式。

### B/C/D. PerBlock/TwoScale/PerToken

**判定条件:** scale=float32, pertoken=float32 (可选提供)

**子模式由scale/pertoken的shape决定:**

- **PerBlock** (len(scale)>1 ∧ len(pertoken)>1):
  ```
  out = Σ_{k_idx} (x1[:,k_s:k_e] @ x2[k_s:k_e,:]) × (pertoken[:,k_idx] × deq_scale[k_idx,:])
  ```
  沿K轴分block, 每block独立matmul后乘该block的scale

- **TwoScale** (scale.shape[0]==1 ∧ pertoken.shape[0]==1):
  ```
  out = matmul × scale_generate(pertoken × deq_scale)
  ```
  高19位掩码(&0xFFFFE000)模拟fixpipe精度截断

- **PerToken** (pertoken多行, 非two_scale):
  ```
  out = matmul × deq_scale × pertoken_unsqueeze[M,1]
  ```
  pertoken广播到每行, **不做**高19位掩码

- **pertoken=None时** → 走Standard PerTensor/PerChannel路径:
  ```
  out = matmul × deq_scale [+ bias]
  ```

**通用步骤:**
```
Step 1: 升精度 — x1,x2: upcast_fp8_e4m3/e5m2(arr); 处理transpose
Step 2: matmul(x1, x2)
Step 3: bias_int32前加 (bias==int32时: out += bias)
Step 4: bias_fp32前加 (仅非910B/950/bias_vec的fp8/hif8场景)
Step 5: 反量化(按子模式公式)
Step 6: bias后加+输出:
  910B/950+bias∈{bf16,fp32}: (out+bias_fp32).astype(out)
  bias_vec+bias∈{bf16,fp16,fp32}: (out+bias_fp32).astype(out)
无bias: out.astype(out)
```
**关键:** uint64 scale无独立pertoken输入(pertoken=None); deq_scale从npy加载已解包数据

**流程图:**
```
x1(fp8) ──[upcast_fp8_e4m3/e5m2: astype]──→ x1_fp32 ──┐
                                                          ├──[matmul]──→ out_fp32 ──[× deq_scale]──→ ──[+bias_fp32?]──→ ──[cast]──→ out_dtype
x2(fp8) ──[upcast_fp8_e4m3/e5m2: astype]──→ x2_fp32 ──┘

scale(uint64) ──[npy加载: 已解包为fp32 deq_scale]──→ deq_scale(fp32)
```

**950支持配置（24项）：**

| # | x1 | x2 | scale | x1_fmt | x2_fmt | scale_fmt | bias可选 | pertoken | out | dattr |
|---|----|----|-------|--------|--------|-----------|----------|----------|-----|-------|
| 1 | float8_e4m3fn | float8_e4m3fn | uint64 | ND | FRACTAL_NZ | ND | float32 | None | bfloat16 | 27 |
| 2 | float8_e4m3fn | float8_e4m3fn | uint64 | ND | FRACTAL_NZ | ND | float32 | None | float16 | 1 |
| 3 | float8_e4m3fn | float8_e4m3fn | uint64 | ND | FRACTAL_NZ | ND | float32 | None | float32 | 0 |
| 4 | float8_e4m3fn | float8_e4m3fn | uint64 | ND | ND | ND | float32 | None | bfloat16 | 27 |
| 5 | float8_e4m3fn | float8_e4m3fn | uint64 | ND | ND | ND | float32 | None | float16 | 1 |
| 6 | float8_e4m3fn | float8_e4m3fn | uint64 | ND | ND | ND | float32 | None | float32 | 0 |
| 7 | float8_e4m3fn | float8_e5m2 | uint64 | ND | FRACTAL_NZ | ND | float32 | None | bfloat16 | 27 |
| 8 | float8_e4m3fn | float8_e5m2 | uint64 | ND | FRACTAL_NZ | ND | float32 | None | float16 | 1 |
| 9 | float8_e4m3fn | float8_e5m2 | uint64 | ND | FRACTAL_NZ | ND | float32 | None | float32 | 0 |
| 10 | float8_e4m3fn | float8_e5m2 | uint64 | ND | ND | ND | float32 | None | bfloat16 | 27 |
| 11 | float8_e4m3fn | float8_e5m2 | uint64 | ND | ND | ND | float32 | None | float16 | 1 |
| 12 | float8_e4m3fn | float8_e5m2 | uint64 | ND | ND | ND | float32 | None | float32 | 0 |
| 13 | float8_e5m2 | float8_e4m3fn | uint64 | ND | FRACTAL_NZ | ND | float32 | None | bfloat16 | 27 |
| 14 | float8_e5m2 | float8_e4m3fn | uint64 | ND | FRACTAL_NZ | ND | float32 | None | float16 | 1 |
| 15 | float8_e5m2 | float8_e4m3fn | uint64 | ND | FRACTAL_NZ | ND | float32 | None | float32 | 0 |
| 16 | float8_e5m2 | float8_e4m3fn | uint64 | ND | ND | ND | float32 | None | bfloat16 | 27 |
| 17 | float8_e5m2 | float8_e4m3fn | uint64 | ND | ND | ND | float32 | None | float16 | 1 |
| 18 | float8_e5m2 | float8_e4m3fn | uint64 | ND | ND | ND | float32 | None | float32 | 0 |
| 19 | float8_e5m2 | float8_e5m2 | uint64 | ND | FRACTAL_NZ | ND | float32 | None | bfloat16 | 27 |
| 20 | float8_e5m2 | float8_e5m2 | uint64 | ND | FRACTAL_NZ | ND | float32 | None | float16 | 1 |
| 21 | float8_e5m2 | float8_e5m2 | uint64 | ND | FRACTAL_NZ | ND | float32 | None | float32 | 0 |
| 22 | float8_e5m2 | float8_e5m2 | uint64 | ND | ND | ND | float32 | None | bfloat16 | 27 |
| 23 | float8_e5m2 | float8_e5m2 | uint64 | ND | ND | ND | float32 | None | float16 | 1 |
| 24 | float8_e5m2 | float8_e5m2 | uint64 | ND | ND | ND | float32 | None | float32 | 0 |

---

## HiFloat8量化

共 **12** 个950 binary配置, **2** 种Golden子模式。

### B/C/D. PerBlock/TwoScale/PerToken

**判定条件:** scale=float32, pertoken=float32 (可选提供)

**子模式由scale/pertoken的shape决定:**

- **PerBlock** (len(scale)>1 ∧ len(pertoken)>1):
  ```
  out = Σ_{k_idx} (x1[:,k_s:k_e] @ x2[k_s:k_e,:]) × (pertoken[:,k_idx] × deq_scale[k_idx,:])
  ```
  沿K轴分block, 每block独立matmul后乘该block的scale

- **TwoScale** (scale.shape[0]==1 ∧ pertoken.shape[0]==1):
  ```
  out = matmul × scale_generate(pertoken × deq_scale)
  ```
  高19位掩码(&0xFFFFE000)模拟fixpipe精度截断

- **PerToken** (pertoken多行, 非two_scale):
  ```
  out = matmul × deq_scale × pertoken_unsqueeze[M,1]
  ```
  pertoken广播到每行, **不做**高19位掩码

- **pertoken=None时** → 走Standard PerTensor/PerChannel路径:
  ```
  out = matmul × deq_scale [+ bias]
  ```

**通用步骤:**
```
Step 1: 升精度 — x1,x2: upcast_hif8(arr); 处理transpose
Step 2: matmul(x1, x2)
Step 3: bias_int32前加 (bias==int32时: out += bias)
Step 4: bias_fp32前加 (仅非910B/950/bias_vec的fp8/hif8场景)
Step 5: 反量化(按子模式公式)
Step 6: bias后加+输出:
  910B/950+bias∈{bf16,fp32}: (out+bias_fp32).astype(out)
  bias_vec+bias∈{bf16,fp16,fp32}: (out+bias_fp32).astype(out)
  无bias: out.astype(out)
```

**流程图:**
```
x1(hif8) ──[upcast_hif8: astype]──→ x1_fp32 ──┐
                                                 ├──[matmul]──→ out_fp32 ──[反量化]──→ result ──[+bias_fp32?]──→ ──[cast]──→ out_dtype
x2(hif8) ──[upcast_hif8: astype]──→ x2_fp32 ──┘

反量化(按子模式):
  PerBlock:  Σ (x1_block @ x2_block) × (pertoken_block × deq_scale_block)
  TwoScale:  out × scale_generate(pertoken × deq_scale)          ← 高19位掩码
  PerToken:  out × deq_scale × pertoken_unsqueeze[M,1]           ← 无掩码
  PerTensor: out × deq_scale                                      ← pertoken=None
```

**950支持配置（6项）：**

| # | x1 | x2 | scale | x1_fmt | x2_fmt | scale_fmt | bias可选 | pertoken | out | dattr |
|---|----|----|-------|--------|--------|-----------|----------|----------|-----|-------|
| 1 | hifloat8 | hifloat8 | float32 | ND | FRACTAL_NZ | ND | float32 | 可选(float32) | bfloat16 | 27 |
| 2 | hifloat8 | hifloat8 | float32 | ND | FRACTAL_NZ | ND | float32 | 可选(float32) | float16 | 1 |
| 3 | hifloat8 | hifloat8 | float32 | ND | FRACTAL_NZ | ND | float32 | 可选(float32) | float32 | 0 |
| 4 | hifloat8 | hifloat8 | float32 | ND | ND | ND | float32 | 可选(float32) | bfloat16 | 27 |
| 5 | hifloat8 | hifloat8 | float32 | ND | ND | ND | float32 | 可选(float32) | float16 | 1 |
| 6 | hifloat8 | hifloat8 | float32 | ND | ND | ND | float32 | 可选(float32) | float32 | 0 |

---
### I. PerTensor/PerChannel(uint64 scale)

**判定条件:** scale=uint64/int64, pertoken=None, out∈{bf16,fp16,fp32}

**核心公式:**
```
out = (matmul [+ bias_int32]) × deq_scale [+ bias_fp32后加] → cast(out_dtype)
```

**详细步骤:**
```
Step 1: 升精度 — x1,x2: upcast_hif8(arr); 处理transpose
Step 2: matmul(x1, x2)
Step 3: deq_scale从npy加载(已从uint64解包为fp32)
Step 4: bias_int32前加 (bias==int32: out += bias)
Step 5: 反量化: out = out × deq_scale
Step 6: bias后加+输出:
  950+bias∈{bf16,fp32}: (out+bias_fp32).astype(out)
  bias_vec+bias∈{bf16,fp16,fp32}: (out+bias_fp32).astype(out)
  无bias: out.astype(out)
```
**关键:** uint64 scale无独立pertoken输入(pertoken=None); deq_scale从npy加载已解包数据

**流程图:**
```
x1(hif8) ──[upcast_hif8: astype]──→ x1_fp32 ──┐
                                                 ├──[matmul]──→ out_fp32 ──[× deq_scale]──→ ──[+bias_fp32?]──→ ──[cast]──→ out_dtype
x2(hif8) ──[upcast_hif8: astype]──→ x2_fp32 ──┘

scale(uint64) ──[npy加载: 已解包为fp32 deq_scale]──→ deq_scale(fp32)
```

**950支持配置（6项）：**

| # | x1 | x2 | scale | x1_fmt | x2_fmt | scale_fmt | bias可选 | pertoken | out | dattr |
|---|----|----|-------|--------|--------|-----------|----------|----------|-----|-------|
| 1 | hifloat8 | hifloat8 | uint64 | ND | FRACTAL_NZ | ND | float32 | None | bfloat16 | 27 |
| 2 | hifloat8 | hifloat8 | uint64 | ND | FRACTAL_NZ | ND | float32 | None | float16 | 1 |
| 3 | hifloat8 | hifloat8 | uint64 | ND | FRACTAL_NZ | ND | float32 | None | float32 | 0 |
| 4 | hifloat8 | hifloat8 | uint64 | ND | ND | ND | float32 | None | bfloat16 | 27 |
| 5 | hifloat8 | hifloat8 | uint64 | ND | ND | ND | float32 | None | float16 | 1 |
| 6 | hifloat8 | hifloat8 | uint64 | ND | ND | ND | float32 | None | float32 | 0 |

---

## INT4量化

共 **4** 个950 binary配置, **3** 种Golden子模式。

### B/C/D. PerBlock/TwoScale/PerToken

**判定条件:** scale=float32, pertoken=float32 (可选提供)

**子模式由scale/pertoken的shape决定:**

- **PerBlock** (len(scale)>1 ∧ len(pertoken)>1):
  ```
  out = Σ_{k_idx} (x1[:,k_s:k_e] @ x2[k_s:k_e,:]) × (pertoken[:,k_idx] × deq_scale[k_idx,:])
  ```
  沿K轴分block, 每block独立matmul后乘该block的scale

- **TwoScale** (scale.shape[0]==1 ∧ pertoken.shape[0]==1):
  ```
  out = matmul × scale_generate(pertoken × deq_scale)
  ```
  高19位掩码(&0xFFFFE000)模拟fixpipe精度截断

- **PerToken** (pertoken多行, 非two_scale):
  ```
  out = matmul × deq_scale × pertoken_unsqueeze[M,1]
  ```
  pertoken广播到每行, **不做**高19位掩码

- **pertoken=None时** → 走Standard PerTensor/PerChannel路径:
  ```
  out = matmul × deq_scale [+ bias]
  ```

**通用步骤:**
```
Step 1: 升精度 — x1,x2: upcast_int4(packed) = unpack_4bits(packed, ml_dtypes.int4).astype(np.int32); 处理transpose
Step 2: matmul(x1, x2)
Step 3: bias_int32前加 (bias==int32时: out += bias)
Step 4: bias_fp32前加 (仅非910B/950/bias_vec的fp8/hif8场景)
Step 5: 反量化(按子模式公式)
Step 6: bias后加+输出:
  910B/950+bias∈{bf16,fp32}: (out+bias_fp32).astype(out)
  bias_vec+bias∈{bf16,fp16,fp32}: (out+bias_fp32).astype(out)
  无bias: out.astype(out)
```

**流程图:**
```
x1(int4_packed) ──[upcast_int4: unpack→astype]──→ x1_int32 ──┐
                                                                ├──[matmul]──→ out_int32 ──[反量化]──→ result ──[+bias?]──→ ──[cast]──→ out_dtype
x2(int4_packed) ──[upcast_int4: unpack→astype]──→ x2_int32 ──┘

反量化(按子模式):
  PerBlock:  Σ (x1_block @ x2_block) × (pertoken_block × deq_scale_block)
  TwoScale:  out × scale_generate(pertoken × deq_scale)          ← 高19位掩码
  PerToken:  out × deq_scale × pertoken_unsqueeze[M,1]           ← 无掩码
  PerTensor: out × deq_scale                                      ← pertoken=None
```

**950支持配置（2项）：**

| # | x1 | x2 | scale | x1_fmt | x2_fmt | scale_fmt | bias可选 | pertoken | out | dattr |
|---|----|----|-------|--------|--------|-----------|----------|----------|-----|-------|
| 1 | int4 | int4 | float32 | ND | ND | ND | int32 | 可选(float32) | bfloat16 | 27 |
| 2 | int4 | int4 | float32 | ND | ND | ND | int32 | 可选(float32) | float16 | 1 |

---
### G. 950兼容(bf16 scale→bf16)

**判定条件:** out=bfloat16, x1=int8/int4, scale=bfloat16, pertoken=None

同 "G. 950兼容(fp32 scale→bf16)" 公式, scale先由bf16→fp32转换后处理

**流程图:**
```
x1(int4_packed) ──[upcast_int4: unpack→astype]──→ x1_int32 ──┐
                                                                ├──[matmul]──→ out_int32 ──[× scale_generate(deq)]──→ ──[+bias_fp32?]──→ ──[cast→bf16]──→ out_bf16
x2(int4_packed) ──[upcast_int4: unpack→astype]──→ x2_int32 ──┘

scale(bf16) ──[upcast_bf16: bf16→fp32]──→ deq_scale(fp32) ──[scale_generate: 高19位掩码]──→ deq(fp32)
```

**950支持配置（1项）：**

| # | x1 | x2 | scale | x1_fmt | x2_fmt | scale_fmt | bias可选 | pertoken | out | dattr |
|---|----|----|-------|--------|--------|-----------|----------|----------|-----|-------|
| 1 | int4 | int4 | bfloat16 | ND | ND | ND | int32 | None | bfloat16 | 27 |

---
### I. PerTensor/PerChannel(uint64 scale)

**判定条件:** scale=uint64/int64, pertoken=None, out∈{bf16,fp16,fp32}

**核心公式:**
```
out = (matmul [+ bias_int32]) × deq_scale [+ bias_fp32后加] → cast(out_dtype)
```

**详细步骤:**
```
Step 1: 升精度 — x1,x2: upcast_int4(packed) = unpack_4bits(packed, ml_dtypes.int4).astype(np.int32); 处理transpose
Step 2: matmul(x1, x2)
Step 3: deq_scale从npy加载(已从uint64解包为fp32)
Step 4: bias_int32前加 (bias==int32: out += bias)
Step 5: 反量化: out = out × deq_scale
Step 6: bias后加+输出:
  950+bias∈{bf16,fp32}: (out+bias_fp32).astype(out)
  bias_vec+bias∈{bf16,fp16,fp32}: (out+bias_fp32).astype(out)
  无bias: out.astype(out)
```
**关键:** uint64 scale无独立pertoken输入(pertoken=None); deq_scale从npy加载已解包数据

**流程图:**
```
x1(int4_packed) ──[upcast_int4: unpack→astype]──→ x1_int32 ──┐
                                                                ├──[matmul]──→ out_int32 ──[× deq_scale]──→ ──[+bias_fp32?]──→ ──[cast]──→ out_dtype
x2(int4_packed) ──[upcast_int4: unpack→astype]──→ x2_int32 ──┘

scale(uint64) ──[npy加载: 已解包为fp32 deq_scale]──→ deq_scale(fp32)
```

**950支持配置（1项）：**

| # | x1 | x2 | scale | x1_fmt | x2_fmt | scale_fmt | bias可选 | pertoken | out | dattr |
|---|----|----|-------|--------|--------|-----------|----------|----------|-----|-------|
| 1 | int4 | int4 | uint64 | ND | ND | ND | int32 | None | float16 | 1 |

---

## INT8量化

共 **18** 个950 binary配置, **6** 种Golden子模式。

### E/F. ReQuant(反量化+再量化→int8)

**判定条件:** out=int8, x1=x2=int8, scale=uint64

**无Offset:**
```
out_int8 = clip(f32_2_s9(matmul × deq_scale), -128, 127)
```

**带Offset:**
```
out_int8 = clip(f32_2_s9(matmul×deq_scale) + f32_2_s9(offset), -128, 127)
```

**详细步骤:**
```
Step 1: 升精度 — x1,x2: upcast_int8(arr) = arr.astype(np.int32); 处理transpose
Step 2: matmul(整数乘加)
Step 3: bias_int32前加 (bias==int32: out += bias)
Step 4: deq_scale从npy加载; out = f32_2_s9(out × deq_scale)
Step 5: offset时: out += f32_2_s9(offset)
Step 6: clip(out, -128, 127).astype(int8)
```

**流程图:**
```
x1(int8) ──[upcast_int8: astype]──→ x1_int32 ──┐
                                                 ├──[matmul]──→ out_int32 ──[× deq_scale]──→ ──[f32_2_s9]──→ ──[+f32_2_s9(offset)?]──→ ──[clip(-128,127)]──→ out_int8
x2(int8) ──[upcast_int8: astype]──→ x2_int32 ──┘

scale(uint64) ──[npy加载: 已解包为fp32 deq_scale]──→ deq_scale(fp32)
```

**950支持配置（2项）：**

| # | x1 | x2 | scale | x1_fmt | x2_fmt | scale_fmt | bias可选 | pertoken | out | dattr |
|---|----|----|-------|--------|--------|-----------|----------|----------|-----|-------|
| 1 | int8 | int8 | uint64 | ND | FRACTAL_NZ | ND | int32 | None | int8 | 2 |
| 2 | int8 | int8 | uint64 | ND | ND | ND | int32 | None | int8 | 2 |

---
### G. 950兼容(bf16 scale→bf16)

**判定条件:** out=bfloat16, x1=int8/int4, scale=bfloat16, pertoken=None

同 "G. 950兼容(fp32 scale→bf16)" 公式, scale先由bf16→fp32转换后处理

**流程图:**
```
x1(int8/int4_packed) ──[upcast_int8/int4]──→ x1_int32 ──┐
                                                          ├──[matmul]──→ out_int32 ──[× deq]──→ out_fp32 ──[+bias_fp32?]──→ ──[cast→bf16]──→ out_bf16
x2(int8/int4_packed) ──[upcast_int8/int4]──→ x2_int32 ──┘

scale(bf16) ──[upcast_bf16: bf16→fp32]──→ deq_scale(fp32) ──[scale_generate? 高19位掩码]──→ deq(fp32)
```

**950支持配置（2项）：**

| # | x1 | x2 | scale | x1_fmt | x2_fmt | scale_fmt | bias可选 | pertoken | out | dattr |
|---|----|----|-------|--------|--------|-----------|----------|----------|-----|-------|
| 1 | int8 | int8 | bfloat16 | ND | FRACTAL_NZ | ND | int32 | None | bfloat16 | 27 |
| 2 | int8 | int8 | bfloat16 | ND | ND | ND | int32 | None | bfloat16 | 27 |

---
### G. 950兼容(fp32 scale→bf16)

**判定条件:** out=bfloat16, x1=int8, scale=float32, pertoken=None

**核心公式:**
```
out_bf16 = matmul × scale_generate(deq_scale) [+ bias] → cast(bf16)
```

**详细步骤:**
```
Step 1: 升精度 — x1,x2: upcast_int8(arr) = arr.astype(np.int32); 处理transpose
Step 2: matmul(纯整数乘加)
Step 3: scale高19位掩码处理:
  单行scale + bias∉{bf16,fp32}时: deq = scale_generate(deq_scale)
  否则: deq = deq_scale (不截断)
Step 4: bias_int32前加 (bias==int32: out += bias)
Step 5: 反量化: out = out × deq
Step 6: bias后加: (out + bias_fp32).astype(bf16)
```
**关键:** 950兼容路径做scale_generate高19位掩码, 模拟fixpipe精度截断

**流程图:**
```
x1(int8) ──[upcast_int8: astype]──→ x1_int32 ──┐
                                                 ├──[matmul]──→ out_int32 ──[× deq]──→ out_fp32 ──[+bias_fp32?]──→ ──[cast→bf16]──→ out_bf16
x2(int8) ──[upcast_int8: astype]──→ x2_int32 ──┘

scale(fp32) ──[scale_generate? 高19位掩码]──→ deq(fp32)
                    ↑ 单行scale+bias∉{bf16,fp32}时做掩码, 否则不截断
```

**950支持配置（2项）：**

| # | x1 | x2 | scale | x1_fmt | x2_fmt | scale_fmt | bias可选 | pertoken | out | dattr |
|---|----|----|-------|--------|--------|-----------|----------|----------|-----|-------|
| 1 | int8 | int8 | float32 | ND | FRACTAL_NZ | ND | int32 | None | bfloat16 | 27 |
| 2 | int8 | int8 | float32 | ND | ND | ND | int32 | None | bfloat16 | 27 |

---
### G. 950兼容(fp32→fp16+pertoken)

**判定条件:** out=float16, x1=int8, scale=float32, pertoken=float32 (必须提供)

**核心公式:**
```
out_fp16 = matmul × deq_scale × pertoken[M,1] [+ bias] → cast(fp16)
```
等同 PerToken 模式: pertoken unsqueeze到[M,1]广播到每行, 不做高19位掩码

**流程图:**
```
x1(int8) ──[upcast_int8: astype]──→ x1_int32 ──┐
                                                 ├──[matmul]──→ out_int32 ──[× deq_scale]──→ ──[× pertoken[M,1]]──→ ──[+bias?]──→ ──[cast→fp16]──→ out_fp16
x2(int8) ──[upcast_int8: astype]──→ x2_int32 ──┘

pertoken(fp32) ──[unsqueeze[M,1]广播到每行]──→ pertoken_br
                    ↑ 不做高19位掩码
```

**950支持配置（2项）：**

| # | x1 | x2 | scale | x1_fmt | x2_fmt | scale_fmt | bias可选 | pertoken | out | dattr |
|---|----|----|-------|--------|--------|-----------|----------|----------|-----|-------|
| 1 | int8 | int8 | float32 | ND | FRACTAL_NZ | ND | int32 | 必须(float32) | float16 | 1 |
| 2 | int8 | int8 | float32 | ND | ND | ND | int32 | 必须(float32) | float16 | 1 |

---
### H. 纯整数输出(int32)

**判定条件:** out=int32, dtype_attr=3

**核心公式:**
```
out_int32 = matmul(x1_int, x2_int) [+ bias_int32]
```

**详细步骤:**
```
Step 1: 升精度 — x1,x2: upcast_int8(arr) = arr.astype(np.int32); 处理transpose
Step 2: matmul(纯整数乘加)
Step 3: bias_int32前加 (bias==int32: out += bias)
Step 4: out.astype(int32) ← 不做反量化! scale仅用于tiling选择
```
**关键:** int32输出不做任何反量化, scale仅影响tiling

**流程图:**
```
x1(int8) ──[upcast_int8: astype]──→ x1_int32 ──┐
                                                 ├──[matmul]──→ out_int32 ──[+bias_int32?]──→ out_int32
x2(int8) ──[upcast_int8: astype]──→ x2_int32 ──┘

↑ 不做反量化! scale仅影响tiling选择, 不参与计算
```

**950支持配置（6项）：**

| # | x1 | x2 | scale | x1_fmt | x2_fmt | scale_fmt | bias可选 | pertoken | out | dattr |
|---|----|----|-------|--------|--------|-----------|----------|----------|-----|-------|
| 1 | int8 | int8 | bfloat16 | ND | FRACTAL_NZ | ND | int32 | None | int32 | 3 |
| 2 | int8 | int8 | bfloat16 | ND | ND | ND | int32 | None | int32 | 3 |
| 3 | int8 | int8 | float32 | ND | FRACTAL_NZ | ND | int32 | None | int32 | 3 |
| 4 | int8 | int8 | float32 | ND | ND | ND | int32 | None | int32 | 3 |
| 5 | int8 | int8 | uint64 | ND | FRACTAL_NZ | ND | int32 | None | int32 | 3 |
| 6 | int8 | int8 | uint64 | ND | ND | ND | int32 | None | int32 | 3 |

---
### I. PerTensor/PerChannel(uint64 scale)

**判定条件:** scale=uint64/int64, pertoken=None, out∈{bf16,fp16,fp32}

**核心公式:**
```
out = (matmul [+ bias_int32]) × deq_scale [+ bias_fp32后加] → cast(out_dtype)
```

**详细步骤:**
```
Step 1: 升精度 — x1,x2: upcast_int8(arr) = arr.astype(np.int32); 处理transpose
Step 2: matmul(x1, x2)
Step 3: deq_scale从npy加载(已从uint64解包为fp32)
Step 4: bias_int32前加 (bias==int32: out += bias)
Step 5: 反量化: out = out × deq_scale
Step 6: bias后加+输出:
  950+bias∈{bf16,fp32}: (out+bias_fp32).astype(out)
  bias_vec+bias∈{bf16,fp16,fp32}: (out+bias_fp32).astype(out)
  无bias: out.astype(out)
```
**关键:** uint64 scale无独立pertoken输入(pertoken=None); deq_scale从npy加载已解包数据

**流程图:**
```
x1(int8) ──[upcast_int8: astype]──→ x1_int32 ──┐
                                                 ├──[matmul]──→ out_int32 ──[× deq_scale]──→ ──[+bias_fp32?]──→ ──[cast]──→ out_dtype
x2(int8) ──[upcast_int8: astype]──→ x2_int32 ──┘

scale(uint64) ──[npy加载: 已解包为fp32 deq_scale]──→ deq_scale(fp32)
```

**950支持配置（4项）：**

| # | x1 | x2 | scale | x1_fmt | x2_fmt | scale_fmt | bias可选 | pertoken | out | dattr |
|---|----|----|-------|--------|--------|-----------|----------|----------|-----|-------|
| 1 | int8 | int8 | uint64 | ND | FRACTAL_NZ | ND | int32 | None | bfloat16 | 27 |
| 2 | int8 | int8 | uint64 | ND | FRACTAL_NZ | ND | int32 | None | float16 | 1 |
| 3 | int8 | int8 | uint64 | ND | ND | ND | int32 | None | bfloat16 | 27 |
| 4 | int8 | int8 | uint64 | ND | ND | ND | int32 | None | float16 | 1 |

---

## Bias处理位置汇总（950专用）

| bias_dtype | 加入位置 | 适用量化类型 | 说明 |
|---|---|---|---|
| int32 | 反量化**前** | INT8/INT4 | matmul + bias → × scale |
| float32 | 反量化**后** | 950+bf16/fp16/fp32输出 | matmul × scale + bias → cast |
| bfloat16 | 反量化**后** | 950+bf16输出 | (matmul×scale+bias_fp32).astype(bf16) |
| float16 | 反量化**后** | 950+fp16输出 | (matmul×scale+bias_fp32).astype(fp16) |

> **注意:** fp8/hif8场景中, 非910B/950/bias_vec时bias_fp32在反量化**前**加入;
> 910B/950平台bias_fp32在反量化**后**加入。

---

## Format约束（950专用）

| x2_format | 支持的x2 dtype | 不支持的x2 dtype | scale/pertoken约束 |
|---|---|---|---|
| ND | 所有dtype | — | 无额外约束 |
| FRACTAL_NZ | int8, fp8_e4m3fn, fp4_e2m1, hif8 | int4, fp8_e5m2 | NZ+hif8→scale=uint64; NZ+fp8/fp4→scale/pertoken=fp8_e8m0 |

> **scale格式说明:** mxFP场景中, scale=pertoken=fp8_e8m0有NZ和ND两种layout;
> NZ layout时x2也必须NZ; ND layout时x2可以NZ或ND。其他场景scale格式与x2格式一致(NZ或ND)。