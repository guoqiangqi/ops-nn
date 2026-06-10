# QuantBatchMatmulV4 Golden计算方法 — Ascend 950专用版

> 本文档仅列出 **Ascend 950 (DAV_3510)** 平台支持的输入组合，
> 基于 `ascend950/quant_batch_matmul_v4_binary.json` 的 **9** 个二进制配置项，
> 按量化类型分类给出计算流程和公式。

---

## Ascend 950平台特性

| 特性 | 说明 |
|---|---|
| 内部代号 | DAV_3510 |
| 量化模式 | T-C, K-C, G-B, mx, T-CG, K-G |
| groupSize编码 | `groupSize = gsK | (gsN << 16) | (gsM << 32)` |
| MX groupSize | 4295032864 (= 32 | 1<<16 | 1<<32) |
| G-B groupSize | 4303356032 (= 128 | 128<<16 | 1<<32) |
| 接口 | aclnnQuantMatmulV5 → 调用 QuantBatchMatmulV4 kernel |

---

## 各dtype升精度方法汇总

> dtype来源优先级 **en_dtypes > ml_dtypes > numpy**。

| 原始dtype | 升精度目标 | 存储解码 | 升精度(astype) |
|---|---|---|---|
| float4_e2m1 (fp4) | float32 | `unpack_4bits(packed, en_dtypes.float4_e2m1)` | `.astype(np.float32)` |
| float8_e4m3fn | float32 | 不需要 | `.astype(np.float32)` |
| float8_e8m0 (MX scale) | float32 | 不需要 | `.astype(np.float32)` |
| int4 | int32 | `unpack_4bits(packed, ml_dtypes.int4)` | `.astype(np.int32)` |
| int8 | int32 | 不需要 | `.astype(np.int32)` |
| bfloat16 | float32 | 不需要 | `.astype(np.float32)` |
| float16 | float32 | 不需要 | `.astype(np.float32)` |

### 公共函数

```python
def unpack_4bits(src, dst_dtype):
    shift = np.array([0, 4], dtype=np.uint8)
    return np.bitwise_and(src.reshape([-1, 1]) >> shift, 0b00001111).view(dst_dtype).reshape([-1])

def upcast_fp4(packed):    return unpack_4bits(packed, en_dtypes.float4_e2m1).astype(np.float32)
def upcast_fp8_e4m3(arr):  return arr.astype(np.float32)  # ml_dtypes.float8_e4m3fn
def upcast_mx_scale(arr):  return arr.astype(np.float32)  # en_dtypes.float8_e8m0
def upcast_int4(packed):   return unpack_4bits(packed, ml_dtypes.int4).astype(np.int32)
def upcast_int8(arr):      return arr.astype(np.int32)
def upcast_bf16(arr):      return arr.astype(np.float32)  # ml_dtypes.bfloat16
def upcast_fp16(arr):      return arr.astype(np.float32)

# scale_generate: 高19位掩码(&0xFFFFE000), 模拟fixpipe精度截断
def scale_generate(fp32_array):
    u32 = np.frombuffer(fp32_array, np.uint32)
    u32 &= 0xFFFFE000
    return np.frombuffer(u32, np.float32)

# uint64 scale解包: Bits[0:31]=fp32 deq_scale(高19位掩码)
def u64_scale_generate(fp32_scale):
    return scale_generate(fp32_scale)
```

---

## 模式判定优先级

```
判定优先级（从高到低）：
1. is_mx      ── x1_scale==float8_e8m0 ∧ x2_scale==float8_e8m0
2. is_t_cg    ── x1==float8_e4m3fn ∧ x2==float4_e2m1 ∧ y_scale==uint64
3. is_k_g     ── x1==int4 ∧ x2==int4 ∧ offsets有3组
4. is_g_b     ── groupSize含block维度(128)
5. is_k_c     ── x1_scale.shape==[M] ∧ x2_scale.shape==[N] (perchannel)
6. is_t_c     ── x1_scale==None ∧ x2_scale shape==[N]
7. is_t_t     ── x2_scale.shape==(1,) (pertensor)
```

---

## FP8×FP4 Standard模式

共 **4** 个950 binary配置。

### F8×F4 PerGroup (x2_scale=float32)

**核心公式:**
```
x2_dequant = x2_fp4 × repeat(x2_scale_fp32, group_size)
out = (x1_fp8 @ x2_dequant) × deq_scale + bias → cast(out_dtype)
```

**详细步骤:**
```
Step 1: 升精度
  x1(fp8_e4m3fn): upcast_fp8_e4m3(arr)
  x2(fp4_packed): upcast_fp4(packed) = unpack→en_dtypes.float4_e2m1→astype→fp32
  x2_scale(fp32): 直接使用
Step 2: 反量化x2: x2_fp32 × repeat(x2_scale, group_size, axis=-2)
Step 3: 精度模拟(950硬件行为): x2_dequant → cast(bf16) → cast(fp8_e4m3fn) → cast(fp32)
Step 4: matmul(x1_fp32, x2_dequant_fp32) → out_fp32
Step 5: × deq_scale (uint64解包的fp32)
Step 6: +bias_fp32? → cast(out_dtype)
```

**关键:** Step 3的bf16→fp8→fp32精度模拟是950特有的硬件vcvt行为模拟

**流程图:**
```
x1(fp8_e4m3fn) ──[upcast_fp8_e4m3: astype→fp32]──→ x1_fp32 ──┐
                                                                  ├──[matmul]──→ out_fp32 ──[× deq_scale]──→ ──[+bias?]──→ ──[cast]──→ out_dtype
x2(fp4_packed) ──[upcast_fp4: unpack→astype→fp32]──→ x2_fp32 ──[× x2_scale_br]──→ [bf16→fp8→fp32 模拟]──→ x2_dequant ──┘

x2_scale(fp32) ──[repeat(group_size)]──→ x2_scale_br
y_scale(uint64) ──[npy加载: 已解包为fp32 deq_scale]──→ deq_scale(fp32)
```

**950支持配置（4项）：**

| # | x1 | x2 | x2_fmt | bias | x1_scale | x2_scale | y_scale | offsets | y | groupSize |
|---|----|----|--------|------|----------|----------|---------|---------|---|-----------|
| 1 | fp8_e4m3fn | fp4_e2m1 | ND | bf16 | bf16 | bf16 | uint64 | bf16/bf16/bf16 | bf16 | - |
| 2 | fp8_e4m3fn | fp4_e2m1 | NZ | bf16 | bf16 | bf16 | uint64 | bf16/bf16/bf16 | bf16 | - |
| 3 | fp8_e4m3fn | fp4_e2m1 | ND | bf16 | bf16 | fp16 | uint64 | fp16/fp16/fp16 | fp16 | - |
| 4 | fp8_e4m3fn | fp4_e2m1 | NZ | fp32 | fp32 | fp16 | uint64 | fp16/fp16/fp16 | fp16 | - |

---

## FP8×FP4 MX模式

共 **2** 个950 binary配置。

### MX微缩放 (x1_scale/x2_scale=float8_e8m0)

**核心公式:**
```
out = (x1_fp32 × x1_scale_broadcast) @ (x2_fp32 × x2_scale_broadcast) + bias → cast(out_dtype)
```

**详细步骤:**
```
Step 1: 升精度
  x1(fp8_e4m3fn): upcast_fp8_e4m3(arr)
  x2(fp4_packed): upcast_fp4(packed)
  x1_scale(fp8_e8m0): upcast_mx_scale(scale)
  x2_scale(fp8_e8m0): upcast_mx_scale(scale)
Step 2: Scale broadcast(每值对应group_size个输入元素)
  x1' = x1_fp32 × repeat(x1_scale, group_size, axis=-1)
  x2' = x2_fp32 × repeat(x2_scale, group_size, axis=-2)
Step 3: matmul(x1', x2') → out_fp32
Step 4: +bias_fp32? → cast(out_dtype)
```

**关键:** MX的scale已预乘到输入上, matmul后不再乘scale

**流程图:**
```
x1(fp8_e4m3fn) ──[upcast_fp8_e4m3: astype→fp32]──→ x1_fp32 ──[× x1_scale_br]──┐
                                                                                    ├──→ x1'
x2(fp4_packed) ──[upcast_fp4: unpack→astype→fp32]──→ x2_fp32 ──[× x2_scale_br]──┘    │
                                                                                          │
x1_scale(fp8_e8m0) ──[upcast_mx_scale: astype→fp32]──→ fp32 ──[broadcast×group_size]──→ x1_scale_br
x2_scale(fp8_e8m0) ──[upcast_mx_scale: astype→fp32]──→ fp32 ──[broadcast×group_size]──→ x2_scale_br

                    x1' ──[matmul]──×── x2' ──→ out_fp32 ──[+bias?]──→ ──[cast]──→ out_dtype
                              ↑ matmul后不再乘scale!
```

**950支持配置（2项）：**

| # | x1 | x2 | x2_fmt | bias | x1_scale | x2_scale | y_scale | offsets | y | groupSize |
|---|----|----|--------|------|----------|----------|---------|---------|---|-----------|
| 1 | fp8_e4m3fn | fp4_e2m1 | ND | fp16 | **fp8_e8m0** | **fp8_e8m0** | uint64 | fp16/fp16/fp16 | fp16 | 32(MX) |
| 2 | fp8_e4m3fn | fp4_e2m1 | NZ | fp16 | **fp8_e8m0** | **fp8_e8m0** | uint64 | fp16/fp16/fp16 | fp16 | 32(MX) |

---

## INT8×INT8模式

共 **1** 个950 binary配置。

### K-C (perchannel)

**核心公式:**
```
out = (x1_int8 @ x2_int8 + bias) × x2_scale × x1_scale → cast(out_dtype)
```

**详细步骤:**
```
Step 1: 升精度 — x1,x2: upcast_int8(arr) = arr.astype(np.int32)
Step 2: matmul(x1_int32, x2_int32) → out_int32
Step 3: +bias_fp32? (如有)
Step 4: × x2_scale_fp32 × x1_scale_fp32 → cast(out_dtype)
```

**流程图:**
```
x1(int8) ──[upcast_int8: astype→int32]──→ x1_int32 ──┐
                                                        ├──[matmul]──→ out_int32 ──[× x2_scale]──→ ──[× x1_scale]──→ ──[+bias?]──→ ──[cast]──→ out_dtype
x2(int8) ──[upcast_int8: astype→int32]──→ x2_int32 ──┘
```

**950支持配置（1项）：**

| # | x1 | x2 | bias | x1_scale | x2_scale | y_scale | offsets | y | groupSize |
|---|----|----|------|----------|----------|---------|---------|---|-----------|
| 1 | int8 | int8 | fp32 | fp32 | fp32 | uint64 | bf16/bf16/bf16 | bf16 | - |

---

## INT4×INT4模式

共 **2** 个950 binary配置。

### K-C (perchannel)

**核心公式:**
```
out = x1_int4 @ x2_int4 × x2_scale × x1_scale + bias → cast(out_dtype)
```

**详细步骤:**
```
Step 1: 升精度 — x1,x2: upcast_int4(packed) = unpack→ml_dtypes.int4→astype→int32
Step 2: matmul(x1_int32, x2_int32) → out_int32
Step 3: × x2_scale_fp32 × x1_scale_fp32
Step 4: +bias_fp32? → cast(out_dtype)
```

**流程图:**
```
x1(int4_packed) ──[upcast_int4: unpack→astype→int32]──→ x1_int32 ──┐
                                                                       ├──[matmul]──→ out_int32 ──[× x2_scale]──→ ──[× x1_scale]──→ ──[+bias?]──→ ──[cast]──→ out_dtype
x2(int4_packed) ──[upcast_int4: unpack→astype→int32]──→ x2_int32 ──┘
```

**950支持配置（2项）：**

| # | x1 | x2 | bias | x1_scale | x2_scale | y_scale | offsets | y | transpose_x2 |
|---|----|----|------|----------|----------|---------|---------|---|---------------|
| 1 | int4 | int4 | bf16 | fp32 | fp32 | uint64 | bf16/fp16/fp32 | bf16 | true |
| 2 | int4 | int4 | bf16 | fp32 | fp32 | uint64 | bf16/fp16/fp32 | fp16 | false |