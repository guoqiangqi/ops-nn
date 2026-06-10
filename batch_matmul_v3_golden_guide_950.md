# BatchMatMulV3 Golden计算方法 — Ascend 950专用版

> 本文档仅列出 **Ascend 950 (DAV_3510)** 平台支持的输入组合，
> 基于 `ascend950/batch_mat_mul_v3_binary.json` 的 **15** 个二进制配置项，
> 给出非量化batch矩阵乘法的计算流程。

---

## Ascend 950平台特性

| 特性 | 说明 |
|---|---|
| 内部代号 | DAV_3510 |
| 支持dtype | float16, bfloat16, float32 |
| x1格式 | 仅ND |
| x2格式 | ND 或 FRACTAL_NZ |
| y格式 | 仅ND |
| 16cast32 | FP16/BF16输入 → FP32输出 (8项配置) |
| HF32 | 可选, FP32输入截断到12bit尾数精度 |

---

## 各dtype升精度方法汇总

| 原始dtype | 升精度目标 | 升精度(astype) | 说明 |
|---|---|---|---|
| float16 | float32 | `.astype(np.float32)` | 标准半精度升精度 |
| bfloat16 | float32 | `.astype(np.float32)` (dtype=ml_dtypes.bfloat16) | Brain浮点升精度 |
| float32 | float64 | `.astype(np.float64)` | 全精度升精度到float64计算 |

### 公共函数

```python
def upcast_fp16(arr):  return arr.astype(np.float32)
def upcast_bf16(arr):  return arr.astype(np.float32)  # dtype=ml_dtypes.bfloat16
def upcast_fp32(arr):  return arr.astype(np.float64)  # FP32→FP64 for matmul

# HF32截断: FP32→HF32(~12bit mantissa), 模拟硬件精度
def hf32_truncate(fp32_arr):
    u32 = fp32_arr.view(np.int32)
    u32 = ((u32 >> 11) + 1) >> 1  # round-to-nearest截断
    u32 = u32 << 12
    return u32.view(np.float32)

# ND→FRACTAL_NZ格式转换 (fp16/bf16: m0=16,n0=16; fp32: m0=16,n0=8)
def nd_to_nz(data, m0=16, n0=16):
    # 详见ops-test-kit/ttk/utilities/format.py
    ...

# FRACTAL_NZ→ND格式转换
def nz_to_nd(data):
    ...
```

---

## FP16/BF16标准输出 (y=FP16/BF16)

共 **7** 个950 binary配置。

### 核心公式

```
out = x1 @ x2 + bias → cast(out_dtype)
```

**详细步骤:**
```
Step 1: 升精度 — x1,x2: upcast_fp16/bf16(arr) = arr.astype(np.float32)
Step 2: transpose (如adj_x1=True: swapaxes(-2,-1); adj_x2同理)
Step 3: matmul(x1_fp32, x2_fp32) → out_fp32
Step 4: +bias_fp32 (如有)
Step 5: out.astype(float16/bfloat16)
```

**流程图:**
```
x1(fp16/bf16) ──[upcast_fp16/bf16: astype→fp32]──→ x1_fp32 ──[transpose?]──┐
                                                                               ├──[matmul]──→ out_fp32 ──[+bias?]──→ ──[cast]──→ out(fp16/bf16)
x2(fp16/bf16) ──[upcast_fp16/bf16: astype→fp32]──→ x2_fp32 ──[transpose?]──┘

x2 NZ格式时: x2 ──[nz_to_nd]──→ x2_nd ──[upcast]──→ x2_fp32
```

**950支持配置（7项）：**

| # | x1 | x2 | x2_fmt | bias | y | adj_x1 | adj_x2 |
|---|----|----|--------|------|---|--------|--------|
| 1 | FP16 | FP16 | ND | FP16 | FP16 | false | false |
| 2 | FP16 | FP16 | ND | FP32 | FP16 | true | true |
| 3 | BF16 | BF16 | ND | BF16 | BF16 | false | false |
| 4 | BF16 | BF16 | ND | FP32 | BF16 | false | false |
| 5 | FP16 | FP16 | NZ | FP16 | FP16 | false | false |
| 6 | BF16 | BF16 | NZ | BF16 | BF16 | false | false |
| 7 | FP16 | FP16 | ND | FP16 | FP16 | true | true |

---

## 16cast32模式 (y=FP32)

共 **8** 个950 binary配置。

### 核心公式

```
out_fp32 = x1_fp32 @ x2_fp32 + bias_fp32 → 直接输出为float32
```

**详细步骤:**
```
Step 1: 升精度 — x1,x2: upcast_fp16/bf16(arr) = arr.astype(np.float32)
Step 2: transpose (如adj_x1/adj_x2)
Step 3: matmul(x1_fp32, x2_fp32) → out_fp32
Step 4: +bias_fp32 (如有)
Step 5: out.astype(float32) ← 无精度损失, 保持fp32
```

**流程图:**
```
x1(fp16/bf16) ──[upcast_fp16/bf16: astype→fp32]──→ x1_fp32 ──┐
                                                                 ├──[matmul]──→ out_fp32 ──[+bias?]──→ out_fp32
x2(fp16/bf16) ──[upcast_fp16/bf16: astype→fp32]──→ x2_fp32 ──┘

↑ 16cast32: FP16/BF16输入 → FP32输出, 无cast损失
```

**950支持配置（8项）：**

| # | x1 | x2 | x2_fmt | bias | y | adj_x1 | adj_x2 |
|---|----|----|--------|------|---|--------|--------|
| 1 | FP16 | FP16 | ND | FP16 | **FP32** | false | false |
| 2 | FP16 | FP16 | ND | FP32 | **FP32** | false | false |
| 3 | BF16 | BF16 | ND | BF16 | **FP32** | false | false |
| 4 | BF16 | BF16 | ND | FP32 | **FP32** | false | false |
| 5 | FP16 | FP16 | NZ | FP16 | **FP32** | false | false |
| 6 | FP16 | FP16 | NZ | FP32 | **FP32** | false | false |
| 7 | BF16 | BF16 | NZ | BF16 | **FP32** | false | false |
| 8 | BF16 | BF16 | NZ | FP32 | **FP32** | false | false |

---

## FP32输入 (y=FP32)

共 **1** 个950 binary配置。

### 核心公式

```
out_fp32 = x1_fp64 @ x2_fp64 + bias_fp64 → cast(float32)
```

**详细步骤:**
```
Step 1: 升精度 — x1,x2: upcast_fp32(arr) = arr.astype(np.float64)
  (如enable_hf32=True: 先hf32_truncate, 再astype→float64)
Step 2: matmul(x1_fp64, x2_fp64) → out_fp64
Step 3: +bias_fp64 (如有)
Step 4: out.astype(float32)
```

**流程图:**
```
x1(fp32) ──[hf32_truncate?]──→ ──[upcast_fp32: astype→fp64]──→ x1_fp64 ──┐
                                                                              ├──[matmul]──→ out_fp64 ──[+bias?]──→ ──[cast→fp32]──→ out_fp32
x2(fp32) ──[hf32_truncate?]──→ ──[upcast_fp32: astype→fp64]──→ x2_fp64 ──┘

↑ HF32: ((value>>11)+1)>>1 << 12 — 截断到~12bit mantissa, 模拟硬件精度
```

**950支持配置（1项）：**

| # | x1 | x2 | x2_fmt | bias | y | adj_x1 | adj_x2 | enable_hf32 |
|---|----|----|--------|------|---|--------|--------|-------------|
| 1 | FP32 | FP32 | ND | FP32 | FP32 | false | false | false或true |

---

## Bias处理汇总

| 输入dtype | bias加入位置 | 计算精度 |
|---|---|---|
| FP16/BF16 | matmul后加 | float32 |
| FP32 | matmul后加 | float64 |

---

## Format约束

| x2格式 | 支持的x2 dtype | 说明 |
|---|---|---|
| ND | FP16, BF16, FP32 | 通用 |
| FRACTAL_NZ | FP16, BF16 | FP32不支持NZ; NZ维度: FP16/BF16=(16,16) |