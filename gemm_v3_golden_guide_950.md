# GemmV3 Golden计算方法 — Ascend 950专用版

> 本文档仅列出 **Ascend 950 (DAV_3510)** 平台支持的输入组合，
> 基于 `ascend950/gemm_v3_binary.json` 的 **3** 个二进制配置项，
> 给出GEMM(通用矩阵乘法)的计算流程。

---

## Ascend 950平台特性

| 特性 | 说明 |
|---|---|
| 内部代号 | DAV_3510 |
| 支持dtype组合 | FP16×FP16, BF16×BF16, FP32×FP32 (各3项) |
| c(累加) | 仅float32 (910B还支持c=y=FP16/BF16, 950不支持) |
| y(输出) | 仅float32 |
| 格式 | 全部ND (不支持FRACTAL_NZ) |
| alpha/beta | 950约束: 当c=float32时, alpha=1.0, beta=1.0 (infershape强制) |
| HF32 | 可选属性, FP32输入截断到~12bit mantissa |

---

## 各dtype升精度方法汇总

| 原始dtype | 升精度目标 | 升精度(astype) |
|---|---|---|
| float16 | float32 | `.astype(np.float32)` |
| bfloat16 | float32 | `.astype(np.float32)` (dtype=ml_dtypes.bfloat16) |
| float32 | float64 | `.astype(np.float64)` |

### 公共函数

```python
def upcast_fp16(arr):  return arr.astype(np.float32)
def upcast_bf16(arr):  return arr.astype(np.float32)  # dtype=ml_dtypes.bfloat16
def upcast_fp32(arr):  return arr.astype(np.float64)  # FP32→FP64 for matmul

def hf32_truncate(fp32_arr):
    u32 = fp32_arr.view(np.int32)
    u32 = ((u32 >> 11) + 1) >> 1
    u32 = u32 << 12
    return u32.view(np.float32)
```

---

## 核心公式

```
out = alpha * (A @ B) + beta * C
```

950约束: alpha=1.0, beta=1.0 (当c=float32), 实际简化为:

```
out = A @ B + C
```

---

## FP16×FP16 (y=FP32)

**详细步骤:**
```
Step 1: 升精度 — a,b: upcast_fp16(arr) = arr.astype(np.float32)
Step 2: transpose (如transpose_a/b=True)
Step 3: matmul(a_fp32, b_fp32) → out_fp32
Step 4: +c_fp32 (beta=1.0, 直接加)
Step 5: out.astype(float32) ← 已是fp32, 无损失
```

**流程图:**
```
a(fp16) ──[upcast_fp16: astype→fp32]──→ a_fp32 ──[transpose?]──┐
                                                                   ├──[matmul]──→ out_fp32 ──[+ c_fp32]──→ out_fp32
b(fp16) ──[upcast_fp16: astype→fp32]──→ b_fp32 ──[transpose?]──┘

c(fp32) ──→ c_fp32
↑ alpha=1.0, beta=1.0, 公式简化为: out = A@B + C
```

**950支持配置（1项）：**

| # | a | b | c | y | a_fmt | b_fmt | c_fmt | y_fmt |
|---|---|---|---|---|-------|-------|-------|-------|
| 1 | FP16 | FP16 | FP32 | FP32 | ND | ND | ND | ND |

---

## BF16×BF16 (y=FP32)

**详细步骤:**
```
Step 1: 升精度 — a,b: upcast_bf16(arr) = arr.astype(np.float32)
Step 2: transpose (如transpose_a/b=True)
Step 3: matmul(a_fp32, b_fp32) → out_fp32
Step 4: +c_fp32
Step 5: out.astype(float32)
```

**流程图:**
```
a(bf16) ──[upcast_bf16: astype→fp32]──→ a_fp32 ──[transpose?]──┐
                                                                   ├──[matmul]──→ out_fp32 ──[+ c_fp32]──→ out_fp32
b(bf16) ──[upcast_bf16: astype→fp32]──→ b_fp32 ──[transpose?]──┘
```

**950支持配置（1项）：**

| # | a | b | c | y |
|---|---|---|---|---|
| 1 | BF16 | BF16 | FP32 | FP32 |

---

## FP32×FP32 (y=FP32)

**详细步骤:**
```
Step 1: HF32截断? (如enable_hf32=True: hf32_truncate(a), hf32_truncate(b))
Step 2: 升精度 — a,b,c: upcast_fp32(arr) = arr.astype(np.float64)
Step 3: transpose (如transpose_a/b=True)
Step 4: matmul(a_fp64, b_fp64) → out_fp64
Step 5: +c_fp64
Step 6: out.astype(float32)
```

**流程图:**
```
a(fp32) ──[hf32_truncate?]──→ ──[upcast_fp32: astype→fp64]──→ a_fp64 ──[transpose?]──┐
                                                                                         ├──[matmul]──→ out_fp64 ──[+ c_fp64]──→ ──[cast→fp32]──→ out_fp32
b(fp32) ──[hf32_truncate?]──→ ──[upcast_fp32: astype→fp64]──→ b_fp64 ──[transpose?]──┘

c(fp32) ──[upcast_fp32: astype→fp64]──→ c_fp64
↑ HF32: ((value>>11)+1)>>1 << 12 — 截断到~12bit mantissa
↑ FP32→FP64: 全精度升精度计算, 避免fp32 matmul精度不够
```

**950支持配置（1项）：**

| # | a | b | c | y | enable_hf32 |
|---|---|---|---|---|-------------|
| 1 | FP32 | FP32 | FP32 | FP32 | false或true |

---

## 950 vs 910B差异

| 特性 | Ascend 950 | Ascend 910B |
|---|---|---|
| c=y=FP16 | **不支持** | 支持 |
| c=y=BF16 | **不支持** | 支持 |
| a=b=FP32 | 支持 | 支持 |
| alpha/beta约束 | c=FP32时 alpha=1.0,beta=1.0 | 无此约束 |