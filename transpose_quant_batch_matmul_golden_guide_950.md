# TransposeQuantBatchMatMul Golden计算方法 — Ascend 950专用版

> 本文档仅列出 **Ascend 950 (DAV_3510)** 平台支持的输入组合，
> 基于 `ascend950/transpose_quant_batch_mat_mul_binary.json` 的 **20** 个二进制配置项，
> 按量化类型分类给出计算流程和公式。
>
> **重要说明:** 本算子为 **Ascend 950专属**, 其他Atlas产品不支持。

---

## Ascend 950平台特性

| 特性 | 说明 |
|---|---|
| 内部代号 | DAV_3510 |
| 平台独占 | 仅Ascend 950PR/950DT支持, 其他平台不支持 |
| 量化模式 | K-C (perchannel), MX (microscaling) |
| K-C约束 | K=512, N=128 (固定), scale shape 1D |
| MX约束 | K必须为64的倍数, scale shape 4D, groupSizeK=32 |
| 接口 | aclnnTransposeQuantBatchMatMul (ND) / aclnnTransposeQuantBatchMatMulWeightNz (NZ, 仅MX) |
| perm | perm_x1=[1,0,2], perm_x2=[0,1,2]或[0,2,1], perm_y=[1,0,2] |
| groupSize编码 | `groupSize = gsK | (gsN<<16) | (gsM<<32)` |

---

## 各dtype升精度方法汇总

> dtype来源优先级 **en_dtypes > ml_dtypes > numpy**。

| 原始dtype | 升精度目标 | 存储解码 | 升精度(astype) |
|---|---|---|---|
| float8_e4m3fn | float32 | 不需要 | `.astype(np.float32)` (ml_dtypes) |
| float8_e5m2 | float32 | 不需要 | `.astype(np.float32)` (ml_dtypes) |
| float8_e8m0 (MX scale) | float32 | 不需要 | `.astype(np.float32)` (en_dtypes) |
| bfloat16 | float32 | 不需要 | `.astype(np.float32)` (ml_dtypes) |
| float16 | float32 | 不需要 | `.astype(np.float32)` (numpy) |

### 公共函数

```python
def upcast_fp8_e4m3(arr):  return arr.astype(np.float32)  # ml_dtypes.float8_e4m3fn
def upcast_fp8_e5m2(arr):  return arr.astype(np.float32)  # ml_dtypes.float8_e5m2
def upcast_mx_scale(arr):  return arr.astype(np.float32)  # en_dtypes.float8_e8m0
def upcast_bf16(arr):      return arr.astype(np.float32)  # ml_dtypes.bfloat16
def upcast_fp16(arr):      return arr.astype(np.float32)
```

---

## 模式判定

```
is_mx    ── x1_scale.dtype==float8_e8m0 ∧ x2_scale.dtype==float8_e8m0 ∧ group_size==32
is_k_c   ── x1_scale.dtype==float32 ∧ x2_scale.dtype==float32 ∧ group_size==0
```

---

## K-C模式 (perchannel量化)

共 **16** 个950 binary配置。

### 核心公式

```
out = perm_y( matmul( perm_x1(x1_fp32), perm_x2(x2_fp32) ) × x2_scale × unsqueeze(x1_scale) )
```

**详细步骤:**
```
Step 1: 升精度 — x1,x2: upcast_fp8_e4m3/e5m2(arr) = arr.astype(np.float32)
Step 2: transpose (perm_x1, perm_x2)
Step 3: matmul(x1_fp32, x2_fp32) → out_fp32
Step 4: × x2_scale_fp32 (perchannel, 1D shape, 广播到每列)
Step 5: × unsqueeze(x1_scale_fp32, dim=1) (pertoken, 1D shape, 广播到每行)
Step 6: +bias? (如有且非epilogue模式)
Step 7: perm_y transpose → cast(out_dtype)
```

**关键:** K-C约束 K=512, N=128; x1_scale shape=[M], x2_scale shape=[N]

**流程图:**
```
x1(fp8_e4m3/e5m2) ──[upcast_fp8: astype→fp32]──→ x1_fp32 ──[perm_x1]──┐
                                                                          ├──[matmul]──→ out_fp32 ──[× x2_scale]──→ ──[× x1_scale[M,1]]──→ ──[perm_y]──→ ──[cast]──→ out_dtype
x2(fp8_e4m3/e5m2) ──[upcast_fp8: astype→fp32]──→ x2_fp32 ──[perm_x2]──┘

x1_scale(fp32) ──→ [M] ──[unsqueeze→[M,1]]──→ x1_scale_br
x2_scale(fp32) ──→ [N] ──[broadcast to each column]──→ x2_scale_br
```

**950支持配置（16项）：**

| # | x1 | x2 | bias | x1_scale | x2_scale | y | group_size |
|---|----|----|------|----------|----------|---|------------|
| 1-4 | fp8_e5m2 | fp8_e5m2 | fp16/bf16/fp32/fp32 | fp32 | fp32 | fp16/bf16/fp16/bf16 | 0 |
| 5-8 | fp8_e4m3fn | fp8_e4m3fn | fp16/bf16/fp32/fp32 | fp32 | fp32 | fp16/bf16/fp16/bf16 | 0 |
| 9-12 | fp8_e4m3fn | fp8_e5m2 | fp16/bf16/fp32/fp32 | fp32 | fp32 | fp16/bf16/fp16/bf16 | 0 |
| 13-16 | fp8_e5m2 | fp8_e4m3fn | fp16/bf16/fp32/fp32 | fp32 | fp32 | fp16/bf16/fp16/bf16 | 0 |

> 4组x1×x2组合各4种bias/y搭配: (fp16,fp16), (bf16,bf16), (fp32,fp16), (fp32,bf16)

---

## MX模式 (微缩放量化)

共 **4** 个950 binary配置。

### 核心公式

```
out = perm_y( matmul( perm_x1(x1_fp32 × x1_scale_br), perm_x2(x2_fp32 × x2_scale_br) ) + bias )
```

**详细步骤:**
```
Step 1: 升精度
  x1(fp8_e4m3fn): upcast_fp8_e4m3(arr) = arr.astype(np.float32)
  x2(fp8_e4m3fn): upcast_fp8_e4m3(arr) = arr.astype(np.float32)
  x1_scale(fp8_e8m0): upcast_mx_scale(scale) = scale.astype(np.float32)
  x2_scale(fp8_e8m0): upcast_mx_scale(scale) = scale.astype(np.float32)
Step 2: Scale broadcast (每值对应32个输入元素)
  x1' = x1_fp32 × repeat(x1_scale, 32, axis=-1)  (按4D shape: [M,B,K/64,2])
  x2' = x2_fp32 × repeat(x2_scale, 32, axis=-2)  (按4D shape取决于perm_x2)
Step 3: transpose (perm_x1, perm_x2)
Step 4: matmul(x1', x2') → out_fp32 ← 不再乘scale!
Step 5: +bias_fp32? → perm_y transpose → cast(out_dtype)
```

**关键:** MX的scale已预乘到输入上, matmul后不再乘scale; x2支持ND和FRACTAL_NZ格式

**流程图:**
```
x1(fp8_e4m3fn) ──[upcast_fp8_e4m3: astype→fp32]──→ x1_fp32 ──[× x1_scale_br]──[perm_x1]──┐
                                                                                                 ├──[matmul]──→ out_fp32 ──[+bias?]──→ ──[perm_y]──→ ──[cast]──→ out_dtype
x2(fp8_e4m3fn) ──[upcast_fp8_e4m3: astype→fp32]──→ x2_fp32 ──[× x2_scale_br]──[perm_x2]──┘

x1_scale(fp8_e8m0) ──[upcast_mx_scale: astype→fp32]──→ fp32 ──[reshape+broadcast×32]──→ x1_scale_br
  shape: [M, B, K/64, 2] → broadcast to x1每个元素
x2_scale(fp8_e8m0) ──[upcast_mx_scale: astype→fp32]──→ fp32 ──[reshape+broadcast×32]──→ x2_scale_br
  perm_x2=[0,1,2]: shape=[B, K/64, N, 2]
  perm_x2=[0,2,1]: shape=[B, N, K/64, 2]

↑ matmul后不再乘scale! scale已在Step2预乘到输入上
```

**950支持配置（4项）：**

| # | x1 | x2 | x2_fmt | bias | x1_scale | x2_scale | y | group_size |
|---|----|----|--------|------|----------|----------|---|------------|
| 1 | fp8_e4m3fn | fp8_e4m3fn | ND | fp32 | **fp8_e8m0** | **fp8_e8m0** | fp16 | 32 |
| 2 | fp8_e4m3fn | fp8_e4m3fn | ND | fp32 | **fp8_e8m0** | **fp8_e8m0** | bf16 | 32 |
| 3 | fp8_e4m3fn | fp8_e4m3fn | **NZ** | fp32 | **fp8_e8m0** | **fp8_e8m0** | fp16 | 32 |
| 4 | fp8_e4m3fn | fp8_e4m3fn | **NZ** | fp32 | **fp8_e8m0** | **fp8_e8m0** | bf16 | 32 |

> NZ项需用aclnnTransposeQuantBatchMatMulWeightNz接口, x2为5D FRACTAL_NZ格式

---

## Bias处理汇总

| bias_dtype | 加入位置 | 适用模式 |
|---|---|---|
| float16 | matmul结果后加 | K-C |
| bfloat16 | matmul结果后加 | K-C |
| float32 | matmul结果后加(epilogue) | K-C, MX |

---

## Format约束

| x2格式 | 支持的模式 | 说明 |
|---|---|---|
| ND | K-C, MX | 通用 |
| FRACTAL_NZ | 仅MX | K-C不支持NZ; NZ用WeightNz接口 |

---

## Golden实现状态

| 模式 | golden.py是否覆盖 | 说明 |
|---|---|---|
| K-C | **已覆盖** | golden.py实现pertoken_calculation() |
| MX | **未覆盖** | 无MX模式golden实现, 测试框架标准golden注册不包含本算子 |