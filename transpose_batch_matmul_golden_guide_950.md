# TransposeBatchMatMul Golden计算方法 — Ascend 950专用版

> 本文档仅列出 **Ascend 950 (DAV_3510)** 平台支持的输入组合，
> 基于 `ascend950/transpose_batch_mat_mul_binary.json` 的 **9** 个二进制配置项，
> 给出带transpose的batch矩阵乘法计算流程。

---

## Ascend 950平台特性

| 特性 | 说明 |
|---|---|
| 内部代号 | DAV_3510 |
| 支持dtype | float16, bfloat16, float32 |
| 量化输出 | FP16+scale → INT8 (3项配置) |
| perm约束 | perm_x1=[1,0,2], perm_x2=[0,1,2]或[0,2,1], perm_y=[1,0,2] |
| bias | 保留参数, 当前不支持 |
| x2格式 | ND 或 FRACTAL_NZ |
| 编译选项 | --cce-no-dcache-flush |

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
def upcast_fp32(arr):  return arr.astype(np.float64)

def hf32_truncate(fp32_arr):
    u32 = fp32_arr.view(np.int32)
    u32 = ((u32 >> 11) + 1) >> 1
    u32 = u32 << 12
    return u32.view(np.float32)

# scale_generate: 高19位掩码, 模拟fixpipe精度截断
def scale_generate(fp32_array):
    u32 = np.frombuffer(fp32_array, np.uint32)
    u32 &= 0xFFFFE000
    return np.frombuffer(u32, np.float32)
```

---

## 核心公式

```
out = perm_y( matmul( perm_x1(x1), perm_x2(x2) ) [+ bias] )
```

其中:
- perm_x1=[1,0,2]: x1 (B,M,K) → (M,B,K), batch维和M维交换
- perm_x2=[0,1,2]: x2 (B,K,N) 保持不变; [0,2,1]: x2 (B,K,N) → (B,N,K)
- perm_y=[1,0,2]: out (B,M,N) → (M,B,N)

batch_split_factor > 1时:
```
out = reshape( transpose( reshape(matmul_result, [bsf, B/bsf, M, N]), [0,2,1,3] ), [bsf, M, B*N/bsf] )
```

---

## 非量化模式 (y=FP16/BF16/FP32)

共 **5** 个950 binary配置。

### 核心公式

```
out = perm_y( matmul( perm_x1(x1), perm_x2(x2) ) )
```

**详细步骤:**
```
Step 1: 升精度 — FP16/BF16→FP32; FP32→FP64 (或先HF32截断)
Step 2: transpose x1: tf.transpose(x1, perm=list(perm_x1))
Step 3: transpose x2: 如perm_x2=[0,2,1]则 transpose_b=True
Step 4: matmul(a, b, transpose_a=False, transpose_b=trans_b) → out
Step 5: perm_y: tf.transpose(out, perm=list(perm_y))
Step 6: batch_split_factor处理 (如>1: reshape+transpose+reshape)
Step 7: cast(out_dtype)
```

**流程图:**
```
x1(fp16/bf16/fp32) ──[upcast: astype]──→ x1_up ──[perm_x1 transpose]──┐
                                                                          ├──[matmul]──→ raw_out ──[perm_y transpose]──→ ──[bsf reshape?]──→ out(up_dtype) ──[cast]──→ out_dtype
x2(fp16/bf16/fp32) ──[upcast: astype]──→ x2_up ──[perm_x2 transpose?]──┘

perm_x1=[1,0,2]: (B,M,K) → (M,B,K)
perm_x2=[0,1,2]: 不变; [0,2,1]: transpose_b=True
perm_y=[1,0,2]: (B,M,N) → (M,B,N)
```

**950支持配置（5项）：**

| # | x1 | x2 | x2_fmt | bias | scale | y |
|---|----|----|--------|------|-------|---|
| 1 | FP16 | FP16 | NZ | FP16 | int64 | FP16 |
| 2 | FP16 | FP16 | ND | FP16 | int64 | FP16 |
| 3 | BF16 | BF16 | NZ | BF16 | int64 | BF16 |
| 4 | BF16 | BF16 | ND | BF16 | int64 | BF16 |
| 5 | FP32 | FP32 | ND | FP32 | int64 | FP32 |

---

## 量化模式 (FP16→INT8, scale=uint64/int64)

共 **4** 个950 binary配置。

### 核心公式

```
out_int8 = perm_y( matmul( perm_x1(x1_fp16), perm_x2(x2_fp16) ) × deq_scale ) → cast(int8)
```

**详细步骤:**
```
Step 1: 升精度 — x1,x2: upcast_fp16(arr) = arr.astype(np.float32)
Step 2: transpose (perm_x1, perm_x2)
Step 3: matmul(x1_fp32, x2_fp32) → out_fp32
Step 4: × deq_scale (uint64/int64解包为fp32, 可能做scale_generate高19位掩码)
Step 5: perm_y transpose
Step 6: batch_split_factor reshape处理
Step 7: cast(int8)
```

**流程图:**
```
x1(fp16) ──[upcast_fp16: astype→fp32]──→ x1_fp32 ──[perm_x1]──┐
                                                                  ├──[matmul]──→ out_fp32 ──[× deq_scale]──→ ──[perm_y]──→ ──[bsf reshape?]──→ ──[cast→int8]──→ out_int8
x2(fp16) ──[upcast_fp16: astype→fp32]──→ x2_fp32 ──[perm_x2]──┘

scale(uint64/int64) ──[npy加载: 解包为fp32 deq_scale]──→ deq_scale(fp32)
```

**950支持配置（4项）：**

| # | x1 | x2 | x2_fmt | bias | scale | y |
|---|----|----|--------|------|-------|---|
| 1 | FP16 | FP16 | NZ | FP16 | uint64 | INT8 |
| 2 | FP16 | FP16 | ND | FP16 | uint64 | INT8 |
| 3 | FP16 | FP16 | NZ | FP16 | int64 | INT8 |
| 4 | FP16 | FP16 | ND | FP16 | int64 | INT8 |

---

## Format约束

| x2格式 | 支持的x2 dtype |
|---|---|
| ND | FP16, BF16, FP32 |
| FRACTAL_NZ | FP16, BF16 (FP32不支持NZ) |

> **950特殊:** scale非空 → batch_split_factor必须为1; 仅支持FP16→INT8类型推导