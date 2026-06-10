# DualLevelQuantBatchMatmul Golden计算方法 — Ascend 950专用版

> 本文档仅列出 **Ascend 950 (DAV_3510)** 平台支持的输入组合，
> 基于 `DualLevelQuantBatchMatmul` 算子的二级量化（MXFP4）矩阵乘计算逻辑，
> 给出完整计算流程和公式。

---

## Ascend 950平台特性

| 特性 | 说明 |
|---|---|
| 内部代号 | DAV_3510 |
| 量化模式 | 二级量化 MXFP4 |
| level0GroupSize | 固定512（一级量化分组大小） |
| level1GroupSize | 固定32（二级量化分组大小） |
| x1格式 | ND，不支持转置（transposeX1=false） |
| x2格式 | FRACTAL_NZ，仅支持转置（transposeX2=true） |
| 接口 | aclnnDualLevelQuantMatmulWeightNz |

---

## 各dtype升精度方法汇总

> dtype来源优先级 **en_dtypes > ml_dtypes > numpy**。

| 原始dtype | 升精度目标 | 存储解码 | 升精度(astype) |
|---|---|---|---|
| float4_e2m1 (fp4) | float32 | `unpack_4bits(packed, en_dtypes.float4_e2m1)` | `.astype(np.float32)` |
| float8_e8m0 (MX scale) | float32 | 不需要 | `.astype(np.float32)` |
| float (fp32) | float32 | 不需要 | 直接使用 |
| float16 | float32 | 不需要 | `.astype(np.float32)` |
| bfloat16 | float32 | 不需要 | `.astype(np.float32)` |

### 公共函数

```python
import numpy as np
import ml_dtypes
import en_dtypes

def unpack_4bits(src, dst_dtype):
    shift = np.array([0, 4], dtype=np.uint8)
    return np.bitwise_and(src.reshape([-1, 1]) >> shift, 0b00001111).view(dst_dtype).reshape([-1])

def upcast_fp4(packed):
    """将打包的fp4(uint8每字节含2个fp4)解包并升精度到float32"""
    return unpack_4bits(packed, en_dtypes.float4_e2m1).astype(np.float32)

def upcast_mx_scale(arr):
    """将float8_e8m0(MX scale)升精度到float32"""
    return arr.astype(np.float32)

def upcast_fp16(arr):
    return arr.astype(np.float32)

def upcast_bf16(arr):
    return arr.astype(np.float32)

def repeat_scale(scale, group_size, axis):
    """沿指定axis将scale重复group_size次，用于与输入矩阵对齐"""
    return np.repeat(scale, group_size, axis=axis)
```

---

## 二级量化 MXFP4 模式

共 **1** 个950配置。

### 核心公式

```
out = Σ_{level0_group} (x1Level0Scale × x2Level0Scale) ·
      [Σ_{level1_group} (x1Level1Scale × x1_block) @ (x2Level1Scale × x2_block)^T]
      + bias
```

展开为：

```
对K轴按level0GroupSize=512分组，每组内再按level1GroupSize=32分16个子组：

out[m,n] = bias[n] + Σ_{l0=0}^{K/512-1} (x1L0Scale[m,l0] × x2L0Scale[l0,n]) ×
           Σ_{l1=0}^{15} Σ_{k=l0*512+l1*32}^{l0*512+l1*32+31}
           (x1L1Scale[m,l1,:] × x1[m,k]) × (x2L1Scale[n,l1,:] × x2[n,k])
```

### 详细步骤

```
Step 1: 升精度
  x1(fp4_packed): upcast_fp4(packed) → (M, K) float32
  x2(fp4_packed): upcast_fp4(packed) → (N, K) float32
    注意: x2输入为INT8格式存储(每字节含2个fp4)，需先解包再升精度
  x1Level0Scale(fp32): 直接使用 → (M, K/512) float32
  x2Level0Scale(fp32): 直接使用 → (K/512, N) float32
  x1Level1Scale(fp8_e8m0): upcast_mx_scale → (M, K/32/2, 2) float32
  x2Level1Scale(fp8_e8m0): upcast_mx_scale → (N, K/32/2, 2) float32
  bias(fp32): 直接使用 → (N) float32

Step 2: Level1 反量化（二级scale × 输入数据）
  K轴按level1GroupSize=32分组，每组对应一个level1 scale

  x1_level1_dq[m, l1_idx*32 : (l1_idx+1)*32] =
    x1[m, l1_idx*32 : (l1_idx+1)*32] × x1Level1Scale_fp32[m, l1_idx//2, l1_idx%2]

  x2_level1_dq[n, l1_idx*32 : (l1_idx+1)*32] =
    x2[n, l1_idx*32 : (l1_idx+1)*32] × x2Level1Scale_fp32[n, l1_idx//2, l1_idx%2]

  注意: x1Level1Scale shape为(M, K/32/2, 2)，
        最后2维的含义是2个fp8_e8m0打包成1个fp16存储，
        第j个level1 group对应的scale索引为 [l1_idx//2, l1_idx%2]

Step 3: Level1 反量化后的部分矩阵乘
  对每个level0 group内的16个level1 group，计算部分matmul并累加：

  partial[m, n] = Σ_{l1=0}^{15} (x1_level1_dq_block) @ (x2_level1_dq_block)^T

  即: partial = Σ_{l1} (x1L1Scale × x1_block) @ (x2L1Scale × x2_block)^T

Step 4: Level0 反量化（一级scale × 部分结果）
  level0_scale_mul = x1Level0Scale[:, l0_idx] × x2Level0Scale[l0_idx, :]
    shape: (M,) × (N,) → 广播为 (M, N)

  c_fp32 += level0_scale_mul × partial

Step 5: 偏置累加
  c_fp32 += bias  (bias广播到(M, N)，每行共享同一组bias值)

Step 6: 输出类型转换
  out = cast(c_fp32, out_dtype)  # out_dtype ∈ {float16, bfloat16}
```

### 流程图

```
                              ┌── Level1 反量化 ──────────────────────────────────────────────┐
                              │                                                                │
x1(fp4) ──[upcast_fp4]──→ x1_fp32(M,K) ──[× x1L1Scale_br]──→ x1_level1_dq(M,K) ──┐        │
                                                                                       │        │
x1Level1Scale(fp8_e8m0) ──[upcast_mx_scale]──→ fp32(M,K/32/2,2) ──[broadcast]──→ x1L1Scale_br  │        │
                                                                                       │        │
x2(fp4) ──[upcast_fp4]──→ x2_fp32(N,K) ──[× x2L1Scale_br]──→ x2_level1_dq(N,K) ──┘        │
                                                                                       │        │
x2Level1Scale(fp8_e8m0) ──[upcast_mx_scale]──→ fp32(N,K/32/2,2) ──[broadcast]──→ x2L1Scale_br  │        │
                                                                                       │        │
                              └── Level1 matmul ────────────────────────────────────────────────┘
                              │                                                                │
                              │   x1_level1_dq ──[matmul按level1分组累加]──×── x2_level1_dq^T ──→ partial(M,N)    │
                              │                                                                │
                              └── Level0 反量化 ─────────────────────────────────────────────────┘
                              │                                                                │
                              │   partial(M,N) ──[× (x1L0Scale × x2L0Scale)]──→ level0_result ──→ Σ累加 ──→ c_fp32  │
                              │                                                                │
x1Level0Scale(fp32) ──→ (M, K/512) ──[取第l0组]──→ x1L0Scale_vec(M,1) ──┐                  │
                                                                           ├─[外积]──→ level0_scale_mul(M,N) │
x2Level0Scale(fp32) ──→ (K/512, N) ──[取第l0组]──→ x2L0Scale_vec(1,N) ──┘                  │
                              │                                                                │
                              └── Bias + Cast ──────────────────────────────────────────────────┘
                              │                                                                │
                              │   c_fp32 ──[+ bias?]──→ ──[cast→fp16/bf16]──→ out(M,N)         │
                              │                                                                │
bias(fp32) ──→ (N) ──[broadcast→(M,N)]──→ bias_br                                           │
```

### 等效Python伪代码

```python
def dual_level_quant_batch_matmul_golden(
    x1_packed, x2_packed,          # fp4打包数据(uint8)
    x1_level0_scale,               # fp32, shape (M, K//512)
    x2_level0_scale,               # fp32, shape (K//512, N)
    x1_level1_scale_packed,        # fp8_e8m0, shape (M, K//32//2, 2)
    x2_level1_scale_packed,        # fp8_e8m0, shape (N, K//32//2, 2)
    bias,                           # fp32, shape (N) 或 None
    M, K, N,
    level0_group_size=512,
    level1_group_size=32,
    out_dtype=np.float16           # 或 bfloat16
):
    # Step 1: 升精度
    x1 = upcast_fp4(x1_packed).reshape(M, K)          # (M, K) fp32
    x2 = upcast_fp4(x2_packed).reshape(N, K)          # (N, K) fp32
    x1_l1_scale = upcast_mx_scale(x1_level1_scale_packed)  # (M, K//32//2, 2) fp32
    x2_l1_scale = upcast_mx_scale(x2_level1_scale_packed)  # (N, K//32//2, 2) fp32

    # Step 5: 初始化累加器（含bias）
    if bias is not None:
        out = np.tile(bias, (M, 1)).astype(np.float32)   # (M, N) fp32
    else:
        out = np.zeros((M, N), dtype=np.float32)

    # Step 2-4: 二级反量化 + matmul + 一级反量化
    num_level0_groups = K // level0_group_size
    num_level1_groups_per_l0 = level0_group_size // level1_group_size   # = 16

    for l0_idx in range(num_level0_groups):
        k_l0_start = l0_idx * level0_group_size

        # Level0 scale
        x1_l0_s = x1_level0_scale[:, l0_idx]             # (M,)
        x2_l0_s = x2_level0_scale[l0_idx, :]             # (N,)
        l0_scale_mul = x1_l0_s[:, None] * x2_l0_s[None, :]  # (M, N) 外积

        # Level1 分组累加
        partial = np.zeros((M, N), dtype=np.float32)
        for l1_idx in range(num_level1_groups_per_l0):
            k_start = k_l0_start + l1_idx * level1_group_size
            k_end = k_start + level1_group_size

            # Level1 scale 索引: shape中最后2维为(l1_idx//2, l1_idx%2)
            scale_pair_idx = l1_idx // 2
            scale_inner_idx = l1_idx % 2
            x1_l1_s = x1_l1_scale[:, scale_pair_idx, scale_inner_idx]  # (M,)
            x2_l1_s = x2_l1_scale[:, scale_pair_idx, scale_inner_idx]  # (N,)

            # Level1 反量化: scale × 数据块
            x1_block = x1[:, k_start:k_end]    # (M, level1_group_size)
            x2_block = x2[:, k_start:k_end]    # (N, level1_group_size)
            x1_dq = x1_block * x1_l1_s[:, None]   # (M, level1_group_size)
            x2_dq = x2_block * x2_l1_s[:, None]   # (N, level1_group_size)

            # 部分矩阵乘 (x2已转置)
            partial += x1_dq @ x2_dq.T             # (M, N)

        # Level0 反量化并累加
        out += l0_scale_mul * partial

    # Step 6: 输出类型转换
    if out_dtype == np.float16:
        return out.astype(np.float16)
    else:
        return out.astype(ml_dtypes.bfloat16)
```

---

## 输入Shape与约束汇总

| 输入 | Shape | 数据类型 | 格式 | 约束 |
|---|---|---|---|---|
| x1 | (M, K) | FP4_E2M1 | ND | K必须为偶数，不支持转置 |
| x2 | (N, K) | FP4_E2M1 (输入为INT8) | FRACTAL_NZ | 仅支持转置 |
| x1Level0Scale | (M, K/512) | FP32 | ND | 连续 |
| x1Level1Scale | (M, K/32/2, 2) | FP8_E8M0 | NCL | 连续 |
| x2Level0Scale | (K/512, N) | FP32 | ND | 连续 |
| x2Level1Scale | (N, K/32/2, 2) | FP8_E8M0 | NCL | 连续 |
| bias | (N) | FP32 | ND | 可选，连续 |
| out | (M, N) | FP16 / BF16 | ND | 连续 |

### Shape关系约束

```
x1:          (M, K)
x2:          (N, K)        → transposeX2=true，实际做 x1 @ x2^T
x1L0Scale:   (M, K/512)
x2L0Scale:   (K/512, N)
x1L1Scale:   (M, K/32/2, 2)   → 2表示2个fp8_e8m0打包为1个fp16存储
x2L1Scale:   (N, K/32/2, 2)
bias:        (N)
out:         (M, N)
```

**关键:** K必须满足 `K % 512 == 0`（因level0GroupSize固定512），
且 `K % 32 == 0`（因level1GroupSize固定32），二者等价。

---

## 硬件精度行为说明

| 环节 | 硬件行为 | Golden模拟 |
|---|---|---|
| Level1反量化 | Cube核L0层 LoadData 指令融合 fp8_e8m0 scale × fp4 数据 | fp32乘法（先upcast再逐元素乘） |
| Level1 matmul | Cube核 Mmad 指令，输入为融合反量化后的数据 | fp32矩阵乘 |
| Level0反量化 | Vector核 MulAdd 指令: c_fp32 += c_tmp × (x1L0 × x2L0) | fp32乘加 |
| Bias初始化 | Vector核 InitUb 将bias广播到(M,N) | np.tile(bias, (M,1)) |
| 输出转换 | Vector核 Cast fp32 → fp16/bf16 | astype(out_dtype) |
| L0C输出 | Cube核 Fixpipe 指令将L0C搬到UB，splitM为2路 | 不需要特殊模拟 |

---

## 950支持配置

| # | x1 | x2 | x2_fmt | x1L0Scale | x1L1Scale | x2L0Scale | x2L1Scale | bias | y | transposeX1 | transposeX2 | level0GroupSize | level1GroupSize |
|---|----|----|--------|-----------|-----------|-----------|-----------|------|---|-------------|-------------|-----------------|-----------------|
| 1 | fp4_e2m1 | fp4_e2m1(int8输入) | FRACTAL_NZ | fp32 | fp8_e8m0 | fp32 | fp8_e8m0 | fp32(可选) | fp16/bf16 | false | true | 512 | 32 |

---

## x2数据格式说明

x2在接口中以 **INT8** 类型输入（FRACTAL_NZ格式），每个int8字节包含2个fp4_e2m1值。
算子内部通过 `InputPreProcess` 将x2的dtype从INT8转换为FP4_E2M1，同时调整viewShape和stride：

- **非转置时（不适用，本算子仅支持转置）**: viewShape最后一维 × 2，stride倒数第二维 × 2
- **转置时**: viewShape倒数第二维 × 2，stride最后一维 × 2
- **NZ格式**: storageShape最后一维 × 2

Golden计算时，x2应先解包为fp4再升精度为fp32，shape为(N, K)。

---

## 典型用例参数

参考示例代码中的参数：

```
M = 256, K = 1024, N = 512
level0GroupSize = 512
level1GroupSize = 32
transposeX1 = false
transposeX2 = true

x1Shape           = (256, 1024)           → fp4, ND
x2Shape            = (512, 512)           → int8输入(N, K/2), NZ; 解包后fp4为(N, 1024)
x1Level0ScaleShape = (256, 2)             → fp32, ND
x1Level1ScaleShape = (256, 16, 2)         → fp8_e8m0, NCL
x2Level0ScaleShape = (2, 512)             → fp32, ND
x2Level1ScaleShape = (512, 16, 2)         → fp8_e8m0, NCL
biasShape          = (512)                 → fp32, ND
outShape           = (256, 512)            → fp16/bf16, ND
```