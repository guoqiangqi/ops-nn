# QuantMatmulActivationQuant Golden：当前实现说明

## 1. 入口与返回值

当前主入口为：

```python
quant_matmul_activation_quant_golden(
    x1,
    x2,
    bias=None,
    x1_scale=None,
    x2_scale=None,
    transpose_x1=False,
    transpose_x2=False,
    group_size=0,
    activation_type="gelu_tanh",
    y_dtype=0,
    quant_mode="mx",
    round_mode="rint",
    scale_alg=0,
    dst_type_max=0.0,
) -> tuple[y, y_scale]
```

以下两个名称与主入口是同一个函数对象：

```python
npu_quant_matmul_activation_quant_golden
fusion_golden
```

QMM-only 入口为：

```python
quant_matmul_golden(
    x1,
    x2,
    bias=None,
    x1_scale=None,
    x2_scale=None,
    transpose_x1=False,
    transpose_x2=False,
    group_size=0,
) -> fp32_tensor
```

---

## 2. 当前数据路径

完整融合 golden 的计算路径：

```text
x1 / x2 quantized payload
        │
        ├─ CPU FP32 decode
        │
x1_scale / x2_scale（可选）
        │
        ├─ CPU FP32 decode
        ├─ 按 shape 展开为逐元素 scale
        └─ 与对应 payload 相乘
        │
        ▼
FP32 MatMul
        │
        ├─ optional FP32 bias
        ▼
FP32 activation
        │
        ▼
BF16 rounding
        │
        ▼
Dynamic MX quantization
        │
        ├─ y:       E4M3 [M, N]
        └─ y_scale: E8M0 [M, N/64, 2]
```

缺失 `x1_scale` 或 `x2_scale` 时，对应输入不乘额外 scale，等价于该侧使用单位 scale。

---

## 3. 输入与输出支持范围

### 3.1 Payload：`x1`、`x2`

| 项目 | 当前支持 | 未支持 |
|---|---|---|
| dtype | `torch.float8_e4m3fn` | FP4、HiFLOAT4、HiFLOAT8 |
| dtype | `torch.float8_e5m2`（当前 PyTorch 提供该 dtype 时） | 其他未列出类型 |
| shape | `x1=[M,K]`、`x2=[K,N]` | 非二维输入 |

payload 会先转到 CPU，再转换为 FP32 参与后续计算。

### 3.2 Bias：`bias`

| 项目 | 要求 |
|---|---|
| 可选性 | 可选 |
| dtype | `torch.float32` |
| shape | `[N]` |

### 3.3 输入 Scale：`x1_scale`、`x2_scale`

scale 是可选输入。当前支持：

| dtype | 支持 |
|---|---|
| `torch.float32` | 支持 |
| `torch.bfloat16` | 支持 |
| `torch.float8_e8m0fnu` | 支持 |
| HiFLOAT4_SCALE | 未支持 |

支持两种 shape。

#### Dense scale

```text
x1_scale: [M, K]
x2_scale: [K, N]
```

scale 与 payload 逐元素相乘。

#### Packed scale

```text
x1_scale: [M, K/64, 2]
x2_scale: [K/64, N, 2]
```

含义：

```text
一个物理 K=64 group 中保存两个逻辑 K=32 scale。
```

展开后：

```text
x1_scale: [M, K/64, 2] -> [M, K]
x2_scale: [K/64, N, 2] -> [K, N]
```

因此 packed scale 路径要求 `K % 64 == 0`。

---

## 4. 子算子实现

### 4.1 `quant_matmul_golden`

计算：

```text
x1_fp32 = decode(x1)
x2_fp32 = decode(x2)

if x1_scale is not None:
    x1_fp32 = x1_fp32 * expand(x1_scale)

if x2_scale is not None:
    x2_fp32 = x2_fp32 * expand(x2_scale)

out = x1_fp32 @ x2_fp32

if bias is not None:
    out = out + bias
```

输出 dtype 为 `torch.float32`。

当前 `group_size` 仅为接口兼容保留，不参与 scale 展开；scale 的实际 shape 决定其展开方式。

### 4.2 `activation_golden`

输入为 FP32，输出为 BF16。

| `activation_type` | 当前实现 |
|---|---|
| `gelu_tanh` | `x / (1 + exp(-1.595769121 * (x + 0.044715 * x^3)))` |
| `gelu_erf` | 标准 erf GELU |
| `relu` | `relu(x)` |

`gelu_tanh` 的当前计算公式：

```python
out = x / (
    1.0
    + torch.exp(
        -1.595769121 * (x + 0.044715 * x.pow(3))
    )
)
```

### 4.3 `dynamic_mx_quant_golden`

输入为 BF16 `[M,N]`，输出：

```text
y:       E4M3 [M, N]
y_scale: E8M0 [M, N/64, 2]
```

当前固定：

```text
logical block size = 32
physical group size = 64
```

对每个 K=32 block：

```text
max_abs = max(abs(block))
exponent = floor(log2(max_abs)) - 8
scale = 2^exponent
payload = cast_E4M3(block / scale)
```

零 block 使用 E8M0 指数 `-127`。

---

## 5. 当前 attr 支持

| Attr | 当前支持 | 说明 |
|---|---|---|
| `transpose_x1` | 仅 `False` | `True` 时 scale layout 尚未定义 |
| `transpose_x2` | 仅 `False` | 同上 |
| `group_size` | 接受但忽略 | 由 scale shape 决定展开方式 |
| `activation_type` | `gelu_tanh`、`gelu_erf`、`relu` | 其余报错 |
| `y_dtype` | `0`、`None`、E4M3 | 仅输出 E4M3 |
| `quant_mode` | `mx` | 其余报错 |
| `round_mode` | `rint` | 其余报错 |
| `scale_alg` | `0` | 其余报错 |
| `dst_type_max` | `0.0` | 其余报错 |

未实现的路径会显式抛出 `NotImplementedError`，不猜测其量化语义。

---

## 6. 最小调用示例

```python
import torch

from golden_core_v6_direct_fused import (
    E4M3,
    E8M0,
    quant_matmul_activation_quant_golden,
)

m, k, n = 4, 128, 64
generator = torch.Generator().manual_seed(20260627)

x1 = (torch.randn(m, k, generator=generator) * 4.0).to(E4M3)
x2 = (torch.randn(k, n, generator=generator) * 4.0).to(E4M3)
bias = torch.randn(n, generator=generator)

# 两个 K=32 scale 组成一个 K=64 physical group。
x1_exp = torch.randint(-2, 3, (m, k // 64, 2), generator=generator)
x2_exp = torch.randint(-2, 3, (k // 64, n, 2), generator=generator)

x1_scale = torch.pow(2.0, x1_exp.float()).to(E8M0)
x2_scale = torch.pow(2.0, x2_exp.float()).to(E8M0)

y, y_scale = quant_matmul_activation_quant_golden(
    x1,
    x2,
    bias,
    x1_scale,
    x2_scale,
    False,
    False,
    0,
    "gelu_tanh",
    E4M3,
    "mx",
    "rint",
    0,
    0.0,
)

print(y.shape, y.dtype)             # torch.Size([4, 64]), E4M3
print(y_scale.shape, y_scale.dtype) # torch.Size([4, 1, 2]), E8M0
```

也可将任意一侧 scale 设为 `None`：

```python
y, y_scale = quant_matmul_activation_quant_golden(
    x1,
    x2,
    bias,
    None,
    x2_scale,
)
```

此时 `x1` 不做额外 scale 放大或缩小。
