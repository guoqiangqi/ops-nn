# transpose_quant_batch_mat_mul torch 接口验证工作流

本文档记录对 `transpose_quant_batch_mat_mul` 算子 torch_extension 接口的验证流程，可作为新增/修改算子后的回归参考。

## 前置条件

- 已 source CANN 环境变量：`source <cann_path>/set_env.sh`
- Python >= 3.8，已安装 `torch`、`torch_npu`、`ninja`、`build`
- `setuptools < 81`（torch_npu 依赖 `pkg_resources`，81+ 已移除）
- NPU 设备可用（`torch.npu.is_available() == True`）

```sh
pip install "setuptools<81" ninja build
```

## 步骤 1：构建 wheel 包

在仓库根目录执行 `build.sh`，使用 `--torch_extension` 构建 torch_extension wheel。

### 整包（包含所有算子）

```sh
bash build.sh --torch_extension
```

### 单算子包（仅 transpose_quant_batch_mat_mul）

```sh
bash build.sh --torch_extension --ops=transpose_quant_batch_mat_mul
```

构建产物输出到 `build_out/` 目录：

- 整包：`build_out/cann_ops_nn-1.0.0-*.whl`
- 单算子包：`build_out/cann_ops_nn_custom-1.0.0-*.whl`

> **注意：** 整包安装到 `cann_ops_nn/` 目录；单算子包安装到 `cann_ops_nn_custom/` 目录，两者可共存。单算子包通过 entry point 注册，优先级高于整包。

## 步骤 2：安装 wheel 包

```sh
# 安装整包
pip install --no-deps build_out/cann_ops_nn-1.0.0-*.whl

# 或安装单算子包
pip install --no-deps build_out/cann_ops_nn_custom-1.0.0-*.whl
```

如需替换已安装版本，加 `--force-reinstall`：

```sh
pip install --force-reinstall --no-deps build_out/cann_ops_nn-1.0.0-*.whl
```

## 步骤 3：验证导入与 schema 注册

```python
import torch
import torch_npu
import cann_ops_nn

# 方式一：通过 cann_ops_nn 模块属性访问
assert hasattr(cann_ops_nn, 'transpose_quant_batch_mat_mul')

# 方式二：通过 torch.ops 命名空间访问
assert hasattr(torch.ops.cann_ops_nn, 'transpose_quant_batch_mat_mul')
```

## 步骤 4：验证 Meta kernel（形状/类型推导）

Meta kernel 在不访问 NPU 硬件的情况下验证输出 shape 和 dtype 推导逻辑。使用 `device="meta"` 张量调用算子。

### MXFP8 基本场景

```python
import torch, torch_npu, cann_ops_nn

M, K, N, B = 32, 512, 128, 16
x1 = torch.empty(M, B, K, dtype=torch.float8_e4m3fn, device="meta")
x2 = torch.empty(B, K, N, dtype=torch.float8_e4m3fn, device="meta")

# dtype=27 → bfloat16 输出
out = torch.ops.cann_ops_nn.transpose_quant_batch_mat_mul(x1, x2, dtype=27)
assert out.shape == torch.Size([M, B, N])   # (32, 16, 128)
assert out.dtype == torch.bfloat16

# dtype=1 → float16 输出
out_fp16 = torch.ops.cann_ops_nn.transpose_quant_batch_mat_mul(x1, x2, dtype=1)
assert out_fp16.dtype == torch.float16
```

### 非 MX dtype 拒绝

```python
try:
    x_bad = torch.empty(M, B, K, dtype=torch.float16, device="meta")
    torch.ops.cann_ops_nn.transpose_quant_batch_mat_mul(x_bad, x_bad, dtype=27)
    assert False, "should raise"
except NotImplementedError:
    pass  # 正确拒绝
```

### batch_split_factor

```python
out_bsf = torch.ops.cann_ops_nn.transpose_quant_batch_mat_mul(
    x1, x2, dtype=27, batch_split_factor=2
)
assert out_bsf.shape == torch.Size([2, M, B * N // 2])
```

### perm_x2=[0,2,1] 转置

```python
x2_t = torch.empty(B, N, K, dtype=torch.float8_e4m3fn, device="meta")
out_t = torch.ops.cann_ops_nn.transpose_quant_batch_mat_mul(
    x1, x2_t, dtype=27, perm_x2=[0, 2, 1]
)
assert out_t.shape == torch.Size([M, B, N])
```

### FakeTensor 模式

```python
from torch._subclasses.fake_tensor import FakeTensorMode
with FakeTensorMode():
    x1_f = torch.empty(M, B, K, dtype=torch.float8_e4m3fn)
    x2_f = torch.empty(B, K, N, dtype=torch.float8_e4m3fn)
    out_f = torch.ops.cann_ops_nn.transpose_quant_batch_mat_mul(x1_f, x2_f, dtype=27)
    assert out_f.shape == torch.Size([M, B, N])
```

## 步骤 5：验证 NPU 执行

> 需要支持的 SoC 版本（Ascend 950PR/950DT）。

```python
import torch, torch_npu, cann_ops_nn

M, K, N, B = 32, 512, 128, 16

x1 = torch.randn(M, B, K, dtype=torch.float16).to(torch.float8_e4m3fn).npu()
x2 = torch.randn(B, K, N, dtype=torch.float16).to(torch.float8_e4m3fn).npu()

# MX e8m0 scale: shape (M, B, K/64, 2) 和 (B, K/64, N, 2)
x1_scale = torch.ones(M, B, K // 64, 2, dtype=torch.uint8).npu()
x2_scale = torch.ones(B, K // 64, N, 2, dtype=torch.uint8).npu()

# ACL dtype 常量（通过 torch_npu 属性获取）
fp8_acl = torch_npu.float8_e4m3fn       # ACL_FLOAT8_E4M3FN
e8m0_acl = torch_npu.float8_e8m0         # ACL_FLOAT8_E8M0

out = cann_ops_nn.transpose_quant_batch_mat_mul(
    x1, x2, dtype=27,
    x1_scale=x1_scale, x2_scale=x2_scale,
    x1_dtype=fp8_acl, x2_dtype=fp8_acl,
    x1_scale_dtype=e8m0_acl, x2_scale_dtype=e8m0_acl,
    group_sizes=[0, 0, 32],
)
print(out.shape, out.dtype)  # torch.Size([32, 16, 128]) torch.bfloat16
```

## 已知问题与修复记录

### Meta kernel FP4 检测 bug（已修复）

**现象：** 当 `torch_npu.float4_e2m1fn_x2` 不存在时，`_FP4_E2M1_ACL` 为 `None`。Meta kernel 中 `x1_dtype == _FP4_E2M1_ACL` 变成 `None == None → True`，导致 FP8 输入被错误标记为 FP4，n_dim 被翻倍（输出 `[32, 16, 256]` 而非 `[32, 16, 128]`）。

**修复：** 新增 `_is_fp4_acl()` 辅助函数，显式检查 `_FP4_E2M1_ACL is not None` 后再比较：

```python
def _is_fp4_acl(acl_dtype):
    return _FP4_E2M1_ACL is not None and acl_dtype == _FP4_E2M1_ACL
```

**影响文件：** `matmul/transpose_quant_batch_mat_mul/torch_extension/transpose_quant_batch_mat_mul.py`

## 验证矩阵

| 验证项 | 方法 | 状态 |
|--------|------|------|
| wheel 构建 | `bash build.sh --torch_extension` | PASS |
| wheel 安装 | `pip install` | PASS |
| 导入与 schema | `hasattr(cann_ops_nn, 'transpose_quant_batch_mat_mul')` | PASS |
| Meta: MXFP8 基本 shape | `device="meta"` 张量调用 | PASS（修复后） |
| Meta: dtype=1 float16 | `dtype=1` | PASS |
| Meta: 非 MX dtype 拒绝 | float16 输入应抛 NotImplementedError | PASS |
| Meta: batch_split_factor | `batch_split_factor=2` | PASS |
| Meta: perm_x2=[0,2,1] | 转置 x2 | PASS |
| FakeTensor 兼容 | `FakeTensorMode()` | PASS |
| NPU 执行 | MXFP8 + e8m0 scale | BLOCKED（SoC 不支持） |
