# swiglu_group_grad Torch Extension

This directory provides a self-contained torch integration for the `swiglu_group_grad` operator, following the
cann-recipes-infer pattern. All torch integration code lives within the operator's own repository, with no
dependency on op-plugin.

## Directory Structure

```
torch_ops_extension/
├── setup.py                              # Python build system (NpuExtension)
├── build_and_install.sh                  # One-command build script
├── README.md                             # This file
└── custom_ops/
    ├── __init__.py                       # Auto-import + torch_npu mount
    ├── csrc/                             # C++ implementation
    │   ├── ops_common.h                  # Shared infrastructure (copied from cann-recipes-infer)
    │   ├── ops_common.cpp                # Shared helpers
    │   ├── ops_def_registration.cpp      # TORCH_LIBRARY schema definition
    │   └── npu_swiglu_group_grad.cpp     # NPU + Meta implementations
    └── converter/                         # GE Converter (torchair graph mode)
        ├── __init__.py                   # Auto-discovery
        └── swiglu_group_backward.py      # GE IR → SwigluGroupGrad
```

## Prerequisites

- Python >= 3.8
- PyTorch >= 2.6
- torch_npu (matching PyTorch version)
- torchair (for graph mode)
- ops-nn operator package (must be installed, provides `aclnnSwigluGroupGrad` symbol)

## Build and Install

```bash
cd quant/swiglu_group_grad/torch_ops_extension
bash build_and_install.sh
```

Alternatively, incremental build without install:

```bash
export USE_NINJA=1
python3 setup.py build_ext
```

## Usage

```python
import torch
import custom_ops  # Registers torch.ops.custom.swiglu_group_backward + GE converter

# Eager mode
grad_y = torch.randn(32, 128, device='npu', dtype=torch.bfloat16)
x = torch.randn(32, 256, device='npu', dtype=torch.bfloat16)

grad_x, grad_weight = torch.ops.custom.swiglu_group_backward(
    grad_y, x, clamp_limit=7.0)

# Also available via torch_npu
grad_x, grad_weight = torch_npu.swiglu_group_backward(
    grad_y, x, weight=None, y_origin=None, clamp_limit=7.0)

# Graph mode (torchair backend)
import torchair

@torch.compile(backend="torchair")
def fn(grad_y, x):
    return torch.ops.custom.swiglu_group_backward(grad_y, x, clamp_limit=7.0)

grad_x, grad_weight = fn(grad_y, x)
torch.npu.synchronize()
```

## API Reference

```
torch.ops.custom.swiglu_group_backward(
    grad_y: Tensor,                    # (T, H), BF16/FP16/FP32
    x: Tensor,                         # (T, 2H), same dtype as grad_y
    *,
    weight: Optional[Tensor] = None,   # (T, 1), FP32, MoE routing weights
    y_origin: Optional[Tensor] = None, # (T, H), same dtype as grad_y
    group_index: Optional[Tensor] = None, # (G,), INT64
    clamp_limit: float = 0.0,          # clip threshold, 0 = no clamp
) -> (grad_x: Tensor, grad_weight: Optional[Tensor])
```

Returns:
- `grad_x`: Tensor of shape (T, 2H), same dtype as grad_y
- `grad_weight`: Optional Tensor of shape (T, 1), FP32 (only when weight is provided)

## How It Works

1. **C++ extension** (`custom_ops/csrc/npu_swiglu_group_grad.cpp`):
   - Implements NPU dispatch via `EXEC_NPU_CMD_V1(aclnnSwigluGroupGrad, ...)`
   - Implements Meta symbolic shape/dtype inference

2. **Schema registration** (`custom_ops/csrc/ops_def_registration.cpp`):
   - Uses `TORCH_LIBRARY(custom, m)` to define the op schema
   - Schema follows PyTorch custom op convention

3. **Python wrapper** (`custom_ops/__init__.py`):
    - Imports compiled `.so` library
    - Mounts to `torch.ops.custom.swiglu_group_backward`
    - Also mounts to `torch_npu.swiglu_group_backward`

4. **GE Converter** (`custom_ops/converter/swiglu_group_backward.py`):
    - Registered via torchair's auto-discovery
    - Maps to GE IR `SwigluGroupGrad` (defined in `op_graph/swiglu_group_grad_proto.h`)

## Troubleshooting

- **Import error**: Ensure `custom_ops` package is installed (`pip show custom_ops`).
- **Symbol not found** (`aclnnSwigluGroupGrad`): Ensure ops-nn operator package is installed and in `LD_LIBRARY_PATH`.
- **Graph mode not working**: Ensure torchair is installed and `import custom_ops` is called before `torch.compile`.
- **Meta dispatch missing**: Ensure `torch.ops.custom.swiglu_group_backward` is available (check `dir(torch.ops.custom)`).

## Comparison with Other Integration Patterns

| Aspect | This (cann-recipes-infer pattern) | op-plugin + torchair pattern |
|--------|-----------------------------------|------------------------------|
| Code location | nn 仓 (集中) | 分散在 3 个仓 |
| Dependency | torch + torch_npu | op-plugin 框架 |
| Build complexity | 低 (一条命令) | 高 (多个包) |
| Graph converter | 仓内 | torchair 仓 |
| Auto discovery | 手动导入 | 文件自动发现 |
