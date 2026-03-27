---
name: torch-library-conversion
description: "Convert CANN separated architecture operators (built-in) to torch.library framework with triple-angle kernel invocation. Use when: (1) migrating operators from matmul/{operator} to examples/torch_library/{operator}, (2) converting op_host/op_tiling to PureTilingBaseClass, (3) creating {operator}_custom.cpp with TORCH_LIBRARY registration, (4) generating CMakeLists.txt for torch_npu integration."
---

# Torch Library Conversion

Convert CANN separated architecture operators (built-in) to torch.library framework with `<<<` kernel invocation.

## Overview

This skill guides the conversion of Ascend C operators from the traditional separated architecture (`matmul/{operator}/op_host/op_tiling`) to the torch.library framework (`examples/torch_library/{operator}`) enabling `<<<` kernel invocation. The conversion removes `gert::TilingContext` dependencies, creates `PureTilingBaseClass`, and registers operators via `TORCH_LIBRARY`.

## Workflow Decision Tree

```
Start
  │
  ├─ Does operator exist in matmul/{operator}?
  │   ├─ Yes → Proceed to Step 1
  │   └─ No  → Exit: "Operator not found"
  │
  ├─ Is this a new conversion or iteration?
  │   ├─ New conversion → Full workflow (Steps 1-6)
  │   └─ Iteration → Skip to relevant step
  │
  └─ Target hardware?
      ├─ 910B (Atlas A2) → Use `dav-2201` in CMakeLists.txt
      └─ 950 (Atlas A5)  → Use `dav-3510` in CMakeLists.txt
```

## Step 1: Analyze Source Operator

1. Identify operator structure in `matmul/{operator}/`
2. List files in `op_host/op_tiling/`, `op_kernel/`, `op_api/`
3. Document input/output tensors and attributes
4. Check for special dependencies (custom CompileInfo, platform features)

**Key files to examine:**
- `*_tiling_base.h/cpp` - Inheritance chain and context usage
- `*_basic_tiling.h/cpp` - Core tiling logic
- `*_kernel_tiling_data.h` - TilingData structure
- `op_kernel/*.h` - Kernel implementation

## Step 2: Create Target Directory

```bash
mkdir -p examples/torch_library/{operator}/op_tiling
```

## Step 3: Generate PureTilingBaseClass

Create `op_tiling/tiling_base.h` with:
- `PureTensor` struct (replaces `gert::StorageShape`)
- `AiCoreParams` in `Ops::NN::PureOptiling` namespace
- `PureTilingBaseClass` base class (no context dependency)

See [references/conversion_guide.md](references/conversion_guide.md) §2.1 for template.

## Step 4: Convert Tiling Files

For each file in `op_host/op_tiling/`:

| File | Action | Key Changes |
|------|--------|-------------|
| `*_tiling_base.h/cpp` | Copy & modify | Change inheritance to `PureTilingBaseClass`, remove context methods |
| `*_basic_tiling.h/cpp` | Copy & modify | Simplify constructors, remove context member |
| `*_tiling.h/cpp` | Copy & modify | Return `bool` instead of `ge::graphStatus` |
| `*_tiling_cache.h/cpp` | Copy & modify | Update namespace to `Ops::NN::PureOptiling` |
| `*_compile_info.h` | Copy unchanged | - |
| `platform_util.h/cpp` | Copy unchanged | - |

**Critical transformations:**
- Replace `context_->GetInputShape(idx)` with `inTensors[idx].tShape`
- Replace `context_->GetAttrs()->GetAttrPointer<T>(idx)` with `qbmmAttr.xxx`
- Replace `ge::graphStatus` returns with `bool`
- Remove `CheckContext()`, `CheckDtype()`, `CheckShape()` methods

Detailed change list: [references/conversion_guide.md](references/conversion_guide.md) §2.2-2.5

## Step 5: Create {operator}_custom.cpp

1. Include original kernel headers from `matmul/{operator}/op_kernel/`
2. Include local tiling headers from `op_tiling/`
3. Define `__global__ __aicore__` kernel function
4. Implement `ascendc_ops::{operator}()` entry point:
   - Construct `PureTensor` vector from input tensors
   - Execute `DoTiling(inTensors)`
   - Launch kernel with `<<<numBlocks, nullptr, aclStream>>>`
5. Register with `TORCH_LIBRARY` and `TORCH_LIBRARY_IMPL`

Template: [references/conversion_guide.md](references/conversion_guide.md) §2.6

## Step 6: Configure CMakeLists.txt

1. Set `ASC` language for `.cpp` files
2. Include ops-nn root directory (`../../../`)
3. Link required libraries: `torch_npu`, `tiling_api`, `register`, `platform`
4. Set NPU architecture flag (`--npu-arch=dav-2201` for 910B)

Template: [references/conversion_guide.md](references/conversion_guide.md) §2.7

## Step 7: Build and Test

```bash
cd examples/torch_library/{operator}
mkdir -p build && cd build
cmake .. && make -j 15
cd ..
python3 -c "
import torch, torch_npu, sys; sys.path.append('./build')
import ascendc_ops
# Test with sample tensors
"
```

## Resources

- **Detailed conversion guide**: [references/conversion_guide.md](references/conversion_guide.md)
- **Original operator**: `matmul/{operator}/`
- **Reference implementation**: `examples/torch_library/quant_batch_matmul_v3/`


