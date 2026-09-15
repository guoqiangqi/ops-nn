# in_training_update_v2_package

INTrainingUpdateV2 broadcast operator: `y = x * scale + bias` with N-dimensional broadcasting support. This package serves as the **canonical template** for operators requiring advanced features (broadcasting, ASCENDC_TPL rank dispatch, FP16 cast path).

## Directory Structure

```
in_training_update_v2_package/
├── CMakeLists.txt          # Top-level build: compiles host so, runs op_build, packages kernel
├── op_host/                # Host-side operator registration & tiling
│   ├── in_training_update_v2_def.cpp              # OP_ADD(INTrainingUpdateV2): I/O signature, dtype, AICore config
│   ├── in_training_update_v2_infershape.cpp       # IMPL_OP_INFERSHAPE: broadcast shape inference
│   └── arch35/                            # dav-3510 (Ascend950) specific
│       ├── in_training_update_v2_tiling_arch35.h   # TilingFunc declaration
│       └── in_training_update_v2_tiling_arch35.cpp # TilingFunc impl: split axis, multicore, NDDMA setup
├── op_kernel/              # Device-side Ascend C kernel
│   ├── in_training_update_v2_apt.cpp              # Kernel entry (__global__ __aicore__, rank dispatch)
│   └── arch35/                            # dav-3510 (Ascend950) specific
│       ├── in_training_update_v2_tiling_struct.h   # TilingData<kRank>: shapes, strides, split, multicore
│       ├── in_training_update_v2_kernel.h          # Kernel class: FP32 & Cast paths, NDDMA, broadcast
│       └── in_training_update_v2_struct.h          # ASCENDC_TPL: RANK=4/8 dispatch macros
├── op_api/                 # ACLNN public API layer
│   ├── aclnn_in_training_update_v2.h              # Public header: aclnnInTrainingUpdateV2, workspace query
│   ├── aclnn_in_training_update_v2.cpp            # L2 API impl: param check, dtype dispatch, executor launch
│   └── in_training_update_v2.cpp                  # L0 operator impl: l0op::INTrainingUpdateV2
├── op_graph/               # Graph Engine (GE) IR registration
│   ├── in_training_update_v2_proto.h              # REG_OP(INTrainingUpdateV2): INPUT/OUTPUT declarations
│   ├── in_training_update_v2_proto.cc             # Namespace stub for proto
│   └── in_training_update_v2_graph_infer.cpp      # IMPL_OP(InferDataType): broadcast dtype inference
└── tests/                  # Integration tests
    ├── tiling/   # TilingFunc unit test (no device needed)
    ├── geir/     # GE graph compile + execute test
    ├── aclnn/    # End-to-end ACLNN API test
    ├── torch/    # Three-file Torch test template
    └── tensorflow/ # Three-file TensorFlow test template
```

`tests/torch/` registers the custom ACLNN API through a temporary Torch adapter.
`tests/tensorflow/` is a copy-and-adapt template; replace its verified-API sentinel,
or remove that directory when the operator has no corresponding TensorFlow API.

## Key Conventions for Agents

### arch35 Directory (`op_host/arch35/`, `op_kernel/arch35/`)

`arch35` = NpuArch `dav-3510` = SoC `Ascend950`. All arch-specific code goes under `arch35/`:

| Directory | Purpose | Files |
|---|---|---|
| `op_host/arch35/` | Tiling (host-side) | `*_tiling_arch35.h`, `*_tiling_arch35.cpp` |
| `op_kernel/arch35/` | Kernel (device-side) | `*_tiling_struct.h`, `*_kernel.h`, `*_struct.h` |

Arch-agnostic files stay at the root:
- `op_host/*_def.cpp`, `op_host/*_infershape.cpp`
- `op_kernel/*_apt.cpp` (kernel entry point — `KERNEL_FILE` in CMakeLists.txt)

### File Naming Convention

| Layer | Pattern | Example |
|---|---|---|
| Host def | `{snake}_def.cpp` | `in_training_update_v2_def.cpp` |
| Host infershape | `{snake}_infershape.cpp` | `in_training_update_v2_infershape.cpp` |
| Host tiling (arch35) | `arch35/{snake}_tiling_arch35.{h,cpp}` | `arch35/in_training_update_v2_tiling_arch35.cpp` |
| Kernel entry | `{snake}_apt.cpp` | `in_training_update_v2_apt.cpp` |
| Kernel class (arch35) | `arch35/{snake}_kernel.h` | `arch35/in_training_update_v2_kernel.h` |
| Tiling struct (arch35) | `arch35/{snake}_tiling_struct.h` | `arch35/in_training_update_v2_tiling_struct.h` |
| TPL struct (arch35) | `arch35/{snake}_struct.h` | `arch35/in_training_update_v2_struct.h` |
| API | `aclnn_{snake}.{h,cpp}`, `{snake}.cpp` | `aclnn_in_training_update_v2.cpp`, `in_training_update_v2.cpp` |
| Graph | `{snake}_proto.{h,cc}`, `{snake}_graph_infer.cpp` | `in_training_update_v2_proto.cc`, `in_training_update_v2_graph_infer.cpp` |

### Features Beyond a Minimal Elementwise Template

This package demonstrates features beyond the minimal template:

| Feature | How It's Done |
|---|---|
| **Broadcast support** | `INTrainingUpdateV2TilingData<kRank>` carries per-input shapes & strides; NDDMA multi-dim copy in kernel handles broadcast dimensions |
| **ASCENDC_TPL dispatch** | `in_training_update_v2_struct.h` declares `RANK=4/8` template parameters; `in_training_update_v2_apt.cpp` dispatches at runtime via `if constexpr (RANK == 4)` |
| **FP16 precision** | `INTrainingUpdateV2Kernel::ProcessWithCast()` casts FP16→FP32 before compute, casts back for output |
| **Multicore distribution** | `GetCoreRange()` in kernel distributes tiles across cores; `MultiCoreResult` in tiling data |
| **Reg API (MulAddDst)** | `INTrainingUpdateV2MulAddVF()` uses `AscendC::Reg::LoadAlign/MulAddDst/StoreAlign` for fused multiply-add |

### CMakeLists.txt Key Points

- `host_tiling_srcs` includes `op_host/arch35/*_tiling_arch35.cpp`
- `KERNEL_FILE` points to the root-level `*_apt.cpp` (not files under `arch35/`)
- `KERNEL_DIR` is `op_kernel` (the Ascend C compiler resolves `arch35/` includes from there)
- `-DBUILD_SOC_VERSION=Ascend950` and `-DOP_TILING_LIB` are required for tiling compilation
