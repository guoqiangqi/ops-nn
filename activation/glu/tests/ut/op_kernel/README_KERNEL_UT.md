# GLU Kernel UT - README

## Problem
The original UT (`test_glu_kernel.cpp`) depends on `aclrtlaunch_glu.h`, which is generated only after compiling the full operator project. This creates a circular dependency.

## Solution
Use Kernel direct launch approach with ASC compilation, similar to the `kernel_ut_950` reference implementation.

## Implementation Approach

### Option 1: ASC File Compilation (Recommended)
Create a standalone ASC file that includes the kernel implementation and test harness:

```bash
# File structure
tests/ut/op_kernel/
├── glu_kernel_ut.asc          # Kernel + test code in ASC format
├── CMakeLists.txt              # ASC-aware CMake configuration
└── scripts/
    ├── gen_data.py             # Generate test data
    └── verify_result.py        # Verify results
```

### Option 2: Interface Testing (Current Implementation)
Test the kernel interface and data structures without executing the actual kernel:
- `test_glu_kernel_v2.cpp` - Tests parameter passing, memory allocation, and tiling data structure

## Steps to Create Full Kernel UT

1. **Create ASC file** (`glu_kernel_ut.asc`):
   - Include kernel implementation headers
   - Define kernel entry point with `__global__ __aicore__`
   - Add host-side test harness
   - Use `<<<>>>` syntax for kernel launch

2. **Update CMakeLists.txt**:
   ```cmake
   find_package(ASC REQUIRED)
   project(glu_kernel_ut LANGUAGES ASC CXX)
   add_executable(glu_kernel_ut glu_kernel_ut.asc)
   target_compile_options(glu_kernel_ut PRIVATE
       $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>  # For Ascend950
   )
   ```

3. **Compile and run**:
   ```bash
   mkdir build && cd build
   cmake ..
   make
   ./glu_kernel_ut
   ```

## Reference
See `/mnt/workspace/gitCode/cann/skills/teams/ascendc-ops-dev-team/glu/kernel_ut_950/` for a complete working example.

## Current Status
- `test_glu_kernel_v2.cpp`: Interface testing implementation (no kernel execution)
- Full ASC-based implementation: Requires creating `glu_kernel_ut.asc` file

## Next Steps
To create a full functional Kernel UT:
1. Copy kernel implementation from `op_kernel/glu_single_shape.h`, `glu_small_shape.h`, `glu_big_shape.h`
2. Create `glu_kernel_ut.asc` with embedded kernel classes
3. Add test cases with actual kernel execution
4. Update CMakeLists.txt to use ASC compilation
