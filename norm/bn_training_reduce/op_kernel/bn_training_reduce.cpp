// [REF_SAMPLE] BEGIN: original sample kernel entry and compute dispatch (disabled)
#if 0
// =============================================================================
// bn_training_reduce_package/op_kernel/bn_training_reduce_apt.cpp
// =============================================================================
//
// ROLE: Ascend C kernel entry point for BNTrainingReduce.
//   This file contains the __global__ kernel function that runs on the NPU.
//   It is the bridge between the CANN runtime and the kernel implementation:
//
//   1. Receives GM_ADDR pointers for inputs, outputs, workspace, and tiling data
//   2. REGISTER_NONE_TILING: registers with the AICore runtime
//   3. KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY): sets task type to AIV (AI Vector)
//   4. Reads the tiling data via GET_TILING_DATA_WITH_STRUCT(TilingDataN, td, tiling)
//   5. Instantiates BNTrainingReduceKernel<DTYPE_X, RANK> based on RANK template parameter
//   6. Calls kernel.Init() to set up buffers, then kernel.Process() to compute
//
//   The template parameter RANK (4 or 8) is selected by the tiling key at runtime.
//   DTYPE_X is auto-configured by the Ascend C runtime based on input dtype.
//
// CONTENTS:
//   - using TilingData4 = BNTrainingReduceTilingData<4>  (type alias for rank-4 tiling data)
//   - using TilingData8 = BNTrainingReduceTilingData<8>  (type alias for rank-8 tiling data)
//   - template<int RANK> __global__ void bn_training_reduce(...)  (the kernel entry)
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : BNTrainingReduce   — BNTrainingReduceKernel, BNTrainingReduceTilingData
//   snake_case   : bn_training_reduce  — filename, kernel function name
//   UPPER_SNAKE  : BN_TRAINING_REDUCE  — (not directly used)
//
// NAME REPLACEMENT RULES (to create FooBar operator):
//   BNTrainingReduceKernel → FooBarKernel
//   BNTrainingReduceTilingData → FooBarTilingData
//   bn_training_reduce → foo_bar            (kernel function name, filename)
//   bn_training_reduce_apt → foo_bar_apt    (filename, referenced in op_def.cpp's ExtendCfgInfo)
//   TilingData4/TilingData8: rename to match new operator
//
// KEY MACROS AND CONVENTIONS:
//   __global__ __aicore__  — Ascend C attribute for NPU kernel functions
//   GM_ADDR                — global memory address type (pointer to device DRAM)
//   REGISTER_NONE_TILING   — registers kernel with AICore runtime (no tiling key)
//   KERNEL_TASK_TYPE_DEFAULT — sets the task type for this kernel
//   GET_TILING_DATA_WITH_STRUCT(StructType, varName, tilingAddr) — deserializes
//     tiling data from the tiling buffer into the struct
//
// =============================================================================

#include "kernel_operator.h"                           // Ascend C kernel framework (AscendC:: namespace)
#include "arch35/bn_training_reduce_kernel.h"                // BNTrainingReduceKernel<T, RANK> class
#include "arch35/bn_training_reduce_tiling_struct.h"          // BNTrainingReduceTilingData<RANK> struct

// Type aliases for the two possible tiling data sizes.
// TilingData4 is used when tensor rank ≤ 4.
// TilingData8 is used when tensor rank is 5-8.
// These match the tiling key selection in bn_training_reduce_tiling_arch35.cpp.
using TilingData4 = BNTrainingReduceTilingData<4>;
using TilingData8 = BNTrainingReduceTilingData<8>;

// ===========================================================================
// __global__ __aicore__ void bn_training_reduce(GM_ADDR x, scale_in, bias, y, workspace, tiling)
//
// This is the main NPU kernel function. Each AIV core executes this once.
//
// Template parameter: RANK (4 or 8) — auto-determined by tiling key dispatch.
//
// Parameters (all GM_ADDR = global memory pointers on device):
//   x        — input data tensor (first element's address in device memory)
//   scale_in — scale factor tensor
//   bias     — bias tensor (may be unused if has_bias==0)
//   y        — output tensor
//   workspace — workspace buffer (not used by this kernel)
//   tiling   — tiling data buffer (contains BNTrainingReduceTilingData<RANK>)
//
// Lifecycle:
//   1. Bundle input/output pointers into arrays for the kernel
//   2. REGISTER_NONE_TILING: registers the kernel task with the AICore runtime
//   3. GET_TILING_DATA_WITH_STRUCT: reads tiling parameters from buffer
//   4. Create BNTrainingReduceKernel<DTYPE_X, RANK> instance
//   5. kernel.Init(): set up GlobalTensor views, UB buffers, NDDMA params
//   6. kernel.Process(): execute the tiled broadcast-scale computation
//
// DTYPE_X: auto-configured Ascend C macro that expands to the input data type
//   (e.g., float, half/BFloat16) based on the actual runtime data type.
//
// To create FooBar:
//   - Rename kernel function to foo_bar
//   - Update BNTrainingReduceKernel → FooBarKernel
//   - Update TilingData4/TilingData8 type aliases
//   - Update ins/outs arrays to match FooBar's input/output counts
//   - Adjust GM_ADDR parameter count to match
// ===========================================================================
template<int RANK>
__global__ __aicore__ void bn_training_reduce(
    GM_ADDR x, GM_ADDR scale_in, GM_ADDR bias,
    GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    // Bundle input pointers into an array for the kernel.
    // Index: 0=x, 1=scale, 2=bias (may be null/unused if has_bias==0)
    GM_ADDR ins[3]   = {x, scale_in, bias};
    // Bundle output pointers: index 0=y
    GM_ADDR outs[1]  = {y};

    // REGISTER_NONE_TILING: Registers the kernel with the AICore runtime.
    // "NONE_TILING" means the tiling data is read manually via GET_TILING_DATA_WITH_STRUCT
    // rather than being auto-tiled by the framework. This gives full control over tiling.
    REGISTER_NONE_TILING;

    // KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY):
    //   Sets this kernel to run on AIV (AI Vector) cores only.
    //   Other options include KERNEL_TYPE_AICORE (vector + cube) or KERNEL_TYPE_AICUBE.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // Compile-time dispatch based on RANK template parameter.
    // GET_TILING_DATA_WITH_STRUCT: Deserializes the tiling data buffer into a typed struct.
    // The struct type (TilingData4 or TilingData8) must match the rank used during tiling.
    if constexpr (RANK == 4) {
        // Rank ≤ 4: use BNTrainingReduceTilingData<4>
        GET_TILING_DATA_WITH_STRUCT(TilingData4, td, tiling);
        // DTYPE_X expands to the actual data type (float, half, bfloat16)
        BNTrainingReduceKernel<DTYPE_X, 4> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    } else {
        // Rank 5-8: use BNTrainingReduceTilingData<8>
        GET_TILING_DATA_WITH_STRUCT(TilingData8, td, tiling);
        BNTrainingReduceKernel<DTYPE_X, 8> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    }
}
#endif
// [REF_SAMPLE] END: original sample kernel entry and compute dispatch

#include "kernel_operator.h"
#include "arch35/bn_training_reduce.h"
#include "arch35/bn_training_reduce_empty.h"
#include "arch35/bn_training_reduce_struct.h"
#include "arch35/bn_training_reduce_tiling_data.h"

template <bool templateType, bool isEmptyTensor, bool isTailR>
__global__ __aicore__ void bn_training_reduce(
    GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum,
    GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(BNTrainingReduceTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA_WITH_STRUCT(BNTrainingReduceTilingData, tilingData, tiling);
    if constexpr (isEmptyTensor) {
        NsBNTrainingReduce::BNTrainingReduceEmpty<DTYPE_X> op;
        op.Init(sum, squareSum, &tilingData);
        for (int32_t outputIdx = 0; outputIdx < 2; ++outputIdx) {
            op.Process(outputIdx);
        }
        (void)x;
        (void)workspace;
    } else if constexpr (!templateType) {
        NsBNTrainingReduce::BNTrainingReduceKernel<DTYPE_X, isTailR> op;
        op.Init(x, sum, squareSum, &tilingData);
        for (int32_t outputIdx = 0; outputIdx < 2; ++outputIdx) {
            op.Process(outputIdx);
        }
    } else if constexpr (templateType) {
        NsBNTrainingReduce::BNTrainingReduceKernel<DTYPE_X, isTailR> op;
        op.InitGroup(x, sum, squareSum, workspace, &tilingData);
        for (int32_t outputIdx = 0; outputIdx < 2; ++outputIdx) {
            op.ProcessGroup(outputIdx);
            AscendC::SyncAll();
        }
    }
}
