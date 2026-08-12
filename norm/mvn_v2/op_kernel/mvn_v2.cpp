// =============================================================================
// mvn_v2/op_kernel/mvn_v2.cpp
//
// Ascend C kernel entry point for MvnV2 (Mean-Variance Normalization v2).
//   y = (x - mean) / (std + eps),  eps added to std (NOT to var).
//
// Dispatches to Mvnv2Kernel<DTYPE_X> (arch35/mvn_v2_kernel.h) for non-empty
// tensors, or Mvnv2EmptyKernel<DTYPE_X> (arch35/mvn_v2_empty.h) for empty
// tensors (any dim == 0, tilingKey=2 / usedCoreNum from ComputeBranch2Tiling).
// The empty kernel distinguishes EMPTY_A (usedCoreNum==0, 全核早退) from
// EMPTY_R (usedCoreNum>0, Duplicate(NaN) fixate) by reading td->usedCoreNum.
//
// CONTRACT SOURCE: docs/mvn_v2/develop/proto.md §3 kernel signature:
//   __global__ __aicore__ void mvn_v2(
//       __gm__ uint8_t* x, __gm__ uint8_t* y,
//       __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
// =============================================================================

#include "kernel_operator.h"           // Ascend C core framework
#include "arch35/mvn_v2_struct.h"      // ASCENDC_TPL (RANK) template params
#include "arch35/mvn_v2_tiling_data.h" // MvnV2TilingData (global reduction struct)
#include "arch35/mvn_v2_kernel.h"      // Mvnv2Kernel<D_T> (normal/group path)
#include "arch35/mvn_v2_empty.h"       // Mvnv2EmptyKernel<D_T> (empty path)

// RANK template parameter is part of the ASCENDC_TPL dispatch (RANK_4 / RANK_8);
// the MvnV2 kernel is rank-agnostic (operates on the fused pattern from tiling),
// so RANK is accepted but unused.
template <int64_t RANK>
__global__ __aicore__ void mvn_v2(__gm__ uint8_t* x, __gm__ uint8_t* y, __gm__ uint8_t* workspace,
                                  __gm__ uint8_t* tiling)
{
    REGISTER_NONE_TILING;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    GET_TILING_DATA_WITH_STRUCT(MvnV2TilingData, td, tiling);

    // Dispatch: empty tensor (axisNum==0 && usedCoreNum==0 → EMPTY_A, or
    // axisNum==0 && usedCoreNum>0 → EMPTY_R) → Mvnv2EmptyKernel;
    // non-empty (axisNum>0) → Mvnv2Kernel (normal/group path).
    // Per DESIGN-BRANCH-2 §0: empty short-circuits before fuse → axisNum=0.
    if (td.axisNum == 0) {
        Mvnv2EmptyKernel<DTYPE_X> kernel;
        kernel.Init(x, y, &td, workspace);
        kernel.Process();
    } else {
        Mvnv2Kernel<DTYPE_X> kernel;
        kernel.Init(x, y, &td, workspace);
        kernel.Process();
    }
}
