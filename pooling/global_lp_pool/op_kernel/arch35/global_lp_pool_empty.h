#pragma once
/**
 * Empty tensor handling for GlobalLpPool.
 *
 * EMPTY_A (A==0) and EMPTY_R (R==0, A>0) are handled inline via the
 * isEmptyTensor template parameter in the main kernel (global_lp_pool_kernel.h).
 *
 * EMPTY_A: tiling sets usedCoreNum=0 → no kernel launched.
 * EMPTY_R: tiling sets usedCoreNum > 0 → kernel writes identity (0.0f) to output.
 *
 * This file exists for consistency with the operator file structure.
 * No separate kernel class is needed.
 */
