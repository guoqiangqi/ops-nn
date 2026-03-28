/**
 * @file aclnn_scatter_elements_with_sorted.h
 * @brief ScatterElementsWithSorted ACLNN two-stage API header
 *
 * Hand-written op_api header with input validation support.
 * Provides the standard ACLNN two-stage call interface:
 *   1. aclnnScatterElementsWithSortedGetWorkspaceSize - compute workspace, create executor
 *   2. aclnnScatterElementsWithSorted - execute kernel using executor and workspace
 */

#ifndef ACLNN_SCATTER_ELEMENTS_WITH_SORTED_H
#define ACLNN_SCATTER_ELEMENTS_WITH_SORTED_H

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Compute workspace size for ScatterElementsWithSorted and create executor.
 *
 * Performs input validation (8 checks per design doc 3.8.3), then calls the
 * framework to compute tiling, determine workspace size, and create an executor.
 *
 * @param data [in] Input data tensor (scatter target)
 * @param sortedIndices [in] Sorted indices tensor (int32 or int64)
 * @param sortedUpdates [in] Sorted updates tensor (same dtype as data)
 * @param axis [in] Scatter axis
 * @param reduction [in] Reduction mode: 0=none, 1=add, 2=mul, 3=min, 4=max
 * @param out [out] Output tensor (same shape as data)
 * @param workspaceSize [out] Required workspace size in bytes
 * @param executor [out] Created executor
 * @return aclnnStatus ACLNN_SUCCESS on success, error code on failure
 */
__attribute__((visibility("default")))
aclnnStatus aclnnScatterElementsWithSortedGetWorkspaceSize(
    const aclTensor *data,
    const aclTensor *sortedIndices,
    const aclTensor *sortedUpdates,
    int64_t axis,
    int64_t reduction,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/**
 * @brief Execute ScatterElementsWithSorted kernel.
 *
 * Uses the executor created by GetWorkspaceSize and the allocated workspace
 * to launch the kernel on the specified stream.
 *
 * @param workspace [in] Workspace memory pointer (allocated by caller per workspaceSize)
 * @param workspaceSize [in] Workspace size in bytes
 * @param executor [in] Executor created by GetWorkspaceSize
 * @param stream [in] ACLRT stream
 * @return aclnnStatus ACLNN_SUCCESS on success, error code on failure
 */
__attribute__((visibility("default")))
aclnnStatus aclnnScatterElementsWithSorted(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_SCATTER_ELEMENTS_WITH_SORTED_H
