
/**
 * @file aclnn_scatter_elements_with_sorted.cpp
 * @brief ScatterElementsWithSorted ACLNN two-stage API implementation
 *
 * Hand-written op_api implementation with input validation.
 * Based on the CANN Nnopbase framework pattern, with added validation
 * checks per design document section 3.8.3:
 *
 *   1. Null pointer check (data, sortedIndices, sortedUpdates, out, workspaceSize, executor)
 *   2. data and sortedUpdates dtype consistency
 *   3. sortedIndices dtype must be int32 or int64
 *   4. data and sortedUpdates rank consistency
 *   5. sortedIndices and sortedUpdates shape consistency
 *   6. output and data shape consistency
 *   7. axis range: -rank <= axis < rank
 *   8. reduction range: 0 <= reduction <= 4
 */

#include <string.h>
#include "graph/types.h"
#include "aclnn_scatter_elements_with_sorted.h"

#ifdef ACLNN_WITH_BINARY
#include <vector>
#include <tuple>
#include <map>
#include "graph/ascend_string.h"
#include "ScatterElementsWithSorted_op_resource.h"
using OP_HOST_FUNC_HANDLE = std::vector<void *>;
using OP_RES = std::tuple<const uint8_t *, const uint8_t *>;
using OP_BINARY_RES = std::vector<OP_RES>;
using OP_RUNTIME_KB_RES = std::vector<OP_RES>;
using OP_RESOURCES = std::map<ge::AscendString,
    std::tuple<OP_HOST_FUNC_HANDLE, OP_BINARY_RES, OP_RUNTIME_KB_RES>>;
using OP_SOC_RESOURCES = std::map<ge::AscendString, std::tuple<OP_HOST_FUNC_HANDLE,
    std::map<ge::AscendString, OP_BINARY_RES>, OP_RUNTIME_KB_RES>>;
namespace op {
extern uint32_t GenOpTypeId(const char *op_name, const OP_RESOURCES &op_resources);
extern uint32_t GenOpTypeId(const char *op_name, const OP_SOC_RESOURCES &op_resources);
}
#endif

// ============================================================================
// Nnopbase framework type/function declarations and support data
// ============================================================================

namespace {
typedef struct {
    uint32_t id;
    const char *funcName;
    bool hasReg;
} NnopbaseDfxId;

typedef struct {
    ge::DataType dtype;
    ge::Format format;
} TensorDesc;

typedef struct {
    TensorDesc *inputsDesc;
    size_t inputsNum;
    TensorDesc *outputsDesc;
    size_t outputsNum;
} SupportInfo;

typedef struct {
    SupportInfo *supportInfo;
    size_t num;
} OpSocSupportInfo;

typedef struct {
    OpSocSupportInfo *socSupportInfo;
    size_t num;
} OpSupportList;

enum SocType {
    SOC_VERSION_ASCEND910A = 1,
    SOC_VERSION_ASCEND910B = 2,
    SOC_VERSION_ASCEND910_93 = 3,
    SOC_VERSION_ASCEND950 = 4,
    SOC_VERSION_ASCEND310P = 5,
    SOC_VERSION_ASCEND310B = 6,
    SOC_VERSION_BS9SX1A = 7,
    SOC_VERSION_ASCEND610Lite = 8,
    SOC_VERSION_MC61AM21A = 10,
    SOC_VERSION_MC62CM12A = 11,
    SOC_VERSION_BS9SX2A = 12,
    SOC_VERSION_ASCEND910_96 = 13,
    SOC_VERSION_KIRINX90 = 14,
    SOC_VERSION_KIRIN9030 = 15
};

enum NnopbaseAttrDtype {
    kNnopbaseBool = 0U,
    kNnopbaseFloat,
    kNnopbaseInt,
    kNnopbaseString,
    kNnopbaseAttrEnd
};

// SoC support list: Ascend910B and Ascend910_93
uint32_t socSupportList[] = {SOC_VERSION_ASCEND910B, SOC_VERSION_ASCEND910_93};
uint32_t socSupportListLen = 2;

// ============================================================================
// Dtype support descriptors: 16 combinations (8 data types x 2 indices types)
// ============================================================================

// Position layout:
//   0: float+int32,    1: float+int64
//   2: float16+int32,  3: float16+int64
//   4: int32+int32,    5: int32+int64
//   6: int64+int32,    7: int64+int64
//   8: bf16+int32,     9: bf16+int64
//  10: int16+int32,   11: int16+int64
//  12: int8+int32,    13: int8+int64
//  14: uint8+int32,   15: uint8+int64

TensorDesc inputDesc0_0[3]  = {{ge::DT_FLOAT,   ge::FORMAT_ND}, {ge::DT_INT32, ge::FORMAT_ND}, {ge::DT_FLOAT,   ge::FORMAT_ND}};
TensorDesc inputDesc0_1[3]  = {{ge::DT_FLOAT,   ge::FORMAT_ND}, {ge::DT_INT64, ge::FORMAT_ND}, {ge::DT_FLOAT,   ge::FORMAT_ND}};
TensorDesc inputDesc0_2[3]  = {{ge::DT_FLOAT16, ge::FORMAT_ND}, {ge::DT_INT32, ge::FORMAT_ND}, {ge::DT_FLOAT16, ge::FORMAT_ND}};
TensorDesc inputDesc0_3[3]  = {{ge::DT_FLOAT16, ge::FORMAT_ND}, {ge::DT_INT64, ge::FORMAT_ND}, {ge::DT_FLOAT16, ge::FORMAT_ND}};
TensorDesc inputDesc0_4[3]  = {{ge::DT_INT32,   ge::FORMAT_ND}, {ge::DT_INT32, ge::FORMAT_ND}, {ge::DT_INT32,   ge::FORMAT_ND}};
TensorDesc inputDesc0_5[3]  = {{ge::DT_INT32,   ge::FORMAT_ND}, {ge::DT_INT64, ge::FORMAT_ND}, {ge::DT_INT32,   ge::FORMAT_ND}};
TensorDesc inputDesc0_6[3]  = {{ge::DT_INT64,   ge::FORMAT_ND}, {ge::DT_INT32, ge::FORMAT_ND}, {ge::DT_INT64,   ge::FORMAT_ND}};
TensorDesc inputDesc0_7[3]  = {{ge::DT_INT64,   ge::FORMAT_ND}, {ge::DT_INT64, ge::FORMAT_ND}, {ge::DT_INT64,   ge::FORMAT_ND}};
TensorDesc inputDesc0_8[3]  = {{ge::DT_BF16,    ge::FORMAT_ND}, {ge::DT_INT32, ge::FORMAT_ND}, {ge::DT_BF16,    ge::FORMAT_ND}};
TensorDesc inputDesc0_9[3]  = {{ge::DT_BF16,    ge::FORMAT_ND}, {ge::DT_INT64, ge::FORMAT_ND}, {ge::DT_BF16,    ge::FORMAT_ND}};
TensorDesc inputDesc0_10[3] = {{ge::DT_INT16,   ge::FORMAT_ND}, {ge::DT_INT32, ge::FORMAT_ND}, {ge::DT_INT16,   ge::FORMAT_ND}};
TensorDesc inputDesc0_11[3] = {{ge::DT_INT16,   ge::FORMAT_ND}, {ge::DT_INT64, ge::FORMAT_ND}, {ge::DT_INT16,   ge::FORMAT_ND}};
TensorDesc inputDesc0_12[3] = {{ge::DT_INT8,    ge::FORMAT_ND}, {ge::DT_INT32, ge::FORMAT_ND}, {ge::DT_INT8,    ge::FORMAT_ND}};
TensorDesc inputDesc0_13[3] = {{ge::DT_INT8,    ge::FORMAT_ND}, {ge::DT_INT64, ge::FORMAT_ND}, {ge::DT_INT8,    ge::FORMAT_ND}};
TensorDesc inputDesc0_14[3] = {{ge::DT_UINT8,   ge::FORMAT_ND}, {ge::DT_INT32, ge::FORMAT_ND}, {ge::DT_UINT8,   ge::FORMAT_ND}};
TensorDesc inputDesc0_15[3] = {{ge::DT_UINT8,   ge::FORMAT_ND}, {ge::DT_INT64, ge::FORMAT_ND}, {ge::DT_UINT8,   ge::FORMAT_ND}};

TensorDesc outputDesc0_0[1]  = {{ge::DT_FLOAT,   ge::FORMAT_ND}};
TensorDesc outputDesc0_1[1]  = {{ge::DT_FLOAT,   ge::FORMAT_ND}};
TensorDesc outputDesc0_2[1]  = {{ge::DT_FLOAT16, ge::FORMAT_ND}};
TensorDesc outputDesc0_3[1]  = {{ge::DT_FLOAT16, ge::FORMAT_ND}};
TensorDesc outputDesc0_4[1]  = {{ge::DT_INT32,   ge::FORMAT_ND}};
TensorDesc outputDesc0_5[1]  = {{ge::DT_INT32,   ge::FORMAT_ND}};
TensorDesc outputDesc0_6[1]  = {{ge::DT_INT64,   ge::FORMAT_ND}};
TensorDesc outputDesc0_7[1]  = {{ge::DT_INT64,   ge::FORMAT_ND}};
TensorDesc outputDesc0_8[1]  = {{ge::DT_BF16,    ge::FORMAT_ND}};
TensorDesc outputDesc0_9[1]  = {{ge::DT_BF16,    ge::FORMAT_ND}};
TensorDesc outputDesc0_10[1] = {{ge::DT_INT16,   ge::FORMAT_ND}};
TensorDesc outputDesc0_11[1] = {{ge::DT_INT16,   ge::FORMAT_ND}};
TensorDesc outputDesc0_12[1] = {{ge::DT_INT8,    ge::FORMAT_ND}};
TensorDesc outputDesc0_13[1] = {{ge::DT_INT8,    ge::FORMAT_ND}};
TensorDesc outputDesc0_14[1] = {{ge::DT_UINT8,   ge::FORMAT_ND}};
TensorDesc outputDesc0_15[1] = {{ge::DT_UINT8,   ge::FORMAT_ND}};

SupportInfo list0_0  = {inputDesc0_0,  3, outputDesc0_0,  1};
SupportInfo list0_1  = {inputDesc0_1,  3, outputDesc0_1,  1};
SupportInfo list0_2  = {inputDesc0_2,  3, outputDesc0_2,  1};
SupportInfo list0_3  = {inputDesc0_3,  3, outputDesc0_3,  1};
SupportInfo list0_4  = {inputDesc0_4,  3, outputDesc0_4,  1};
SupportInfo list0_5  = {inputDesc0_5,  3, outputDesc0_5,  1};
SupportInfo list0_6  = {inputDesc0_6,  3, outputDesc0_6,  1};
SupportInfo list0_7  = {inputDesc0_7,  3, outputDesc0_7,  1};
SupportInfo list0_8  = {inputDesc0_8,  3, outputDesc0_8,  1};
SupportInfo list0_9  = {inputDesc0_9,  3, outputDesc0_9,  1};
SupportInfo list0_10 = {inputDesc0_10, 3, outputDesc0_10, 1};
SupportInfo list0_11 = {inputDesc0_11, 3, outputDesc0_11, 1};
SupportInfo list0_12 = {inputDesc0_12, 3, outputDesc0_12, 1};
SupportInfo list0_13 = {inputDesc0_13, 3, outputDesc0_13, 1};
SupportInfo list0_14 = {inputDesc0_14, 3, outputDesc0_14, 1};
SupportInfo list0_15 = {inputDesc0_15, 3, outputDesc0_15, 1};

SupportInfo supportInfo0[16] = {
    list0_0,  list0_1,  list0_2,  list0_3,
    list0_4,  list0_5,  list0_6,  list0_7,
    list0_8,  list0_9,  list0_10, list0_11,
    list0_12, list0_13, list0_14, list0_15
};

OpSocSupportInfo socSupportInfo0 = {supportInfo0, 16};
OpSocSupportInfo opSocSupportList[1] = {socSupportInfo0};
OpSupportList supportList = {opSocSupportList, 1};

[[maybe_unused]] uint32_t NNOPBASE_ScatterElementsWithSorted = 0U;
} // anonymous namespace

// ============================================================================
// Nnopbase framework function declarations
// ============================================================================

extern void NnopbaseOpLogE(const aclnnStatus code, const char *const expr);

#ifdef __cplusplus
extern "C" {
#endif

extern aclnnStatus NnopbaseCreateExecutorSpace(void **space);
extern void *NnopbaseGetExecutor(void *space, const char *opType, char *inputsDesc, uint32_t inputNum,
                                 char *outputsDesc, uint32_t outputNum, char *attrsDesc, uint32_t attrsNum);
extern aclnnStatus NnopbaseAddInput(void *executor, const aclTensor *tensor, const uint32_t index);
extern aclnnStatus NnopbaseAddIgnoreContinuesInput(void *executor,
                                                   const aclTensor *tensor, const uint32_t index);
extern aclnnStatus NnopbaseAddIntArrayInput(void *executor, const aclIntArray *array, const uint32_t index);
extern aclnnStatus NnopbaseAddBoolArrayInput(void *executor, const aclBoolArray *array, const uint32_t index);
extern aclnnStatus NnopbaseAddFloatArrayInput(void *executor, const aclFloatArray *array, const uint32_t index);
extern aclnnStatus NnopbaseAddOutput(void *executor, const aclTensor *tensor, const uint32_t index);
extern aclnnStatus NnopbaseAddDynamicInput(void *executor, const aclTensorList *tensor_list, const uint32_t index);
extern aclnnStatus NnopbaseAddDynamicOutput(void *executor, const aclTensorList *tensor_list, const uint32_t index);
extern aclnnStatus NnopbaseAddAttrWithDtype(void *executor, void *attrAddr, size_t attrLen, const size_t index, const NnopbaseAttrDtype dtype);
extern aclnnStatus NnopbaseAddIntArrayAttr(void *executor, const aclIntArray* array, const size_t index);
extern aclnnStatus NnopbaseAddFloatArrayAttr(void *executor, const aclFloatArray* array, const size_t index);
extern aclnnStatus NnopbaseAddBoolArrayAttr(void *executor, const aclBoolArray* array, const size_t index);
extern aclnnStatus NnopbaseAddArrayAttrWithDtype(void *executor, void *array, const size_t len, const size_t elementSize, const size_t index, const NnopbaseAttrDtype dtype);
extern uint64_t NnopbaseMsprofSysTime();
extern aclnnStatus NnopbaseAddTilingId(void *executor, NnopbaseDfxId *tilingId);
extern void NnopbaseReportApiInfo(const uint64_t beginTime, NnopbaseDfxId &dfxId);
extern aclnnStatus NnopbaseRunForWorkspace(void *executor, uint64_t *workspaceLen);
extern aclnnStatus NnopbaseRunWithWorkspace(void *executor, aclrtStream stream, void *workspace, uint64_t workspaceSize);
extern aclnnStatus NnopbaseAddSupportList(void *executor, OpSupportList *list, uint32_t *socSupportList, size_t socSupportListLen);
extern aclnnStatus NnopbaseAddScalarInput(void *executor, const aclScalar *scalar, const uint32_t index, const int32_t srcIndex, const ge::DataType dtype);
extern aclnnStatus NnopbaseAddScalarListInput(void *executor, const aclScalarList *scalarList, const uint32_t index, const int32_t srcIndex, const ge::DataType dtype);
extern void NnopbaseAddOpTypeId(void *executor, const uint32_t opTypeId);
extern aclnnStatus __attribute__((weak)) NnopbaseAddParamName(void *executor, const uint32_t index, const char *name, const bool isInput);
extern aclnnStatus __attribute__((weak)) NnopbaseSetFormatMatchMode(void *executor, const uint32_t mode);
extern aclnnStatus NnopbaseSetRef(void *executor, const size_t inputIrIdx, const size_t outputIrIdx);
extern void __attribute__((weak)) NnopbaseSetMatchArgsFlag(void *executor);
extern bool __attribute__((weak)) NnopbaseMatchArgs(void *executor, uint64_t *workspaceLen);
extern aclnnStatus NnopbaseGetUnContiguousTensors(void *executor, const aclTensorList **inTensors);
extern aclnnStatus NnopbaseSetUnContExecutor(void *executor, aclOpExecutor *inExe, const size_t inWsSize);
extern aclnnStatus NnopbaseGetUnContExecutor(void *executor, aclOpExecutor **inExe, size_t *inWsSize);
extern aclnnStatus NnopbaseGetRefUnContiguousTensors(void *executor, const aclTensorList **unContTensors, const aclTensorList **contTensors);
extern aclnnStatus NnopbaseSetViewCopyExecutor(void *executor, aclOpExecutor *exe);
extern aclnnStatus NnopbaseGetViewCopyExecutor(void *executor, aclOpExecutor **exe);
extern aclnnStatus NnopbaseReleaseRefContiguousTensors(void *executor, const aclTensorList **tensors);
extern void *NnopbaseGetApiFunc(const char *funcName);
using AclnnContiguousGetWorkspaceSizeFunc = aclnnStatus (*)(const aclTensorList *, uint64_t *, aclOpExecutor **);
using AclnnViewCopyGetWorkspaceSizeFunc = aclnnStatus (*)(const aclTensorList *, const aclTensorList *, uint64_t *, aclOpExecutor **);
using AclnnFunc = aclnnStatus (*)(void *, uint64_t, aclOpExecutor *, aclrtStream);

// ============================================================================
// Error codes and assertion macros
// ============================================================================

#define ACLNN_SUCCESS  0
#define ACLNN_ERR_PARAM_NULLPTR 161001
#define ACLNN_ERR_PARAM_INVALID 161002

#define NNOPBASE_ASSERT_OK_RETVAL(v)                                    \
    do {                                                                \
        const aclnnStatus _chk_status = (v);                            \
        if (_chk_status != ACLNN_SUCCESS) {                             \
            NnopbaseOpLogE(_chk_status, #v);                            \
            return _chk_status;                                         \
        }                                                               \
    } while (false)

#define NNOPBASE_ASSERT_NOTNULL_RETVAL(v)                               \
    do {                                                                \
        if ((v) == nullptr) {                                           \
            NnopbaseOpLogE(ACLNN_ERR_PARAM_NULLPTR, #v " != nullptr");  \
            return ACLNN_ERR_PARAM_NULLPTR;                             \
        }                                                               \
    } while (false)

// ============================================================================
// Input validation (design doc section 3.8.3)
// ============================================================================

/**
 * @brief Validate all input parameters per design document section 3.8.3.
 *
 * Checks are executed in order; the first failure returns immediately.
 *
 * Check 1: Null pointer check (data, sortedIndices, sortedUpdates, out, workspaceSize, executor)
 * Check 2: data.dtype == sortedUpdates.dtype
 * Check 3: sortedIndices.dtype in {int32, int64}
 * Check 4: data.rank == sortedUpdates.rank
 * Check 5: sortedIndices.shape == sortedUpdates.shape
 * Check 6: out.shape == data.shape
 * Check 7: -rank <= axis < rank
 * Check 8: 0 <= reduction <= 4
 */
/**
 * @brief Helper: compare two shapes retrieved via aclGetViewShape.
 * @return true if shapes are identical, false otherwise.
 * Caller must free both dims arrays after use.
 */
static bool ShapesEqual(int64_t *dimsA, uint64_t numA, int64_t *dimsB, uint64_t numB)
{
    if (numA != numB) return false;
    for (uint64_t i = 0; i < numA; ++i) {
        if (dimsA[i] != dimsB[i]) return false;
    }
    return true;
}

static aclnnStatus ValidateInputParams(
    const aclTensor *data,
    const aclTensor *sortedIndices,
    const aclTensor *sortedUpdates,
    int64_t axis,
    int64_t reduction,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    // Check 1: Null pointer check
    if (data == nullptr || sortedIndices == nullptr || sortedUpdates == nullptr ||
        out == nullptr || workspaceSize == nullptr || executor == nullptr) {
        NnopbaseOpLogE(ACLNN_ERR_PARAM_NULLPTR,
                       "aclnnScatterElementsWithSorted: one or more required parameters are NULL");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    // Check 2: data and sortedUpdates dtype consistency
    aclDataType dataDtype, updatesDtype;
    aclGetDataType(data, &dataDtype);
    aclGetDataType(sortedUpdates, &updatesDtype);
    if (dataDtype != updatesDtype) {
        NnopbaseOpLogE(ACLNN_ERR_PARAM_INVALID,
                       "aclnnScatterElementsWithSorted: data.dtype must equal sortedUpdates.dtype");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Check 3: sortedIndices dtype must be int32 or int64
    aclDataType indicesDtype;
    aclGetDataType(sortedIndices, &indicesDtype);
    if (indicesDtype != ACL_INT32 && indicesDtype != ACL_INT64) {
        NnopbaseOpLogE(ACLNN_ERR_PARAM_INVALID,
                       "aclnnScatterElementsWithSorted: sortedIndices.dtype must be INT32 or INT64");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Retrieve shapes for rank and dimension checks
    int64_t *dataDims = nullptr, *updatesDims = nullptr, *indicesDims = nullptr, *outDims = nullptr;
    uint64_t dataRank = 0, updatesRank = 0, indicesRank = 0, outRank = 0;
    aclGetViewShape(data, &dataDims, &dataRank);
    aclGetViewShape(sortedUpdates, &updatesDims, &updatesRank);
    aclGetViewShape(sortedIndices, &indicesDims, &indicesRank);
    aclGetViewShape(out, &outDims, &outRank);

    // Check 4: data and sortedUpdates rank consistency
    if (dataRank != updatesRank) {
        NnopbaseOpLogE(ACLNN_ERR_PARAM_INVALID,
                       "aclnnScatterElementsWithSorted: data.rank must equal sortedUpdates.rank");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Check 5: sortedIndices and sortedUpdates shape consistency
    if (!ShapesEqual(indicesDims, indicesRank, updatesDims, updatesRank)) {
        NnopbaseOpLogE(ACLNN_ERR_PARAM_INVALID,
                       "aclnnScatterElementsWithSorted: sortedIndices.shape must equal sortedUpdates.shape");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Check 6: output and data shape consistency
    if (!ShapesEqual(dataDims, dataRank, outDims, outRank)) {
        NnopbaseOpLogE(ACLNN_ERR_PARAM_INVALID,
                       "aclnnScatterElementsWithSorted: out.shape must equal data.shape");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Check 7: axis range: -rank <= axis < rank
    int64_t rank = static_cast<int64_t>(dataRank);
    if (rank > 0 && (axis < -rank || axis >= rank)) {
        NnopbaseOpLogE(ACLNN_ERR_PARAM_INVALID,
                       "aclnnScatterElementsWithSorted: axis out of range [-rank, rank)");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Check 8: reduction range: 0 <= reduction <= 4
    if (reduction < 0 || reduction > 4) {
        NnopbaseOpLogE(ACLNN_ERR_PARAM_INVALID,
                       "aclnnScatterElementsWithSorted: reduction must be in [0, 4]");
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

// ============================================================================
// ACLNN two-stage interface implementation
// ============================================================================

aclnnStatus aclnnScatterElementsWithSortedGetWorkspaceSize(
    const aclTensor *data,
    const aclTensor *sortedIndices,
    const aclTensor *sortedUpdates,
    int64_t axis,
    int64_t reduction,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    uint64_t timeStamp = NnopbaseMsprofSysTime();
#ifdef ACLNN_WITH_BINARY
    static uint32_t ScatterElementsWithSortedOpTypeId = op::GenOpTypeId("ScatterElementsWithSorted", ScatterElementsWithSorted_RESOURCES);
#endif
    static NnopbaseDfxId dfxId = {0x60000, __func__, false};
    static NnopbaseDfxId tilingId = {0x60000, "aclnnScatterElementsWithSortedTiling", false};
    void *nnopExecutor;
    static void *executorSpace = NULL;
    const char *opType = "ScatterElementsWithSorted";
    char inputDesc[] = {1, 1, 1};
    char outputDesc[] = {1};
    char attrDesc[] = {1, 1};

    // ---- Input validation (design doc 3.8.3) ----
    aclnnStatus validationResult = ValidateInputParams(
        data, sortedIndices, sortedUpdates, axis, reduction, out, workspaceSize, executor);
    if (validationResult != ACLNN_SUCCESS) {
        return validationResult;
    }

    // ---- Nnopbase framework: create executor and register inputs ----
    if (!executorSpace) {
        NNOPBASE_ASSERT_OK_RETVAL(NnopbaseCreateExecutorSpace(&executorSpace));
    }
    nnopExecutor = NnopbaseGetExecutor(executorSpace, opType, inputDesc, sizeof(inputDesc) / sizeof(char), outputDesc,
                                       sizeof(outputDesc) / sizeof(char), attrDesc, sizeof(attrDesc) / sizeof(char));
    NNOPBASE_ASSERT_NOTNULL_RETVAL(nnopExecutor);
    *executor = reinterpret_cast<aclOpExecutor *>(nnopExecutor);
    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddTilingId(*executor, &tilingId));
    if (NnopbaseSetMatchArgsFlag != NULL) {
        NnopbaseSetMatchArgsFlag(*executor);
    }
#ifdef ACLNN_WITH_BINARY
    NnopbaseAddOpTypeId(*executor, ScatterElementsWithSortedOpTypeId);
#endif

    // Register inputs: data (index 0), sortedIndices (index 1), sortedUpdates (index 2)
    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddInput(*executor, data, 0));
    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddInput(*executor, sortedIndices, 1));
    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddInput(*executor, sortedUpdates, 2));

    // Register attributes: axis (index 0), reduction (index 1)
    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddAttrWithDtype(*executor, static_cast<void*>(&axis), sizeof(int64_t), 0, kNnopbaseInt));
    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddAttrWithDtype(*executor, static_cast<void*>(&reduction), sizeof(int64_t), 1, kNnopbaseInt));

    // Register output: out (index 0)
    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddOutput(*executor, out, 0));

    // ---- Framework: match args fast path ----
    if (NnopbaseMatchArgs != NULL) {
        if (NnopbaseMatchArgs(*executor, workspaceSize)) {
            NnopbaseReportApiInfo(timeStamp, dfxId);
            return ACLNN_SUCCESS;
        }
    }

    // ---- Framework: add parameter names for debugging ----
    if (NnopbaseAddParamName != NULL) {
        NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddParamName(*executor, 0, "data", true));
        NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddParamName(*executor, 1, "sortedIndices", true));
        NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddParamName(*executor, 2, "sortedUpdates", true));
        NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddParamName(*executor, 0, "out", false));
    }

    // ---- Framework: add dtype support list ----
    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddSupportList(*executor, &supportList, socSupportList, socSupportListLen));

    // ---- Framework: handle non-contiguous tensors ----
    const aclTensorList *inUnContTensors = nullptr;
    NnopbaseGetUnContiguousTensors(*executor, &inUnContTensors);
    aclOpExecutor *aclInExecutor = nullptr;
    uint64_t inContWorkspaceSize = 0U;
    if (inUnContTensors != nullptr) {
        static AclnnContiguousGetWorkspaceSizeFunc aclnnContiguousGetWorkspaceSize =
            (AclnnContiguousGetWorkspaceSizeFunc)NnopbaseGetApiFunc("aclnnContiguousGetWorkspaceSize");
        NNOPBASE_ASSERT_NOTNULL_RETVAL(aclnnContiguousGetWorkspaceSize);
        NNOPBASE_ASSERT_OK_RETVAL(aclnnContiguousGetWorkspaceSize(inUnContTensors, &inContWorkspaceSize, &aclInExecutor));
    }
    NnopbaseSetUnContExecutor(*executor, aclInExecutor, inContWorkspaceSize);

    // ---- Framework: compute workspace size via tiling ----
    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseRunForWorkspace(*executor, workspaceSize));
    *workspaceSize += inContWorkspaceSize;

    NnopbaseReportApiInfo(timeStamp, dfxId);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnScatterElementsWithSorted(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream)
{
    uint64_t timeStamp = NnopbaseMsprofSysTime();
    static NnopbaseDfxId dfxId = {0x60000, __func__, false};

    // Handle non-contiguous tensor workspace
    aclOpExecutor *aclInExecutor = nullptr;
    uint64_t inContWorkspaceSize = 0U;
    NnopbaseGetUnContExecutor(executor, &aclInExecutor, &inContWorkspaceSize);
    if (workspaceSize < inContWorkspaceSize) {
        NnopbaseOpLogE(ACLNN_ERR_PARAM_INVALID, "input workspaceSize must be larger than contiguous size!");
        return ACLNN_ERR_PARAM_INVALID;
    }
    workspaceSize -= inContWorkspaceSize;
    void *inWorkspace = (char *)workspace + workspaceSize;
    if (aclInExecutor != nullptr) {
        static AclnnFunc aclnnContiguous = (AclnnFunc)NnopbaseGetApiFunc("aclnnContiguous");
        NNOPBASE_ASSERT_NOTNULL_RETVAL(aclnnContiguous);
        NNOPBASE_ASSERT_OK_RETVAL(aclnnContiguous(inWorkspace, inContWorkspaceSize, aclInExecutor, stream));
    }

    // Launch kernel
    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseRunWithWorkspace(executor, stream, workspace, workspaceSize));
    NnopbaseReportApiInfo(timeStamp, dfxId);
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
