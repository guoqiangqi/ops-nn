/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// LpNormReduce_package/op_api/lp_norm_reduce_aclnn.cpp
// =============================================================================
//
// ROLE: Hand-written ACLNN API layer for LpNormReduce.
//   基于 op_build 自动生成桩（build/autogen/aclnn_lp_norm_reduce.cpp）改造，
//   Nnopbase 执行器机制（ACLNN_WITH_BINARY 资源段 / 事件上报 / executor 生命周期）
//   与 autogen 逐字一致；仅对 aclnnLpNormReduceGetWorkspaceSize 做两处缺陷修复：
//
//   [缺陷1·类型A] axes 空 aclIntArray（num==0）被框架 561103 拒绝（102 条正向用例
//   NO_OUTPUT）。spec.yaml 语义 axes=[] → 全部维度归约（输出标量），canndev
//   LpNormReduceInfer（math_ops.cc）对空 axes 同口径展开为全轴 [0..rank-1]。
//   修复：op_api 层在 axesOptional 为空（nullptr 或 num==0）时翻译为显式全轴
//   再下 executor——语义等价（host tiling ParseAttrs 对空/全轴二者归一结果一致），
//   规避框架执行器不接受空 aclIntArray 的限制。
//
//   [缺陷3·负向] 错误输出 shape 未校验（L2_exc_shape_008/009 照常执行）。
//   修复：GetWorkspaceSize 增加 out shape 与期望推导 shape 的一致性校验
//   （aclnn 标准实践；期望 shape 按 canndev LpNormReduceInfer 口径推导：
//   空 axes→全归约、负轴 +rank 归一、keepdim→归约维保留 1 否则删除），
//   不匹配返回 ACLNN_ERR_PARAM_INVALID(161002)。
//
// BUILD: 由 CMakeLists.txt 在 op_build 之后 configure_file(COPYONLY) 覆盖
//   ${AUTO_GEN_DIR}/aclnn_lp_norm_reduce.cpp（与 op_proto 覆盖同一机制）。
// =============================================================================

#include <string.h>
#include <string>
#include <vector>
#include "base/err_msg.h"
#include "graph/types.h"
#include "aclnn_lp_norm_reduce.h"
// aclTensor/aclIntArray C++ 类访问（GetViewShape / Size / operator[]，
// canndev op_api 层标准依赖；符号由 libnnopbase.so 导出，经 libopapi.so 传递解析）
#include "opdev/common_types.h"
#include "opdev/op_log.h"

#ifdef ACLNN_WITH_BINARY
#include <vector>
#include <tuple>
#include <map>
#include "graph/ascend_string.h"
#include "LpNormReduce_op_resource.h"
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
    SOC_VERSION_MC61AM21A = 10, // 9 is deprecated
    SOC_VERSION_MC62CM12A = 11,
    SOC_VERSION_BS9SX2A = 12,
    SOC_VERSION_ASCEND910_96 = 13,
    SOC_VERSION_KIRINX90 = 14,
    SOC_VERSION_KIRIN9030 = 15,
    SOC_VERSION_ASCEND350 = 16,
    SOC_VERSION_INVALID = 99
};
enum NnopbaseAttrDtype {
    kNnopbaseBool = 0U,
    kNnopbaseFloat,
    kNnopbaseInt,
    kNnopbaseString,
    kNnopbaseAttrEnd
};
uint32_t socSupportList[] = {SOC_VERSION_ASCEND950};
uint32_t socSupportListLen = 1;

static const char *socNameList[] = {"ascend950"};
static const size_t socNameListLen = 1;
TensorDesc inputDesc0_0[1] =
    {{ge::DT_FLOAT16, ge::FORMAT_ND}};
TensorDesc inputDesc0_1[1] =
    {{ge::DT_FLOAT, ge::FORMAT_ND}};
TensorDesc outputDesc0_0[1] =
    {{ge::DT_FLOAT16, ge::FORMAT_ND}};
TensorDesc outputDesc0_1[1] =
    {{ge::DT_FLOAT, ge::FORMAT_ND}};
SupportInfo list0_0 = {inputDesc0_0, 1, outputDesc0_0, 1};
SupportInfo list0_1 = {inputDesc0_1, 1, outputDesc0_1, 1};
SupportInfo supportInfo0[2] = {list0_0, list0_1};
OpSocSupportInfo socSupportInfo0= {supportInfo0, 2};

OpSocSupportInfo opSocSupportList[1] = {socSupportInfo0};
OpSupportList supportList = {opSocSupportList, 1};

[[maybe_unused]] uint32_t NNOPBASE_LpNormReduce = 0U;
} // namespace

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
extern aclnnStatus __attribute__((weak)) NnopbaseAddIgnoreContiguousDynamicInput(void *executor,
    const aclTensorList *tensor_list, const uint32_t index);
extern aclnnStatus NnopbaseAddDynamicOutput(void *executor, const aclTensorList *tensor_list, const uint32_t index);
extern aclnnStatus NnopbaseAddAttrWithDtype(void *executor, void *attrAddr, size_t attrLen,
    const size_t index, const NnopbaseAttrDtype dtype);
extern aclnnStatus NnopbaseAddIntArrayAttr(void *executor, const aclIntArray* array, const size_t index);
extern aclnnStatus NnopbaseAddFloatArrayAttr(void *executor, const aclFloatArray* array, const size_t index);
extern aclnnStatus NnopbaseAddBoolArrayAttr(void *executor, const aclBoolArray* array, const size_t index);
extern aclnnStatus NnopbaseAddArrayAttrWithDtype(void *executor, void *array, const size_t len,
    const size_t elementSize, const size_t index, const NnopbaseAttrDtype dtype);
extern uint64_t NnopbaseMsprofSysTime();
extern const char* __attribute__((weak)) NnopbaseGetSocName();
extern aclnnStatus NnopbaseAddTilingId(void *executor, NnopbaseDfxId *tilingId);
extern void NnopbaseReportApiInfo(const uint64_t beginTime, NnopbaseDfxId &dfxId);
extern aclnnStatus NnopbaseRunForWorkspace(void *executor, uint64_t *workspaceLen);
extern aclnnStatus NnopbaseRunWithWorkspace(void *executor, aclrtStream stream, void *workspace,
    uint64_t workspaceSize);
extern aclnnStatus NnopbaseAddSupportList(void *executor, OpSupportList *list, uint32_t *socSupportList,
    size_t socSupportListLen);
extern aclnnStatus __attribute__((weak)) NnopbaseAddSocNameList(void *executor, OpSupportList *list,
    const char * const *socNameList, size_t socNameListLen);
extern aclnnStatus NnopbaseAddScalarInput(void *executor, const aclScalar *scalar, const uint32_t index,
    const int32_t srcIndex, const ge::DataType dtype);
extern aclnnStatus NnopbaseAddScalarListInput(void *executor, const aclScalarList *scalarList,
    const uint32_t index, const int32_t srcIndex, const ge::DataType dtype);
extern void NnopbaseAddOpTypeId(void *executor, const uint32_t opTypeId);
extern aclnnStatus __attribute__((weak)) NnopbaseAddParamName(void *executor, const uint32_t index,
    const char *name, const bool isInput);
extern aclnnStatus __attribute__((weak)) NnopbaseSetFormatMatchMode(void *executor, const uint32_t mode);
extern aclnnStatus NnopbaseSetRef(void *executor, const size_t inputIrIdx, const size_t outputIrIdx);
extern void __attribute__((weak)) NnopbaseSetMatchArgsFlag(void *executor);
extern bool __attribute__((weak)) NnopbaseMatchArgs(void *executor, uint64_t *workspaceLen);
extern void __attribute__((weak)) NnopbaseSetParamCheckMode(void *executor, const uint32_t mode);
extern aclnnStatus NnopbaseGetUnContiguousTensors(void *executor, const aclTensorList **inTensors);
extern aclnnStatus NnopbaseSetUnContExecutor(void *executor, aclOpExecutor *inExe, const size_t inWsSize);
extern aclnnStatus NnopbaseGetUnContExecutor(void *executor, aclOpExecutor **inExe, size_t *inWsSize);
extern aclnnStatus NnopbaseGetRefUnContiguousTensors(void *executor, const aclTensorList **unContTensors,
    const aclTensorList **contTensors);
extern aclnnStatus NnopbaseSetViewCopyExecutor(void *executor, aclOpExecutor *exe);
extern aclnnStatus NnopbaseGetViewCopyExecutor(void *executor, aclOpExecutor **inExe);
extern aclnnStatus NnopbaseReleaseRefContiguousTensors(void *executor, const aclTensorList **tensors);
extern void *NnopbaseGetApiFunc(const char *funcName);
using AclnnContiguousGetWorkspaceSizeFunc = aclnnStatus (*)(const aclTensorList *, uint64_t *, aclOpExecutor **);
using AclnnViewCopyGetWorkspaceSizeFunc = aclnnStatus (*)(const aclTensorList *, const aclTensorList *,
    uint64_t *, aclOpExecutor **);
using AclnnFunc = aclnnStatus (*)(void *, uint64_t, aclOpExecutor *, aclrtStream);

#define ACLNN_SUCCESS  0
#define ACLNN_ERR_PARAM_NULLPTR 161001
#define ACLNN_ERR_PARAM_INVALID 161002
#define NNOPBASE_INVALID_ARGUMENT "EZ1010"

#define NNOPBASE_ASSERT_OK_RETVAL(v)                                    \
    do {                                                                \
        const aclnnStatus _chk_stutus = (v);                            \
        if (_chk_stutus != ACLNN_SUCCESS) {                             \
            NnopbaseOpLogE(_chk_stutus, #v);                            \
            return _chk_stutus;                                         \
        }                                                               \
    } while (false)

#define NNOPBASE_ASSERT_NOTNULL_RETVAL(v)                               \
    do {                                                                \
        if ((v) == nullptr) {                                           \
            NnopbaseOpLogE(ACLNN_ERR_PARAM_NULLPTR, #v " != nullptr");  \
            return ACLNN_ERR_PARAM_NULLPTR;                             \
        }                                                               \
    } while (false)

// =============================================================================
// out shape 一致性校验（aclnn 标准实践）
// =============================================================================
// 期望 shape 推导口径 = canndev LpNormReduceInfer（math_ops.cc）：
//   - axes 空（nullptr/num==0）→ 全部维度参与归约；
//   - 负轴按 +rank(x) 归一（canndev: indice = (a < 0) ? a + dim_num : a）；
//   - keepdim=true → 归约维以 size=1 保留；false → 归约维删除；
//   - 逐维独立判归约（与 canndev find() 成员判定一致，重复轴自然幂等）。
// 与 spec.yaml shape_rule / golden._normalize_axes 口径一致。
// 注：axes 越界值（归一后仍不在 [0, rank)）不参与任何维的归约判定——与 canndev
// InferShape 行为一致；此类输入由 host tiling PushOneAxis 值域校验拒绝，不影响
// 本校验的拒绝语义（两条负向用例均按 shape 不匹配拒绝）。
// =============================================================================
static bool CheckOutShapeConsistency(const aclTensor *x, const aclIntArray *axesOptional,
                                     const bool keepdim, const aclTensor *out)
{
    const op::Shape &xShape = x->GetViewShape();
    const op::Shape &outShape = out->GetViewShape();
    const int64_t rank = static_cast<int64_t>(xShape.GetDimNum());
    const uint64_t axesNum = (axesOptional == nullptr) ? 0U : axesOptional->Size();

    std::vector<int64_t> expectedDims;
    expectedDims.reserve(static_cast<size_t>(rank));
    for (int64_t i = 0; i < rank; ++i) {
        bool isReduced = (axesNum == 0U); // 空 axes = 全归约（canndev InferShape 口径）
        if (!isReduced) {
            for (uint64_t k = 0U; k < axesNum; ++k) {
                int64_t axis = (*axesOptional)[k];
                if (axis < 0) {
                    axis += rank; // 负轴归一
                }
                if (axis == i) {
                    isReduced = true;
                    break;
                }
            }
        }
        if (!isReduced) {
            expectedDims.push_back(xShape.GetDim(static_cast<size_t>(i)));
        } else if (keepdim) {
            expectedDims.push_back(1);
        }
    }

    bool match = (outShape.GetDimNum() == expectedDims.size());
    if (match) {
        for (size_t i = 0; i < expectedDims.size(); ++i) {
            if (outShape.GetDim(i) != expectedDims[i]) {
                match = false;
                break;
            }
        }
    }
    if (!match) {
        std::string expectedDesc = "(";
        std::string outDesc = "(";
        for (size_t i = 0; i < expectedDims.size(); ++i) {
            if (i != 0) {
                expectedDesc += ",";
            }
            expectedDesc += std::to_string(expectedDims[i]);
        }
        for (size_t i = 0; i < outShape.GetDimNum(); ++i) {
            if (i != 0) {
                outDesc += ",";
            }
            outDesc += std::to_string(outShape.GetDim(i));
        }
        expectedDesc += ")";
        outDesc += ")";
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "[LpNormReduce] The shape of out %s does not match the expected reduced shape %s "
                "(keepdim=%d, axes count=%llu, x rank=%lld).",
                outDesc.c_str(), expectedDesc.c_str(), static_cast<int>(keepdim),
                static_cast<unsigned long long>(axesNum), static_cast<long long>(rank));
        REPORT_INNER_ERR_MSG("EZ9999",
                             "[LpNormReduce] The shape of out %s does not match the expected reduced shape %s "
                             "(keepdim=%d, axes count=%llu, x rank=%lld).",
                             outDesc.c_str(), expectedDesc.c_str(), static_cast<int>(keepdim),
                             static_cast<unsigned long long>(axesNum), static_cast<long long>(rank));
    }
    return match;
}

aclnnStatus aclnnLpNormReduceGetWorkspaceSize(
    const aclTensor *x,
    int64_t p,
    const aclIntArray *axesOptional,
    bool keepdim,
    double epsilon,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    uint64_t timeStamp = NnopbaseMsprofSysTime();
#ifdef ACLNN_WITH_BINARY
    static uint32_t LpNormReduceOpTypeId = op::GenOpTypeId("LpNormReduce", LpNormReduce_RESOURCES);
#endif
    static NnopbaseDfxId dfxId = {0x60000, __func__, false};
    static NnopbaseDfxId tilingId = {0x60000, "aclnnLpNormReduceTiling", false};
    void *nnopExecutor;
    static void *executorSpace = NULL;
    const char *opType = "LpNormReduce";
    char inputDesc[] = {1};
    char outputDesc[] = {1};
    char attrDesc[] = {0, 0, 0, 0};

    NNOPBASE_ASSERT_NOTNULL_RETVAL(x);
    NNOPBASE_ASSERT_NOTNULL_RETVAL(out);

    // 输出 shape 与期望推导 shape 一致性校验：
    // L2_exc_shape_008/009（声明错误 out shape）此前照常执行（潜在越界写），
    // 现按 aclnn 标准实践拒绝（ACLNN_ERR_PARAM_INVALID，语义对应
    // ACL_ERROR_SHAPE_NOT_MATCH：非法 out shape 不得进入执行）。
    if (!CheckOutShapeConsistency(x, axesOptional, keepdim, out)) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (!executorSpace) {
        NNOPBASE_ASSERT_OK_RETVAL(NnopbaseCreateExecutorSpace(&executorSpace));
    }
    nnopExecutor = NnopbaseGetExecutor(executorSpace, opType, inputDesc, sizeof(inputDesc) / sizeof(char), outputDesc,
                                       sizeof(outputDesc) / sizeof(char), attrDesc, sizeof(attrDesc) / sizeof(char));
    NNOPBASE_ASSERT_NOTNULL_RETVAL(nnopExecutor);
    NNOPBASE_ASSERT_NOTNULL_RETVAL(executor);
    *executor = reinterpret_cast<aclOpExecutor *>(nnopExecutor);
    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddTilingId(*executor, &tilingId));
    if (NnopbaseSetMatchArgsFlag != NULL) {
        NnopbaseSetMatchArgsFlag(*executor);
    }
#ifdef ACLNN_WITH_BINARY
    NnopbaseAddOpTypeId(*executor, LpNormReduceOpTypeId);
#endif
    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddInput(*executor, x, 0));
    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddAttrWithDtype(*executor, static_cast<void*>(&p), sizeof(int64_t),
        0, kNnopbaseInt));
    // axes 翻译：空 aclIntArray（nullptr / num==0，语义=全部维度
    // 归约，spec.yaml 与 canndev LpNormReduceInfer 同口径）在 op_api 层展开为
    // 显式全轴 [0..rank-1] 再下 executor——框架 NnopbaseAddIntArrayAttr 不接受空
    // aclIntArray（561103，102 条正向用例因此 NO_OUTPUT）；显式全轴与空 axes 在
    // host tiling ParseAttrs 中归一为同一 reduceAxes，语义等价。
    // 实现口径：经 aclCreateIntArray 构造框架数组后走 NnopbaseAddIntArrayAttr
    // （与非空路径同一调用，TTK 即以 aclCreateIntArray 创建数组传入，两半均为
    // 已验证路径）；数组以 RAII 守卫持有至函数返回（与 CANN 官方示例
    // "GetWorkspaceSize 返回后销毁"的生命周期窗口一致）。
    {
        struct AclIntArrayGuard {
            aclIntArray *ptr;
            ~AclIntArrayGuard() {
                if (ptr != nullptr) {
                    (void)aclDestroyIntArray(ptr);
                }
            }
        };
        const uint64_t axesNum = (axesOptional == nullptr) ? 0U : axesOptional->Size();
        const op::Shape &xViewShape = x->GetViewShape();
        const uint64_t xRank = static_cast<uint64_t>(xViewShape.GetDimNum());
        const bool translateToFullAxes = (axesNum == 0U) && (xRank > 0U) &&
            (xRank <= static_cast<uint64_t>(op::MAX_DIM_NUM));
        int64_t fullAxes[op::MAX_DIM_NUM];
        AclIntArrayGuard fullAxesGuard = {nullptr};
        if (translateToFullAxes) {
            for (uint64_t i = 0U; i < xRank; ++i) {
                fullAxes[i] = static_cast<int64_t>(i);
            }
            fullAxesGuard.ptr = aclCreateIntArray(fullAxes, xRank);
            NNOPBASE_ASSERT_NOTNULL_RETVAL(fullAxesGuard.ptr);
        }
        if (axesNum > 0U) {
            NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddIntArrayAttr(*executor, axesOptional, 1));
        } else if (fullAxesGuard.ptr != nullptr) {
            NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddIntArrayAttr(*executor, fullAxesGuard.ptr, 1));
        } else {
            // rank=0（超 Interface rank∈[1,8] 契约）：维持 autogen 原 attr 缺省值
            // 路径（不改变既有行为，由下游约束处理）。
            static int64_t axesOptionalDef[] = {};
            static size_t axesOptionalLen = 1;
            NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddArrayAttrWithDtype(
                *executor, static_cast<void*>(axesOptionalDef), axesOptionalLen,
                sizeof(int64_t), 1, kNnopbaseInt));
        }
    }
    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddAttrWithDtype(*executor, static_cast<void*>(&keepdim), sizeof(bool),
        2, kNnopbaseBool));
    float tmp3 = static_cast<float>(epsilon);
    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddAttrWithDtype(*executor, static_cast<void*>(&tmp3), sizeof(float),
        3, kNnopbaseFloat));
    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddOutput(*executor, out, 0));
    if (NnopbaseMatchArgs != NULL) {
        if (NnopbaseMatchArgs(*executor, workspaceSize)) {
            NnopbaseReportApiInfo(timeStamp, dfxId);
            return ACLNN_SUCCESS;
        }
    }
    if (NnopbaseAddParamName != NULL) {
        NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddParamName(*executor, 0, "x", true));
        NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddParamName(*executor, 0, "out", false));
    }
    if (NnopbaseAddSocNameList != NULL) {
        NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddSocNameList(*executor, &supportList, socNameList, socNameListLen));
    } else {
        NNOPBASE_ASSERT_OK_RETVAL(NnopbaseAddSupportList(*executor, &supportList, socSupportList, socSupportListLen));
    }

    uint64_t inContWorkspaceSize = 0U;
    const aclTensorList *inUnContTensors = nullptr;
    aclOpExecutor *aclInExecutor = nullptr;
    NnopbaseGetUnContiguousTensors(*executor, &inUnContTensors);
    if (inUnContTensors != nullptr) {
        static AclnnContiguousGetWorkspaceSizeFunc aclnnContiguousGetWorkspaceSize =
            (AclnnContiguousGetWorkspaceSizeFunc)NnopbaseGetApiFunc("aclnnContiguousGetWorkspaceSize");
        NNOPBASE_ASSERT_NOTNULL_RETVAL(aclnnContiguousGetWorkspaceSize);
        NNOPBASE_ASSERT_OK_RETVAL(aclnnContiguousGetWorkspaceSize(inUnContTensors, &inContWorkspaceSize,
            &aclInExecutor));
        NnopbaseSetUnContExecutor(*executor, aclInExecutor, inContWorkspaceSize);
    }

    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseRunForWorkspace(*executor, workspaceSize));
    *workspaceSize += inContWorkspaceSize;
    NnopbaseReportApiInfo(timeStamp, dfxId);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnLpNormReduce(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream)
{
    uint64_t timeStamp = NnopbaseMsprofSysTime();
    static NnopbaseDfxId dfxId = {0x60000, __func__, false};
    uint64_t inContWorkspaceSize = 0U;
    aclOpExecutor *aclInExecutor = nullptr;
    void *inWorkspace = nullptr;
    NnopbaseGetUnContExecutor(executor, &aclInExecutor, &inContWorkspaceSize);
    if (workspaceSize < inContWorkspaceSize) {
        const std::string value = std::to_string(workspaceSize);
        const std::string requiredSize = std::to_string(inContWorkspaceSize);
        const std::string reason = std::string("The passed workspace size ") + value +
            " does not meet the minimum workspace size " + requiredSize +
            " actually required by the AutoContiguous API";
        const std::vector<const char*> msgKey = {"value", "paraName", "reason"};
        const std::vector<const char*> msgValue = {value.c_str(), "workspaceSize", reason.c_str()};
        REPORT_PREDEFINED_ERR_MSG(NNOPBASE_INVALID_ARGUMENT, msgKey, msgValue);
        return ACLNN_ERR_PARAM_INVALID;
    }
    workspaceSize -= inContWorkspaceSize;
    inWorkspace = (char *)workspace + workspaceSize;
    if (aclInExecutor != nullptr) {
        static AclnnFunc aclnnContiguous = (AclnnFunc)NnopbaseGetApiFunc("aclnnContiguous");
        NNOPBASE_ASSERT_NOTNULL_RETVAL(aclnnContiguous);
        NNOPBASE_ASSERT_OK_RETVAL(aclnnContiguous(inWorkspace, inContWorkspaceSize, aclInExecutor, stream));
    }
    NNOPBASE_ASSERT_OK_RETVAL(NnopbaseRunWithWorkspace(executor, stream, workspace, workspaceSize));
    NnopbaseReportApiInfo(timeStamp, dfxId);
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
