/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
 */

#include <bitset>
#include <cmath>

#include "reduce_logsum_op.h"

// 基础算子 API
// #include "../../../reduce_sum/op_host/op_api/reduce_sum.h"
// #include "../../../log/op_host/op_api/log.h"
#include "math/add/op_api/add.h"
#include "math/sub/op_api/sub.h"
#include "conversion/squeeze/op_host/op_api/squeeze.h"
#include "math/reduce_max/op_api/reduce_max.h"
#include "conversion/masked_fill/op_api/masked_fill.h"
#include "math/abs/op_api/abs.h"
#include "math/equal/op_api/equal.h"
#include "aclnn_kernels/cast.h"
#include "conversion/fill/op_api/fill.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/shape_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_errno.h"
#include "op_api/aclnn_check.h"
#include "aclnn_logsum.h"
#include "op_api/level2_base_caculation.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

// ========== 常量定义 ==========
constexpr size_t MAX_MASK_LEN = 64;
constexpr size_t MAX_DIM_LEN = 8;

// ========== 1. 输入输出类型支持（仅浮点型，LogSum 输入必须为正数）==========

// 基础版本支持的输入类型：仅浮点型
static const std::initializer_list<op::DataType> INPUT_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT,      // FP32
    op::DataType::DT_FLOAT16     // FP16
};

// 910B 版本额外支持 BF16
static const std::initializer_list<op::DataType> INPUT_DTYPE_SUPPORT_LIST_910B = {
    op::DataType::DT_FLOAT,      // FP32
    op::DataType::DT_FLOAT16,    // FP16
    op::DataType::DT_BF16        // BF16（910B 特有）
};

// 输出类型支持
static const std::initializer_list<op::DataType> OUTPUT_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT,
    op::DataType::DT_FLOAT16
};

static const std::initializer_list<op::DataType> OUTPUT_DTYPE_SUPPORT_LIST_910B = {
    op::DataType::DT_FLOAT,
    op::DataType::DT_FLOAT16,
    op::DataType::DT_BF16
};

// ========== 2. 参数校验函数 ==========

/**
 * @brief 检查指针非空
 */
static bool CheckNotNull(const aclTensor* self, const aclIntArray* dim, aclTensor* out)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(dim, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

/**
 * @brief 检查数据类型是否在支持列表中
 */
static bool CheckDtypeValid(const aclTensor* self, aclTensor* out)
{
    auto socVersion = op::GetCurrentPlatformInfo().GetSocVersion();
    
    if (socVersion == op::SocVersion::ASCEND910B ||
        socVersion == op::SocVersion::ASCEND910_93 ||
        socVersion == op::SocVersion::ASCEND910_95) {
        OP_CHECK_DTYPE_NOT_SUPPORT(self, INPUT_DTYPE_SUPPORT_LIST_910B, return false);
        OP_CHECK_DTYPE_NOT_SUPPORT(out, OUTPUT_DTYPE_SUPPORT_LIST_910B, return false);
    } else {
        OP_CHECK_DTYPE_NOT_SUPPORT(self, INPUT_DTYPE_SUPPORT_LIST, return false);
        OP_CHECK_DTYPE_NOT_SUPPORT(out, OUTPUT_DTYPE_SUPPORT_LIST, return false);
    }
    return true;
}

/**
 * @brief 检查类型转换是否合法
 */
static bool CheckPromoteType(const aclTensor* self, aclTensor* out)
{
    // 检查 self 能否转换为 out 的 dtype
    OP_CHECK_RESULT_DTYPE_CAST_FAILED(self->GetDataType(), out->GetDataType(), return false);
    return true;
}

/**
 * @brief 检查维度是否合法（不越界、不重复）
 */
static bool CheckDimValid(const aclTensor* self, const aclIntArray* dim)
{
    auto selfViewShape = self->GetViewShape();
    auto selfDimNum = static_cast<int64_t>(selfViewShape.GetDimNum());
    
    // 标量处理
    if (selfDimNum <= 0) {
        selfDimNum = 1;
    }
    
    // 检查每个 dim 是否在有效范围 [-selfDimNum, selfDimNum-1]
    for (size_t i = 0; i < dim->Size(); i++) {
        int64_t d = dim->operator[](i);
        if (d >= selfDimNum || d < -selfDimNum) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "provided dim %ld not in the range of [%ld, %ld] for tensor with %ld dims",
                d, -selfDimNum, selfDimNum - 1, selfDimNum);
            return false;
        }
    }
    
    // 检查 dim 是否重复
    uint64_t dimMask[64] = {0};
    for (size_t i = 0; i < dim->Size(); i++) {
        int64_t d = dim->operator[](i);
        // 负数转正数
        if (d < 0) {
            d = d + selfDimNum;
        }
        if (dimMask[static_cast<size_t>(d)] == 1) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Dim %ld appears multiple times", dim->operator[](i));
            return false;
        }
        dimMask[static_cast<size_t>(d)] = 1;
    }
    return true;
}

/**
 * @brief 根据 dim 和 keepDim 推导输出 shape
 */
static void InferOutputShape(
    const op::Shape& selfShape, const aclIntArray* dim, bool keepDim, op::Shape& expectShape)
{
    std::bitset<MAX_MASK_LEN> dimMask;
    
    // dim 为空：所有轴都参与规约
    if (dim->Size() == 0) {
        dimMask.flip();
    } else {
        for (size_t i = 0; i < dim->Size(); i++) {
            int64_t index = dim->operator[](i);
            if (index < 0) {
                index += static_cast<int64_t>(selfShape.GetDimNum());
            }
            if (static_cast<size_t>(index) < MAX_MASK_LEN) {
                dimMask.set(static_cast<size_t>(index));
            }
        }
    }
    
    // 构建输出 shape
    for (size_t i = 0; i < selfShape.GetDimNum(); i++) {
        if (!dimMask[i]) {
            // 不参与规约：保留原维度
            expectShape.AppendDim(selfShape.GetDim(i));
        } else if (keepDim) {
            // 参与规约但 keepDim=true：保留为 1
            expectShape.AppendDim(1);
        }
        // keepDim=false 且参与规约：删除该维度（不操作）
    }
}

/**
 * @brief 检查输出 shape 是否符合预期
 */
static bool CheckShape(const aclTensor* self, aclTensor* out, const aclIntArray* dim, bool keepDim)
{
    // 维度上限检查
    OP_CHECK_MAX_DIM(self, MAX_DIM_LEN, return false);
    OP_CHECK_MAX_DIM(out, MAX_DIM_LEN, return false);
    
    // 推导预期 shape
    op::Shape expectShape;
    InferOutputShape(self->GetViewShape(), dim, keepDim, expectShape);
    
    // 对比实际输出 shape
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(out, expectShape, return false);
    return true;
}

/**
 * @brief 综合参数校验
 */
static aclnnStatus CheckParams(
    const aclTensor* self, const aclIntArray* dim, aclTensor* out, bool keepDim)
{
    // 1. 空指针检查
    CHECK_RET(CheckNotNull(self, dim, out), ACLNN_ERR_PARAM_NULLPTR);
    
    // 2. 数据类型支持检查
    CHECK_RET(CheckDtypeValid(self, out), ACLNN_ERR_PARAM_INVALID);
    
    // 3. 类型转换合法性检查
    CHECK_RET(CheckPromoteType(self, out), ACLNN_ERR_PARAM_INVALID);
    
    // 4. 维度合法性检查
    CHECK_RET(CheckDimValid(self, dim), ACLNN_ERR_PARAM_INVALID);
    
    // 5. 输出 shape 检查
    CHECK_RET(CheckShape(self, out, dim, keepDim), ACLNN_ERR_PARAM_INVALID);
    
    return ACLNN_SUCCESS;
}

// ========== 3. 辅助函数 ==========

/**
 * @brief 用标量值填充输出张量（用于空 tensor 处理）
 */
static aclnnStatus FillScalar(aclTensor* out, float val, aclOpExecutor* executor)
{
    // 构造 shape tensor
    FVector<int64_t> shape = FillScalarGetShapeValue(out);
    auto dims = executor->ConvertToTensor(shape.data(), shape.size(), DataType::DT_INT64);
    auto shapeArray = executor->AllocIntArray(shape.data(), shape.size());
    
    // 构造标量值 tensor
    FVector<float> valVector = {val};
    auto valTensor = executor->ConvertToTensor(valVector.data(), valVector.size(), out->GetDataType());
    
    // 调用 Fill 算子
    auto fillOut = l0op::Fill(dims, valTensor, shapeArray, executor);
    CHECK_RET(fillOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    // 拷贝到输出
    auto viewCopyResult = l0op::ViewCopy(fillOut, out, executor);
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    return ACLNN_SUCCESS;
}

/**
 * @brief 处理空 tensor 输入
 */
static bool IsEmptyTensor(const aclTensor* self)
{
    auto shape = self->GetViewShape();
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        if (shape.GetDim(i) == 0) {
            return true;
        }
    }
    return self->GetSize() == 0;
}

// ========== 4. 核心实现：LogSum GetWorkspaceSize ==========

aclnnStatus aclnnLogSumGetWorkspaceSize(
    const aclTensor* self,
    const aclIntArray* dim,
    bool keepDim,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    
    // DFX 打点（性能分析）
    L2_DFX_PHASE_1(aclnnLogSum, DFX_IN(self, dim, keepDim), DFX_OUT(out));
    
    // 创建 Executor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    
    // 参数校验
    auto ret = CheckParams(self, dim, out, keepDim);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    
    // ========== 空 Tensor 处理 ==========
    // LogSum(空) = log(0) = -INF
    if (IsEmptyTensor(self)) {
        ret = FillScalar(out, -INFINITY, uniqueExecutor.get());
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
        *workspaceSize = 0UL;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    
    // ========== 步骤 1: 转连续内存 ==========
    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    // ========== 步骤 2: 类型提升（FP16/BF16 -> FP32）==========
    // LogSum 不需要复杂的数值稳定，但统一用 FP32 计算保证精度
    auto computeType = op::DataType::DT_FLOAT;
    auto selfCasted = selfContiguous;
    
    if (self->GetDataType() != op::DataType::DT_FLOAT) {
        selfCasted = l0op::Cast(selfContiguous, computeType, uniqueExecutor.get());
        CHECK_RET(selfCasted != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    
    // ========== 步骤 3: 处理 dim 为空的情况 ==========
    const aclIntArray* normDim = dim;
    int64_t allDims[MAX_DIM_LEN];
    
    if (dim->Size() == 0) {
        // 空数组表示对所有维度规约
        auto shape = self->GetViewShape();
        for (size_t i = 0; i < shape.GetDimNum() && i < MAX_DIM_LEN; i++) {
            allDims[i] = static_cast<int64_t>(i);
        }
        normDim = uniqueExecutor->AllocIntArray(allDims, shape.GetDimNum());
    }
    
    // ========== 步骤 4: 执行 ReduceSum（核心规约）==========
    // 注意：LogSum 不需要 LogSumExp 的数值稳定技巧（减 max）
    // 直接求和，然后取对数
    
    auto sumResult = l0op::ReduceSum(selfCasted, normDim, keepDim, uniqueExecutor.get());
    CHECK_RET(sumResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    // ========== 步骤 5: 执行 Log（元素级自然对数）==========
    // 数学公式: LogSum(x) = log(sum(x))
    // 注意：sumResult 必须全为正数，否则产生 nan 或 -inf
    
    auto logResult = l0op::Log(sumResult, uniqueExecutor.get());
    CHECK_RET(logResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    // ========== 步骤 6: 类型转换回输出类型 ==========
    aclTensor* finalResult = logResult;
    
    if (out->GetDataType() != computeType) {
        finalResult = l0op::Cast(logResult, out->GetDataType(), uniqueExecutor.get());
        CHECK_RET(finalResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    //  // Todo: 调用logSumExp算子kernel
    // auto logSumExpOpOut = l0op::ReduceLogSumOp(selfSubMax, dim, keepDim, uniqueExecutor.get());
    // CHECK_RET(logSumExpOpOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    // ========== 步骤 7: 拷贝到输出（处理非连续内存）==========
    auto viewCopyResult = l0op::ViewCopy(finalResult, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    // ========== 步骤 8: 获取 workspace 大小并释放 executor ==========
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    
    return ACLNN_SUCCESS;
}

// ========== 5. 执行函数 ==========

aclnnStatus aclnnLogSum(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnLogSum);
    
    // 调用框架执行能力
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
