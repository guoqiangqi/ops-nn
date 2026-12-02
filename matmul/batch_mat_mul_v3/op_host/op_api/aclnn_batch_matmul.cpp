/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_batch_matmul.h"

#include "runtime/runtime/base.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "matmul/common/op_host/op_api/batch_matmul.h"
#include "matmul/common/op_host/op_api/matmul.h"
#include "level0/fill.h"
#include "level0/mul.h"
#include "matmul/common/op_host/op_api/matmul_v2tov3.h"
#include "aclnn_kernels/transdata.h"
#include "matmul/common/op_host/op_api/cube_util.h"
#include "matmul/common/op_host/op_api/matmul_util.h"
#include "matmul/common/op_host/op_api/batch_matmul_util.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "util/math_util.h"

using Ops::Base::CeilAlign;
using Ops::Base::CeilDiv;
using Ops::Base::FloorDiv;

using namespace Ops::NN;
using namespace op;

/* BatchMatMul 算子的完整计算流程如下:
                self            mat2
                 |               |
   reshape/contiguous        reshape/contiguous
                 |               |
                cast            cast
                 |               |
              transdata      transdata
                  \              /
                  batchmatmul_op_V2
                          |
                      transdata
                          |
                        cast
                          |
                       output
*/
namespace {
static const size_t MIN_BMM_RANK = 3;
static const size_t MAX_BMM_RANK = 8;
static const size_t MATRIX_DIM_NUM = 2;
// The WeightNz entry keeps the historical 3-dimension restriction; it is not the general lower bound.
static const size_t MAX_BMM_RANK_WEIGHT_NZ = 3;
static const size_t PENULTIMATE_DIM = 2;
static const size_t LAST_DIM = 1;
static const uint32_t SOC_SPEC_INFO_LEN = 32;
// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16,
                                                                       op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_WEIGHTNZ = {op::DataType::DT_FLOAT16,
                                                                                op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_WITHOUT_BF16 = {op::DataType::DT_FLOAT,
                                                                                    op::DataType::DT_FLOAT16};
static const std::initializer_list<op::DataType> DTYPE_LIST_HALF = {op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static inline bool CheckNotNull(const aclTensor* self, const aclTensor* mat2, const aclTensor* out)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(mat2, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static inline int64_t GetBatchDimFromRight(const op::Shape& shape, size_t dimNum, size_t idxFromRight)
{
    // idxFromRight = 0 means the last batch dim (rank - 3); missing axes are treated as 1.
    if (static_cast<int64_t>(dimNum) < static_cast<int64_t>(MATRIX_DIM_NUM) + 1 + static_cast<int64_t>(idxFromRight)) {
        return 1;
    }
    return shape.GetDim(dimNum - MATRIX_DIM_NUM - 1 - idxFromRight);
}

static bool CheckShape(const aclTensor* selfTensor, const aclTensor* otherTensor, const aclTensor* outTensor,
                       bool allowMultiBatch = true)
{
    auto selfDimNum = selfTensor->GetViewShape().GetDimNum();
    auto otherDimNum = otherTensor->GetViewShape().GetDimNum();
    auto outDimNum = outTensor->GetViewShape().GetDimNum();
    const size_t maxRank = allowMultiBatch ? MAX_BMM_RANK : MAX_BMM_RANK_WEIGHT_NZ;
    if (selfDimNum < MIN_BMM_RANK || otherDimNum < MIN_BMM_RANK || outDimNum < MIN_BMM_RANK || selfDimNum > maxRank ||
        otherDimNum > maxRank || outDimNum > maxRank) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Rank of self, mat2 and out should be in [%zu, %zu], actual self [%zu], mat2 [%zu], out [%zu].",
                MIN_BMM_RANK, maxRank, selfDimNum, otherDimNum, outDimNum);
        return false;
    }
    const op::Shape self = selfTensor->GetViewShape();
    const op::Shape other = otherTensor->GetViewShape();
    const op::Shape out = outTensor->GetViewShape();
    if ((other[otherDimNum - PENULTIMATE_DIM] == 1 || other[otherDimNum - LAST_DIM] == 1) &&
        otherTensor->GetStorageFormat() == Format::FORMAT_FRACTAL_NZ) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The k-axis or n-axis can not be 1.");
        return false;
    }
    // selfDimNum - 1 means self's last dim, and otherDimNum - 2 means mat2's penultimate dim
    if (self[selfDimNum - 1] != other[otherDimNum - PENULTIMATE_DIM]) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "self's last dim and mat2's penultimate dim should be same, self [%ld], mat2 [%ld].",
                self[selfDimNum - LAST_DIM], other[otherDimNum - PENULTIMATE_DIM]);
        return false;
    }
    const size_t expectOutDimNum = std::max(selfDimNum, otherDimNum);
    if (outDimNum != expectOutDimNum) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "out rank should be max(rank(self), rank(mat2)) [%zu], but actual [%zu].",
                expectOutDimNum, outDimNum);
        return false;
    }
    // Batch dims are aligned from the right and broadcast following the PyTorch rules.
    const size_t batchDimNum = outDimNum - MATRIX_DIM_NUM;
    for (size_t i = 0; i < batchDimNum; ++i) {
        const int64_t selfBatchDim = GetBatchDimFromRight(self, selfDimNum, i);
        const int64_t otherBatchDim = GetBatchDimFromRight(other, otherDimNum, i);
        if (selfBatchDim != 1 && otherBatchDim != 1 && selfBatchDim != otherBatchDim) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "self's batch dim and mat2's batch dim cannot broadcast, batch axis from right [%zu], self [%ld], "
                    "mat2 [%ld].",
                    i, selfBatchDim, otherBatchDim);
            return false;
        }
        // 0 is a valid broadcast source (0 vs 1 -> 0), so only a 1-side yields to the other side.
        const int64_t expectBatchDim = (selfBatchDim == 1) ? otherBatchDim : selfBatchDim;
        const int64_t outBatchDim = out.GetDim(outDimNum - MATRIX_DIM_NUM - 1 - i);
        if (outBatchDim != expectBatchDim) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "out's batch dim does not match input broadcast result, batch axis from right [%zu], expected "
                    "[%ld], actual [%ld].",
                    i, expectBatchDim, outBatchDim);
            return false;
        }
    }
    if (out[outDimNum - PENULTIMATE_DIM] != self[selfDimNum - PENULTIMATE_DIM] ||
        out[outDimNum - LAST_DIM] != other[otherDimNum - LAST_DIM]) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "output's shape does not match input, out_m[%ld] must be same with self_m[%ld], "
                "out_n[%ld] must be same with other_n[%ld].",
                out[outDimNum - PENULTIMATE_DIM], self[selfDimNum - PENULTIMATE_DIM], out[outDimNum - LAST_DIM],
                other[otherDimNum - LAST_DIM]);
        return false;
    }
    return true;
}

static bool CheckFormat(const aclTensor* selfTensor, [[maybe_unused]] const aclTensor* otherTensor,
                        const aclTensor* outTensor)
{
    auto selfFormat = selfTensor->GetStorageFormat();
    auto outTensorFormat = outTensor->GetStorageFormat();
    bool noSupportFormat = ((selfFormat == Format::FORMAT_FRACTAL_NZ) ||
                            (outTensorFormat == Format::FORMAT_FRACTAL_NZ));
    if (noSupportFormat) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, " The 'self' or 'out' tensor currently does not support NZ format");
        return false;
    }
    return true;
}

static inline bool CheckBmmResIsEmpty(const aclTensor* out)
{
    // The output shape is the broadcast result of all batch dims plus M/N. When it contains any zero dim the
    // matmul result is empty and the graph can early-return; K == 0 with non-empty M/N must still enter the kernel.
    return out->IsEmpty();
}

static aclnnStatus CheckParamsV2(const aclTensor* self, const aclTensor* mat2, const aclTensor* out,
                                 int8_t cubeMathType)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(self, mat2, out), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内，需要根据api定义校验
    auto archRule = BuildRule();
    CHECK_RET(archRule != nullptr, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(archRule->CheckInput(self, mat2, nullptr, out, cubeMathType), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查self和mat2的shape是否符合要求
    CHECK_RET(CheckShape(self, mat2, out), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查self和out的format是否符合要求
    CHECK_RET(CheckFormat(self, mat2, out), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static inline bool CheckStorageShape(const aclTensor* otherTensor)
{
    auto storageShape = otherTensor->GetStorageShape();
    auto storageShapeDim = storageShape.GetDimNum();
    OP_CHECK(
        storageShapeDim == 5,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Only support mat2 storageShapeDim is 5, which is [%zu].", storageShapeDim),
        return false);
    return true;
}

static inline bool CheckMathType(const aclTensor* self, const aclTensor* mat2, int8_t cubeMathType)
{
    bool selfFloat = self->GetDataType() == DataType::DT_FLOAT;
    bool mat2Float = mat2->GetDataType() == DataType::DT_FLOAT;
    auto promoteType = selfFloat || mat2Float ? DataType::DT_FLOAT : DataType::DT_FLOAT16;
    return CheckCubeMathTypeForMm(promoteType, cubeMathType);
}

bool CheckDtypeValidWeightNz(const aclTensor* self, const aclTensor* mat2, const aclTensor* out, int8_t cubeMathType)
{
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if ((npuArch != NpuArch::DAV_2201) && !IsNpuArch3510Series()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "BatchMatMulWeightNz is unsupported in this NPU arch.");
        return false;
    }
    bool enable16In32Out = NeedEnableFp32Output(self->GetDataType(), mat2->GetDataType(), out->GetDataType(),
                                                cubeMathType);
    OP_CHECK_DTYPE_NOT_SUPPORT(self, DTYPE_SUPPORT_LIST_WEIGHTNZ, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(mat2, DTYPE_SUPPORT_LIST_WEIGHTNZ, return false);
    if (enable16In32Out) {
        OP_CHECK_DTYPE_NOT_SUPPORT(out, DTYPE_SUPPORT_LIST, return false);
    } else {
        OP_CHECK_DTYPE_NOT_SUPPORT(out, DTYPE_SUPPORT_LIST_WEIGHTNZ, return false);
    }
    if (self->GetDataType() != mat2->GetDataType()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "self's dtype [%s] and mat2's dtype [%s] are not equal.",
                op::ToString(self->GetDataType()).GetString(), op::ToString(mat2->GetDataType()).GetString());
        return false;
    }

    if (out->GetDataType() != DataType::DT_FLOAT && self->GetDataType() != out->GetDataType()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "self's dtype [%s] and out's dtype [%s] are not equal.",
                op::ToString(self->GetDataType()).GetString(), op::ToString(out->GetDataType()).GetString());
        return false;
    }
    return true;
}

static aclnnStatus CheckParamsWeightNz(const aclTensor* self, const aclTensor* mat2, const aclTensor* out,
                                       int8_t cubeMathType)
{
    // 错误码等DFX方案细化后刷新，错误日志在check接口内打印
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(self, mat2, out), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内，需要根据api定义校验
    CHECK_RET(CheckDtypeValidWeightNz(self, mat2, out, cubeMathType), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查self和mat2的shape是否符合要求（WeightNz 接口仍只支持 3 维）
    CHECK_RET(CheckShape(self, mat2, out, false), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查mat2的storageshape是否符合要求
    CHECK_RET(CheckStorageShape(mat2), ACLNN_ERR_PARAM_INVALID);

    // 5. 检查cubeMathType
    CHECK_RET(CheckMathType(self, mat2, cubeMathType), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

// 空tensor计算图实现
class BatchmmEmptyTensorGraph : public Ops::NN::MatmulGraphImpl {
public:
    using MatmulGraphImpl::MatmulGraphImpl;

    aclnnStatus PreProcess() override { return ACLNN_SUCCESS; };

    aclnnStatus Impl() override
    {
        // 空Tensor 不做处理
        return ACLNN_SUCCESS;
    };

    aclnnStatus PostProcess() override { return ACLNN_SUCCESS; };

    ~BatchmmEmptyTensorGraph() override = default;
};

// 正常场景计算图实现
class BatchMatmulExecBmmOpGraph : public Ops::NN::MatmulGraphImpl {
public:
    using MatmulGraphImpl::MatmulGraphImpl;

    aclnnStatus PreProcess() override { return ACLNN_SUCCESS; };

    aclnnStatus Impl() override
    {
        // 执行 out = mat1 @ mat2
        bool isBaddbmm = false;
        const aclTensor* out = ExecBmmOpV2(matA, matB, output, cubeMathType, executor, isBaddbmm);
        CHECK_RET(out != nullptr, ACLNN_ERR_INNER_NULLPTR);
        convOut = out;
        return ACLNN_SUCCESS;
    };

    aclnnStatus PostProcess() override
    {
        // cast
        convOut = l0op::Cast(convOut, output->GetDataType(), executor);
        CHECK_RET(convOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

        // ViewCopy
        auto result = l0op::ViewCopy(convOut, output, executor);
        CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_SUCCESS;
    };

    ~BatchMatmulExecBmmOpGraph() override = default;
};

// 创建计算图
std::shared_ptr<MatmulGraphImpl> CreateBatchMatmulGraphImpl(const aclTensor* self, const aclTensor* mat2,
                                                            aclTensor* out, int8_t cubeMathType,
                                                            aclOpExecutor* executor)
{
    std::shared_ptr<MatmulGraphImpl> matmulGraph = nullptr;
    // 空tensor
    if (CheckBmmResIsEmpty(out)) {
        matmulGraph = std::make_shared<BatchmmEmptyTensorGraph>(self, mat2, nullptr, out, nullptr, nullptr,
                                                                cubeMathType, executor);
    } else {
        // 正常场景
        matmulGraph = std::make_shared<BatchMatmulExecBmmOpGraph>(self, mat2, nullptr, out, nullptr, nullptr,
                                                                  cubeMathType, executor);
    }
    return matmulGraph;
}
} // namespace

aclnnStatus aclnnBatchMatMulGetWorkspaceSize(const aclTensor* self, const aclTensor* mat2, aclTensor* out,
                                             int8_t cubeMathType, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnBatchMatMul, DFX_IN(self, mat2, cubeMathType), DFX_OUT(out));

    // 路由cubeMathType4到cubeMathType0, 该接口不支持cubeMathType=4的场景
    cubeMathType = routeCubeMathType4ToCubeMathType0DAV_2201(cubeMathType);

    // 固定写法，参数检查
    auto ret = CheckParamsV2(self, mat2, out, cubeMathType);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    OP_CHECK(uniqueExecutor.get() != nullptr,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_CREATE_EXECUTOR, "Failed to create executor."),
             return ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 空tensor场景
    if (CheckBmmResIsEmpty(out)) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 根据不同的输入选择不同的计算图
    std::shared_ptr<MatmulGraphImpl> matmulGraph = CreateBatchMatmulGraphImpl(self, mat2, out, cubeMathType,
                                                                              uniqueExecutor.get());
    CHECK_RET(matmulGraph != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 执行计算图
    auto executeStatus = matmulGraph->Execute();
    CHECK_RET(executeStatus == ACLNN_SUCCESS, executeStatus);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnBatchMatMul(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnBatchMatMul);
    // 固定写法，调用框架能力，完成计算
    OP_LOGD("Entering aclnnBatchMatmul");
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnBatchMatMulWeightNzGetWorkspaceSize(const aclTensor* self, const aclTensor* mat2, aclTensor* out,
                                                     int8_t cubeMathType, uint64_t* workspaceSize,
                                                     aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnBatchMatMulWeightNz, DFX_IN(self, mat2, cubeMathType), DFX_OUT(out));

    // 路由cubeMathType4到cubeMathType0, 该接口不支持cubeMathType=4的场景
    cubeMathType = routeCubeMathType4ToCubeMathType0DAV_2201(cubeMathType);

    // 固定写法，参数检查
    auto ret = CheckParamsWeightNz(self, mat2, out, cubeMathType);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    OP_CHECK(uniqueExecutor.get() != nullptr,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_CREATE_EXECUTOR, "Failed to create executor."),
             return ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 从最初的接口进入bmm计算
    auto bmmOut = ExecBmmOp(self, mat2, out, cubeMathType, uniqueExecutor.get());
    CHECK_RET(bmmOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (bmmOut->IsEmpty()) {
        // 当输出为空tensor的场景，空tensor处理
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto viewCopyResult = l0op::ViewCopy(bmmOut, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnBatchMatMulWeightNz(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                     aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnBatchMatMulWeightNz);
    // 固定写法，调用框架能力，完成计算
    OP_LOGD("Entering aclnnBatchMatMulWeightNz");
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
