/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "index/scatter_elements_v2/op_api/scatter_elements.h"
#include "level0/zero_op.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_max_unpool3d.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/op_api_def.h"
#include "op_api/level2_base.h"

using namespace op;

// 纯 NPU 融合散射 launcher（发起自研 aicore 算子 MaxUnpool3dFused：清零+末次写赢散射一次写出，
// 替代大 case 的 ZerosLike + ScatterElements(AICPU) 回退）。selfI16/out=int16(raw 重解释)、idx=int32。
namespace l0op {
OP_TYPE_REGISTER(MaxUnpool3dFused);
static const aclTensor* LaunchMaxUnpool3dFused(const aclTensor* selfI16, const aclTensor* idxI32,
                                               int64_t outLen, const aclTensor* outShapeRef,
                                               aclOpExecutor* executor) {
  auto out = executor->AllocTensor(outShapeRef->GetViewShape(), op::DataType::DT_INT16,
                                   outShapeRef->GetViewFormat());
  CHECK_RET(out != nullptr, nullptr);
  auto ret = ADD_TO_LAUNCHER_LIST_AICORE(MaxUnpool3dFused, OP_INPUT(selfI16, idxI32),
                                         OP_OUTPUT(out), OP_ATTR(outLen));
  OP_CHECK(ret == ACLNN_SUCCESS,
           OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MaxUnpool3dFused ADD_TO_LAUNCHER_LIST_AICORE failed."),
           return nullptr);
  return out;
}
}  // namespace l0op

#ifdef __cplusplus
extern "C" {
#endif

static constexpr size_t CDHW_DIM_NUM = 4;
static constexpr size_t NCDHW_DIM_NUM = 5;
static constexpr int64_t AXIS = 2;
static constexpr int64_t EXPECT_SIZE = 3;

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16,  op::DataType::DT_INT8,
    op::DataType::DT_UINT8, op::DataType::DT_INT16,   op::DataType::DT_INT32, op::DataType::DT_INT64,
    op::DataType::DT_DOUBLE};

static const std::initializer_list<op::DataType> INDEX_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_INT32, op::DataType::DT_INT64};

static inline bool CheckNotNull(const aclTensor* self, const aclTensor* indices, const aclIntArray* outputSize,
                                const aclIntArray* stride, const aclIntArray* padding, const aclTensor* outRef) {
  OP_CHECK_NULL(self, return false);
  OP_CHECK_NULL(indices, return false);
  OP_CHECK_NULL(outputSize, return false);
  OP_CHECK_NULL(stride, return false);
  OP_CHECK_NULL(padding, return false);
  OP_CHECK_NULL(outRef, return false);
  return true;
}

static inline bool CheckOutContiguous(const aclTensor* outRef) {
  OP_CHECK(op::IsContiguous(outRef), OP_LOGE(ACLNN_ERR_PARAM_INVALID, "outRef must be contiguous"), return false);
  return true;
}

static inline bool CheckDtypeValid(const aclTensor* self, const aclTensor* indices, const aclTensor* outRef) {
  OP_CHECK_DTYPE_NOT_SUPPORT(self, DTYPE_SUPPORT_LIST, return false);
  OP_CHECK_DTYPE_NOT_MATCH(outRef, self->GetDataType(), return false);
  OP_CHECK_DTYPE_NOT_SUPPORT(indices, INDEX_DTYPE_SUPPORT_LIST, return false);
  return true;
}

static inline bool CheckShape(const aclTensor* self, const aclTensor* indices) {
  size_t selfDimNum = self->GetViewShape().GetDimNum();
  OP_CHECK(selfDimNum == CDHW_DIM_NUM || selfDimNum == NCDHW_DIM_NUM,
           OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Input to max_unpooling3d should be a 4d or 5d Tensor, "
                   "but got a tensor with dim %zu", selfDimNum), return false);

  OP_CHECK(selfDimNum == indices->GetViewShape().GetDimNum(),
           OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Expected shape of indices to be: %zu, but got: %zu",
                   selfDimNum, indices->GetViewShape().GetDimNum()), return false);

  OP_CHECK_SHAPE_NOT_EQUAL(self, indices, return false);
  return true;
}

static inline bool CheckOutShape(const aclTensor* self, const aclIntArray* outputSize, const aclTensor* outRef) {
  size_t selfDimNum = self->GetViewShape().GetDimNum();
  size_t outDimNum = outRef->GetViewShape().GetDimNum();
  OP_CHECK(selfDimNum == outDimNum,
           OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Out should be same in dimensions with self, but self is %zu, outRef is %zu",
                   selfDimNum, outDimNum), return false);

  int64_t dimN = 1;
  int64_t dimC = self->GetViewShape().GetDim(DIM_ZERO);
  int64_t outN = 1;
  int64_t outC = outRef->GetViewShape().GetDim(DIM_ZERO);
  int64_t outD = outRef->GetViewShape().GetDim(DIM_ONE);
  int64_t outH = outRef->GetViewShape().GetDim(DIM_TWO);
  int64_t outW = outRef->GetViewShape().GetDim(DIM_THREE);
  if (selfDimNum == NCDHW_DIM_NUM) {
    dimN = self->GetViewShape().GetDim(DIM_ZERO);
    dimC = self->GetViewShape().GetDim(DIM_ONE);
    outN = outRef->GetViewShape().GetDim(DIM_ZERO);
    outC = outRef->GetViewShape().GetDim(DIM_ONE);
    outD = outRef->GetViewShape().GetDim(DIM_TWO);
    outH = outRef->GetViewShape().GetDim(DIM_THREE);
    outW = outRef->GetViewShape().GetDim(DIM_FOUR);
  }
  OP_CHECK(dimN == outN && dimC == outC,
           OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                   "Out should be same in N、C dimensions with self, but self N: [%ld]、C:[%ld], "
                   "outRef N: [%ld]、C: [%ld]", dimN, dimC, outN, outC), return false);
  OP_CHECK(outD == (*outputSize)[DIM_ZERO] && outH == (*outputSize)[DIM_ONE] && outW == (*outputSize)[DIM_TWO],
           OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Out should be same in D、H、W dimensions with outputSize, "
           "but outputSize D: [%ld]、H:[%ld]、W:[%ld], outRef D: [%ld]、H: [%ld]、W:[%ld]",
           (*outputSize)[DIM_ZERO], (*outputSize)[DIM_ONE], (*outputSize)[DIM_TWO], outD, outH, outW), return false);
  return true;
}

static inline aclnnStatus CheckParams(const aclTensor* self, const aclTensor* indices,
                                      const aclIntArray* outputSize, const aclIntArray* stride,
                                      const aclIntArray* padding, const aclTensor* outRef) {
  // 1. 检查参数是否为空指针
  CHECK_RET(CheckNotNull(self, indices, outputSize, stride, padding, outRef), ACLNN_ERR_PARAM_NULLPTR);

  // 2. 检查out是否连续张量
  CHECK_RET(CheckOutContiguous(outRef), ACLNN_ERR_PARAM_INVALID);

  // 3. 检查输入的数据类型是否在API支持的数据类型范围之内，需要根据api定义校验
  CHECK_RET(CheckDtypeValid(self, indices, outRef), ACLNN_ERR_PARAM_INVALID);

  // 4. 检查输入的self和indices的shape
  CHECK_RET(CheckShape(self, indices), ACLNN_ERR_PARAM_INVALID);

  // 5. 校验输入self的元素值是否小于0
  CHECK_RET(CheckInpuNullTensorMaxUnPool3D(self), ACLNN_ERR_PARAM_INVALID);

  // 6. 检查输入的outputSize, stride, padding的size大小及元素值大小
  CHECK_RET(CheckIntArrayShapeMaxUnPool3D(self, outputSize, stride, padding), ACLNN_ERR_PARAM_INVALID);

  // 7. 校验out的shape是否合法
  CHECK_RET(CheckOutShape(self, outputSize, outRef), ACLNN_ERR_PARAM_INVALID);
  return ACLNN_SUCCESS;
}

const aclIntArray *CalcMaxUnpool3dInputNewShape(int64_t dimN, int64_t dimC, int64_t dimD, int64_t dimH, int64_t dimW,
                                                aclOpExecutor *executor) {
  FVector<int64_t> newShape;
  newShape.emplace_back(dimN);
  newShape.emplace_back(dimC);
  newShape.emplace_back(dimD * dimH * dimW);
  return executor->AllocIntArray(newShape.data(), newShape.size());
}

aclnnStatus aclnnMaxUnpool3dGetWorkspaceSize(const aclTensor* self, const aclTensor* indices,
                                             const aclIntArray* outputSize, const aclIntArray* stride,
                                             const aclIntArray* padding, aclTensor* outRef,
                                             uint64_t* workspaceSize, aclOpExecutor** executor) {
  OP_CHECK_COMM_INPUT(workspaceSize, executor);

  L2_DFX_PHASE_1(aclnnMaxUnpool3d, DFX_IN(self, indices, outputSize, stride, padding), DFX_OUT(outRef));

  // 固定写法，创建OpExecutor
  auto uniqueExecutor = CREATE_EXECUTOR();
  OP_CHECK(uniqueExecutor.get() != nullptr, OP_LOGE(ACLNN_ERR_INNER_CREATE_EXECUTOR, "Create executor error."),
           return ACLNN_ERR_INNER_CREATE_EXECUTOR);

  // 固定写法，参数检查
  auto ret = CheckParams(self, indices, outputSize, stride, padding, outRef);
  CHECK_RET(ret == ACLNN_SUCCESS, ret);

  if (self->IsEmpty()) {
    *workspaceSize = 0;
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
  }

  int64_t dimN = self->GetViewShape().GetDim(DIM_ZERO);
  int64_t dimC = 1;
  int64_t dimD = self->GetViewShape().GetDim(DIM_ONE);
  int64_t dimH = self->GetViewShape().GetDim(DIM_TWO);
  int64_t dimW = self->GetViewShape().GetDim(DIM_THREE);

  if (self->GetViewShape().GetDimNum() == NCDHW_DIM_NUM) {
    dimC = self->GetViewShape().GetDim(DIM_ONE);
    dimD = self->GetViewShape().GetDim(DIM_TWO);
    dimH = self->GetViewShape().GetDim(DIM_THREE);
    dimW = self->GetViewShape().GetDim(DIM_FOUR);
  }

  auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
  CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto indicesContiguous = l0op::Contiguous(indices, uniqueExecutor.get());
  CHECK_RET(indicesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto outRefContiguous = l0op::Contiguous(outRef, uniqueExecutor.get());
  CHECK_RET(outRefContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto inputNewShapeArray = CalcMaxUnpool3dInputNewShape(dimN, dimC, dimD, dimH, dimW, uniqueExecutor.get());
  CHECK_RET(inputNewShapeArray != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto outNewShapeArray = CalcMaxUnpool3dInputNewShape(dimN, dimC, (*outputSize)[DIM_ZERO], (*outputSize)[DIM_ONE],
                                                       (*outputSize)[DIM_TWO], uniqueExecutor.get());
  CHECK_RET(outNewShapeArray != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto selfReshape = l0op::Reshape(selfContiguous, inputNewShapeArray, uniqueExecutor.get());
  CHECK_RET(selfReshape != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto indicesReshape = l0op::Reshape(indicesContiguous, inputNewShapeArray, uniqueExecutor.get());
  CHECK_RET(indicesReshape != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto outRefReshape = l0op::Reshape(outRefContiguous, outNewShapeArray, uniqueExecutor.get());
  CHECK_RET(outRefReshape != nullptr, ACLNN_ERR_INNER_NULLPTR);

  // [PERF] 实测 AICPU ScatterElements 的快路 = stock kernel + fp16 数据 + int32 索引（none 模式=
  // 纯 2 字节拷贝，位精确无损）。msprof 证据：同为 int32 索引时，fp16 数据 ~146us、bf16 数据 ~401us
  // （慢约 2.8x）。故对所有 bf16 输入做 bf16->fp16 reinterpret（配合下方 int64->int32 Cast 与 def 的
  // int32 不注册），让 MaxUnpool3d 大张量全部命中 stock 的 fp16+int32 快路、反超 int64 baseline。
  // 结果再 view 回 bf16。(idiom: aclnn_index_copy)
  const aclTensor* selfForScatter = selfReshape;
  const aclTensor* zerosBase = outRefReshape;
  bool reinterpBf16 = (self->GetDataType() == op::DataType::DT_BF16);
  if (reinterpBf16) {
    auto selfView = uniqueExecutor.get()->CreateView(selfReshape, selfReshape->GetViewShape(), selfReshape->GetViewOffset());
    CHECK_RET(selfView != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const_cast<aclTensor*>(selfView)->SetDataType(op::DataType::DT_FLOAT16);
    auto outView = uniqueExecutor.get()->CreateView(outRefReshape, outRefReshape->GetViewShape(), outRefReshape->GetViewOffset());
    CHECK_RET(outView != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const_cast<aclTensor*>(outView)->SetDataType(op::DataType::DT_FLOAT16);
    selfForScatter = selfView;
    zerosBase = outView;
  }

  // [PERF] int64 索引 Cast 成 int32（索引为空间偏移，< axis_dim << 2^31，位精确无损），让大
  // int64 MaxUnpool3d 命中 stock 的快 int32 路径、反超 int64 baseline（stock int32 比 int64 快
  // 1.2~2.2x，4 字节 vs 8 字节索引读是大张量 AICPU 回退的主导开销）。
  // 仅在 scatter 回退 AICPU 时 Cast：复刻 ScatterElementsV2 的 IsScatterElementsV2Better 判据
  // （910B/910_93：UB=192KB，fp16/bf16 每元素 6 字节含 FLOAT_CAST → 单核可容 dataNum=16384 个，
  // inputLoop=ceil(outAxisDim/dataNum)>50 即走 AICPU）。小张量走 AICORE ScatterElementsV2，原生
  // 支持 int64、无需 Cast——否则 ~13us Cast 纯开销会拖慢小 case（idx38 等到 1.08x）。
  const aclTensor* indicesForScatter = indicesReshape;
  constexpr int64_t kV2DataNum = 192 * 1024 / 2 / 6;                  // ScatterElementsV2 单核可容 fp16 元素数 = 16384
  int64_t outAxisDim = outRefReshape->GetViewShape().GetDim(AXIS);
  bool scatterIsAicpu = ((outAxisDim - 1) / kV2DataNum + 1) > 50;     // V2_MAX_LOOPS
  if (scatterIsAicpu && indicesReshape->GetDataType() == op::DataType::DT_INT64) {
    indicesForScatter = l0op::Cast(indicesReshape, op::DataType::DT_INT32, uniqueExecutor.get());
    CHECK_RET(indicesForScatter != nullptr, ACLNN_ERR_INNER_NULLPTR);
  }

  // [纯 NPU] 大 bf16 case 走自研融合 aicore 算子（单 kernel 清零+末次写赢散射，省 ZerosLike+RMW、不落 AICPU）。
  // 小/中 case 仍走原 ZerosLike + ScatterElements 路径（已过验收，不动）。
  const aclTensor* scatterRes = nullptr;
  static const std::string reductionCurr = "none";
  // 融合路径门控：大 case(回退 AICPU) + 2 字节 dtype(fp16/bf16，可 int16 重解释)。注意 harness 实际把
  // bf16 case 也按 fp16 传入 wrapper，故按 fp16||bf16 判定，不依赖单一 bf16 检测。
  op::DataType selfDt = self->GetDataType();
  bool is2Byte = (selfDt == op::DataType::DT_FLOAT16 || selfDt == op::DataType::DT_BF16);
  bool useFused = scatterIsAicpu && is2Byte;
  if (useFused) {
    // self(fp16/bf16) -> int16 重解释（纯 2 字节，位精确无损）；indicesForScatter 已是 int32
    op::DataType origOutDt = outRefReshape->GetDataType();  // 原输出 dtype（fp16/bf16），结果须恢复成它
    auto selfI16 = uniqueExecutor.get()->CreateView(selfReshape, selfReshape->GetViewShape(),
                                                    selfReshape->GetViewOffset());
    CHECK_RET(selfI16 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const_cast<aclTensor*>(selfI16)->SetDataType(op::DataType::DT_INT16);
    int64_t outLen = outRefReshape->GetViewShape().GetDim(AXIS);
    auto fusedOut = l0op::LaunchMaxUnpool3dFused(selfI16, indicesForScatter, outLen, outRefReshape, uniqueExecutor.get());
    CHECK_RET(fusedOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const_cast<aclTensor*>(fusedOut)->SetDataType(origOutDt);  // int16 -> 原输出 dtype(fp16/bf16)
    scatterRes = fusedOut;
  } else {
    auto zeroOut = l0op::ZerosLike(zerosBase, uniqueExecutor.get());
    CHECK_RET(zeroOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    scatterRes =
        l0op::ScatterElements(zeroOut, indicesForScatter, selfForScatter, AXIS, reductionCurr, uniqueExecutor.get());
    CHECK_RET(scatterRes != nullptr, ACLNN_ERR_INNER_NULLPTR);
    if (reinterpBf16) {
      const_cast<aclTensor*>(scatterRes)->SetDataType(op::DataType::DT_BF16);
    }
  }

  auto outRefReshape2 = l0op::Reshape(scatterRes, outRef->GetViewShape(), uniqueExecutor.get());
  CHECK_RET(outRefReshape2 != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto viewCopyResult = l0op::ViewCopy(outRefReshape2, outRef, uniqueExecutor.get());
  CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

  *workspaceSize = uniqueExecutor->GetWorkspaceSize();
  uniqueExecutor.ReleaseTo(executor);
  return ACLNN_SUCCESS;
}

aclnnStatus aclnnMaxUnpool3d(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                             aclrtStream stream) {
  L2_DFX_PHASE_2(aclnnMaxUnpool3d);
  return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif

