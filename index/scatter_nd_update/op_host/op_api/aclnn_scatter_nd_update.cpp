/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_scatter_nd_update.cpp
 * \brief
 */

#include "aclnn_scatter_nd_update.h"
#include "scatter_nd_update.h"
#include "level0/broadcast_to.h"
#include "aclnn_kernels/contiguous.h"
#include "level0/squeeze.h"
#include "level0/unsqueeze.h"

#include <iostream>

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"
#include "opdev/op_dfx.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_executor.h"
using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<op::DataType> ASCEND910_DTYPE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BOOL};

static const std::initializer_list<op::DataType> ASCEND910B_DTYPE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BOOL, op::DataType::DT_INT16,
    op::DataType::DT_BF16, op::DataType::DT_INT64, op::DataType::DT_INT8, op::DataType::DT_INT32};

static const std::initializer_list<op::DataType> ASCEND950_DTYPE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BOOL,
    op::DataType::DT_BF16, op::DataType::DT_INT64, op::DataType::DT_INT8,
    op::DataType::DT_FLOAT8_E5M2, op::DataType::DT_FLOAT8_E4M3FN, op::DataType::DT_FLOAT8_E8M0};

static const std::initializer_list<op::DataType> INDEX_DTYPE_SUPPORT_LIST = {op::DataType::DT_INT64,
                                                                             op::DataType::DT_INT32};

static bool CheckNotNull(aclTensor *varRef, const aclTensor *indices, const aclTensor *updates) {
  OP_CHECK_NULL(varRef, return false);
  OP_CHECK_NULL(indices, return false);
  OP_CHECK_NULL(updates, return false);
  return true;
}

static const std::initializer_list<DataType>& GetDtypeSupportList() {
  auto socVersion = op::GetCurrentPlatformInfo().GetCurNpuArch();
  if (socVersion == NpuArch::DAV_3510) {
    return ASCEND950_DTYPE_DTYPE_SUPPORT_LIST;
  }
  if (GetCurrentPlatformInfo().GetSocVersion() >= SocVersion::ASCEND910B &&
      GetCurrentPlatformInfo().GetSocVersion() <= SocVersion::ASCEND910E) {
    return ASCEND910B_DTYPE_DTYPE_SUPPORT_LIST;
  } else {
    return ASCEND910_DTYPE_DTYPE_SUPPORT_LIST;
  }
}

static bool CheckDtypeValid(aclTensor *varRef, const aclTensor *indices, const aclTensor *updates) {
  // 检查self的数据类型是否在算子的支持列表内
  auto supportList = GetDtypeSupportList();
  OP_CHECK_DTYPE_NOT_SUPPORT(varRef, supportList, return false);
  // 检查index的数据类型是否在算子的支持列表内
  OP_CHECK_DTYPE_NOT_SUPPORT(indices, INDEX_DTYPE_SUPPORT_LIST, return false);
  // varRef和updates的数据类型要一致
  if (varRef->GetDataType() != updates->GetDataType()) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "updates dtype %s should be in same with varRef dtype %s.",
            op::ToString(updates->GetDataType()).GetString(), op::ToString(varRef->GetDataType()).GetString());
    return false;
  }

  return true;
}

static aclnnStatus CheckParams(aclTensor *varRef, const aclTensor *indices, const aclTensor *updates) {
  // 1. 检查参数是否为空指针
  CHECK_RET(CheckNotNull(varRef, indices, updates), ACLNN_ERR_PARAM_NULLPTR);

  // 2. 检查输入的数据类型是否在API支持的数据类型范围之内
  CHECK_RET(CheckDtypeValid(varRef, indices, updates), ACLNN_ERR_PARAM_INVALID);

  return ACLNN_SUCCESS;
}

// 判断指定轴范围是否连续
// startAxis: 起始轴（包含），endAxis: 结束轴（不包含）
static bool IsAxesContiguous(const aclTensor *tensor, int64_t startAxis, int64_t endAxis) {
  if (tensor == nullptr || startAxis < 0 || endAxis < 0 || startAxis >= endAxis) {
    return false;
  }
  
  auto viewShape = tensor->GetViewShape();
  auto viewStrides = tensor->GetViewStrides();
  int64_t dimNum = viewShape.GetDimNum();
  
  if (endAxis > dimNum) {
    return false;
  }
  
  // 从后向前检查指定轴范围的连续性
  int64_t validStride = 1;
  for (int64_t i = endAxis - 1; i >= startAxis; i--) {
    if (viewShape.GetDim(i) == 1) {
      continue;
    }
    if (viewStrides[i] != validStride) {
      return false;
    }
    validStride *= viewShape.GetDim(i);
  }
  return true;
}

// 判断 varRef 是否满足：非索引轴部分连续，索引轴部分非连续
// indexAxisNum: 索引轴的数量（varRef 的前 indexAxisNum 个维度是索引轴）
static bool IsSupportNonContiguous(const aclTensor *varRef, int64_t indexAxisNum) {
  if (varRef == nullptr || indexAxisNum < 0) {
    std::cout << "ScatterNdUpdate: IsSupportNonContiguous: varRef is null or indexAxisNum < 0" << std::endl;
    OP_LOGI("ScatterNdUpdate", "IsSupportNonContiguous: varRef is null or indexAxisNum < 0");
    return false;
  }
  
  auto viewShape = varRef->GetViewShape();
  int64_t varRefDimNum = viewShape.GetDimNum();
  std::cout << "ScatterNdUpdate: IsSupportNonContiguous: varRefDimNum: " << varRefDimNum << ", indexAxisNum: " << indexAxisNum << std::endl;
  OP_LOGI("ScatterNdUpdate", "IsSupportNonContiguous: varRefDimNum: %lld, indexAxisNum: %lld", varRefDimNum, indexAxisNum);
  
  if (indexAxisNum > varRefDimNum) {
    std::cout << "ScatterNdUpdate: IsSupportNonContiguous: indexAxisNum > varRefDimNum" << std::endl;
    OP_LOGI("ScatterNdUpdate", "IsSupportNonContiguous: indexAxisNum > varRefDimNum");
    return false;
  }
  
  // 非索引轴范围: [indexAxisNum, varRefDimNum)
  bool nonIndexAxesContiguous = true;
  if (indexAxisNum < varRefDimNum) {
    nonIndexAxesContiguous = IsAxesContiguous(varRef, indexAxisNum, varRefDimNum);
    std::cout << "ScatterNdUpdate: IsSupportNonContiguous: nonIndexAxesContiguous: " << nonIndexAxesContiguous << std::endl;
    OP_LOGI("ScatterNdUpdate", "IsSupportNonContiguous: nonIndexAxesContiguous: %s", nonIndexAxesContiguous ? "true" : "false");
  }
  
  // 索引轴范围: [0, indexAxisNum)
  bool indexAxesContiguous = true;
  if (indexAxisNum > 0) {
    indexAxesContiguous = IsAxesContiguous(varRef, 0, indexAxisNum);
    std::cout << "ScatterNdUpdate: IsSupportNonContiguous: indexAxesContiguous: " << indexAxesContiguous << std::endl;
    OP_LOGI("ScatterNdUpdate", "IsSupportNonContiguous: indexAxesContiguous: %s", indexAxesContiguous ? "true" : "false");
  }
  
  // 返回：非索引轴连续 && 索引轴非连续
  bool result = nonIndexAxesContiguous && (!indexAxesContiguous);
  std::cout << "ScatterNdUpdate: IsSupportNonContiguous: final result: " << result << std::endl;
  OP_LOGI("ScatterNdUpdate", "IsSupportNonContiguous: final result: %s", result ? "true" : "false");
  return result;
}

aclnnStatus aclnnScatterNdUpdateGetWorkspaceSize(aclTensor *varRef, const aclTensor *indices, const aclTensor *updates,
                                                 uint64_t* workspaceSize, aclOpExecutor** executor) {
  L2_DFX_PHASE_1(aclnnScatterNdUpdate, DFX_IN(varRef, indices, updates), DFX_OUT(varRef));

  // 固定写法，创建OpExecutor
  auto uniqueExecutor = CREATE_EXECUTOR();
  CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

  // 固定写法，参数检查
  auto ret = CheckParams(varRef, indices, updates);
  CHECK_RET(ret == ACLNN_SUCCESS, ret);

  uint64_t varRefDimNum = varRef->GetViewShape().GetDimNum();
  uint64_t indicesDimNum = indices->GetViewShape().GetDimNum();
  uint64_t updatesDimNum = updates->GetViewShape().GetDimNum();

  // 检查维度数是否超过8维
  constexpr uint64_t MAX_DIM_NUM = 8;
  if (varRefDimNum > MAX_DIM_NUM || indicesDimNum > MAX_DIM_NUM || updatesDimNum > MAX_DIM_NUM) {
    OP_LOGW("varRef/indices/updates dim num(%lu, %lu, %lu) exceeds max limit %lu.",
            varRefDimNum, indicesDimNum, updatesDimNum, MAX_DIM_NUM);
  }
  
  if (varRef->IsEmpty() || indices->IsEmpty() || updates->IsEmpty()) {
    *workspaceSize = 0;
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
  }

  // 判断 varRef 索引轴部分是否非连续，非索引轴部分是否连续
  auto indicesShape = indices->GetViewShape();
  int64_t indicesDimNum = indicesShape.GetDimNum();
  constexpr int64_t MAX_INDICES_RANK = 4;
  // 索引轴的数量是 indices 的最后一个维度
  int64_t indexAxisNum = indicesShape.GetDim(indicesDimNum - 1);
  // 检查芯片架构，只在 arch35 时支持非连续场景
  auto& platformInfo = op::GetCurrentPlatformInfo();
  auto socVersion = platformInfo.GetCurNpuArch();
  auto socVersionStr = platformInfo.GetSocVersion();
  std::cout << "ScatterNdUpdate: Chip architecture: " << static_cast<int>(socVersion) << ", SocVersion: " << static_cast<int>(socVersionStr) << ", indicesDimNum: " << indicesDimNum << ", indexAxisNum: " << indexAxisNum << ", MAX_INDICES_RANK: " << MAX_INDICES_RANK << std::endl;
  
  // 检查是否满足准入条件
  bool archCheck = (socVersion == op::NpuArch::DAV_3510);
  bool dimCheck = (indicesDimNum > 0 && indexAxisNum <= MAX_INDICES_RANK);
  std::cout << "ScatterNdUpdate: Arch check: " << archCheck << ", Dim check: " << dimCheck << std::endl;
  OP_LOGI("ScatterNdUpdate", "Architecture check: %s, Dimension check: %s", archCheck ? "PASS" : "FAIL", dimCheck ? "PASS" : "FAIL");
  
  if (archCheck && dimCheck) {
    // 判断是否满足：非索引轴部分连续，索引轴部分非连续
    bool isSpecialCase = IsSupportNonContiguous(varRef, indexAxisNum);
    std::cout << "ScatterNdUpdate: IsSupportNonContiguous result: " << isSpecialCase << std::endl;
    if (isSpecialCase) {
      // 满足条件：非索引轴部分连续，索引轴部分非连续，且 indices rank <= 4
      // 执行优化路径：indices 与 updates 转连续，varRef 使用 CreateView 设置 stride
      
      // 输出提示信息，已经进入非连续场景
      std::cout << "ScatterNdUpdate: Enter non-contiguous scenario optimization path" << std::endl;
      OP_LOGI("ScatterNdUpdate", "Enter non-contiguous scenario optimization path");
      
      // 将 indices 转换成连续的 tensor
      auto indicesContiguous = l0op::Contiguous(indices, uniqueExecutor.get());
      CHECK_RET(indicesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
      
      // 将 updates 转换成连续的 tensor
      auto updatesContiguous = l0op::Contiguous(updates, uniqueExecutor.get());
      CHECK_RET(updatesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
      
      // 使用 CreateView 为 varRef 创建视图，保持原始 stride
      auto varRefView = uniqueExecutor->CreateView(varRef,
                                                  varRef->GetViewShape(),
                                                  varRef->GetStorageShape(),
                                                  varRef->GetViewStrides(),
                                                  varRef->GetViewOffset());
      CHECK_RET(varRefView != nullptr, ACLNN_ERR_INNER_NULLPTR);
      
      // 执行 L0 算子 ScatterNdUpdate
      auto scatterUpdateRes = l0op::ScatterNdUpdate(varRefView, indicesContiguous, updatesContiguous, false, uniqueExecutor.get());
      CHECK_RET(scatterUpdateRes != nullptr, ACLNN_ERR_INNER_NULLPTR);
      
      // 获取计算过程中需要使用的 workspace 大小
      *workspaceSize = uniqueExecutor->GetWorkspaceSize();
      uniqueExecutor.ReleaseTo(executor);
      return ACLNN_SUCCESS;
    }
  }

  // 常规路径：将所有输入转换成连续的 tensor
  std::cout << "ScatterNdUpdate: Enter regular contiguous scenario path" << std::endl;
  OP_LOGI("ScatterNdUpdate", "Enter regular contiguous scenario path");
  // 将输入varRef转换成连续的tensor
  auto varRefContiguous = l0op::Contiguous(varRef, uniqueExecutor.get());
  CHECK_RET(varRefContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

  // 将输入indices转换成连续的tensor
  auto indicesContiguous = l0op::Contiguous(indices, uniqueExecutor.get());
  CHECK_RET(indicesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

  // 将输入updates转换成连续的tensor
  auto updatesContiguous = l0op::Contiguous(updates, uniqueExecutor.get());
  CHECK_RET(updatesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

  // 执行L0算子
  auto scatterUpdateRes = l0op::ScatterNdUpdate(varRefContiguous, indicesContiguous, updatesContiguous, false, uniqueExecutor.get());
  CHECK_RET(scatterUpdateRes != nullptr, ACLNN_ERR_INNER_NULLPTR);

  // 将计算结果拷贝到输出data上
  if (!IsContiguous(varRef)) {
    auto viewCopyResult = l0op::ViewCopy(scatterUpdateRes, varRef, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
  }

  // 获取计算过程中需要使用的workspace大小
  *workspaceSize = uniqueExecutor->GetWorkspaceSize();
  uniqueExecutor.ReleaseTo(executor);
  return ACLNN_SUCCESS;
}

aclnnStatus aclnnScatterNdUpdate(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream) {
  L2_DFX_PHASE_2(aclnnScatterNdUpdate);
  // 固定写法，调用框架能力，完成计算
  return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif