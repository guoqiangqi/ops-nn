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
 * \file index_put_with_sort.cpp
 * \brief
 */

<<<<<<< HEAD
 #include "index/common/op_api/index_put_with_sort.h"
=======
#include "op_api/index_put_with_sort.h"
>>>>>>> b8aa70bd0... header file move
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
using namespace op;

static const int64_t INT32_MAX_LIMIT = 2147483647;
static const int64_t CAST_MAX_NUM = 16777216;
static const int64_t INDICES_BASE = 20000;
static const int64_t INDICES_LIMIT = 100000;
static const int64_t SLICESIZE_LIMIT = 1024;
static const int64_t SLICESIZE_BASE = 128;
static const int64_t INDICES_MIN_LIMIT = 100;
static const int64_t SLICESIZE_FP16_LIMIT = 30000;
static const int64_t MEMORY_LIMIT = 250 * 1024 * 1024; // 250M
static const int64_t SIZE_OF_FLOAT = 4;
static const int64_t SIZE_OF_HALF = 2;
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_INDEX_PUT_WITH_SORT = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

namespace l0op {

OP_TYPE_REGISTER(IndexPutWithSort);

static bool CheckSocVersion() {
  if (op::GetCurrentPlatformInfo().GetSocVersion() != SocVersion::ASCEND910B &&
      op::GetCurrentPlatformInfo().GetSocVersion() != SocVersion::ASCEND910_93) {
      OP_LOGD("IndexPutWithSort Op not support this Soc Version!");
      return false;
  }
  return true;
}

static bool CheckSelfAndValuesDtype(aclTensor *selfRef, const aclTensor *values) {
  if (!CheckType(selfRef->GetDataType(), DTYPE_SUPPORT_LIST_INDEX_PUT_WITH_SORT)) {
      OP_LOGD("IndexPutWithSort Op not support this selfRef dtype.");
      return false;
  }
  if (!CheckType(values->GetDataType(), DTYPE_SUPPORT_LIST_INDEX_PUT_WITH_SORT)) {
      OP_LOGD("IndexPutWithSort Op not support this values dtype.");
      return false;
  }
  if (selfRef->GetDataType() != values->GetDataType()) {
      OP_LOGD("IndexPutWithSort Op not support selfRef dtype != values dtype.");
      return false;
  }
  return true;
}

static bool CheckIndicesWithSelf(aclTensor *selfRef, const aclTensorList *indices, const aclTensor *values) {
  int64_t indicesSize = static_cast<int64_t>(indices->Size());
  int64_t selfRefSize = selfRef->GetViewShape().GetDimNum();
  int64_t valuesSize = values->GetViewShape().GetDimNum();
  // 1 不支持没有索引，不支持self values, index�?�?  if (indicesSize < 1 || selfRefSize < 1 || valuesSize < 1 ||
      (*indices)[0]->GetViewShape().GetDimNum() < 1) {
      OP_LOGD("IndexPutWithSort Op not support no indices, not support 0 dims of selfRef or values!");
      return false;
  }
  // 2 不支持索引个数比self维度多（非法输入�?  if (indicesSize > selfRefSize) {
      OP_LOGD("IndexPutWithSort Op not support nums of indices greater than dims of selfRef!");
      return false;
  }
  // 3 索引必须从首轴开始且连续，不支持有空索引
  for (int64_t i = 0; i < indicesSize; i++) {
      if ((*indices)[i]) {
          if ((*indices)[i]->GetViewShape().GetShapeSize() == 0) {
              OP_LOGD("IndexPutWithSort Op not support none data of indices!");
              return false;
          }
      } else {
          OP_LOGD("IndexPutWithSort Op not support nullptr of indices!");
          return false;
      }
  }
  return true;
}

static bool CheckIndicesDtypeAndShape(const aclTensorList *indices) {
