/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_cross_entropy_with_logits_tiling.h
 * \brief SigmoidCrossEntropyWithLogits 算子 Tiling 头文件
 */
#ifndef SIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILING_H_
#define SIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILING_H_

#include "atvoss/elewise/elewise_tiling.h"
#include "register/tilingdata_base.h"
#include "../../op_kernel/arch35/sigmoid_cross_entropy_with_logits_dag.h"
#include "../../op_kernel/arch35/sigmoid_cross_entropy_with_logits_tiling_key.h"
#include "../../op_kernel/arch35/sigmoid_cross_entropy_with_logits_tiling_data.h"

namespace optiling {
using namespace Ops::Base;
class SigmoidCrossEntropyWithLogitsTiling {
 public:
  explicit SigmoidCrossEntropyWithLogitsTiling(gert::TilingContext *context) : tilingContext_(context) {};

  ge::graphStatus RunTiling();
  SigmoidCrossEntropyWithLogitsTilingData *tiling_ = nullptr;

 protected:
  ge::graphStatus DoElewiseTiling();
  ge::graphStatus CheckSameShape(int32_t inputIdx, const gert::Shape& input0Shape);
  ge::graphStatus CheckSameDtype(int32_t inputIdx, const ge::DataType& input0Dtype);
  ge::graphStatus CheckShapeAndType();
  ge::graphStatus SetTilingData();

 private:
  gert::TilingContext *tilingContext_;
  uint64_t tilingKey_ = 0;
};
}  // namespace optiling

#endif  // SIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILING_H_
