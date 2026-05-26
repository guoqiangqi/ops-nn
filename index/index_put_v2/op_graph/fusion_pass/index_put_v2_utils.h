/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_OP_INDEX_PUT_WITH_SORT_V2__UTILS_CPP_H_
#define AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_OP_INDEX_PUT_WITH_SORT_V2__UTILS_CPP_H_
#include <utility>
#include <vector>
#include "es_tensor_holder.h"
#include "es_graph_builder.h"
#include "index_put_v2_utils_c.h"

namespace ge {
namespace es {

/**
 * @brief Pattern专用：创建 IndexPutV2 节点（固定动态输入数量）
 * 
 * 用于 Pattern 创建，避免使用 vector 创建 DYNAMIC_INPUT
 * Pattern 框架不支持匹配 DYNAMIC_INPUT，因此需要手动指定数量
 * 
 * @param indices Vector of indices tensors（会被转换为数组）
 * @return EsTensorHolder representing the output
 */
inline EsTensorHolder IndexPutV2ForPattern(
    EsTensorHolder &x,
    EsTensorHolder &value,
    EsTensorHolder &indexed_sizes,
    EsTensorHolder &indexed_strides,
    const std::vector<EsTensorHolder> &indices,
    bool accumulate = false) {
  auto esb_indices = TensorsToEsCTensorHolders(indices);
  auto out = EsIndexPutV2ForPattern(
      x.GetCTensorHolder(),
      value.GetCTensorHolder(),
      indexed_sizes.GetCTensorHolder(),
      indexed_strides.GetCTensorHolder(),
      esb_indices.data(),
      static_cast<int64_t>(esb_indices.size()),
      accumulate);
  return out;
}

/**
 * @brief C++ wrapper for IndexPutWithSortV2 operator
 * 
 * Constructs an IndexPutWithSortV2 node that puts values into a tensor at sorted indices.
 * 
 * @param self Input tensor to be modified
 * @param linear_index Linear index tensor (DT_INT64 or DT_INT32)
 * @param pos_idx Position index tensor (DT_INT32)
 * @param values Values to put at the indices
 * @param indexed_sizes Indexed sizes as a vector of integers (REQUIRED)
 * @param accumulate Whether to accumulate values (default: false)
 * @return EsTensorHolder representing the output tensor
 * 
 * @example
 *   auto builder = es::EsGraphBuilder("example");
 *   auto self = builder.CreateInput(0, "self", DT_FLOAT, FORMAT_ND, {10, 20});
 *   auto linear_index = builder.CreateInput(1, "linear_index", DT_INT64, FORMAT_ND, {5});
 *   auto pos_idx = builder.CreateInput(2, "pos_idx", DT_INT32, FORMAT_ND, {5});
 *   auto values = builder.CreateInput(3, "values", DT_FLOAT, FORMAT_ND, {5, 20});
 *   
 *   auto output = es::IndexPutWithSortV2(
 *       self, linear_index, pos_idx, values,
 *       std::vector<int64_t>{5}, true);
 *   
 *   builder.SetOutput(output, 0);
 *   auto graph = builder.BuildAndReset();
 */
inline EsTensorHolder IndexPutWithSortV2(
    EsTensorHolder &self,
    EsTensorHolder &linear_index,
    EsTensorHolder &pos_idx,
    EsTensorHolder &values,
    const std::vector<int64_t> &indexed_sizes,
    bool accumulate = false) {
  auto out = EsIndexPutWithSortV2(
      self.GetCTensorHolder(),
      linear_index.GetCTensorHolder(),
      pos_idx.GetCTensorHolder(),
      values.GetCTensorHolder(),
      indexed_sizes.data(),
      static_cast<int64_t>(indexed_sizes.size()),
      accumulate);
  return out;
}

/**
 * @brief C++ wrapper for LinearIndexV2 operator
 * 
 * Constructs a LinearIndexV2 node that converts multiple indices into a linear index.
 * 
 * @param indices_list Vector of indices tensors (DYNAMIC input)
 * @param stride Stride tensor (DT_INT32)
 * @param value_size Value size tensor (DT_INT32)
 * @return EsTensorHolder representing the linear index output
 * 
 * @example
 *   auto builder = es::EsGraphBuilder("example");
 *   // Create multiple indices inputs (dynamic input)
 *   std::vector<EsTensorHolder> indices_list;
 *   for (size_t i = 0; i < 3; ++i) {
 *       indices_list.push_back(builder.CreateInput(i, "indices", DT_INT64, FORMAT_ND, {100}));
 *   }
 *   auto stride = builder.CreateInput(3, "stride", DT_INT32, FORMAT_ND, {3});
 *   auto value_size = builder.CreateInput(4, "value_size", DT_INT32, FORMAT_ND, {});
 *   
 *   auto output = es::LinearIndexV2(indices_list, stride, value_size);
 *   
 *   builder.SetOutput(output, 0);
 *   auto graph = builder.BuildAndReset();
 */
inline EsTensorHolder LinearIndexV2(
    const std::vector<EsTensorHolder> &indices_list,
    EsTensorHolder &stride,
    EsTensorHolder &value_size) {
  auto esb_indices_list = TensorsToEsCTensorHolders(indices_list);
  auto out = EsLinearIndexV2(
      esb_indices_list.data(),
      static_cast<int64_t>(esb_indices_list.size()),
      stride.GetCTensorHolder(),
      value_size.GetCTensorHolder());
  return out;
}

}  // namespace es
}  // namespace ge
#endif