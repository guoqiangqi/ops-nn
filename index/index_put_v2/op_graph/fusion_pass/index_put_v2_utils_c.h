/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "es_c_graph_builder.h"
#include "compliant_node_builder.h"
#include "utils/extern_math_util.h"
#include "es_log.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Pattern专用：创建 IndexPutV2 节点（固定动态输入数量）
 * 
 * 用于 Pattern 创建，避免使用 vector 创建 DYNAMIC_INPUT
 * 使用 static inline 避免多编译单元重复定义
 * 
 * @param x Input tensor x
 * @param value Value tensor
 * @param indexed_sizes Indexed sizes tensor
 * @param indexed_strides Indexed strides tensor
 * @param indices Array of indices tensors (固定数量)
 * @param indices_num Indices 数量
 * @param accumulate Accumulate attribute
 * @return EsCTensorHolder representing the output
 */
static inline EsCTensorHolder *EsIndexPutV2ForPattern(
    EsCTensorHolder *x,
    EsCTensorHolder *value,
    EsCTensorHolder *indexed_sizes,
    EsCTensorHolder *indexed_strides,
    EsCTensorHolder **indices,
    int64_t indices_num,
    bool accumulate) {
  ES_ASSERT_NOTNULL(x);
  ES_ASSERT_NOTNULL(value);
  ES_ASSERT_NOTNULL(indexed_sizes);
  ES_ASSERT_NOTNULL(indexed_strides);
  ES_ASSERT_NOTNULL(indices);

  auto &builder = x->GetOwnerBuilder();
  auto ge_graph = builder.GetGraph();

  auto node = ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("IndexPutV2")
      .Name(builder.GenerateNodeName("IndexPutV2").GetString())
      .IrDefInputs({
          {"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
          {"value", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
          {"indexed_sizes", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
          {"indexed_strides", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
          {"indices", ge::es::CompliantNodeBuilder::kEsIrInputDynamic, ""},
      })
      .InstanceDynamicInputNum("indices", static_cast<int32_t>(indices_num))
      .IrDefOutputs({
          {"x", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .IrDefAttrs({
          {"accumulate", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Bool", ge::es::CreateFrom(accumulate)},
      })
      .Build();

  ES_ASSERT_GRAPH_SUCCESS(ge::es::AddEdgeAndUpdatePeerDesc(*ge_graph, x->GetProducer(), x->GetOutIndex(), node, 0));
  ES_ASSERT_GRAPH_SUCCESS(ge::es::AddEdgeAndUpdatePeerDesc(*ge_graph, value->GetProducer(), value->GetOutIndex(), node, 1));
  ES_ASSERT_GRAPH_SUCCESS(ge::es::AddEdgeAndUpdatePeerDesc(*ge_graph, indexed_sizes->GetProducer(), indexed_sizes->GetOutIndex(), node, 2));
  ES_ASSERT_GRAPH_SUCCESS(ge::es::AddEdgeAndUpdatePeerDesc(*ge_graph, indexed_strides->GetProducer(), indexed_strides->GetOutIndex(), node, 3));

  for (int64_t i = 0; i < indices_num; ++i) {
    ES_ASSERT_GRAPH_SUCCESS(
        ge::es::AddEdgeAndUpdatePeerDesc(*ge_graph, indices[i]->GetProducer(), indices[i]->GetOutIndex(), node, static_cast<int32_t>(4 + i)));
  }

  return builder.GetTensorHolderFromNode(std::move(node), 0);
}

/**
 * @brief Implementation of IndexPutWithSortV2 operator
 * 
 * Constructs an IndexPutWithSortV2 node using CompliantNodeBuilder.
 * 使用 static inline 避免多编译单元重复定义
 * 
 * @param self Input tensor to be modified
 * @param linear_index Linear index tensor (DT_INT64 or DT_INT32)
 * @param pos_idx Position index tensor (DT_INT32)
 * @param values Values to put at the indices
 * @param indexed_sizes Array of indexed sizes
 * @param indexed_sizes_num Number of elements in indexed_sizes
 * @param accumulate Whether to accumulate values (default false)
 * @return EsCTensorHolder representing the output tensor
 */
static inline EsCTensorHolder *EsIndexPutWithSortV2(
    EsCTensorHolder *self,
    EsCTensorHolder *linear_index,
    EsCTensorHolder *pos_idx,
    EsCTensorHolder *values,
    const int64_t *indexed_sizes,
    int64_t indexed_sizes_num,
    bool accumulate) {
  // Assert inputs are not null
  ES_ASSERT_NOTNULL(self);
  ES_ASSERT_NOTNULL(linear_index);
  ES_ASSERT_NOTNULL(pos_idx);
  ES_ASSERT_NOTNULL(values);

  // 1. Get GraphBuilder from input tensor
  auto &builder = self->GetOwnerBuilder();
  auto ge_graph = builder.GetGraph();

  // 2. Build compliant node with IR definition
  auto node = ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("IndexPutWithSortV2")
      .Name(builder.GenerateNodeName("IndexPutWithSortV2").GetString())
      .IrDefInputs({
          {"self", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
          {"linear_index", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
          {"pos_idx", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
          {"values", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
      })
      .IrDefOutputs({
          {"self", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .IrDefAttrs({
          {
              "indexed_sizes",
              ge::es::CompliantNodeBuilder::kEsAttrRequired,
              "ListInt",
              ge::es::CreateFrom(std::vector<int64_t>(indexed_sizes, indexed_sizes + indexed_sizes_num))
          },
          {
              "accumulate",
              ge::es::CompliantNodeBuilder::kEsAttrOptional,
              "Bool",
              ge::es::CreateFrom(accumulate)
          },
      })
      .Build();

  // 3. Connect inputs to node
  ES_ASSERT_GRAPH_SUCCESS(ge::es::AddEdgeAndUpdatePeerDesc(*ge_graph, self->GetProducer(), self->GetOutIndex(), node, 0));
  ES_ASSERT_GRAPH_SUCCESS(ge::es::AddEdgeAndUpdatePeerDesc(*ge_graph, linear_index->GetProducer(), linear_index->GetOutIndex(), node, 1));
  ES_ASSERT_GRAPH_SUCCESS(ge::es::AddEdgeAndUpdatePeerDesc(*ge_graph, pos_idx->GetProducer(), pos_idx->GetOutIndex(), node, 2));
  ES_ASSERT_GRAPH_SUCCESS(ge::es::AddEdgeAndUpdatePeerDesc(*ge_graph, values->GetProducer(), values->GetOutIndex(), node, 3));

  // 4. Return TensorHolder from node output
  return builder.GetTensorHolderFromNode(std::move(node), 0);
}

/**
 * @brief Implementation of LinearIndexV2 operator
 * 
 * Constructs a LinearIndexV2 node using CompliantNodeBuilder.
 * LinearIndexV2 converts multiple indices into a linear index using stride information.
 * 使用 static inline 避免多编译单元重复定义
 * 
 * @param indices_list Array of indices tensor holders (DYNAMIC input)
 * @param indices_list_num Number of indices tensors
 * @param stride Stride tensor (DT_INT32)
 * @param value_size Value size tensor (DT_INT32)
 * @return EsCTensorHolder representing the linear index output
 */
static inline EsCTensorHolder *EsLinearIndexV2(
    EsCTensorHolder **indices_list,
    int64_t indices_list_num,
    EsCTensorHolder *stride,
    EsCTensorHolder *value_size) {
  // Assert inputs are valid
  ES_ASSERT_TRUE(ge::IntegerChecker<int32_t>::Compat(indices_list_num));
  ES_ASSERT_NOTNULL(stride);
  ES_ASSERT_NOTNULL(value_size);

  // Find a non-null input to get builder
  EsCTensorHolder *non_null_in = nullptr;
  ES_ASSERT_NOTNULL(indices_list);
  for (int64_t i = 0; i < indices_list_num; ++i) {
    if (indices_list[i] != nullptr) {
      non_null_in = indices_list[i];
      break;
    }
  }
  
  // If indices_list is empty, use stride to get builder
  if (non_null_in == nullptr) {
    non_null_in = stride;
  }
  ES_ASSERT_NOTNULL(non_null_in);

  // 1. Get GraphBuilder from input tensor
  auto &builder = non_null_in->GetOwnerBuilder();
  auto ge_graph = builder.GetGraph();

  // 2. Build compliant node with IR definition
  auto node = ge::es::CompliantNodeBuilder(ge_graph)
      .OpType("LinearIndexV2")
      .Name(builder.GenerateNodeName("LinearIndexV2").GetString())
      .IrDefInputs({
          {"indices_list", ge::es::CompliantNodeBuilder::kEsIrInputDynamic, ""},
          {"stride", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
          {"value_size", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
      })
      .IrDefOutputs({
          {"index", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
      })
      .InstanceDynamicInputNum("indices_list", static_cast<int32_t>(indices_list_num))
      .Build();

  // 3. Connect dynamic inputs (indices_list)
  for (int64_t i = 0; i < indices_list_num; ++i) {
    auto one_indices = indices_list[i];
    if (one_indices != nullptr) {
      ES_ASSERT_GRAPH_SUCCESS(
          ge::es::AddEdgeAndUpdatePeerDesc(*ge_graph, one_indices->GetProducer(), one_indices->GetOutIndex(), node, static_cast<int32_t>(i)));
    }
  }

  // Connect stride and value_size after indices_list
  ES_ASSERT_GRAPH_SUCCESS(
      ge::es::AddEdgeAndUpdatePeerDesc(*ge_graph, stride->GetProducer(), stride->GetOutIndex(), node, static_cast<int32_t>(indices_list_num)));
  ES_ASSERT_GRAPH_SUCCESS(
      ge::es::AddEdgeAndUpdatePeerDesc(*ge_graph, value_size->GetProducer(), value_size->GetOutIndex(), node, static_cast<int32_t>(indices_list_num + 1)));

  // 4. Return TensorHolder from node output
  return builder.GetTensorHolderFromNode(std::move(node), 0);
}

#ifdef __cplusplus
}
#endif