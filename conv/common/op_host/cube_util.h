/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file cube_util.h
 * \brief
 */
#ifndef OPS_CONV_OP_PROTO_CUBE_UTIL_H_
#define OPS_CONV_OP_PROTO_CUBE_UTIL_H_

#include "graph/types.h"
#include "error_util.h"
#include "runtime/infer_shape_context.h"
#include <vector>

namespace Ops {
#define OP_CHECK(cond, log_func, return_expr) \
    do {                                   \
        if (cond) {                        \
            log_func;                      \
            return_expr;                   \
        }                                  \
    } while (0)

#define OP_CHECK_NOTNULL(val)                           \
  do {                                                  \
    if ((val) == nullptr) {                             \
      OP_LOGE("CHECK_NOTNULL", "Parameter[%s] must not be null.", #val); \
      return fe::PARAM_INVALID;                                     \
    }                                                   \
  } while (0)

constexpr int64_t UNKNOWN_DIM_VALUE_ = -1LL;
constexpr int64_t UNKNOWN_RANK_DIM_VALUE_ = -2LL;

/*
 * @brief: check whether the output shape is unknown rank shape
 * @param [out] output_shape: the output shape ptr
 * @return bool
 */
inline bool IsUnknownShape(const gert::Shape* check_shape) {
  for (size_t i = 0; i < check_shape->GetDimNum(); i++) {
    if (check_shape->GetDim(i) == UNKNOWN_DIM_VALUE_) {
      return true;
    }
  }
  return false;
}

/*
 * @brief: check whether the output shape is unknown rank
 * @param [out] output_shape: the output shape ptr
 * @return ge::graphStatus
 */
inline bool IsUnknownRank(const gert::Shape* check_shape) {
  return check_shape->GetDimNum() == 1 && check_shape->GetDim(0) == UNKNOWN_RANK_DIM_VALUE_;
}

struct Conv3DInputShapes {
    int64_t in = 0;
    int64_t id = 0;
    int64_t ih = 0;
    int64_t iw = 0;
    int64_t ic = 0;

    int64_t kn = 0;
    int64_t kd = 0;
    int64_t kh = 0;
    int64_t kw = 0;
    int64_t kc = 0;
};

struct Conv3DAttrs {
    bool ceil_mode = false; // only for AvgPool3D

    int64_t strd = 0;
    int64_t strh = 0;
    int64_t strw = 0;

    int64_t dild = 1;
    int64_t dilh = 1;
    int64_t dilw = 1;

    int64_t groups = 1;

    int64_t padf = 0;
    int64_t padb = 0;
    int64_t padu = 0;
    int64_t padd = 0;
    int64_t padl = 0;
    int64_t padr = 0;
};

struct Conv2DInputShapes {
    int64_t in = 0;
    int64_t ih = 0;
    int64_t iw = 0;
    int64_t ic = 0;

    int64_t kn = 0;
    int64_t kh = 0;
    int64_t kw = 0;
    int64_t kc = 0;
};

struct Conv2DAttrs {
    int64_t str_h = 0;
    int64_t str_w = 0;

    int64_t dil_h = 1;
    int64_t dil_w = 1;

    int64_t groups = 1;

    int64_t pad_u = 0;
    int64_t pad_d = 0;
    int64_t pad_l = 0;
    int64_t pad_r = 0;
};

// NDHWC
constexpr size_t kNDimNDHWCIdx = 0;
constexpr size_t kDDimNDHWCIdx = 1;
constexpr size_t kHDimNDHWCIdx = 2;
constexpr size_t kWDimNDHWCIdx = 3;
constexpr size_t kCDimNDHWCIdx = 4;

// NCDHW
constexpr size_t kNDimNCDHWIdx = 0;
constexpr size_t kCDimNCDHWIdx = 1;
constexpr size_t kDDimNCDHWIdx = 2;
constexpr size_t kHDimNCDHWIdx = 3;
constexpr size_t kWDimNCDHWIdx = 4;

// DHWCN
constexpr size_t kDDimDHWCNIdx = 0;
constexpr size_t kHDimDHWCNIdx = 1;
constexpr size_t kWDimDHWCNIdx = 2;
constexpr size_t kCDimDHWCNIdx = 3;
constexpr size_t kNDimDHWCNIdx = 4;

// NCHW
constexpr size_t kNDimNCHWIdx = 0;
constexpr size_t kCDimNCHWIdx = 1;
constexpr size_t kHDimNCHWIdx = 2;
constexpr size_t kWDimNCHWIdx = 3;

// NHWC
constexpr size_t kNDimNHWCIdx = 0;
constexpr size_t kHDimNHWCIdx = 1;
constexpr size_t kWDimNHWCIdx = 2;
constexpr size_t kCDimNHWCIdx = 3;

// HWCN
constexpr size_t kHDimHWCNIdx = 0;
constexpr size_t kWDimHWCNIdx = 1;
constexpr size_t kCDimHWCNIdx = 2;
constexpr size_t kNDimHWCNIdx = 3;

// ND
constexpr size_t kDimNDIdx = 0;

constexpr size_t kDDimUnsupportIdx = -1;

// Deconv Strides IDX
constexpr size_t kHDimNCHWStridesIdx = 0;
constexpr size_t kWDimNCHWStridesIdx = 1;

// namespace ops_conv {
namespace NN {
namespace Conv {

/*
 * @brief: check whether the output shape is unknown rank shape
 * @param [out] output_shape: the output shape ptr
 * @return bool
 */
inline bool IsUnknownShape(const gert::Shape* check_shape) {
  for (size_t i = 0; i < check_shape->GetDimNum(); i++) {
    if (check_shape->GetDim(i) == UNKNOWN_DIM_VALUE_) {
      return true;
    }
  }
  return false;
}

/*
 * @brief: check whether the output shape is unknown rank
 * @param [out] output_shape: the output shape ptr
 * @return ge::graphStatus
 */
inline bool IsUnknownRank(const gert::Shape* check_shape) {
  return check_shape->GetDimNum() == 1 && check_shape->GetDim(0) == UNKNOWN_RANK_DIM_VALUE_;
}

bool GetConv3DXShape(
    const gert::InferShapeContext* const context, size_t x_idx, ge::Format x_format, bool avg_pool3d, Conv3DInputShapes& shapes);
bool GetConv3DFilterShape(const gert::InferShapeContext* const context, size_t filter_idx, Conv3DInputShapes& shapes);
bool GetConv3DStridesAndDilations(const gert::InferShapeContext* context, ge::Format x_format, Conv3DAttrs& attrs);
bool GetConv3DPads(
    const gert::InferShapeContext* context, const Conv3DInputShapes& shapes, size_t pads_idx, size_t padding_idx,
    Conv3DAttrs& attrs);
bool GetConvGroups(const gert::InferShapeContext* context, size_t groups_idx, Conv3DAttrs& attrs);
bool GetConv2DXShape(const gert::InferShapeContext* const context, size_t x_idx, ge::Format x_format, Conv2DInputShapes& shapes);
bool GetConv2DFilterShape(const gert::InferShapeContext* const context, size_t filter_idx, Conv2DInputShapes& shapes);
bool GetConv2DStridesAndDilations(
    const gert::InferShapeContext* context, ge::Format x_format, Conv2DAttrs& attrs, bool is_deconvolution);
bool GetConv2DGroups(const gert::InferShapeContext* const context, size_t groups_idx, Conv2DAttrs& attrs);
bool GetConv2DPads(
    const gert::InferShapeContext* context, const Conv2DInputShapes& shapes, const std::vector<size_t>& idx_vec,
    Conv2DAttrs& attrs);

}  // namespace Conv
}  // namespace NN
}  // namespace Ops

#endif // OPS_CONV_OP_PROTO_CUBE_UTIL_H_