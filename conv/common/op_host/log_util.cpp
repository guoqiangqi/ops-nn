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
 * \file log_util.cpp
 * \brief function of log_util
 */

#include "log_util.h"
#include <string>
#include <sstream>
#include <log/log.h>
#include <graph/utils/type_utils.h>

namespace Ops {
namespace NN {
namespace Conv {

template <typename T>
std::string Shape2String(const T& shape) {
    std::ostringstream oss;
    oss << "[";
    if (shape.GetDimNum() > 0) {
        for (size_t i = 0; i < shape.GetDimNum() - 1; ++i) {
            oss << shape.GetDim(i) << ", ";
        }
        oss << shape.GetDim(shape.GetDimNum() - 1);
    }
    oss << "]";
    return oss.str();
}

std::string TensorDesc2String(const gert::StorageShape *shape, const gert::CompileTimeTensorDesc *tensor) {
  if (shape == nullptr || tensor == nullptr) {
    return "nil ";
  }

  std::ostringstream oss;
  oss << "(dtype: " << ge::TypeUtils::DataTypeToAscendString(tensor->GetDataType()).GetString() << "),";
  oss << "(shape:" << Shape2String(shape->GetStorageShape()) << "),";
  oss << "(ori_shape:" << Shape2String(shape->GetOriginShape()) << "),";
  oss << "(format: "
      << ge::TypeUtils::FormatToAscendString(static_cast<ge::Format>(ge::GetPrimaryFormat(tensor->GetStorageFormat()))).GetString()
      << "),";
  oss << "(ori_format: " << ge::TypeUtils::FormatToAscendString(tensor->GetOriginFormat()).GetString() << ") ";

  return oss.str();
}

std::string DebugTilingContext(gert::TilingContext *context) {
  std::ostringstream oss;
  for (size_t i = 0; i < context->GetComputeNodeInfo()->GetInputsNum(); ++i) {
    oss << "input" << i << ": ";
    oss << TensorDesc2String(context->GetInputShape(i), context->GetInputDesc(i));
  }

  for (size_t i = 0; i < context->GetComputeNodeInfo()->GetOutputsNum(); ++i) {
    oss << "output" << i << ": ";
    oss << TensorDesc2String(context->GetOutputShape(i), context->GetOutputDesc(i));
  }
  return oss.str();
}

std::string DebugTilingData(gert::TilingContext *context) {
  auto tiling_data = context->GetRawTilingData();
  auto data_size = tiling_data->GetDataSize();
  auto data = reinterpret_cast<const int32_t *>(tiling_data->GetData());
  size_t len = data_size / sizeof(int32_t);
  std::ostringstream oss;
  for (size_t i = 0; i < len; i++) {
    oss << data[i] << ", ";
  }

  return oss.str();
}

}  // namespace Conv
}  // namespace NN
}  // namespace Ops
