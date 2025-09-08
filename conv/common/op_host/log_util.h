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
 * \file log_util.h
 * \brief
 */
#ifndef OPS_LOG_UTIL_H_
#define OPS_LOG_UTIL_H_

#include <string>
#include <exe_graph/runtime/tiling_context.h>

namespace Ops {
namespace NN {
namespace Conv {

template <typename T> std::string Shape2String(const T& shape);
std::string TensorDesc2String(const gert::StorageShape *shape, const gert::CompileTimeTensorDesc *tensor);
std::string DebugTilingContext(gert::TilingContext *context);
std::string DebugTilingData(gert::TilingContext *context);

}  // namespace Conv
}  // namespace NN
}  // namesapce Ops

#endif // OPS_LOG_UTIL_H_
