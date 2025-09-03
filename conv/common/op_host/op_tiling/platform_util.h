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
 * \file platform_util.h
 * \brief
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <string>
#include "tbe_tiling_api.h"

namespace Ops {
namespace NN {
namespace Conv {
class PlatformUtil {
 public:
  static void ParseRuntimePlatformInfo(optiling::Conv3DBackpropV2CompileInfo& compileInfo, const char *op_name, fe::PlatFormInfos &platform_info);

 private:
  static void GetLocalMemSize(fe::PlatFormInfos &platform_info, const std::string &lable, const std::string &mem_type, uint64_t &size);
  static void GetChipFeature(fe::PlatFormInfos &platform_info, const std::string &lable,
                             const std::string &platform_info_key, const std::string &true_value, bool &value);
  static void GetAICoreIntrinsicDtype(fe::PlatFormInfos &platform_info, const std::string &intrinsic_name, bool &value);
};

}  // namespace Conv
}  // namespace NN
}  // namespace Ops
