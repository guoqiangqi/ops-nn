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
 * \file math_util.h
 * \brief
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace Ops {
namespace NN {
namespace Conv {

class MathUtil {
 public:
  static int32_t GetGcd(int32_t param1, int32_t param2);
  static void GetFactors(std::vector<int32_t> &factor_list, int64_t src_num, int32_t max_factor);
  static int64_t Lcm(int64_t param1, int64_t param2);
  static int64_t Lcm(int32_t param1, int32_t param2);
};

}  // namespace Conv
}  // namespace NN
}  // namespace Ops
