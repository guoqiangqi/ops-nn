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
 * \file math_util.cc
 * \brief function of math_util
 */

#include <algorithm>
#include <cmath>
#include <numeric>
#include "math_util.h"

namespace Ops {
namespace NN {
namespace Conv {

int32_t MathUtil::GetGcd(int32_t param1, int32_t param2) {
  // get greatest common divisor of param1 and param2
  if (param1 < param2) {
    std::swap(param1, param2);
  }
  if (param2 == 0) {
    return 0;
  }
  if (param1 % param2 == 0) {
    return param2;
  } else {
    return GetGcd(param2, param1 - param2);
  }
}

void MathUtil::GetFactors(std::vector<int32_t> &factor_list, int64_t src_num, int32_t max_factor) {
  int32_t max_num = static_cast<int32_t>(std::min(src_num, static_cast<int64_t>(max_factor)));
  for (int32_t factor = 1; factor <= max_num; factor++) {
    if (src_num % factor == 0) {
      factor_list.push_back(factor);
    }
  }
}

}  // namespace Conv
}  // namespace NN
}  // namespace Ops
