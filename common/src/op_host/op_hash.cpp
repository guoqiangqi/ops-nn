/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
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
#include "op_hash.h"
#include "kb_log.h"
#include "kb_common.h"
namespace RuntimeKb {
uint32_t CommonHash(const void* src, uint32_t len, uint32_t seed)
{
    RTKB_CHECK(src == nullptr, CANNKB_LOGE("Src is nullptr."), return seed);
    const uint32_t* ky = static_cast<const uint32_t*>(src);
    uint32_t hash_ky = seed;
    uint32_t tmp_ky = 0U;
    for (uint32_t i = len >> 2; i > 0; i--) {
        tmp_ky = *ky;
        ky++;
        HashCombine(tmp_ky, hash_ky);
    }
    const uint8_t* rest_ky = static_cast<const uint8_t*>(src);
    for (uint32_t i = len & 3; i; i--) {
        tmp_ky <<= kEightBitShift;
        tmp_ky |= rest_ky[i - 1];
    }
    HashCombine(tmp_ky, hash_ky);

    hash_ky ^= len;
    hash_ky ^= hash_ky >> kSixtennBitShift;
    return hash_ky;
}
} // namespace RuntimeKb
