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
#ifndef RUNTIME_KB_COMMON_UTILS_KB_STATUS_H_
#define RUNTIME_KB_COMMON_UTILS_KB_STATUS_H_
#include <cstdint>

namespace RuntimeKb {
using Status = uint32_t;

#define KB_DEF_ERRORNO(sysid, modid, name, value, desc)                                                             \
    constexpr RuntimeKb::Status name = ((((static_cast<uint32_t>(0xFFU & (static_cast<uint8_t>(sysid)))) << 24U) |  \
                                         ((static_cast<uint32_t>(0xFFU & (static_cast<uint8_t>(modid)))) << 16U)) | \
                                        (0xFFFFU & (static_cast<uint16_t>(value))));

KB_DEF_ERRORNO(0U, 0U, SUCCESS, 0U, "Success");
KB_DEF_ERRORNO(1U, 1U, KEY_NOT_EXIST, 1U, "Key not exists");
KB_DEF_ERRORNO(0xFFU, 0xFFU, FAILED, 0xFFFFU, "Failed");
} // namespace RuntimeKb
#endif
