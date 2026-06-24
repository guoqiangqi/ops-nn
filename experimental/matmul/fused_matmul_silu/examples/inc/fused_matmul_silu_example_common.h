/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef FUSED_MATMUL_SILU_EXAMPLE_COMMON_H_
#define FUSED_MATMUL_SILU_EXAMPLE_COMMON_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#define INFO_LOG(fmt, ...) printf("[INFO] " fmt "\n", ##__VA_ARGS__)
#define ERROR_LOG(fmt, ...) printf("[ERROR] " fmt "\n", ##__VA_ARGS__)

std::vector<uint8_t> ReadBinaryFile(const std::string& path);
std::vector<uint8_t> ReadBinaryFile(const std::string& path, size_t expectedSize);
void WriteBinaryFile(const std::string& path, const void* data, size_t size);

#endif // FUSED_MATMUL_SILU_EXAMPLE_COMMON_H_
