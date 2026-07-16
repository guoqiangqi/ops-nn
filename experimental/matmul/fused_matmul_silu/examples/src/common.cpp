/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "fused_matmul_silu_example_common.h"

#include <fstream>
#include <stdexcept>

std::vector<uint8_t> ReadBinaryFile(const std::string& path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("failed to open " + path);
    }
    auto endPos = file.tellg();
    if (endPos < 0) {
        throw std::runtime_error("failed to get file size " + path);
    }
    auto size = static_cast<size_t>(endPos);
    std::vector<uint8_t> data(size);
    if (!file.seekg(0, std::ios::beg)) {
        throw std::runtime_error("failed to seek " + path);
    }
    if (!file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("failed to read " + path);
    }
    return data;
}

std::vector<uint8_t> ReadBinaryFile(const std::string& path, size_t expectedSize)
{
    auto data = ReadBinaryFile(path);
    if (data.size() != expectedSize) {
        throw std::runtime_error("unexpected file size " + path);
    }
    return data;
}

void WriteBinaryFile(const std::string& path, const void* data, size_t size)
{
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("failed to write " + path);
    }
    if (!file.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("failed to write " + path);
    }
}
