/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include "common.h"

#include <fstream>
#include <stdexcept>

std::vector<uint8_t> ReadBinaryFile(const std::string &path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("failed to open " + path);
    }
    auto size = static_cast<size_t>(file.tellg());
    std::vector<uint8_t> data(size);
    file.seekg(0, std::ios::beg);
    file.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(size));
    return data;
}

void WriteBinaryFile(const std::string &path, const void *data, size_t size)
{
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("failed to write " + path);
    }
    file.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(size));
}
