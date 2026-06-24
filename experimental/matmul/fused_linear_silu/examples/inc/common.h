/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#ifndef FUSED_LINEAR_SILU_EXAMPLE_COMMON_H_
#define FUSED_LINEAR_SILU_EXAMPLE_COMMON_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#define INFO_LOG(fmt, ...) printf("[INFO] " fmt "\n", ##__VA_ARGS__)
#define ERROR_LOG(fmt, ...) printf("[ERROR] " fmt "\n", ##__VA_ARGS__)

std::vector<uint8_t> ReadBinaryFile(const std::string &path);
void WriteBinaryFile(const std::string &path, const void *data, size_t size);

#endif // FUSED_LINEAR_SILU_EXAMPLE_COMMON_H_
