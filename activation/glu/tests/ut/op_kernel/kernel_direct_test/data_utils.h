/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the CANN Open Software License Agreement Version 2.0.
 */

#ifndef DATA_UTILS_H
#define DATA_UTILS_H

#include <fstream>
#include <iostream>
#include <string>

inline void ReadFile(const std::string& fileName, size_t fileSize, void* buffer, size_t bufferSize)
{
    if (bufferSize < fileSize) {
        std::cerr << "Buffer size is too small" << std::endl;
        return;
    }

    std::ifstream file(fileName, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << fileName << std::endl;
        return;
    }

    file.read(static_cast<char*>(buffer), fileSize);
    file.close();
}

inline void WriteFile(const std::string& fileName, const void* buffer, size_t size)
{
    std::ofstream file(fileName, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << fileName << std::endl;
        return;
    }

    file.write(static_cast<const char*>(buffer), size);
    file.close();
}

#endif // DATA_UTILS_H
