/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file data_utils.h
 * \brief
 */

#ifndef DATA_UTILS_H
#define DATA_UTILS_H
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
 
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <random>
#include <cstdint>
#include <cmath>
#include <algorithm>
 
#include "acl/acl.h"
 
typedef enum {
    DT_UNDEFINED = -1,
    FLOAT = 0,
    HALF = 1,
    INT8_T = 2,
    INT32_T = 3,
    UINT8_T = 4,
    INT16_T = 6,
    UINT16_T = 7,
    UINT32_T = 8,
    INT64_T = 9,
    UINT64_T = 10,
    DOUBLE = 11,
    BOOL = 12,
    STRING = 13,
    COMPLEX64 = 16,
    COMPLEX128 = 17,
    BF16 = 27
} printDataType;
 
#define INFO_LOG(fmt, args...) fprintf(stdout, "[INFO]  " fmt "\n", ##args)
#define WARN_LOG(fmt, args...) fprintf(stdout, "[WARN]  " fmt "\n", ##args)
#define ERROR_LOG(fmt, args...) fprintf(stdout, "[ERROR]  " fmt "\n", ##args)
// x = 0 不打印
#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
            std::cerr << __FILE__ << ":" << __LINE__ << " aclError:" << __ret << std::endl; \
        }                                                                                   \
    } while (0);
 
/**
 * @brief Read data from file
 * @param [in] filePath: file path
 * @param [out] fileSize: file size
 * @return read result
 */
bool ReadFile(const std::string &filePath, size_t &fileSize, void *buffer, size_t bufferSize)
{
    struct stat sBuf;
    int fileStatus = stat(filePath.data(), &sBuf);
    if (fileStatus == -1) {
        ERROR_LOG("failed to get file");
        return false;
    }
    if (S_ISREG(sBuf.st_mode) == 0) {
        ERROR_LOG("%s is not a file, please enter a file", filePath.c_str());
        return false;
    }
 
    std::ifstream file;
    file.open(filePath, std::ios::binary);
    if (!file.is_open()) {
        ERROR_LOG("Open file failed. path = %s", filePath.c_str());
        return false;
    }
 
    std::filebuf *buf = file.rdbuf();
    size_t size = buf->pubseekoff(0, std::ios::end, std::ios::in);
    if (size == 0) {
        ERROR_LOG("file size is 0");
        file.close();
        return false;
    }
    if (size > bufferSize) {
        ERROR_LOG("file size is larger than buffer size");
        file.close();
        return false;
    }
    buf->pubseekpos(0, std::ios::in);
    buf->sgetn(static_cast<char *>(buffer), size);
    fileSize = size;
    file.close();
    return true;
}
 
/**
 * @brief Write data to file
 * @param [in] filePath: file path
 * @param [in] buffer: data to write to file
 * @param [in] size: size to write
 * @return write result
 */
bool WriteFile(const std::string &filePath, const void *buffer, size_t size)
{
    if (buffer == nullptr) {
        ERROR_LOG("Write file failed. buffer is nullptr");
        return false;
    }
 
    int fd = open(filePath.c_str(), O_RDWR | O_CREAT | O_TRUNC, S_IRUSR | S_IWRITE);
    if (fd < 0) {
        ERROR_LOG("Open file failed. path = %s", filePath.c_str());
        return false;
    }
 
    size_t writeSize = write(fd, buffer, size);
    (void)close(fd);
    if (writeSize != size) {
        ERROR_LOG("Write file Failed.");
        return false;
    }
 
    return true;
}
 
template <typename T> void DoPrintData(const T *data, size_t count, size_t elementsPerRow)
{
    assert(elementsPerRow != 0);
    for (size_t i = 0; i < count; ++i) {
        std::cout << std::setw(10) << data[i];
        if (i % elementsPerRow == elementsPerRow - 1) {
            std::cout << std::endl;
        }
    }
}
 
void DoPrintHalfData(const aclFloat16 *data, size_t count, size_t elementsPerRow)
{
    assert(elementsPerRow != 0);
    for (size_t i = 0; i < count; ++i) {
        std::cout << std::setw(10) << std::setprecision(6) << aclFloat16ToFloat(data[i]);
        if (i % elementsPerRow == elementsPerRow - 1) {
            std::cout << std::endl;
        }
    }
}
 
void PrintData(const void *data, size_t count, printDataType dataType, size_t elementsPerRow = 16)
{
    if (data == nullptr) {
        ERROR_LOG("Print data failed. data is nullptr");
        return;
    }
 
    switch (dataType) {
        case BOOL:
            DoPrintData(reinterpret_cast<const bool *>(data), count, elementsPerRow);
            break;
        case INT8_T:
            DoPrintData(reinterpret_cast<const int8_t *>(data), count, elementsPerRow);
            break;
        case UINT8_T:
            DoPrintData(reinterpret_cast<const uint8_t *>(data), count, elementsPerRow);
            break;
        case INT16_T:
            DoPrintData(reinterpret_cast<const int16_t *>(data), count, elementsPerRow);
            break;
        case UINT16_T:
            DoPrintData(reinterpret_cast<const uint16_t *>(data), count, elementsPerRow);
            break;
        case INT32_T:
            DoPrintData(reinterpret_cast<const int32_t *>(data), count, elementsPerRow);
            break;
        case UINT32_T:
            DoPrintData(reinterpret_cast<const uint32_t *>(data), count, elementsPerRow);
            break;
        case INT64_T:
            DoPrintData(reinterpret_cast<const int64_t *>(data), count, elementsPerRow);
            break;
        case UINT64_T:
            DoPrintData(reinterpret_cast<const uint64_t *>(data), count, elementsPerRow);
            break;
        case HALF:
            DoPrintHalfData(reinterpret_cast<const aclFloat16 *>(data), count, elementsPerRow);
            break;
        case FLOAT:
            DoPrintData(reinterpret_cast<const float *>(data), count, elementsPerRow);
            break;
        case DOUBLE:
            DoPrintData(reinterpret_cast<const double *>(data), count, elementsPerRow);
            break;
        default:
            ERROR_LOG("Unsupported type: %d", dataType);
    }
    std::cout << std::endl;
}
 
 
int gen_data() {
    const int rows = 8;
    const int cols = 2048;
    const int total = rows * cols;
 
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(1.0f, 100.0f);
 
    std::vector<float> input_x(total);
    std::vector<float> input_y(total);
    std::vector<float> golden(total);
 
    // 生成输入数据
    for (int i = 0; i < total; ++i) {
        input_x[i] = (dis(gen));
        input_y[i] = (dis(gen));
    }
 
    // 计算结果
    for (int i = 0; i < total; ++i) {
        golden[i] = (input_x[i]) + (input_y[i]);
    }
 
    // 写入文件
    std::ofstream("./input/input_x.bin", std::ios::binary).write(
        reinterpret_cast<char*>(input_x.data()), input_x.size() * sizeof(uint32_t));
    std::ofstream("./input/input_y.bin", std::ios::binary).write(
        reinterpret_cast<char*>(input_y.data()), input_y.size() * sizeof(uint32_t));
    std::ofstream("./output/golden.bin", std::ios::binary).write(
        reinterpret_cast<char*>(golden.data()), golden.size() * sizeof(uint32_t));
 
    std::cout << "数据生成完成！" << std::endl;
    return 0;
}
 
 
 
const float relative_tol = 1e-3f;
const float absolute_tol = 1e-5f;
const float error_tol = 1e-3f;
 
// 读取二进制文件到浮点向量
std::vector<float> load_binary_file(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("无法打开文件: " + filename);
    }
 
    file.seekg(0, std::ios::end);
    size_t size = file.tellg() / sizeof(float);
    file.seekg(0, std::ios::beg);
 
    std::vector<float> data(size);
    file.read(reinterpret_cast<char*>(data.data()), size * sizeof(float));
    if (!file) {
        throw std::runtime_error("读取文件时出错: " + filename);
    }
 
    return data;
}
 
 
// 判断两个浮点数是否足够接近
bool is_close(float a, float b) {
    const float eps = 1e-40f; // 防止分母为零
    float diff = std::abs(a - b);
    return (diff <= absolute_tol) || (diff <= relative_tol * std::max(std::abs(a), std::abs(b) + eps));
}
 
// 主验证函数
bool verify_result(const std::string& output_filename, const std::string& golden_filename) {
    try {
        // 加载数据
        std::vector<float> output = load_binary_file(output_filename);
        std::vector<float> golden = load_binary_file(golden_filename);
 
        // 确保两个向量大小一致
        if (output.size() != golden.size()) {
            throw std::runtime_error("输出和金文件的大小不一致");
        }
 
        // 比较元素并统计不匹配的数量
        std::vector<size_t> different_indices;
        for (size_t i = 0; i < output.size(); ++i) {
            if (!is_close(output[i], golden[i])) {
                different_indices.push_back(i);
            }
        }
 
        // 输出比较结果
        std::cout << "golden\n";
        int cnt = 0;
        for (float val : golden) {
            cnt++;
            std::cout << val << " ";
            if (cnt >= 32) {
                std::cout << "..." << std::endl;
                cnt = 0;
                break;
            }
        }
        std::cout << "\noutput\n";
        for (float val : output) {
            cnt++;
            std::cout << val << " ";
            if (cnt >= 32) {
                std::cout << "..." << std::endl;
                cnt = 0;
                break;
            }
        }
        std::cout << std::endl;
 
        // 输出差异元素
        for (size_t i = 0; i < different_indices.size(); ++i) {
            size_t idx = different_indices[i];
            float output_val = output[idx];
            float golden_val = golden[idx];
            float rdiff = (golden_val != 0) ? std::abs((output_val - golden_val) / golden_val) : 0.0f;
 
            std::cout << "data index: " << std::setw(6) << idx
                      << ", expected: " << std::fixed << std::setprecision(9) << golden_val
                      << ", actual: " << output_val
                      << ", rdiff: " << std::setprecision(6) << rdiff << std::endl;
 
            if (i >= 100) break;
        }
 
        // 计算错误率
        float error_ratio = static_cast<float>(different_indices.size()) / golden.size();
        std::cout << "error ratio: " << std::fixed << std::setprecision(4) << error_ratio
                  << ", tolerance: " << error_tol << std::endl;
 
        // 返回是否通过验证
        return error_ratio <= error_tol;
    } catch (const std::exception& e) {
        std::cerr << "错误: " << e.what() << std::endl;
        return false;
    }
}
 
#endif // DATA_UTILS_H