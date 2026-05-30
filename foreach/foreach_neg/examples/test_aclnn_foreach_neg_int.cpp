/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_foreach_neg.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
  int64_t shapeSize = 1;
  for (auto dim : shape) {
    shapeSize *= dim;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return ACL_SUCCESS;
}

std::vector<int64_t> ParseShape(const std::string& text)
{
  std::vector<int64_t> shape;
  std::stringstream ss(text);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) {
      shape.push_back(std::stoll(item));
    }
  }
  return shape;
}

struct CaseConfig {
  std::string name = "custom";
  std::string dtype = "int16";
  std::vector<std::vector<int64_t>> shapes = {{125, 58}, {125, 58}, {125, 58}};
  double minVal = -32768.0;
  double maxVal = 32767.0;
  int32_t deviceId = 0;
};

void PrintUsage(const char* prog)
{
  LOG_PRINT(
      "Usage: %s [--preset test001|test002|test003|test004|test005|test006|test007|test008|test009|custom] "
      "[--dtype float32|float16|int32|int16|int8|uint8] [--shape0 125,58] [--shape1 125,58] "
      "[--shape2 125,58] [--min -5] [--max 5] [--device 0]\n",
      prog);
}

std::vector<CaseConfig> GetPresetCases(const std::string& preset, int32_t deviceId)
{
  std::vector<CaseConfig> cases = {
      {"test001_int16_125x58", "int16", {{125, 58}, {125, 58}, {125, 58}}, -32768.0, 32767.0, deviceId},
      {"test002_int8_43x46", "int8", {{43, 46}, {43, 46}, {43, 46}}, -128.0, 127.0, deviceId},
      {"test003_uint8_3x2x2x2", "uint8", {{3, 2, 2, 2}, {3, 2, 2, 2}, {3, 2, 2, 2}}, 0.0, 255.0,
       deviceId},
      {"test004_int16_12", "int16", {{12}, {12}, {12}}, -32768.0, 32767.0, deviceId},
      {"test005_int8_25x15x3x5x37x12", "int8",
       {{25, 15, 3, 5, 37, 12}, {25, 15, 3, 5, 37, 12}, {25, 15, 3, 5, 37, 12}}, -128.0, 127.0,
       deviceId},
      {"test006_uint8_23x95x2149x77", "uint8",
       {{23, 95, 2149, 77}, {23, 95, 2149, 77}, {23, 95, 2149, 77}}, 0.0, 255.0, deviceId},
      {"test007_int16_25x29x9x98", "int16",
       {{25, 29, 9, 98}, {25, 29, 9, 98}, {25, 29, 9, 98}}, -32768.0, 32767.0, deviceId},
      {"test008_int8_10x15x71x117", "int8",
       {{10, 15, 71, 117}, {10, 15, 71, 117}, {10, 15, 71, 117}}, -128.0, 127.0, deviceId},
      {"test009_uint8_26x25x59x21", "uint8",
       {{26, 25, 59, 21}, {26, 25, 59, 21}, {26, 25, 59, 21}}, 0.0, 255.0, deviceId},
  };

  if (preset.rfind("test", 0) == 0) {
    int index = std::stoi(preset.substr(4)) - 1;
    if (index >= 0 && index < static_cast<int>(cases.size())) {
      return {cases[static_cast<size_t>(index)]};
    }
  }
  return {};
}

template <typename T>
T SaturateFromDouble(double value)
{
  if (std::is_integral<T>::value) {
    double minValue = static_cast<double>(std::numeric_limits<T>::min());
    double maxValue = static_cast<double>(std::numeric_limits<T>::max());
    value = std::min(std::max(std::round(value), minValue), maxValue);
  }
  return static_cast<T>(value);
}

aclFloat16 FloatToAclFloat16(float value)
{
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000U;
  uint32_t exp = (bits >> 23) & 0xFFU;
  uint32_t mantissa = bits & 0x7FFFFFU;

  if (exp == 0xFFU) {
    return static_cast<aclFloat16>(sign | (mantissa == 0 ? 0x7C00U : 0x7E00U));
  }

  int32_t newExp = static_cast<int32_t>(exp) - 127 + 15;
  if (newExp >= 31) {
    return static_cast<aclFloat16>(sign | 0x7C00U);
  }
  if (newExp <= 0) {
    if (newExp < -10) {
      return static_cast<aclFloat16>(sign);
    }
    mantissa = (mantissa | 0x800000U) >> (1 - newExp);
    return static_cast<aclFloat16>(sign | ((mantissa + 0x1000U) >> 13));
  }

  uint32_t roundedMantissa = mantissa + 0x1000U;
  if (roundedMantissa & 0x800000U) {
    roundedMantissa = 0;
    ++newExp;
    if (newExp >= 31) {
      return static_cast<aclFloat16>(sign | 0x7C00U);
    }
  }
  return static_cast<aclFloat16>(sign | (static_cast<uint32_t>(newExp) << 10) | (roundedMantissa >> 13));
}

float AclFloat16ToFloat(aclFloat16 value)
{
  uint32_t sign = (static_cast<uint32_t>(value) & 0x8000U) << 16;
  uint32_t exp = (static_cast<uint32_t>(value) >> 10) & 0x1FU;
  uint32_t mantissa = static_cast<uint32_t>(value) & 0x3FFU;
  uint32_t bits = 0;

  if (exp == 0) {
    if (mantissa == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mantissa & 0x400U) == 0) {
        mantissa <<= 1;
        --exp;
      }
      mantissa &= 0x3FFU;
      bits = sign | ((exp + 127 - 15) << 23) | (mantissa << 13);
    }
  } else if (exp == 0x1FU) {
    bits = sign | 0x7F800000U | (mantissa << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mantissa << 13);
  }

  float result = 0.0f;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

template <>
aclFloat16 SaturateFromDouble<aclFloat16>(double value)
{
  return FloatToAclFloat16(static_cast<float>(value));
}

template <typename T>
double ToDouble(T value)
{
  return static_cast<double>(value);
}

template <>
double ToDouble<aclFloat16>(aclFloat16 value)
{
  return static_cast<double>(AclFloat16ToFloat(value));
}

template <typename T>
void GenerateData(std::vector<T>& data, double minVal, double maxVal, uint32_t seed)
{
  std::mt19937 gen(seed);
  if (std::is_integral<T>::value) {
    std::uniform_int_distribution<int32_t> dist(static_cast<int32_t>(minVal), static_cast<int32_t>(maxVal));
    for (auto& item : data) {
      item = static_cast<T>(dist(gen));
    }
  } else {
    std::uniform_real_distribution<float> dist(static_cast<float>(minVal), static_cast<float>(maxVal));
    for (auto& item : data) {
      item = SaturateFromDouble<T>(dist(gen));
    }
  }
}

template <>
void GenerateData<aclFloat16>(std::vector<aclFloat16>& data, double minVal, double maxVal, uint32_t seed)
{
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(static_cast<float>(minVal), static_cast<float>(maxVal));
  for (auto& item : data) {
    item = FloatToAclFloat16(dist(gen));
  }
}

template <typename T>
void ComputeNegReference(const std::vector<T>& input, std::vector<T>& expected)
{
  for (size_t i = 0; i < input.size(); ++i) {
    expected[i] = SaturateFromDouble<T>(-ToDouble(input[i]));
  }
}

template <>
void ComputeNegReference<aclFloat16>(const std::vector<aclFloat16>& input, std::vector<aclFloat16>& expected)
{
  for (size_t i = 0; i < input.size(); ++i) {
    expected[i] = FloatToAclFloat16(-AclFloat16ToFloat(input[i]));
  }
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
  auto size = GetShapeSize(shape) * static_cast<int64_t>(sizeof(T));
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
    strides[static_cast<size_t>(i)] = shape[static_cast<size_t>(i + 1)] * strides[static_cast<size_t>(i + 1)];
  }

  *tensor = aclCreateTensor(
      shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
      *deviceAddr);
  CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_FAILURE);
  return ACL_SUCCESS;
}

template <typename T>
bool VerifyResult(const std::string& name, const std::vector<T>& result, const std::vector<T>& expected,
                  double tolerance)
{
  bool pass = true;
  int64_t errorCount = 0;
  for (size_t i = 0; i < result.size(); ++i) {
    double actual = ToDouble(result[i]);
    double expect = ToDouble(expected[i]);
    double diff = std::abs(actual - expect);
    if (diff > tolerance) {
      if (errorCount < 10) {
        LOG_PRINT("%s mismatch[%zu]: result=%f, expected=%f, diff=%f\n", name.c_str(), i, actual, expect, diff);
      }
      ++errorCount;
      pass = false;
    }
  }
  if (errorCount > 0) {
    LOG_PRINT("%s total mismatches: %ld\n", name.c_str(), errorCount);
  }
  return pass;
}

double GetToleranceForDtype(const std::string& dtype)
{
  if (dtype == "float32") {
    return 1e-3;
  }
  if (dtype == "float16") {
    return 1e-2;
  }
  return 0.0;
}

template <typename T>
aclError RunCase(const CaseConfig& cfg, aclDataType dataType)
{
  aclrtStream stream = nullptr;
  auto ret = Init(cfg.deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  constexpr size_t tensorCount = 3;
  std::vector<std::vector<T>> inputs(tensorCount);
  std::vector<std::vector<T>> outputs(tensorCount);
  std::vector<std::vector<T>> expected(tensorCount);
  std::vector<void*> inputDeviceAddr(tensorCount, nullptr);
  std::vector<void*> outputDeviceAddr(tensorCount, nullptr);
  std::vector<aclTensor*> inputTensors(tensorCount, nullptr);
  std::vector<aclTensor*> outputTensors(tensorCount, nullptr);

  for (size_t i = 0; i < tensorCount; ++i) {
    int64_t size = GetShapeSize(cfg.shapes[i]);
    inputs[i].resize(static_cast<size_t>(size));
    outputs[i].assign(static_cast<size_t>(size), SaturateFromDouble<T>(0));
    expected[i].assign(static_cast<size_t>(size), SaturateFromDouble<T>(0));
    GenerateData(inputs[i], cfg.minVal, cfg.maxVal, static_cast<uint32_t>(12345U + i * 11111U));
    ComputeNegReference(inputs[i], expected[i]);

    ret = CreateAclTensor(inputs[i], cfg.shapes[i], &inputDeviceAddr[i], dataType, &inputTensors[i]);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(outputs[i], cfg.shapes[i], &outputDeviceAddr[i], dataType, &outputTensors[i]);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
  }

  aclTensorList* tensorListInput = aclCreateTensorList(inputTensors.data(), inputTensors.size());
  aclTensorList* tensorListOutput = aclCreateTensorList(outputTensors.data(), outputTensors.size());
  CHECK_RET(tensorListInput != nullptr && tensorListOutput != nullptr, LOG_PRINT("aclCreateTensorList failed.\n");
            return ACL_ERROR_FAILURE);

  uint64_t workspaceSize = 0;
  void* workspaceAddr = nullptr;
  aclOpExecutor* executor = nullptr;
  ret = aclnnForeachNegGetWorkspaceSize(tensorListInput, tensorListOutput, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachNegGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }

  ret = aclnnForeachNeg(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachNeg failed. ERROR: %d\n", ret); return ret);

  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  LOG_PRINT("case=%s dtype=%s\n", cfg.name.c_str(), cfg.dtype.c_str());
  bool pass = true;
  double tolerance = GetToleranceForDtype(cfg.dtype);
  for (size_t i = 0; i < tensorCount; ++i) {
    int64_t size = GetShapeSize(cfg.shapes[i]);
    std::vector<T> result(static_cast<size_t>(size), SaturateFromDouble<T>(0));
    ret = aclrtMemcpy(result.data(), result.size() * sizeof(T), outputDeviceAddr[i], size * sizeof(T),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result%zu from device to host failed. ERROR: %d\n", i, ret);
              return ret);

    LOG_PRINT("result%zu first values:\n", i);
    for (int64_t j = 0; j < std::min<int64_t>(size, 10); ++j) {
      LOG_PRINT("result%zu[%ld] is: %f, expected: %f\n", i, j, ToDouble(result[static_cast<size_t>(j)]),
                ToDouble(expected[i][static_cast<size_t>(j)]));
    }
    pass = VerifyResult("result" + std::to_string(i), result, expected[i], tolerance) && pass;
  }

  LOG_PRINT("Verification %s!\n", pass ? "PASSED" : "FAILED");

  aclDestroyTensorList(tensorListInput);
  aclDestroyTensorList(tensorListOutput);
  for (size_t i = 0; i < tensorCount; ++i) {
    aclDestroyTensor(inputTensors[i]);
    aclDestroyTensor(outputTensors[i]);
    aclrtFree(inputDeviceAddr[i]);
    aclrtFree(outputDeviceAddr[i]);
  }
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(cfg.deviceId);
  aclFinalize();
  return pass ? ACL_SUCCESS : ACL_ERROR_FAILURE;
}

aclError DispatchCase(const CaseConfig& cfg)
{
  if (cfg.dtype == "float32") {
    return RunCase<float>(cfg, ACL_FLOAT);
  }
  if (cfg.dtype == "float16") {
    return RunCase<aclFloat16>(cfg, ACL_FLOAT16);
  }
  if (cfg.dtype == "int32") {
    return RunCase<int32_t>(cfg, ACL_INT32);
  }
  if (cfg.dtype == "int16") {
    return RunCase<int16_t>(cfg, ACL_INT16);
  }
  if (cfg.dtype == "int8") {
    return RunCase<int8_t>(cfg, ACL_INT8);
  }
  if (cfg.dtype == "uint8") {
    return RunCase<uint8_t>(cfg, ACL_UINT8);
  }

  LOG_PRINT("Unsupported dtype: %s\n", cfg.dtype.c_str());
  return ACL_ERROR_FAILURE;
}

bool ParseArgs(int argc, char** argv, std::string& preset, CaseConfig& custom)
{
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--preset" && i + 1 < argc) {
      preset = argv[++i];
    } else if (arg == "--dtype" && i + 1 < argc) {
      custom.dtype = argv[++i];
      preset = "custom";
    } else if (arg == "--shape0" && i + 1 < argc) {
      custom.shapes[0] = ParseShape(argv[++i]);
      preset = "custom";
    } else if (arg == "--shape1" && i + 1 < argc) {
      custom.shapes[1] = ParseShape(argv[++i]);
      preset = "custom";
    } else if (arg == "--shape2" && i + 1 < argc) {
      custom.shapes[2] = ParseShape(argv[++i]);
      preset = "custom";
    } else if (arg == "--min" && i + 1 < argc) {
      custom.minVal = std::stod(argv[++i]);
      preset = "custom";
    } else if (arg == "--max" && i + 1 < argc) {
      custom.maxVal = std::stod(argv[++i]);
      preset = "custom";
    } else if (arg == "--device" && i + 1 < argc) {
      custom.deviceId = std::stoi(argv[++i]);
    } else if (arg == "--help") {
      PrintUsage(argv[0]);
      return false;
    } else {
      LOG_PRINT("Unknown arg: %s\n", arg.c_str());
      PrintUsage(argv[0]);
      return false;
    }
  }
  return true;
}

int main(int argc, char** argv)
{
  std::string preset = "test001";
  CaseConfig custom;
  if (!ParseArgs(argc, argv, preset, custom)) {
    return 0;
  }

  std::vector<CaseConfig> cases;
  if (preset == "custom") {
    cases = {custom};
  } else {
    cases = GetPresetCases(preset, custom.deviceId);
  }
  if (cases.empty()) {
    LOG_PRINT("Unsupported preset: %s\n", preset.c_str());
    PrintUsage(argv[0]);
    return 1;
  }

  bool allPass = true;
  for (const auto& testCase : cases) {
    auto ret = DispatchCase(testCase);
    allPass = (ret == ACL_SUCCESS) && allPass;
  }
  return allPass ? 0 : 1;
}
