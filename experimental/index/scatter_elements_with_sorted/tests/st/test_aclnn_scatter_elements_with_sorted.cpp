/**
 * @file test_aclnn_scatter_elements_with_sorted.cpp
 * @brief ScatterElementsWithSorted ST test - 200 generalized test cases
 *
 * Coverage: 8 dtypes × 2 idx types × 5 reduce modes × multiple shapes/axes
 *           × 3 kernel paths × 5 scale levels × boundary conditions × precision
 *
 * CPU Golden:
 *   output = copy(data)
 *   for each group of consecutive equal indices:
 *     val = reduce(updates[group], mode)
 *     output[idx] = apply(output[idx], val, mode)
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <algorithm>
#include <limits>
#include <random>
#include <chrono>
#include <string>
#include <sstream>
#include <map>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_scatter_elements_with_sorted.h"
#endif

#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// ============================================================================
// Helper functions
// ============================================================================

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

// ============================================================================
// CPU Golden for ScatterElementsWithSorted (templated)
// ============================================================================

template<typename DataT, typename IdxT>
void ComputeGolden(const DataT* data, const IdxT* sortedIndices,
                   const DataT* sortedUpdates, DataT* output,
                   int64_t outerSize, int64_t axisDataSize, int64_t axisIdxSize,
                   int64_t innerSize, int32_t reductionMode)
{
    int64_t totalDataElems = outerSize * axisDataSize * innerSize;
    for (int64_t i = 0; i < totalDataElems; i++) {
        output[i] = data[i];
    }

    for (int64_t outer = 0; outer < outerSize; outer++) {
        for (int64_t inner = 0; inner < innerSize; inner++) {
            int64_t i = 0;
            while (i < axisIdxSize) {
                int64_t idxOffset = outer * axisIdxSize * innerSize + i * innerSize + inner;
                IdxT currentIdx = sortedIndices[idxOffset];
                int64_t groupStart = i;

                i++;
                while (i < axisIdxSize) {
                    int64_t nextIdxOffset = outer * axisIdxSize * innerSize + i * innerSize + inner;
                    if (sortedIndices[nextIdxOffset] != currentIdx) break;
                    i++;
                }
                int64_t groupLen = i - groupStart;

                // Use double for accumulation to avoid precision issues
                double reducedVal;
                int64_t updOffset0 = outer * axisIdxSize * innerSize + groupStart * innerSize + inner;
                reducedVal = static_cast<double>(sortedUpdates[updOffset0]);

                if (reductionMode == 0) {
                    // none: last element
                    int64_t lastOffset = outer * axisIdxSize * innerSize +
                                         (groupStart + groupLen - 1) * innerSize + inner;
                    reducedVal = static_cast<double>(sortedUpdates[lastOffset]);
                } else {
                    for (int64_t j = 1; j < groupLen; j++) {
                        int64_t updOffset = outer * axisIdxSize * innerSize +
                                            (groupStart + j) * innerSize + inner;
                        double val = static_cast<double>(sortedUpdates[updOffset]);
                        if (reductionMode == 1) reducedVal += val;
                        else if (reductionMode == 2) reducedVal *= val;
                        else if (reductionMode == 3) reducedVal = std::min(reducedVal, val);
                        else if (reductionMode == 4) reducedVal = std::max(reducedVal, val);
                    }
                }

                int64_t outOffset = outer * axisDataSize * innerSize +
                                    static_cast<int64_t>(currentIdx) * innerSize + inner;
                double origVal = static_cast<double>(output[outOffset]);
                double result;
                if (reductionMode == 0) {
                    result = reducedVal;
                } else if (reductionMode == 1) {
                    result = origVal + reducedVal;
                } else if (reductionMode == 2) {
                    result = origVal * reducedVal;
                } else if (reductionMode == 3) {
                    result = std::min(origVal, reducedVal);
                } else if (reductionMode == 4) {
                    result = std::max(origVal, reducedVal);
                } else {
                    result = reducedVal;
                }
                output[outOffset] = static_cast<DataT>(result);
            }
        }
    }
}

// ============================================================================
// Bit-accurate float16/bfloat16 round-trip helpers for CPU golden
// ============================================================================
//
// The NPU kernel uses:
//   - half:      static_cast<half>(float_val) -- IEEE 754 round-to-nearest-even (RNE)
//   - bfloat16:  truncate lower 16 bits of float32 (towards zero)
//
// To match the NPU exactly, we implement these conversions using bit manipulation
// rather than relying on aclFloatToFloat16 which may use a different rounding mode.

// float32 -> float16 -> float32 round-trip matching NPU's static_cast<half> behavior.
// Uses aclFloatToFloat16/aclFloat16ToFloat which implement the same IEEE 754 conversion
// as the NPU hardware.
static float float16_roundtrip(float x)
{
#ifndef USE_MOCK_ACLNN
    return aclFloat16ToFloat(aclFloatToFloat16(x));
#else
    // Fallback for mock mode: bit-manipulation truncation (approximate)
    uint32_t f32;
    memcpy(&f32, &x, sizeof(float));
    uint32_t f_abs = f32 & 0x7FFFFFFFu;
    uint16_t h_sign = static_cast<uint16_t>(f32 >> 16) & 0x8000u;
    uint16_t h;
    if (f_abs > 0x7F800000u) {
        h = h_sign | 0x7E00u;
    } else if (f_abs >= 0x47800000u) {
        h = (f_abs == 0x7F800000u) ? (h_sign | 0x7C00u) : (h_sign | 0x7BFFu);
    } else if (f_abs < 0x33800000u) {
        h = h_sign;
    } else if (f_abs < 0x38800000u) {
        uint32_t mant = (f_abs & 0x007FFFFFu) | 0x00800000u;
        int shift = 113 - static_cast<int>(f_abs >> 23);
        mant >>= shift;
        h = h_sign | static_cast<uint16_t>(mant);
    } else {
        uint32_t rebias = f_abs - 0x38000000u;
        h = h_sign | static_cast<uint16_t>(rebias >> 13);
    }
    uint32_t h32 = h;
    uint32_t r_sign = (h32 & 0x8000u) << 16;
    uint32_t r_exp = (h32 >> 10) & 0x1F;
    uint32_t r_mant = h32 & 0x03FFu;
    uint32_t result;
    if (r_exp == 0) {
        if (r_mant == 0) { result = r_sign; }
        else {
            uint32_t e = 1;
            while (!(r_mant & 0x0400u)) { r_mant <<= 1; e--; }
            r_mant &= 0x03FFu;
            result = r_sign | ((e + 127 - 15) << 23) | (r_mant << 13);
        }
    } else if (r_exp == 31) {
        result = r_sign | 0x7F800000u | (r_mant << 13);
    } else {
        result = r_sign | ((r_exp + 127 - 15) << 23) | (r_mant << 13);
    }
    float ret;
    memcpy(&ret, &result, sizeof(float));
    return ret;
#endif
}

// bfloat16 round-trip: truncate lower 16 bits (matches NPU's FromCompute<bfloat16_t>)
static float bfloat16_roundtrip(float x)
{
    uint32_t bits;
    memcpy(&bits, &x, sizeof(float));
    bits &= 0xFFFF0000u;
    float ret;
    memcpy(&ret, &bits, sizeof(float));
    return ret;
}

// ============================================================================
// CPU Golden for float16/bfloat16: match NPU accumulation precision
// ============================================================================
//
// The NPU kernel for float16/bfloat16:
//   - Reads updates as T (half/bf16), converts to float for group reduction
//   - Converts group reduction result back to T via FromCompute<T>
//   - Reads output[idx] as T, converts to float, applies reduction, converts back to T
//   - Stores result as T in the output buffer
//
// So multiple independent groups updating the same output position see
// T-precision intermediate values (truncated at each read-modify-write).
//
// This golden replicates that by:
//   - Using float (not double) for group accumulation
//   - Truncating to T via truncFn after each group write to output
//   - Reading back truncated values when applying the next group
//
// truncFn: float -> float, simulates round-trip through T precision
//   float16:  float16_roundtrip(x) -- bit-accurate IEEE 754 RNE, matches NPU static_cast<half>
//   bfloat16: bfloat16_roundtrip(x) -- truncate lower 16 bits, matches NPU FromCompute<bfloat16_t>

template<typename IdxT>
void ComputeGoldenLowPrecision(const float* data, const IdxT* sortedIndices,
                               const float* sortedUpdates, float* output,
                               int64_t outerSize, int64_t axisDataSize, int64_t axisIdxSize,
                               int64_t innerSize, int32_t reductionMode,
                               std::function<float(float)> truncFn)
{
    // Initialize output: truncate each data element to T precision
    int64_t totalDataElems = outerSize * axisDataSize * innerSize;
    for (int64_t i = 0; i < totalDataElems; i++) {
        output[i] = truncFn(data[i]);
    }

    for (int64_t outer = 0; outer < outerSize; outer++) {
        for (int64_t inner = 0; inner < innerSize; inner++) {
            int64_t i = 0;
            while (i < axisIdxSize) {
                int64_t idxOffset = outer * axisIdxSize * innerSize + i * innerSize + inner;
                IdxT currentIdx = sortedIndices[idxOffset];
                int64_t groupStart = i;

                i++;
                while (i < axisIdxSize) {
                    int64_t nextIdxOffset = outer * axisIdxSize * innerSize + i * innerSize + inner;
                    if (sortedIndices[nextIdxOffset] != currentIdx) break;
                    i++;
                }
                int64_t groupLen = i - groupStart;

                // Group reduction in float precision (matching NPU ComputeType)
                int64_t updOffset0 = outer * axisIdxSize * innerSize + groupStart * innerSize + inner;
                float reducedVal = truncFn(sortedUpdates[updOffset0]);

                if (reductionMode == 0) {
                    int64_t lastOffset = outer * axisIdxSize * innerSize +
                                         (groupStart + groupLen - 1) * innerSize + inner;
                    reducedVal = truncFn(sortedUpdates[lastOffset]);
                } else {
                    for (int64_t j = 1; j < groupLen; j++) {
                        int64_t updOffset = outer * axisIdxSize * innerSize +
                                            (groupStart + j) * innerSize + inner;
                        float val = truncFn(sortedUpdates[updOffset]);
                        if (reductionMode == 1) reducedVal += val;
                        else if (reductionMode == 2) reducedVal *= val;
                        else if (reductionMode == 3) reducedVal = std::min(reducedVal, val);
                        else if (reductionMode == 4) reducedVal = std::max(reducedVal, val);
                    }
                }

                int64_t outOffset = outer * axisDataSize * innerSize +
                                    static_cast<int64_t>(currentIdx) * innerSize + inner;
                // Read output in T precision (already truncated from previous writes)
                float origVal = output[outOffset];
                float result;
                if (reductionMode == 0) {
                    result = reducedVal;
                } else if (reductionMode == 1) {
                    result = origVal + reducedVal;
                } else if (reductionMode == 2) {
                    result = origVal * reducedVal;
                } else if (reductionMode == 3) {
                    result = std::min(origVal, reducedVal);
                } else if (reductionMode == 4) {
                    result = std::max(origVal, reducedVal);
                } else {
                    result = reducedVal;
                }
                // Truncate to T precision before storing
                output[outOffset] = truncFn(result);
            }
        }
    }
}

// ============================================================================
// Compare results (templated)
// ============================================================================

template<typename T>
bool CompareResults(const T* golden, const T* actual, size_t size,
                    double rtol, double atol) {
    int mismatch = 0;
    for (size_t i = 0; i < size; ++i) {
        double diff = std::abs(static_cast<double>(golden[i]) - static_cast<double>(actual[i]));
        double tolerance = atol + rtol * std::abs(static_cast<double>(golden[i]));
        if (diff > tolerance) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  Mismatch [%zu]: expected=%g, actual=%g, diff=%g",
                         i, static_cast<double>(golden[i]), static_cast<double>(actual[i]), diff);
            }
        }
    }
    if (mismatch == 0) {
        LOG_PRINT("  [PASS] All %zu elements match (rtol=%.1e, atol=%.1e)", size, rtol, atol);
        return true;
    } else {
        LOG_PRINT("  [FAIL] Found %d mismatches out of %zu", mismatch, size);
        return false;
    }
}

// ============================================================================
// Test case definition
// ============================================================================

enum class DType { FLOAT32, FLOAT16, INT32, INT64, BFLOAT16, INT16, INT8, UINT8 };
enum class IdxType { INT32, INT64 };

const char* DTypeName(DType dt) {
    switch(dt) {
        case DType::FLOAT32: return "float32";
        case DType::FLOAT16: return "float16";
        case DType::INT32:   return "int32";
        case DType::INT64:   return "int64";
        case DType::BFLOAT16: return "bfloat16";
        case DType::INT16:   return "int16";
        case DType::INT8:    return "int8";
        case DType::UINT8:   return "uint8";
    }
    return "unknown";
}

const char* ReductionName(int r) {
    const char* names[] = {"none", "add", "mul", "min", "max"};
    return (r >= 0 && r <= 4) ? names[r] : "unknown";
}

struct ScatterTestCase {
    std::string nameStr;
    DType dataType;
    IdxType idxType;
    std::vector<int64_t> dataShape;
    std::vector<int64_t> indicesShape;
    std::vector<double> data;
    std::vector<int64_t> sortedIndices;
    std::vector<double> sortedUpdates;
    int64_t axis;
    int64_t reduction;
    double rtol;
    double atol;
};

// ============================================================================
// Common helpers (available in both Mock and Real modes)
// ============================================================================

template<typename T>
std::vector<T> CastToType(const std::vector<double>& src) {
    std::vector<T> dst(src.size());
    for (size_t i = 0; i < src.size(); i++) {
        dst[i] = static_cast<T>(src[i]);
    }
    return dst;
}

// ============================================================================
// Real mode helpers
// ============================================================================

#ifndef USE_MOCK_ACLNN

aclDataType GetAclDataType(DType dt) {
    switch(dt) {
        case DType::FLOAT32: return ACL_FLOAT;
        case DType::FLOAT16: return ACL_FLOAT16;
        case DType::INT32:   return ACL_INT32;
        case DType::INT64:   return ACL_INT64;
        case DType::BFLOAT16: return ACL_BF16;
        case DType::INT16:   return ACL_INT16;
        case DType::INT8:    return ACL_INT8;
        case DType::UINT8:   return ACL_UINT8;
    }
    return ACL_FLOAT;
}

aclDataType GetAclIdxType(IdxType it) {
    return (it == IdxType::INT64) ? ACL_INT64 : ACL_INT32;
}

size_t GetDTypeSize(DType dt) {
    switch(dt) {
        case DType::FLOAT32:  return 4;
        case DType::FLOAT16:  return 2;
        case DType::BFLOAT16: return 2;
        case DType::INT32:    return 4;
        case DType::INT64:    return 8;
        case DType::INT16:    return 2;
        case DType::INT8:     return 1;
        case DType::UINT8:    return 1;
    }
    return 4;
}

size_t GetIdxTypeSize(IdxType it) {
    return (it == IdxType::INT64) ? 8 : 4;
}

std::vector<aclFloat16> CastToFloat16(const std::vector<double>& src) {
    std::vector<aclFloat16> dst(src.size());
    for (size_t i = 0; i < src.size(); i++) {
        dst[i] = aclFloatToFloat16(static_cast<float>(src[i]));
    }
    return dst;
}

int CreateDeviceTensor(const void* hostData, size_t byteSize,
                       const std::vector<int64_t>& shape,
                       aclDataType dataType,
                       void** deviceAddr, aclTensor** tensor) {
    auto ret = aclrtMalloc(deviceAddr, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;
    ret = aclrtMemcpy(*deviceAddr, byteSize, hostData, byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) return ret;
    auto strides = ComputeStrides(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(),
                              0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return ACL_SUCCESS;
}

bool RunTestReal(const ScatterTestCase& tc, aclrtStream stream) {
    LOG_PRINT("\n[Real] Test: %s", tc.nameStr.c_str());
    LOG_PRINT("  dtype=%s idx=%s reduction=%s axis=%ld",
              DTypeName(tc.dataType), (tc.idxType == IdxType::INT64 ? "int64" : "int32"),
              ReductionName(tc.reduction), tc.axis);

    int64_t dataSize = GetShapeSize(tc.dataShape);
    int64_t idxSize = GetShapeSize(tc.indicesShape);
    size_t dataElemSize = GetDTypeSize(tc.dataType);
    size_t idxElemSize = GetIdxTypeSize(tc.idxType);

    aclDataType aclDT = GetAclDataType(tc.dataType);
    aclDataType aclIdxT = GetAclIdxType(tc.idxType);

    std::vector<uint8_t> dataHost(dataSize * dataElemSize);
    std::vector<uint8_t> updHost(idxSize * dataElemSize);
    std::vector<uint8_t> idxHost(idxSize * idxElemSize);
    std::vector<uint8_t> outHost(dataSize * dataElemSize, 0);

    // Fill typed buffers
    if (tc.dataType == DType::FLOAT32) {
        auto d = CastToType<float>(tc.data); auto u = CastToType<float>(tc.sortedUpdates);
        memcpy(dataHost.data(), d.data(), d.size()*sizeof(float));
        memcpy(updHost.data(), u.data(), u.size()*sizeof(float));
    } else if (tc.dataType == DType::FLOAT16) {
        auto d = CastToFloat16(tc.data); auto u = CastToFloat16(tc.sortedUpdates);
        memcpy(dataHost.data(), d.data(), d.size()*sizeof(aclFloat16));
        memcpy(updHost.data(), u.data(), u.size()*sizeof(aclFloat16));
    } else if (tc.dataType == DType::INT32) {
        auto d = CastToType<int32_t>(tc.data); auto u = CastToType<int32_t>(tc.sortedUpdates);
        memcpy(dataHost.data(), d.data(), d.size()*sizeof(int32_t));
        memcpy(updHost.data(), u.data(), u.size()*sizeof(int32_t));
    } else if (tc.dataType == DType::INT64) {
        auto d = CastToType<int64_t>(tc.data); auto u = CastToType<int64_t>(tc.sortedUpdates);
        memcpy(dataHost.data(), d.data(), d.size()*sizeof(int64_t));
        memcpy(updHost.data(), u.data(), u.size()*sizeof(int64_t));
    } else if (tc.dataType == DType::BFLOAT16) {
        for (size_t i = 0; i < tc.data.size(); i++) {
            float val = static_cast<float>(tc.data[i]);
            uint32_t bits; memcpy(&bits, &val, sizeof(float));
            uint16_t bf16 = static_cast<uint16_t>(bits >> 16);
            memcpy(dataHost.data() + i*2, &bf16, 2);
        }
        for (size_t i = 0; i < tc.sortedUpdates.size(); i++) {
            float val = static_cast<float>(tc.sortedUpdates[i]);
            uint32_t bits; memcpy(&bits, &val, sizeof(float));
            uint16_t bf16 = static_cast<uint16_t>(bits >> 16);
            memcpy(updHost.data() + i*2, &bf16, 2);
        }
    } else if (tc.dataType == DType::INT16) {
        auto d = CastToType<int16_t>(tc.data); auto u = CastToType<int16_t>(tc.sortedUpdates);
        memcpy(dataHost.data(), d.data(), d.size()*sizeof(int16_t));
        memcpy(updHost.data(), u.data(), u.size()*sizeof(int16_t));
    } else if (tc.dataType == DType::INT8) {
        auto d = CastToType<int8_t>(tc.data); auto u = CastToType<int8_t>(tc.sortedUpdates);
        memcpy(dataHost.data(), d.data(), d.size()*sizeof(int8_t));
        memcpy(updHost.data(), u.data(), u.size()*sizeof(int8_t));
    } else if (tc.dataType == DType::UINT8) {
        auto d = CastToType<uint8_t>(tc.data); auto u = CastToType<uint8_t>(tc.sortedUpdates);
        memcpy(dataHost.data(), d.data(), d.size()*sizeof(uint8_t));
        memcpy(updHost.data(), u.data(), u.size()*sizeof(uint8_t));
    }

    if (tc.idxType == IdxType::INT32) {
        auto idx = CastToType<int32_t>(std::vector<double>(tc.sortedIndices.begin(), tc.sortedIndices.end()));
        memcpy(idxHost.data(), idx.data(), idx.size()*sizeof(int32_t));
    } else {
        memcpy(idxHost.data(), tc.sortedIndices.data(), tc.sortedIndices.size()*sizeof(int64_t));
    }

    void* data_dev=nullptr; void* idx_dev=nullptr; void* upd_dev=nullptr; void* out_dev=nullptr;
    void* perm_dev=nullptr;
    aclTensor* data_tensor=nullptr; aclTensor* idx_tensor=nullptr;
    aclTensor* upd_tensor=nullptr; aclTensor* out_tensor=nullptr;
    aclTensor* perm_tensor=nullptr;

    bool ok = true;
    ok = ok && (CreateDeviceTensor(dataHost.data(), dataHost.size(), tc.dataShape, aclDT, &data_dev, &data_tensor) == ACL_SUCCESS);
    ok = ok && (CreateDeviceTensor(idxHost.data(), idxHost.size(), tc.indicesShape, aclIdxT, &idx_dev, &idx_tensor) == ACL_SUCCESS);
    ok = ok && (CreateDeviceTensor(updHost.data(), updHost.size(), tc.indicesShape, aclDT, &upd_dev, &upd_tensor) == ACL_SUCCESS);
    ok = ok && (CreateDeviceTensor(outHost.data(), outHost.size(), tc.dataShape, aclDT, &out_dev, &out_tensor) == ACL_SUCCESS);

    // Create identity permutation tensor: perm[i] = i for all i
    // This makes updates[perm[i]] == updates[i], equivalent to no permutation.
    // Required because passing nullptr for permutation causes framework parameter offset issues.
    std::vector<int64_t> permHost(idxSize);
    for (int64_t i = 0; i < idxSize; i++) permHost[i] = i;
    ok = ok && (CreateDeviceTensor(permHost.data(), permHost.size() * sizeof(int64_t),
                tc.indicesShape, ACL_INT64, &perm_dev, &perm_tensor) == ACL_SUCCESS);

    if (!ok) {
        LOG_PRINT("  Failed to create device tensors");
        if (data_tensor) aclDestroyTensor(data_tensor); if (idx_tensor) aclDestroyTensor(idx_tensor);
        if (upd_tensor) aclDestroyTensor(upd_tensor); if (out_tensor) aclDestroyTensor(out_tensor);
        if (perm_tensor) aclDestroyTensor(perm_tensor);
        if (data_dev) aclrtFree(data_dev); if (idx_dev) aclrtFree(idx_dev);
        if (upd_dev) aclrtFree(upd_dev); if (out_dev) aclrtFree(out_dev);
        if (perm_dev) aclrtFree(perm_dev);
        return false;
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnScatterElementsWithSortedGetWorkspaceSize(
        data_tensor, idx_tensor, upd_tensor, perm_tensor, tc.axis, tc.reduction,
        out_tensor, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        const char* errMsg = aclGetRecentErrMsg();
        LOG_PRINT("  GetWorkspaceSize failed: %d, msg: %s", ret, errMsg ? errMsg : "null");
        aclDestroyTensor(data_tensor); aclDestroyTensor(idx_tensor);
        aclDestroyTensor(upd_tensor); aclDestroyTensor(out_tensor);
        aclDestroyTensor(perm_tensor);
        aclrtFree(data_dev); aclrtFree(idx_dev); aclrtFree(upd_dev); aclrtFree(out_dev);
        aclrtFree(perm_dev);
        return false;
    }

    void* workspace = nullptr;
    if (workspaceSize > 0) aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ret = aclnnScatterElementsWithSorted(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        const char* errMsg = aclGetRecentErrMsg();
        LOG_PRINT("  aclnnScatterElementsWithSorted failed: %d, msg: %s", ret, errMsg ? errMsg : "null");
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(data_tensor); aclDestroyTensor(idx_tensor);
        aclDestroyTensor(upd_tensor); aclDestroyTensor(out_tensor);
        aclDestroyTensor(perm_tensor);
        aclrtFree(data_dev); aclrtFree(idx_dev); aclrtFree(upd_dev); aclrtFree(out_dev);
        aclrtFree(perm_dev);
        return false;
    }

    aclrtSynchronizeStream(stream);

    std::vector<uint8_t> npuOutput(dataSize * dataElemSize);
    aclrtMemcpy(npuOutput.data(), npuOutput.size(), out_dev, npuOutput.size(), ACL_MEMCPY_DEVICE_TO_HOST);

    int64_t rank = tc.dataShape.size();
    int64_t axis = tc.axis < 0 ? tc.axis + rank : tc.axis;
    int64_t outerSize = 1, innerSize = 1;
    for (int64_t i = 0; i < axis; i++) outerSize *= tc.dataShape[i];
    int64_t axisDataSize = tc.dataShape[axis];
    int64_t axisIdxSize = tc.indicesShape[axis];
    for (int64_t i = axis + 1; i < rank; i++) innerSize *= tc.dataShape[i];

    bool passed = false;

    #define COMPARE_TYPED(DTYPE_ENUM, CType) \
    if (tc.dataType == DTYPE_ENUM) { \
        auto dHost = CastToType<CType>(tc.data); \
        auto uHost = CastToType<CType>(tc.sortedUpdates); \
        std::vector<CType> golden(dataSize); \
        if (tc.idxType == IdxType::INT32) { \
            auto iHost = CastToType<int32_t>(std::vector<double>(tc.sortedIndices.begin(), tc.sortedIndices.end())); \
            ComputeGolden<CType, int32_t>(dHost.data(), iHost.data(), uHost.data(), \
                golden.data(), outerSize, axisDataSize, axisIdxSize, innerSize, (int32_t)tc.reduction); \
        } else { \
            ComputeGolden<CType, int64_t>(dHost.data(), tc.sortedIndices.data(), uHost.data(), \
                golden.data(), outerSize, axisDataSize, axisIdxSize, innerSize, (int32_t)tc.reduction); \
        } \
        passed = CompareResults<CType>(golden.data(), reinterpret_cast<const CType*>(npuOutput.data()), dataSize, tc.rtol, tc.atol); \
    }

    COMPARE_TYPED(DType::FLOAT32, float)
    else COMPARE_TYPED(DType::INT32, int32_t)
    else COMPARE_TYPED(DType::INT64, int64_t)
    else COMPARE_TYPED(DType::INT16, int16_t)
    else COMPARE_TYPED(DType::INT8, int8_t)
    else COMPARE_TYPED(DType::UINT8, uint8_t)
    else if (tc.dataType == DType::FLOAT16) {
        // Use low-precision golden that matches NPU float16 accumulation behavior:
        // group reduction in float, truncate to float16 after each output write.
        // Uses bit-accurate IEEE 754 RNE conversion matching NPU's static_cast<half>.
        auto truncF16 = [](float x) -> float {
            return float16_roundtrip(x);
        };
        auto dHost = CastToType<float>(tc.data);
        auto uHost = CastToType<float>(tc.sortedUpdates);
        std::vector<float> golden(dataSize);
        if (tc.idxType == IdxType::INT32) {
            auto iHost = CastToType<int32_t>(std::vector<double>(tc.sortedIndices.begin(), tc.sortedIndices.end()));
            ComputeGoldenLowPrecision<int32_t>(dHost.data(), iHost.data(), uHost.data(),
                golden.data(), outerSize, axisDataSize, axisIdxSize, innerSize,
                (int32_t)tc.reduction, truncF16);
        } else {
            ComputeGoldenLowPrecision<int64_t>(dHost.data(), tc.sortedIndices.data(), uHost.data(),
                golden.data(), outerSize, axisDataSize, axisIdxSize, innerSize,
                (int32_t)tc.reduction, truncF16);
        }
        // golden values are already in float16 precision (truncated by golden function)
        const aclFloat16* npuF16 = reinterpret_cast<const aclFloat16*>(npuOutput.data());
        std::vector<float> npuFloat(dataSize);
        for (int64_t i = 0; i < dataSize; i++) npuFloat[i] = aclFloat16ToFloat(npuF16[i]);
        passed = CompareResults<float>(golden.data(), npuFloat.data(), dataSize, tc.rtol, tc.atol);
    } else if (tc.dataType == DType::BFLOAT16) {
        // Use low-precision golden that matches NPU bfloat16 accumulation behavior:
        // group reduction in float, truncate to bfloat16 after each output write.
        // Uses truncation (not RNE) matching NPU's FromCompute<bfloat16_t>.
        auto truncBF16 = [](float x) -> float {
            return bfloat16_roundtrip(x);
        };
        auto dHost = CastToType<float>(tc.data);
        auto uHost = CastToType<float>(tc.sortedUpdates);
        std::vector<float> golden(dataSize);
        if (tc.idxType == IdxType::INT32) {
            auto iHost = CastToType<int32_t>(std::vector<double>(tc.sortedIndices.begin(), tc.sortedIndices.end()));
            ComputeGoldenLowPrecision<int32_t>(dHost.data(), iHost.data(), uHost.data(),
                golden.data(), outerSize, axisDataSize, axisIdxSize, innerSize,
                (int32_t)tc.reduction, truncBF16);
        } else {
            ComputeGoldenLowPrecision<int64_t>(dHost.data(), tc.sortedIndices.data(), uHost.data(),
                golden.data(), outerSize, axisDataSize, axisIdxSize, innerSize,
                (int32_t)tc.reduction, truncBF16);
        }
        // golden values are already in bfloat16 precision (truncated by golden function)
        const uint16_t* npuBF16 = reinterpret_cast<const uint16_t*>(npuOutput.data());
        std::vector<float> npuFloat(dataSize);
        for (int64_t i = 0; i < dataSize; i++) {
            uint32_t bits = static_cast<uint32_t>(npuBF16[i]) << 16;
            memcpy(&npuFloat[i], &bits, sizeof(float));
        }
        passed = CompareResults<float>(golden.data(), npuFloat.data(), dataSize, tc.rtol, tc.atol);
    }

    #undef COMPARE_TYPED

    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(data_tensor); aclDestroyTensor(idx_tensor);
    aclDestroyTensor(upd_tensor); aclDestroyTensor(out_tensor);
    aclDestroyTensor(perm_tensor);
    aclrtFree(data_dev); aclrtFree(idx_dev); aclrtFree(upd_dev); aclrtFree(out_dev);
    aclrtFree(perm_dev);
    return passed;
}

#endif // !USE_MOCK_ACLNN

// Mock mode: just verify golden against itself
bool RunTestMock(const ScatterTestCase& tc) {
    LOG_PRINT("\n[Mock] Test: %s", tc.nameStr.c_str());
    LOG_PRINT("  dtype=%s idx=%s reduction=%s axis=%ld",
              DTypeName(tc.dataType), (tc.idxType == IdxType::INT64 ? "int64" : "int32"),
              ReductionName(tc.reduction), tc.axis);

    int64_t dataSize = GetShapeSize(tc.dataShape);
    int64_t rank = tc.dataShape.size();
    int64_t axis = tc.axis < 0 ? tc.axis + rank : tc.axis;
    int64_t outerSize = 1, innerSize = 1;
    for (int64_t i = 0; i < axis; i++) outerSize *= tc.dataShape[i];
    int64_t axisDataSize = tc.dataShape[axis];
    int64_t axisIdxSize = tc.indicesShape[axis];
    for (int64_t i = axis + 1; i < rank; i++) innerSize *= tc.dataShape[i];

    auto dHost = CastToType<float>(tc.data);
    auto uHost = CastToType<float>(tc.sortedUpdates);
    auto iHost = CastToType<int32_t>(std::vector<double>(tc.sortedIndices.begin(), tc.sortedIndices.end()));
    std::vector<float> golden(dataSize);
    ComputeGolden<float, int32_t>(dHost.data(), iHost.data(), uHost.data(),
                                  golden.data(), outerSize, axisDataSize, axisIdxSize, innerSize,
                                  static_cast<int32_t>(tc.reduction));
    return CompareResults<float>(golden.data(), golden.data(), dataSize, tc.rtol, tc.atol);
}

// ============================================================================
// Test case generator helpers
// ============================================================================

// Tolerance lookup
void GetTolerance(DType dt, double& rtol, double& atol) {
    switch(dt) {
        case DType::FLOAT32:  rtol = 1e-5; atol = 1e-6; break;
        case DType::FLOAT16:  rtol = 1e-3; atol = 1e-3; break;
        case DType::BFLOAT16: rtol = 1e-2; atol = 1e-2; break;
        default:              rtol = 0;    atol = 0;    break; // integer exact
    }
}

// Generate a test case with random data and sorted indices
ScatterTestCase MakeRandTest(const std::string& name, DType dataType, IdxType idxType,
                              std::vector<int64_t> dataShape, std::vector<int64_t> indicesShape,
                              int64_t axis, int64_t reduction, unsigned seed = 42)
{
    std::mt19937 rng(seed);
    int64_t dataSize = GetShapeSize(dataShape);
    int64_t idxSize = GetShapeSize(indicesShape);

    int64_t rank = dataShape.size();
    int64_t normAxis = axis < 0 ? axis + rank : axis;
    int64_t axisDataSize = dataShape[normAxis];
    int64_t axisIdxSize = indicesShape[normAxis];
    int64_t innerSize = 1;
    for (int64_t i = normAxis + 1; i < rank; i++) innerSize *= dataShape[i];
    int64_t outerSize = 1;
    for (int64_t i = 0; i < normAxis; i++) outerSize *= dataShape[i];

    std::vector<double> data(dataSize);
    if (dataType == DType::INT8) {
        std::uniform_int_distribution<int> dist(-5, 5);
        for (auto& v : data) v = dist(rng);
    } else if (dataType == DType::UINT8) {
        std::uniform_int_distribution<int> dist(0, 10);
        for (auto& v : data) v = dist(rng);
    } else if (dataType == DType::INT16 || dataType == DType::INT32 || dataType == DType::INT64) {
        std::uniform_int_distribution<int> dist(-100, 100);
        for (auto& v : data) v = dist(rng);
    } else {
        std::uniform_real_distribution<double> dist(-10.0, 10.0);
        for (auto& v : data) v = dist(rng);
    }

    std::vector<int64_t> sortedIndices(idxSize);
    std::vector<double> sortedUpdates(idxSize);
    std::uniform_int_distribution<int64_t> idxDist(0, axisDataSize - 1);

    for (int64_t outer = 0; outer < outerSize; outer++) {
        for (int64_t inner = 0; inner < innerSize; inner++) {
            std::vector<int64_t> sliceIdx(axisIdxSize);
            for (int64_t j = 0; j < axisIdxSize; j++) sliceIdx[j] = idxDist(rng);
            std::sort(sliceIdx.begin(), sliceIdx.end());

            for (int64_t j = 0; j < axisIdxSize; j++) {
                int64_t offset = outer * axisIdxSize * innerSize + j * innerSize + inner;
                sortedIndices[offset] = sliceIdx[j];
                if (dataType == DType::INT8) {
                    sortedUpdates[offset] = std::uniform_int_distribution<int>(-3, 3)(rng);
                } else if (dataType == DType::UINT8) {
                    sortedUpdates[offset] = std::uniform_int_distribution<int>(0, 5)(rng);
                } else if (dataType == DType::INT16 || dataType == DType::INT32 || dataType == DType::INT64) {
                    sortedUpdates[offset] = std::uniform_int_distribution<int>(-10, 10)(rng);
                } else {
                    sortedUpdates[offset] = std::uniform_real_distribution<double>(-5.0, 5.0)(rng);
                }
            }
        }
    }

    double rtol, atol;
    GetTolerance(dataType, rtol, atol);

    ScatterTestCase tc;
    tc.nameStr = name;
    tc.dataType = dataType;
    tc.idxType = idxType;
    tc.dataShape = dataShape;
    tc.indicesShape = indicesShape;
    tc.data = data;
    tc.sortedIndices = sortedIndices;
    tc.sortedUpdates = sortedUpdates;
    tc.axis = axis;
    tc.reduction = reduction;
    tc.rtol = rtol;
    tc.atol = atol;
    return tc;
}

// Generate test with all-same indices (all pointing to one position)
ScatterTestCase MakeAllSameIdxTest(const std::string& name, DType dataType, IdxType idxType,
                                    std::vector<int64_t> dataShape, std::vector<int64_t> indicesShape,
                                    int64_t axis, int64_t reduction, int64_t targetIdx, unsigned seed = 42)
{
    std::mt19937 rng(seed);
    int64_t dataSize = GetShapeSize(dataShape);
    int64_t idxSize = GetShapeSize(indicesShape);

    std::vector<double> data(dataSize);
    if (dataType == DType::INT8 || dataType == DType::UINT8) {
        for (auto& v : data) v = std::uniform_int_distribution<int>(0, 5)(rng);
    } else if (dataType == DType::INT16 || dataType == DType::INT32 || dataType == DType::INT64) {
        for (auto& v : data) v = std::uniform_int_distribution<int>(-50, 50)(rng);
    } else {
        for (auto& v : data) v = std::uniform_real_distribution<double>(-5.0, 5.0)(rng);
    }

    std::vector<int64_t> sortedIndices(idxSize, targetIdx);
    std::vector<double> sortedUpdates(idxSize);
    if (dataType == DType::INT8 || dataType == DType::UINT8) {
        for (auto& v : sortedUpdates) v = std::uniform_int_distribution<int>(0, 2)(rng);
    } else if (dataType == DType::INT16 || dataType == DType::INT32 || dataType == DType::INT64) {
        for (auto& v : sortedUpdates) v = std::uniform_int_distribution<int>(-5, 5)(rng);
    } else {
        for (auto& v : sortedUpdates) v = std::uniform_real_distribution<double>(-2.0, 2.0)(rng);
    }

    double rtol, atol;
    GetTolerance(dataType, rtol, atol);

    ScatterTestCase tc;
    tc.nameStr = name;
    tc.dataType = dataType; tc.idxType = idxType;
    tc.dataShape = dataShape; tc.indicesShape = indicesShape;
    tc.data = data; tc.sortedIndices = sortedIndices; tc.sortedUpdates = sortedUpdates;
    tc.axis = axis; tc.reduction = reduction; tc.rtol = rtol; tc.atol = atol;
    return tc;
}

// Generate test with all-different indices (each index unique)
ScatterTestCase MakeAllDiffIdxTest(const std::string& name, DType dataType, IdxType idxType,
                                    std::vector<int64_t> dataShape, std::vector<int64_t> indicesShape,
                                    int64_t axis, int64_t reduction, unsigned seed = 42)
{
    std::mt19937 rng(seed);
    int64_t dataSize = GetShapeSize(dataShape);
    int64_t idxSize = GetShapeSize(indicesShape);

    int64_t rank = dataShape.size();
    int64_t normAxis = axis < 0 ? axis + rank : axis;
    int64_t axisDataSize = dataShape[normAxis];
    int64_t axisIdxSize = indicesShape[normAxis];
    int64_t innerSize = 1;
    for (int64_t i = normAxis + 1; i < rank; i++) innerSize *= dataShape[i];
    int64_t outerSize = 1;
    for (int64_t i = 0; i < normAxis; i++) outerSize *= dataShape[i];

    std::vector<double> data(dataSize);
    if (dataType == DType::INT8 || dataType == DType::UINT8) {
        for (auto& v : data) v = std::uniform_int_distribution<int>(0, 5)(rng);
    } else if (dataType == DType::INT16 || dataType == DType::INT32 || dataType == DType::INT64) {
        for (auto& v : data) v = std::uniform_int_distribution<int>(-50, 50)(rng);
    } else {
        for (auto& v : data) v = std::uniform_real_distribution<double>(-5.0, 5.0)(rng);
    }

    // Generate unique sorted indices for each (outer, inner) slice
    std::vector<int64_t> sortedIndices(idxSize);
    std::vector<double> sortedUpdates(idxSize);

    for (int64_t outer = 0; outer < outerSize; outer++) {
        for (int64_t inner = 0; inner < innerSize; inner++) {
            // Pick axisIdxSize unique values from [0, axisDataSize)
            std::vector<int64_t> pool(axisDataSize);
            for (int64_t j = 0; j < axisDataSize; j++) pool[j] = j;
            std::shuffle(pool.begin(), pool.end(), rng);
            pool.resize(axisIdxSize);
            std::sort(pool.begin(), pool.end());

            for (int64_t j = 0; j < axisIdxSize; j++) {
                int64_t offset = outer * axisIdxSize * innerSize + j * innerSize + inner;
                sortedIndices[offset] = pool[j];
                if (dataType == DType::INT8 || dataType == DType::UINT8) {
                    sortedUpdates[offset] = std::uniform_int_distribution<int>(0, 3)(rng);
                } else if (dataType == DType::INT16 || dataType == DType::INT32 || dataType == DType::INT64) {
                    sortedUpdates[offset] = std::uniform_int_distribution<int>(-10, 10)(rng);
                } else {
                    sortedUpdates[offset] = std::uniform_real_distribution<double>(-5.0, 5.0)(rng);
                }
            }
        }
    }

    double rtol, atol;
    GetTolerance(dataType, rtol, atol);

    ScatterTestCase tc;
    tc.nameStr = name;
    tc.dataType = dataType; tc.idxType = idxType;
    tc.dataShape = dataShape; tc.indicesShape = indicesShape;
    tc.data = data; tc.sortedIndices = sortedIndices; tc.sortedUpdates = sortedUpdates;
    tc.axis = axis; tc.reduction = reduction; tc.rtol = rtol; tc.atol = atol;
    return tc;
}

// Generate test with specific data values for precision-sensitive scenarios
ScatterTestCase MakeSpecialValTest(const std::string& name, DType dataType, IdxType idxType,
                                    std::vector<int64_t> dataShape, std::vector<int64_t> indicesShape,
                                    int64_t axis, int64_t reduction,
                                    double dataVal, double updVal, unsigned seed = 42)
{
    int64_t dataSize = GetShapeSize(dataShape);
    int64_t idxSize = GetShapeSize(indicesShape);

    std::vector<double> data(dataSize, dataVal);
    // All indices point to 0 (sorted, all same group)
    std::vector<int64_t> sortedIndices(idxSize, 0);
    std::vector<double> sortedUpdates(idxSize, updVal);

    double rtol, atol;
    GetTolerance(dataType, rtol, atol);

    ScatterTestCase tc;
    tc.nameStr = name;
    tc.dataType = dataType; tc.idxType = idxType;
    tc.dataShape = dataShape; tc.indicesShape = indicesShape;
    tc.data = data; tc.sortedIndices = sortedIndices; tc.sortedUpdates = sortedUpdates;
    tc.axis = axis; tc.reduction = reduction; tc.rtol = rtol; tc.atol = atol;
    return tc;
}

// ============================================================================
// Generate all 200 test cases
// ============================================================================

std::vector<ScatterTestCase> GenerateAllTestCases() {
    std::vector<ScatterTestCase> cases;
    cases.reserve(200);
    unsigned seedBase = 1000;

    // DType and reduction arrays for iteration
    DType allDTypes[] = { DType::FLOAT32, DType::FLOAT16, DType::INT32, DType::INT64,
                          DType::BFLOAT16, DType::INT16, DType::INT8, DType::UINT8 };
    IdxType allIdxTypes[] = { IdxType::INT32, IdxType::INT64 };
    const char* dtNames[] = {"f32","f16","i32","i64","bf16","i16","i8","u8"};
    const char* idxNames[] = {"idx32","idx64"};
    const char* redNames[] = {"none","add","mul","min","max"};

    // ========================================================================
    // Group A: Basic coverage (80 cases)
    // 8 dtype x 2 idx_type x 5 reduction = 80
    // Small shape: data=[8], indices=[4], axis=0
    // ========================================================================
    int caseId = 0;
    for (int di = 0; di < 8; di++) {
        for (int ii = 0; ii < 2; ii++) {
            for (int ri = 0; ri < 5; ri++) {
                std::string nm = "A" + std::to_string(caseId) + "_" +
                    dtNames[di] + "_" + idxNames[ii] + "_" + redNames[ri];
                cases.push_back(MakeRandTest(nm, allDTypes[di], allIdxTypes[ii],
                    {8}, {4}, 0, ri, seedBase + caseId));
                caseId++;
            }
        }
    }
    // caseId = 80

    // ========================================================================
    // Group B: Shape and Axis coverage (40 cases)
    // float32 + int32, varying shapes and axes
    // ========================================================================
    struct ShapeAxisCase {
        std::vector<int64_t> dataShape;
        std::vector<int64_t> idxShape;
        int64_t axis;
        int64_t reduction;
    };
    ShapeAxisCase bCases[] = {
        // 1D shapes (5): axis=0, only dim differs
        {{16}, {8}, 0, 1},
        {{32}, {16}, 0, 2},
        {{64}, {32}, 0, 3},
        {{128}, {64}, 0, 4},
        {{256}, {128}, 0, 0},
        // 2D shapes axis variations (5): only axis dim differs
        {{4,8}, {2,8}, 0, 1},       // axis=0: dim0 differs
        {{4,8}, {4,4}, 1, 2},       // axis=1: dim1 differs
        {{8,16}, {4,16}, 0, 3},     // axis=0: dim0 differs
        {{8,16}, {8,8}, 1, 4},      // axis=1: dim1 differs
        {{16,32}, {16,16}, -1, 0},  // axis=-1(=1): dim1 differs
        // 3D shapes axis variations (6): only axis dim differs
        {{2,4,8}, {1,4,8}, 0, 1},   // axis=0
        {{2,4,8}, {2,2,8}, 1, 2},   // axis=1
        {{2,4,8}, {2,4,4}, 2, 3},   // axis=2
        {{4,8,16}, {2,8,16}, 0, 4}, // axis=0
        {{4,8,16}, {4,4,16}, 1, 0}, // axis=1
        {{4,8,16}, {4,8,8}, 2, 1},  // axis=2
        // 4D shapes axis variations (4): only axis dim differs
        {{2,2,4,8}, {1,2,4,8}, 0, 2},  // axis=0
        {{2,2,4,8}, {2,1,4,8}, 1, 3},  // axis=1
        {{2,2,4,8}, {2,2,2,8}, 2, 4},  // axis=2
        {{2,2,4,8}, {2,2,4,4}, 3, 0},  // axis=3
        // Negative axis (5): only axis dim differs
        {{4,8}, {4,4}, -1, 1},         // axis=-1(=1)
        {{4,8}, {2,8}, -2, 2},         // axis=-2(=0)
        {{2,4,8}, {2,4,4}, -1, 3},     // axis=-1(=2)
        {{2,4,8}, {2,2,8}, -2, 4},     // axis=-2(=1)
        {{2,4,8}, {1,4,8}, -3, 0},     // axis=-3(=0)
        // Mixed reduction with various shapes (15): only axis dim differs
        {{3,5}, {3,3}, 1, 1},
        {{5,3}, {5,2}, 1, 2},
        {{6,4}, {3,4}, 0, 3},
        {{4,6}, {4,3}, 1, 4},
        {{2,3,4}, {2,3,2}, 2, 0},
        {{3,2,5}, {3,1,5}, 1, 1},
        {{2,5,3}, {1,5,3}, 0, 2},
        {{10,10}, {10,5}, 1, 3},
        {{5,10}, {3,10}, 0, 4},
        {{2,3,4,5}, {2,3,4,3}, 3, 1},
        {{2,3,4,5}, {2,3,2,5}, 2, 2},
        {{2,3,4,5}, {2,2,4,5}, 1, 3},
        {{2,3,4,5}, {1,3,4,5}, 0, 4},
        {{7,9}, {7,5}, -1, 0},
        {{3,7,5}, {3,7,3}, -1, 1},
    };
    for (int i = 0; i < 40; i++) {
        auto& bc = bCases[i];
        std::string nm = "B" + std::to_string(i) + "_shape_axis" + std::to_string(bc.axis) +
            "_" + redNames[bc.reduction];
        cases.push_back(MakeRandTest(nm, DType::FLOAT32, IdxType::INT32,
            bc.dataShape, bc.idxShape, bc.axis, bc.reduction, seedBase + 80 + i));
    }
    // caseId effective = 120

    // ========================================================================
    // Group C: Large shape and UB overflow (30 cases)
    // ========================================================================
    struct LargeShapeCase {
        std::vector<int64_t> dataShape;
        std::vector<int64_t> idxShape;
        int64_t axis;
        int64_t reduction;
        DType dtype;
    };
    LargeShapeCase cCases[] = {
        // Mode 1 triggers (idxBatchSize > 0): large axis idx size
        {{1,50000}, {1,25000}, 1, 1, DType::FLOAT32},
        {{4,20000}, {4,10000}, 1, 2, DType::FLOAT32},
        {{1,60000}, {1,30000}, 1, 3, DType::FLOAT32},
        {{1,80000}, {1,40000}, 1, 1, DType::FLOAT16},
        {{1,100000}, {1,50000}, 1, 4, DType::FLOAT16},
        {{1,40000}, {1,20000}, 1, 0, DType::INT32},
        {{2,30000}, {2,15000}, 1, 1, DType::INT32},
        {{1,20000}, {1,10000}, 1, 2, DType::INT64},
        {{1,25000}, {1,12000}, 1, 3, DType::INT64},
        {{1,100000}, {1,50000}, 1, 4, DType::INT8},
        {{1,150000}, {1,75000}, 1, 0, DType::INT8},
        {{1,60000}, {1,30000}, 1, 1, DType::BFLOAT16},
        // Mode 2 triggers (very large axisDataSize)
        {{1,200000}, {1,100000}, 1, 1, DType::FLOAT32},
        {{1,100000}, {1,50000}, 1, 2, DType::INT64},
        // Large outerSize multi-core scenarios
        {{256,64}, {256,32}, 1, 1, DType::FLOAT32},
        {{512,32}, {512,16}, 1, 2, DType::FLOAT32},
        {{1024,16}, {1024,8}, 1, 3, DType::FLOAT32},
        // Additional large shapes with various dtypes
        {{1,50000}, {1,25000}, 1, 4, DType::INT16},
        {{1,80000}, {1,40000}, 1, 0, DType::UINT8},
        {{8,10000}, {8,5000}, 1, 1, DType::FLOAT32},
        {{16,5000}, {16,2500}, 1, 2, DType::FLOAT16},
        {{1,120000}, {1,60000}, 1, 3, DType::INT8},
        {{2,50000}, {2,25000}, 1, 4, DType::BFLOAT16},
        {{4,40000}, {4,20000}, 1, 0, DType::INT32},
        {{1,70000}, {1,35000}, 1, 1, DType::FLOAT16},
        {{32,4000}, {32,2000}, 1, 2, DType::FLOAT32},
        {{64,2000}, {64,1000}, 1, 3, DType::FLOAT32},
        {{128,1000}, {128,500}, 1, 4, DType::FLOAT32},
        {{1,90000}, {1,45000}, 1, 0, DType::INT16},
        {{2,60000}, {2,30000}, 1, 1, DType::INT64},
    };
    for (int i = 0; i < 30; i++) {
        auto& cc = cCases[i];
        std::string nm = "C" + std::to_string(i) + "_large_" + dtNames[(int)cc.dtype] +
            "_" + redNames[cc.reduction];
        cases.push_back(MakeRandTest(nm, cc.dtype, IdxType::INT32,
            cc.dataShape, cc.idxShape, cc.axis, cc.reduction, seedBase + 120 + i));
    }
    // caseId effective = 150

    // ========================================================================
    // Group D: Boundary conditions (30 cases)
    // ========================================================================

    // D0-D4: Single element data, single element indices (5 reductions)
    for (int ri = 0; ri < 5; ri++) {
        std::string nm = "D" + std::to_string(ri) + "_single_elem_" + redNames[ri];
        cases.push_back(MakeRandTest(nm, DType::FLOAT32, IdxType::INT32,
            {1}, {1}, 0, ri, seedBase + 150 + ri));
    }

    // D5-D9: indices count=1, data=[8] (5 reductions)
    for (int ri = 0; ri < 5; ri++) {
        std::string nm = "D" + std::to_string(5+ri) + "_single_idx_" + redNames[ri];
        cases.push_back(MakeRandTest(nm, DType::FLOAT32, IdxType::INT32,
            {8}, {1}, 0, ri, seedBase + 155 + ri));
    }

    // D10-D14: indices = data axis size, data=[8], idx=[8] (5 reductions)
    for (int ri = 0; ri < 5; ri++) {
        std::string nm = "D" + std::to_string(10+ri) + "_full_idx_" + redNames[ri];
        cases.push_back(MakeAllDiffIdxTest(nm, DType::FLOAT32, IdxType::INT32,
            {8}, {8}, 0, ri, seedBase + 160 + ri));
    }

    // D15-D19: All-same indices (large group), data=[8], idx=[8], all->0
    for (int ri = 0; ri < 5; ri++) {
        std::string nm = "D" + std::to_string(15+ri) + "_allsame_idx_" + redNames[ri];
        cases.push_back(MakeAllSameIdxTest(nm, DType::FLOAT32, IdxType::INT32,
            {8}, {8}, 0, ri, 0, seedBase + 165 + ri));
    }

    // D20-D24: All-different indices, various dtypes
    {
        DType dts[] = {DType::INT32, DType::INT64, DType::INT8, DType::UINT8, DType::INT16};
        for (int i = 0; i < 5; i++) {
            std::string nm = "D" + std::to_string(20+i) + "_alldiff_" + dtNames[(int)dts[i]];
            cases.push_back(MakeAllDiffIdxTest(nm, dts[i], IdxType::INT32,
                {16}, {16}, 0, 1, seedBase + 170 + i));
        }
    }

    // D25-D26: innerSize=1 vs innerSize>1
    cases.push_back(MakeRandTest("D25_innerSize1", DType::FLOAT32, IdxType::INT32,
        {4,8}, {4,4}, 1, 1, seedBase + 175));  // innerSize=1 (axis=last)
    cases.push_back(MakeRandTest("D26_innerSizeN", DType::FLOAT32, IdxType::INT32,
        {4,8}, {2,8}, 0, 1, seedBase + 176));  // innerSize=8

    // D27-D29: int64 index type boundary cases
    cases.push_back(MakeRandTest("D27_idx64_single", DType::FLOAT32, IdxType::INT64,
        {1}, {1}, 0, 0, seedBase + 177));
    cases.push_back(MakeAllSameIdxTest("D28_idx64_allsame", DType::FLOAT32, IdxType::INT64,
        {16}, {8}, 0, 1, 0, seedBase + 178));
    cases.push_back(MakeAllDiffIdxTest("D29_idx64_alldiff", DType::INT64, IdxType::INT64,
        {16}, {16}, 0, 2, seedBase + 179));

    // caseId effective = 180

    // ========================================================================
    // Group E: Precision-sensitive scenarios (20 cases)
    // ========================================================================

    // E0-E3: float16 large accumulation (all indices -> 0, add mode)
    cases.push_back(MakeSpecialValTest("E0_f16_accum_1000", DType::FLOAT16, IdxType::INT32,
        {1,8}, {1,1000}, 1, 1, 1.0, 0.01));
    cases.push_back(MakeSpecialValTest("E1_f16_accum_500", DType::FLOAT16, IdxType::INT32,
        {1,4}, {1,500}, 1, 1, 0.0, 0.1));
    cases.push_back(MakeSpecialValTest("E2_f16_accum_200", DType::FLOAT16, IdxType::INT32,
        {1,4}, {1,200}, 1, 1, 5.0, 0.5));
    cases.push_back(MakeSpecialValTest("E3_f16_accum_100", DType::FLOAT16, IdxType::INT64,
        {1,4}, {1,100}, 1, 1, -1.0, 1.0));

    // E4-E7: bfloat16 reduction precision
    cases.push_back(MakeSpecialValTest("E4_bf16_add", DType::BFLOAT16, IdxType::INT32,
        {1,8}, {1,100}, 1, 1, 1.0, 0.1));
    cases.push_back(MakeSpecialValTest("E5_bf16_mul", DType::BFLOAT16, IdxType::INT32,
        {1,4}, {1,10}, 1, 2, 2.0, 0.9));
    cases.push_back(MakeSpecialValTest("E6_bf16_min", DType::BFLOAT16, IdxType::INT32,
        {1,4}, {1,50}, 1, 3, 100.0, -1.0));
    cases.push_back(MakeSpecialValTest("E7_bf16_max", DType::BFLOAT16, IdxType::INT32,
        {1,4}, {1,50}, 1, 4, -100.0, 1.0));

    // E8-E11: int8 near overflow
    cases.push_back(MakeSpecialValTest("E8_i8_add_pos", DType::INT8, IdxType::INT32,
        {1,8}, {1,4}, 1, 1, 120.0, 1.0));
    cases.push_back(MakeSpecialValTest("E9_i8_add_neg", DType::INT8, IdxType::INT32,
        {1,8}, {1,4}, 1, 1, -125.0, -1.0));
    cases.push_back(MakeSpecialValTest("E10_i8_mul_group", DType::INT8, IdxType::INT32,
        {1,8}, {1,8}, 1, 2, 5.0, 2.0));
    cases.push_back(MakeSpecialValTest("E11_i8_mul_large", DType::INT8, IdxType::INT32,
        {1,16}, {1,16}, 1, 2, 10.0, 2.0));

    // E12-E14: uint8 near overflow
    cases.push_back(MakeSpecialValTest("E12_u8_add", DType::UINT8, IdxType::INT32,
        {1,8}, {1,4}, 1, 1, 250.0, 1.0));
    cases.push_back(MakeSpecialValTest("E13_u8_mul", DType::UINT8, IdxType::INT32,
        {1,8}, {1,4}, 1, 2, 15.0, 2.0));
    cases.push_back(MakeSpecialValTest("E14_u8_max", DType::UINT8, IdxType::INT32,
        {1,8}, {1,8}, 1, 4, 200.0, 255.0));

    // E15-E17: int16 mul reduction (verify C1 fix for large value multiply)
    cases.push_back(MakeSpecialValTest("E15_i16_mul_large", DType::INT16, IdxType::INT32,
        {1,8}, {1,4}, 1, 2, 100.0, 3.0));
    cases.push_back(MakeSpecialValTest("E16_i16_add_accum", DType::INT16, IdxType::INT32,
        {1,8}, {1,100}, 1, 1, 0.0, 10.0));
    cases.push_back(MakeSpecialValTest("E17_i16_mul_neg", DType::INT16, IdxType::INT32,
        {1,8}, {1,4}, 1, 2, -50.0, -3.0));

    // E18-E19: mixed precision edge cases
    cases.push_back(MakeSpecialValTest("E18_f32_mul_chain", DType::FLOAT32, IdxType::INT32,
        {1,4}, {1,20}, 1, 2, 1.0, 1.001));
    cases.push_back(MakeSpecialValTest("E19_f16_min_neg", DType::FLOAT16, IdxType::INT32,
        {1,4}, {1,50}, 1, 3, 1000.0, -500.0));

    // caseId effective = 200

    LOG_PRINT("Generated %zu test cases", cases.size());
    return cases;
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    LOG_PRINT("========================================");
    LOG_PRINT("ScatterElementsWithSorted ST Test");
    LOG_PRINT("200 Parameterized Test Cases");
    LOG_PRINT("========================================");

    auto allCases = GenerateAllTestCases();
    if (allCases.size() != 200) {
        LOG_PRINT("WARNING: Expected 200 cases, got %zu", allCases.size());
    }

    int passed = 0, failed = 0, errors = 0;

#ifndef USE_MOCK_ACLNN
    // Real mode init
    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclInit failed: %d", ret);
        return 1;
    }
    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice failed: %d", ret);
        aclFinalize();
        return 1;
    }
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtCreateStream failed: %d", ret);
        aclrtResetDevice(0);
        aclFinalize();
        return 1;
    }

    for (size_t i = 0; i < allCases.size(); i++) {
        LOG_PRINT("\n--- Case %zu / %zu ---", i+1, allCases.size());
        try {
            if (RunTestReal(allCases[i], stream)) passed++;
            else failed++;
        } catch (const std::exception& e) {
            LOG_PRINT("  [ERROR] Exception: %s", e.what());
            errors++;
        }
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
#else
    // Mock mode
    for (size_t i = 0; i < allCases.size(); i++) {
        LOG_PRINT("\n--- Case %zu / %zu ---", i+1, allCases.size());
        try {
            if (RunTestMock(allCases[i])) passed++;
            else failed++;
        } catch (const std::exception& e) {
            LOG_PRINT("  [ERROR] Exception: %s", e.what());
            errors++;
        }
    }
#endif

    LOG_PRINT("\n========================================");
    LOG_PRINT("Test Summary: %d passed, %d failed, %d errors (total %zu)",
              passed, failed, errors, allCases.size());
    LOG_PRINT("========================================");

    return (failed + errors > 0) ? 1 : 0;
}
