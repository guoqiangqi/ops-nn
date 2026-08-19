// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-Open-Software-License-Agreement-Version-2.0

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"

extern "C" aclnnStatus aclnnApplyCamePart3GetWorkspaceSize(
    const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *,
    const aclTensor *, const aclTensor *, const aclTensor *, bool, aclTensor *,
    aclTensor *, aclTensor *, aclTensor *, uint64_t *, aclOpExecutor **);
extern "C" aclnnStatus aclnnApplyCamePart3(void *, uint64_t, aclOpExecutor *, aclrtStream);

namespace {

struct DeviceTensor {
    aclTensor *tensor = nullptr;
    void *device = nullptr;
    size_t bytes = 0;
};

struct ErrorStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    bool pass = true;
};

uint16_t FloatToBf16(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

float Bf16ToFloat(uint16_t value)
{
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result = 0.0F;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

float Fp16ToFloat(uint16_t value)
{
    const uint16_t exponent = static_cast<uint16_t>((value >> 10) & 0x1FU);
    const uint16_t fraction = static_cast<uint16_t>(value & 0x03FFU);
    if (exponent == 0x1FU) {
        if (fraction != 0U) return std::numeric_limits<float>::quiet_NaN();
        return (value & 0x8000U) != 0U
            ? -std::numeric_limits<float>::infinity()
            : std::numeric_limits<float>::infinity();
    }
    return aclFloat16ToFloat(value);
}

std::vector<uint8_t> Encode(const std::vector<float> &values, aclDataType dtype)
{
    const size_t item_size = dtype == ACL_FLOAT ? sizeof(float) : sizeof(uint16_t);
    std::vector<uint8_t> result(values.size() * item_size);
    if (dtype == ACL_FLOAT) {
        std::memcpy(result.data(), values.data(), result.size());
        return result;
    }
    auto *out = reinterpret_cast<uint16_t *>(result.data());
    for (size_t i = 0; i < values.size(); ++i) {
        out[i] = dtype == ACL_FLOAT16 ? aclFloatToFloat16(values[i]) : FloatToBf16(values[i]);
    }
    return result;
}

std::vector<float> Decode(const std::vector<uint8_t> &values, aclDataType dtype)
{
    const size_t item_size = dtype == ACL_FLOAT ? sizeof(float) : sizeof(uint16_t);
    std::vector<float> result(values.size() / item_size);
    if (dtype == ACL_FLOAT) {
        std::memcpy(result.data(), values.data(), values.size());
        return result;
    }
    const auto *in = reinterpret_cast<const uint16_t *>(values.data());
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] = dtype == ACL_FLOAT16 ? Fp16ToFloat(in[i]) : Bf16ToFloat(in[i]);
    }
    return result;
}

DeviceTensor MakeTensor(const std::vector<int64_t> &shape, aclDataType dtype,
                        const void *host, size_t bytes)
{
    DeviceTensor result;
    result.bytes = bytes;
    if (aclrtMalloc(&result.device, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return result;
    }
    if (host != nullptr &&
        aclrtMemcpy(result.device, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        aclrtFree(result.device);
        result.device = nullptr;
        return result;
    }
    if (host == nullptr && aclrtMemset(result.device, bytes, 0, bytes) != ACL_SUCCESS) {
        aclrtFree(result.device);
        result.device = nullptr;
        return result;
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    result.tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0,
                                    ACL_FORMAT_ND, shape.data(), shape.size(), result.device);
    if (result.tensor == nullptr) {
        aclrtFree(result.device);
        result.device = nullptr;
    }
    return result;
}

void Destroy(DeviceTensor &value)
{
    if (value.tensor != nullptr) {
        aclDestroyTensor(value.tensor);
    }
    if (value.device != nullptr) {
        aclrtFree(value.device);
    }
    value = {};
}

ErrorStats Compare(const std::vector<float> &actual, const std::vector<float> &expected,
                   double atol, double rtol)
{
    ErrorStats stats;
    if (actual.size() != expected.size()) {
        stats.pass = false;
        stats.max_abs = std::numeric_limits<double>::infinity();
        stats.max_rel = std::numeric_limits<double>::infinity();
        return stats;
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        if (std::isnan(actual[i]) || std::isnan(expected[i])) {
            if (!(std::isnan(actual[i]) && std::isnan(expected[i]))) {
                stats.pass = false;
            }
            continue;
        }
        if (std::isinf(actual[i]) || std::isinf(expected[i])) {
            if (!(std::isinf(actual[i]) && std::isinf(expected[i]) &&
                  std::signbit(actual[i]) == std::signbit(expected[i]))) {
                stats.pass = false;
            }
            continue;
        }
        const double abs_error = std::fabs(static_cast<double>(actual[i]) - expected[i]);
        const double rel_error = abs_error / std::max(std::fabs(static_cast<double>(expected[i])), 1.0e-12);
        stats.max_abs = std::max(stats.max_abs, abs_error);
        stats.max_rel = std::max(stats.max_rel, rel_error);
        if (abs_error > atol + rtol * std::fabs(expected[i])) {
            stats.pass = false;
        }
    }
    return stats;
}

const char *DtypeName(aclDataType dtype)
{
    if (dtype == ACL_FLOAT16) return "float16";
    if (dtype == ACL_BF16) return "bfloat16";
    return "float32";
}

std::string CsvEscape(const std::string &value)
{
    std::string result = "\"";
    for (char ch : value) result += ch == '\"' ? "\"\"" : std::string(1, ch);
    return result + "\"";
}

struct CaseResult {
    int get_workspace_ret = -1;
    int execute_ret = -1;
    int sync_ret = -1;
    uint64_t workspace = 0;
    ErrorStats moment;
    ErrorStats row;
    ErrorStats column;
    ErrorStats total;
    std::string status = "FAIL";
    std::string reason;
};

CaseResult RunCase(aclrtStream stream, int64_t rows, int64_t columns, aclDataType moment_dtype,
                   bool has_global_shape, bool use_first_moment, bool scalar_total_output, int case_seed,
                   int scalar_mode = 0)
{
    CaseResult result;
    const size_t count = static_cast<size_t>(rows * columns);
    std::vector<float> u(count), moment_source(count);
    for (size_t i = 0; i < count; ++i) {
        u[i] = static_cast<float>((static_cast<int>(i * 17 + case_seed * 13) % 101) - 50) / 37.0F;
        moment_source[i] = static_cast<float>((static_cast<int>(i * 11 + case_seed * 7) % 61) - 30) / 53.0F;
    }
    const std::vector<uint8_t> moment_bytes = Encode(moment_source, moment_dtype);
    const std::vector<float> moment = Decode(moment_bytes, moment_dtype);
    const float eps = 1.0e-3F + static_cast<float>(case_seed % 3) * 5.0e-4F;
    const float beta = 0.83F + static_cast<float>(case_seed % 4) * 0.03F;
    float clip = 0.55F + static_cast<float>(case_seed % 5) * 0.2F;
    float sum_square = 0.0F;
    for (float value : u) sum_square += value * value;
    if ((case_seed & 1) == 0) sum_square *= 1.7F;
    if (scalar_mode == 1) sum_square = std::numeric_limits<float>::infinity();
    if (scalar_mode == 2) sum_square = std::numeric_limits<float>::quiet_NaN();
    if (scalar_mode == 3) clip = std::numeric_limits<float>::infinity();
    if (scalar_mode == 4) clip = std::numeric_limits<float>::quiet_NaN();
    const int64_t global_rows = has_global_shape ? rows * 2 + 1 : rows;
    const int64_t global_columns = has_global_shape ? columns * 2 + 3 : columns;
    const float scale = (sum_square / static_cast<float>(global_rows * global_columns)) / clip;
    const bool propagate_nan = scalar_mode == 2 || scalar_mode == 4;
    const float inverse_clip = propagate_nan
        ? std::numeric_limits<float>::quiet_NaN()
        : 1.0F / (scale > 1.0F ? scale : 1.0F);

    std::vector<float> expected_m(count), expected_row(rows, 0.0F), expected_column(columns, 0.0F);
    float expected_total = 0.0F;
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t column = 0; column < columns; ++column) {
            const size_t index = static_cast<size_t>(row * columns + column);
            const float u_hat = u[index] * inverse_clip;
            const float updated = moment[index] * beta + u_hat * (1.0F - beta);
            expected_m[index] = use_first_moment ? updated : moment[index];
            const float difference = u_hat - updated;
            const float stat = difference * difference + eps;
            expected_row[row] += stat;
            expected_column[column] += stat;
            expected_total += stat;
        }
    }
    expected_m = Decode(Encode(expected_m, moment_dtype), moment_dtype);
    if (propagate_nan && use_first_moment) {
        std::fill(expected_m.begin(), expected_m.end(), std::numeric_limits<float>::quiet_NaN());
    }
    const std::vector<int64_t> matrix_shape = {rows, columns};
    const std::vector<int64_t> scalar_shape = {1};
    const std::vector<int64_t> global_values = {global_rows, global_columns};
    DeviceTensor tensors[11];
    tensors[0] = MakeTensor(matrix_shape, ACL_FLOAT, u.data(), u.size() * sizeof(float));
    tensors[1] = MakeTensor(matrix_shape, moment_dtype, moment_bytes.data(), moment_bytes.size());
    tensors[2] = MakeTensor(scalar_shape, ACL_FLOAT, &eps, sizeof(eps));
    tensors[3] = MakeTensor(scalar_shape, ACL_FLOAT, &beta, sizeof(beta));
    tensors[4] = MakeTensor(scalar_shape, ACL_FLOAT, &clip, sizeof(clip));
    tensors[5] = MakeTensor(scalar_shape, ACL_FLOAT, &sum_square, sizeof(sum_square));
    if (has_global_shape) {
        tensors[6] = MakeTensor({2}, ACL_INT64, global_values.data(), global_values.size() * sizeof(int64_t));
    }
    tensors[7] = MakeTensor(matrix_shape, moment_dtype, nullptr, moment_bytes.size());
    tensors[8] = MakeTensor({rows}, ACL_FLOAT, nullptr, rows * sizeof(float));
    tensors[9] = MakeTensor({columns}, ACL_FLOAT, nullptr, columns * sizeof(float));
    tensors[10] = MakeTensor(scalar_total_output ? std::vector<int64_t>{} : std::vector<int64_t>{1},
                             ACL_FLOAT, nullptr, sizeof(float));
    for (int i = 0; i < 11; ++i) {
        if (i == 6 && !has_global_shape) continue;
        if (tensors[i].tensor == nullptr) {
            result.reason = "tensor allocation/creation failed at index " + std::to_string(i);
            for (auto &tensor : tensors) Destroy(tensor);
            return result;
        }
    }

    aclOpExecutor *executor = nullptr;
    result.get_workspace_ret = aclnnApplyCamePart3GetWorkspaceSize(
        tensors[0].tensor, tensors[1].tensor, tensors[2].tensor, tensors[3].tensor,
        tensors[4].tensor, tensors[5].tensor, has_global_shape ? tensors[6].tensor : nullptr,
        use_first_moment, tensors[7].tensor, tensors[8].tensor, tensors[9].tensor,
        tensors[10].tensor, &result.workspace, &executor);
    void *workspace = nullptr;
    if (scalar_total_output && result.get_workspace_ret != 0) {
        result.status = "PASS";
        result.reason = "scalar sum_u_rc rejected as required";
    } else if (scalar_total_output) {
        result.reason = "scalar sum_u_rc unexpectedly accepted";
    } else if (result.get_workspace_ret != 0 || executor == nullptr) {
        result.reason = "GetWorkspaceSize failed";
    } else if (result.workspace > 0 &&
               aclrtMalloc(&workspace, result.workspace, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        result.reason = "workspace allocation failed";
    } else {
        result.execute_ret = aclnnApplyCamePart3(workspace, result.workspace, executor, stream);
        if (result.execute_ret != 0) {
            result.reason = "execute failed";
        } else {
            result.sync_ret = aclrtSynchronizeStream(stream);
            if (result.sync_ret != 0) {
                result.reason = "stream synchronization failed";
            } else {
                std::vector<uint8_t> actual_m_bytes(moment_bytes.size());
                std::vector<float> actual_row(rows), actual_column(columns), actual_total(1);
                bool copied =
                    aclrtMemcpy(actual_m_bytes.data(), actual_m_bytes.size(), tensors[7].device,
                                tensors[7].bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
                    aclrtMemcpy(actual_row.data(), actual_row.size() * sizeof(float), tensors[8].device,
                                tensors[8].bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
                    aclrtMemcpy(actual_column.data(), actual_column.size() * sizeof(float), tensors[9].device,
                                tensors[9].bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
                    aclrtMemcpy(actual_total.data(), sizeof(float), tensors[10].device,
                                tensors[10].bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
                if (!copied) {
                    result.reason = "device-to-host copy failed";
                } else {
                    const double moment_atol = moment_dtype == ACL_FLOAT ? 2.0e-5 :
                                               (moment_dtype == ACL_FLOAT16 ? 6.0e-4 : 3.0e-3);
                    result.moment = Compare(Decode(actual_m_bytes, moment_dtype), expected_m,
                                            moment_atol, moment_atol);
                    result.row = Compare(actual_row, expected_row, 2.0e-3, 5.0e-4);
                    result.column = Compare(actual_column, expected_column, 2.0e-3, 5.0e-4);
                    result.total = Compare(actual_total, {expected_total}, 4.0e-3, 8.0e-4);
                    if (result.moment.pass && result.row.pass && result.column.pass && result.total.pass) {
                        result.status = "PASS";
                        result.reason = "all outputs match CPU formula";
                    } else {
                        result.reason = "numeric mismatch";
                    }
                }
            }
        }
    }
    if (workspace != nullptr) aclrtFree(workspace);
    for (auto &tensor : tensors) Destroy(tensor);
    return result;
}

}  // namespace

int main(int argc, char **argv)
{
    const std::string csv_path = argc > 1 ? argv[1] : "aclnn_apply_came_part3_invoke_path.csv";
    std::ofstream csv(csv_path);
    if (!csv) {
        std::fprintf(stderr, "cannot open CSV: %s\n", csv_path.c_str());
        return 2;
    }
    csv << "case_name,invoke_api,soc,dtype,shape,global_shape,use_first_moment,scenario,get_workspace_ret,"
           "total_output_shape,execute_ret,sync_ret,workspace_bytes,m_max_abs,m_max_rel,row_max_abs,row_max_rel,"
           "column_max_abs,column_max_rel,total_max_abs,total_max_rel,status,reason\n";

    int ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) return std::fprintf(stderr, "aclInit=%d\n", ret), ret;
    if ((ret = aclrtSetDevice(0)) != ACL_SUCCESS) return std::fprintf(stderr, "setDevice=%d\n", ret), ret;
    aclrtStream stream = nullptr;
    if ((ret = aclrtCreateStream(&stream)) != ACL_SUCCESS) return std::fprintf(stderr, "createStream=%d\n", ret), ret;

    const std::vector<std::pair<int64_t, int64_t>> shapes = {
        {1, 1}, {1, 65}, {65, 1}, {7, 31}, {63, 65}, {65, 63}};
    const std::vector<aclDataType> dtypes = {ACL_FLOAT, ACL_FLOAT16, ACL_BF16};
    int index = 0;
    int seed = 0;
    int passed = 0;
    int failed = 0;
    for (aclDataType dtype : dtypes) {
        for (const auto &shape : shapes) {
            for (bool has_global_shape : {false, true}) {
                for (bool use_first_moment : {false, true}) {
                  ++seed;
                  for (bool scalar_total_output : {true, false}) {
                    ++index;
                    std::ostringstream name;
                    name << "ApplyCamePart3_aclnn_" << std::setw(3) << std::setfill('0') << index;
                    const CaseResult result = RunCase(stream, shape.first, shape.second, dtype,
                                                      has_global_shape, use_first_moment,
                                                      scalar_total_output, seed);
                    result.status == "PASS" ? ++passed : ++failed;
                    const std::string shape_text = std::to_string(shape.first) + "x" + std::to_string(shape.second);
                    const std::string global_text = has_global_shape
                        ? std::to_string(shape.first * 2 + 1) + "x" + std::to_string(shape.second * 2 + 3)
                        : "absent";
                    csv << name.str() << ",aclnnApplyCamePart3,Ascend950," << DtypeName(dtype) << ','
                        << CsvEscape(shape_text) << ',' << CsvEscape(global_text) << ','
                        << (use_first_moment ? "true" : "false") << ','
                        << (scalar_total_output ? "shape_contract_negative" : "normal") << ','
                        << result.get_workspace_ret << ','
                        << (scalar_total_output ? "scalar" : "[1]") << ',' << result.execute_ret << ',' << result.sync_ret << ',' << result.workspace << ','
                        << std::setprecision(10) << result.moment.max_abs << ',' << result.moment.max_rel << ','
                        << result.row.max_abs << ',' << result.row.max_rel << ','
                        << result.column.max_abs << ',' << result.column.max_rel << ','
                        << result.total.max_abs << ',' << result.total.max_rel << ',' << result.status << ','
                        << CsvEscape(result.reason) << '\n';
                    csv.flush();
                    std::printf("CASE %03d dtype=%s shape=%s global=%s first_moment=%s total_shape=%s "
                                "get=%d execute=%d sync=%d status=%s reason=%s\n",
                                index, DtypeName(dtype), shape_text.c_str(), global_text.c_str(),
                                use_first_moment ? "true" : "false", scalar_total_output ? "scalar" : "[1]",
                                result.get_workspace_ret,
                                result.execute_ret, result.sync_ret, result.status.c_str(), result.reason.c_str());
                    std::fflush(stdout);
                  }
                }
            }
        }
    }
    const char *scalar_scenarios[] = {"", "sum_square_inf", "sum_square_nan", "clip_inf", "clip_nan"};
    for (aclDataType dtype : dtypes) {
        for (int scalar_mode = 1; scalar_mode <= 4; ++scalar_mode) {
            ++seed;
            ++index;
            const bool has_global_shape = (scalar_mode & 1) != 0;
            const bool use_first_moment = scalar_mode >= 3;
            const CaseResult result = RunCase(stream, 7, 31, dtype, has_global_shape,
                                              use_first_moment, false, seed, scalar_mode);
            result.status == "PASS" ? ++passed : ++failed;
            std::ostringstream name;
            name << "ApplyCamePart3_aclnn_" << std::setw(3) << std::setfill('0') << index;
            csv << name.str() << ",aclnnApplyCamePart3,Ascend950," << DtypeName(dtype)
                << ",\"7x31\"," << (has_global_shape ? "\"15x65\"" : "absent") << ','
                << (use_first_moment ? "true" : "false") << ',' << scalar_scenarios[scalar_mode] << ','
                << result.get_workspace_ret << ",\"[1]\"," << result.execute_ret << ',' << result.sync_ret
                << ',' << result.workspace << ',' << std::setprecision(10) << result.moment.max_abs << ','
                << result.moment.max_rel << ',' << result.row.max_abs << ',' << result.row.max_rel << ','
                << result.column.max_abs << ',' << result.column.max_rel << ',' << result.total.max_abs << ','
                << result.total.max_rel << ',' << result.status << ',' << CsvEscape(result.reason) << '\n';
            csv.flush();
            std::printf("CASE %03d dtype=%s scenario=%s status=%s reason=%s\n", index, DtypeName(dtype),
                        scalar_scenarios[scalar_mode], result.status.c_str(), result.reason.c_str());
        }
    }
    std::printf("SUMMARY total=%d pass=%d fail=%d csv=%s\n", index, passed, failed, csv_path.c_str());
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return failed == 0 ? 0 : 1;
}
