#!/usr/bin/env python3
"""
Generate a C++ test file for a specific case from the manifest,
matching the aclnn API signature.
"""
import json
import sys
import os

def gen_cpp(case_entry, output_path):
    cid = case_entry["case_id"]
    x_shape = case_entry["x_shape"]
    y_shape = case_entry["y_shape"]
    ms_shape = case_entry["mxscale_shape"]
    dtype = case_entry["input_dtype"]
    activate_dim = case_entry["activate_dim"]
    swiglu_mode = case_entry["swiglu_mode"]
    activate_left = case_entry["activate_left"]
    dst_type = case_entry["dst_type"]
    clamp_limit = case_entry.get("clamp_limit", 7.0)
    glu_alpha = case_entry.get("glu_alpha", 1.702)
    glu_bias = case_entry.get("glu_bias", 1.0)

    x_elems = 1
    for d in x_shape:
        x_elems *= d
    y_elems = 1
    for d in y_shape:
        y_elems *= d
    ms_elems = 1
    for d in ms_shape:
        ms_elems *= d

    is_fp4 = dst_type in (40, 41)
    y_bytes = (y_elems + 1) // 2 if is_fp4 else y_elems
    acl_dtype = "ACL_BF16" if dtype == "bf16" else "ACL_FLOAT16"

    x_shape_str = ", ".join(str(d) for d in x_shape)
    y_shape_str = ", ".join(str(d) for d in y_shape)
    ms_shape_str = ", ".join(str(d) for d in ms_shape)

    cpp = f'''// Auto-generated test for Case {cid}
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <fstream>
#include <string>
#include "acl/acl.h"
#include "aclnnop/aclnn_swiglu_mx_quant.h"

#define CHECK_RET(cond, return_expr) do {{ if (!(cond)) {{ return_expr; }} }} while (0)
#define LOG_PRINT(message, ...) do {{ printf(message, ##__VA_ARGS__); }} while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {{
    int64_t s = 1; for (auto d : shape) s *= d; return s;
}}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed %d\\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed %d\\n", ret); return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) strides[i] = shape[i+1] * strides[i+1];
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}}

int CreateOutputAclTensor(int64_t byteSize, const std::vector<int64_t>& shape,
                          void** deviceAddr, aclDataType dataType, aclTensor** tensor) {{
    auto ret = aclrtMalloc(deviceAddr, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed %d\\n", ret); return ret);
    ret = aclrtMemset(*deviceAddr, byteSize, 0, byteSize);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) strides[i] = shape[i+1] * strides[i+1];
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}}

void SaveBinFile(const std::string& fn, const void* data, size_t bytes) {{
    std::ofstream ofs(fn, std::ios::binary);
    if (ofs.is_open()) {{ ofs.write((const char*)data, bytes); ofs.close();
        LOG_PRINT("Saved %s (%zu bytes)\\n", fn.c_str(), bytes); }}
}}

void Finalize(int32_t deviceId, aclrtStream stream) {{
    aclrtDestroyStream(stream); aclrtResetDevice(deviceId); aclFinalize();
}}

int main() {{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> xShape = {{{x_shape_str}}};
    std::vector<int64_t> yShape = {{{y_shape_str}}};
    std::vector<int64_t> mxscaleShape = {{{ms_shape_str}}};

    int64_t xElements = {x_elems};
    int64_t yByteSize = {y_bytes};
    int64_t mxscaleByteSize = {ms_elems};

    // Load input from golden-generated bin
    std::vector<uint16_t> xHostData(xElements);
    {{
        std::ifstream ifs("input_x.bin", std::ios::binary);
        if (ifs.is_open()) {{
            ifs.read((char*)xHostData.data(), xElements * sizeof(uint16_t));
            ifs.close();
            LOG_PRINT("Loaded input_x.bin\\n");
        }} else {{
            LOG_PRINT("ERROR: input_x.bin not found!\\n");
            Finalize(deviceId, stream);
            return 1;
        }}
    }}

    void* xDeviceAddr = nullptr; void* yDeviceAddr = nullptr; void* mxscaleDeviceAddr = nullptr;
    aclTensor* x = nullptr; aclTensor* yOut = nullptr; aclTensor* mxscaleOut = nullptr;

    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::{acl_dtype}, &x);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);

    ret = CreateOutputAclTensor(yByteSize, yShape, &yDeviceAddr, static_cast<aclDataType>({dst_type}), &yOut);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);

    ret = CreateOutputAclTensor(mxscaleByteSize, mxscaleShape, &mxscaleDeviceAddr,
                                aclDataType::ACL_FLOAT8_E8M0, &mxscaleOut);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);

    bool activateLeft = {"true" if activate_left else "false"};
    int64_t activateDim = {activate_dim};
    int64_t swigluMode = {swiglu_mode};
    double clampLimit = {clamp_limit};
    double gluAlpha = {glu_alpha};
    double gluBias = {glu_bias};
    int64_t groupMode = 0;
    int64_t axis = -1;
    int64_t dstType = {dst_type};
    char roundMode[] = "rint";
    int64_t scaleAlg = 0;
    double maxDtypeValue = 0.0;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    LOG_PRINT("Case {cid}: GetWorkspaceSize...\\n");
    ret = aclnnSwigluMxQuantGetWorkspaceSize(
        x, nullptr, activateLeft, activateDim, swigluMode,
        clampLimit, gluAlpha, gluBias, groupMode, axis, dstType,
        roundMode, scaleAlg, maxDtypeValue, yOut, mxscaleOut,
        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("GetWorkspaceSize failed %d\\n", ret); Finalize(deviceId, stream); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {{
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);
    }}

    LOG_PRINT("Case {cid}: Execute...\\n");
    ret = aclnnSwigluMxQuant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("Execute failed %d\\n", ret); Finalize(deviceId, stream); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);
    LOG_PRINT("Case {cid}: OK\\n");

    std::vector<uint8_t> yHostData(yByteSize, 0);
    aclrtMemcpy(yHostData.data(), yByteSize, yDeviceAddr, yByteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    std::vector<uint8_t> mxscaleHostData(mxscaleByteSize, 0);
    aclrtMemcpy(mxscaleHostData.data(), mxscaleByteSize, mxscaleDeviceAddr,
                mxscaleByteSize, ACL_MEMCPY_DEVICE_TO_HOST);

    SaveBinFile("output_y.bin", yHostData.data(), yByteSize);
    SaveBinFile("output_mxscale.bin", mxscaleHostData.data(), mxscaleByteSize);

    aclDestroyTensor(x); aclDestroyTensor(yOut); aclDestroyTensor(mxscaleOut);
    aclrtFree(xDeviceAddr); aclrtFree(yDeviceAddr); aclrtFree(mxscaleDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    Finalize(deviceId, stream);
    return 0;
}}
'''

    with open(output_path, 'w') as f:
        f.write(cpp)
    print(f"Generated {output_path}")


def main():
    manifest_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "test_cases", "manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)

    if len(sys.argv) > 1:
        case_ids = [int(x) for x in sys.argv[1:]]
    else:
        case_ids = [e["case_id"] for e in manifest]

    for entry in manifest:
        if entry["case_id"] in case_ids:
            case_dir = entry["case_dir"]
            cpp_path = os.path.join(case_dir, "test_case.cpp")
            gen_cpp(entry, cpp_path)


if __name__ == '__main__':
    main()
