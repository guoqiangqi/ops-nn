/* test_aclnn_gemma_rms_norm_v2.cpp — phase 7c aclnn 两段式上板驱动。
 *
 * 设计：driver 自身 dtype/shape 通用，case 描述与输入 bytes 由 verify/verify.py 通过
 * manifest 注入。golden(fp64) 仲裁留在 Python 侧（truth_reference M2：禁 C++ 自撰容差）。
 *
 * manifest 文本格式（单 case）：
 *   line1: dtype           # fp32|fp16|bf16
 *   line2: epsilon         # double 字面量
 *   line3: x_rank d0 d1 ...        # x shape
 *   line4: gamma_rank g0 g1 ...    # gamma shape (= x_shape[m:])
 *   line5: x_bin   path    # x 原始字节（dtype 量化后字节），row-major
 *   line6: gamma_bin path
 *   line7: y_bin   path    # 输出：y 字节（同 x dtype）
 *   line8: rstd_bin path   # 输出：rstd 字节（fp32 恒定）
 *
 * 用法: test_aclnn_gemma_rms_norm_v2 <manifest>
 * 流程: Init → 读 bytes → CreateAclTensor → GetWorkspaceSize → aclnnGemmaRmsNormV2
 *        → SyncStream → 取回 y/rstd → 写 bin → 释放。
 */
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn_gemma_rms_norm_v2.h"

#define CHECK_RET(cond, expr)                                                   \
    do {                                                                        \
        if (!(cond)) {                                                          \
            expr;                                                               \
        }                                                                       \
    } while (0)

#define LOG(msg, ...) do { printf(msg, ##__VA_ARGS__); } while (0)

static int64_t ShapeSize(const std::vector<int64_t>& s)
{
    int64_t n = 1;
    for (auto d : s) n *= d;
    return n;
}

static size_t DtypeBytes(aclDataType dt)
{
    switch (dt) {
        case ACL_FLOAT: return 4;
        case ACL_FLOAT16: return 2;
        case ACL_BF16: return 2;
        default: return 0;
    }
}

static aclDataType ParseDtype(const std::string& s)
{
    if (s == "fp32") return ACL_FLOAT;
    if (s == "fp16") return ACL_FLOAT16;
    if (s == "bf16") return ACL_BF16;
    return ACL_DT_UNDEFINED;
}

static bool ReadAllBytes(const std::string& path, std::vector<uint8_t>& buf)
{
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize n = f.tellg();
    f.seekg(0, std::ios::beg);
    buf.resize(static_cast<size_t>(n));
    return static_cast<bool>(f.read(reinterpret_cast<char*>(buf.data()), n));
}

static bool WriteAllBytes(const std::string& path, const std::vector<uint8_t>& buf)
{
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return static_cast<bool>(f);
}

static int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

// 用原始字节创建 device aclTensor（连续 ND）。
static int CreateAclTensorRaw(const std::vector<uint8_t>& hostBytes, const std::vector<int64_t>& shape,
                              aclDataType dtype, void** deviceAddr, aclTensor** tensor)
{
    size_t size = static_cast<size_t>(ShapeSize(shape)) * DtypeBytes(dtype);
    if (size == 0) { *deviceAddr = nullptr; }
    auto ret = aclrtMalloc(deviceAddr, size == 0 ? 1 : size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    if (size > 0) {
        ret = aclrtMemcpy(*deviceAddr, size, hostBytes.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, LOG("aclrtMemcpy H2D failed. ERROR: %d\n", ret); return ret);
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG("aclCreateTensor failed.\n"); return -1);
    return 0;
}

static bool ReadShapeLine(std::ifstream& f, std::vector<int64_t>& shape)
{
    int rank = 0;
    if (!(f >> rank)) return false;
    shape.clear();
    for (int i = 0; i < rank; i++) {
        int64_t d = 0;
        if (!(f >> d)) return false;
        shape.push_back(d);
    }
    return true;
}

int main(int argc, char** argv)
{
    if (argc < 2) {
        LOG("usage: %s <manifest>\n", argv[0]);
        return 2;
    }
    std::ifstream mf(argv[1]);
    if (!mf) { LOG("cannot open manifest %s\n", argv[1]); return 2; }

    std::string dtypeStr;
    double epsilon = 1e-6;
    std::vector<int64_t> xShape, gammaShape;
    std::string xBin, gammaBin, yBin, rstdBin;

    mf >> dtypeStr;
    mf >> epsilon;
    if (!ReadShapeLine(mf, xShape)) { LOG("bad x shape\n"); return 2; }
    if (!ReadShapeLine(mf, gammaShape)) { LOG("bad gamma shape\n"); return 2; }
    mf >> xBin >> gammaBin >> yBin >> rstdBin;
    if (!mf && !mf.eof()) { LOG("manifest parse error\n"); return 2; }

    aclDataType dtype = ParseDtype(dtypeStr);
    if (dtype == ACL_DT_UNDEFINED) { LOG("unknown dtype %s\n", dtypeStr.c_str()); return 2; }

    // rstd shape = x_shape[:m], m = x.rank - gamma.rank
    int m = static_cast<int>(xShape.size()) - static_cast<int>(gammaShape.size());
    if (m < 1) { LOG("invalid m=%d (x.rank=%zu gamma.rank=%zu)\n", m, xShape.size(), gammaShape.size()); return 2; }
    std::vector<int64_t> rstdShape(xShape.begin(), xShape.begin() + m);
    std::vector<int64_t> yShape = xShape;

    LOG("[driver] dtype=%s eps=%g x.rank=%zu gamma.rank=%zu m=%d\n",
        dtypeStr.c_str(), epsilon, xShape.size(), gammaShape.size(), m);

    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG("Init failed. ERROR: %d\n", ret); return ret);

    std::vector<uint8_t> xBytes, gammaBytes;
    if (!ReadAllBytes(xBin, xBytes)) { LOG("read x bin failed: %s\n", xBin.c_str()); return 3; }
    if (!ReadAllBytes(gammaBin, gammaBytes)) { LOG("read gamma bin failed: %s\n", gammaBin.c_str()); return 3; }

    aclTensor* x = nullptr;     void* xDev = nullptr;
    aclTensor* gamma = nullptr; void* gammaDev = nullptr;
    aclTensor* y = nullptr;     void* yDev = nullptr;
    aclTensor* rstd = nullptr;  void* rstdDev = nullptr;

    ret = CreateAclTensorRaw(xBytes, xShape, dtype, &xDev, &x);
    CHECK_RET(ret == 0, return 3);
    ret = CreateAclTensorRaw(gammaBytes, gammaShape, dtype, &gammaDev, &gamma);
    CHECK_RET(ret == 0, return 3);

    // 输出 tensor：先分配 device 内存（初值无关，kernel 会写）
    std::vector<uint8_t> yInit(static_cast<size_t>(ShapeSize(yShape)) * DtypeBytes(dtype), 0);
    std::vector<uint8_t> rstdInit(static_cast<size_t>(ShapeSize(rstdShape)) * DtypeBytes(ACL_FLOAT), 0);
    ret = CreateAclTensorRaw(yInit, yShape, dtype, &yDev, &y);
    CHECK_RET(ret == 0, return 3);
    ret = CreateAclTensorRaw(rstdInit, rstdShape, ACL_FLOAT, &rstdDev, &rstd);
    CHECK_RET(ret == 0, return 3);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnGemmaRmsNormV2GetWorkspaceSize(x, gamma, static_cast<float>(epsilon),
                                                y, rstd, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG("GetWorkspaceSize failed. ERROR: %d  msg=%s\n", ret, aclGetRecentErrMsg()); return 4);
    LOG("[driver] workspaceSize=%lu\n", static_cast<unsigned long>(workspaceSize));

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG("alloc workspace failed. ERROR: %d\n", ret); return 4);
    }

    ret = aclnnGemmaRmsNormV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG("aclnnGemmaRmsNormV2 failed. ERROR: %d  msg=%s\n", ret, aclGetRecentErrMsg()); return 4);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG("SyncStream failed. ERROR: %d\n", ret); return 4);

    // 取回 y / rstd
    std::vector<uint8_t> yOut(static_cast<size_t>(ShapeSize(yShape)) * DtypeBytes(dtype), 0);
    std::vector<uint8_t> rstdOut(static_cast<size_t>(ShapeSize(rstdShape)) * DtypeBytes(ACL_FLOAT), 0);
    if (!yOut.empty()) {
        ret = aclrtMemcpy(yOut.data(), yOut.size(), yDev, yOut.size(), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG("D2H y failed. ERROR: %d\n", ret); return 4);
    }
    if (!rstdOut.empty()) {
        ret = aclrtMemcpy(rstdOut.data(), rstdOut.size(), rstdDev, rstdOut.size(), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG("D2H rstd failed. ERROR: %d\n", ret); return 4);
    }
    if (!WriteAllBytes(yBin, yOut)) { LOG("write y bin failed\n"); return 5; }
    if (!WriteAllBytes(rstdBin, rstdOut)) { LOG("write rstd bin failed\n"); return 5; }
    LOG("[driver] OK: wrote y(%zuB) rstd(%zuB)\n", yOut.size(), rstdOut.size());

    aclDestroyTensor(x);
    aclDestroyTensor(gamma);
    aclDestroyTensor(y);
    aclDestroyTensor(rstd);
    aclrtFree(xDev);
    aclrtFree(gammaDev);
    aclrtFree(yDev);
    aclrtFree(rstdDev);
    if (workspaceSize > 0) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
