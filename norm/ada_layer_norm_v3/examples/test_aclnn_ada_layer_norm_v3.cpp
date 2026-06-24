/* test_aclnn_ada_layer_norm_v3.cpp — ada_layer_norm_v3 aclnn 上板驱动（Phase 7c developer）
 *
 * 数据驱动：从命令行接收单个 case 描述 + 输入 bin 目录，把 device dtype 输入 bin 直接搬到
 * NPU，调 aclnn 两段式，把 device 输出 bin 写回（device dtype），由 Python compare.py 与
 * fp64 golden 比对。golden 与 kernel 输出物理隔离（本驱动不含任何 golden 逻辑）。
 *
 * ⚠ OpDef / autogen aclnn 入参序（单一真值源，build/autogen/aclnn_ada_layer_norm_v3.h）：
 *   aclnnAdaLayerNormV3GetWorkspaceSize(
 *       x, weightOptional, biasOptional, scale, shift, epsilon(double), out, &ws, &exec)
 *   weightOptional/biasOptional 缺省传 nullptr（host InferShape 据空指针注入 1/0）。
 *
 * Shape 约定（host BuildAxisFromX）：x=[...,S,H]，H=末轴，S=倒数第二轴，B=前缀折叠。
 *   scale/shift=[...,1,H]（S 维广播，flat B*H 元素）。
 *
 * 用法（单 case）：
 *   test_aclnn ada <name> <acl_dtype> <bin_dir> <out_dir> <eps> \
 *       <has_w> <has_b> <x_shape:d0,d1,..> <ss_shape:e0,e1,..>
 */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn_ada_layer_norm_v3.h"

#define CHECK_RET(cond, expr)                                              \
    do {                                                                   \
        if (!(cond)) {                                                     \
            expr;                                                          \
        }                                                                  \
    } while (0)

#define LOGP(fmt, ...) printf(fmt, ##__VA_ARGS__)

static int64_t ShapeSize(const std::vector<int64_t>& s)
{
    int64_t n = 1;
    for (auto d : s) n *= d;
    return n;
}

static std::vector<int64_t> ParseShape(const char* s)
{
    std::vector<int64_t> v;
    const char* p = s;
    while (*p) {
        v.push_back(strtoll(p, nullptr, 10));
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
    }
    return v;
}

static size_t ElemSize(aclDataType dt)
{
    switch (dt) {
        case ACL_FLOAT: return 4;
        case ACL_FLOAT16: return 2;
        case ACL_BF16: return 2;
        default: return 0;
    }
}

// 读 raw device-dtype bin 到 host 字节缓冲
static bool ReadBin(const std::string& path, std::vector<uint8_t>& buf, size_t bytes)
{
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        LOGP("[driver] cannot open input bin: %s\n", path.c_str());
        return false;
    }
    buf.resize(bytes);
    size_t got = fread(buf.data(), 1, bytes, f);
    fclose(f);
    if (got != bytes) {
        LOGP("[driver] short read %s: got %zu need %zu\n", path.c_str(), got, bytes);
        return false;
    }
    return true;
}

static int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOGP("aclInit failed %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOGP("aclrtSetDevice failed %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOGP("aclrtCreateStream failed %d\n", ret); return ret);
    return 0;
}

// 把 host 字节缓冲搬到 device，创建 aclTensor（连续 strides）
static int MakeTensor(const std::vector<uint8_t>& host, const std::vector<int64_t>& shape,
                      aclDataType dt, void** devAddr, aclTensor** tensor)
{
    size_t bytes = host.size();
    auto ret = aclrtMalloc(devAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOGP("aclrtMalloc failed %d\n", ret); return ret);
    ret = aclrtMemcpy(*devAddr, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOGP("aclrtMemcpy H2D failed %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = (int64_t)shape.size() - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dt, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *devAddr);
    CHECK_RET(*tensor != nullptr, LOGP("aclCreateTensor failed\n"); return -1);
    return 0;
}

int main(int argc, char** argv)
{
    // argv: prog <name> <acl_dtype> <bin_dir> <out_dir> <eps> <has_w> <has_b> <x_shape> <ss_shape>
    if (argc < 10) {
        LOGP("usage: %s <name> <acl_dtype> <bin_dir> <out_dir> <eps> <has_w> <has_b> <x_shape> <ss_shape>\n",
             argv[0]);
        return 2;
    }
    std::string name = argv[1];
    aclDataType dt = (aclDataType)atoi(argv[2]);
    std::string binDir = argv[3];
    std::string outDir = argv[4];
    double eps = atof(argv[5]);
    bool hasW = atoi(argv[6]) != 0;
    bool hasB = atoi(argv[7]) != 0;
    std::vector<int64_t> xShape = ParseShape(argv[8]);
    std::vector<int64_t> ssShape = ParseShape(argv[9]);

    size_t esz = ElemSize(dt);
    if (esz == 0) {
        LOGP("[driver] bad acl_dtype %d\n", (int)dt);
        return 2;
    }

    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOGP("Init failed\n"); return ret);

    int64_t nX = ShapeSize(xShape);
    int64_t nSS = ShapeSize(ssShape);
    int64_t H = xShape.back();

    auto binPath = [&](const char* suf) { return binDir + "/" + name + "." + suf; };

    // ── 读输入 bin（device dtype 字节）──
    std::vector<uint8_t> xH, scaleH, shiftH, weightH, biasH;
    if (!ReadBin(binPath("x.bin"), xH, nX * esz)) return 3;
    if (!ReadBin(binPath("scale.bin"), scaleH, nSS * esz)) return 3;
    if (!ReadBin(binPath("shift.bin"), shiftH, nSS * esz)) return 3;
    if (hasW && !ReadBin(binPath("weight.bin"), weightH, H * esz)) return 3;
    if (hasB && !ReadBin(binPath("bias.bin"), biasH, H * esz)) return 3;

    // ── 建 device tensor（OpDef 序：x, weight, bias, scale, shift, out）──
    void *xD = nullptr, *scaleD = nullptr, *shiftD = nullptr, *weightD = nullptr, *biasD = nullptr, *outD = nullptr;
    aclTensor *x = nullptr, *scale = nullptr, *shift = nullptr, *weight = nullptr, *bias = nullptr, *out = nullptr;

    if (MakeTensor(xH, xShape, dt, &xD, &x) != 0) return 4;
    if (MakeTensor(scaleH, ssShape, dt, &scaleD, &scale) != 0) return 4;
    if (MakeTensor(shiftH, ssShape, dt, &shiftD, &shift) != 0) return 4;
    if (hasW) {
        std::vector<int64_t> wShape = {H};
        if (MakeTensor(weightH, wShape, dt, &weightD, &weight) != 0) return 4;
    }
    if (hasB) {
        std::vector<int64_t> bShape = {H};
        if (MakeTensor(biasH, bShape, dt, &biasD, &bias) != 0) return 4;
    }
    // out（device dtype，shape == x）
    std::vector<uint8_t> outZero(nX * esz, 0);
    if (MakeTensor(outZero, xShape, dt, &outD, &out) != 0) return 4;

    // ── aclnn 两段式（autogen 原型入参序）──
    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    ret = aclnnAdaLayerNormV3GetWorkspaceSize(x, weight, bias, scale, shift, eps, out, &wsSize, &exec);
    if (ret != ACL_SUCCESS) {
        const char* em = aclGetRecentErrMsg();
        LOGP("[case %s] GetWorkspaceSize FAILED ret=%d msg=%s\n", name.c_str(), ret, em ? em : "(null)");
        return 5;
    }
    void* wsAddr = nullptr;
    if (wsSize > 0) {
        ret = aclrtMalloc(&wsAddr, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOGP("ws malloc failed %d\n", ret); return 5);
    }
    ret = aclnnAdaLayerNormV3(wsAddr, wsSize, exec, stream);
    if (ret != ACL_SUCCESS) {
        const char* em = aclGetRecentErrMsg();
        LOGP("[case %s] aclnnAdaLayerNormV3 FAILED ret=%d msg=%s\n", name.c_str(), ret, em ? em : "(null)");
        return 6;
    }
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        const char* em = aclGetRecentErrMsg();
        LOGP("[case %s] SynchronizeStream FAILED ret=%d msg=%s\n", name.c_str(), ret, em ? em : "(null)");
        return 7;
    }

    // ── device 输出 → host → 写 kernel bin ──
    std::vector<uint8_t> outH(nX * esz, 0);
    ret = aclrtMemcpy(outH.data(), outH.size(), outD, nX * esz, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOGP("D2H failed %d\n", ret); return 8);

    std::string outBin = outDir + "/" + name + ".kernel.bin";
    FILE* fo = fopen(outBin.c_str(), "wb");
    CHECK_RET(fo != nullptr, LOGP("cannot write %s\n", outBin.c_str()); return 9);
    fwrite(outH.data(), 1, outH.size(), fo);
    fclose(fo);

    // path-tag 由 Python 侧拼 shape/cores 信息打印；此处确认 aclnn 调起成功
    LOGP("[case %s] OK wrote %s (n=%ld, dtype_esz=%zu, wsSize=%lu)\n",
         name.c_str(), outBin.c_str(), (long)nX, esz, (unsigned long)wsSize);

    // ── 释放 ──
    aclDestroyTensor(x);
    aclDestroyTensor(scale);
    aclDestroyTensor(shift);
    if (weight) aclDestroyTensor(weight);
    if (bias) aclDestroyTensor(bias);
    aclDestroyTensor(out);
    aclrtFree(xD);
    aclrtFree(scaleD);
    aclrtFree(shiftD);
    if (weightD) aclrtFree(weightD);
    if (biasD) aclrtFree(biasD);
    aclrtFree(outD);
    if (wsAddr) aclrtFree(wsAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
