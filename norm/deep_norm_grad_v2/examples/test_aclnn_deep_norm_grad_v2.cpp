/* test_aclnn_deep_norm_grad_v2.cpp — Phase 7c device driver（aclnn 两段式上板）
 *
 * 用法：  test_aclnn_deep_norm_grad_v2 <case_dir>
 *   <case_dir>/manifest.txt 描述本 case（dtype / rank / 各 tensor shape）；
 *   输入 bin：dy.bin x.bin gx.bin gamma.bin mean.bin rstd.bin（dy/x/gx/gamma 按 dtype，mean/rstd fp32）；
 *   alpha 在 manifest。
 *   运行后写出：dx.out.bin dgx.out.bin（按 dtype）、dbeta.out.bin dgamma.out.bin（fp32）。
 *   stdout 打印返回码与 case tag（path-tag 由 Python 侧按 tiling 预测，C++ 仅打印实走 dtype/shape + rc）。
 *
 * autogen aclnn_deep_norm_grad_v2.cpp 一并编入；走 nnopbase dispatch（非 ACLNN_WITH_BINARY），
 *   kernel 二进制由 ASCEND_CUSTOM_OPP_PATH 指向的 vendor 树在 device 加载。
 */
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include "acl/acl.h"
#include "aclnn_deep_norm_grad_v2.h"

#define CHECK_RET(cond, expr)                                                          \
    do { if (!(cond)) { expr; } } while (0)

static int64_t ShapeSize(const std::vector<int64_t>& s) {
    int64_t n = 1; for (auto d : s) n *= d; return n;
}

static std::vector<char> ReadFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); return {}; }
    std::streamsize sz = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<char> buf(sz < 0 ? 0 : static_cast<size_t>(sz));
    if (sz > 0) f.read(buf.data(), sz);
    return buf;
}

static void WriteFile(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}

// 从 host bin 创建 device aclTensor（连续 ND）。dtypeBytes 用于 malloc/拷贝长度。
static int MakeTensor(const std::vector<char>& host, const std::vector<int64_t>& shape,
                      aclDataType dt, void** devAddr, aclTensor** out) {
    int64_t n = ShapeSize(shape);
    size_t bytes = host.size();
    if (bytes == 0 && n > 0) { /* empty tensor allowed when n==0 */ }
    auto ret = aclrtMalloc(devAddr, bytes == 0 ? 32 : bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, fprintf(stderr, "aclrtMalloc fail %d\n", ret); return ret);
    if (bytes > 0) {
        ret = aclrtMemcpy(*devAddr, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, fprintf(stderr, "memcpy h2d fail %d\n", ret); return ret);
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = (int)shape.size() - 2; i >= 0; --i) strides[i] = shape[i + 1] * strides[i + 1];
    *out = aclCreateTensor(shape.data(), shape.size(), dt, strides.data(), 0,
                           aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *devAddr);
    return 0;
}

static aclDataType ParseDtype(const std::string& s) {
    if (s == "fp32") return ACL_FLOAT;
    if (s == "fp16") return ACL_FLOAT16;
    if (s == "bf16") return ACL_BF16;
    return ACL_FLOAT;
}
static int DtypeBytes(aclDataType dt) { return dt == ACL_FLOAT ? 4 : 2; }

struct Manifest {
    std::string dtype;
    double alpha = 0.0;
    std::vector<int64_t> xshape, gshape, pshape;  // x.shape(=dy/gx), gamma.shape(M), mean/rstd.shape(P)
};

static std::vector<int64_t> ParseShape(const std::string& v) {
    std::vector<int64_t> r;
    std::stringstream ss(v); std::string tok;
    while (std::getline(ss, tok, ',')) { if (!tok.empty()) r.push_back(std::stoll(tok)); }
    return r;
}

static Manifest ParseManifest(const std::string& path) {
    Manifest m;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq), v = line.substr(eq + 1);
        if (k == "dtype") m.dtype = v;
        else if (k == "alpha") m.alpha = std::stod(v);
        else if (k == "xshape") m.xshape = ParseShape(v);
        else if (k == "gshape") m.gshape = ParseShape(v);
        else if (k == "pshape") m.pshape = ParseShape(v);
    }
    return m;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <case_dir>\n", argv[0]); return 2; }
    std::string dir = argv[1];
    Manifest m = ParseManifest(dir + "/manifest.txt");
    aclDataType dt = ParseDtype(m.dtype);

    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, fprintf(stderr, "aclInit %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, fprintf(stderr, "setDevice %d\n", ret); return ret);
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, fprintf(stderr, "createStream %d\n", ret); return ret);

    // 输入 tensors
    aclTensor *dy=nullptr,*x=nullptr,*gx=nullptr,*gamma=nullptr,*mean=nullptr,*rstd=nullptr;
    void *dyD=nullptr,*xD=nullptr,*gxD=nullptr,*gammaD=nullptr,*meanD=nullptr,*rstdD=nullptr;
    MakeTensor(ReadFile(dir+"/dy.bin"),    m.xshape, dt,        &dyD,    &dy);
    MakeTensor(ReadFile(dir+"/x.bin"),     m.xshape, dt,        &xD,     &x);
    MakeTensor(ReadFile(dir+"/gx.bin"),    m.xshape, dt,        &gxD,    &gx);
    MakeTensor(ReadFile(dir+"/gamma.bin"), m.gshape, dt,        &gammaD, &gamma);
    MakeTensor(ReadFile(dir+"/mean.bin"),  m.pshape, ACL_FLOAT, &meanD,  &mean);
    MakeTensor(ReadFile(dir+"/rstd.bin"),  m.pshape, ACL_FLOAT, &rstdD,  &rstd);

    // 输出 tensors（dx/dgx 按 dtype；dbeta/dgamma fp32）
    int64_t nX = ShapeSize(m.xshape), nG = ShapeSize(m.gshape);
    std::vector<char> dxH(nX * DtypeBytes(dt)), dgxH(nX * DtypeBytes(dt));
    std::vector<char> dbetaH(nG * 4), dgammaH(nG * 4);
    aclTensor *dx=nullptr,*dgx=nullptr,*dbeta=nullptr,*dgamma=nullptr;
    void *dxD=nullptr,*dgxD=nullptr,*dbetaD=nullptr,*dgammaD=nullptr;
    MakeTensor(dxH,     m.xshape, dt,        &dxD,     &dx);
    MakeTensor(dgxH,    m.xshape, dt,        &dgxD,    &dgx);
    MakeTensor(dbetaH,  m.gshape, ACL_FLOAT, &dbetaD,  &dbeta);
    MakeTensor(dgammaH, m.gshape, ACL_FLOAT, &dgammaD, &dgamma);

    // 两段式调用
    uint64_t wsSize = 0; aclOpExecutor* exec = nullptr;
    ret = aclnnDeepNormGradV2GetWorkspaceSize(dy, x, gx, gamma, mean, rstd, m.alpha,
                                                dx, dgx, dbeta, dgamma, &wsSize, &exec);
    if (ret != ACL_SUCCESS) {
        const char* em = aclGetRecentErrMsg();
        fprintf(stderr, "GetWorkspaceSize FAIL rc=%d msg=%s\n", ret, em ? em : "(null)");
        printf("RESULT rc=%d stage=getws\n", ret);
        return ret;
    }
    void* wsAddr = nullptr;
    if (wsSize > 0) {
        ret = aclrtMalloc(&wsAddr, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, fprintf(stderr, "malloc ws %d\n", ret); return ret);
    }
    ret = aclnnDeepNormGradV2(wsAddr, wsSize, exec, stream);
    if (ret != ACL_SUCCESS) {
        const char* em = aclGetRecentErrMsg();
        fprintf(stderr, "aclnnDeepNormGradV2 FAIL rc=%d msg=%s\n", ret, em ? em : "(null)");
        printf("RESULT rc=%d stage=run\n", ret);
        return ret;
    }
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        const char* em = aclGetRecentErrMsg();
        fprintf(stderr, "sync FAIL rc=%d msg=%s\n", ret, em ? em : "(null)");
        printf("RESULT rc=%d stage=sync\n", ret);
        return ret;
    }

    // 拷回 4 输出并落盘
    if (nX > 0) {
        aclrtMemcpy(dxH.data(),  dxH.size(),  dxD,  nX*DtypeBytes(dt), ACL_MEMCPY_DEVICE_TO_HOST);
        aclrtMemcpy(dgxH.data(), dgxH.size(), dgxD, nX*DtypeBytes(dt), ACL_MEMCPY_DEVICE_TO_HOST);
    }
    if (nG > 0) {
        aclrtMemcpy(dbetaH.data(),  dbetaH.size(),  dbetaD,  nG*4, ACL_MEMCPY_DEVICE_TO_HOST);
        aclrtMemcpy(dgammaH.data(), dgammaH.size(), dgammaD, nG*4, ACL_MEMCPY_DEVICE_TO_HOST);
    }
    WriteFile(dir+"/dx.out.bin",     dxH.data(),     dxH.size());
    WriteFile(dir+"/dgx.out.bin",    dgxH.data(),    dgxH.size());
    WriteFile(dir+"/dbeta.out.bin",  dbetaH.data(),  dbetaH.size());
    WriteFile(dir+"/dgamma.out.bin", dgammaH.data(), dgammaH.size());

    printf("RESULT rc=0 dtype=%s nX=%ld nG=%ld\n", m.dtype.c_str(), (long)nX, (long)nG);

    // 清理
    aclDestroyTensor(dy); aclDestroyTensor(x); aclDestroyTensor(gx); aclDestroyTensor(gamma);
    aclDestroyTensor(mean); aclDestroyTensor(rstd);
    aclDestroyTensor(dx); aclDestroyTensor(dgx); aclDestroyTensor(dbeta); aclDestroyTensor(dgamma);
    aclrtFree(dyD); aclrtFree(xD); aclrtFree(gxD); aclrtFree(gammaD); aclrtFree(meanD); aclrtFree(rstdD);
    aclrtFree(dxD); aclrtFree(dgxD); aclrtFree(dbetaD); aclrtFree(dgammaD);
    if (wsSize > 0) aclrtFree(wsAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
