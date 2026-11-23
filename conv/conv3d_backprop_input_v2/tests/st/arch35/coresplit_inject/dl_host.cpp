// Test-only direct-launch host for the core-K split injection set (2.1 v1.8 §5.5).
//
// Loads a *prebuilt* operator kernel binary (.o from the custom package), launches it
// with blockDim = usedCore and an explicitly allocated workspace of
// align512(wspOffset + wspK) + guard.  Inputs/tiling/output bins are fixed files, so
// repeated launches are byte-comparable.  The tiling blob comes from patch_tiling.py.
//
// NOTE: for MIX kernels the public aclrtBinary* API may only expose the single-core
// entry; the product runtime schedules the AIC/AIV pair.  run_inject.sh records the
// observed capability and falls back to reporting the blocker when the AIC/AIV pair
// cannot be launched through this API.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "acl/acl.h"

static std::vector<uint8_t> Read(const std::string& p, size_t n) {
    std::vector<uint8_t> b(n);
    std::ifstream f(p, std::ios::binary);
    if (!f) { printf("open fail %s\n", p.c_str()); exit(2); }
    f.read(reinterpret_cast<char*>(b.data()), (std::streamsize)n);
    if ((size_t)f.gcount() != n) { printf("short read %s\n", p.c_str()); exit(2); }
    return b;
}
static void Write(const std::string& p, const void* d, size_t n) {
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(d), (std::streamsize)n);
}

int main(int argc, char** argv) {
    std::string dir, id = "case", tiling, prefix, bin, kern;
    size_t yB = 0, fB = 0, dyB = 0, wspB = 0, guard = 4096;
    uint32_t blockDim = 36, launch = 1, dynUbuf = 196608, schem = 1, device = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i]; auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "--input-dir") dir = nx();
        else if (a == "--case-id") id = nx();
        else if (a == "--tiling") tiling = nx();
        else if (a == "--out-prefix") prefix = nx();
        else if (a == "--bin") bin = nx();
        else if (a == "--kernel") kern = nx();
        else if (a == "--y-bytes") yB = std::stoull(nx());
        else if (a == "--filter-bytes") fB = std::stoull(nx());
        else if (a == "--dy-bytes") dyB = std::stoull(nx());
        else if (a == "--wsp-bytes") wspB = std::stoull(nx());
        else if (a == "--guard-bytes") guard = std::stoull(nx());
        else if (a == "--block-dim") blockDim = (uint32_t)std::stoul(nx());
        else if (a == "--launch") launch = (uint32_t)std::stoul(nx());
        else if (a == "--dyn-ubuf") dynUbuf = (uint32_t)std::stoul(nx());
        else if (a == "--schem-mode") schem = (uint32_t)std::stoul(nx());
        else if (a == "--device") device = (uint32_t)std::stoul(nx());
    }
    if (dir.empty() || prefix.empty() || tiling.empty() || bin.empty() || kern.empty()) {
        printf("bad args\n"); return 2;
    }
    auto tH = Read(tiling, 304);
    if (tH[280] != 0 && tH[280] != 1) {
        printf("[dl] unexpected tiling enable byte280=%u\n", tH[280]); return 2;
    }
    auto isH = Read(dir + "/" + id + "_input_size.bin", 20);
    auto fH = Read(dir + "/" + id + "_filter.bin", fB);
    auto dyH = Read(dir + "/" + id + "_out_backprop.bin", dyB);

    aclInit(nullptr); aclrtSetDevice((int32_t)device);
    aclrtStream stream = nullptr; aclrtCreateStream(&stream);
    aclrtBinHandle bh = nullptr;
    aclError rc = aclrtBinaryLoadFromFile(bin.c_str(), nullptr, &bh);
    printf("[dl] binary load rc=%d\n", (int)rc);
    if (rc != ACL_SUCCESS) return 1;
    aclrtFuncHandle fn = nullptr;
    rc = aclrtBinaryGetFunction(bh, kern.c_str(), &fn);
    printf("[dl] get function %s rc=%d\n", kern.c_str(), (int)rc);
    if (rc != ACL_SUCCESS) return 1;

    uint8_t *dIs, *dF, *dDy, *dY, *dT, *dW;
    aclrtMalloc((void**)&dIs, isH.size(), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&dF, fH.size(), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&dDy, dyH.size(), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&dY, yB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&dT, 304, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&dW, wspB + guard, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dIs, isH.size(), isH.data(), isH.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dF, fH.size(), fH.data(), fH.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dDy, dyH.size(), dyH.data(), dyH.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dT, 304, tH.data(), 304, ACL_MEMCPY_HOST_TO_DEVICE);

    void* args[6] = {dIs, dF, dDy, dY, dW, dT};
    aclrtLaunchKernelAttr attrs[2];
    attrs[0].id = ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE;
    attrs[0].value.schemMode = (uint8_t)schem;
    attrs[1].id = ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE;
    attrs[1].value.dynUBufSize = dynUbuf;
    aclrtLaunchKernelCfg cfg{attrs, 2};

    for (uint32_t i = 1; i <= launch; ++i) {
        aclrtMemset(dY, yB, 0x7F, yB);
        aclrtMemset(dW, wspB + guard, 0x7F, wspB + guard);
        rc = aclrtLaunchKernelWithHostArgs(fn, blockDim, stream, &cfg, args, sizeof(args), nullptr, 0);
        if (rc != ACL_SUCCESS) { printf("[dl] launch rc=%d\n", (int)rc); return 1; }
        rc = aclrtSynchronizeStream(stream);
        if (rc != ACL_SUCCESS) { printf("[dl] sync rc=%d\n", (int)rc); return 1; }
        std::vector<uint8_t> yH(yB);
        aclrtMemcpy(yH.data(), yB, dY, yB, ACL_MEMCPY_DEVICE_TO_HOST);
        Write(prefix + "_" + std::to_string(i) + ".bin", yH.data(), yB);
        printf("[dl] %s launch#%u blockDim=%u wsp=%zu -> %s\n", id.c_str(), i, blockDim, wspB,
               (prefix + "_" + std::to_string(i) + ".bin").c_str());
    }
    std::vector<uint8_t> gH(guard);
    aclrtMemcpy(gH.data(), guard, dW + wspB, guard, ACL_MEMCPY_DEVICE_TO_HOST);
    Write(prefix + "_guard.bin", gH.data(), guard);
    return 0;
}
