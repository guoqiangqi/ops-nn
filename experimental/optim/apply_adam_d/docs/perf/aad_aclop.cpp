// ApplyAdamD single-op (aclop dynamic) NPU perf/probe harness.
// Times the DEPLOYED ApplyAdamD operator end-to-end (host tiling + dispatch + AI Core kernel)
// via aclopCompileAndExecuteV2(ACL_ENGINE_SYS, ACL_COMPILE_SYS) -> uses prebuilt OPP binary.
// Dispatch target (custom_nn vendor vs builtin ops_legacy) is chosen by ASCEND_CUSTOM_OPP_PATH.
//
// argv: <mode probe|perf> <dtypeCode 0=fp16 1=bf16 2=fp32> <nesterov 0|1> <n> <warmup> <iters>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "acl/acl_op_compiler.h"

#define CK(expr) do { aclError _r = (expr); if (_r != ACL_SUCCESS) { \
    printf("[ERR] %s ret=%d  %s\n", #expr, (int)_r, aclGetRecentErrMsg()); return -1; } } while (0)

static aclDataType DT(int c) { return c == 0 ? ACL_FLOAT16 : (c == 1 ? ACL_BF16 : ACL_FLOAT); }
static size_t DSZ(int c) { return c == 2 ? 4 : 2; }

// ---- minimal half / bf16 host encode (from fp32) ----
static uint16_t f2half(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 0x1f) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | (exp << 10) | (man >> 13));
}
static uint16_t f2bf16(float f) { uint32_t x; memcpy(&x, &f, 4); return (uint16_t)(x >> 16); }
static float half2f(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t man = h & 0x3ffu;
    uint32_t out;
    if (exp == 0) { out = sign; }
    else if (exp == 0x1f) { out = sign | 0x7f800000u | (man << 13); }
    else { out = sign | ((exp - 15 + 127) << 23) | (man << 13); }
    float f; memcpy(&f, &out, 4); return f;
}
static float bf162f(uint16_t b) { uint32_t x = ((uint32_t)b) << 16; float f; memcpy(&f, &x, 4); return f; }

static void encode(int c, float v, void* dst, size_t idx) {
    if (c == 2) ((float*)dst)[idx] = v;
    else if (c == 0) ((uint16_t*)dst)[idx] = f2half(v);
    else ((uint16_t*)dst)[idx] = f2bf16(v);
}
static float decode(int c, const void* src, size_t idx) {
    if (c == 2) return ((const float*)src)[idx];
    if (c == 0) return half2f(((const uint16_t*)src)[idx]);
    return bf162f(((const uint16_t*)src)[idx]);
}

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "probe";
    int dtc = argc > 2 ? atoi(argv[2]) : 2;
    int nes = argc > 3 ? atoi(argv[3]) : 0;
    int64_t n = argc > 4 ? atoll(argv[4]) : 1024;
    int warmup = argc > 5 ? atoi(argv[5]) : 20;
    int iters = argc > 6 ? atoi(argv[6]) : 100;
    aclDataType dt = DT(dtc);
    size_t esz = DSZ(dtc);

    CK(aclInit(nullptr));
    CK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CK(aclrtCreateStream(&stream));

    // scalar Adam params (valid math, no div-by-zero / NaN)
    const float B1P = 0.9f, B2P = 0.999f, LR = 0.001f, B1 = 0.9f, B2 = 0.999f, EPS = 1e-7f;

    size_t tBytes = (size_t)n * esz;
    // host buffers
    std::vector<uint8_t> hVar(tBytes), hM(tBytes), hV(tBytes), hGrad(tBytes);
    for (int64_t i = 0; i < n; ++i) {
        encode(dtc, 0.5f + 0.001f * (float)(i % 97), hVar.data(), i);
        encode(dtc, 0.1f + 0.0005f * (float)(i % 53), hM.data(), i);
        encode(dtc, 0.2f + 0.0003f * (float)(i % 31), hV.data(), i);   // >= 0
        encode(dtc, -0.05f + 0.0007f * (float)(i % 41), hGrad.data(), i);
    }
    uint8_t sB1P[8]={0}, sB2P[8]={0}, sLR[8]={0}, sB1[8]={0}, sB2[8]={0}, sEPS[8]={0};
    encode(dtc, B1P, sB1P, 0); encode(dtc, B2P, sB2P, 0); encode(dtc, LR, sLR, 0);
    encode(dtc, B1, sB1, 0); encode(dtc, B2, sB2, 0); encode(dtc, EPS, sEPS, 0);

    // device buffers (var/m/v are ref in+out: reuse same addr)
    void *dVar, *dM, *dV, *dGrad, *dB1P, *dB2P, *dLR, *dB1, *dB2, *dEPS;
    CK(aclrtMalloc(&dVar, tBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclrtMalloc(&dM, tBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclrtMalloc(&dV, tBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclrtMalloc(&dGrad, tBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclrtMalloc(&dB1P, esz, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclrtMalloc(&dB2P, esz, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclrtMalloc(&dLR, esz, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclrtMalloc(&dB1, esz, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclrtMalloc(&dB2, esz, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclrtMalloc(&dEPS, esz, ACL_MEM_MALLOC_HUGE_FIRST));
    auto H2D = [&](void* d, void* h, size_t b){ return aclrtMemcpy(d, b, h, b, ACL_MEMCPY_HOST_TO_DEVICE); };
    CK(H2D(dVar, hVar.data(), tBytes)); CK(H2D(dM, hM.data(), tBytes));
    CK(H2D(dV, hV.data(), tBytes)); CK(H2D(dGrad, hGrad.data(), tBytes));
    CK(H2D(dB1P, sB1P, esz)); CK(H2D(dB2P, sB2P, esz)); CK(H2D(dLR, sLR, esz));
    CK(H2D(dB1, sB1, esz)); CK(H2D(dB2, sB2, esz)); CK(H2D(dEPS, sEPS, esz));

    int64_t tdims[1] = { n };
    int64_t sdims[1] = { 1 };
    auto mkT = [&](int64_t* dims, int nd){ return aclCreateTensorDesc(dt, nd, dims, ACL_FORMAT_ND); };
    aclTensorDesc* inDesc[10] = {
        mkT(tdims,1), mkT(tdims,1), mkT(tdims,1),
        mkT(sdims,1), mkT(sdims,1), mkT(sdims,1), mkT(sdims,1), mkT(sdims,1), mkT(sdims,1),
        mkT(tdims,1) };
    aclDataBuffer* inBuf[10] = {
        aclCreateDataBuffer(dVar, tBytes), aclCreateDataBuffer(dM, tBytes), aclCreateDataBuffer(dV, tBytes),
        aclCreateDataBuffer(dB1P, esz), aclCreateDataBuffer(dB2P, esz), aclCreateDataBuffer(dLR, esz),
        aclCreateDataBuffer(dB1, esz), aclCreateDataBuffer(dB2, esz), aclCreateDataBuffer(dEPS, esz),
        aclCreateDataBuffer(dGrad, tBytes) };
    aclTensorDesc* outDesc[3] = { mkT(tdims,1), mkT(tdims,1), mkT(tdims,1) };
    aclDataBuffer* outBuf[3] = {
        aclCreateDataBuffer(dVar, tBytes), aclCreateDataBuffer(dM, tBytes), aclCreateDataBuffer(dV, tBytes) };

    aclopAttr* attr = aclopCreateAttr();
    CK(aclopSetAttrBool(attr, "use_locking", 0));
    CK(aclopSetAttrBool(attr, "use_nesterov", (uint8_t)nes));

    auto runOnce = [&]() -> aclError {
        return aclopCompileAndExecuteV2("ApplyAdamD", 10, inDesc, inBuf, 3, outDesc, outBuf,
                                        attr, ACL_ENGINE_SYS, ACL_COMPILE_SYS, nullptr, stream);
    };

    // first execution (also forces binary load / tiling)
    aclError r = runOnce();
    if (r != ACL_SUCCESS) {
        printf("[FAIL] aclopCompileAndExecuteV2 ret=%d msg=%s\n", (int)r, aclGetRecentErrMsg());
        return 2;
    }
    CK(aclrtSynchronizeStream(stream));

    if (mode == "probe") {
        // Full-tensor multi-core correctness check: verify EVERY element of all 3 outputs
        // (var/m/v) vs fp32-internal CPU golden. This exercises the deployed host tiling's
        // multi-core split end-to-end (every core's slice, incl. inter-core boundaries).
        std::vector<uint8_t> oVar(tBytes), oM(tBytes), oV(tBytes);
        CK(aclrtMemcpy(oVar.data(), tBytes, dVar, tBytes, ACL_MEMCPY_DEVICE_TO_HOST));
        CK(aclrtMemcpy(oM.data(), tBytes, dM, tBytes, ACL_MEMCPY_DEVICE_TO_HOST));
        CK(aclrtMemcpy(oV.data(), tBytes, dV, tBytes, ACL_MEMCPY_DEVICE_TO_HOST));
        const float lr_t = LR * std::sqrt(1.0f - B2P) / (1.0f - B1P);
        // per-dtype spec tolerance (max_relative): fp32=1.22e-4 fp16=9.77e-4 bf16=7.81e-3
        const float rtol = (dtc == 2) ? 1.220703125e-04f : (dtc == 0 ? 9.765625e-04f : 7.8125e-03f);
        const float atol = rtol;
        double maxRelVar = 0.0, maxRelM = 0.0, maxRelV = 0.0;
        int64_t nbad = 0;
        for (int64_t i = 0; i < n; ++i) {
            float var_i = decode(dtc, hVar.data(), i), m_i = decode(dtc, hM.data(), i);
            float v_i = decode(dtc, hV.data(), i), g_i = decode(dtc, hGrad.data(), i);
            float mnew = B1 * m_i + (1 - B1) * g_i;
            float vnew = B2 * v_i + (1 - B2) * (g_i * g_i);
            float num = nes ? (mnew * B1 + (1 - B1) * g_i) : mnew;
            float gVar = var_i - lr_t * num / (EPS + std::sqrt(vnew));
            float gotVar = decode(dtc, oVar.data(), i);
            float gotM = decode(dtc, oM.data(), i);
            float gotV = decode(dtc, oV.data(), i);
            auto chk = [&](float got, float gold, double& mx) -> bool {
                double ad = std::fabs((double)got - (double)gold);
                double rel = ad / (std::fabs((double)gold) + 1e-7);
                if (rel > mx) mx = rel;
                return ad <= (double)atol + (double)rtol * std::fabs((double)gold);
            };
            bool okv = chk(gotVar, gVar, maxRelVar);
            bool okm = chk(gotM, mnew, maxRelM);
            bool okvv = chk(gotV, vnew, maxRelV);
            if (!(okv && okm && okvv)) { if (nbad < 5) printf("[PROBE] bad i=%ld var %.6g/%.6g m %.6g/%.6g v %.6g/%.6g\n", (long)i, gotVar, gVar, gotM, mnew, gotV, vnew); nbad++; }
        }
        printf("[PROBE] dt=%d nes=%d n=%ld  maxRel var=%.3e m=%.3e v=%.3e  rtol=%.3e  bad=%ld\n",
               dtc, nes, (long)n, maxRelVar, maxRelM, maxRelV, rtol, (long)nbad);
        if (nbad == 0) printf("[PROBE] OK: ApplyAdamD all %ld elems within spec tol on NPU (multi-core).\n", (long)n);
        else { printf("[PROBE] FAIL: %ld elems out of tol.\n", (long)nbad); return 3; }
    } else {
        for (int i = 0; i < warmup; ++i) { runOnce(); }
        CK(aclrtSynchronizeStream(stream));
        aclrtEvent ev0, ev1;
        CK(aclrtCreateEvent(&ev0)); CK(aclrtCreateEvent(&ev1));
        CK(aclrtRecordEvent(ev0, stream));
        for (int i = 0; i < iters; ++i) { runOnce(); }
        CK(aclrtRecordEvent(ev1, stream));
        CK(aclrtSynchronizeStream(stream));
        float ms = 0.0f;
        CK(aclrtEventElapsedTime(&ms, ev0, ev1));
        double avg_us = (double)ms * 1000.0 / (double)iters;
        printf("AVG_US=%.4f dt=%d nes=%d n=%ld warmup=%d iters=%d\n",
               avg_us, dtc, nes, (long)n, warmup, iters);
        aclrtDestroyEvent(ev0); aclrtDestroyEvent(ev1);
    }

    aclopDestroyAttr(attr);
    for (int i = 0; i < 10; ++i) { aclDestroyDataBuffer(inBuf[i]); aclDestroyTensorDesc(inDesc[i]); }
    for (int i = 0; i < 3; ++i) { aclDestroyDataBuffer(outBuf[i]); aclDestroyTensorDesc(outDesc[i]); }
    aclrtFree(dVar); aclrtFree(dM); aclrtFree(dV); aclrtFree(dGrad);
    aclrtFree(dB1P); aclrtFree(dB2P); aclrtFree(dLR); aclrtFree(dB1); aclrtFree(dB2); aclrtFree(dEPS);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
