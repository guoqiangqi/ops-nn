// mini_flceg.cpp — 最小形状功能测试（bool mask + uint8 mask 两轮），定位库上版本失败模式
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnn_fused_linear_cross_entropy_loss_grad.h"

static uint16_t Fp16FromFloat(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFU;
    if (exp >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00U);
    if (exp <= 0) return static_cast<uint16_t>(sign);
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (m & 1U) != 0U)) m += 1U;
    if (m > 0x3FFU) { m = 0; exp += 1; if (exp >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00U); }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | m);
}

static aclTensor *Mk(const std::vector<int64_t> &shape, aclDataType dt, void *dev)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--)
        strides[i] = shape[i + 1] * strides[i + 1];
    return aclCreateTensor(shape.data(), shape.size(), dt, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), dev);
}

struct Rng {
    uint64_t s;
    Rng(uint64_t seed) : s(seed) {}
    uint64_t Next() { s += 0x9E3779B97F4A7C15ULL; uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31); }
    double U(double a, double b) { return a + (b - a) * (Next() >> 11) * (1.0 / 9007199254740992.0); }
};

static int RunOne(int64_t BT, int64_t V, int64_t H, bool memSave, bool boolMask, const char *tag,
                  aclrtStream stream)
{
    const size_t inB = BT * H * 2, wB = V * H * 2, softB = BT * V * 4, gB = BT * 4, iB = BT * 8,
                mB = BT, igB = inB, wgB = wB;
    void *gd, *in, *w, *mk, *ix, *so, *lm, *ls, *ig, *wg;
    aclrtMalloc(&gd, gB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&in, inB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&w, wB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&mk, mB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&ix, iB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&ig, igB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&wg, wgB, ACL_MEM_MALLOC_HUGE_FIRST);
    if (!memSave) aclrtMalloc(&so, softB, ACL_MEM_MALLOC_HUGE_FIRST);
    else { aclrtMalloc(&lm, gB, ACL_MEM_MALLOC_HUGE_FIRST); aclrtMalloc(&ls, gB, ACL_MEM_MALLOC_HUGE_FIRST); }

    Rng rg(12345), ri(67890), rw(13579), rs(24680);
    std::vector<float> grad(BT);
    for (auto &g : grad) g = (float)rg.U(0.5, 1.5);
    aclrtMemcpy(gd, gB, grad.data(), gB, ACL_MEMCPY_HOST_TO_DEVICE);
    std::vector<uint16_t> xv(inB / 2);
    for (auto &e : xv) e = Fp16FromFloat((float)ri.U(-0.08, 0.08));
    aclrtMemcpy(in, inB, xv.data(), inB, ACL_MEMCPY_HOST_TO_DEVICE);
    std::vector<uint16_t> wv(wB / 2);
    for (auto &e : wv) e = Fp16FromFloat((float)rw.U(-0.08, 0.08));
    aclrtMemcpy(w, wB, wv.data(), wB, ACL_MEMCPY_HOST_TO_DEVICE);
    std::vector<uint8_t> mv(BT, 0);
    aclrtMemcpy(mk, mB, mv.data(), mB, ACL_MEMCPY_HOST_TO_DEVICE);
    std::vector<int64_t> iv(BT);
    for (int64_t i = 0; i < BT; i++) iv[i] = (i * 17) % V;
    aclrtMemcpy(ix, iB, iv.data(), iB, ACL_MEMCPY_HOST_TO_DEVICE);
    if (!memSave) {
        std::vector<float> sv(softB / 4);
        for (int64_t r = 0; r < BT; r++) {
            double rowMax = -1e300, row[4096];
            for (int64_t j = 0; j < V; j++) { row[j] = rs.U(-1.0, 1.0); if (row[j] > rowMax) rowMax = row[j]; }
            double s = 0;
            for (int64_t j = 0; j < V; j++) { row[j] = std::exp(row[j] - rowMax); s += row[j]; }
            for (int64_t j = 0; j < V; j++) sv[r * V + j] = (float)(row[j] / s);
        }
        aclrtMemcpy(so, softB, sv.data(), softB, ACL_MEMCPY_HOST_TO_DEVICE);
    } else {
        const double ex2 = 0.08 * 0.08 / 3.0, sg2 = H * ex2 * ex2, sg = std::sqrt(sg2);
        const float lmv = (float)(6.0 * sg), lsv = (float)(V * std::exp(sg2 / 2.0 - 6.0 * sg));
        std::vector<float> l1(BT, lmv), l2(BT, lsv);
        aclrtMemcpy(lm, gB, l1.data(), gB, ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(ls, gB, l2.data(), gB, ACL_MEMCPY_HOST_TO_DEVICE);
    }
    aclTensor *tg = Mk({BT}, ACL_FLOAT, gd), *tin = Mk({BT, H}, ACL_FLOAT16, in),
              *tw = Mk({V, H}, ACL_FLOAT16, w),
              *tm = Mk({BT}, boolMask ? ACL_BOOL : ACL_UINT8, mk),
              *ti = Mk({BT}, ACL_INT64, ix), *tso = nullptr, *tlm = nullptr, *tls = nullptr;
    if (!memSave) tso = Mk({BT, V}, ACL_FLOAT, so);
    else { tlm = Mk({BT}, ACL_FLOAT, lm); tls = Mk({BT}, ACL_FLOAT, ls); }
    aclTensor *tig = Mk({BT, H}, ACL_FLOAT16, ig), *twg = Mk({V, H}, ACL_FLOAT16, wg);

    uint64_t cur = 0;
    aclOpExecutor *exec = nullptr;
    aclnnStatus st = aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize(
        tg, tin, tw, tm, ti, 0.0f, tlm, tls, tso, tig, twg, &cur, &exec);
    if (st != 0 || exec == nullptr) { printf("[mini][%s] GWS FAILED ret=%d\n", tag, (int)st); return 1; }
    void *ws = nullptr;
    if (cur > 0) aclrtMalloc(&ws, cur, ACL_MEM_MALLOC_HUGE_FIRST);
    st = aclnnFusedLinearCrossEntropyLossGrad(ws, cur, exec, stream);
    if (st != 0) { printf("[mini][%s] CALL FAILED ret=%d\n", tag, (int)st); return 1; }
    aclrtSynchronizeStream(stream);

    std::vector<uint8_t> igv(igB), wgv(wgB);
    aclrtMemcpy(igv.data(), igB, ig, igB, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(wgv.data(), wgB, wg, wgB, ACL_MEMCPY_DEVICE_TO_HOST);
    // NaN 统计（fp16 0x7C01..0x7FFF / 0xFC01.. / exp all-1 mant!=0）+ 非零计数
    auto nanCnt = [](const std::vector<uint8_t> &v) {
        int n = 0;
        for (size_t i = 0; i < v.size(); i += 2) {
            uint16_t h;
            memcpy(&h, v.data() + i, 2);
            uint16_t e = (h >> 10) & 0x1F, m = h & 0x3FF;
            if (e == 0x1F && m != 0) n++;
        }
        return n;
    };
    auto absSum = [](const std::vector<uint8_t> &v) {
        double s = 0;
        for (size_t i = 0; i < v.size(); i += 2) {
            uint16_t h;
            memcpy(&h, v.data() + i, 2);
            int e = ((h >> 10) & 0x1F) - 15;
            if (((h >> 10) & 0x1F) == 0x1F) continue;
            double val = (h & 0x3FF) / 1024.0 + 1.0;
            if (e >= 0) s += val * std::pow(2.0, e);
        }
        return s;
    };
    printf("[mini][%s] BT=%ld V=%ld H=%ld mode=%s mask=%s -> OK  ig_nan=%d/%zu ig_absSum=%.4g "
           "wg_nan=%d/%zu wg_absSum=%.4g\n",
           tag, (long)BT, (long)V, (long)H, memSave ? "ms" : "hp", boolMask ? "bool" : "u8",
           nanCnt(igv), igv.size() / 2, absSum(igv), nanCnt(wgv), wgv.size() / 2, absSum(wgv));

    // 落盘
    std::string p = std::string("mini_") + tag + "_ig.f16";
    FILE *f = fopen(p.c_str(), "wb");
    fwrite(igv.data(), 1, igB, f);
    fclose(f);
    p = std::string("mini_") + tag + "_wg.f16";
    f = fopen(p.c_str(), "wb");
    fwrite(wgv.data(), 1, wgB, f);
    fclose(f);

    (void)aclrtFree(ws);
    return 0;
}

int main()
{
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream s;
    aclrtCreateStream(&s);
    RunOne(128, 256, 128, false, false, "hp_u8", s);
    RunOne(128, 256, 128, false, true, "hp_bool", s);
    RunOne(128, 256, 128, true, false, "ms_u8", s);
    RunOne(1024, 2048, 1024, false, false, "hp_u8_big", s);
    aclrtDestroyStream(s);
    aclrtResetDevice(0);
    printf("[mini] DONE\n");
    return 0;
}
