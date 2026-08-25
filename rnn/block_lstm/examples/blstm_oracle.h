/*!
 * \file blstm_oracle.h
 * \brief The CPU reference for TF `BlockLSTMV2` / `BlockLSTMGradV2`, in double. Plain C++.
 *
 * ⚠⚠ ONE ORACLE, THREE CONSUMERS -- probe_blv2.asc, probe_blgrad.asc and pkg/test/, which are
 * respectively the raw `<<<>>>` forward, the raw `<<<>>>` backward and the packaged operator
 * reached through aclnn. That is not tidiness: the question the aclnn test exists to answer is
 * "does the framework path compute what the raw path computes", and a second, separately written
 * oracle would answer a weaker question. Two oracles that disagree tell you nothing about which
 * one is right; one oracle that both paths match tells you the packaging changed nothing.
 *
 * ⚠ Everything accumulates in `double` while the kernel is fp32, so a few 1e-6 on `w_grad` (a sum
 * over T*B terms) is the reduction, not a defect. That is why `Rel` divides by the largest
 * reference magnitude for that tensor rather than comparing elementwise.
 *
 * ⚠ GATE ORDER IS IFCO, and TF's `ci` is torch's `g`. V1's ICFO swaps the middle two -- this is V2.
 * Getting this wrong stays well conditioned: the model keeps training, on the wrong gradient.
 */
#ifndef BLSTM_ORACLE_H
#define BLSTM_ORACLE_H

#include <cmath>
#include <cstddef>
#include <vector>

namespace blstmref {

constexpr int G = 4;

/* The forward, for real. Also used to MANUFACTURE the saved planes the backward consumes -- they
 * have to be mutually consistent (`co == tanh(cs)`, `h == o*co`), because a backward fed unrelated
 * randoms would let a wrong (B2) score well. */
inline void Forward(int T, int B, int I, int H, const std::vector<float>& x,
                    const std::vector<float>& cs0, const std::vector<float>& h0,
                    const std::vector<float>& w, const std::vector<float>& bv,
                    std::vector<float>* oi, std::vector<float>* ocs, std::vector<float>* of,
                    std::vector<float>* oo, std::vector<float>* oci, std::vector<float>* oco,
                    std::vector<float>* oh)
{
    std::vector<float> h = h0, c = cs0;
    auto sig = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    for (int t = 0; t < T; ++t) {
        std::vector<float> g((size_t)B * G * H);
        for (int r = 0; r < B; ++r) {
            for (int n = 0; n < G * H; ++n) {
                double acc = bv[n];
                for (int k = 0; k < I; ++k) {
                    acc += (double)x[((size_t)t * B + r) * I + k] * w[(size_t)k * G * H + n];
                }
                for (int k = 0; k < H; ++k) {
                    acc += (double)h[(size_t)r * H + k] * w[(size_t)(I + k) * G * H + n];
                }
                g[(size_t)r * G * H + n] = (float)acc;
            }
        }
        for (int r = 0; r < B; ++r) {
            for (int n = 0; n < H; ++n) {
                const float gi = (float)sig(g[(size_t)r * G * H + 0 * H + n]);
                const float gf = (float)sig(g[(size_t)r * G * H + 1 * H + n]);
                const float gc = std::tanh(g[(size_t)r * G * H + 2 * H + n]);
                const float go = (float)sig(g[(size_t)r * G * H + 3 * H + n]);
                const float cn = gf * c[(size_t)r * H + n] + gi * gc;
                const float co = std::tanh(cn);
                const size_t o = ((size_t)t * B + r) * H + n;
                (*oi)[o] = gi; (*of)[o] = gf; (*oci)[o] = gc; (*oo)[o] = go;
                (*ocs)[o] = cn; (*oco)[o] = co; (*oh)[o] = go * co;
                c[(size_t)r * H + n] = cn;
                h[(size_t)r * H + n] = go * co;
            }
        }
    }
}

/* ⚠ The recurrence RUNS through the masked tail and only the OUTPUT is zeroed -- which is what the
 * kernel does, and it is observationally identical because nothing downstream reads those steps.
 * Stopping the recurrence early would be a different operator. */
inline void ForwardMasked(int T, int B, int I, int H, int seqLenMax, const std::vector<float>& x,
                          const std::vector<float>& cs0, const std::vector<float>& h0,
                          const std::vector<float>& w, const std::vector<float>& bv,
                          std::vector<float>* oi, std::vector<float>* ocs, std::vector<float>* of,
                          std::vector<float>* oo, std::vector<float>* oci, std::vector<float>* oco,
                          std::vector<float>* oh)
{
    Forward(T, B, I, H, x, cs0, h0, w, bv, oi, ocs, of, oo, oci, oco, oh);
    std::vector<float>* pl[7] = {oi, ocs, of, oo, oci, oco, oh};
    for (int t = seqLenMax; t < T; ++t) {
        for (int q = 0; q < 7; ++q) {
            for (size_t e = 0; e < (size_t)B * H; ++e) {
                (*pl[q])[(size_t)t * B * H + e] = 0.0f;
            }
        }
    }
}

/* The backward, upstream's (B1)-(B14) verbatim, accumulated in double.
 * ⚠ NO cell_clip derivative and NO forget_bias -- both absent from upstream's backward too, and
 * reproducing that is the point. `dgOut` is exported because dumping the intermediate is what
 * separates "the recurrence is wrong" from "the matmul that consumes it is wrong". */
inline void Backward(int T, int B, int I, int H, int sm, const std::vector<float>& x,
                     const std::vector<float>& cs0, const std::vector<float>& h0,
                     const std::vector<float>& w, const std::vector<float>& fi,
                     const std::vector<float>& fcs, const std::vector<float>& ff,
                     const std::vector<float>& fo, const std::vector<float>& fci,
                     const std::vector<float>& fco, const std::vector<float>& fh,
                     const std::vector<float>& csg, const std::vector<float>& hg,
                     std::vector<float>* xg, std::vector<float>* csp, std::vector<float>* hp,
                     std::vector<float>* wg, std::vector<float>* bg, std::vector<float>* dgOut)
{
    const int K = I + H;
    std::vector<double> dh((size_t)B * H, 0.0), dcs((size_t)B * H, 0.0);
    std::vector<double> dgAll((size_t)T * B * G * H, 0.0);

    for (int t = sm - 1; t >= 0; --t) {
        std::vector<double> dg((size_t)B * G * H, 0.0);
        for (int r = 0; r < B; ++r) {
            for (int n = 0; n < H; ++n) {
                const size_t o = ((size_t)t * B + r) * H + n;
                const size_t e = (size_t)r * H + n;
                const double i = fi[o], f = ff[o], ci = fci[o], oo = fo[o], co = fco[o];
                const double csPrev = (t == 0) ? cs0[e] : fcs[((size_t)(t - 1) * B + r) * H + n];
                dh[e] += hg[o];
                dcs[e] += csg[o];
                const double dO = oo * (1.0 - oo) * dh[e] * co;
                dcs[e] += (1.0 - co * co) * dh[e] * oo;
                const double dci = (1.0 - ci * ci) * dcs[e] * i;
                const double df = f * (1.0 - f) * dcs[e] * csPrev;
                const double di = i * (1.0 - i) * dcs[e] * ci;
                dg[(size_t)r * G * H + 0 * H + n] = di;
                dg[(size_t)r * G * H + 1 * H + n] = df;
                dg[(size_t)r * G * H + 2 * H + n] = dci;
                dg[(size_t)r * G * H + 3 * H + n] = dO;
                dcs[e] = dcs[e] * f;
            }
        }
        for (int r = 0; r < B; ++r) {
            for (int n = 0; n < G * H; ++n) {
                dgAll[((size_t)t * B + r) * G * H + n] = dg[(size_t)r * G * H + n];
            }
            for (int hh = 0; hh < H; ++hh) {
                double acc = 0.0;
                for (int n = 0; n < G * H; ++n) {
                    acc += dg[(size_t)r * G * H + n] * w[(size_t)(I + hh) * G * H + n];
                }
                dh[(size_t)r * H + hh] = acc;
            }
        }
    }
    for (int r = 0; r < B; ++r) {
        for (int n = 0; n < H; ++n) {
            (*hp)[(size_t)r * H + n] = (float)dh[(size_t)r * H + n];
            (*csp)[(size_t)r * H + n] = (float)dcs[(size_t)r * H + n];
        }
    }
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < B; ++r) {
            for (int j = 0; j < I; ++j) {
                double acc = 0.0;
                if (t < sm) {
                    for (int n = 0; n < G * H; ++n) {
                        acc += dgAll[((size_t)t * B + r) * G * H + n] * w[(size_t)j * G * H + n];
                    }
                }
                (*xg)[((size_t)t * B + r) * I + j] = (float)acc;
            }
        }
    }
    std::vector<double> wgd((size_t)K * G * H, 0.0), bgd((size_t)G * H, 0.0);
    for (int t = 0; t < sm; ++t) {
        for (int r = 0; r < B; ++r) {
            for (int n = 0; n < G * H; ++n) {
                const double d = dgAll[((size_t)t * B + r) * G * H + n];
                bgd[n] += d;
                for (int j = 0; j < I; ++j) {
                    wgd[(size_t)j * G * H + n] += (double)x[((size_t)t * B + r) * I + j] * d;
                }
                for (int j = 0; j < H; ++j) {
                    const double hv = (t == 0) ? h0[(size_t)r * H + j]
                                               : fh[((size_t)(t - 1) * B + r) * H + j];
                    wgd[(size_t)(I + j) * G * H + n] += hv * d;
                }
            }
        }
    }
    for (size_t q = 0; q < wgd.size(); ++q) { (*wg)[q] = (float)wgd[q]; }
    for (size_t q = 0; q < bgd.size(); ++q) { (*bg)[q] = (float)bgd[q]; }
    for (size_t q = 0; q < dgAll.size(); ++q) { (*dgOut)[q] = (float)dgAll[q]; }
}

/* ⚠ `floorMax` is not cosmetic. The forward's planes are O(1) (they are sigmoids and tanhs), so a
 * floor of 1.0 turns Rel into an ABSOLUTE bound there; the gradients have no such scale, so the
 * backward uses a floor small enough not to mask anything. Both were the values the raw probes ran
 * with, kept so the packaged numbers are comparable to theirs digit for digit. */
inline float Rel(const std::vector<float>& a, const std::vector<float>& r, float floorMax)
{
    float md = 0.0f, mx = floorMax;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::fmax(md, std::fabs(a[i] - r[i]));
        mx = std::fmax(mx, std::fabs(r[i]));
    }
    return md / mx;
}

}   // namespace blstmref

#endif   // BLSTM_ORACLE_H
