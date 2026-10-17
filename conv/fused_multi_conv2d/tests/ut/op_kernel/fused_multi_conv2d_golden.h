/*
 * fused_multi_conv2d 的 CPU golden —— **按形状参数化**，int8path / s8f16path / f16path 三套。
 *
 * ===========================================================================
 * 四条通路在 CPU 仿真里的地位完全不同，这一点必须先说清楚
 * ===========================================================================
 *
 * **int8 通路：数值可验，而且是逐位可验。**
 *   s8xs8->s32 的 mad 和 int32->int8 的 fixpipe(REQ8) 在 CANN 的 CPU 模型里都
 *   实现了（缺的那两条 5102 专有重载由 tensorutils.h 的 FC_CPUSIM_BACKFILL 用
 *   数学等价的 3510 重载补上）。所以 int8 那条链可以整条跑完，和这里的 golden
 *   逐字节比。**泛化 shape 的数值正确性就靠它。**
 *
 * **fp16 通路：数值验不了。**
 *   f162s32（fp16 x fp16 -> int32，靠 fixShiftVal 定标）在这个 CANN 里根本没有
 *   CPU 模型 —— 翻遍所有 libcpudebug.so，int32 目的的 mad 只配 int8 源。
 *   tensorutils.h 的 MMAD 因此在仿真下显式跳过并计数，而不是假装算。
 *   fp16 能验的只有：跑得完、不越界、输出一个不漏写（也就是搬运和寻址）。
 *   数值必须上板。
 *
 * 这不是缺陷而是事实陈述：与其写一份未经硬件验证的 cube 模型让 UT「通过」，
 * 不如让它如实报告自己验了什么。
 *
 * 四条通路共用同一套搬运、同一张 L1 地址表、同一个分带 —— 只有元素宽度（C0）和
 * fixpipe 的量化模式不同。所以 int8 在 47 个 shape 上逐位相等，等于把这些 shape
 * 的**寻址**全部验过了；fp16 在同样这些 shape 上再验一遍「不漏写」，覆盖的是
 * C0 = 16 那一套不同的 strip 划分。
 */
#ifndef FUSED_MULTI_CONV2D_GOLDEN_H
#define FUSED_MULTI_CONV2D_GOLDEN_H

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace fc2d_golden {

// ---------------------------------------------------------------------------
// 一个测试形状。和 FusedMultiConv2dShape::Params 一一对应，外加 UT 关心的两个开关。
// ---------------------------------------------------------------------------
struct Case {
    const char* name;
    int n, ci, hi, wi;
    int cout1, cout2;
    int kh1, kw1;              // **conv1 的**。conv2 的是下面的 kh2 / kw2
    int stride1, stride2;
    // pad 分 H / W 两个方向。非方核必须能分开给 —— 1x3 要 padH = 0、padW = 1。
    int padH1, padW1;
    int padH2, padW2;
    bool bias;
    bool relu;
    // conv2 的 kernel 大小。**0 = 沿用 conv1**，和 S::Params 的 kh2/kw2 是同一条
    // 约定 —— 表里两层同大小的那些行一个字都不用改。读它们用 Kh2() / Kw2()。
    int kh2 = 0, kw2 = 0;

    int Kh2() const { return kh2 == 0 ? kh1 : kh2; }
    int Kw2() const { return kw2 == 0 ? kw1 : kw2; }
    int Ho1() const { return (hi + 2 * padH1 - kh1) / stride1 + 1; }
    int Wo1() const { return (wi + 2 * padW1 - kw1) / stride1 + 1; }
    int Ho2() const { return (Ho1() + 2 * padH2 - Kh2()) / stride2 + 1; }
    int Wo2() const { return (Wo1() + 2 * padW2 - Kw2()) / stride2 + 1; }
    std::string Text() const
    {
        // 两层同大小时打一个 k3x3（和以前逐字相同），不同大小时打 k1x1>3x3 ——
        // 否则失败消息里看不出来是哪一层的核。
        char kbuf[32];
        if (kh1 == Kh2() && kw1 == Kw2()) {
            snprintf(kbuf, sizeof(kbuf), "k%dx%d", kh1, kw1);
        } else {
            snprintf(kbuf, sizeof(kbuf), "k%dx%d>%dx%d", kh1, kw1, Kh2(), Kw2());
        }
        char buf[256];
        snprintf(buf, sizeof(buf), "%s | n%d %d->%d->%d %dx%d %s s%d/%d p%d,%d/%d,%d %s%s -> %dx%d",
                 name, n, ci, cout1, cout2, hi, wi, kbuf, stride1, stride2, padH1, padW1, padH2, padW2,
                 bias ? "bias " : "", relu ? "relu" : "无relu", Ho2(), Wo2());
        return std::string(buf);
    }
};

// ---------------------------------------------------------------------------
// 确定性随机。不用 <random>：同一个 seed 在不同 libstdc++ 上可能给不同的序列，
// 而这个 golden 要在开发机和板子上给出**同一批数据**。
// ---------------------------------------------------------------------------
inline uint64_t Mix64(uint64_t i, uint64_t salt)
{
    uint64_t z = i + salt + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// ---------------------------------------------------------------------------
// fp16 的位型转换。只用来造输入，不参与数值判定（fp16 通路的数值验不了）。
// ---------------------------------------------------------------------------
inline uint16_t F32ToF16Bits(float v)
{
    uint32_t b;
    std::memcpy(&b, &v, 4);
    const uint32_t sign = (b >> 16) & 0x8000u;
    int32_t exp = (int32_t)((b >> 23) & 0xFF) - 127 + 15;
    uint32_t man = b & 0x7FFFFFu;
    if (exp <= 0) {
        return (uint16_t)sign; // 下溢直接归零，输入不会走到这里
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu); // 夹到最大有限值
    }
    // round-half-to-even
    const uint32_t keep = man >> 13;
    const uint32_t rest = man & 0x1FFFu;
    uint32_t out = keep;
    if (rest > 0x1000u || (rest == 0x1000u && (keep & 1u))) {
        ++out;
        if (out == 0x400u) {
            out = 0;
            ++exp;
            if (exp >= 31) {
                return (uint16_t)(sign | 0x7BFFu);
            }
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | out);
}

// ---------------------------------------------------------------------------
// FRACTAL_Z 打包。[Cin/C0 * kh * kw][ceil(Cout/16)][16][C0]，摊平之后就是 kernel
// 要的 L0B NZ 块 —— GM->L1 是一条连续拷贝，中间没有任何格式转换。
// C0 由元素宽度定（fp16 16 / int8 32），所以这个函数以 C0 为参数。
// ---------------------------------------------------------------------------
template <typename T>
inline void WeightToFractalZ(const T* nchw, int cin, int cout, int kh, int kw, int c0, std::vector<T>& dev)
{
    const int cin1 = cin / c0;
    const int coutBlk = (cout + 15) / 16;
    dev.assign((size_t)cin1 * kh * kw * coutBlk * 16 * c0, (T)0);
    for (int co = 0; co < cout; ++co) {
        for (int ci = 0; ci < cin; ++ci) {
            for (int i = 0; i < kh; ++i) {
                for (int j = 0; j < kw; ++j) {
                    const size_t src = (((size_t)co * cin + ci) * kh + i) * kw + j;
                    const size_t kf = ((size_t)(ci / c0) * kh + i) * kw + j;
                    const size_t dst = kf * (size_t)coutBlk * 16 * c0 + (size_t)(co / 16) * 16 * c0 +
                                       (size_t)(co % 16) * c0 + (size_t)(ci % c0);
                    dev[dst] = nchw[src];
                }
            }
        }
    }
}

// ===========================================================================
// int8 量化通路 —— 逐位可验的那一条
// ===========================================================================
namespace int8path {

// scale 的低 13 位尾数会被硬件丢掉（REQ8 的 deqScalar 只有 [31:13] 这 19 位），
// golden 必须照做，否则会出现「只差最后一位」的不一致，而那种不一致最难判定
// 是谁错。
inline float EffectiveScale(float s)
{
    uint32_t b;
    std::memcpy(&b, &s, 4);
    b &= 0xFFFFE000u;
    float out;
    std::memcpy(&out, &b, 4);
    return out;
}

// 硬件的顺序是「先量化后 relu」。scale > 0、offset = 0 时它和「先 relu 后量化」
// 逐位相同，但顺序还是照硬件写，免得以后加了负 scale 就悄悄错了。
//
// **乘法在 fp32 上做，不是 double。** VREQ8 的 deqScalar 是 fp32、累加器是 int32，
// 而这个乘法实测就是在 fp32 上做的，于是这条链上有**两次**舍入：精确积先舍到 fp32，
// 再舍到整数。两次都是 round-half-to-even —— 而第一次可能正好把精确积压到 .5 边界上，
// 第二次就只看「哪边是偶数」，和精确积原来偏哪边无关。这就是双重舍入。
//
//   acc = 47826、scale = 729 * 2^-19（0x3AB64000）：
//     精确积 = 66.5 + 2^-18，正好是 fp32 的 66.5 和 66.5+2^-17 的中点
//       -> fp32 取 66.5（尾数末位为 0）-> 整数取 66     <- 实测
//     用 double 算：66.500003814697266                 -> 整数取 67     <- 旧 golden
//   acc = -166492 同一个 scale：精确积 -231.49999237060547，fp32 积正好 -231.5
//       -> 实测 -232，旧 golden -231。**两个方向都有**，所以这不是「偏一边」的
//       偏差，也不是「远离零」那种舍入模式。
//
// 这种巧合有多稀：这个 scale 下每约 10 万个相邻 acc 撞上一个。撞上的概率因此和
// mid 的元素数成正比 —— **但只是概率，不是阈值**。表里 mid 最大的形状其实不是
// 出问题那条：
//     1x1 超宽 c1=128 单缓冲   mid 540,672 个   分歧点 0
//     1x1 超宽 c1=64  双重舍入 mid 532,480 个   分歧点 2
// 每条形状的 scale 不同、acc 分布也不同，撞不撞得上没有别的判据。所以这条 bug
// 挡不住，只能靠把表铺够大：加这一条之前那 36 个形状**一个分歧点都没有**（穷举
// 过，两个出口都是 0），于是 golden 用 double 这个错误在整表绿灯下藏了一直。
//
// 逐元素的硬证据在 movement UT 的 vreq8_rounds_in_fp32 探针里：同一组 acc/scale
// 直接喂给 VREQ8，模型给的就是 fp32 那一列。实测对象是 CANN 的 **CPU 功能模型**，
// 不是真机 —— 这条结论的适用范围见 README「重量化的舍入模型」末尾那段。
inline int8_t Req8(int32_t acc, float scale, bool relu)
{
    // 赋给 float 变量而不是留在表达式里 —— FLT_EVAL_METHOD != 0 的平台（x87）
    // 否则会用 80 位中间值算，又变回一个比硬件精确的模型。
    const float v = (float)acc * scale;
    float r = std::nearbyintf(v); // 默认舍入模式就是 round-half-to-even
    if (r > 127.0f) r = 127.0f;
    if (r < -128.0f) r = -128.0f;
    int8_t q = (int8_t)r;
    if (relu && q < 0) {
        q = 0;
    }
    return q;
}

// 精确的整数卷积。int8 x int8 累到 int32：|a*b| <= 127*128 = 16,256，K 就算到
// 4,608（Cin 512、5x5 核）也才 7.5e7，离 int32 的 2.1e9 远得很。
inline void ConvInt8(const int8_t* in, const int8_t* wt, const int32_t* bias, int cin, int hi, int wi,
                     int cout, int ho, int wo, int kh, int kw, int stride, int padH, int padW,
                     std::vector<int32_t>& acc)
{
    acc.assign((size_t)cout * ho * wo, 0);
    for (int co = 0; co < cout; ++co) {
        for (int oh = 0; oh < ho; ++oh) {
            for (int ow = 0; ow < wo; ++ow) {
                int32_t sum = (bias == nullptr) ? 0 : bias[co];
                for (int ci = 0; ci < cin; ++ci) {
                    for (int i = 0; i < kh; ++i) {
                        const int ih = oh * stride + i - padH;
                        if (ih < 0 || ih >= hi) {
                            continue;
                        }
                        for (int j = 0; j < kw; ++j) {
                            const int iw = ow * stride + j - padW;
                            if (iw < 0 || iw >= wi) {
                                continue;
                            }
                            sum += (int32_t)in[((size_t)ci * hi + ih) * wi + iw] *
                                   (int32_t)wt[(((size_t)co * cin + ci) * kh + i) * kw + j];
                        }
                    }
                }
                acc[((size_t)co * ho + oh) * wo + ow] = sum;
            }
        }
    }
}

struct Inputs {
    std::vector<int8_t> xNchw, w1Nchw, w2Nchw, w1Dev, w2Dev;
    std::vector<int32_t> b1, b2;
};

struct Golden {
    std::vector<int8_t> y;
    float scale1 = 0, scale2 = 0;
    long yNonZero = 0;
    long satCount = 0; // 有多少个点撞到了 [-128,127] 的边界
};

inline Inputs Generate(const Case& c)
{
    Inputs in;
    auto fill = [](std::vector<int8_t>& v, uint64_t salt) {
        for (size_t i = 0; i < v.size(); ++i) {
            // [-100, 100]：给累加留余量，也保证有足够多的负数去验 REQ8 的
            // bit 46（有符号饱和）—— 忘了置那一位的话负数会被静默清零。
            v[i] = (int8_t)((int)(Mix64(i, salt) % 201u) - 100);
        }
    };
    in.xNchw.resize((size_t)c.n * c.ci * c.hi * c.wi);
    fill(in.xNchw, 0x11);
    in.w1Nchw.resize((size_t)c.cout1 * c.ci * c.kh1 * c.kw1);
    fill(in.w1Nchw, 0x22);
    in.w2Nchw.resize((size_t)c.cout2 * c.cout1 * c.Kh2() * c.Kw2());
    fill(in.w2Nchw, 0x33);
    in.b1.assign(c.cout1, 0);
    in.b2.assign(c.cout2, 0);
    if (c.bias) {
        for (int i = 0; i < c.cout1; ++i) {
            in.b1[i] = (i - c.cout1 / 2) * 137;
        }
        for (int i = 0; i < c.cout2; ++i) {
            in.b2[i] = (i - c.cout2 / 2) * 91;
        }
    }
    WeightToFractalZ<int8_t>(in.w1Nchw.data(), c.ci, c.cout1, c.kh1, c.kw1, 32, in.w1Dev);
    WeightToFractalZ<int8_t>(in.w2Nchw.data(), c.cout1, c.cout2, c.Kh2(), c.Kw2(), 32, in.w2Dev);
    return in;
}

// scale 挑法：让重量化之后的动态范围铺满 int8，饱和点尽量少。
// **不能不挑。** 累加器量级在 1e6~1e7，scale = 1.0 会让每个点都饱和到 ±127，
// 那样比对全 127 = 全对，什么也验不出来。
inline float PickScale(const std::vector<int32_t>& acc)
{
    int32_t m = 0;
    for (size_t i = 0; i < acc.size(); ++i) {
        const int32_t a = acc[i] < 0 ? -acc[i] : acc[i];
        if (a > m) {
            m = a;
        }
    }
    if (m == 0) {
        return EffectiveScale(1.0f);
    }
    return EffectiveScale(127.0f / (float)m);
}

// 算到 conv2 的 int32 累加器为止。**两条 int8 通路共用这一段** —— 它们的差别
// 只在 conv2 的出口（REQ8 出 int8 / VDEQF16 出 fp16），前面完全一样。
// 抽出来是为了让「int8 出」和「fp16 出」不可能对前半段有分歧。
inline void BuildAcc2(const Case& c, const Inputs& in, float& scale1,
                      std::vector<std::vector<int32_t> >& acc2)
{
    const int ho1 = c.Ho1(), wo1 = c.Wo1(), ho2 = c.Ho2(), wo2 = c.Wo2();
    std::vector<std::vector<int32_t> > acc1(c.n);
    acc2.assign(c.n, std::vector<int32_t>());
    for (int b = 0; b < c.n; ++b) {
        ConvInt8(in.xNchw.data() + (size_t)b * c.ci * c.hi * c.wi, in.w1Nchw.data(),
                 c.bias ? in.b1.data() : nullptr, c.ci, c.hi, c.wi, c.cout1, ho1, wo1, c.kh1,
                 c.kw1, c.stride1, c.padH1, c.padW1, acc1[b]);
    }
    {
        std::vector<int32_t> all;
        for (int b = 0; b < c.n; ++b) {
            all.insert(all.end(), acc1[b].begin(), acc1[b].end());
        }
        scale1 = PickScale(all);
    }
    for (int b = 0; b < c.n; ++b) {
        std::vector<int8_t> mid(acc1[b].size());
        for (size_t i = 0; i < mid.size(); ++i) {
            mid[i] = Req8(acc1[b][i], scale1, c.relu);
        }
        // conv2 吃的是 conv1 的 **int8** 结果，和板上这条链一致。
        ConvInt8(mid.data(), in.w2Nchw.data(), c.bias ? in.b2.data() : nullptr, c.cout1, ho1, wo1,
                 c.cout2, ho2, wo2, c.Kh2(), c.Kw2(), c.stride2, c.padH2, c.padW2, acc2[b]);
    }
}

inline Golden Build(const Case& c, const Inputs& in)
{
    Golden g;
    const int ho2 = c.Ho2(), wo2 = c.Wo2();
    g.y.assign((size_t)c.n * c.cout2 * ho2 * wo2, 0);

    std::vector<std::vector<int32_t> > acc2;
    BuildAcc2(c, in, g.scale1, acc2);
    {
        std::vector<int32_t> all;
        for (int b = 0; b < c.n; ++b) {
            all.insert(all.end(), acc2[b].begin(), acc2[b].end());
        }
        g.scale2 = PickScale(all);
    }
    for (int b = 0; b < c.n; ++b) {
        const size_t base = (size_t)b * c.cout2 * ho2 * wo2;
        for (size_t i = 0; i < acc2[b].size(); ++i) {
            const int8_t q = Req8(acc2[b][i], g.scale2, c.relu);
            g.y[base + i] = q;
            if (q != 0) {
                ++g.yNonZero;
            }
            if (q == 127 || q == -128) {
                ++g.satCount;
            }
        }
    }
    return g;
}

} // namespace int8path

// ===========================================================================
// int8 进 / fp16 出。**conv1 和 int8 通路完全一样**（REQ8 出 int8 的 mid），
// 只有 conv2 的出口不同：int32 累加器按**通道**乘一个 fp32 系数，转成 fp16。
//
// 前半段直接调 int8path::BuildAcc2，不另写一份 —— 两条通路对 conv1 和 conv2 的
// 整数部分不可能有分歧。
// ===========================================================================
namespace s8f16path {

using int8path::Generate;
using int8path::Inputs;

struct Golden {
    std::vector<uint16_t> y; // fp16 的位型
    float scale1 = 0;        // 测试采用同值逐通道表；这是其中单个通道的系数
    std::vector<uint64_t> deq; // 下发给算子的表，一个通道一个
    long yNonZero = 0;
};

// 表里每个 uint64 的**低 32 位**是那个通道 fp32 系数的位型。
inline uint64_t PackDeq(float s)
{
    uint32_t b;
    std::memcpy(&b, &s, 4);
    return (uint64_t)b;
}

inline Golden Build(const Case& c, const Inputs& in)
{
    Golden g;
    const int ho2 = c.Ho2(), wo2 = c.Wo2();
    const size_t plane = (size_t)ho2 * wo2;
    g.y.assign((size_t)c.n * c.cout2 * plane, 0);

    std::vector<std::vector<int32_t> > acc2;
    int8path::BuildAcc2(c, in, g.scale1, acc2);

    // 每个通道一个系数，而且**故意让它们互不相同**。全用同一个值的话，
    // 「按通道取错了」这一类错误（恒取第 0 个、或者把 m 和 n 弄反）就看不出来 ——
    // 而那正是 per-channel 最容易错的地方。
    g.deq.assign((size_t)c.cout2, 0);
    std::vector<float> dq((size_t)c.cout2);
    for (int co = 0; co < c.cout2; ++co) {
        int32_t m = 0;
        for (int b = 0; b < c.n; ++b) {
            for (size_t p = 0; p < plane; ++p) {
                int32_t a = acc2[b][(size_t)co * plane + p];
                if (a < 0) {
                    a = -a;
                }
                if (a > m) {
                    m = a;
                }
            }
        }
        // 落进 fp16 表示得舒服的区间（峰值 ~8），同时逐通道不同。
        //
        // EffectiveScale：系数的低 13 位尾数会被硬件丢掉，和 REQ8 的 deqScalar
        // 一样（[31:13] 那 19 位）。不照做的话结果稳定差 1 个 ULP、而且永远是
        // 算子这边小 —— 丢掉低位只会让系数变小。这是实测出来的，第一版 golden
        // 没做这一步，整表形状里大部分点都差 1。
        const float base = (m == 0) ? 1.0f : (8.0f / (float)m);
        dq[(size_t)co] = int8path::EffectiveScale(base * (1.0f + 0.05f * (float)(co % 7)));
        g.deq[(size_t)co] = PackDeq(dq[(size_t)co]);
    }

    for (int b = 0; b < c.n; ++b) {
        const size_t bo = (size_t)b * c.cout2 * plane;
        for (int co = 0; co < c.cout2; ++co) {
            for (size_t p = 0; p < plane; ++p) {
                float v = (float)acc2[b][(size_t)co * plane + p] * dq[(size_t)co];
                // 硬件是「先换算后 relu」（fixpipe 的 reluEn 在换算之后）。
                //
                // 而且它的 relu 把负数压成 **-0.0**（0x8000），不是 +0.0 —— 看着
                // 像是只清了量级、保留了符号位。数值上两者相等，位型上不是，
                // 逐位比就会全红。写 -0.0f 让 F32ToF16Bits 自己走到 0x8000。
                if (c.relu && v < 0.0f) {
                    v = -0.0f;
                }
                const uint16_t h = F32ToF16Bits(v);
                g.y[bo + (size_t)co * plane + p] = h;
                if (h != 0) {
                    ++g.yNonZero;
                }
            }
        }
    }
    return g;
}

} // namespace s8f16path

// ===========================================================================
// fp16 定点通路 —— 只造输入。数值在 CPU 仿真里验不了，见文件头。
// ===========================================================================
namespace f16path {

struct Inputs {
    std::vector<uint16_t> xNchw, w1Dev, w2Dev, b1, b2;
};

inline Inputs Generate(const Case& c)
{
    Inputs in;
    auto fillF16 = [](std::vector<uint16_t>& v, uint64_t salt) {
        for (size_t i = 0; i < v.size(); ++i) {
            // [-1, 1) 上的 1/256 网格：fp16 能精确表示，定点累加也不容易溢出。
            const int q = (int)(Mix64(i, salt) % 512u) - 256;
            v[i] = F32ToF16Bits((float)q / 256.0f);
        }
    };
    std::vector<uint16_t> w1n((size_t)c.cout1 * c.ci * c.kh1 * c.kw1);
    std::vector<uint16_t> w2n((size_t)c.cout2 * c.cout1 * c.Kh2() * c.Kw2());
    in.xNchw.resize((size_t)c.n * c.ci * c.hi * c.wi);
    fillF16(in.xNchw, 0x41);
    fillF16(w1n, 0x42);
    fillF16(w2n, 0x43);
    in.b1.assign(c.cout1, F32ToF16Bits(0.0f));
    in.b2.assign(c.cout2, F32ToF16Bits(0.0f));
    if (c.bias) {
        for (int i = 0; i < c.cout1; ++i) {
            in.b1[i] = F32ToF16Bits((float)(i - c.cout1 / 2) / 64.0f);
        }
        for (int i = 0; i < c.cout2; ++i) {
            in.b2[i] = F32ToF16Bits((float)(i - c.cout2 / 2) / 64.0f);
        }
    }
    WeightToFractalZ<uint16_t>(w1n.data(), c.ci, c.cout1, c.kh1, c.kw1, 16, in.w1Dev);
    WeightToFractalZ<uint16_t>(w2n.data(), c.cout1, c.cout2, c.Kh2(), c.Kw2(), 16, in.w2Dev);
    return in;
}

} // namespace f16path

} // namespace fc2d_golden

#endif // FUSED_MULTI_CONV2D_GOLDEN_H
