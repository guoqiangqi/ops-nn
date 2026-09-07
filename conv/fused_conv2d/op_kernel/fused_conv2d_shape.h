/*
 * fused_conv2d 的形状常量 —— **host 和 device 共用的唯一出处**。
 *
 * 这个文件存在的理由是一次真实的事故：改 kernel 几何时把 FC2D_HB 从 18 改成 6，
 * 却漏了 op_host/op_tiling/fused_conv2d_tiling.cpp 里那份同名的 HB = 18。
 * tiling 于是告诉 kernel「一共 8 个 chunk、每核 1 个」，而 kernel 按自己的
 * NCHUNK = 24 分带 —— 每个核只算了 1 个 chunk，输出正好只写了 1/3
 * （unwritten = 516,096 = 774,144 × 2/3），上板才发现。
 *
 * 更糟的是 tiling UT 里断言的是 chunkTotal == 8，把错误的期望一起编码进去了，
 * 所以 UT 全绿也没抓住。
 *
 * 所以：**凡是 host 和 device 都要知道的数，只能写在这里。**
 * 谁也不许在自己那边再写一份同名常量。
 *
 * 约束：这个头会被 host 编译器编（op_host/op_tiling），所以里面不能出现
 * __aicore__、half、或任何 AscendC 的东西 —— 只有纯 C++ 常量。
 * 先例：conv3d_transpose_v2 的 tiling.cpp 也是这样 include op_kernel 下的头的。
 */
#ifndef FUSED_CONV2D_SHAPE_H
#define FUSED_CONV2D_SHAPE_H

namespace FusedConv2dShape {

// ---- 张量形状 -------------------------------------------------------------
// conv1: x[1, 32, 288, 112] 3x3 s1 p1 -> mid[1, 64, 288, 112]
// conv2: mid                3x3 s2 p1 -> y  [1, 96, 144,  56]
constexpr int CI = 32;
constexpr int HI = 288;
constexpr int WI = 112;
constexpr int COUT1 = 64;
constexpr int STRIDE1 = 1;
constexpr int HO1 = 288;
constexpr int WO1 = 112;
constexpr int COUT2 = 96;
constexpr int STRIDE2 = 2;
constexpr int HO2 = 144;
constexpr int WO2 = 56;
constexpr int KH = 3;
constexpr int KW = 3;
constexpr int PAD = 1;

// ---- 随 dtype 变的量 -------------------------------------------------------
// 这个算子支持两条通路，元素宽度不同，下面这些量跟着变：
//
//              fp16 定点 (EB=2)      int8 量化 (EB=1)
//   C0              16                    32
//   C1 = CI/C0       2                     1
//   MID_C1           4                     2
//   filter1 FZ  [18,4,16,16]          [9,4,16,32]
//   filter2 FZ  [36,6,16,16]          [18,6,16,32]
//   K1 / K2      288 / 576             288 / 576      <- 和 dtype 无关，C0 与 C1 互补
//
// 参数化而不是各写一份：host 的 tiling 要按**运行时**的输入 dtype 校验 filter
// 的 shape 和 L1 占用，kernel 按**编译期**的 DTYPE_X 选，两边必须是同一套公式。
// 这个头不能引用 half / int8_t（host 也要编它），所以以字节宽度为参数。
template <int EB>
struct Fmt {
    static constexpr int ELEM_BYTES = EB;
    static constexpr int C0 = 32 / EB;
    static constexpr int C1 = CI / C0;
    static constexpr int MID_C1 = COUT1 / C0;
    // FRACTAL_Z 的四个维度（tiling 用它校验 filter 的 shape）
    static constexpr int FZ1_K = C1 * KH * KW;
    static constexpr int FZ1_N = (COUT1 + 15) / 16;
    static constexpr int FZ2_K = MID_C1 * KH * KW;
    static constexpr int FZ2_N = (COUT2 + 15) / 16;
    // 矩阵乘的 K。两条通路相同 —— C0 翻倍而 C1 减半，正好抵消。
    static constexpr int K1 = C1 * KH * KW * C0;
    static constexpr int K2 = MID_C1 * KH * KW * C0;

    static_assert(32 % EB == 0, "C0 必须整除 32 字节");
    static_assert(CI % C0 == 0, "Cin 必须是 C0 的整数倍");
    static_assert(COUT1 % C0 == 0, "conv1 的输出通道数必须是 C0 的整数倍");
};
using FmtF16 = Fmt<2>;
using FmtS8 = Fmt<1>;
static_assert(FmtF16::K1 == FmtS8::K1 && FmtF16::K2 == FmtS8::K2, "两条通路的 K 应当相同");

// 旧名字保留为 fp16 那一套的别名 —— 现存调用点（geometry.h 的 fp16 实例、
// tiling 的 fp16 分支、UT）不用改。int8 那条显式写 FmtS8::。
constexpr int ELEM_BYTES = FmtF16::ELEM_BYTES;
constexpr int C0 = FmtF16::C0;
constexpr int C1 = FmtF16::C1;
constexpr int MID_C1 = FmtF16::MID_C1;
constexpr int FZ1_K = FmtF16::FZ1_K;
constexpr int FZ1_N = FmtF16::FZ1_N;
constexpr int FZ2_K = FmtF16::FZ2_K;
constexpr int FZ2_N = FmtF16::FZ2_N;

// ---- 分带 -----------------------------------------------------------------
// HB = 一个 chunk 产出多少行 conv2 输出。它同时决定 kernel 的 L1 占用和 tiling
// 发下去的 chunkTotal / chunksPerCore，**两边必须是同一个数**。
//
// 512 KB 那一档取 6（L1 442,368 B）。改这个数之前先看 geometry.h 里
// FC2D_L1_KB 那段注释 —— 1 MB 那一档上板会挂。
#ifndef FC2D_HB
// 每个 chunk 出多少行 conv2 输出。HB 必须整除 HO2 = 144，且 NCHUNK 最好整除 8 核。
//
// 18 -> NCHUNK = 8，每核 1 个 chunk，chunk 边界的 PipeBarrier<PIPE_ALL> 整个消失。
// 这是 1 MB L1 才装得下的档位（L1 用 958,464 B）。512 KB 只能到 HB=6。
//
// 注意 UT 编的是 512/6：CPU 仿真把 L1 截在 512 KB（kernel_utils_mode_cpu.h:283），
// 1 MB 的几何在仿真里连 mid 那个 LocalTensor 都建不出来。两档走的是同一条管道，
// 只有 band 高度和分块表不同（分块表由 MakeTiles 从 MID_ROWS 自动推）。
#define FC2D_HB 18
#endif
constexpr int HB = FC2D_HB;
constexpr int NCHUNK = HO2 / HB; // 24

// ---- 穿刺期的临时开关：分带范围谁说了算 -----------------------------------
//
// 1 = kernel 自己从 NCHUNK 和 GetBlockNum() 推 cLo/cHi，忽略 tiling 发下来的
//     chunkTotal / chunksPerCore。
// 0 = 正常路径，用 tiling 的值。
//
// **默认 1 只是为了穿刺期不用重出包。** 改 kernel 的 HB 时不必同步重编 host 的
// tiling.so —— 旧 tiling 发的 blockDim = min(aicNum, NCHUNK) 在 HB=18 和 HB=6
// 下都是 8，kernel 照样能覆盖全部 chunk。
//
// **交付前置 0。** 那时 tiling 从 tiling.cpp 正常算，geometry 不再写死分带。
// 置 0 之后 host 和 device 的 HB 必须一致 —— 这个头就是为此存在的，两边都从
// 这里取，不许再各写一份。
#ifndef FC2D_KERNEL_OWNS_CHUNKS
#define FC2D_KERNEL_OWNS_CHUNKS 1
#endif

// ---- 定点定标的合法区间（A16W16）------------------------------------------

// ---- L1 占用 ---------------------------------------------------------------
// 放在共用头里，是因为 host 和 kernel 都要它：kernel 拿它排地址，host 的 tiling
// 拿它和平台报的 L1 实际大小对，对不上就在 tiling 阶段拒掉，而不是上板报 MTE。
// HB 那次就是同一个量在两边各写一份、然后分家 —— 不再重复那个错误。
// 这三个只跟 HB 走，和 dtype 无关。
namespace l1detail {
constexpr int MID_ROWS = STRIDE2 * (HB - 1) + KH;
constexpr int XROWS = STRIDE1 * (MID_ROWS - 1) + KH;
constexpr int M1 = MID_ROWS * WO1;
} // namespace l1detail

// 两个 bias 段各补齐到 512，保住后面段的 512 对齐。
constexpr int B_L1_PAD = 512;

// 各段的 L1 字节数，以元素宽度为参数。host 按运行时 dtype 调，kernel 按编译期
// dtype 调 —— 同一套公式，不会再出现两边各算一份然后分家的情况。
constexpr int FmL1Bytes(int eb) { return l1detail::XROWS * WI * CI * eb; }
constexpr int MidL1Bytes(int eb) { return l1detail::M1 * COUT1 * eb; }
constexpr int W1L1Bytes(int eb) { return COUT1 * (Fmt<2>::K1) * eb; }
constexpr int W2L1Bytes(int eb) { return COUT2 * (Fmt<2>::K2) * eb; }
constexpr int L1UsedBytes(int eb)
{
    return FmL1Bytes(eb) + MidL1Bytes(eb) + W1L1Bytes(eb) + W2L1Bytes(eb) + 2 * B_L1_PAD;
}

// fp16 那一套的别名，保留给现存调用点。
constexpr int FM_L1_BYTES = FmL1Bytes(ELEM_BYTES);
constexpr int MID_L1_BYTES = MidL1Bytes(ELEM_BYTES);
constexpr int W1_L1_BYTES = W1L1Bytes(ELEM_BYTES);
constexpr int W2_L1_BYTES = W2L1Bytes(ELEM_BYTES);
constexpr int L1_USED_BYTES = L1UsedBytes(ELEM_BYTES);

constexpr int FIX_SHIFT_LEN_A16W16 = 58;

// ---- 自洽性（host 侧也编得到，所以放这里）---------------------------------
static_assert(HO1 == (HI + 2 * PAD - KH) / STRIDE1 + 1, "Ho1 和 Hi/stride/pad 对不上");
static_assert(WO1 == (WI + 2 * PAD - KW) / STRIDE1 + 1, "Wo1 和 Wi/stride/pad 对不上");
static_assert(HO2 == (HO1 + 2 * PAD - KH) / STRIDE2 + 1, "Ho2 和 Ho1/stride/pad 对不上");
static_assert(WO2 == (WO1 + 2 * PAD - KW) / STRIDE2 + 1, "Wo2 和 Wo1/stride/pad 对不上");
static_assert(CI % C0 == 0 && COUT1 % C0 == 0, "通道数必须是 C0 的整数倍");
static_assert(HB % 2 == 0, "HB 必须是偶数，否则 HB*Wo2 不是 16 的倍数");
static_assert(HO2 % HB == 0, "HB 必须整除 Ho2，否则最后一个 chunk 是残的");

} // namespace FusedConv2dShape

#endif // FUSED_CONV2D_SHAPE_H
