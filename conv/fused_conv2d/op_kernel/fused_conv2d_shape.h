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

// ---- C0 -------------------------------------------------------------------
// 全 fp16，所以 C0 = 32 字节 / 2 = 16。写成字面量而不是 sizeof(FmT)，是因为这个
// 头不能引用 half。geometry.h 那边有 static_assert 钉住两者一致。
constexpr int ELEM_BYTES = 2;
constexpr int C0 = 32 / ELEM_BYTES; // 16
constexpr int C1 = CI / C0;         // 2
constexpr int MID_C1 = COUT1 / C0;  // 4

// ---- FRACTAL_Z 的四个维度（tiling 用它校验 filter 的 shape）---------------
constexpr int FZ1_K = C1 * KH * KW;     // 18
constexpr int FZ1_N = (COUT1 + 15) / 16; // 4
constexpr int FZ2_K = MID_C1 * KH * KW;  // 36
constexpr int FZ2_N = (COUT2 + 15) / 16; // 6

// ---- 分带 -----------------------------------------------------------------
// HB = 一个 chunk 产出多少行 conv2 输出。它同时决定 kernel 的 L1 占用和 tiling
// 发下去的 chunkTotal / chunksPerCore，**两边必须是同一个数**。
//
// 512 KB 那一档取 6（L1 442,368 B）。改这个数之前先看 geometry.h 里
// FC2D_L1_KB 那段注释 —— 1 MB 那一档上板会挂。
#ifndef FC2D_HB
#define FC2D_HB 6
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
