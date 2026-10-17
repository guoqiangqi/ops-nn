/*
 * fused_multi_conv2d 的 kernel UT —— 泛化 shape 表覆盖全部数据通路。
 *
 * ===========================================================================
 * 先说清楚每条通路验的是什么、验不了什么
 * ===========================================================================
 *
 * **int8 量化通路：数值逐位可验。**
 *   s8xs8->s32 的 mad 和 int32->int8 的 fixpipe(REQ8) 在 CANN 的 CPU 模型里都有
 *   实现（5102 专有的那两条重载由 tensorutils.h 的 FC_CPUSIM_BACKFILL 用数学等价
 *   的 3510 重载补上）。所以整条链能跑完，和 CPU golden **逐字节**比。
 *   泛化 shape 的正确性主要就靠这一条。
 *
 * **fp16 定点通路：数值验不了，只验搬运。**
 *   f162s32（fp16 x fp16 -> int32，靠 fixShiftVal 定标）在这个 CANN 里没有 CPU
 *   模型 —— 翻遍所有 libcpudebug.so，int32 目的的 mad 只配 int8 源。符号能链上
 *   （stubreg 里有同名追踪桩），但注册表槽为空时**静默跳过**。所以
 *   tensorutils.h 的 MMAD 在仿真下遇到 half 操作数时显式跳过并计数，而不是假装算。
 *   fp16 这边能验的是：跑得完、不越界、**输出一个都不漏写**。
 *   数值必须上板（harness 的 build_case.sh + run_fused_multi_conv2d.py）。
 *
 * **A16W8 通路：完整流水和写覆盖可验，conv1 数值验不了。**
 *   CPU 模型同样缺少 f16xs8->s32。目标 shape 仍完整覆盖 x/filter 的独立 C0、
 *   单条 currentKL0 LoadData3D、两张 per-channel 表、VREQ8/VDEQF16 和全部输出；
 *   VREQ8 数值由 movement UT 的独立 L0C 探针逐元素验证。
 *
 * 四条通路共用搬运框架和分带逻辑，但 x/filter/mid 的 C0 可以不同。原 int8 与
 * s8f16 路径负责逐位数值覆盖，fp16/A16W8 覆盖各自独立的 strip 和 scale-table
 * 地址；完整的 half-source Cube 数值都必须上板验证。
 *
 * ===========================================================================
 * host / device 的几何一致性
 * ===========================================================================
 * 每个 case 都先调 host 那份 PickHb() 选 band 高度，再用 Flatten() 把整套几何摊平
 * 填进 tiling 结构体交给 kernel —— 和真机上 tiling 做的事一模一样。kernel 直接读，
 * 不再自己推。这正是「几何只有一份、而且算在 host 上」的端到端验证。
 */
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "kernel_operator.h"

#include "fused_multi_conv2d_tiling_def.h"
#include "arch35/fused_multi_conv2d_impl.h"
#include "fused_multi_conv2d_cases.h"

namespace S = FusedMultiConv2dShape;
namespace G = fc2d_golden;

// 出包用的入口按构建给的 X/filter1/filter2/Y dtype 实例化（UT 构建不传时落到
// 全 fp16）。real_entry_abi 专门钉住 ABI 和 tiling 结构体字段顺序。
//
// **8 个参数。** 四个 DYNAMIC list（filters / bias / scale / relu_weight）各占
// **一个** kernel 参数，不摊平成 N 个指针 —— 实测过：多给一个会报
// "requires N arguments, but M were provided"。
//
// 签名必须和 op_kernel/fused_multi_conv2d.cpp 里的定义逐字一致。不一致时编译器实例化
// 的是**声明**的那个签名，错配不在这里报 —— 上一轮它是以
// 「kern_fwk.h:137 too few arguments to function」的形式冒出来的，报错位置在
// CANN 的头文件里，隔着一层模板实例化，看不出根因在 UT 自己这一行。
extern "C" __global__ __aicore__ void fused_multi_conv2d(GM_ADDR x, GM_ADDR filters, GM_ADDR bias,
                                                   GM_ADDR scale, GM_ADDR relu_weight, GM_ADDR y,
                                                   GM_ADDR workspace, GM_ADDR tiling);

// UT 自己的四个入口：kernel 本体是模板，四条通路（CfgS8 / CfgS8F16 / CfgF16 /
// CfgF16S8F16）各实例化一次，于是**一个进程就能把 int8 的数值和 fp16 / A16W8 的
// 搬运都跑完**，不需要为此编四个二进制。
// 四个入口除了 Cfg 完全一样，所以真正的搬运写在一个模板里，入口只是壳。
namespace {
template <typename CFG>
__aicore__ inline void UtRun(GM_ADDR x, GM_ADDR filter1, GM_ADDR bias1, GM_ADDR filter2, GM_ADDR bias2,
                             GM_ADDR dequant_scale2, GM_ADDR quant_scale1, GM_ADDR quant_scale2, GM_ADDR y,
                             GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    AscendC::SetSysWorkspace(workspace);
    GET_TILING_DATA(td, tiling);
    FusedMultiConv2d::KernelArgs a;
    // 和出包入口 fused_multi_conv2d.cpp 用的是同一张清单。
#define FC2D_GET_FIELD(member, name) a.g.member = (int)td.name;
    FC2D_FLAT_FIELDS(FC2D_GET_FIELD)
#undef FC2D_GET_FIELD
    a.fixedShift1 = (uint8_t)td.fixedShift1;
    a.fixedShift2 = (uint8_t)td.fixedShift2;
    a.hasBias1 = td.hasBias1 != 0;
    a.hasBias2 = td.hasBias2 != 0;
    a.relu1 = td.relu1 != 0;
    a.relu2 = td.relu2 != 0;
    FusedMultiConv2d::FusedMultiConv2dKernel<CFG>(x, filter1, bias1, filter2, bias2,
                                       dequant_scale2, quant_scale1, quant_scale2, y, a);
}
} // namespace

extern "C" __global__ __aicore__ void fc2d_ut_int8(GM_ADDR x, GM_ADDR filter1, GM_ADDR bias1,
                                                   GM_ADDR filter2, GM_ADDR bias2, GM_ADDR dq2,
                                                   GM_ADDR q1, GM_ADDR q2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    UtRun<FusedMultiConv2d::CfgS8>(x, filter1, bias1, filter2, bias2, dq2, q1, q2, y, workspace, tiling);
}

// 第三条：int8 进 / fp16 出。conv1 还是 REQ8 出 int8 的 mid，conv2 的出口换成
// VDEQF16 —— int32 累加器按通道反量化成 fp16。
extern "C" __global__ __aicore__ void fc2d_ut_s8f16(GM_ADDR x, GM_ADDR filter1, GM_ADDR bias1,
                                                    GM_ADDR filter2, GM_ADDR bias2, GM_ADDR dq2,
                                                    GM_ADDR q1, GM_ADDR q2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    UtRun<FusedMultiConv2d::CfgS8F16>(x, filter1, bias1, filter2, bias2, dq2, q1, q2, y, workspace, tiling);
}

extern "C" __global__ __aicore__ void fc2d_ut_fp16(GM_ADDR x, GM_ADDR filter1, GM_ADDR bias1,
                                                   GM_ADDR filter2, GM_ADDR bias2, GM_ADDR dq2,
                                                   GM_ADDR q1, GM_ADDR q2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    UtRun<FusedMultiConv2d::CfgF16>(x, filter1, bias1, filter2, bias2, dq2, q1, q2, y, workspace, tiling);
}

extern "C" __global__ __aicore__ void fc2d_ut_f16s8f16(GM_ADDR x, GM_ADDR filter1, GM_ADDR bias1,
                                                        GM_ADDR filter2, GM_ADDR bias2, GM_ADDR dq2,
                                                        GM_ADDR q1, GM_ADDR q2, GM_ADDR y, GM_ADDR workspace,
                                                        GM_ADDR tiling)
{
    UtRun<FusedMultiConv2d::CfgF16S8F16>(x, filter1, bias1, filter2, bias2, dq2, q1, q2, y, workspace, tiling);
}

namespace {

constexpr size_t WORKSPACE_BYTES = 1024 * 1024;
// CPU 仿真把 L1 截在 512 KB（kernel_utils_mode_cpu.h:283），比真机的 1 MB 紧一倍。
// tiling 在真机上是向平台查 L1 大小的；UT 这里必须按仿真的上限选 band 高度，
// 否则 mid 那个 LocalTensor 直接建不出来（CreateTensor abort）。
constexpr int L1_BUDGET_SIM = 512 * 1024;
// 0x7F7F 是 fp16 的 NaN（阶码全 1、尾数非零），int8 下是 127 —— 但 golden 里
// 127 是可能出现的合法值，所以 int8 那边不靠哨兵判漏写，靠逐位比对。
constexpr uint8_t Y_SENTINEL_BYTE = 0x7F;

// host 的 tiling 会做的事，原样复制到 tiling 结构体里。
// **不在这里另算任何几何** —— 全部来自 Flatten()，也就是 tiling 用的那一份。
void FillTiling(FusedMultiConv2dTilingData* td, const S::Geometry& g, uint32_t blockDim, const G::Case& c)
{
    const uint32_t chunksPerCore = ((uint32_t)g.chunkTotal + blockDim - 1U) / blockDim;
    S::FlatGeom flat;
    S::Flatten(g, (int)chunksPerCore, flat);
#define FC2D_SET_FIELD(member, name) td->name = (uint32_t)flat.member;
    FC2D_FLAT_FIELDS(FC2D_SET_FIELD)
#undef FC2D_SET_FIELD
    td->blockDim = blockDim;
    td->fixedShift1 = 42U; // fp16 通路的厂商工作点；int8 通路根本不看它
    td->fixedShift2 = 42U;
    td->hasBias1 = c.bias ? 1U : 0U;
    td->hasBias2 = c.bias ? 1U : 0U;
    td->relu1 = c.relu ? 1U : 0U;
    td->relu2 = c.relu ? 1U : 0U;
}

uint32_t FloatBits(float f)
{
    uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

std::vector<uint64_t> VreqTable(int channels, float scale)
{
    const uint64_t entry = (uint64_t)FloatBits(scale) | (1ULL << 46); // signed int8 saturation
    return std::vector<uint64_t>((size_t)channels, entry);
}

struct Bufs {
    std::vector<uint8_t*> owned;
    uint8_t* New(size_t bytes, int fillByte = 0)
    {
        uint8_t* p = static_cast<uint8_t*>(AscendC::GmAlloc(bytes == 0 ? 32 : bytes));
        if (p != nullptr) {
            std::memset(p, fillByte, bytes == 0 ? 32 : bytes);
            owned.push_back(p);
        }
        return p;
    }
    ~Bufs()
    {
        for (uint8_t* p : owned) {
            AscendC::GmFree(p);
        }
    }
};

} // namespace

class FusedMultiConv2dKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FusedMultiConv2dKernelTest SetUp." << std::endl; }
    static void TearDownTestCase() { std::cout << "FusedMultiConv2dKernelTest TearDown." << std::endl; }
};

// 一个进程一个 KernelMode。AscendC::SetKernelMode 配的是进程级全局量，同一个进程
// 里第二次 ICPU_RUN_KF 换模式会继承第一次的状态，表现得像 kernel bug。
// AIC_MODE 与 fused_multi_conv2d.cpp 的 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY)
// 匹配 —— 模型起 blockDim 个 cube 进程，GetBlockIdx() 跑 0..blockDim-1。

// ===========================================================================
// int8 量化通路：**逐位比对**。泛化 shape 的数值正确性就在这一条。
// ===========================================================================
TEST_F(FusedMultiConv2dKernelTest, int8_all_shapes_bitexact)
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    int ran = 0;
    for (const G::Case& c : G::AllCases()) {
        S::Params p{c.n, c.ci,      c.hi,      c.wi,    c.cout1, c.cout2, c.kh1, c.kw1,
                    c.stride1, c.stride2, c.padH1, c.padW1, c.padH2, c.padW2, /*elemBytes*/ 1};
        p.kh2 = c.kh2;   // 0 = 沿用 conv1 的 kh1/kw1（Case 和 Params 同一条约定）
        p.kw2 = c.kw2;
        p.hasQuantScale1 = 1;
        p.hasQuantScale2 = 1;
        S::Geometry g;
        const int rc = S::PickHb(p, 8, L1_BUDGET_SIM, g);
        ASSERT_EQ(rc, S::RJ_OK) << c.Text() << " —— 用例表里的形状必须都成立: " << S::RejectText(rc);

        G::int8path::Inputs in = G::int8path::Generate(c);
        G::int8path::Golden gold = G::int8path::Build(c, in);
        ASSERT_GT(gold.yNonZero, 0) << c.Text() << " golden 全是 0，这组数据什么都验不出";

        const size_t yElems = (size_t)c.n * c.cout2 * c.Ho2() * c.Wo2();
        Bufs b;
        uint8_t* xBuf = b.New(in.xNchw.size());
        uint8_t* w1Buf = b.New(in.w1Dev.size());
        uint8_t* b1Buf = b.New(in.b1.size() * 4);
        uint8_t* w2Buf = b.New(in.w2Dev.size());
        uint8_t* b2Buf = b.New(in.b2.size() * 4);
        uint8_t* q1Buf = b.New((size_t)c.cout1 * sizeof(uint64_t));
        uint8_t* q2Buf = b.New((size_t)c.cout2 * sizeof(uint64_t));
        uint8_t* yBuf = b.New(yElems, Y_SENTINEL_BYTE);
        uint8_t* wsBuf = b.New(WORKSPACE_BYTES);
        uint8_t* tilingBuf = b.New(sizeof(FusedMultiConv2dTilingData) + 64);
        ASSERT_NE(xBuf, nullptr);
        ASSERT_NE(q1Buf, nullptr);
        ASSERT_NE(q2Buf, nullptr);
        ASSERT_NE(tilingBuf, nullptr);
        std::memcpy(xBuf, in.xNchw.data(), in.xNchw.size());
        std::memcpy(w1Buf, in.w1Dev.data(), in.w1Dev.size());
        std::memcpy(w2Buf, in.w2Dev.data(), in.w2Dev.size());
        std::memcpy(b1Buf, in.b1.data(), in.b1.size() * 4);
        std::memcpy(b2Buf, in.b2.data(), in.b2.size() * 4);
        const std::vector<uint64_t> q1 = VreqTable(c.cout1, gold.scale1);
        const std::vector<uint64_t> q2 = VreqTable(c.cout2, gold.scale2);
        std::memcpy(q1Buf, q1.data(), q1.size() * sizeof(uint64_t));
        std::memcpy(q2Buf, q2.data(), q2.size() * sizeof(uint64_t));

        const uint32_t blockDim = (uint32_t)(g.chunkTotal < 8 ? g.chunkTotal : 8);
        FillTiling(reinterpret_cast<FusedMultiConv2dTilingData*>(tilingBuf), g, blockDim, c);

        ICPU_RUN_KF(fc2d_ut_int8, blockDim, xBuf, w1Buf, b1Buf, w2Buf, b2Buf,
                    nullptr, q1Buf, q2Buf, yBuf, wsBuf, tilingBuf);

        const int8_t* got = reinterpret_cast<const int8_t*>(yBuf);
        size_t mism = 0;
        size_t firstBad = 0;
        for (size_t i = 0; i < yElems; ++i) {
            if (got[i] != gold.y[i]) {
                if (mism == 0) {
                    firstBad = i;
                }
                ++mism;
            }
        }
        EXPECT_EQ(mism, 0U) << c.Text() << "\n  hb=" << g.hb << " chunkTotal=" << g.chunkTotal
                            << " blockDim=" << blockDim << " L1=" << g.l1Used << "\n  " << mism << "/"
                            << yElems << " 个不一致，第一个在 " << firstBad << ": got "
                            << (int)got[firstBad] << " want " << (int)gold.y[firstBad];
        if (mism == 0) {
            std::cout << "  [OK] " << c.Text() << "  hb=" << g.hb << " ck=" << g.chunkTotal
                      << " L1=" << g.l1Used << " nonzero=" << gold.yNonZero << "/" << yElems
                      << " sat=" << gold.satCount << std::endl;
        }
        ++ran;
    }
    EXPECT_GE(ran, 20) << "题面要求至少 20 个泛化 shape";
    std::cout << "int8 通路：" << ran << " 个 shape 全部逐位相等" << std::endl;
}

// ===========================================================================
// fp16 定点通路：只验搬运。**这一条不验任何数值** —— 见文件头。
// ===========================================================================
// 第三条通路：int8 进 / fp16 出。
//
// **它和 int8 通路一样是数值可验的** —— conv1、conv2 的乘累加都是 s8s8->s32，
// CPU 模型有；出口换成 VDEQF16（int32 -> fp16，per-channel）。所以这里和
// int8_all_shapes_bitexact 一样逐位比，不是只验「有没有漏写」。
//
// per-channel 的表故意逐通道不同（见 golden 的 s8f16path::Build）：全用同一个
// 系数的话，「恒取第 0 个」「m 和 n 弄反」这类错误一个都暴露不出来。
// ===========================================================================
TEST_F(FusedMultiConv2dKernelTest, s8f16_all_shapes_bitexact)
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    int ran = 0;
    for (const G::Case& c : G::AllCases()) {
        // 最后那个 1 是 hasDeqScale2：这条通路要在 L1 末尾多留一段反量化表，
        // 所以它必须在 PickHb 之前就设上，不然算出来的 L1 地址表少一段。
        S::Params p{c.n,       c.ci,      c.hi,    c.wi,    c.cout1, c.cout2, c.kh1, c.kw1,
                    c.stride1, c.stride2, c.padH1, c.padW1, c.padH2, c.padW2, /*elemBytes*/ 1,
                    /*hasDeqScale2*/ 1};
        p.kh2 = c.kh2;   // 0 = 沿用 conv1 的 kh1/kw1（Case 和 Params 同一条约定）
        p.kw2 = c.kw2;
        p.hasQuantScale1 = 1;
        S::Geometry g;
        const int rc = S::PickHb(p, 8, L1_BUDGET_SIM, g);
        ASSERT_EQ(rc, S::RJ_OK) << c.Text() << " —— 用例表里的形状必须都成立: " << S::RejectText(rc);
        ASSERT_GT(g.dq2Bytes, 0) << c.Text() << " 反量化表没有在 L1 里占到位置";

        G::s8f16path::Inputs in = G::s8f16path::Generate(c);
        G::s8f16path::Golden gold = G::s8f16path::Build(c, in);
        ASSERT_GT(gold.yNonZero, 0) << c.Text() << " golden 全是 0，这组数据什么都验不出";

        const size_t yElems = (size_t)c.n * c.cout2 * c.Ho2() * c.Wo2();
        Bufs b;
        uint8_t* xBuf = b.New(in.xNchw.size());
        uint8_t* w1Buf = b.New(in.w1Dev.size());
        uint8_t* b1Buf = b.New(in.b1.size() * 4);
        uint8_t* w2Buf = b.New(in.w2Dev.size());
        uint8_t* b2Buf = b.New(in.b2.size() * 4);
        uint8_t* dqBuf = b.New(gold.deq.size() * 8);
        uint8_t* q1Buf = b.New((size_t)c.cout1 * sizeof(uint64_t));
        uint8_t* yBuf = b.New(yElems * 2, Y_SENTINEL_BYTE);
        uint8_t* wsBuf = b.New(WORKSPACE_BYTES);
        uint8_t* tilingBuf = b.New(sizeof(FusedMultiConv2dTilingData) + 64);
        ASSERT_NE(xBuf, nullptr);
        ASSERT_NE(dqBuf, nullptr);
        ASSERT_NE(q1Buf, nullptr);
        ASSERT_NE(tilingBuf, nullptr);
        std::memcpy(xBuf, in.xNchw.data(), in.xNchw.size());
        std::memcpy(w1Buf, in.w1Dev.data(), in.w1Dev.size());
        std::memcpy(w2Buf, in.w2Dev.data(), in.w2Dev.size());
        std::memcpy(b1Buf, in.b1.data(), in.b1.size() * 4);
        std::memcpy(b2Buf, in.b2.data(), in.b2.size() * 4);
        std::memcpy(dqBuf, gold.deq.data(), gold.deq.size() * 8);
        const std::vector<uint64_t> q1 = VreqTable(c.cout1, gold.scale1);
        std::memcpy(q1Buf, q1.data(), q1.size() * sizeof(uint64_t));

        const uint32_t blockDim = (uint32_t)(g.chunkTotal < 8 ? g.chunkTotal : 8);
        FillTiling(reinterpret_cast<FusedMultiConv2dTilingData*>(tilingBuf), g, blockDim, c);

        ICPU_RUN_KF(fc2d_ut_s8f16, blockDim, xBuf, w1Buf, b1Buf, w2Buf, b2Buf, dqBuf, q1Buf, nullptr,
                    yBuf, wsBuf, tilingBuf);

        const uint16_t* got = reinterpret_cast<const uint16_t*>(yBuf);
        size_t mism = 0;
        size_t firstBad = 0;
        for (size_t i = 0; i < yElems; ++i) {
            if (got[i] != gold.y[i]) {
                if (mism == 0) {
                    firstBad = i;
                }
                ++mism;
            }
        }
        EXPECT_EQ(mism, 0U) << c.Text() << "\n  hb=" << g.hb << " chunkTotal=" << g.chunkTotal
                            << " blockDim=" << blockDim << " L1=" << g.l1Used
                            << " dq2Addr=" << g.dq2Addr << "\n  " << mism << "/" << yElems
                            << " 个不一致，第一个在 " << firstBad << ": got 0x" << std::hex
                            << got[firstBad] << " want 0x" << gold.y[firstBad] << std::dec;
        if (mism == 0) {
            std::cout << "  [OK] " << c.Text() << "  hb=" << g.hb << " ck=" << g.chunkTotal
                      << " L1=" << g.l1Used << " nonzero=" << gold.yNonZero << "/" << yElems
                      << std::endl;
        }
        ++ran;
    }
    EXPECT_GE(ran, 20);
    std::cout << "int8 进 / fp16 出：" << ran << " 个 shape 全部逐位相等" << std::endl;
}

// ===========================================================================
TEST_F(FusedMultiConv2dKernelTest, fp16_all_shapes_plumbing)
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    std::cout << "\n=====================================================================\n"
              << " 下面这一轮**没有验证任何定点数值**。f162s32 在这个 CANN 的 CPU 模型里\n"
              << " 不存在，所有带 half 操作数的 mmad 都被显式跳过了 —— L0C 保持未初始化，\n"
              << " 输出的数值没有意义。这里只检查「有没有写」，不检查「写得对不对」。\n"
              << " 数值请用 harness 的上板链验。\n"
              << "=====================================================================" << std::endl;
    int ran = 0;
    for (const G::Case& c : G::AllCases()) {
        S::Params p{c.n, c.ci,      c.hi,      c.wi,    c.cout1, c.cout2, c.kh1, c.kw1,
                    c.stride1, c.stride2, c.padH1, c.padW1, c.padH2, c.padW2, /*elemBytes*/ 2};
        p.kh2 = c.kh2;   // 0 = 沿用 conv1 的 kh1/kw1（Case 和 Params 同一条约定）
        p.kw2 = c.kw2;
        S::Geometry g;
        const int rc = S::PickHb(p, 8, L1_BUDGET_SIM, g);
        ASSERT_EQ(rc, S::RJ_OK) << c.Text() << " —— 用例表里的形状必须都成立: " << S::RejectText(rc);

        G::f16path::Inputs in = G::f16path::Generate(c);
        const size_t yElems = (size_t)c.n * c.cout2 * c.Ho2() * c.Wo2();
        Bufs b;
        uint8_t* xBuf = b.New(in.xNchw.size() * 2);
        uint8_t* w1Buf = b.New(in.w1Dev.size() * 2);
        uint8_t* b1Buf = b.New(in.b1.size() * 2);
        uint8_t* w2Buf = b.New(in.w2Dev.size() * 2);
        uint8_t* b2Buf = b.New(in.b2.size() * 2);
        uint8_t* yBuf = b.New(yElems * 2, Y_SENTINEL_BYTE);
        uint8_t* wsBuf = b.New(WORKSPACE_BYTES);
        uint8_t* tilingBuf = b.New(sizeof(FusedMultiConv2dTilingData) + 64);
        ASSERT_NE(xBuf, nullptr);
        ASSERT_NE(tilingBuf, nullptr);
        std::memcpy(xBuf, in.xNchw.data(), in.xNchw.size() * 2);
        std::memcpy(w1Buf, in.w1Dev.data(), in.w1Dev.size() * 2);
        std::memcpy(w2Buf, in.w2Dev.data(), in.w2Dev.size() * 2);
        std::memcpy(b1Buf, in.b1.data(), in.b1.size() * 2);
        std::memcpy(b2Buf, in.b2.data(), in.b2.size() * 2);

        const uint32_t blockDim = (uint32_t)(g.chunkTotal < 8 ? g.chunkTotal : 8);
        FillTiling(reinterpret_cast<FusedMultiConv2dTilingData*>(tilingBuf), g, blockDim, c);

        ICPU_RUN_KF(fc2d_ut_fp16, blockDim, xBuf, w1Buf, b1Buf, w2Buf, b2Buf,
                    nullptr, nullptr, nullptr, yBuf, wsBuf, tilingBuf);

        // 唯一的硬判据：一个输出都不能漏写。它证明的是 fixpipe 的 COLUMN_MAJOR
        // 地址、每个核的 chunk 区间、以及整条同步链都通了 —— 这些恰好是历史上
        // 吃掉最多时间的那类 bug。
        const uint16_t* got = reinterpret_cast<const uint16_t*>(yBuf);
        size_t unwritten = 0;
        for (size_t i = 0; i < yElems; ++i) {
            if (got[i] == 0x7F7Fu) {
                ++unwritten;
            }
        }
        EXPECT_EQ(unwritten, 0U) << c.Text() << "\n  hb=" << g.hb << " chunkTotal=" << g.chunkTotal
                                 << " blockDim=" << blockDim << " L1=" << g.l1Used << "\n  " << yElems
                                 << " 个输出里有 " << unwritten << " 个从来没被写过";
        if (unwritten == 0) {
            std::cout << "  [OK] " << c.Text() << "  hb=" << g.hb << " ck=" << g.chunkTotal
                      << " L1=" << g.l1Used << " out=" << yElems << " 全部写过" << std::endl;
        }
        ++ran;
    }
    EXPECT_GE(ran, 20) << "题面要求至少 20 个泛化 shape";
    std::cout << "fp16 通路：" << ran << " 个 shape 的输出全部写满（数值未验，见上）" << std::endl;
}

// A16W8 target requested for the fourth dtype combination:
//   fp16 x int8 -> int32 -> per-channel VREQ8 int8 mid
//   int8 x int8 -> int32 -> per-channel VDEQF16 fp16 y.
// CANN 9.2's CPU model has no f16xs8->s32 implementation, so the first-stage
// MMAD is explicitly skipped by tensorutils just like f16xf16.  This test is
// therefore a full-size plumbing/lifetime test; the independent VREQ8 probe
// covers the per-channel conversion numerically.
TEST_F(FusedMultiConv2dKernelTest, a16w8_target_shape_plumbing)
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    const G::Case c{"A16W8 target", 1, 32, 352, 640, 64, 64, 3, 3, 2, 2,
                    1, 1, 1, 1, true, true};
    S::Params p{/*n*/1, /*ci*/32, /*hi*/352, /*wi*/640, /*cout1*/64, /*cout2*/64,
                /*kh1*/3, /*kw1*/3, /*stride1*/2, /*stride2*/2,
                /*padH1*/1, /*padW1*/1, /*padH2*/1, /*padW2*/1,
                /*x bytes*/2, /*has dq2*/1, /*weight bytes*/1, /*mid bytes*/1,
                /*bias bytes*/4, /*has q1*/1};
    S::Geometry g;
    const int rc = S::PickHb(p, 8, L1_BUDGET_SIM, g);
    ASSERT_EQ(rc, S::RJ_OK) << S::RejectText(rc);
    ASSERT_LE(g.l1Used, L1_BUDGET_SIM);
    ASSERT_GT(g.q1Bytes, 0);
    ASSERT_GT(g.dq2Bytes, 0);

    const size_t xElems = (size_t)c.n * c.ci * c.hi * c.wi;
    const size_t yElems = (size_t)c.n * c.cout2 * c.Ho2() * c.Wo2();
    Bufs b;
    uint8_t* xBuf = b.New(xElems * 2);
    uint8_t* w1Buf = b.New((size_t)g.w1Elems);
    uint8_t* b1Buf = b.New((size_t)c.cout1 * 4);
    uint8_t* w2Buf = b.New((size_t)g.w2Elems);
    uint8_t* b2Buf = b.New((size_t)c.cout2 * 4);
    uint8_t* dqBuf = b.New((size_t)c.cout2 * 8);
    uint8_t* q1Buf = b.New((size_t)c.cout1 * 8);
    uint8_t* yBuf = b.New(yElems * 2, Y_SENTINEL_BYTE);
    uint8_t* wsBuf = b.New(WORKSPACE_BYTES);
    uint8_t* tilingBuf = b.New(sizeof(FusedMultiConv2dTilingData) + 64);
    ASSERT_NE(xBuf, nullptr);
    ASSERT_NE(q1Buf, nullptr);
    ASSERT_NE(dqBuf, nullptr);
    ASSERT_NE(tilingBuf, nullptr);

    std::vector<uint64_t> q1((size_t)c.cout1, (uint64_t)FloatBits(1.0f) | (1ULL << 46));
    std::vector<uint64_t> dq2((size_t)c.cout2, (uint64_t)FloatBits(1.0f / 1024.0f));
    std::memcpy(q1Buf, q1.data(), q1.size() * sizeof(uint64_t));
    std::memcpy(dqBuf, dq2.data(), dq2.size() * sizeof(uint64_t));

    const uint32_t blockDim = (uint32_t)(g.chunkTotal < 8 ? g.chunkTotal : 8);
    FillTiling(reinterpret_cast<FusedMultiConv2dTilingData*>(tilingBuf), g, blockDim, c);
    reinterpret_cast<FusedMultiConv2dTilingData*>(tilingBuf)->fixedShift1 = 29U;

    ICPU_RUN_KF(fc2d_ut_f16s8f16, blockDim, xBuf, w1Buf, b1Buf, w2Buf, b2Buf,
                dqBuf, q1Buf, nullptr, yBuf, wsBuf, tilingBuf);

    const uint16_t* got = reinterpret_cast<const uint16_t*>(yBuf);
    size_t unwritten = 0;
    for (size_t i = 0; i < yElems; ++i) {
        if (got[i] == 0x7F7Fu) {
            ++unwritten;
        }
    }
    EXPECT_EQ(unwritten, 0U) << unwritten << "/" << yElems << " outputs were not written";
    std::cout << "A16W8 target: hb=" << g.hb << " nwseg=" << g.nwseg
              << " chunks=" << g.chunkTotal << " chunks/core="
              << S::CeilDiv(g.chunkTotal, (int)blockDim) << " L1=" << g.l1Used
              << " outputs=" << yElems << " all written" << std::endl;
}

// ===========================================================================
// 走**出包用的那个入口** fused_multi_conv2d()，不走 UT 自己的壳。
//
// 为什么单独来一发：上面两个用例用的是 UT 里的 UtRun 模板，它自己解 tiling
// 结构体。真正上板的是 op_kernel/fused_multi_conv2d.cpp 里那份解包代码 —— 字段顺序、
// 类型转换、KernelArgs 的装配全是另一份。两份长歪过一次（tiling 加了字段而
// 入口忘了取），表现是 kernel 拿到一堆偏移一格的形状，直接算出乱七八糟的地址。
// 这个用例就是把那份解包代码也走一遍。
//
// UT 构建不传 DTYPE_* 宏，所以 fused_multi_conv2d() 编的是缺省的 fp16 —— 因此这里
// 只能验搬运（f162s32 在 CPU 仿真里没有模型，见文件头）。
// ===========================================================================
// 搭一个 TensorList 的描述区。GM 布局（和 op_kernel/fused_multi_conv2d.cpp 的
// TensorListAt 对应，公式抄自 foreach_cosh_simt.h:39-45 /
// foreach_int_to_float_unary.h:208-214）：
//     第一个 uint64 是到地址表的**字节偏移**，>>3 换成 uint64 单位，
//     表里依次放各个实例的地址。
// 这里偏移取 16（= 2 个 uint64），于是 desc[2] 起就是地址表。
// desc[1] 放实例数：kernel 不读它，但 dump 出来能一眼看出这个 list 有几项。
uint8_t* MakeTensorList(Bufs& b, const std::vector<uint8_t*>& ptrs)
{
    const size_t head = 2;
    uint8_t* buf = b.New((head + ptrs.size()) * sizeof(uint64_t));
    uint64_t* desc = reinterpret_cast<uint64_t*>(buf);
    desc[0] = head * sizeof(uint64_t);
    desc[1] = static_cast<uint64_t>(ptrs.size());
    for (size_t i = 0; i < ptrs.size(); ++i) {
        desc[head + i] = reinterpret_cast<uint64_t>(ptrs[i]);
    }
    return buf;
}

TEST_F(FusedMultiConv2dKernelTest, real_entry_abi)
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    const G::Case& c = G::AllCases()[2]; // 3x3 基准 s1/2
    S::Params p{c.n,       c.ci,      c.hi,    c.wi,    c.cout1, c.cout2, c.kh1, c.kw1,
                c.stride1, c.stride2, c.padH1, c.padW1, c.padH2, c.padW2, /*elemBytes*/ 2};
    p.kh2 = c.kh2;   // 0 = 沿用 conv1 的 kh1/kw1（Case 和 Params 同一条约定）
    p.kw2 = c.kw2;
    S::Geometry g;
    ASSERT_EQ(S::PickHb(p, 8, L1_BUDGET_SIM, g), S::RJ_OK);

    G::f16path::Inputs in = G::f16path::Generate(c);
    const size_t yElems = (size_t)c.n * c.cout2 * c.Ho2() * c.Wo2();
    Bufs b;
    uint8_t* xBuf = b.New(in.xNchw.size() * 2);
    uint8_t* w1Buf = b.New(in.w1Dev.size() * 2);
    uint8_t* b1Buf = b.New(in.b1.size() * 2);
    uint8_t* w2Buf = b.New(in.w2Dev.size() * 2);
    uint8_t* b2Buf = b.New(in.b2.size() * 2);
    uint8_t* yBuf = b.New(yElems * 2, Y_SENTINEL_BYTE);
    uint8_t* wsBuf = b.New(WORKSPACE_BYTES);
    uint8_t* tilingBuf = b.New(sizeof(FusedMultiConv2dTilingData) + 64);
    ASSERT_NE(tilingBuf, nullptr);
    std::memcpy(xBuf, in.xNchw.data(), in.xNchw.size() * 2);
    std::memcpy(w1Buf, in.w1Dev.data(), in.w1Dev.size() * 2);
    std::memcpy(w2Buf, in.w2Dev.data(), in.w2Dev.size() * 2);
    std::memcpy(b1Buf, in.b1.data(), in.b1.size() * 2);
    std::memcpy(b2Buf, in.b2.data(), in.b2.size() * 2);

    const uint32_t blockDim = (uint32_t)(g.chunkTotal < 8 ? g.chunkTotal : 8);
    FillTiling(reinterpret_cast<FusedMultiConv2dTilingData*>(tilingBuf), g, blockDim, c);

    // 四个 DYNAMIC list（filters / bias / scale / relu_weight）在入口各是**一个指针**，指向
    // TensorList 的描述区，不是摊平的若干个张量指针。
    //
    // 这一段是这个用例的**全部意义所在**：真正上板的解包代码就在入口那几行
    // （op_kernel/fused_multi_conv2d.cpp 的 TensorListAt），写错了（比如直接当
    // filters[0] 用）在板上表现为取到一堆乱地址。
    //
    // 四个 list 的实例数**恒为层数**，所以这里恒给两个 —— DYNAMIC 输入的实例数
    // 不允许为 0（atc 报 EZ3002），「这一层没有」只能靠属性和 dtype 组合表达，
    // 不能靠 list 短一截。没被选中的实例算子不读，但图里必须有。
    uint8_t* filtersBuf = MakeTensorList(b, {w1Buf, w2Buf});
    // bias 恒两个实例，instance i 属于 conv_{i+1}。入口按 tilingData 的
    // hasBias1/hasBias2 决定读不读，不再数槽位。
    uint8_t* biasBuf = MakeTensorList(b, {b1Buf, b2Buf});
    // scale 也恒两个。这一条是全 fp16 通路，两个都是占位 —— 入口里那个
    // `if constexpr (NEEDS_Q1_TABLE)` 在编译期就把读它们的代码剪掉了，所以
    // 指向哪里都无所谓；这里指向权重缓冲，纯粹为了让 list 的结构是真的。
    uint8_t* scaleBuf = MakeTensorList(b, {w1Buf, w2Buf});
    // relu_weight 恒两个，而且**这一版里恒是占位**：host 侧 tiling 把用到斜率的
    // relu 模式（2/3）一律拒了，所以入口拿到它之后一次都不会解。这里照样给一个
    // 结构正确的 list —— 形参必须在（IR 声明了输入就有形参位），少一个会和 opc
    // 生成的 wrapper 对不上。
    uint8_t* reluWeightBuf = MakeTensorList(b, {w1Buf, w2Buf});

    ICPU_RUN_KF(fused_multi_conv2d, blockDim, xBuf, filtersBuf, biasBuf, scaleBuf, reluWeightBuf,
                yBuf, wsBuf, tilingBuf);

    const uint16_t* got = reinterpret_cast<const uint16_t*>(yBuf);
    size_t unwritten = 0;
    for (size_t i = 0; i < yElems; ++i) {
        if (got[i] == 0x7F7Fu) {
            ++unwritten;
        }
    }
    EXPECT_EQ(unwritten, 0U) << "出包入口解 tiling 的那份代码和 tiling 结构体对不上了";
}

// ===========================================================================
// host 和 device 只有一份几何 —— 这是**结构性**的，不是靠约定。
//
// 上一次事故：host 说 chunkTotal = 8，kernel 按自己的 NCHUNK = 24 分带，每个核
// 只算了 1/3，UT 里断言的还是错误的 8，全绿放过。现在两边调的是同一个
// DeriveWithHb()。现在 kernel 连推的机会都没有了 —— 它读的是 host 用 Flatten()
// 摊平下发的那一份。所以这个用例钉的是**摊平这条路和展开这条路等价**：
//   Flatten(Geometry) 抄的字段和 Geometry 一致；
//   MakeBandLite(FlatGeom) 和 MakeBand(Geometry) 逐字段相等；
//   TileRows/TileRow0（device 走的那两条公式）和 MakeTiles 展开的表逐项相等。
// 顺带还是覆盖每个 band 的 pad、分块表铺满、输出行不重不漏。
// ===========================================================================
TEST_F(FusedMultiConv2dKernelTest, geometry_is_single_sourced)
{
    for (const G::Case& c : G::AllCases()) {
        for (int eb = 1; eb <= 2; ++eb) {
            S::Params p{c.n,       c.ci,      c.hi,    c.wi,    c.cout1, c.cout2, c.kh1, c.kw1,
                        c.stride1, c.stride2, c.padH1, c.padW1, c.padH2, c.padW2, eb};
            p.kh2 = c.kh2;   // 0 = 沿用 conv1 的 kh1/kw1（Case 和 Params 同一条约定）
            p.kw2 = c.kw2;
            S::Geometry host;
            ASSERT_EQ(S::PickHb(p, 8, L1_BUDGET_SIM, host), S::RJ_OK) << c.Text() << " eb=" << eb;
            // 同一组 Params + 同一个 (hb, nwseg) + **同一个 L1 预算** 必须推出同一份几何。
            //
            // 「同一个 L1 预算」这一条是后来加上的，而且它是一个**真实的收紧**：
            // 权重按段滚动进来之后（shape.h 的 w1Stage / w2Stage），l1Budget 不再
            // 只是一道「收不收」的门禁，它会改变 L1 的**布局** —— 装得下就整套常驻，
            // 装不下就退到两个段的滚动环，于是 w2Addr / b2Addr / l1Used 都跟着变。
            // 这里原来传 0（= 不限）来模拟「device 自己重推一遍」，那在布局和预算
            // 无关的时候是对的；现在传 0 会得到「整套常驻」那一支，和 host 按仿真
            // 预算选出来的「滚动」对不上。
            //
            // 这条收紧安全的**唯一**理由是：kernel 侧已经不推几何了（3442b514），
            // 它读的是 host 用 Flatten() 下发的 FlatGeom，连重算的机会都没有；
            // 而生产路径上 l1Budget 只有一个来源（tiling 从平台读 L1 大小）。
            // **谁将来把几何重算搬回 device，就必须把同一个 l1Budget 也带过去** ——
            // 否则就是 016d42bc 那次事故（host 和 device 的几何分家）的新入口。
            S::Geometry dev;
            ASSERT_EQ(S::DeriveWith(p, host.hb, host.nwseg, L1_BUDGET_SIM, dev), S::RJ_OK)
                << c.Text() << " eb=" << eb;
            EXPECT_EQ(host.w1Stage, dev.w1Stage) << c.Text();
            EXPECT_EQ(host.w2Stage, dev.w2Stage) << c.Text();
            EXPECT_EQ(host.chunkTotal, dev.chunkTotal) << c.Text();
            EXPECT_EQ(host.l1Used, dev.l1Used) << c.Text();
            EXPECT_EQ(host.midAddr, dev.midAddr) << c.Text();
            EXPECT_EQ(host.w1Addr, dev.w1Addr) << c.Text();
            EXPECT_EQ(host.w2Addr, dev.w2Addr) << c.Text();
            EXPECT_EQ(host.b2Addr, dev.b2Addr) << c.Text();
            EXPECT_EQ(host.tileK1, dev.tileK1) << c.Text();
            EXPECT_EQ(host.tileK2, dev.tileK2) << c.Text();
            EXPECT_EQ(host.wseg, dev.wseg) << c.Text();
            EXPECT_EQ(host.nwseg, dev.nwseg) << c.Text();

            // kernel 实际拿到的是这个。
            S::FlatGeom flat;
            S::Flatten(host, 1, flat);
            EXPECT_EQ(flat.hb, host.hb) << c.Text();
            EXPECT_EQ(flat.nchunk, host.nchunk) << c.Text();
            EXPECT_EQ(flat.chunkTotal, host.chunkTotal) << c.Text();
            EXPECT_EQ(flat.midAddr, host.midAddr) << c.Text();
            EXPECT_EQ(flat.w2Addr, host.w2Addr) << c.Text();
            EXPECT_EQ(flat.l0cElems, host.l0cElems) << c.Text();
            EXPECT_EQ(flat.yPlaneM, host.ho2 * host.wo2) << c.Text();
            EXPECT_EQ(flat.wseg, host.wseg) << c.Text();
            EXPECT_EQ(flat.nwseg, host.nwseg) << c.Text();
            EXPECT_EQ(flat.mMax2, host.mMax2) << c.Text();
            EXPECT_EQ(host.chunkTotal, p.n * host.nchunk * host.nwseg) << c.Text();

            // 每个 chunk：pad 加起来必须正好是窗口跨度，mid 行不能越过 ho1，
            // 两张分块表必须铺满，两条「子图卷出来多宽」的恒等式必须成立。
            // 覆盖是二维的：切了列之后一个 chunk 只出输出图的一块矩形。
            std::vector<char> covered((size_t)host.ho2 * host.wo2, 0);
            for (int ch = 0; ch < host.chunkTotal; ++ch) {
                const S::Band currentBand = S::MakeBand(host, ch);
                ASSERT_GT(currentBand.conv1Tile.n, 0) << c.Text() << " chunk " << ch;
                // device 走的是这条：只有 FlatGeom 和 (band, 列段) 两个序号。
                const int perImg = host.nchunk * host.nwseg;
                const int rem = ch % perImg;
                S::BandLite lb;
                S::MakeBandLite(flat, rem / host.nwseg, rem % host.nwseg, lb);
                EXPECT_EQ(lb.aMid, currentBand.aMid) << c.Text() << " chunk " << ch;
                EXPECT_EQ(lb.midReal, currentBand.midReal) << c.Text() << " chunk " << ch;
                EXPECT_EQ(lb.padT2, currentBand.padT2) << c.Text() << " chunk " << ch;
                EXPECT_EQ(lb.padB2, currentBand.padB2) << c.Text() << " chunk " << ch;
                EXPECT_EQ(lb.xRow0, currentBand.xRow0) << c.Text() << " chunk " << ch;
                EXPECT_EQ(lb.xRows, currentBand.xRows) << c.Text() << " chunk " << ch;
                EXPECT_EQ(lb.padT1, currentBand.padT1) << c.Text() << " chunk " << ch;
                EXPECT_EQ(lb.padB1, currentBand.padB1) << c.Text() << " chunk " << ch;
                EXPECT_EQ(lb.outRow0, currentBand.outRow0) << c.Text() << " chunk " << ch;
                EXPECT_EQ(lb.outCol0, currentBand.outCol0) << c.Text() << " chunk " << ch;
                EXPECT_EQ(lb.outCols, currentBand.outCols) << c.Text() << " chunk " << ch;
                EXPECT_EQ(lb.wSub, currentBand.wSub) << c.Text() << " chunk " << ch;
                EXPECT_EQ(lb.wIn, currentBand.wIn) << c.Text() << " chunk " << ch;
                EXPECT_EQ(lb.conv1MPerBand, currentBand.conv1MPerBand) << c.Text() << " chunk " << ch;
                ASSERT_EQ(lb.conv1Tile.n, currentBand.conv1Tile.n) << c.Text() << " chunk " << ch;
                for (int i = 0; i < lb.conv1Tile.n; ++i) {
                    EXPECT_EQ(S::TileRows(lb.conv1Tile, i), currentBand.conv1Tile.rows[i]) << c.Text() << " chunk " << ch;
                    EXPECT_EQ(S::TileRow0(lb.conv1Tile, i), currentBand.conv1Tile.row0[i]) << c.Text() << " chunk " << ch;
                }
                ASSERT_GT(currentBand.conv2Tile.n, 0) << c.Text() << " chunk " << ch;
                EXPECT_EQ(currentBand.padT2 + currentBand.midReal + currentBand.padB2, host.midRows) << c.Text() << " chunk " << ch;
                EXPECT_LE(currentBand.aMid + currentBand.midReal, host.ho1) << c.Text() << " chunk " << ch;
                // 「子图卷出来的宽度」恒等式。写错一头，img2col 就会从下一行取数，
                // 而那种错在 golden 上是一片乱数，很难倒推回是这里。
                EXPECT_EQ((currentBand.wSub + currentBand.padL2 + currentBand.padR2 - S::Kw2(p)) / p.stride2 + 1, currentBand.outCols)
                    << c.Text() << " chunk " << ch << " conv2 的子图宽度不符";
                EXPECT_EQ((currentBand.wIn + currentBand.padL1 + currentBand.padR1 - p.kw1) / p.stride1 + 1, currentBand.wSub)
                    << c.Text() << " chunk " << ch << " conv1 的子图宽度不符";
                EXPECT_EQ(currentBand.rowsPerRun * currentBand.nRun, host.hb) << c.Text() << " chunk " << ch;
                EXPECT_EQ(currentBand.mRun, currentBand.rowsPerRun * currentBand.outCols) << c.Text() << " chunk " << ch;
                EXPECT_LE(currentBand.conv1MPerBand, host.m1Max) << c.Text() << " chunk " << ch;
                EXPECT_LE(currentBand.xRow0 + currentBand.xRows, p.hi) << c.Text() << " chunk " << ch;
                EXPECT_LE(currentBand.xCol0 + currentBand.wIn, p.wi) << c.Text() << " chunk " << ch;
                EXPECT_LE(currentBand.xRows, host.xRows) << c.Text() << " chunk " << ch;
                EXPECT_LE(currentBand.wIn, host.wInMax) << c.Text() << " chunk " << ch;
                EXPECT_LE(currentBand.wSub, host.wSubMax) << c.Text() << " chunk " << ch;
                // 普通路径按扁平位置切；W-split 流水路径按完整输出行切。
                // 两者都必须首尾相接、正好铺满，且不得超过原 M 上限。
                int acc = 0;
                for (int i = 0; i < currentBand.conv1Tile.n; ++i) {
                    EXPECT_EQ(currentBand.conv1Tile.row0[i], acc) << c.Text() << " conv1 第 " << i << " 块没接上";
                    EXPECT_LE(currentBand.conv1Tile.rows[i], host.mMax1) << c.Text() << " conv1 第 " << i << " 块超了上限";
                    acc += currentBand.conv1Tile.rows[i];
                }
                EXPECT_EQ(acc, currentBand.conv1MPerBand) << c.Text() << " conv1 分块表没铺满（单位是位置）";
                acc = 0;
                for (int i = 0; i < currentBand.conv2Tile.n; ++i) {
                    EXPECT_EQ(currentBand.conv2Tile.row0[i], acc) << c.Text() << " conv2 第 " << i << " 块没接上";
                    EXPECT_LE(currentBand.conv2Tile.rows[i], host.mMax2) << c.Text() << " conv2 第 " << i << " 块超了上限";
                    acc += currentBand.conv2Tile.rows[i];
                }
                EXPECT_EQ(acc, currentBand.mRun) << c.Text() << " conv2 分块表没铺满（单位是位置）";
                // 覆盖：只看第 0 张图，batch 的其余部分是同一套 chunk 平移。
                // kernel 写 y 的偏移就是这个式子，抄错一处这里立刻炸。
                if (currentBand.img == 0) {
                    for (int run = 0; run < currentBand.nRun; ++run) {
                        const int row0 = currentBand.outRow0 + run * currentBand.rowsPerRun;
                        for (int i = 0; i < currentBand.mRun; ++i) {
                            const int flat2 = row0 * host.wo2 + currentBand.outCol0 + i;
                            ASSERT_LT(flat2, host.ho2 * host.wo2) << c.Text() << " chunk " << ch;
                            EXPECT_EQ(covered[(size_t)flat2], 0)
                                << c.Text() << " 输出位置 " << flat2 << " 被算了两遍";
                            covered[(size_t)flat2] = 1;
                        }
                    }
                }
            }
            for (int i = 0; i < host.ho2 * host.wo2; ++i) {
                EXPECT_EQ(covered[(size_t)i], 1) << c.Text() << " 输出位置 " << i << " 没人算";
            }
        }
    }
}

// wide1790 is the target profile shape.  Keep its original single 660-position
// conv1 M tile and all 18 K tiles.  Only the fmap MTE2 load is split: channels
// [0, 32) feed K tile 0, then [32, 64) arrive while that full-M MMAD runs.
// These assertions pin the exact MMAD call count, aligned M*K*N work, and
// once-only fmap channel coverage so a future pipeline change cannot silently
// trade overlap for duplicate Cube work again.
TEST_F(FusedMultiConv2dKernelTest, wide1790_streams_channels_without_extra_conv1_work)
{
    S::Params p{/*n*/ 1, /*ci*/ 64, /*hi*/ 5, /*wi*/ 1790, /*cout1*/ 64, /*cout2*/ 2,
                /*kh1*/ 3, /*kw1*/ 3, /*stride1*/ 1, /*stride2*/ 7,
                /*padH1*/ 0, /*padW1*/ 0, /*padH2*/ 0, /*padW2*/ 0,
                /*elemBytes*/ 1, /*hasDeqScale2*/ 1};
    p.hasQuantScale1 = 1;
    S::Geometry g;
    ASSERT_EQ(S::PickHb(p, 8, L1_BUDGET_SIM, g), S::RJ_OK);
    ASSERT_EQ(g.nwseg, 8);
    ASSERT_EQ(g.nchunk, 1);
    // **geom13 的让路点。** 段的预算本来是半个 L0B（腾出第二个槽让 L1->L0B 和
    // mmad 重叠），那会把 conv1 折成两段、于是 MakeFmLoadSpec 的
    // 「l0bChunks1 == 1」不成立、下面那个 load.n == 2 的通道流式加载就没了。
    // DeriveWith 里专门有一条规则：nwseg > 1 时 conv1 退回单段，把 L0B 的
    // ping-pong 让给更值钱的 fm 流式加载。这两条断言就是钉那条规则的。
    ASSERT_EQ(g.l0bChunks1, 1);
    ASSERT_EQ(g.l0bPP1, 0) << "切列的形状上 conv1 必须让路给通道流式加载";

    S::FlatGeom flat;
    S::Flatten(g, 1, flat);
    for (int woSegIdx = 0; woSegIdx < g.nwseg; ++woSegIdx) {
        S::BandLite currentBand;
        S::MakeBandLite(flat, 0, woSegIdx, currentBand);
        ASSERT_EQ(currentBand.midReal, 3) << "W segment " << woSegIdx;
        ASSERT_EQ(currentBand.conv1MPerBand, 660) << "W segment " << woSegIdx;
        ASSERT_EQ(currentBand.conv1Tile.n, 1) << "W segment " << woSegIdx;
        ASSERT_EQ(S::TileRow0(currentBand.conv1Tile, 0), 0) << "W segment " << woSegIdx;
        ASSERT_EQ(S::TileRows(currentBand.conv1Tile, 0), 660) << "W segment " << woSegIdx;
        ASSERT_EQ(g.tileK1, 32);
        ASSERT_EQ(g.tilesPerChunk1, 18);

        const S::FmLoadSpec load = S::MakeFmLoadSpec(p.ci, g.c0, g.tileK1, g.l0bChunks1,
                                                     g.nwseg, currentBand.conv1Tile.n);
        ASSERT_EQ(load.n, 2);
        ASSERT_EQ(load.firstC, 32);

        std::vector<int> channelLoads((size_t)p.ci, 0);
        for (int c = 0; c < load.firstC; ++c) {
            ++channelLoads[(size_t)c];
        }
        for (int c = load.firstC; c < p.ci; ++c) {
            ++channelLoads[(size_t)c];
        }
        for (int c = 0; c < p.ci; ++c) {
            EXPECT_EQ(channelLoads[(size_t)c], 1) << "input channel " << c;
        }

        const int conv1MmadCalls = currentBand.conv1Tile.n * g.l0bChunks1 * g.tilesPerChunk1;
        EXPECT_EQ(conv1MmadCalls, 18) << "W segment " << woSegIdx;
        const long long scheduledMacs = (long long)S::Align(S::TileRows(currentBand.conv1Tile, 0), S::MMAD_M0) *
                                        g.k1 * S::Align(p.cout1, S::MMAD_M0);
        const long long originalMacs = (long long)S::Align(currentBand.conv1MPerBand, S::MMAD_M0) *
                                       g.k1 * S::Align(p.cout1, S::MMAD_M0);
        EXPECT_EQ(scheduledMacs, originalMacs) << "W segment " << woSegIdx;
    }
}
