#pragma once

/*!
 * \file fused_conv2d_tensorutils.h
 * \brief thin AscendC wrappers used by fused_conv2d_impl.h
 *
 * Vendored from the EasyASC code generator's runtime header and cut down to
 * exactly what fused_conv2d_impl.h reaches: ten wrappers (GM2L1, GM2L1_ND2NZ,
 * GM2L1PAD, L1_TO_BT, L12L0A_IMG2COL, L0NZ2NZ, MMAD, MMAD_BIAS, L0C2L1_VREQ8,
 * L0C2GM_NZ2ND_VREQ8), the SEvent/DEvent/DBuff plumbing they need, and nothing
 * else. Everything here is written for MC62 / 5102 alone -- the vendored
 * header's a2/V220, A5/C310 and MX branches are gone, and the #error below
 * refuses any other __NPU_ARCH__ rather than letting those branches vanish
 * silently.
 *
 * The two _VREQ8 stores are ADDITIONS to the vendored set: the int8
 * fused_conv2d needs a per-channel requantising fixpipe on both hops, and the
 * vendored L0C -> L1 / L0C -> GM stores only carried the scalar-quant
 * (deqScalar) form.
 *
 * It is vendored rather than re-derived because L12L0A_IMG2COL encodes three
 * register writes (SetFmatrix, SetLoadDataPaddingValue, SetLoadDataRepeat) that
 * LoadData does not perform and whose absence is silent: without them load3d
 * returns data unrelated to its source. That was found by board probe, not by
 * reading the API docs -- see the comment at the function. Re-transcribing it by
 * hand is exactly the kind of change that looks correct and produces garbage.
 */

// ---------------------------------------------------------------------------
// Target: MC62 / 5102, and nothing else
// ---------------------------------------------------------------------------
// This operator is int8 in / int32 accumulate, and 5102 is the only cube in this
// tree that can do it: dav-510r2's mad() has an int32 L0C destination and no
// float one, while dav-c310-cube (ascend950) is the exact mirror. There is no
// second target to gate for, so every wrapper below is written against
// dav-510r2 only and the non-5102 branches this header used to carry are gone.
//
// The gate is on __NPU_ARCH__ rather than on the device macros __DAV_*, because
// __NPU_ARCH__ is the only one that survives BOTH compiles:
//   * on device, dav-510r2 predefines __NPU_ARCH__ 5102 (plus __DAV_CUBE__ /
//     __DAV_VEC__ -- but neither __DAV_C220_CUBE__ nor __DAV_C310__);
//   * in the CPU simulation (ASCENDC_CPU_DEBUG) none of the __DAV_* macros are
//     defined at all, only __CCE_AICORE__ and __NPU_ARCH__.
// It is also what AscendC dispatches on: kernel_operator_*_intf_impl.h route
// 5102 -> impl/basic_api/dav_m510/... and gate the whole "arch35" API surface
// used below (LoadData2DParamsV2, LoadData3DParamsV2, FixpipeParamsArch3510,
// the L1->BT DataCopy, the templated CrossCore*Flag) on it. Compiling this
// header for any other part would silently drop those branches and leave empty
// functions behind -- which is exactly the failure this #error exists to
// prevent, so it is an error and not a warning.
#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 5102)
#error "fused_conv2d is MC62-only: this header requires __NPU_ARCH__ == 5102 (device arch dav-510r2). Build with --soc=mc62."
#endif

#include "kernel_operator.h"
#include <type_traits>


using namespace AscendC;

// ---------------------------------------------------------------------------
// FC_CPUSIM_NO_FIXEDPOINT —— 这一版最重要的一条限制，先说在前面。
//
// 算子改成定点（f162s32：fp16 x fp16 -> int32，靠 fixShiftVal 定标）之后，
// **CPU 仿真验不了任何数值**。不是我们没写，是 CANN 9.2.0 里根本没有：
//
//   * tools/cpudebug/lib64 下没有 MC62/5102 的目录（只有 310B / 310P / 910 /
//     950PR/Kirin）；
//   * 把这些 libcpudebug.so 全翻一遍：int32 目的的 mad 只有 signed char* /
//     unsigned char* 源（即只有 int8），half 源的 mad 只有 half / float 目的。
//     mad(int*, half*, half*, ...) 一份都没有。
//
// 符号仍然能链上（libcpudebug_stubreg.so 里有同名追踪桩），但那些桩在注册表槽
// 为空时**静默跳过**。所以「跑起来了、有数字」不等于「算过了」。
//
// 下面 MMAD / MMAD_BIAS 在 CPU 仿真下遇到 half 操作数时**显式跳过并计数**，UT
// 会把这个计数打成横幅。这是刻意的：与其自己写一份未经硬件验证的 cube 模型让
// UT「通过」，不如让它如实说自己没验数值。
//
// UT 在这一版里仍然能验：Dn2Nz 排出来的 NC1HWC0 对不对（GM->L1 有模型）、
// L1/L0 地址表有没有踩踏、同步有没有死、输出有没有漏写。数值必须上板。
// ---------------------------------------------------------------------------
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
inline int& Fc2dSkippedMmads()
{
    static int k = 0;
    return k;
}
#endif


#define PIPE_FIX (pipe_t)10


__aicore__ constexpr HardEvent GetHardEventByPipe(pipe_t src, pipe_t dst){
    if (src==PIPE_MTE2){
        if (dst==PIPE_MTE1){
            return HardEvent::MTE2_MTE1;
        }else if(dst==PIPE_V){
            return HardEvent::MTE2_V;
        }else if(dst==PIPE_MTE3){
            return HardEvent::MTE2_MTE3;
        }
    }else if(src==PIPE_MTE1){
        if (dst==PIPE_MTE2){
            return HardEvent::MTE1_MTE2;
        }else if(dst==PIPE_M){
            return HardEvent::MTE1_M;
        }else if(dst==PIPE_FIX){
            return HardEvent::MTE1_FIX;
        }
    }else if(src==PIPE_M){
        if (dst==PIPE_MTE1){
            return HardEvent::M_MTE1;
        }else if (dst==PIPE_FIX){
            return HardEvent::M_FIX;
        }
    }else if(src==PIPE_FIX){
        if (dst==PIPE_M){
            return HardEvent::FIX_M;
        }else if (dst==PIPE_MTE1){
            return HardEvent::FIX_MTE1;
        }
    }else if(src==PIPE_V){
        if (dst==PIPE_MTE2){
            return HardEvent::V_MTE2;
        }else if(dst==PIPE_MTE3){
            return HardEvent::V_MTE3;
        }
    }else if(src==PIPE_MTE3){
        if (dst==PIPE_V){
            return HardEvent::MTE3_V;
        }else if(dst==PIPE_MTE2){
            return HardEvent::MTE3_MTE2;
        }
    }
    return HardEvent::MTE3_MTE2;
}


template <typename T1, typename T2>
__aicore__ inline T1 Min(T1 a, T2 b){
    return (a<b) ? a : b;
}

template <typename T1, typename T2>
__aicore__ inline T1 Max(T1 a, T2 b){
    return (a<b) ? b : a;
}

/* ------------- Tensor ------------- */ 


// ---------------------------------------------------------------------------
// 直接按位置 + 字节地址构造张量，不过 TPipe 分配器。
//
// kernel_tensor.h:189 提供了 LocalTensor<T>(TPosition pos, uint32_t addr,
// uint32_t tileSize) —— 位置、字节地址、元素数，直接构出描述符。产线的
// conv2d_v2 就是这么干的（conv2d_small_kernel_parallelism.h:354 起，直接写在
// 内层循环里，因为它几乎不要钱）。
//
// 代价是地址由调用方自己管，没有分配器兜底。geometry.h 里每个地址都是 constexpr，
// 并且有「不重叠、不越界」的 static_assert —— 比运行时分配器查得更早。
// ---------------------------------------------------------------------------
template <TPosition pos, typename T>
__aicore__ inline LocalTensor<T> TensorAt(int byteAddr, int elems)
{
    return LocalTensor<T>(pos, (uint32_t)byteAddr, (uint32_t)elems);
}


/* ------------- Double Buffer ------------- */ 

template <typename T, TPosition pos>
class DBuff{
public:
    __aicore__ inline DBuff(){}
    // 两个槽都直接构造，零次 InitBuffer。byteAddr 是第一个槽的字节地址，
    // 第二个槽紧跟其后。
    __aicore__ inline void InitAt(int byteAddr, int len){
        tsr1 = LocalTensor<T>(pos, (uint32_t)byteAddr, (uint32_t)len);
        tsr2 = LocalTensor<T>(pos, (uint32_t)(byteAddr + len * (int)sizeof(T)), (uint32_t)len);
    }

    __aicore__ inline LocalTensor<T> get(int i){
        if (i%2==0){
            return tsr1;
        }else{
            return tsr2;
        }
    }
private:
    LocalTensor<T> tsr1, tsr2;
};


/* ------------- Events ------------- */ 

// ID 由模板参数给死，不再调 AllocEventID。产线的 conv2d_v2 就是直接写字面量
// （conv2d_small_kernel_parallelism.h:340 的 SetFlag<HardEvent::M_MTE1>(event_t(0))）。
// 每类硬件事件的 ID 分配表在 geometry.h 里，同类不得重号 —— 那张表就是这个改动
// 的全部正确性依据。
template <pipe_t p1, pipe_t p2, bool preset, int ID>
class SEvent{
public:
    __aicore__ inline SEvent(){
#if FC2D_FIXED_EVID
        id1 = (event_t)ID;
#else
        id1 = (event_t)GetTPipePtr()->AllocEventID<GetHardEventByPipe(p1, p2)>();
#endif
        if constexpr (preset){
            setall();
        }
    }
    __aicore__ inline ~SEvent(){
        if constexpr (preset){
            release();
        }
    }
    __aicore__ inline void wait(){
        wait_flag(p1, p2, id1);
    }
    __aicore__ inline void set(){
        set_flag(p1, p2, id1);
    }
    __aicore__ inline void setall(){
        set();
    }
    __aicore__ inline void release(){
        wait();
    }

private:
    event_t id1;
};


template <pipe_t p1, pipe_t p2, bool preset, int ID0, int ID1>
class DEvent{
public:
    __aicore__ inline DEvent(){
#if FC2D_FIXED_EVID
        id1 = (event_t)ID0;
        id2 = (event_t)ID1;
#else
        id1 = (event_t)GetTPipePtr()->AllocEventID<GetHardEventByPipe(p1, p2)>();
        id2 = (event_t)GetTPipePtr()->AllocEventID<GetHardEventByPipe(p1, p2)>();
#endif
        if constexpr (preset){
            setall();
        }
    }
    __aicore__ inline ~DEvent(){
        if constexpr (preset){
            release();
        }
    }
    __aicore__ inline void wait(){
        if (wait_cnt%2==0){
            wait_flag(p1, p2, id1);
        }else{
            wait_flag(p1, p2, id2);
        }
        wait_cnt ++;
    }
    __aicore__ inline void set(){
        if (set_cnt%2==0){
            set_flag(p1, p2, id1);
        }else{
            set_flag(p1, p2, id2);
        }
        set_cnt ++;
    }
    __aicore__ inline void setall(){
        set();
        set();
    }
    __aicore__ inline void release(){
        for (int i=wait_cnt; i<set_cnt; ++i){
            wait();
        }
    }

private:
    event_t id1, id2;
    int wait_cnt = 0;
    int set_cnt = 0;
};


/* ------------- Funcs -------------- */

// CANN 预定义的 CFG_* 都是 isToUB = false。L0C -> UB 那条路要自己拼一个。
// 第二个字段就是 isToUB，只有 __NPU_ARCH__ == 3510/5102 才有这个字段。
constexpr FixpipeConfig CFG_ROW_MAJOR_UB = {CO2Layout::ROW_MAJOR, true};

// GM -> UB。按 32 B 块计的 burst 形式:blockLen / srcStride / dstStride 都是块数。
// 输入 x 是 NCHW，一个通道的一段行是连续的，所以一条指令搬完 CI 个通道:
// blockCount = CI、blockLen = 这一段的字节数/32、srcStride = 通道之间的空洞。
template<typename T>
__aicore__ inline void GM2UB(LocalTensor<T> dst, GlobalTensor<T> src, int nBurst, int burstLen, int srcStride,
                             int dstStride){
    DataCopyParams param;
    param.blockCount = (uint16_t)nBurst;
    param.blockLen = (uint16_t)burstLen;
    param.srcStride = (uint16_t)srcStride;
    param.dstStride = (uint16_t)dstStride;
    DataCopy(dst, src, param);
}

// GM -> UB，字节粒度（copy_gm_to_ubuf_align_v2）。只用来取那个标量量化 scale ——
// 它在 GM 上只有 4 个字节，用 32 B 粒度的 DataCopy 会读过界。
template<typename T>
__aicore__ inline void GM2UBPAD(LocalTensor<T> dst, GlobalTensor<T> src, int nBurst, int burstLenByte,
                                int srcStrideByte, int dstStride){
    DataCopyExtParams param;
    param.blockCount = (uint16_t)nBurst;
    param.blockLen = (uint32_t)burstLenByte;
    param.srcStride = (uint32_t)srcStrideByte;
    param.dstStride = (uint32_t)dstStride;
    DataCopyPadExtParams<T> padparam;
    padparam.isPad = false;
    padparam.leftPadding = 0;
    padparam.rightPadding = 0;
    DataCopyPad<T, PaddingMode::Normal>(dst, src, param, padparam);
}

// UB -> L1。量化完的 int8 特征图就是走这条进 L1 的，之后 img2col 照常读。
template<typename T>
__aicore__ inline void UB2L1(LocalTensor<T> dst, LocalTensor<T> src, int nBurst, int burstLen, int srcStride,
                             int dstStride){
    DataCopyParams param;
    param.blockCount = (uint16_t)nBurst;
    param.blockLen = (uint16_t)burstLen;
    param.srcStride = (uint16_t)srcStride;
    param.dstStride = (uint16_t)dstStride;
    DataCopy(dst, src, param);
}

// UB -> UB。用来把 CI 个 half 的量化 scale 复制成一个整 repeat 宽的图案。
template<typename T>
__aicore__ inline void UB2UB(LocalTensor<T> dst, LocalTensor<T> src, int nBurst, int burstLen, int srcStride,
                             int dstStride){
    DataCopyParams param;
    param.blockCount = (uint16_t)nBurst;
    param.blockLen = (uint16_t)burstLen;
    param.srcStride = (uint16_t)srcStride;
    param.dstStride = (uint16_t)dstStride;
    DataCopy(dst, src, param);
}

// UB -> GM。输出是 NCHW，一个通道的一段行连续，所以同样一条指令搬完 COUT2 个
// 通道:blockCount = COUT2、dstStride = 通道之间的空洞。
template<typename T>
__aicore__ inline void UB2GM(GlobalTensor<T> dst, LocalTensor<T> src, int nBurst, int burstLen, int srcStride,
                             int dstStride){
    DataCopyParams param;
    param.blockCount = (uint16_t)nBurst;
    param.blockLen = (uint16_t)burstLen;
    param.srcStride = (uint16_t)srcStride;
    param.dstStride = (uint16_t)dstStride;
    DataCopy(dst, src, param);
}

template<typename T>
__aicore__ inline void GM2L1_ND2NZ(LocalTensor<T> dst, GlobalTensor<T> src, int h, int w, int W, int Hdst){
    Nd2NzParams param;
    param.ndNum = 1;
    param.nValue = h;
    param.dValue = w;
    param.srcNdMatrixStride = 0;
    param.srcDValue = W;
    param.dstNzC0Stride = (Hdst + 15) / 16 * 16;
    param.dstNzNStride = 1;
    param.dstNzMatrixStride = 0;
    DataCopy(dst, src, param);
}


template<typename T>
__aicore__ inline void GM2L1(LocalTensor<T> dst, GlobalTensor<T> src, int nBurst, int burstLen, int srcStride, int dstStride){
    // burstLen 的单位是 32 字节；真正下发给指令的是 burstLength = burstLen * 32
    // **字节**（dav_m510/kernel_operator_data_copy_impl.h:129 CopyGmToCbufAlignV2）。
    // 全 fp16 之后 w2 是 55,296 个 half = 110,592 字节，需要 17 位；上一版 int8 的
    // 55,296 字节正好卡在 16 位以内，所以这个坑到现在才够得着。
    //
    // 这里对**单段**的连续搬运自动切片：srcStride = dstStride = 0 时
    // actSrcStride = actDstStride = burstLength（同上，131/136 行），所以相邻两段
    // 首尾相接，切开和不切开是逐字节等价的。
    //
    // 注意这不是上板那次 MTE 异常的原因（那次挂在前缀第一条、burst 只有 36,864
    // 字节的搬运上，是 L1 越过 512 KB）。这一条是顺手堵掉的另一个隐患。
    constexpr int MAX_BLOCKS = 2047; // 2047 * 32 = 65,504 < 65,536
    if (nBurst == 1 && burstLen > MAX_BLOCKS) {
        int done = 0;
        while (done < burstLen) {
            const int chunk = (burstLen - done) > MAX_BLOCKS ? MAX_BLOCKS : (burstLen - done);
            DataCopyParams seg;
            seg.blockCount = 1;
            seg.blockLen = (uint16_t)chunk;
            seg.srcStride = 0;
            seg.dstStride = 0;
            // 32 字节 / sizeof(T) 个元素一块
            const int elemsPerBlock = 32 / (int)sizeof(T);
            DataCopy(dst[done * elemsPerBlock], src[done * elemsPerBlock], seg);
            done += chunk;
        }
        return;
    }
    DataCopyParams param;
    param.blockCount = nBurst;
    param.blockLen = burstLen;
    param.srcStride = srcStride;
    param.dstStride = dstStride;
    DataCopy(dst, src, param);
}

template<typename T>
__aicore__ inline void GM2L1PAD(LocalTensor<T> dst, GlobalTensor<T> src, int nBurst, int burstLenByte, int srcStrideByte, int dstStride){
    DataCopyExtParams param;
    param.blockCount = nBurst;
    param.blockLen = burstLenByte;
    param.srcStride = srcStrideByte;
    param.dstStride = dstStride;

    DataCopyPadExtParams<T> padparam;
    padparam.isPad = false;
    padparam.leftPadding = 0;
    padparam.rightPadding = 0;
    DataCopyPad<T, PaddingMode::Normal>(dst, src, param, padparam);
}


// load3d img2col window: L1 NC1HWC0 fmap -> L0A native hardware layout.
// Board validated. Args follow the documented Img2colView semantics in doc/conv2d.md: k/m
// start+extent on the virtual [M, K]; padValue fixed 0.
// ---------------------------------------------------------------------------
// img2col：一次性上下文 + 每条指令只改三个字段
// ---------------------------------------------------------------------------
// 上一版是一个大函数，每调一次就重新做一遍
//     SetFmatrix / SetLoadDataPaddingValue / SetLoadDataRepeat
//   + 填满一个 LoadData3DParamsV2（二十多个字段）
//   + LoadData 内部**又**发一遍 SetFmatrix 和 SetPadding
//       （defaultConfig = IS_RESER_LOAD3D_DEFAULT_CONFIG = {true, true}，见
//        kernel_operator_mm_base_impl.h:175）
// 形状写死的时候这些全是立即数，编译器折成两三条 set_*；形状变成运行期参数之后，
// 每条 img2col 前面就多出五组寄存器打包。一个核一个 band 要发一百多条 img2col，
// 这一项本身就值好几个微秒。
//
// 现在拆成两半：
//   IMG2COL_BEGIN  每个「相位」（一个 band 的 conv1 / conv2）调一次。fmatrix、
//                  padding value、repeat 这三个寄存器在相位内是不变的，发一次就够；
//                  同时把 img2col 的两个 64 位配置字打包好放进上下文。
//   IMG2COL_RUN    每条指令调一次，只改 mExtension / mStartPt / kStartPt 三个
//                  16 位字段，然后走 5102 的 bitmode 入口
//                  LoadData<A2, A1, T>(dst, src, Load3DBitModeParam)。
//                  那条入口**不碰 fmatrix / padding**（base_impl.h:355），正是
//                  为这种用法准备的 —— CANN 自己的 arch35 conv 就是这么写的
//                  （conv/common/op_kernel/arch35/conv_instr_m_mode_impl.h:110）。
//
// 三个寄存器的所有者只有这里：整个 CANN 9.2.0 的 m510 分支里写 set_fmatrix /
// set_padding / set_l3d_rpt 的只有 Load3DSetFMatrixCal / Load3DSetPaddingCal /
// SetLoadDataRepeat*Cal 三处，L0B 的 load2d、DataCopy、Fixpipe 都不碰它们。
// 所以在一个相位里发一次、中间穿插 L0B 重灌和 mmad，是安全的。
//
// 这里仍然保留 A5/C310 那三条注释指出的事实：l1H / l1W / padList 只存在于 FMATRIX
// 寄存器里，pad 值只存在于 PADDING 寄存器里，重复次数只存在于 g_rptConfig 里 ——
// 它们都不随指令下发。区别只是现在**由我们显式地、每个相位发一次**，而不是靠
// LoadData 每条指令替我们重发一遍。
template <typename T>
struct Img2ColCtx {
    Load3DBitModeParam bp;
};

template <typename T>
__aicore__ inline void IMG2COL_BEGIN(Img2ColCtx<T>& ctx,
    int h, int w, int c, int kh, int kw,
    int padL, int padR, int padT, int padB,
    int strideH, int strideW, int dilationH, int dilationW)
{
    uint8_t padArr[4] = {(uint8_t)padL, (uint8_t)padR, (uint8_t)padT, (uint8_t)padB};
    SetFmatrix((uint16_t)h, (uint16_t)w, padArr, FmatrixMode::FMATRIX_LEFT);
    SetLoadDataPaddingValue<T>((T)0);
    // Field assignment, not brace init: LoadDataRepeatParam has a three-field and
    // a four-field constructor depending on the header this build picks up, so an
    // initializer list compiles on one A5 box and not the other.
    LoadDataRepeatParam rptParam;
    rptParam.repeatStride = (uint16_t)0;
    rptParam.repeatTime = (uint8_t)1;
    rptParam.repeatMode = (uint8_t)0;
    SetLoadDataRepeat(rptParam);

    // 先填一个完整的 LoadData3DParamsV2，再让 Load3DBitModeParam 的构造函数把它
    // 打包成两个配置字。**不手写位域**：conv_util.h 里那份 BitFieldXtData 和 CANN
    // 的 Load3DBitModeConfig1 是两份平行的位定义，抄错一位不报错、只是算错，而
    // 构造函数用的就是硬件那一份。
    LoadData3DParamsV2<T> p;
    p.padList[0] = (uint8_t)padL; p.padList[1] = (uint8_t)padR;
    p.padList[2] = (uint8_t)padT; p.padList[3] = (uint8_t)padB;
    p.l1H = (uint16_t)h; p.l1W = (uint16_t)w;
    p.channelSize = (uint16_t)c;
    // 每条指令只灌一个 C0 分形。一次 IMG2COL_RUN 要灌的 K 长度（tileK）由 RUN
    // 自己按 kExt/C0 折成几条，所以这里是个不变量。
    p.kExtension = (uint16_t)(32 / sizeof(T));
    p.mExtension = 0; p.kStartPt = 0; p.mStartPt = 0;   // 逐条现改
    p.strideW = (uint8_t)strideW; p.strideH = (uint8_t)strideH;
    p.filterW = (uint8_t)kw; p.filterH = (uint8_t)kh;
    p.dilationFilterW = (uint8_t)dilationW; p.dilationFilterH = (uint8_t)dilationH;
    p.enTranspose = false; p.enSmallK = false;
    p.padValue = (T)0;
    p.filterSizeW = false; p.filterSizeH = false; p.fMatrixCtrl = false;
    ctx.bp = Load3DBitModeParam(p);
}

// kExt 是这一条要灌的 K 长度（tileK），mExt / m0 是这一块的 M。
// dst 每灌完一个 C0 分形前进 align16(mExt)*C0 个元素，随后的 mmad(K=kExt) 就能把
// 整片 NZ 的 L0A 一次读掉。
template <typename T>
__aicore__ inline void IMG2COL_RUN(Img2ColCtx<T>& ctx, LocalTensor<T> dst, LocalTensor<T> src,
                                   int k0, int m0, int kExt, int mExt)
{
    constexpr int C0 = 32 / sizeof(T);            // 编译期常量：这里的除法不落到标量单元
    const int dstKFracStride = ((mExt + 15) / 16 * 16) * C0;
    const int nChunk = (kExt + C0 - 1) / C0;
    ctx.bp.SetMExtension((uint16_t)mExt);
    ctx.bp.SetMStartPt((uint16_t)m0);
    for (int i = 0; i < nChunk; i++) {
        ctx.bp.SetKStartPt((uint16_t)(k0 + i * C0));
        LoadData<TPosition::A2, TPosition::A1, T>(dst[i * dstKFracStride], src, ctx.bp);
    }
}

// 一次性的形式，BEGIN + 一条 RUN。**只给探针和 UT 用** —— 热路径上每条指令重发
// 三个寄存器正是上面要去掉的东西。
template<typename T>
__aicore__ inline void L12L0A_IMG2COL(LocalTensor<T> dst, LocalTensor<T> src,
    int h, int w, int c, int kh, int kw,
    int padL, int padR, int padT, int padB,
    int strideH, int strideW, int dilationH, int dilationW,
    int k0, int m0, int kExt, int mExt){
    Img2ColCtx<T> ctx;
    IMG2COL_BEGIN<T>(ctx, h, w, c, kh, kw, padL, padR, padT, padB, strideH, strideW,
                     dilationH, dilationW);
    IMG2COL_RUN<T>(ctx, dst, src, k0, m0, kExt, mExt);
}


template<typename T> 
__aicore__ inline void L0NZ2NZ(LocalTensor<T> dst, LocalTensor<T> src, int mdst, int ndst, int msrc, int nsrc){
    // Before the __NPU_ARCH__ gating this compiled to an empty function on 5102
    // -- L0B was left holding whatever the previous tile put there, and the mmad
    // silently reused stale weights.
    LoadData2DParamsV2 param;
    param.mStep = (mdst+15)/16;
    param.kStep = (ndst+32/sizeof(T)-1)/(32/sizeof(T));
    param.srcStride = (msrc+15)/16;
    param.dstStride = (mdst+15)/16;
    LoadData(dst, src, param);
}


template <typename TDst, typename TSrc>
__aicore__ inline void L1_TO_BT(LocalTensor<TDst> dstC2, LocalTensor<TSrc> srcL1, int n, uint8_t fixShiftVal = 0){
    // Load a contiguous L1 bias row into the C2 bias-table buffer. MTE1 widens
    // fp16/bf16 L1 values to an fp32 C2 destination when the tensor types differ.
    // This is the CANN LoadBias2C2 formula: same-width fp32/int32 entries occupy
    // two 16-bit C2 slots and need an even burst count; narrow source entries use
    // one slot. Burst-form DataCopy is required because count-form would address
    // the logical destination width instead of the C2 slot layout.
    //
    // Available unchanged on MC62 (5102): the two-type
    // DataCopy(LocalTensor<T>, LocalTensor<U>, DataCopyParams) L1->BT overload in
    // kernel_operator_data_copy_intf_impl.h:439 handles 3510 and 5102 together and
    // forwards to DataCopyL12BTImpl -> CopyCbufToBt
    // (dav_m510/kernel_operator_data_copy_impl.h:727). Same-dtype goes through
    // isEnableConv = 0 and half->float through isEnableConv = 1 on both parts;
    // 5102 only adds an isEnableConv = 2 case for int32 destinations, which this
    // formula never selects. Before this change the wrapper compiled to an empty
    // function on 5102 and the bias table held whatever was in it.
    constexpr int oneDataLen = (sizeof(TDst) == sizeof(TSrc)) ? 2 : 1;
    uint16_t lenBurst = (uint16_t)(((n * oneDataLen * 2) + 31) / 32);
    if (sizeof(TDst) == sizeof(TSrc)) {
        lenBurst = (uint16_t)(((lenBurst + 1) / 2) * 2);
    }
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1

    // ================= FC_CPUSIM_BACKFILL ===================================
    // CPU-SIMULATION ONLY.  Gated on ASCENDC_CPU_DEBUG -- and this header only
    // compiles at all for 5102 (see the #error at the top) -- so it cannot
    // reach device codegen.
    //
    // CANN 9.2.0 ships an INCOMPLETE CPU functional model for 5102.  The 5102
    // arch headers (asc/impl/basic_api/dav_m510/) emit builtin overloads that
    // libcpudebug.so does not implement.  The symbols still LINK, because
    // libcpudebug_stubreg.so defines them -- but those are tracing shims that
    // index a registration table and SKIP the call when the slot is NULL, and
    // nothing registers these signatures.  The result is a silent no-op: no
    // error, no warning, the instruction simply does not happen.
    //
    // Audited over every builtin this kernel emits, exactly two are affected:
    //     mad(int32*, int8*, int8*, u16,u16,u16, u8 fixShiftVal, u8 unitFlag,
    //         bool disableGemv, bool cmatrixSource, bool cmatrixInitVal)
    //     copy_cbuf_to_bt(u64, int32*, u16,u16,u16,u16,u16, u8 fixVal)
    // The 3510 build of the same kernel emits ZERO unbacked builtins.
    //
    // Each backfill below calls the overload dav_3510 emits for the same
    // operation -- which IS backed by AscendC::* in libcpudebug.so -- and which
    // is MATHEMATICALLY IDENTICAL here (fixShiftVal = 0, convControl = 0,
    // fixVal = 0).  Remove this block once CANN backs the 5102 builtins; the UT
    // will then link against the vendor model unchanged.
    // ========================================================================
    // dav_m510's CopyCbufToBt emits the EIGHT-operand builtin (trailing fixVal);
    // dav_3510 emits the SEVEN-operand form.  Only the seven-operand form is
    // backed.  Without this the bias table is never written and MMAD_BIAS seeds
    // L0C from uninitialised BT -- which reads back as the CPU model's
    // minstd_rand poison and saturates every requantised output to 127.
    ::copy_cbuf_to_bt((uint64_t)dstC2.GetPhyAddr(),
                      (__cbuf__ AscendC::PrimT<TSrc>*)srcL1.GetPhyAddr(),
                      /*convControl*/(uint16_t)0, /*blockCount*/(uint16_t)1, lenBurst,
                      /*srcStride*/(uint16_t)0, /*dstStride*/(uint16_t)0);
    // 注意：这条 backfill 丢掉了 fixShiftVal（7 操作数的 3510 形式没这个操作数），
    // 定点场景下它因此**不等价** —— 又一处 CPU 仿真验不了数值的地方。
#else
    DataCopyParams btParams{(uint16_t)1, lenBurst, (uint16_t)0, (uint16_t)0};
    // 定点场景 bias 必须和乘积摆在同一个二进制小数点上，这条搬运也要带 shift
    // （conv_instr_impl.h:115）。漏了不报错，只是 bias 加错量级。
    btParams.fixShiftVal = fixShiftVal;
    DataCopy(dstC2, srcL1, btParams);
#endif
}


// L0C -> L1 with a PER-CHANNEL requant (VREQ8), NZ destination: an int32
// accumulator comes down to int8 in one fixpipe, straight into L1 where the next
// convolution's img2col reads it. This is fused_conv2d's fusion point.
//
// THE SCALE TABLE is a LocalTensor<uint64_t> staged in L1 with ONE entry per
// output channel. AscendC does the L1 -> FB hop itself inside Fixpipe
// (CopyDeqTensorToFbuf), so the caller never touches the fixpipe buffer. Entry
// encoding, measured bit by bit on 5102:
//     [31:13] fp32 bit pattern of the scale, low 13 mantissa bits DROPPED
//             (effective value = bitcast<float>(u32 & 0xFFFFE000)); sign honoured
//     [45:37] signed 9-bit two's-complement offset, added to the ROUNDED integer
//     [46]    1 = saturate signed to [-128,127]; 0 = unsigned to [0,255]. It is
//             NOT inferred from T -- an int8 destination REQUIRES bit 46 set.
// Rounding is round-half-to-even. The table is built by the CALLER (it is an
// operator input); this wrapper only stages it. NOTE the 0x3F80000000000000
// spelling used elsewhere in ops-nn (fp32 in the HIGH half) is WRONG for this
// path -- measured, it yields 0.
//
// STRIDES.
//   srcStride = align16(nz_M): the L0C loop-1 stride, in rows, as everywhere else.
//   dstStride = align16(dst_M) * C0 ELEMENTS of T -- the NZ strip-to-strip
//     distance. MEASURED in the 5102 CPU simulation rather than read off the API
//     doc: probing mSize = 32, nSize = 64 (two int8 C0 strips) over a sweep of
//     dstStride gave, exactly,
//         off(m, n) = (n / C0) * dstStride + m * C0 + (n % C0)
//     with dstStride counted in DESTINATION ELEMENTS. (dav_m510's
//     'dstStride * DEFAULT_C0_SIZE / sizeof(DstT)' comment describes only the
//     multi-n-iteration offset, and GenFixpipeTiling never splits an nSize of
//     1024 or less, so that path is unreachable here.) Get it wrong and nothing
//     fails: strip 0 comes out correct and every later strip is displaced.
//
// nSize must be a multiple of 16 -- the NZ fixpipe asserts it.
//
// DEVICE-COMPILE GAP (CANN 9.2.0): ccec rejects the parameterised
// copy_matrix_cc_to_cbuf builtin for --cce-aicore-arch=dav-510r2 in every dtype
// pair and arity, while accepting the identical call for dav-c310-cube. The part
// HAS this fixpipe, so this is a toolchain/call-shape gap. The CPU simulation
// runs it correctly and is the verification target. The proven device-side
// workaround is the two-hop detour L0C --fixpipe VREQ8--> int8 in UB
// --DataCopy--> int8 in L1 (copy_matrix_cc_to_ub and copy_ubuf_to_cbuf both
// compile on dav-510r2); it is deliberately not implemented here.
template <typename T, typename T2>
__aicore__ inline void L0C2L1_VREQ8(LocalTensor<T> dst, LocalTensor<T2> src, LocalTensor<uint64_t> scaleL1,
                                    int m, int n, int dst_M, int nz_M, bool reluEn = false, uint8_t unitFlag = 0, int nzStride = 0){
    static_assert(sizeof(T) == 1 && std::is_integral<T>::value,
        "L0C2L1_VREQ8: VREQ8 is the int32 -> 8-bit requant; the L1 destination must be int8_t or uint8_t");
    static_assert(std::is_integral<T2>::value && sizeof(T2) == 4,
        "L0C2L1_VREQ8: the L0C source must be an int32 accumulator (the 5102 cube has no other kind)");
    FixpipeParamsArch3510<CO2Layout::NZ> p;
    p.nSize = (uint16_t)n;
    p.mSize = (uint16_t)m;
    p.srcStride = (uint16_t)((nz_M + 15) / 16 * 16);
    // nzStride != 0 时用调用方给的 strip 跨距（元素数），否则按 align16(dst_M) 排。
    // 这个口子是为「dst_M 本身不是 16 的整数倍」开的：那时 conv2 的 img2col 算出来的
    // C1 跨距是 l1H*l1W = dst_M，和 align16(dst_M) 差几个位置，两边就对不上了。
    p.dstStride = (uint32_t)((nzStride != 0 ? nzStride : (dst_M + 15) / 16 * 16) * (32 / (int)sizeof(T)));
    p.quantPre = QuantMode_t::VREQ8;
    p.preReluMode = ReluMode::NO_RELU;
    p.preClipReluMode = ClipReluMode::NOCLIP_RELU;
    p.reluEn = reluEn;
    p.unitFlag = unitFlag;
    p.isChannelSplit = false;
    Fixpipe<T, T2, CFG_NZ>(dst, src, scaleL1, p);
}


// L0C -> GM with a PER-CHANNEL requant (VREQ8), NZ2ND: the int32 accumulator
// becomes an int8 [m, n] row-major tile in GM. Same scale table and the same
// entry encoding as L0C2L1_VREQ8 above -- read that comment, it is the contract.
//
// VECTOR quant, not scalar: the two take different Fixpipe overloads -- the
// scalar form carries a uint64 deqScalar in the params, the vector form takes the
// L1 table as a third tensor argument. Mixing them is a silent failure -- the
// cbufWorkspace overload with a NON-vector quantPre writes NOTHING at all
// (measured: destination left untouched).
//
//   N     the ND row pitch of the destination, in ELEMENTS (>= n)
//   nz_M  the L0C's M, for srcStride = align16(nz_M)
template <typename T, typename T2>
__aicore__ inline void L0C2GM_NZ2ND_VREQ8(GlobalTensor<T> dst, LocalTensor<T2> src, LocalTensor<uint64_t> scaleL1,
                                          int m, int n, int N, int nz_M, bool reluEn = false, uint8_t unitFlag = 0){
    static_assert(sizeof(T) == 1 && std::is_integral<T>::value,
        "L0C2GM_NZ2ND_VREQ8: VREQ8 is the int32 -> 8-bit requant; the GM destination must be int8_t or uint8_t");
    static_assert(std::is_integral<T2>::value && sizeof(T2) == 4,
        "L0C2GM_NZ2ND_VREQ8: the L0C source must be an int32 accumulator");
    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> p;
    p.nSize = (uint16_t)n;
    p.mSize = (uint16_t)m;
    p.srcStride = (uint16_t)((nz_M + 15) / 16 * 16);
    p.dstStride = (uint32_t)N;
    p.quantPre = QuantMode_t::VREQ8;
    p.preReluMode = ReluMode::NO_RELU;
    p.preClipReluMode = ClipReluMode::NOCLIP_RELU;
    p.reluEn = reluEn;
    p.unitFlag = unitFlag;
    p.isChannelSplit = false;
    // NZ2ND drives loop3 from these; ndNum = 1 is a single ND matrix and
    // dstNdStride is then unused, but the parameter check rejects ndNum == 0.
    p.params.ndNum = 1;
    p.params.srcNdStride = 0;
    p.params.dstNdStride = (uint32_t)N;
    Fixpipe<T, T2, CFG_ROW_MAJOR>(dst, src, scaleL1, p);
}


// L0C(int32) -> GM(half)，逐通道反量化，顺带 NZ2ND。
//
// 和上面的 VREQ8 版只差一个 quantPre，但量化表的编码完全不同：
//
//   VREQ8   [31:0] 重量化 scale 的 fp32 位模式，[45:37] 偏移，[46] 饱和位
//   VDEQF16 [31:0] 反量化 scale 的 fp32 位模式，高 32 位不用。没有偏移，没有饱和。
//
// 硬件只认 fp32 的高 19 位（符号 1 + 阶码 8 + 尾数高 10），低 13 位被丢弃 ——
// devkit 例子 fixpipe_co12gm_tensor_quantization_s322f16 的 gen_data.py 里
// clear_last_10bits_of_float32() 就是 u &= 0xFFFFE000。golden 的 ChooseScale
// 早就在做同样的掩码，所以两边的 scale 表示天然一致。
//
// 语义：y = (half)(acc_int32 * scale_fp32[co])，逐通道。
// L0C(int32) -> UB(half)，逐通道反量化 + NZ2ND。和上面的 GM 版只差目的地。
//
// 5102 的 Fixpipe 有一支专门的 L0C -> UB 重载，由 FixpipeConfig::isToUB 选中
// （kernel_operator_fixpipe_intf_impl.h 里那个 __NPU_ARCH__ == 3510 || 5102 的
// 块）。走它而不是「先 fixpipe 到 GM 再读回来」，是这个算子能把 bias 加在 fp16
// 上、又不多一次 GM 往返的全部原因。
//
//   N     目的地的 ND 行距，单位是元素（>= n）
//   nz_M  L0C 自己的 M，用来算 srcStride = align16(nz_M)
// L0C(int32) -> GM(half)，逐通道反量化 + 随路 ReLU + NZ2DN。
//
// CO2Layout::COLUMN_MAJOR 写出来是 dst[n][m]:n 是输出通道、m 是像素位置，行距
// dstStride —— 那正好就是 NCHW。ROW_MAJOR 写的是 dst[m][n]（NHWC），要转成 NCHW
// 还得在向量侧再转一次;走 COLUMN_MAJOR 就一步到位，输出侧一点 UB 都不碰。
//
// reluEn = true:硬件把 relu 做在量化之后。bias 已经在 L0C 里（经 BT 表），所以
// 顺序是 conv + bias -> 反量化 -> relu，正是要的。
//
//   N     目的地按通道走的行距，单位是元素（= Ho*Wo）
//   nz_M  L0C 自己的 M，用来算 srcStride = align16(nz_M)
template <typename T, typename T2>
__aicore__ inline void L0C2GM_NZ2DN_VDEQF16(GlobalTensor<T> dst, LocalTensor<T2> src, LocalTensor<uint64_t> scaleL1,
                                            int m, int n, int N, int nz_M, bool reluEn = false, uint8_t unitFlag = 0){
    static_assert(sizeof(T) == 2, "L0C2GM_NZ2DN_VDEQF16: VDEQF16 的目标必须是 16 位浮点(half)");
    static_assert(std::is_integral<T2>::value && sizeof(T2) == 4,
        "L0C2GM_NZ2DN_VDEQF16: L0C 源必须是 int32 累加器");
    FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> p;
    p.nSize = (uint16_t)n;
    p.mSize = (uint16_t)m;
    p.srcStride = (uint16_t)((nz_M + 15) / 16 * 16);
    p.dstStride = (uint32_t)N;
    p.quantPre = QuantMode_t::VDEQF16;
    p.preReluMode = ReluMode::NO_RELU;
    p.preClipReluMode = ClipReluMode::NOCLIP_RELU;
    p.reluEn = reluEn;
    p.unitFlag = unitFlag;
    p.isChannelSplit = false;
    // 单个矩阵:dnNum = 1，loop3 的两个 stride 都用不上。
    //
    // srcNzC0Stride 是 **loop0（M 方向）** 的源步长，恒为 1 —— NZ 里同一个 n 的
    // 相邻 m 就是挨着的一个 fractal 行。它不是 align16(M):那是 loop1（N 方向）
    // 的步长，也就是 srcStride。写成 align16(M) 的话 m 方向每步跨 336 倍，一个
    // 通道只落得下前几个元素，后面全是没写过的 0（实测就是这个现象）。
    // 参考 CANN 自带的 conv3d_backprop_input_v2 里的 LoadL0c2GmForNz2Dn。
    p.params.dnNum = 1;
    p.params.srcNzMatrixStride = 0; // loop3_src_stride，dnNum = 1 时不用
    p.params.dstDnMatrixStride = 0; // loop3_dst_stride，同上
    p.params.srcNzC0Stride = 1;     // loop0_src_stride，M 方向
    Fixpipe<T, T2, CFG_COLUMN_MAJOR>(dst, src, scaleL1, p);
}


template <typename T, typename T2>
__aicore__ inline void L0C2UB_NZ2ND_VDEQF16(LocalTensor<T> dst, LocalTensor<T2> src,
                                            LocalTensor<uint64_t> scaleL1, int m, int n, int N, int nz_M,
                                            bool reluEn = false, uint8_t unitFlag = 0){
    static_assert(sizeof(T) == 2, "L0C2UB_NZ2ND_VDEQF16: VDEQF16 的目标必须是 16 位浮点(half)");
    static_assert(std::is_integral<T2>::value && sizeof(T2) == 4,
        "L0C2UB_NZ2ND_VDEQF16: L0C 源必须是 int32 累加器");
    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> p;
    p.nSize = (uint16_t)n;
    p.mSize = (uint16_t)m;
    p.srcStride = (uint16_t)((nz_M + 15) / 16 * 16);
    p.dstStride = (uint32_t)N;
    p.quantPre = QuantMode_t::VDEQF16;
    p.preReluMode = ReluMode::NO_RELU;
    p.preClipReluMode = ClipReluMode::NOCLIP_RELU;
    p.reluEn = reluEn;
    p.unitFlag = unitFlag;
    p.isChannelSplit = false;
    p.params.ndNum = 1;
    p.params.srcNdStride = 0;
    p.params.dstNdStride = (uint32_t)N;
    Fixpipe<T, T2, CFG_ROW_MAJOR_UB>(dst, src, scaleL1, p);
}


template <typename T, typename T2>
__aicore__ inline void L0C2GM_NZ2ND_VDEQF16(GlobalTensor<T> dst, LocalTensor<T2> src,
                                            LocalTensor<uint64_t> scaleL1, int m, int n, int N, int nz_M,
                                            bool reluEn = false, uint8_t unitFlag = 0){
    static_assert(sizeof(T) == 2, "L0C2GM_NZ2ND_VDEQF16: VDEQF16 的目标必须是 16 位浮点(half)");
    static_assert(std::is_integral<T2>::value && sizeof(T2) == 4,
        "L0C2GM_NZ2ND_VDEQF16: L0C 源必须是 int32 累加器");
    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> p;
    p.nSize = (uint16_t)n;
    p.mSize = (uint16_t)m;
    p.srcStride = (uint16_t)((nz_M + 15) / 16 * 16);
    p.dstStride = (uint32_t)N;
    p.quantPre = QuantMode_t::VDEQF16;
    p.preReluMode = ReluMode::NO_RELU;
    p.preClipReluMode = ClipReluMode::NOCLIP_RELU;
    p.reluEn = reluEn;
    p.unitFlag = unitFlag;
    p.isChannelSplit = false;
    p.params.ndNum = 1;
    p.params.srcNdStride = 0;
    p.params.dstNdStride = (uint32_t)N;
    Fixpipe<T, T2, CFG_ROW_MAJOR>(dst, src, scaleL1, p);
}



// ---------------------------------------------------------------------------
// mmad 的参数装配。单独拎出来，是为了让 UT 能直接断言这几个字段。
//
// 这些字段**只在设备上生效**：CPU 仿真里 f162s32 的 mmad 被整条跳过，漏设一个
// 不报任何错。cmatrixSource 就这么漏过一次 —— 它默认 false（C 取自 L0C），
// 而 MMAD_BIAS 需要 true（C 取自 bias table）。加上 cmatrixInitVal = false，
// 实际下发的组合变成「取自 L0C 且不清零」，于是 bias 从来没进过 L0C，每个 M
// 子块都在上一个子块的残留上累加。上板表现为输出与输入不相关。
//
// 三种合法组合（对照 conv_iterate_impl.h:356/359/434）：
//   带 bias 的首条    cmatrixInitVal = false, cmatrixSource = true
//   不带 bias 的首条  cmatrixInitVal = true,  cmatrixSource = false
//   后续累加          cmatrixInitVal = false, cmatrixSource = false
// ---------------------------------------------------------------------------
__aicore__ inline MmadParams MakeMmadParams(uint16_t m, uint16_t k, uint16_t n, bool cmatrixInitVal,
                                            bool cmatrixSource, uint8_t fixShiftVal, uint8_t unitFlag)
{
    MmadParams p;
    p.m = (uint16_t)((m + 15) / 16 * 16);
    p.n = n;
    p.k = k;
    p.cmatrixInitVal = cmatrixInitVal;
    p.cmatrixSource = cmatrixSource;
    p.unitFlag = unitFlag;
    p.fixShiftVal = fixShiftVal;
    return p;
}

template <typename T1, typename T2, typename T3>
__aicore__ inline void MMAD(LocalTensor<T1> dst, LocalTensor<T2> src0, LocalTensor<T3> src1, uint16_t m, uint16_t k, uint16_t n, bool cmatrixInitVal, uint8_t fixShiftVal = 0, uint8_t unitFlag = 0){
    // static_assert(std::is_same<T2, T3>::value, "MMAD requires src0/src1 to have the same datatype");
    // MC62 (__NPU_ARCH__ == 5102) has NO floating-point accumulator in the cube.
    // dav-510r2 only exposes mad() with an int32 L0C destination -- f16xf16->s32,
    // f16xs8->s32, s16xs16->s32, s16xs8->s32, s8xs8->s32, s8xs4/s4xs4->s32 -- and
    // ccec rejects mad(__cc__ float*, __ca__ half*, __cb__ half*, ...),
    // mad(__cc__ float*, __ca__ bfloat16_t*, ...) and mad(__cc__ float*, __ca__ float*, ...)
    // with "does not support the given target feature".
    //
    // The CPU simulation does not reject it, which is worse. dav_m510's MmadCal
    // (kernel_operator_mm_impl.h:352) always emits an 11-operand call
    //   mad(c, a, b, m, k, n, fixShiftVal, unitFlag, disableGemv, cmatrixSource, cmatrixInitVal)
    // and stub_fun.h has no 11-operand mad with a float destination -- the only
    // 11-operand fix_shift_val forms (lines 2098..2102) all take __cc__ int32_t*.
    // Overload resolution therefore silently lands on the *bias-address* form at
    // stub_fun.h:2126,
    //   mad(__cc__ float*, __ca__ half*, __cb__ half*, uint64_t addr,
    //       uint16_t m, uint16_t k, uint16_t n, uint8_t unitFlag, bool, bool, bool)
    // shifting every operand one slot left: m -> addr, k -> m, n -> k, and the
    // constant fixShiftVal = 0 -> n. The mmad runs with n = 0 and computes nothing.
    // Verified by nm on the object file: under 5102 both the plain and the biased
    // Mmad collapse onto that single 11-operand symbol, while under 3510 they
    // resolve to two distinct, correct symbols.
    static_assert(!std::is_floating_point<T1>::value && !std::is_same<T1, half>::value &&
                      !std::is_same<T1, bfloat16_t>::value,
        "MMAD: MC62 (__NPU_ARCH__ == 5102) has no floating-point cube accumulator -- mad() on "
        "dav-510r2 only exists with an int32 L0C destination. The fp32-accumulator call does "
        "NOT fail to compile in the CPU simulation: it binds to the bias-address mad overload "
        "with every operand shifted one slot, so the mmad silently runs with n = 0. Use an "
        "int32 L0C accumulator (f16xf16->s32 with fixShiftVal) instead.");
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1

    // ================= FC_CPUSIM_BACKFILL ===================================
    // CPU-SIMULATION ONLY.  Gated on ASCENDC_CPU_DEBUG -- and this header only
    // compiles at all for 5102 (see the #error at the top) -- so it cannot
    // reach device codegen.
    //
    // CANN 9.2.0 ships an INCOMPLETE CPU functional model for 5102.  The 5102
    // arch headers (asc/impl/basic_api/dav_m510/) emit builtin overloads that
    // libcpudebug.so does not implement.  The symbols still LINK, because
    // libcpudebug_stubreg.so defines them -- but those are tracing shims that
    // index a registration table and SKIP the call when the slot is NULL, and
    // nothing registers these signatures.  The result is a silent no-op: no
    // error, no warning, the instruction simply does not happen.
    //
    // Audited over every builtin this kernel emits, exactly two are affected:
    //     mad(int32*, int8*, int8*, u16,u16,u16, u8 fixShiftVal, u8 unitFlag,
    //         bool disableGemv, bool cmatrixSource, bool cmatrixInitVal)
    //     copy_cbuf_to_bt(u64, int32*, u16,u16,u16,u16,u16, u8 fixVal)
    // The 3510 build of the same kernel emits ZERO unbacked builtins.
    //
    // Each backfill below calls the overload dav_3510 emits for the same
    // operation -- which IS backed by AscendC::* in libcpudebug.so -- and which
    // is MATHEMATICALLY IDENTICAL here (fixShiftVal = 0, convControl = 0,
    // fixVal = 0).  Remove this block once CANN backs the 5102 builtins; the UT
    // will then link against the vendor model unchanged.
    // ========================================================================
    // 见文件头 FC_CPUSIM_NO_FIXEDPOINT：f162s32 没有 CPU 模型，也没有任何一个
    // 已实现的重载可以等价替换（int32 目的只配 int8 源）。跳过并计数，不假装算。
    if constexpr (std::is_same<T2, half>::value || std::is_same<T3, half>::value) {
        ++Fc2dSkippedMmads();
    } else {
    ::mad((__cc__ AscendC::PrimT<T1>*)dst.GetPhyAddr(),
          (__ca__ AscendC::PrimT<T2>*)src0.GetPhyAddr(),
          (__cb__ AscendC::PrimT<T3>*)src1.GetPhyAddr(),
          (uint16_t)((m+15)/16*16), (uint16_t)k, (uint16_t)n,
          unitFlag, /*disableGemv*/false, /*cmatrixSource*/false, cmatrixInitVal);
    }
    return;
#endif
    // 不带 bias：C 取自 L0C（cmatrixSource = false），是否清零由调用方决定。
    MmadParams param = MakeMmadParams(m, k, n, cmatrixInitVal, /*cmatrixSource*/false, fixShiftVal, unitFlag);
    Mmad(dst, src0, src1, param);
} 

template <typename T1, typename T2, typename T3, typename TB>
__aicore__ inline void MMAD_BIAS(LocalTensor<T1> dst, LocalTensor<T2> src0, LocalTensor<T3> src1,
                                 LocalTensor<TB> bias, uint16_t m, uint16_t k, uint16_t n,
                                 uint8_t fixShiftVal = 0, uint8_t unitFlag = 0){
    // C = bias + A@B on the is_init K-tile. cmatrixInitVal=false initializes C from
    // the bias table; the 4-arg Mmad auto-derives cmatrixSource=true from the bias's
    // C2 (bias-table) position. Later accumulate tiles must use plain MMAD. On 5102
    // the bias is int32, matching the int8@int8 -> int32 mad (Mmad datatype table 9).
    // The 4-arg Mmad and its Hardware::BIAS dispatch are arch-neutral
    // (kernel_operator_mm_base_impl.h:479); dav_m510/kernel_operator_mm_impl.h:383
    // supplies the 5102 MmadCal. Before this change the wrapper compiled away on
    // 5102, so the initialising K-tile neither seeded C from the bias table nor
    // multiplied anything.
    // Same 5102 floating-point-accumulator restriction as plain MMAD above; see
    // the long note there for why the CPU simulation lets the fp32 form through.
    static_assert(!std::is_floating_point<T1>::value && !std::is_same<T1, half>::value &&
                      !std::is_same<T1, bfloat16_t>::value,
        "MMAD_BIAS: MC62 (__NPU_ARCH__ == 5102) has no floating-point cube accumulator -- mad() "
        "on dav-510r2 only exists with an int32 L0C destination. The fp32-accumulator call does "
        "NOT fail to compile in the CPU simulation: it binds to the bias-address mad overload "
        "with every operand shifted one slot, so the mmad silently runs with n = 0. Use an "
        "int32 L0C accumulator (f16xf16->s32 with fixShiftVal) instead.");
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1

    // ================= FC_CPUSIM_BACKFILL ===================================
    // CPU-SIMULATION ONLY.  Gated on ASCENDC_CPU_DEBUG -- and this header only
    // compiles at all for 5102 (see the #error at the top) -- so it cannot
    // reach device codegen.
    //
    // CANN 9.2.0 ships an INCOMPLETE CPU functional model for 5102.  The 5102
    // arch headers (asc/impl/basic_api/dav_m510/) emit builtin overloads that
    // libcpudebug.so does not implement.  The symbols still LINK, because
    // libcpudebug_stubreg.so defines them -- but those are tracing shims that
    // index a registration table and SKIP the call when the slot is NULL, and
    // nothing registers these signatures.  The result is a silent no-op: no
    // error, no warning, the instruction simply does not happen.
    //
    // Audited over every builtin this kernel emits, exactly two are affected:
    //     mad(int32*, int8*, int8*, u16,u16,u16, u8 fixShiftVal, u8 unitFlag,
    //         bool disableGemv, bool cmatrixSource, bool cmatrixInitVal)
    //     copy_cbuf_to_bt(u64, int32*, u16,u16,u16,u16,u16, u8 fixVal)
    // The 3510 build of the same kernel emits ZERO unbacked builtins.
    //
    // Each backfill below calls the overload dav_3510 emits for the same
    // operation -- which IS backed by AscendC::* in libcpudebug.so -- and which
    // is MATHEMATICALLY IDENTICAL here (fixShiftVal = 0, convControl = 0,
    // fixVal = 0).  Remove this block once CANN backs the 5102 builtins; the UT
    // will then link against the vendor model unchanged.
    // ========================================================================
    // The bias form is broken twice over on 5102.  Besides the unbacked mad,
    // dav_m510's bias MmadCal does
    //     uint64_t xd = (uint64_t)c;                 // under ASCENDC_CPU_DEBUG
    // which DROPS the bias-table address outright and then calls the same
    // bias-less symbol -- so even a backed mad could not seed L0C from C2 in the
    // 5102 CPU model.  dav_3510's CPU-debug branch passes the bias address as a
    // real operand; that is what we do here.  This matters concretely: this
    // kernel uses BOTH BT slots (slot 0 = bias1, slot 1 = bias2), so a shim that
    // could not name the slot would silently apply bias1 to conv2.
    // 见文件头 FC_CPUSIM_NO_FIXEDPOINT：f162s32 没有 CPU 模型，也没有任何一个
    // 已实现的重载可以等价替换（int32 目的只配 int8 源）。跳过并计数，不假装算。
    if constexpr (std::is_same<T2, half>::value || std::is_same<T3, half>::value) {
        ++Fc2dSkippedMmads();
    } else {
    ::mad((__cc__ AscendC::PrimT<T1>*)dst.GetPhyAddr(),
          (__ca__ AscendC::PrimT<T2>*)src0.GetPhyAddr(),
          (__cb__ AscendC::PrimT<T3>*)src1.GetPhyAddr(),
          (uint64_t)bias.GetPhyAddr(),
          (uint16_t)((m+15)/16*16), (uint16_t)k, (uint16_t)n,
          unitFlag, /*disableGemv*/false, /*cmatrixSource*/true, /*cmatrixInitVal*/false);
    }
    return;
#endif
    // 带 bias：C 取自 bias table，且不清零。两个字段必须成对，只设一个是无声的错误。
    MmadParams param = MakeMmadParams(m, k, n, /*cmatrixInitVal*/false, /*cmatrixSource*/true, fixShiftVal, unitFlag);
    Mmad(dst, src0, src1, bias, param);
}

// ===========================================================================
// 定点通路（f162s32）的包装。以下全部只在 __NPU_ARCH__ == 5102 上存在。
// ===========================================================================

// float 1.0 的 IEEE754 位型。定点场景的 fixpipe 不另给 scale，缩放完全由
// fixShiftVal 完成，deqScalar 恒为它 —— 抄的是 conv2d_v2 的
// conv2d_small_kernel.h:27 / :1160。
constexpr uint64_t FIXED_POINT_ONE = 1065353216ULL;

// FixpipeConfig 在 5102 上多一个 enableFixVal 字段（kernel_struct_fixpipe.h:54），
// 三参构造 (format, isToUB, enableFixVal)。定点输出必须用带 enableFixVal 的这两个，
// 否则 fixShiftVal 不会被送进硬件，出来的数会差一个 2 的幂。
constexpr FixpipeConfig CFG_NZ_FIXED = {CO2Layout::NZ, false, true};
constexpr FixpipeConfig CFG_COLUMN_MAJOR_FIXED = {CO2Layout::COLUMN_MAJOR, false, true};
// int8 通路用的两个：不带 enableFixVal（那是 fp16 定点专用的第三个字段）。
constexpr FixpipeConfig CFG_NZ_PLAIN = {CO2Layout::NZ, false};
constexpr FixpipeConfig CFG_COLUMN_MAJOR_PLAIN = {CO2Layout::COLUMN_MAJOR, false};

// ---------------------------------------------------------------------------
// int8 量化通路的出口：标量 REQ8（per-tensor 重量化）。
//
// 为什么是标量而不是逐通道：conv2d_v2 两种都支持，由 tiling 的 quantMode 选
// （conv/common/op_kernel/arch35/conv_instr_impl.h:336）。标量这条不需要 L1 里
// 的表、不需要 GM->L1 搬运，deqScalar 直接由算子属性给，一个输入都不用加。
//
// deqScalar 的位型就是一个 float 的位型（低 32 位）。fixpipe 在 REQ8 模式下还会
// 按 fixShiftVal 调它的指数（dav_m510/kernel_operator_fixpipe_impl.h:91）：
//     newBits = (原指数 - shiftVal) & 0xFF
// 也就是实际缩放 = deqScalar * 2^-shiftVal。这里传 shiftVal = 0，缩放完全由
// 属性给的那个 float 决定，语义最直白。
// ---------------------------------------------------------------------------
// REQ8 的 deqScalar 不是裸 float，是带位域的。编码在 L0C2L1_VREQ8 那段注释里
// （5102 上逐位实测）：
//     [31:13]  scale 的 fp32 位型，低 13 位尾数被丢弃
//     [45:37]  9 位有符号偏移，加在**取整之后**的整数上
//     [46]     1 = 有符号饱和到 [-128,127]；0 = 无符号饱和到 [0,255]
//
// **bit 46 硬件不从目的类型推。** 传 int8_t 目的却忘了置它，负数会全部变成 0，
// 不报任何错 —— 在板上长得像"relu 没关掉"。实测过：1024 个点里 520 个负数被
// 清零，正好等于负数的个数。所以这一位由包装替调用方设，调用方只管给 scale。
template <typename T>
__aicore__ inline uint64_t PackReq8Scalar(uint64_t scaleFloatBits)
{
    constexpr uint64_t SIGNED_SAT_BIT = 1ULL << 46;
    return (scaleFloatBits & 0xFFFFFFFFULL) | (std::is_signed<T>::value ? SIGNED_SAT_BIT : 0ULL);
}

template <typename T, typename T2>
__aicore__ inline void L0C2L1_REQ8(LocalTensor<T> dst, LocalTensor<T2> src, int m, int n, int dst_M, int nz_M,
                                   uint64_t deqScalar, bool reluEn = false, uint8_t unitFlag = 0, int nzStride = 0)
{
    static_assert(sizeof(T) == 1 && std::is_integral<T>::value,
        "L0C2L1_REQ8: REQ8 是 int32 -> 8 位的重量化，L1 目的必须是 int8_t/uint8_t");
    static_assert(std::is_integral<T2>::value && sizeof(T2) == 4,
        "L0C2L1_REQ8: L0C 源必须是 int32 累加器");
    FixpipeParamsArch3510<CO2Layout::NZ> p;
    p.nSize = (uint16_t)n;
    p.mSize = (uint16_t)m;
    p.srcStride = (uint16_t)((nz_M + 15) / 16 * 16);
    // NZ 目的的行距以 C0 为单位；int8 的 C0 是 32。
    // nzStride != 0 时用调用方给的 strip 跨距（元素数），否则按 align16(dst_M) 排。
    // 这个口子是为「dst_M 本身不是 16 的整数倍」开的：那时 conv2 的 img2col 算出来的
    // C1 跨距是 l1H*l1W = dst_M，和 align16(dst_M) 差几个位置，两边就对不上了。
    p.dstStride = (uint32_t)((nzStride != 0 ? nzStride : (dst_M + 15) / 16 * 16) * (32 / (int)sizeof(T)));
    p.quantPre = QuantMode_t::REQ8;
    p.deqScalar = PackReq8Scalar<T>(deqScalar);
    p.fixShiftVal = 0;
    p.preReluMode = ReluMode::NO_RELU;
    p.preClipReluMode = ClipReluMode::NOCLIP_RELU;
    p.reluEn = reluEn;
    p.unitFlag = unitFlag;
    p.isChannelSplit = false;
    Fixpipe<T, T2, CFG_NZ_PLAIN>(dst, src, p);
}

// L0C -> GM，COLUMN_MAJOR，也就是 dst[n][m] = [通道, 位置] = **NCHW**。
//
// 现成的 L0C2GM_NZ2ND_VREQ8 走的是 ROW_MAJOR（NHWC），那是旧 int8 版的排布。
// 这里刻意和 fp16 通路取齐：一个算子的输出排布随 dtype 变，调用方迟早踩坑。
template <typename T, typename T2>
__aicore__ inline void L0C2GM_NZ2DN_REQ8(GlobalTensor<T> dst, LocalTensor<T2> src, int m, int n, int N, int nz_M,
                                         uint64_t deqScalar, bool reluEn = false, uint8_t unitFlag = 0)
{
    static_assert(sizeof(T) == 1 && std::is_integral<T>::value,
        "L0C2GM_NZ2DN_REQ8: REQ8 的 GM 目的必须是 int8_t/uint8_t");
    static_assert(std::is_integral<T2>::value && sizeof(T2) == 4,
        "L0C2GM_NZ2DN_REQ8: L0C 源必须是 int32 累加器");
    FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> p;
    p.nSize = (uint16_t)n;
    p.mSize = (uint16_t)m;
    p.srcStride = (uint16_t)((nz_M + 15) / 16 * 16);
    p.dstStride = (uint32_t)N;
    p.quantPre = QuantMode_t::REQ8;
    p.deqScalar = PackReq8Scalar<T>(deqScalar);
    p.fixShiftVal = 0;
    p.preReluMode = ReluMode::NO_RELU;
    p.preClipReluMode = ClipReluMode::NOCLIP_RELU;
    p.reluEn = reluEn;
    p.unitFlag = unitFlag;
    p.isChannelSplit = false;
    p.params.dnNum = 1;
    p.params.srcNzMatrixStride = 0;
    p.params.dstDnMatrixStride = 0;
    p.params.srcNzC0Stride = 1;
    Fixpipe<T, T2, CFG_COLUMN_MAJOR_PLAIN>(dst, src, p);
}


// GM 的 NCHW -> L1 的 NC1HWC0，MTE2 随路重排，不碰向量单元。
//
// 这是「fp16 进 + 不经过 vector」唯一走得通的路。nd2nz 不行：它只能读行连续的
// ND 矩阵，而 NCHW 里「一个位置的各个通道」是跨 H*W 的。dn2nz 读的正是转置方向：
//   dValue    = 通道数，d 轴的源跨度是 srcDValue（= 一个通道平面 H*W）
//   nValue    = 通道内连续的位置数
//   输出      = [dValue/C0][nValue][C0]  ——  正是 NC1HWC0
//
// 参数语义照的是 conv3d_backprop_input_v2 的 CalcLoadToA1Dn2NzParams
// （conv_bp_sub_func_load_gm_to_l1a.h:272）：那里 dValue = curCoutSize、
// srcDValue = doHoWo_、dstNzC0Stride = curHoSize*woExpand，一一对应。
//
// dstNzC0Stride 必须等于 positions —— 它是 C1 strip 之间的目的跨度，而 img2col
// 在多 strip 时用 l1H 当 strip 间距，两边只有取同一个值才自洽（见 geometry.h 里
// C0 那段）。所以调用方传给 img2col 的 h 必须就是这里的 positions / WI。
template <typename T>
__aicore__ inline void GM2L1_DN2NZ(LocalTensor<T> dst, GlobalTensor<T> src, int channels, int positions,
                                   int srcPlane, int dstNzC0Stride = 0)
{
    // dstNzC0Stride 默认取 positions —— 一条指令就灌完整块 L1 图的常见情形。
    // 分几条灌（比如按 W 分核时一行一条，因为列子区间在 GM 里不连续）时，
    // 每一条的 positions 只是自己那一段，而 C1 strip 的跨距必须是**整块**的
    // 位置数，两者不再相等，所以要显式给。
    Dn2NzParams p;
    p.dnNum = 1;
    p.nValue = (uint16_t)positions;
    p.dValue = (uint32_t)channels;
    p.srcDnMatrixStride = 0;
    p.srcDValue = (uint64_t)srcPlane;
    p.dstNzC0Stride = (uint16_t)(dstNzC0Stride != 0 ? dstNzC0Stride : positions);
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 0;
    // 不要写成 DataCopy<T, false>(...)：显式给第二个模板实参会撞上另一个
    // DataCopy<typename, uint8_t Dims> 的 MultiCopy 重载，编译期报
    // "MultiCopy Dims must be between 1 and 5"。enableSmallC0 默认就是 false，
    // 让重载按 Dn2NzParams 的类型自己选。
    DataCopy(dst, src, p);
}


// L0C(int32) -> L1(fp16)，标量反量化 + 可选 relu，NZ 排布。
//
// 出来的 [n/16][m][16] 正好就是下一层要的 NC1HWC0（n = 通道数），所以 conv1 的
// 结果不需要任何搬运就能直接喂给 conv2 的 img2col。
//
// 定点场景配的是标量 DEQF16，不是逐通道的 VDEQF16 —— conv_instr_impl.h:328 的
// isFixedPoint 分支就是这么选的。这不构成限制：权重本来是 fp16，逐通道的缩放
// 直接折进权重，不花额外代价。
template <typename T, typename T2>
__aicore__ inline void L0C2L1_DEQF16(LocalTensor<T> dst, LocalTensor<T2> src, int m, int n, int dst_M, int nz_M,
                                     uint8_t fixShiftVal, bool reluEn = false, uint8_t unitFlag = 0, int nzStride = 0)
{
    static_assert(std::is_same<T, half>::value, "L0C2L1_DEQF16: DEQF16 的目的必须是 half");
    static_assert(std::is_integral<T2>::value && sizeof(T2) == 4,
        "L0C2L1_DEQF16: L0C 源必须是 int32 累加器（5102 的 cube 没有别的）");
    FixpipeParamsArch3510<CO2Layout::NZ> p;
    p.nSize = (uint16_t)n;
    p.mSize = (uint16_t)m;
    p.srcStride = (uint16_t)((nz_M + 15) / 16 * 16);
    // nzStride != 0 时用调用方给的 strip 跨距（元素数），否则按 align16(dst_M) 排。
    // 这个口子是为「dst_M 本身不是 16 的整数倍」开的：那时 conv2 的 img2col 算出来的
    // C1 跨距是 l1H*l1W = dst_M，和 align16(dst_M) 差几个位置，两边就对不上了。
    p.dstStride = (uint32_t)((nzStride != 0 ? nzStride : (dst_M + 15) / 16 * 16) * (32 / (int)sizeof(T)));
    p.quantPre = QuantMode_t::DEQF16;
    p.deqScalar = FIXED_POINT_ONE;
    p.fixShiftVal = fixShiftVal;
    p.preReluMode = ReluMode::NO_RELU;
    p.preClipReluMode = ClipReluMode::NOCLIP_RELU;
    p.reluEn = reluEn;
    p.unitFlag = unitFlag;
    p.isChannelSplit = false;
    Fixpipe<T, T2, CFG_NZ_FIXED>(dst, src, p);
}


// L0C(int32) -> GM(fp16)，标量反量化 + 可选 relu，COLUMN_MAJOR(Nz2Dn) 直接写出
// NCHW。dst[n][m] = [通道, 位置]，输出侧一条向量指令都不用。
//
// srcNzC0Stride 必须是 1（loop0，M 方向），不是 align16(M) —— 那是 loop1/N 方向的
// srcStride。写错的表现是每个通道只写出 4 个元素左右。这条是从 CANN 自己的
// conv3d_backprop_input_v2 的 LoadL0c2GmForNz2Dn 里抠出来的。
template <typename T, typename T2>
__aicore__ inline void L0C2GM_NZ2DN_DEQF16(GlobalTensor<T> dst, LocalTensor<T2> src, int m, int n, int N, int nz_M,
                                           uint8_t fixShiftVal, bool reluEn = false, uint8_t unitFlag = 0)
{
    static_assert(std::is_same<T, half>::value, "L0C2GM_NZ2DN_DEQF16: DEQF16 的目的必须是 half");
    FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> p;
    p.nSize = (uint16_t)n;
    p.mSize = (uint16_t)m;
    p.srcStride = (uint16_t)((nz_M + 15) / 16 * 16);
    p.dstStride = (uint32_t)N;
    p.quantPre = QuantMode_t::DEQF16;
    p.deqScalar = FIXED_POINT_ONE;
    p.fixShiftVal = fixShiftVal;
    p.preReluMode = ReluMode::NO_RELU;
    p.preClipReluMode = ClipReluMode::NOCLIP_RELU;
    p.reluEn = reluEn;
    p.unitFlag = unitFlag;
    p.isChannelSplit = false;
    p.params.dnNum = 1;
    p.params.srcNzMatrixStride = 0;
    p.params.dstDnMatrixStride = 0;
    p.params.srcNzC0Stride = 1;
    Fixpipe<T, T2, CFG_COLUMN_MAJOR_FIXED>(dst, src, p);
}
