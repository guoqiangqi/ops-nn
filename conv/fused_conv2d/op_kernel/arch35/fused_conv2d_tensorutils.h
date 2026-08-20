#pragma once

/*!
 * \file fused_conv2d_tensorutils.h
 * \brief thin AscendC wrappers used by fused_conv2d_impl.h
 *
 * Vendored from the EasyASC code generator's runtime header. Only ten of these
 * are used here (GM2L1, GM2L1_ND2NZ, GM2L1PAD, L1_TO_BT, L12L0A_IMG2COL,
 * L0NZ2NZ, MMAD, MMAD_BIAS, L0C2L1_VREQ8, L0C2GM_NZ2ND_VREQ8) plus
 * SEvent/DEvent/DBuff.
 *
 * The two _VREQ8 stores are the only ADDITIONS to the vendored set: the int8
 * fused_conv2d needs a per-channel requantising fixpipe on both hops, and the
 * vendored L0C2L1 / L0C2GM_NZ2ND only carry the scalar-quant (deqScalar) form.
 * They are written next to their scalar twins so the two stay comparable.
 *
 * It is vendored rather than re-derived because L12L0A_IMG2COL's A5/C310 branch
 * encodes three register writes (SetFmatrix, SetLoadDataPaddingValue,
 * SetLoadDataRepeat) that LoadData does not perform and whose absence is
 * silent: without them load3d returns data unrelated to its source. That was
 * found by board probe, not by reading the API docs -- see the comment at the
 * function. Re-transcribing it by hand is exactly the kind of change that
 * looks correct and produces garbage.
 */

#include "kernel_operator.h"
#include <type_traits>


using namespace AscendC;

// ---------------------------------------------------------------------------
// Target selection
// ---------------------------------------------------------------------------
// These wrappers were originally gated on the *device* macros __DAV_C220_CUBE__
// and __DAV_C310__. That is wrong for two targets:
//
//   * MC62 (__NPU_ARCH__ == 5102, device arch dav-510r2) defines NEITHER, so
//     every '#elif __DAV_C310__' branch vanished and the wrapper compiled to an
//     empty function -- silently, with no diagnostic.
//   * In the CPU simulation (ASCENDC_CPU_DEBUG) none of the __DAV_* macros are
//     defined at all; only __CCE_AICORE__ and __NPU_ARCH__ are.
//
// AscendC itself dispatches on __NPU_ARCH__ -- see kernel_operator_*_intf_impl.h,
// which route 3510 -> impl/basic_api/dav_3510/... and 5102 -> dav_m510/... and
// which gate the whole "arch35" API surface (LoadData2DParamsV2,
// LoadData3DParamsV2, FixpipeParamsArch3510, the L1->BT DataCopy, the templated
// CrossCore*Flag) with '(__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 5102)'.
// Mirror that here so the gating means the same thing on device and in the
// simulator.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#define FC_ARCH_3510 1
#else
#define FC_ARCH_3510 0
#endif

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
#define FC_ARCH_5102 1
#else
#define FC_ARCH_5102 0
#endif

// The two arch35 cubes share the entire data-movement API used here.
#define FC_ARCH_35X (FC_ARCH_3510 || FC_ARCH_5102)

// The a2 kernel .cpp is compiled once per core type; on the vector (AIV) compile
// __DAV_C220_CUBE__ is undefined and the cube-only wrappers must degrade to
// empty no-ops rather than fail to build. This macro identifies exactly that
// case so the catch-all '#else' below can stay a hard error for everything else.
#if !defined(__DAV_C220_CUBE__) && (defined(__DAV_C220__) || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)))
#define FC_ARCH_C220_NOCUBE 1
#else
#define FC_ARCH_C220_NOCUBE 0
#endif

#define PIPE_FIX (pipe_t)10

#define ALLCUBE_READY(iiii, append_to_pipe) CrossCoreSetFlag<0x0, append_to_pipe>(iiii)
#define ALLVEC_READY(iiii, append_to_pipe) CrossCoreSetFlag<0x0, append_to_pipe>(iiii)
#define INTRACORE_ALLVEC_READY(iiii, append_to_pipe) CrossCoreSetFlag<0x1, append_to_pipe>(iiii)

// A5/C310: cube (AIC) and the two vec sub-blocks (AIV0, AIV1) share one block, so the
// cube<->vec point-to-point handoff uses the cheap hardware intra-block sync (sync mode
// 0x4 -> set_intra_block / wait_intra_block, emitting the SET_INTRA_BLOCK / WAIT_INTRA_BLOCK
// ISA ops) instead of the FFTS cross-core path (mode 0x2 -> ffts_cross_core_sync /
// wait_flag_dev, emitting SET_CROSS_CORE / WAIT_FLAG_DEV). AscendC NotifyEventImpl /
// WaitEventImpl dispatch on the mode: modeId==4 -> intra_block, else -> FFTS
// (dav_c310/kernel_operator_sync_impl.h). The all-core barriers (ALLCUBE / ALLVEC /
// INTRACORE) stay on FFTS below: they are genuinely cross-block.
//
// Mode 4 is per-sub-block (API doc atlasascendc_api_07_0273): an AIV1-issued flagId N is
// seen by AIC as flagId N+16, while AIV0's flagId N stays N. So the CUBE side must
// signal/await BOTH sub-blocks -- the "double-send" here and the "double-wait" in WAIT_VEC,
// on flagId N and N+16 -- while each AIV side issues a single flagId N (the hardware adds
// the +16 stride for AIV1). Without the double-send only one vec sub-block is released and
// the other deadlocks. Constraint: user flag_id must be <= 10 so that N+16 (16..26) stays
// clear of the AscendC reserved flags (11..15) and their AIV1 mirror (27..31).
//
// On MC62 (5102) the mode-4 story does not carry over: the part runs
// MIX_AIC_1_1, i.e. cube and vector are the *same* core (the CPU model spawns
// CORE_0..CORE_n, not AIC_n + AIV_2n), so there is no cube<->vec sub-block pair
// to hand a flag between -- the equivalent ordering is a PipeBarrier. Rather
// than pick a plausible-looking flag mode that has never been validated on the
// part, using either of these on 5102 is a compile error. This operator is
// cube-only and never issues them.
#if FC_ARCH_3510
#define CUBE_READY(iiii, append_to_pipe) \
    do { \
        CrossCoreSetFlag<0x4, append_to_pipe>(iiii); \
        CrossCoreSetFlag<0x4, append_to_pipe>((iiii) + 16); \
    } while (0)
#define VEC_READY(iiii, append_to_pipe) CrossCoreSetFlag<0x4, append_to_pipe>(iiii)
#elif FC_ARCH_5102
#define CUBE_READY(iiii, append_to_pipe) \
    static_assert(false, "CUBE_READY: cube<->vec point-to-point sync does not exist on MC62 " \
                         "(__NPU_ARCH__ == 5102): the part is MIX_AIC_1_1, cube and vector are one " \
                         "core. Use PipeBarrier instead.")
#define VEC_READY(iiii, append_to_pipe) \
    static_assert(false, "VEC_READY: cube<->vec point-to-point sync does not exist on MC62 " \
                         "(__NPU_ARCH__ == 5102): the part is MIX_AIC_1_1, cube and vector are one " \
                         "core. Use PipeBarrier instead.")
#else
#define CUBE_READY(iiii, append_to_pipe) CrossCoreSetFlag<0x2, append_to_pipe>(iiii)
#define VEC_READY(iiii, append_to_pipe) CrossCoreSetFlag<0x2, append_to_pipe>(iiii)
#endif

// The all-core barriers are genuinely cross-block on both arch35 parts and use
// the same templated CrossCoreWaitFlag<mode, pipe> form; the untemplated
// CrossCoreWaitFlag(id) below is the a2/V220 legacy spelling.
#if FC_ARCH_35X
#define ALLCUBE_WAIT(iiii, append_to_pipe) CrossCoreWaitFlag<0x0, append_to_pipe>(iiii)
#define ALLVEC_WAIT(iiii, append_to_pipe) CrossCoreWaitFlag<0x0, append_to_pipe>(iiii)
#define INTRACORE_ALLVEC_WAIT(iiii, append_to_pipe) CrossCoreWaitFlag<0x1, append_to_pipe>(iiii)
#else
#define ALLCUBE_WAIT(iiii, append_to_pipe) CrossCoreWaitFlag(iiii)
#define ALLVEC_WAIT(iiii, append_to_pipe) CrossCoreWaitFlag(iiii)
#define INTRACORE_ALLVEC_WAIT(iiii, append_to_pipe) CrossCoreWaitFlag(iiii)
#endif

#if FC_ARCH_3510
#define WAIT_CUBE(iiii, append_to_pipe) CrossCoreWaitFlag<0x4, append_to_pipe>(iiii)
// Cube-side double-wait: await both vec sub-blocks (AIV0 on flagId N, AIV1 on N+16).
// See the CUBE_READY note above for the mode-4 per-sub-block mapping.
#define WAIT_VEC(iiii, append_to_pipe) \
    do { \
        CrossCoreWaitFlag<0x4, append_to_pipe>(iiii); \
        CrossCoreWaitFlag<0x4, append_to_pipe>((iiii) + 16); \
    } while (0)
#elif FC_ARCH_5102
#define WAIT_CUBE(iiii, append_to_pipe) \
    static_assert(false, "WAIT_CUBE: see CUBE_READY -- no cube<->vec point-to-point sync on MC62 " \
                         "(__NPU_ARCH__ == 5102).")
#define WAIT_VEC(iiii, append_to_pipe) \
    static_assert(false, "WAIT_VEC: see CUBE_READY -- no cube<->vec point-to-point sync on MC62 " \
                         "(__NPU_ARCH__ == 5102).")
#else
#define WAIT_CUBE(iiii, append_to_pipe) CrossCoreWaitFlag(iiii)
#define WAIT_VEC(iiii, append_to_pipe) CrossCoreWaitFlag(iiii)
#endif

constexpr uint64_t VECTORFULLMASK[2] = {(uint64_t)-1, (uint64_t)-1};
// FixpipeConfig grows an isToUB field on both arch35 parts (kernel_struct_fixpipe.h
// gates it with '__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 5102'), so the two-argument
// form is available on 5102 as well; 5102 adds a third, defaulted, enableFixVal.
#if FC_ARCH_35X
constexpr FixpipeConfig CFG_ROW_MAJOR_UB = {CO2Layout::ROW_MAJOR, true};
#endif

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

__aicore__ inline void OccupyMMTE1Events(){
    if ASCEND_IS_AIC{
        TPipe* pipe_ptr = GetTPipePtr();
        pipe_ptr->AllocEventID<HardEvent::M_MTE1>();
        pipe_ptr->AllocEventID<HardEvent::M_MTE1>();
        pipe_ptr->AllocEventID<HardEvent::M_MTE1>();
    }
}


__aicore__ constexpr int Align8B(int x){
    return (x + 7) / 8 * 8;
}

__aicore__ constexpr int Align16B(int x){
    return (x + 15) / 16 * 16;
}

__aicore__ constexpr int Align32B(int x){
    return (x + 31) / 32 * 32;
}

__aicore__ constexpr int Align64B(int x){
    return (x + 63) / 64 * 64;
}

__aicore__ constexpr int Align128B(int x){
    return (x + 127) / 128 * 128;
}

__aicore__ constexpr int Align256B(int x){
    return (x + 255) / 256 * 256;
}

__aicore__ constexpr int Align512B(int x){
    return (x + 511) / 512 * 512;
}

__aicore__ inline int CeilDiv(int a, int b){
    return (b==0) ? 0 : ( (a + b - 1) / b );
}

__aicore__ inline void SetVectorMaskByCount(int count){
    uint64_t maskLow;
    uint64_t maskHigh;
    if (count <= 0){
        maskLow = 0;
        maskHigh = 0;
    }else if (count < 64){
        maskLow = ((uint64_t)1 << count) - 1;
        maskHigh = 0;
    }else if (count == 64){
        maskLow = (uint64_t)-1;
        maskHigh = 0;
    }else if (count < 128){
        maskLow = (uint64_t)-1;
        maskHigh = ((uint64_t)1 << (count - 64)) - 1;
    }else{
        maskLow = (uint64_t)-1;
        maskHigh = (uint64_t)-1;
    }
    SetVectorMask<half, MaskMode::NORMAL>(maskHigh, maskLow);
}

template <typename T, typename T1, typename T2>
__aicore__ inline T1 shiftAddr(T1 base, uint64_t size, T2 &offset){
    auto res = base + offset;
    offset += size*sizeof(T);
    return res;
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
template <TPosition pos, typename T>
__aicore__ inline LocalTensor<T> AllocateLocalTensor(int len){
    TBuf<pos> tbuf;
    TPipe* ptr = GetTPipePtr();
    ptr->InitBuffer(tbuf, len * sizeof(T));
    return tbuf.template Get<T>();
}

/* ------------- Tensor ------------- */ 


/* ------------- Double Buffer ------------- */ 

template <typename T, TPosition pos>
class DBuff{
public:
    __aicore__ inline DBuff(){}
    __aicore__ inline void Init(int len){
        TPipe* ptr = GetTPipePtr();
        ptr->InitBuffer(buf1, len * sizeof(T));
        ptr->InitBuffer(buf2, len * sizeof(T));
        tsr1 = buf1.template Get<T>();
        tsr2 = buf2.template Get<T>();
    }
    
    __aicore__ inline LocalTensor<T> get(int i){
        if (i%2==0){
            return tsr1;
        }else{
            return tsr2;
        }
    }
private:
    TBuf<pos> buf1, buf2;
    LocalTensor<T> tsr1, tsr2;
};
/* ------------- Double Buffer ------------- */ 


/* ------------- Triple Buffer ------------- */ 
template <typename T, TPosition pos>
class TBuff{
public:
    __aicore__ inline TBuff(){}
    __aicore__ inline void Init(int len){
        TPipe* ptr = GetTPipePtr();
        ptr->InitBuffer(buf1, len * sizeof(T));
        ptr->InitBuffer(buf2, len * sizeof(T));
        ptr->InitBuffer(buf3, len * sizeof(T));
        tsr1 = buf1.template Get<T>();
        tsr2 = buf2.template Get<T>();
        tsr3 = buf3.template Get<T>();
    }
    
    __aicore__ inline LocalTensor<T> get(int i){
        if (i%3==0){
            return tsr1;
        }else if (i%3==1){
            return tsr2;
        }else{
            return tsr3;
        }
    }
private:
    TBuf<pos> buf1, buf2, buf3;
    LocalTensor<T> tsr1, tsr2, tsr3;
};
/* ------------- Triple Buffer ------------- */ 


/* ------------- Quadro Buffer ------------- */ 
template <typename T, TPosition pos>
class QBuff{
public:
    __aicore__ inline QBuff(){}
    __aicore__ inline void Init(int len){
        TPipe* ptr = GetTPipePtr();
        ptr->InitBuffer(buf1, len * sizeof(T));
        ptr->InitBuffer(buf2, len * sizeof(T));
        ptr->InitBuffer(buf3, len * sizeof(T));
        ptr->InitBuffer(buf4, len * sizeof(T));
        tsr1 = buf1.template Get<T>();
        tsr2 = buf2.template Get<T>();
        tsr3 = buf3.template Get<T>();
        tsr4 = buf4.template Get<T>();
    }
    
    __aicore__ inline LocalTensor<T> get(int i){
        if (i%4==0){
            return tsr1;
        }else if (i%4==1){
            return tsr2;
        }else if (i%4==2){
            return tsr3;
        }else{
            return tsr4;
        }
    }
private:
    TBuf<pos> buf1, buf2, buf3, buf4;
    LocalTensor<T> tsr1, tsr2, tsr3, tsr4;
};
/* ------------- Quadro Buffer ------------- */ 


/* ------------- Penta Buffer ------------- */ 
template <typename T, TPosition pos>
class PBuff{
public:
    __aicore__ inline PBuff(){}
    __aicore__ inline void Init(int len){
        TPipe* ptr = GetTPipePtr();
        ptr->InitBuffer(buf1, len * sizeof(T));
        ptr->InitBuffer(buf2, len * sizeof(T));
        ptr->InitBuffer(buf3, len * sizeof(T));
        ptr->InitBuffer(buf4, len * sizeof(T));
        ptr->InitBuffer(buf5, len * sizeof(T));
        tsr1 = buf1.template Get<T>();
        tsr2 = buf2.template Get<T>();
        tsr3 = buf3.template Get<T>();
        tsr4 = buf4.template Get<T>();
        tsr5 = buf5.template Get<T>();
    }
    
    __aicore__ inline LocalTensor<T> get(int i){
        if (i%5==0){
            return tsr1;
        }else if (i%5==1){
            return tsr2;
        }else if (i%5==2){
            return tsr3;
        }else if (i%5==3){
            return tsr4;
        }else{
            return tsr5;
        }
    }
private:
    TBuf<pos> buf1, buf2, buf3, buf4, buf5;
    LocalTensor<T> tsr1, tsr2, tsr3, tsr4, tsr5;
};
/* ------------- Penta Buffer ------------- */ 


/* ------------- Events ------------- */ 

template <pipe_t p1, pipe_t p2, bool preset>
class SEvent{
public:
    __aicore__ inline SEvent(){
        TPipe* pipe_ptr = GetTPipePtr();
        id1 = (event_t)pipe_ptr->AllocEventID<GetHardEventByPipe(p1, p2)>();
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



template <pipe_t p1, pipe_t p2, bool preset>
class DEvent{
public:
    __aicore__ inline DEvent(){
        TPipe* pipe_ptr = GetTPipePtr();
        id1 = (event_t)pipe_ptr->AllocEventID<GetHardEventByPipe(p1, p2)>();
        id2 = (event_t)pipe_ptr->AllocEventID<GetHardEventByPipe(p1, p2)>();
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


template <pipe_t p1, pipe_t p2, bool preset>
class TEvent{
public:
    __aicore__ inline TEvent(){
        TPipe* pipe_ptr = GetTPipePtr();
        id1 = (event_t)pipe_ptr->AllocEventID<GetHardEventByPipe(p1, p2)>();
        id2 = (event_t)pipe_ptr->AllocEventID<GetHardEventByPipe(p1, p2)>();
        id3 = (event_t)pipe_ptr->AllocEventID<GetHardEventByPipe(p1, p2)>();
        if constexpr (preset){
            setall();
        }
    }
    __aicore__ inline ~TEvent(){
        if constexpr (preset){
            release();
        }
    }
    __aicore__ inline void wait(){
        if (wait_cnt%3==0){
            wait_flag(p1, p2, id1);
        }else if (wait_cnt%3==1){
            wait_flag(p1, p2, id2);
        }else{
            wait_flag(p1, p2, id3);
        }
        wait_cnt ++;
    }
    __aicore__ inline void set(){
        if (set_cnt%3==0){
            set_flag(p1, p2, id1);
        }else if (set_cnt%3==1){
            set_flag(p1, p2, id2);
        }else{
            set_flag(p1, p2, id3);
        }
        set_cnt ++;
    }
    __aicore__ inline void setall(){
        set();
        set();
        set();
    }
    __aicore__ inline void release(){
        for (int i=wait_cnt; i<set_cnt; ++i){
            wait();
        }
    }

private:
    event_t id1, id2, id3;
    int wait_cnt = 0;
    int set_cnt = 0;
};


template <pipe_t p1, pipe_t p2, bool preset>
class QEvent{
public:
    __aicore__ inline QEvent(){
        TPipe* pipe_ptr = GetTPipePtr();
        id1 = (event_t)pipe_ptr->AllocEventID<GetHardEventByPipe(p1, p2)>();
        id2 = (event_t)pipe_ptr->AllocEventID<GetHardEventByPipe(p1, p2)>();
        id3 = (event_t)pipe_ptr->AllocEventID<GetHardEventByPipe(p1, p2)>();
        id4 = (event_t)pipe_ptr->AllocEventID<GetHardEventByPipe(p1, p2)>();
        if constexpr (preset){
            setall();
        }
    }
    __aicore__ inline ~QEvent(){
        if constexpr (preset){
            release();
        }
    }
    __aicore__ inline void wait(){
        if (wait_cnt%4==0){
            wait_flag(p1, p2, id1);
        }else if (wait_cnt%4==1){
            wait_flag(p1, p2, id2);
        }else if (wait_cnt%4==2){
            wait_flag(p1, p2, id3);
        }else{
            wait_flag(p1, p2, id4);
        }
        wait_cnt ++;
    }
    __aicore__ inline void set(){
        if (set_cnt%4==0){
            set_flag(p1, p2, id1);
        }else if (set_cnt%4==1){
            set_flag(p1, p2, id2);
        }else if (set_cnt%4==2){
            set_flag(p1, p2, id3);
        }else{
            set_flag(p1, p2, id4);
        }
        set_cnt ++;
    }
    __aicore__ inline void setall(){
        set();
        set();
        set();
        set();
    }
    __aicore__ inline void release(){
        for (int i=wait_cnt; i<set_cnt; ++i){
            wait();
        }
    }

private:
    event_t id1, id2, id3, id4;
    int wait_cnt = 0;
    int set_cnt = 0;
};



/* ------------- Funcs -------------- */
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

#if FC_ARCH_35X
// DN2NZ: GM holds the matrix transposed (GM[n, m] -> dst NZ[m, n]); W is the GM row stride (>= h).
// Dn2NzParams is an arch35 DataCopy shape, available on 3510 and 5102 alike
// (kernel_operator_data_copy_intf_impl.h gates it with 3510 || 5102).
template<typename T>
__aicore__ inline void GM2L1_DN2NZ(LocalTensor<T> dst, GlobalTensor<T> src, int h, int w, int W, int Hdst){
    Dn2NzParams param;
    param.dnNum = 1;
    param.nValue = h;
    param.dValue = w;
    param.srcDnMatrixStride = 0;
    param.srcDValue = W;
    param.dstNzC0Stride = (Hdst + 15) / 16 * 16;
    param.dstNzNStride = 1;
    param.dstNzMatrixStride = 0;
    DataCopy(dst, src, param);
}

#endif

// Dense MX scale: GM stores logical e8m0 scale [rows, k_groups] row-major. Reinterpret
// adjacent e8m0 pairs as half, then use Dn2Nz to materialize the compact physical stream
// consumed by l1_to_l0_mx: [ceil(rows / 16), ceil(k_groups / 2), 16, 2 bytes].
//
// 3510 only. The Dn2Nz move itself would work on 5102, but the scale stream has no
// consumer there: MmadMx / mad_mx do not exist on 5102 (see MMAD_MX below), so the
// whole MX path stops at the matmul.
template<typename T>
__aicore__ inline void GM2L1_MX_SCALE_DN2NZ(
    LocalTensor<T> dst,
    GlobalTensor<T> src,
    int rows,
    int kGroups,
    int srcKGroups)
{
#if FC_ARCH_3510
    static_assert(sizeof(T) == 1 && std::is_integral<T>::value,
                  "GM2L1_MX_SCALE_DN2NZ expects uint8_t-like dst/src");
    LocalTensor<half> dstHalf = dst.template ReinterpretCast<half>();
    GlobalTensor<half> srcHalf = src.template ReinterpretCast<half>();
    int dstHalfCols = CeilDiv(kGroups, 2);
    int srcHalfCols = CeilDiv(srcKGroups, 2);
    Dn2NzParams param;
    param.dnNum = 1;
    param.nValue = dstHalfCols;
    param.dValue = rows;
    param.srcDnMatrixStride = 0;
    param.srcDValue = srcHalfCols;
    param.dstNzC0Stride = dstHalfCols;
    param.dstNzNStride = 1;
    param.dstNzMatrixStride = 0;
    DataCopy(dstHalf, srcHalf, param);
#else
    static_assert(sizeof(T) == 0,
        "GM2L1_MX_SCALE_DN2NZ is only supported on a5/Atlas 350 (__NPU_ARCH__ == 3510): "
        "MC62 (5102) has no MX matmul to consume the scale stream");
#endif
}

// NOTE: This only support float
__aicore__ inline void GM2L1_ND2ZZ(LocalTensor<float> dst, GlobalTensor<float> src, int h, int w, int W, int Hdst){
    if (W<4096){
        Nd2NzParams param;
        param.ndNum = h/16;
        param.nValue = 16;
        param.dValue = w;
        param.srcNdMatrixStride = W*16;
        param.srcDValue = W;
        param.dstNzC0Stride = 16;
        param.dstNzNStride = 1;
        param.dstNzMatrixStride = Align16B(w)*16;
        DataCopy(dst, src, param);
    }else{
        Nd2NzParams param;
        param.ndNum = 1;
        param.nValue = 16;
        param.dValue = w;
        param.srcNdMatrixStride = 0;
        param.srcDValue = W;
        param.dstNzC0Stride = 16;
        param.dstNzNStride = 1;
        param.dstNzMatrixStride = 0;
        for (int i=0;i<h/16;++i){
            DataCopy(dst[i*16*Align16B(w)], src[i*16*W], param);
        }
    }
    if (h%16!=0){
        Nd2NzParams param;
        param.ndNum = 1;
        param.nValue = h%16;
        param.dValue = w;
        param.srcNdMatrixStride = 0;
        param.srcDValue = W;
        param.dstNzC0Stride = 16;
        param.dstNzNStride = 1;
        param.dstNzMatrixStride = 0;
        int tail_start = h/16*16;
        DataCopy(dst[tail_start*Align16B(w)], src[tail_start*W], param);
    }
}

template<typename T>
__aicore__ inline void GM2L1(LocalTensor<T> dst, GlobalTensor<T> src, int nBurst, int burstLen, int srcStride, int dstStride){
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


// 16x16 b16 block transpose (vnchwconv). Row strides in elements (each row
// base must be 32B aligned), rep strides in 32B blocks. repeat==1 forces both
// rep strides to 0 (HW treats them as a base offset on single repeats).
template<typename T>
__aicore__ inline void TRANSDATA5HD(LocalTensor<T> dst, LocalTensor<T> src,
        int repeat, int srcRowStride, int dstRowStride, int srcRepStride, int dstRepStride){
    uint64_t dstList[NCHW_CONV_ADDR_LIST_SIZE];
    uint64_t srcList[NCHW_CONV_ADDR_LIST_SIZE];
    for (int i = 0; i < NCHW_CONV_ADDR_LIST_SIZE; ++i) {
        dstList[i] = (uint64_t)dst[i * dstRowStride].GetPhyAddr();
        srcList[i] = (uint64_t)src[i * srcRowStride].GetPhyAddr();
    }
    TransDataTo5HDParams p;
    p.dstHighHalf = false;
    p.srcHighHalf = false;
    p.repeatTimes = (uint8_t)repeat;
    p.dstRepStride = repeat == 1 ? 0 : (uint16_t)dstRepStride;
    p.srcRepStride = repeat == 1 ? 0 : (uint16_t)srcRepStride;
    TransDataTo5HD<T>(dstList, srcList, p);
}

template<typename T>
__aicore__ inline void LOADL0(LocalTensor<T> dst, LocalTensor<T> src, int m, int n){
#ifdef __DAV_C220_CUBE__
    int C0 = 32 / sizeof(T);
    LoadData2DParams param;
    param.repeatTimes = Align16B(m)*((n+C0-1)/C0*C0)*sizeof(T)/32/16;
    param.srcStride = 1;
    LoadData(dst, src, param);
#elif FC_ARCH_35X
    // Both arch35 cubes need the V2 param form: the v1 LoadData2DParams path is
    // dead on 5102 (dav_m510/kernel_operator_mm_impl.h:27 LoadData2DL12L0ACal is
    // a bare ASSERT(false)), and the V2 form is what 3510 uses too.
    int C0 = 32 / sizeof(T);
    LoadData2DParamsV2 param;
    param.mStep = 1;
    param.kStep = Align16B(m)*((n+C0-1)/C0*C0)*sizeof(T)/32/16;
    param.srcStride = 1;
    param.dstStride = 1;
    LoadData(dst, src, param);
#else
    static_assert(sizeof(T) == 0,
        "LOADL0: unsupported target -- expected __DAV_C220_CUBE__, or __NPU_ARCH__ 3510 / 5102");
#endif
}

template<typename TDst, typename TSrc, typename TMx>
__aicore__ inline void LOADL0_MX(
    LocalTensor<TDst> dst,
    LocalTensor<TSrc> src,
    LocalTensor<TMx> srcMx,
    int mStep,
    int kStep,
    int srcStride,
    int dstStride,
    bool ifTranspose,
    int mxXStep,
    int mxYStep,
    int mxSrcStride,
    int mxDstStride)
{
#if FC_ARCH_3510
    LoadData2DParamsV2 param;
    param.mStep = mStep;
    param.kStep = kStep;
    param.srcStride = srcStride;
    param.dstStride = dstStride;
    param.ifTranspose = ifTranspose;

    LoadData2DMxParams mxParam;
    mxParam.xStartPosition = 0;
    mxParam.yStartPosition = 0;
    mxParam.xStep = mxXStep;
    mxParam.yStep = mxYStep;
    mxParam.srcStride = mxSrcStride;
    mxParam.dstStride = mxDstStride;

    auto srcMxE8m0 = srcMx.template ReinterpretCast<fp8_e8m0_t>();
    LoadData(dst, src, srcMxE8m0, param, mxParam);
#else
    static_assert(sizeof(TDst) == 0,
        "LOADL0_MX is only supported on a5/Atlas 350 (__NPU_ARCH__ == 3510). The MX load itself "
        "compiles on MC62 (5102) but there is no MX matmul there to consume it (see MMAD_MX)");
#endif
}

template<typename TDst, typename TSrc, typename TMx>
__aicore__ inline void L0NZ2NZ_MX(
    LocalTensor<TDst> dst,
    LocalTensor<TSrc> src,
    LocalTensor<TMx> srcMx,
    int mdst,
    int ndst,
    int msrc,
    int nsrc)
{
#if FC_ARCH_3510
    int C0 = 32 / sizeof(TSrc);
    int mStep = CeilDiv(mdst, 16);
    int kStep = CeilDiv(ndst, C0);
    int dataSrcStride = CeilDiv(msrc, 16);
    int dataDstStride = CeilDiv(mdst, 16);
    int mxKStep = CeilDiv(ndst, C0 * 2);
    int mxSrcStride = CeilDiv(nsrc, C0 * 2);
    LOADL0_MX(
        dst, src, srcMx,
        mStep, kStep, dataSrcStride, dataDstStride,
        false,
        mStep, mxKStep, mxSrcStride, mxKStep);
#else
    static_assert(sizeof(TDst) == 0,
        "L0NZ2NZ_MX is only supported on a5/Atlas 350 (__NPU_ARCH__ == 3510); MC62 (5102) has no MX matmul");
#endif
}

template<typename TDst, typename TSrc, typename TMx>
__aicore__ inline void L0NZ2ZN_MX(
    LocalTensor<TDst> dst,
    LocalTensor<TSrc> src,
    LocalTensor<TMx> srcMx,
    int mdst,
    int ndst,
    int msrc,
    int nsrc)
{
#if FC_ARCH_3510
    int C0 = 32 / sizeof(TSrc);
    int mStep = CeilDiv(mdst, 16);
    int kStep = CeilDiv(ndst, C0);
    int dataSrcStride = CeilDiv(msrc, 16);
    int dataDstStride = CeilDiv(ndst, 16);
    int mxXStep = CeilDiv(ndst, 16);
    int mxKStep = CeilDiv(mdst, C0 * 2);
    int mxSrcStride = CeilDiv(msrc, C0 * 2);

    LOADL0_MX(
        dst, src, srcMx,
        mStep, kStep, dataSrcStride, dataDstStride,
        true,
        mxXStep, mxKStep, mxSrcStride, mxKStep);
#else
    static_assert(sizeof(TDst) == 0,
        "L0NZ2ZN_MX is only supported on a5/Atlas 350 (__NPU_ARCH__ == 3510); MC62 (5102) has no MX matmul");
#endif
}


// load3d img2col window: L1 NC1HWC0 fmap -> L0A native hardware layout.
// a2/b* is validated as ZZ; a5pr/950PR is board validated.
// Args follow the documented Img2colView semantics in doc/conv2d.md: k/m
// start+extent on the virtual [M, K]; padValue fixed 0.
template <typename T>
__aicore__ inline void L12L0A_IMG2COL(LocalTensor<T> dst, LocalTensor<T> src,
    int h, int w, int c, int kh, int kw,
    int padL, int padR, int padT, int padB,
    int strideH, int strideW, int dilationH, int dilationW,
    int k0, int m0, int kExt, int mExt){
#if defined(__DAV_C220_CUBE__)
    // a2/V220: load3d natively materializes the full [mExt, kExt] window in one call.
    LoadData3DParamsV2<T> p;
    p.padList[0] = (uint8_t)padL; p.padList[1] = (uint8_t)padR;
    p.padList[2] = (uint8_t)padT; p.padList[3] = (uint8_t)padB;
    p.l1H = (uint16_t)h; p.l1W = (uint16_t)w;
    p.channelSize = (uint16_t)c;
    p.kExtension = (uint16_t)kExt; p.mExtension = (uint16_t)mExt;
    p.kStartPt = (uint16_t)k0; p.mStartPt = (uint16_t)m0;
    p.strideW = (uint8_t)strideW; p.strideH = (uint8_t)strideH;
    p.filterW = (uint8_t)kw; p.filterH = (uint8_t)kh;
    p.dilationFilterW = (uint8_t)dilationW; p.dilationFilterH = (uint8_t)dilationH;
    p.enTranspose = false; p.enSmallK = false;
    p.padValue = (T)0;
    p.filterSizeW = false; p.filterSizeH = false; p.fMatrixCtrl = false;
    LoadData(dst, src, p);
#elif FC_ARCH_35X
    // A5/C310 needs three registers programmed that LoadData does not touch, and
    // getting any of them wrong is silent. Reading the CANN implementation for
    // this arch (dav_c310/kernel_operator_mm_impl.h::LoadData3DV2L12L0ACal) makes
    // the contract explicit: it forwards only the per-instruction operands to
    // img2colv2_cbuf_to_ca and derives dstStride, nothing else.
    //
    //  * l1H, l1W and padList never reach the intrinsic. They exist only in the
    //    FMATRIX register, which LoadData does not write here despite
    //    IS_RESER_LOAD3D_DEFAULT_CONFIG being {true, true}. CANN's own arch35
    //    conv declares {false, false} and calls SetFmatrix itself.
    //  * The pad value likewise lives in a register, set by
    //    SetLoadDataPaddingValue.
    //  * The repeat count comes from Internal::g_rptConfig, a __BLOCK_LOCAL__ in
    //    kernel_utils.h that nothing initialises until SetLoadDataRepeat runs.
    //    Left alone it holds whatever the block last had, so the instruction
    //    emits an arbitrary number of fractals -- in practice one, which is why
    //    this used to appear to work while quietly depending on stale state.
    //
    // Without these, load3d on 950PR returns data unrelated to `src`: a probe
    // that filled L1 with a constant and read L0A back through an identity mmad
    // matched 0 of 256 cells, and 256 of 256 once they were issued.
    //
    // The K loop stays one C0 fractal per call, advancing the L0A dst by one
    // K-fractal (align16(mExt)*C0 elements) and kStartPt by C0; a following
    // mmad(K=kExt) then reads the whole NZ L0A. Board validated on Ascend950PR
    // across multi-K-chunk, multi-M-fractal, padding and stride; the earlier
    // form without these three calls was validated on Ascend950, where the stale
    // register state happened to be benign.
    //
    // MC62 (5102) takes the same body. dav_m510/kernel_operator_mm_impl.h:597
    // LoadData3DV2L12L0ACal forwards the identical 17 operands to
    // img2colv2_cbuf_to_ca as the 3510 one, and SetFmatrix /
    // SetLoadDataPaddingValue / SetLoadDataRepeat all exist there
    // (dav_m510/kernel_operator_mm_impl.h:501 / :540 / :571 -> set_fmatrix /
    // set_padding / set_l3d_rpt). Two 5102-specific notes:
    //   * dav_m510's Load3DSetFMatrixCal is NOT wrapped in 'if ASCEND_IS_AIC'
    //     (5102 is a single fused core), so LoadData would write FMATRIX itself;
    //     issuing SetFmatrix first is redundant, not harmful, and keeps the two
    //     arches on one code path.
    //   * the k/m alignment ASSERTs in kernel_operator_mm_base_impl.h are under
    //     '#elif __NPU_ARCH__ == 3510' and do not fire on 5102; the loop below
    //     satisfies them anyway (kStartPt advances by C0, mExtension/mStartPt are
    //     the caller's 16-aligned values).
    uint8_t padArr[4] = {(uint8_t)padL, (uint8_t)padR, (uint8_t)padT, (uint8_t)padB};
    SetFmatrix((uint16_t)h, (uint16_t)w, padArr, FmatrixMode::FMATRIX_LEFT);
    SetLoadDataPaddingValue<T>((T)0);
    // Field assignment, not brace init: LoadDataRepeatParam has a three-field and
    // a four-field constructor depending on the header this build picks up, so an
    // initializer list compiles on one A5 box and not the other. dstStride, where
    // the struct has it, is overwritten by SetLoadDataRepeatStride inside
    // LoadData anyway.
    LoadDataRepeatParam rptParam;
    rptParam.repeatStride = (uint16_t)0;
    rptParam.repeatTime = (uint8_t)1;
    rptParam.repeatMode = (uint8_t)0;
    SetLoadDataRepeat(rptParam);
    int C0 = 32 / sizeof(T);
    int dstKFracStride = ((mExt + 15) / 16 * 16) * C0;
    int nChunk = (kExt + C0 - 1) / C0;
    LoadData3DParamsV2<T> p;
    p.padList[0] = (uint8_t)padL; p.padList[1] = (uint8_t)padR;
    p.padList[2] = (uint8_t)padT; p.padList[3] = (uint8_t)padB;
    p.l1H = (uint16_t)h; p.l1W = (uint16_t)w;
    p.channelSize = (uint16_t)c;
    p.kExtension = (uint16_t)C0; p.mExtension = (uint16_t)mExt;
    p.mStartPt = (uint16_t)m0;
    p.strideW = (uint8_t)strideW; p.strideH = (uint8_t)strideH;
    p.filterW = (uint8_t)kw; p.filterH = (uint8_t)kh;
    p.dilationFilterW = (uint8_t)dilationW; p.dilationFilterH = (uint8_t)dilationH;
    p.enTranspose = false; p.enSmallK = false;
    p.padValue = (T)0;
    p.filterSizeW = false; p.filterSizeH = false; p.fMatrixCtrl = false;
    for (int i = 0; i < nChunk; i++) {
        p.kStartPt = (uint16_t)(k0 + i * C0);
        LoadData(dst[i * dstKFracStride], src, p);
    }
#else
    // No #else here used to mean an unknown target compiled this to an empty
    // function that loaded nothing, with no diagnostic at all.
    static_assert(sizeof(T) == 0,
        "L12L0A_IMG2COL: unsupported target -- expected __DAV_C220_CUBE__, or "
        "__NPU_ARCH__ 3510 / 5102");
#endif
}


template <typename T>
__aicore__ inline void L0NZ2ZZ(LocalTensor<T> dst, LocalTensor<T> src, int mdst, int ndst, int msrc, int nsrc){
#ifdef __DAV_C220_CUBE__
    LoadData2DParams param;
    int C0 = 32 / sizeof(T);
    param.repeatTimes = (ndst+C0-1)/(C0);
    param.srcStride = (msrc+15)/16;

    for (int i=0; i<(mdst+15)/16; ++i){
        LoadData(dst[16*i*((ndst+C0-1)/C0*C0)], src[i*16*C0], param);
    }
#else
    // Never implemented for arch35. The old '#elif __DAV_C310__' with an empty
    // body made this a silent no-op on A5; unused by fused_conv2d, so leave it
    // unimplemented but make calling it a hard error rather than a lie.
    static_assert(sizeof(T) == 0,
        "L0NZ2ZZ: not implemented for arch35 (__NPU_ARCH__ 3510 / 5102)");
#endif
}


template<typename T> 
__aicore__ inline void L0NZ2ZN(LocalTensor<T> dst, LocalTensor<T> src, int mdst, int ndst, int msrc, int nsrc){
#ifdef __DAV_C220_CUBE__
    if constexpr(std::is_same<T, int8_t>::value){
        LoadData2dTransposeParams loadDataParams;
        loadDataParams.startIndex = 0;
        loadDataParams.repeatTimes = (ndst + 31) / 32;
        loadDataParams.srcStride = (msrc + 31) / 32;
        loadDataParams.dstGap = 1;
        loadDataParams.dstFracGap = 0;
        for (int i=0; i<(mdst+31)/32; ++i){
            LoadDataWithTranspose(dst[i*32*Align32B(ndst)], src[i*32*32], loadDataParams);
        }
    }else{
        LoadData2DParams param;
        param.repeatTimes = (ndst+32/sizeof(T)-1)/(32/sizeof(T));
        param.srcStride = (msrc+15)/16;
        param.ifTranspose = true;

        int C0 = 32 / sizeof(T);

        for (int i=0; i<(mdst+15)/16; ++i){
            LoadData(dst[16*i*((ndst+C0-1)/C0*C0)], src[i*16*C0], param);
        }
    }
    
#elif FC_ARCH_35X
    // Same body on both arch35 cubes: LoadData2DParamsV2 with ifTranspose is
    // handled by dav_m510/kernel_operator_mm_impl.h:148 LoadData2DL12L0ACal
    // exactly as by the 3510 one.
    int C0 = 32 / sizeof(T);
    LoadData2DParamsV2 param;
    param.mStep = (mdst+15)/16;
    param.kStep = (ndst+C0-1)/C0;
    param.srcStride = (msrc+15)/16;
    param.dstStride = (ndst+15)/16;
    param.ifTranspose = true;
    LoadData(dst, src, param);
#else
    static_assert(sizeof(T) == 0,
        "L0NZ2ZN: unsupported target -- expected __DAV_C220_CUBE__, or __NPU_ARCH__ 3510 / 5102");
#endif
}

template<typename T> 
__aicore__ inline void L0NZ2NZ(LocalTensor<T> dst, LocalTensor<T> src, int mdst, int ndst, int msrc, int nsrc){
#ifdef __DAV_C220_CUBE__
    if (mdst==msrc){
        LOADL0(dst, src, mdst, ndst);
    }else{
        LoadData2DParams param;
        param.repeatTimes = (mdst+15)/16;
        param.srcStride = 1;
        int C0 = 32 / sizeof(T);
        for (int i=0; i<(ndst+C0-1)/C0; ++i){
            LoadData(dst[C0*i*((mdst+15)/16*16)], src[C0*i*((msrc+15)/16*16)], param);
        }
    }
#elif FC_ARCH_35X
    // Same body on both arch35 cubes. On 5102 this used to compile to an empty
    // function -- L0B was left holding whatever the previous tile put there, and
    // the mmad silently reused stale weights.
    LoadData2DParamsV2 param;
    param.mStep = (mdst+15)/16;
    param.kStep = (ndst+32/sizeof(T)-1)/(32/sizeof(T));
    param.srcStride = (msrc+15)/16;
    param.dstStride = (mdst+15)/16;
    LoadData(dst, src, param);
#else
    static_assert(sizeof(T) == 0,
        "L0NZ2NZ: unsupported target -- expected __DAV_C220_CUBE__, or __NPU_ARCH__ 3510 / 5102");
#endif
}


template<typename T> 
__aicore__ inline void L0NZ2NN(LocalTensor<T> dst, LocalTensor<T> src, int mdst, int ndst, int msrc, int nsrc){
#ifdef __DAV_C220_CUBE__
    if constexpr(std::is_same<T, int8_t>::value){
        LoadData2dTransposeParams loadDataParams;
        loadDataParams.startIndex = 0;
        loadDataParams.repeatTimes = (mdst + 31) / 32;
        loadDataParams.srcStride = 1;
        loadDataParams.dstGap = 0;
        loadDataParams.dstFracGap = (mdst + 31) / 32 - 1;
        for (int i=0; i<(ndst+31)/32; ++i){
            LoadDataWithTranspose(dst[i*32*Align32B(mdst)], src[i*32*Align32B(msrc)], loadDataParams);
        }
    }else{
        LoadData2DParams param;
        param.repeatTimes = (mdst+15)/16;
        param.srcStride = 1;
        param.ifTranspose = true;
        int C0 = 32 / sizeof(T);
        for (int i=0; i<(ndst+C0-1)/C0; ++i){
            LoadData(dst[C0*i*((mdst+15)/16*16)], src[C0*i*((msrc+15)/16*16)], param);
        }
    }
#else
    static_assert(sizeof(T) == 0,
        "L0NZ2NN: not implemented for arch35 (__NPU_ARCH__ 3510 / 5102)");
#endif
}


// NOTE: This only support float. Templated purely so that the unsupported-target
// static_assert below is dependent and therefore fires at the call site instead
// of at every parse of this header; T is always deduced as float.
template <typename T>
__aicore__ inline void L0ZZ2ZZ(LocalTensor<T> dst, LocalTensor<T> src, int mdst, int ndst, int msrc, int nsrc){
#ifdef __DAV_C220_CUBE__
    static_assert(std::is_same<T, float>::value, "L0ZZ2ZZ only supports float");
    if ((ndst == nsrc)&&(ndst%16>8)){
        LOADL0(dst, src, mdst, ndst);
        return;
    }

    LoadData2DParams param;
    param.repeatTimes = CeilDiv(ndst, 8);
    param.srcStride = 1;

    for (int i = 0; i < CeilDiv(mdst, 16); ++i){
        LoadData(
            dst[i * 16 * Align8B(ndst)],
            src[i * 16 * Align16B(nsrc)],
            param
        );
    }
#else
    static_assert(sizeof(T) == 0,
        "L0ZZ2ZZ: not implemented for arch35 (__NPU_ARCH__ 3510 / 5102)");
#endif
}

// NOTE: This only support float; templated for the same reason as L0ZZ2ZZ.
template <typename T>
__aicore__ inline void L0ZZ2NZ(LocalTensor<T> dst, LocalTensor<T> src, int mdst, int ndst, int msrc, int nsrc){
#ifdef __DAV_C220_CUBE__
    static_assert(std::is_same<T, float>::value, "L0ZZ2NZ only supports float");
    LoadData2DParams param;
    param.repeatTimes = CeilDiv(mdst, 16);
    param.srcStride = Align16B(nsrc) / 8;

    for (int i = 0; i < CeilDiv(ndst, 8); ++i){
        LoadData(
            dst[i * 8 * Align16B(mdst)],
            src[i * 8 * 16],
            param
        );
    }
#else
    static_assert(sizeof(T) == 0,
        "L0ZZ2NZ: not implemented for arch35 (__NPU_ARCH__ 3510 / 5102)");
#endif
}

template<typename T> 
__aicore__ inline void L0ZZ2NN(LocalTensor<T> dst, LocalTensor<T> src, int mdst, int ndst, int msrc, int nsrc){
#ifdef __DAV_C220_CUBE__
    LoadData2dTransposeParams loadDataParams;
    loadDataParams.startIndex = 0;
    loadDataParams.repeatTimes = (mdst + 15) / 16;
    loadDataParams.srcStride = (nsrc + 15) / 16;
    loadDataParams.dstGap = 1;
    loadDataParams.dstFracGap = 0;
    for (int i=0; i<(ndst+15)/16; ++i){
        LoadDataWithTranspose(dst[i*16*Align16B(mdst)], src[i*16*16], loadDataParams);
    }
#else
    static_assert(sizeof(T) == 0,
        "L0ZZ2NN: not implemented for arch35 (__NPU_ARCH__ 3510 / 5102); "
        "LoadDataWithTranspose is a hard ASSERT(false) on 5102 "
        "(dav_m510/kernel_operator_mm_impl.h:341)");
#endif
}

template<typename T> 
__aicore__ inline void L0ZZ2ZN(LocalTensor<T> dst, LocalTensor<T> src, int mdst, int ndst, int msrc, int nsrc){
#ifdef __DAV_C220_CUBE__
    LoadData2dTransposeParams loadDataParams;
    loadDataParams.startIndex = 0;
    loadDataParams.repeatTimes = CeilDiv(ndst,16);
    loadDataParams.srcStride = 1;
    loadDataParams.dstGap = 0;
    loadDataParams.dstFracGap = CeilDiv(ndst, 16) - 1;
    for (int i=0; i<(mdst+15)/16;++i){
        LoadDataWithTranspose(dst[i*16*Align16B(ndst)], src[i*16*Align16B(nsrc)], loadDataParams);
    }
#else
    static_assert(sizeof(T) == 0,
        "L0ZZ2ZN: not implemented for arch35 (__NPU_ARCH__ 3510 / 5102); "
        "LoadDataWithTranspose is a hard ASSERT(false) on 5102 "
        "(dav_m510/kernel_operator_mm_impl.h:341)");
#endif
}


template <typename TDst, typename TSrc>
__aicore__ inline void L1_TO_BT(LocalTensor<TDst> dstC2, LocalTensor<TSrc> srcL1, int n){
#if defined(__DAV_C220_CUBE__) || FC_ARCH_35X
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
#if FC_ARCH_5102 && defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1

    // ================= FC_CPUSIM_BACKFILL ===================================
    // CPU-SIMULATION ONLY.  Double-gated on FC_ARCH_5102 && ASCENDC_CPU_DEBUG,
    // so this cannot reach device codegen.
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
#else
    DataCopy(dstC2, srcL1, {(uint16_t)1, lenBurst, (uint16_t)0, (uint16_t)0});
#endif
#elif FC_ARCH_C220_NOCUBE
    // No body: the kernel .cpp is compiled once per core type (AIC/AIV); on the
    // a2 vector (AIV) compile __DAV_C220_CUBE__ is undefined, so this template must
    // compile to an empty no-op (it is only ever called on the cube side), exactly
    // like LOADL0 and the other cube-only wrappers. The DSL-level assert_valid_device
    // gate already rejects unsupported devices.
#else
    static_assert(sizeof(TDst) == 0,
        "L1_TO_BT: unsupported target -- expected __DAV_C220_CUBE__ (or the a2 AIV compile), "
        "or __NPU_ARCH__ 3510 / 5102");
#endif
}


template<typename T>
__aicore__ inline void GM2UB(LocalTensor<T> dst, GlobalTensor<T> src, int nBurst, int burstLen, int srcStride, int dstStride){
    DataCopyParams param;
    param.blockCount = nBurst;
    param.blockLen = burstLen;
    param.srcStride = srcStride;
    param.dstStride = dstStride;
    DataCopy(dst, src, param);
}

template<typename T>
__aicore__ inline void GM2UBPAD(LocalTensor<T> dst, GlobalTensor<T> src, int nBurst, int burstLenByte, int srcStrideByte, int dstStride){
    DataCopyExtParams param;
    param.blockCount = nBurst;
    param.blockLen = burstLenByte;
    param.srcStride = srcStrideByte;
    param.dstStride = dstStride;

    DataCopyPadExtParams<T> padparam;
    padparam.isPad = false;
    padparam.leftPadding = 0;
    padparam.rightPadding = 0;
    DataCopyPad(dst, src, param, padparam);
}

#if FC_ARCH_35X
template<typename T, uint8_t dim, const NdDmaConfig& config = kDefaultNdDmaConfig>
__aicore__ inline void GM2UB_ND_DMA(LocalTensor<T> dst, GlobalTensor<T> src, const NdDmaLoopInfo<dim>& loopInfo, T constantValue){
    NdDmaParams<T, dim> params{loopInfo, constantValue};
    NdDmaDci();
    DataCopy<T, dim, config>(dst, src, params);
}
#endif

template<typename T>
__aicore__ inline void UB2GM(GlobalTensor<T> dst, LocalTensor<T> src, int nBurst, int burstLen, int srcStride, int dstStride){
    DataCopyParams param;
    param.blockCount = nBurst;
    param.blockLen = burstLen;
    param.srcStride = srcStride;
    param.dstStride = dstStride;
    DataCopy(dst, src, param);
}

template<typename T>
__aicore__ inline void UB2GMPAD(GlobalTensor<T> dst, LocalTensor<T> src, int nBurst, int burstLenByte, int srcStride, int dstStrideByte){
    DataCopyExtParams param;
    param.blockCount = nBurst;
    param.blockLen = burstLenByte;
    param.srcStride = srcStride;
    param.dstStride = dstStrideByte;

    DataCopyPad(dst, src, param);
}

template<typename T>
__aicore__ inline void UB2UB(LocalTensor<T> dst, LocalTensor<T> src, int nBurst, int burstLen, int srcStride, int dstStride){
    DataCopyParams param;
    param.blockCount = nBurst;
    param.blockLen = burstLen;
    param.srcStride = srcStride;
    param.dstStride = dstStride;
    DataCopy(dst, src, param);
}

template<typename T>
__aicore__ inline void UB2L1(LocalTensor<T> dst, LocalTensor<T> src, int nBurst, int burstLen, int srcStride, int dstStride){
    DataCopyParams param;
    param.blockCount = nBurst;
    param.blockLen = burstLen;
    param.srcStride = srcStride;
    param.dstStride = dstStride;
    DataCopy(dst, src, param);
}

template<typename T>
__aicore__ inline void UB2L1_NZ(LocalTensor<T> dst, LocalTensor<T> src, int mdst, int ndst, int msrc, int nsrc, int Msrc = -1){
    // msrc = valid rows to copy (src view span); Msrc = physical fractal-row stride of the src
    // NZ tile (src shape). srcStride = Msrc - msrc skips the per-fractal-col padding rows (e.g.
    // an odd stride used to dodge UB bank conflict). Msrc < 0 -> compact (Msrc == msrc, srcStride 0,
    // identical to the old behaviour). NZ row = C0 elems = 32B = 1 datablock, so the diff is in rows.
    const int C0 = 32 / sizeof(T);
    if (Msrc < 0) Msrc = msrc;
    DataCopyParams param;
    param.blockCount = (nsrc + C0 - 1) / C0;
    param.blockLen = msrc;
    param.srcStride = Msrc - msrc;
    param.dstStride = (mdst + 15) / 16 * 16 - msrc;
    DataCopy(dst, src, param);
}

template<typename T>
__aicore__ inline void UB2L1_ND2NZ(LocalTensor<T> dst, LocalTensor<T> src, int mdst, int ndst, int msrc, int nsrc, int Nsrc){
    // default msrc <= mdst, nsrc <= Nsrc.  nsrc is the span of columns
    // being moved; Nsrc is the row stride of the underlying src tile.
    const int C0 = 32 / sizeof(T);
    DataCopyParams param;
    param.blockCount = msrc;
    param.blockLen = 1;
    param.srcStride = (Nsrc + C0 - 1) / C0 - 1;
    param.dstStride = 0;
    for (int i=0; i<(nsrc + C0 - 1) / C0; ++i){
        DataCopy(dst[i*C0*((mdst + 15) / 16 * 16)], src[i*C0], param);
    }
}

template<typename T>
__aicore__ inline void UB2UB_ND2NZ(LocalTensor<T> dst, LocalTensor<T> src, int mdst, int ndst, int msrc, int nsrc){
    const int C0 = 32 / sizeof(T);
    DataCopyParams param;
    param.blockCount = (nsrc + C0 - 1) / C0;
    param.blockLen = 1;
    param.srcStride = 0;
    param.dstStride = (mdst + 15) / 16 * 16 - 1;
    for (int i=0; i<msrc; ++i){
        DataCopy(dst[i*C0], src[i*nsrc], param);
    }
}

template<typename T>
__aicore__ inline void UB2UB_ND2NZ_COMPACT(LocalTensor<T> dst, LocalTensor<T> src, int m, int n){
    const int C0 = 32 / sizeof(T);
    DataCopyParams param;
    param.blockCount = (n + C0 - 1) / C0;
    param.blockLen = 1;
    param.srcStride = 0;
    param.dstStride = m - 1;
    for (int i=0; i<m; ++i){
        DataCopy(dst[i*C0], src[i*n], param);
    }
}


template <typename T, typename T2>
__aicore__ inline void L0C2L1(LocalTensor<T> dst, LocalTensor<T2> src, int m, int n, int dst_M, int nz_M, bool reluEn){
#ifdef __DAV_C220_CUBE__
    // Temporarily disable the C220 float->float L0C2L1 path.
    // Keep the old branch commented for reference until support is clarified.
    /*
    if constexpr(std::is_same<T, float>::value && std::is_same<T2, float>::value){
        copy_matrix_cc_to_cbuf((__cbuf__ T*)dst.GetPhyAddr(), (__cc__ T2*)src.GetPhyAddr(), 0, n, m, dst_M*2, (nz_M+15)/16*16, 0, NoQuant, (uint8_t)reluEn, false, false);
    }else
    */
    if constexpr(std::is_same<T, half>::value && std::is_same<T2, float>::value){
        copy_matrix_cc_to_cbuf((__cbuf__ T*)dst.GetPhyAddr(), (__cc__ T2*)src.GetPhyAddr(), 0, n, m, dst_M, (nz_M+15)/16*16, 0, F322F16, (uint8_t)reluEn, false, false);
    }else if constexpr(std::is_same<T, bfloat16_t>::value && std::is_same<T2, float>::value){
        copy_matrix_cc_to_cbuf((__cbuf__ T*)dst.GetPhyAddr(), (__cc__ T2*)src.GetPhyAddr(), 0, n, m, dst_M, (nz_M+15)/16*16, 0, F322BF16, (uint8_t)reluEn, false, false);
    }else{
        copy_matrix_cc_to_cbuf((__cbuf__ T*)dst.GetPhyAddr(), (__cc__ T2*)src.GetPhyAddr(), 0, n, m, dst_M*sizeof(T2)/2, (nz_M+15)/16*16, 0, NoQuant, (uint8_t)reluEn, false, false);
    }
#elif FC_ARCH_3510
    // This one does not support relu yet. Need to implement in the future 
    QuantMode_t q;
    if constexpr(std::is_same<T, float>::value && std::is_same<T2, float>::value){
        q = NoQuant; 
    }else if constexpr(std::is_same<T, half>::value && std::is_same<T2, float>::value){
        q = F322F16;
    }else if constexpr(std::is_same<T, bfloat16_t>::value && std::is_same<T2, float>::value){
        q = F322BF16;
    }else{
        q = NoQuant;
    }
    if constexpr(std::is_same<T, float>::value && std::is_same<T2, float>::value){
        copy_matrix_cc_to_cbuf((__cbuf__ float*) dst.GetPhyAddr(), (__cc__ float*) src.GetPhyAddr(), 0, n, m, (dst_M+15)/16*16*8, (nz_M+15)/16*16, 0, 0, 0, NoQuant,
                                (uint8_t)reluEn, true, false, 0, 0, false, false,
                                0, false, false, false, false, false, false);
    }
    else{
        copy_matrix_cc_to_cbuf((__cbuf__ T*) dst.GetPhyAddr(), (__cc__ T2*) src.GetPhyAddr(), 0, n, m, (dst_M+15)/16*16*16, (nz_M+15)/16*16, 0, 0, 0, q,
                                (uint8_t)reluEn, false, false, 0, 0, false, false,
                                0, false, false, false, false, false, false);
    }

#elif FC_ARCH_5102
    // 5102 cannot reuse the raw call above: its copy_matrix_cc_to_cbuf takes a
    // different operand list -- dav_m510/kernel_operator_fixpipe_impl.h:284 passes
    // preClipReluMode where dav_3510/kernel_operator_fixpipe_impl.h:217 passes a
    // literal 0, and 5102 adds the FIX_SHIFT operand. Go through the public
    // Fixpipe instead; the raw-intrinsic route is exactly what made this wrapper
    // compile to an empty function on 5102 in the first place.
    //
    // It is the same instruction, not a different one. With CO2Layout::NZ,
    // FixpipeL0C2L1Impl (dav_m510:705) skips SetLoop3Para, takes the
    // preReluMode == NO_RELU path, and FixpipeL0cToL1 (dav_m510:255) emits
    //   copy_matrix_cc_to_cbuf(dst, src, 0, nSize, mSize, dstStride, srcStride, 0,
    //                          preClipReluMode, unitFlag, quantPre, reluEn,
    //                          false, nz2ndEn=false, NoConv, 0, ..., nz2dnEn=false)
    // with nIterIndex = 0 (so srcOffset = dstOffset = 0) -- operand for operand
    // what the a5 branch above spells out, with unitFlag = 0 and
    // preClipReluMode = NOCLIP_RELU (0).
    //
    // dstStride keeps the copy_matrix convention: alignedM * C0 ELEMENTS of the
    // DESTINATION dtype -- *16 for a b16 destination (C0 = 16), *32 for a b8 one.
    // Spelled as 32/sizeof(T) rather than the literal 16 it used to be: for a b16
    // destination the two agree bit for bit, and the general form stops the
    // constant from being silently wrong for a b8 destination. That the unit is
    // elements and not C0 blocks was MEASURED in the 5102 CPU simulation -- see
    // the note on L0C2L1_VREQ8 below.
    //
    // The fp32 L0C -> fp32 L1 case is deliberately NOT routed here. The a5 branch
    // above passes channelSplit = true (the 13th operand) to split the 16-wide C0
    // into the two 8-wide halves an fp32 NZ tile needs, and the public Fixpipe
    // cannot express that: FixpipeL0cToL1 hardcodes that operand to false and
    // dav_m510/kernel_operator_fixpipe_impl.h:255 asserts isChannelSplit == false
    // for L0C -> L1. Silently dropping it would write the wrong layout, so asking
    // for it is a compile error instead. NOTE that fused_conv2d itself no longer
    // instantiates this wrapper at all: its L0C -> L1 hop is the requantising
    // L0C2L1_VREQ8 below (int32 L0C -> int8 L1). L0C2L1 is kept as the vendored
    // scalar twin, so the branch above must stay general.
    QuantMode_t q;
    if constexpr(std::is_same<T, half>::value && std::is_same<T2, float>::value){
        q = F322F16;
    }else if constexpr(std::is_same<T, bfloat16_t>::value && std::is_same<T2, float>::value){
        q = F322BF16;
    }else{
        q = NoQuant;
    }
    static_assert(!(std::is_same<T, float>::value && std::is_same<T2, float>::value),
        "L0C2L1: fp32 L0C -> fp32 L1 needs the channelSplit fixpipe operand, which the public "
        "AscendC Fixpipe hardcodes to false and dav_m510 asserts must be false for L0C -> L1; "
        "not reachable on __NPU_ARCH__ == 5102 through this wrapper");
    FixpipeParamsC310<CO2Layout::NZ> p;
    p.nSize = (uint16_t)n;
    p.mSize = (uint16_t)m;
    p.srcStride = (uint16_t)((nz_M+15)/16*16);
    p.dstStride = (uint32_t)((dst_M+15)/16*16*(32/(int)sizeof(T)));
    p.quantPre = q;
    p.deqScalar = 0;
    p.reluEn = reluEn;
    p.isChannelSplit = false;
    Fixpipe<T, T2, CFG_NZ>(dst, src, p);
#else
    static_assert(sizeof(T) == 0,
        "L0C2L1: unsupported target -- expected __DAV_C220_CUBE__, or __NPU_ARCH__ 3510 / 5102");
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
// Rounding is round-half-to-even. PackDeqScalar (below) builds [31:13]+[45:37];
// bit 46 is the caller's, exactly as in ResolveFixpipeQuant's scalar REQ8 case.
// NOTE the 0x3F80000000000000 spelling used elsewhere in ops-nn (fp32 in the HIGH
// half) is WRONG for this path -- measured, it yields 0.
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
                                    int m, int n, int dst_M, int nz_M, bool reluEn = false, uint8_t unitFlag = 0){
#if FC_ARCH_35X
    static_assert(sizeof(T) == 1 && std::is_integral<T>::value,
        "L0C2L1_VREQ8: VREQ8 is the int32 -> 8-bit requant; the L1 destination must be int8_t or uint8_t");
    static_assert(std::is_integral<T2>::value && sizeof(T2) == 4,
        "L0C2L1_VREQ8: the L0C source must be an int32 accumulator (the 5102 cube has no other kind)");
    FixpipeParamsArch3510<CO2Layout::NZ> p;
    p.nSize = (uint16_t)n;
    p.mSize = (uint16_t)m;
    p.srcStride = (uint16_t)((nz_M + 15) / 16 * 16);
    p.dstStride = (uint32_t)((dst_M + 15) / 16 * 16 * (32 / (int)sizeof(T)));
    p.quantPre = QuantMode_t::VREQ8;
    p.preReluMode = ReluMode::NO_RELU;
    p.preClipReluMode = ClipReluMode::NOCLIP_RELU;
    p.reluEn = reluEn;
    p.unitFlag = unitFlag;
    p.isChannelSplit = false;
    Fixpipe<T, T2, CFG_NZ>(dst, src, scaleL1, p);
#else
    static_assert(sizeof(T) == 0,
        "L0C2L1_VREQ8: the per-channel requantising L0C -> L1 fixpipe is arch35 only "
        "(__NPU_ARCH__ 3510 / 5102)");
#endif
}


// Pack an a2/V220 fixpipe scalar-quant deqScalar (validated on Ascend910B3):
//   [31:13] scale  -- float19 (top 19 bits of the fp32 scale; low 13 bits unused)
//   [45:37] offset -- signed int9, added after the int9 round
//   [46]    sign   -- set by the caller from the dst dtype, NOT here
__aicore__ inline uint64_t PackDeqScalar(float scale, int offset){
    union { float f; uint32_t u; } cvt; cvt.f = scale;
    uint64_t deq = (uint64_t)(cvt.u & 0xFFFFE000u);            // scale  -> [31:13]
    deq |= ((uint64_t)((uint32_t)offset & 0x1FFu)) << 37;      // offset -> [45:37]
    return deq;
}

// L0C -> GM with an optional scalar dequant/requant. The fixpipe quant MODE is
// inferred from the (src, dst) dtype pair, and for 8-bit output the signed/unsigned
// saturation is taken from the dst dtype (int8_t -> signed, uint8_t -> unsigned).
// scale/offset feed the deqScalar; they are ignored by the pure-cast modes.
// scaledQuant=true (set by codegen when l0c.requant() supplies a non-default scale/offset)
// switches the fp32->float/half/bf16 casts to their a5-only scaled QF322*_PRE variants.
// Resolve the fixpipe scalar quant MODE + packed deqScalar from the (dst T, L0C-src T2) dtype
// pair. Shared by the L0C->GM and L0C->UB stores so the two stay in lock-step. scaledQuant
// routes the fp32->float/half/bf16 casts to the a5-only scaled QF322*_PRE variants; hif8Hybrid
// picks QF322HIF8_PRE_HYBRID. scale/offset feed the deqScalar (ignored by the pure-cast modes).
template <typename T, typename T2>
__aicore__ inline void ResolveFixpipeQuant(QuantMode_t& q, uint64_t& deqScalar, float scale, int offset, bool scaledQuant, bool hif8Hybrid){
    deqScalar = 0;
    if constexpr(std::is_same<T, float>::value && std::is_same<T2, float>::value){
#if FC_ARCH_35X
        if (scaledQuant){ q = QF322F32_PRE; deqScalar = PackDeqScalar(scale, 0); }  // a5: scaled fp32 L0C -> fp32
        else q = NoQuant;
#else
        q = NoQuant;
#endif
    }else if constexpr(std::is_same<T, half>::value && std::is_same<T2, float>::value){
        if (scaledQuant){ q = QF322F16_PRE; deqScalar = PackDeqScalar(scale, 0); }   // a5: scaled fp32 L0C -> fp16
        else q = F322F16;
    }else if constexpr(std::is_same<T, bfloat16_t>::value && std::is_same<T2, float>::value){
        if (scaledQuant){ q = QF322BF16_PRE; deqScalar = PackDeqScalar(scale, 0); }  // a5: scaled fp32 L0C -> bf16
        else q = F322BF16;
    }else if constexpr(std::is_same<T, bfloat16_t>::value && std::is_integral<T2>::value){
        q = QS322BF16_PRE; deqScalar = PackDeqScalar(scale, 0);           // a5: int32 L0C -> bf16 dequant
    }else if constexpr(std::is_same<T, half>::value && std::is_integral<T2>::value){
        q = DEQF16; deqScalar = PackDeqScalar(scale, 0);                  // int32 L0C -> fp16 dequant
    }else if constexpr(sizeof(T) == 1 && std::is_integral<T>::value && std::is_same<T2, float>::value){
        q = QF322B8_PRE; deqScalar = PackDeqScalar(scale, offset);        // fp32 L0C -> 8-bit
        if constexpr(std::is_signed<T>::value) deqScalar |= (1ULL << 46); // s8 dst -> signed saturation
    }else if constexpr(sizeof(T) == 1 && std::is_integral<T>::value && std::is_integral<T2>::value){
        q = REQ8; deqScalar = PackDeqScalar(scale, offset);              // int32 L0C -> 8-bit requant
        if constexpr(std::is_signed<T>::value) deqScalar |= (1ULL << 46); // s8 dst -> signed saturation
#if FC_ARCH_35X
    }else if constexpr(std::is_same<T, float8_e4m3_t>::value && std::is_same<T2, float>::value){
        q = QF322FP8_PRE; deqScalar = PackDeqScalar(scale, 0);            // a5: fp32 L0C -> fp8 e4m3
    }else if constexpr(std::is_same<T, hifloat8_t>::value && std::is_same<T2, float>::value){
        q = hif8Hybrid ? QF322HIF8_PRE_HYBRID : QF322HIF8_PRE;            // a5: fp32 L0C -> hif8
        deqScalar = PackDeqScalar(scale, 0);                             // (hybrid vs half-to-away rounding)
#endif
    }else{
        q = NoQuant;
    }
}

template <typename T, typename T2>
__aicore__ inline void L0C2GM_NZ2ND(GlobalTensor<T> dst, LocalTensor<T2> src, int m, int n, int N, int nz_M, bool reluEn, float scale = 1.0f, int offset = 0, bool scaledQuant = false, bool hif8Hybrid = false){
    QuantMode_t q;
    uint64_t deqScalar;
    ResolveFixpipeQuant<T, T2>(q, deqScalar, scale, offset, scaledQuant, hif8Hybrid);
#ifdef __DAV_C220_CUBE__
    FixpipeParamsV220 fixpipeParams;
    fixpipeParams.nSize = n;
    fixpipeParams.mSize = m;
    fixpipeParams.srcStride = (nz_M+15)/16*16;
    fixpipeParams.dstStride = N;
    fixpipeParams.ndNum = 1;
    fixpipeParams.srcNdStride = 1;
    fixpipeParams.dstNdStride = 1;
    fixpipeParams.quantPre = q;
    fixpipeParams.deqScalar = deqScalar;
    fixpipeParams.reluEn = reluEn;
    Fixpipe(dst, src, fixpipeParams);
#elif FC_ARCH_35X
    // a5/C310 reuses the shared deqScalar packing (PackDeqScalar + sign bit, above the
    // #ifdef); this assumes the a5 bit-layout matches a2/V220 -- validated on Ascend950 cannsim.
    //
    // Unchanged on MC62 (5102): FixpipeParamsC310 / FixpipeParamsArch3510 are declared
    // without any arch guard (kernel_struct_fixpipe.h:190/225 -- 5102 only adds a
    // defaulted fixShiftVal), and the L0C->GM Fixpipe overload taking them is gated
    // '(__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 5102)'
    // (kernel_operator_fixpipe_intf_impl.h:250). Before this change the whole store
    // compiled away on 5102 and the operator produced no output at all.
    FixpipeParamsC310 fixpipeParams;
    fixpipeParams.nSize = n;
    fixpipeParams.mSize = m;
    fixpipeParams.srcStride = (nz_M+15)/16*16;
    fixpipeParams.dstStride = N;
    fixpipeParams.quantPre = q;
    fixpipeParams.deqScalar = deqScalar;
    fixpipeParams.reluEn = reluEn;
    Fixpipe(dst, src, fixpipeParams);
#else
    static_assert(sizeof(T) == 0,
        "L0C2GM_NZ2ND: unsupported target -- expected __DAV_C220_CUBE__, or __NPU_ARCH__ 3510 / 5102");
#endif
}


// L0C -> GM with a PER-CHANNEL requant (VREQ8), NZ2ND: the int32 accumulator
// becomes an int8 [m, n] row-major tile in GM. Same scale table and the same
// entry encoding as L0C2L1_VREQ8 above -- read that comment, it is the contract.
//
// This is the VECTOR-quant twin of L0C2GM_NZ2ND. It is a separate wrapper rather
// than a flag on that one because the two take different Fixpipe overloads: the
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
#if FC_ARCH_35X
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
#else
    static_assert(sizeof(T) == 0,
        "L0C2GM_NZ2ND_VREQ8: the per-channel requantising L0C -> GM fixpipe is arch35 only "
        "(__NPU_ARCH__ 3510 / 5102)");
#endif
}


// L0C [m, n] tile -> GM kept NZ ([C1=n/16] strips of [mPad, 16]); dst points at the
// tile's row m0 inside strip 0, strips are mPad rows apart. One native NZ fixpipe:
// needs the explicit CFG_NZ template config (the default config is NZ2ND and reads
// dstStride as an ND row width); dstStride = strip-to-strip in 32B blocks (mPad*2 for
// fp32), the copy_matrix dst_M*2 convention. quantPre dispatch shared with NZ2ND
// (ResolveFixpipeQuant). 910B3-validated over a unit scan.
template <typename T, typename T2>
__aicore__ inline void L0C2GM_NZ2NZ(GlobalTensor<T> dst, LocalTensor<T2> src, int m, int n, int mPad, int nz_M, bool reluEn = false, float scale = 1.0f, int offset = 0, bool scaledQuant = false, bool hif8Hybrid = false){
    QuantMode_t q;
    uint64_t deqScalar;
    ResolveFixpipeQuant<T, T2>(q, deqScalar, scale, offset, scaledQuant, hif8Hybrid);
#ifdef __DAV_C220_CUBE__
    FixpipeParamsV220 p;
    p.nSize = n;
    p.mSize = m;
    p.srcStride = (nz_M+15)/16*16;
    p.dstStride = mPad * 16 * sizeof(T) / 32;
    p.quantPre = q;
    p.deqScalar = deqScalar;
    p.reluEn = reluEn;
    Fixpipe<T, T2, CFG_NZ>(dst, src, p);
#elif FC_ARCH_35X
    // CFG_NZ = {CO2Layout::NZ}, so the params must be templated to the same NZ
    // format (the default FixpipeParamsC310 is ROW_MAJOR and won't match Fixpipe<CFG_NZ>).
    FixpipeParamsC310<CO2Layout::NZ> p;
    p.nSize = n;
    p.mSize = m;
    p.srcStride = (nz_M+15)/16*16;
    // a5/C310 Fixpipe dstStride is in ELEMENTS (mirrors L0C2GM_NZ2ND's dstStride=N),
    // not a2/V220's 32B-block unit. The NZ strip-to-strip stride is mPad*C0 elements.
    p.dstStride = mPad * 16;
    p.quantPre = q;
    p.deqScalar = deqScalar;
    p.reluEn = reluEn;
    Fixpipe<T, T2, CFG_NZ>(dst, src, p);
#else
    static_assert(sizeof(T) == 0,
        "L0C2GM_NZ2NZ: unsupported target -- expected __DAV_C220_CUBE__, or __NPU_ARCH__ 3510 / 5102");
#endif
}


// L0C [m, n] tile -> GM transposed to DN: the NZ2DN fixpipe (CO2Layout::COLUMN_MAJOR)
// writes the transpose, out[j, i] = L0C[i, j], so the dst is an [n, m] ND plane.
// dstStride = M_dst, the row width of that [n, m] dst (>= m), in ELEMENTS -- mirrors
// L0C2GM_NZ2ND's dstStride=N (the C310 element convention), not the a2/V220 32B-block
// unit. nSize/mSize still describe the L0C source tile (n cols, m rows); only the
// write pattern is transposed. quantPre dispatch shared with NZ2ND (ResolveFixpipeQuant).
// arch35 only (3510 / 5102) -- validated on Ascend950 cannsim; the NZ2DN fixpipe and
// Nz2DnParams are gated '(__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 5102)' throughout
// AscendC, and dav_m510/kernel_operator_fixpipe_impl.h:229 SetLoop3Para handles
// CO2Layout::COLUMN_MAJOR the same way dav_3510 does.
template <typename T, typename T2>
__aicore__ inline void L0C2GM_NZ2DN(GlobalTensor<T> dst, LocalTensor<T2> src, int m, int n, int M_dst, int nz_M, bool reluEn = false, float scale = 1.0f, int offset = 0, bool scaledQuant = false, bool hif8Hybrid = false, uint8_t unitFlag = 0){
    QuantMode_t q;
    uint64_t deqScalar;
    ResolveFixpipeQuant<T, T2>(q, deqScalar, scale, offset, scaledQuant, hif8Hybrid);
#if FC_ARCH_35X
    // CFG_COLUMN_MAJOR = {CO2Layout::COLUMN_MAJOR}; the params must be templated to the
    // same DN format (the default FixpipeParamsC310 is ROW_MAJOR).
    FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> p;
    p.nSize = n;
    p.mSize = m;
    p.srcStride = (nz_M+15)/16*16;
    p.dstStride = M_dst;
    // Nz2DnParams{dnNum, srcNzMatrixStride, dstDnMatrixStride, srcNzC0Stride}. The
    // default ctor leaves srcNzC0Stride=0 (innermost/loop0 source stride), which pins
    // the source m-walk to row 0 -- every output column then gets src[0, n] (verified on
    // Ascend950 cannsim). The matmul adv_api (FixpipeParamsUtil, arch 3510) sets {1,0,0,1};
    // mirror it so the transpose actually advances the source.
    p.params = {1, 0, 0, 1};
    p.quantPre = q;
    p.deqScalar = deqScalar;
    p.reluEn = reluEn;
    p.unitFlag = unitFlag;
    Fixpipe<T, T2, CFG_COLUMN_MAJOR>(dst, src, p);
#else
    static_assert(sizeof(T) == 0,
        "L0C2GM_NZ2DN (NZ2DN fixpipe) is only supported on arch35 (__NPU_ARCH__ 3510 / 5102)");
#endif
}


// L0C -> UB with an optional scalar dequant/requant (a5/C310 only). Mirrors L0C2GM_NZ2ND's
// quant dispatch (shared ResolveFixpipeQuant). dualMode = 0(SINGLE)/1(SPLITM)/2(SPLITN); the
// requant/relu features are only valid in SINGLE (the stub gates this), so scale/offset/
// scaledQuant/hif8Hybrid keep their plain-cast defaults for the dual-lane stores.
template <typename T, typename T2>
__aicore__ inline void L0C2UB_NZ2ND(LocalTensor<T> dst, LocalTensor<T2> src, int m, int n, int N, int nz_M, int dualMode, bool subBlkId, bool reluEn = false, float scale = 1.0f, int offset = 0, bool scaledQuant = false, bool hif8Hybrid = false){
    QuantMode_t q;
    uint64_t deqScalar;
    ResolveFixpipeQuant<T, T2>(q, deqScalar, scale, offset, scaledQuant, hif8Hybrid);
#if FC_ARCH_35X
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
    fixpipeParams.nSize = n;
    fixpipeParams.mSize = m;
    fixpipeParams.srcStride = (nz_M+15)/16*16;
    fixpipeParams.dstStride = N;
    fixpipeParams.quantPre = q;
    fixpipeParams.deqScalar = deqScalar;
    fixpipeParams.dualDstCtl = dualMode;
    fixpipeParams.subBlockId = subBlkId;
    fixpipeParams.reluEn = reluEn;
    Fixpipe<T, T2, CFG_ROW_MAJOR_UB>(dst, src, fixpipeParams);
#else
    static_assert(sizeof(T) == 0,
        "L0C2UB_NZ2ND (L0C -> UB fixpipe) is only supported on arch35 (__NPU_ARCH__ 3510 / 5102)");
#endif
}


template <typename T1, typename T2, typename T3>
__aicore__ inline void MMAD(LocalTensor<T1> dst, LocalTensor<T2> src0, LocalTensor<T3> src1, uint16_t m, uint16_t k, uint16_t n, bool cmatrixInitVal, uint8_t unitFlag = 0){
    // static_assert(std::is_same<T2, T3>::value, "MMAD requires src0/src1 to have the same datatype");
#if FC_ARCH_5102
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
#endif
#if FC_ARCH_5102 && defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1

    // ================= FC_CPUSIM_BACKFILL ===================================
    // CPU-SIMULATION ONLY.  Double-gated on FC_ARCH_5102 && ASCENDC_CPU_DEBUG,
    // so this cannot reach device codegen.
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
    ::mad((__cc__ AscendC::PrimT<T1>*)dst.GetPhyAddr(),
          (__ca__ AscendC::PrimT<T2>*)src0.GetPhyAddr(),
          (__cb__ AscendC::PrimT<T3>*)src1.GetPhyAddr(),
          (uint16_t)((m+15)/16*16), (uint16_t)k, (uint16_t)n,
          unitFlag, /*disableGemv*/false, /*cmatrixSource*/false, cmatrixInitVal);
    return;
#endif
    MmadParams param;
    param.m = (m+15)/16*16;
    param.n = n;
    param.k = k;
    param.cmatrixInitVal = cmatrixInitVal;
    param.unitFlag = unitFlag;
    Mmad(dst, src0, src1, param);
} 

template <typename T1, typename T2, typename T3>
__aicore__ inline void MMAD_MX(LocalTensor<T1> dst, LocalTensor<T2> src0, LocalTensor<T3> src1, uint16_t m, uint16_t k, uint16_t n, bool cmatrixInitVal){
#if FC_ARCH_3510
    static_assert(std::is_same<T1, float>::value, "MMAD_MX requires float L0C destination");
    static_assert(
        (
            (std::is_same<T2, mx_fp8_e4m3_t>::value || std::is_same<T2, mx_fp8_e5m2_t>::value) &&
            (std::is_same<T3, mx_fp8_e4m3_t>::value || std::is_same<T3, mx_fp8_e5m2_t>::value)
        ) ||
        (
            (std::is_same<T2, fp4x2_e2m1_t>::value || std::is_same<T2, fp4x2_e1m2_t>::value) &&
            (std::is_same<T3, fp4x2_e2m1_t>::value || std::is_same<T3, fp4x2_e1m2_t>::value)
        ),
        "MMAD_MX requires both sources to be MX FP8 or both sources to be FP4");
    MmadParams param;
    param.m = (m+15)/16*16;
    param.n = n;
    param.k = k;
    param.cmatrixInitVal = cmatrixInitVal;
    Mmad(dst, src0, src1, param);
#else
    static_assert(sizeof(T1) == 0,
        "MMAD_MX is only supported on a5/Atlas 350 (__NPU_ARCH__ == 3510). MC62 (5102) has no "
        "mad_mx: dav_m510's MmadCal has no MX branch and MmadMx is gated '__NPU_ARCH__ == 3510' "
        "in kernel_operator_mm_intf_impl.h");
#endif
}

template <typename T1, typename T2, typename T3, typename TB>
__aicore__ inline void MMAD_MX_BIAS(LocalTensor<T1> dst, LocalTensor<T2> src0, LocalTensor<T3> src1,
                                    LocalTensor<TB> bias, uint16_t m, uint16_t k, uint16_t n){
#if FC_ARCH_3510
    // MX (scale) matmul with a C2 bias table: C = bias + scale_a*A @ (scale_b*B) on the
    // is_init K-tile. The per-block MX scales are intrinsic to the MX operand types (set up
    // by the L0AMX/L0BMX buffers), while the bias rides the 4-arg Mmad's C2 (bias-table)
    // operand -- so this is MMAD_MX's type contract plus MMAD_BIAS's cmatrixInitVal=false.
    // a5/Atlas 350 (C310) only. Later accumulate tiles must use plain MMAD_MX.
    static_assert(std::is_same<T1, float>::value, "MMAD_MX_BIAS requires float L0C destination");
    static_assert(
        (
            (std::is_same<T2, mx_fp8_e4m3_t>::value || std::is_same<T2, mx_fp8_e5m2_t>::value) &&
            (std::is_same<T3, mx_fp8_e4m3_t>::value || std::is_same<T3, mx_fp8_e5m2_t>::value)
        ) ||
        (
            (std::is_same<T2, fp4x2_e2m1_t>::value || std::is_same<T2, fp4x2_e1m2_t>::value) &&
            (std::is_same<T3, fp4x2_e2m1_t>::value || std::is_same<T3, fp4x2_e1m2_t>::value)
        ),
        "MMAD_MX_BIAS requires both sources to be MX FP8 or both sources to be FP4");
    MmadParams param;
    param.m = (m+15)/16*16;
    param.n = n;
    param.k = k;
    param.cmatrixInitVal = false;
    Mmad(dst, src0, src1, bias, param);
#else
    static_assert(sizeof(T1) == 0,
        "MMAD_MX_BIAS is only supported on a5/Atlas 350 (__NPU_ARCH__ == 3510); see MMAD_MX");
#endif
}

template <typename T1, typename T2, typename T3, typename TB>
__aicore__ inline void MMAD_BIAS(LocalTensor<T1> dst, LocalTensor<T2> src0, LocalTensor<T3> src1,
                                 LocalTensor<TB> bias, uint16_t m, uint16_t k, uint16_t n,
                                 uint8_t unitFlag = 0){
#if defined(__DAV_C220_CUBE__) || FC_ARCH_35X
    // C = bias + A@B on the is_init K-tile. cmatrixInitVal=false initializes C from
    // the bias table; the 4-arg Mmad auto-derives cmatrixSource=true from the bias's
    // C2 (bias-table) position. Later accumulate tiles must use plain MMAD. Supported
    // on a2 (910b / C220), a5 (Atlas 350 / C310) and MC62 (5102): bias is fp32 for
    // float/half/bf16 inputs and int32 for int8@int8 (Mmad datatype tables 8 & 9).
    // The 4-arg Mmad and its Hardware::BIAS dispatch are arch-neutral
    // (kernel_operator_mm_base_impl.h:479); dav_m510/kernel_operator_mm_impl.h:383
    // supplies the 5102 MmadCal. Before this change the wrapper compiled away on
    // 5102, so the initialising K-tile neither seeded C from the bias table nor
    // multiplied anything.
#if FC_ARCH_5102
    // Same 5102 floating-point-accumulator restriction as plain MMAD above; see
    // the long note there for why the CPU simulation lets the fp32 form through.
    static_assert(!std::is_floating_point<T1>::value && !std::is_same<T1, half>::value &&
                      !std::is_same<T1, bfloat16_t>::value,
        "MMAD_BIAS: MC62 (__NPU_ARCH__ == 5102) has no floating-point cube accumulator -- mad() "
        "on dav-510r2 only exists with an int32 L0C destination. The fp32-accumulator call does "
        "NOT fail to compile in the CPU simulation: it binds to the bias-address mad overload "
        "with every operand shifted one slot, so the mmad silently runs with n = 0. Use an "
        "int32 L0C accumulator (f16xf16->s32 with fixShiftVal) instead.");
#endif
#if FC_ARCH_5102 && defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1

    // ================= FC_CPUSIM_BACKFILL ===================================
    // CPU-SIMULATION ONLY.  Double-gated on FC_ARCH_5102 && ASCENDC_CPU_DEBUG,
    // so this cannot reach device codegen.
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
    ::mad((__cc__ AscendC::PrimT<T1>*)dst.GetPhyAddr(),
          (__ca__ AscendC::PrimT<T2>*)src0.GetPhyAddr(),
          (__cb__ AscendC::PrimT<T3>*)src1.GetPhyAddr(),
          (uint64_t)bias.GetPhyAddr(),
          (uint16_t)((m+15)/16*16), (uint16_t)k, (uint16_t)n,
          unitFlag, /*disableGemv*/false, /*cmatrixSource*/true, /*cmatrixInitVal*/false);
    return;
#endif
    MmadParams param;
    param.m = (m+15)/16*16;
    param.n = n;
    param.k = k;
    param.cmatrixInitVal = false;
    param.unitFlag = unitFlag;
    Mmad(dst, src0, src1, bias, param);
#elif FC_ARCH_C220_NOCUBE
    // No body (see L1_TO_BT): on the a2 AIV compile __DAV_C220_CUBE__ is
    // undefined, so this cube-only template must compile to an empty no-op.
#else
    static_assert(sizeof(T1) == 0,
        "MMAD_BIAS: unsupported target -- expected __DAV_C220_CUBE__ (or the a2 AIV compile), "
        "or __NPU_ARCH__ 3510 / 5102");
#endif
}


template <typename T>
__aicore__ inline void MERGESORT4(LocalTensor<T> dst, LocalTensor<T> src){
    MrgSort4Info params;
    params.elementLengths[0] = 32;
    params.elementLengths[1] = 32;
    params.elementLengths[2] = 32;
    params.elementLengths[3] = 32;
    params.ifExhaustedSuspension = false;
    params.validBit = 0b1111;
    params.repeatTimes = 1;

    MrgSortSrcList<T> srcList;
    srcList.src1 = src[0];
    srcList.src2 = src[32 * 1 * 2 * 4 / sizeof(T)];
    srcList.src3 = src[32 * 2 * 2 * 4 / sizeof(T)];
    srcList.src4 = src[32 * 3 * 2 * 4 / sizeof(T)];

    MrgSort<T>(dst, srcList, params);
} 


template <typename T>
__aicore__ inline void MERGESORT4(LocalTensor<T> dst, LocalTensor<T> src, const uint16_t length_per_seq, const uint8_t repeat){
    MrgSort4Info params;
    params.elementLengths[0] = length_per_seq;
    params.elementLengths[1] = length_per_seq;
    params.elementLengths[2] = length_per_seq;
    params.elementLengths[3] = length_per_seq;
    params.ifExhaustedSuspension = false;
    params.validBit = 0b1111;
    params.repeatTimes = repeat;

    MrgSortSrcList<T> srcList;
    srcList.src1 = src[0];
    srcList.src2 = src[length_per_seq * 1 * 2 * 4 / sizeof(T)];
    srcList.src3 = src[length_per_seq * 2 * 2 * 4 / sizeof(T)];
    srcList.src4 = src[length_per_seq * 3 * 2 * 4 / sizeof(T)];

    MrgSort<T>(dst, srcList, params);
} 

template <typename T>
__aicore__ inline void MERGESORT2SEQ(LocalTensor<T> dst, LocalTensor<T> src1, LocalTensor<T> src2, const uint16_t size1, const uint16_t size2){
    MrgSort4Info params;
    params.elementLengths[0] = size1;
    params.elementLengths[1] = size2;
    params.elementLengths[2] = 0;
    params.elementLengths[3] = 0;
    params.ifExhaustedSuspension = false;
    params.validBit = 3;
    params.repeatTimes = 1;

    MrgSortSrcList<T> srcList;
    srcList.src1 = src1;
    srcList.src2 = src2;
    srcList.src3 = src2;
    srcList.src4 = src2;

    MrgSort<T>(dst, srcList, params);
}
