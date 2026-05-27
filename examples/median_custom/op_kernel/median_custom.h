#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "median_custom_tiling_data.h"
#include "median_custom_tiling_key.h"
using namespace AscendC;

// redLen<=2048：Sort32 + 多级 MrgSort4（pad 到 128 倍数，组数恒为 4 倍数）
constexpr uint32_t P = 8192;
constexpr float NEG = -3.0e38f;
#define BIGSEL_PROBE 0   // 1=输出 count(<=0) 探针验 numpy；0=输出真实中位数

namespace NsMedianCustom {
template <typename T>
class MedianCustom {
public:
    __aicore__ inline void Run(GM_ADDR in, GM_ADDR val, GM_ADDR idxo, GM_ADDR wsp,
                               uint32_t batch, uint32_t L, uint32_t mid, uint32_t dt0, uint32_t nSeg) {
        pipe.InitBuffer(b, P * 4 * sizeof(float));
        pipe.InitBuffer(bin, 8192 * 4); pipe.InitBuffer(bo, 1024 * sizeof(float)); pipe.InitBuffer(boi, 1024 * sizeof(int32_t));
        LocalTensor<T> tin = bin.Get<T>();
        LocalTensor<float> vf = bo.Get<float>(); LocalTensor<T> vo = vf.ReinterpretCast<T>(); LocalTensor<int32_t> io = boi.Get<int32_t>();
        LocalTensor<float>    sc  = b.Get<float>();          // [0,P)   score
        LocalTensor<int32_t>  ixi = sc[P].ReinterpretCast<int32_t>();
        LocalTensor<uint32_t> ix  = sc[P].ReinterpretCast<uint32_t>();  // [P,2P) index
        LocalTensor<float>    pa  = sc[P * 2];               // [2P,4P) sorted-32 pairs
        LocalTensor<float>    pb  = sc;  // 复用 sc/ix（排序后即弃）
        GlobalTensor<T> gin, gv; GlobalTensor<int32_t> gi;
        gin.SetGlobalBuffer((__gm__ T*)in); gv.SetGlobalBuffer((__gm__ T*)val); gi.SetGlobalBuffer((__gm__ int32_t*)idxo);

        uint32_t bid = GetBlockIdx(), bn = GetBlockNum(); if (bn == 0) return;
        if (nSeg > 0) { BigSort(gin,gv,gi,sc,tin,wsp,batch,L,mid,dt0,nSeg,bid,bn); return; }  // fp 大N: 多核分段排序+选择
        uint32_t per = (batch + bn - 1) / bn, s = bid*per, e = s+per; if (e > batch) e = batch; if (s >= batch) return;
        if (dt0==4) { HeapI(gin,gv,gi,sc,tin,s,e,L,mid); return; }
        if ((dt0==0||dt0==1||dt0==3) && L > 8192) { BigSel(gin,gv,gi,sc,tin,s,e,L,mid,dt0); return; }
        if (L > 8192) { Big(gin,gv,gi,vf,vo,io,sc,tin,s,e,L,mid,dt0); return; }
        uint32_t Pad = (L<=128)?128:(L<=512)?512:(L<=2048)?2048:8192;       // 32×4^k → 组数恒 4 的幂
        uint32_t groups = Pad / 32;
        for (uint32_t r = s; r < e; ++r) {
            Duplicate<float>(sc, NEG, Pad); CreateVecIndex(ixi, (int32_t)0, Pad);
            PipeBarrier<PIPE_V>();
            DataCopyExtParams cpi{1, L*(uint32_t)sizeof(T), 0,0,0}; DataCopyPadExtParams<T> dp{false,0,0,0};
            DataCopyPad(tin, gin[(uint64_t)r*L], cpi, dp);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (dt0==1) Adds<float>(sc, tin.template ReinterpretCast<float>(), 0.0f, L); else Cast<float, T>(sc, tin, RoundMode::CAST_NONE, L);
            Muls<float>(sc, sc, -1.0f, L);  // 取负→降序排=原升序，等值小idx先=torch稳定
            SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0); PipeBarrier<PIPE_V>();
            for (uint32_t g=0; g<groups; g+=255){ uint32_t rp=groups-g; if(rp>255)rp=255; Sort32<float>(pa[g*64], sc[g*32], ix[g*32], rp);} // 每255组
            PipeBarrier<PIPE_V>();
            LocalTensor<float> src = pa, dst = pb;
            uint32_t segs = groups, seg = 32;
            while (segs > 1) {                               // 4 路逐级合并，段长恒等
                uint32_t ns = segs / 4;
                for (uint32_t i = 0; i < ns; ++i) {
                    MrgSortSrcList<float> sl; uint32_t o=i*4*seg*2;
                    sl.src1=src[o]; sl.src2=src[o+seg*2]; sl.src3=src[o+seg*2*2]; sl.src4=src[o+seg*2*3];
                    MrgSort4Info p; for(int k=0;k<4;k++)p.elementLengths[k]=seg; p.ifExhaustedSuspension=false; p.validBit=15; p.repeatTimes=1;
                    MrgSort<float>(dst[i*4*seg*2], sl, p);
                }
                seg*=4; segs=ns; LocalTensor<float> t=src; src=dst; dst=t; PipeBarrier<PIPE_V>();
            }
            LocalTensor<float> sorted = src;
            uint32_t pos = mid;                              // sc 已取负→降序即原升序，第 mid 个=下中位（稳定）
            SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0);
            vf.SetValue(r-s, -sorted[pos*2].GetValue(0));
            io.SetValue(r-s, (int32_t)sorted[pos*2+1].ReinterpretCast<uint32_t>().GetValue(0));
        }
        uint32_t cnt = e - s; if (cnt == 0) return;
        SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
        if (dt0!=1) { Cast<T,float>(vo, vf, RoundMode::CAST_RINT, cnt); PipeBarrier<PIPE_V>(); }  // fp16/bf16/int 出
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyExtParams cp1{1, cnt*(uint32_t)sizeof(T), 0,0,0}; DataCopyPad(gv[s], vo, cp1);
        DataCopyExtParams cp2{1, cnt*4u, 0,0,0}; DataCopyPad(gi[s], io, cp2);
    }
    // 向量化计数 count(<=m)：data 尾已 pad +INF，cl 向上对齐 64 → 尾部不计数
    // 各块部分和写 red 不同对齐槽，全块算完只做 1 次 V_S 同步（减少标量串行点）
    __aicore__ inline float CountLE(LocalTensor<float>&data,uint32_t L,LocalTensor<float>&ind,
        LocalTensor<float>&rdw,LocalTensor<float>&red,LocalTensor<uint8_t>&mk,float m){
        const uint32_t C=8192; uint32_t nc=0;
        for(uint32_t off=0;off<L;off+=C){ uint32_t clen=L-off; if(clen>C)clen=C; uint32_t cl=(clen+63)/64*64;
            CompareScalar(mk,data[off],m,CMPMODE::LE,cl);
            Duplicate<float>(ind,1.0f,cl); Select(ind,mk,ind,0.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,cl);
            ReduceSum<float>(red[nc*8],ind,rdw,cl); ++nc;
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
        float le=0; for(uint32_t i=0;i<nc;++i) le+=red[i*8].GetValue(0);
        PipeBarrier<PIPE_V>();
        return le;
    }
    // 单核 BigSel：整行载入 UB 常驻(L<=FIT) + 向量化二分计数。fp 大N 主路。L>FIT 退回 Big。
    __aicore__ inline void BigSel(GlobalTensor<T>&gin,GlobalTensor<T>&gv,GlobalTensor<int32_t>&gi,
        LocalTensor<float>&sc,LocalTensor<T>&tin,uint32_t s,uint32_t e,uint32_t L,uint32_t mid,uint32_t dt0){
        const uint32_t FIT=24576, C=8192;
        if(L>FIT){ LocalTensor<float> vf=bo.Get<float>(); LocalTensor<T> vo=vf.ReinterpretCast<T>(); LocalTensor<int32_t> io=boi.Get<int32_t>();
                   Big(gin,gv,gi,vf,vo,io,sc,tin,s,e,L,mid,dt0); return; }
        uint32_t Lp=((L+63)/64)*64;
        LocalTensor<float> data=sc;                                   // [0,Lp) 常驻
        LocalTensor<float> rdw=sc[FIT];                               // [FIT,FIT+C) reduce work
        LocalTensor<float> ind=tin.template ReinterpretCast<float>(); // bin，C floats（载入完即弃）
        LocalTensor<float> bof=bo.Get<float>(); LocalTensor<float> red=bof;   // reduce 输出 bo[0..48)
        LocalTensor<float> vf=bof[512]; LocalTensor<T> vo=vf.ReinterpretCast<T>();  // 攒每行值（避免多核 scalar 直写 GM 丢写）
        LocalTensor<int32_t> boif=boi.Get<int32_t>(); LocalTensor<uint8_t> mk=boif.ReinterpretCast<uint8_t>();
        LocalTensor<int32_t> io=boif[512];                            // 攒每行 index
        for(uint32_t r=s;r<e;++r){
            for(uint32_t off=0;off<L;off+=C){ uint32_t clen=L-off; if(clen>C)clen=C;   // 整行载入 -> data(float)
                DataCopyExtParams cp{1,clen*(uint32_t)sizeof(T),0,0,0}; DataCopyPadExtParams<T> dp{false,0,0,0};
                DataCopyPad(tin,gin[(uint64_t)r*L+off],cp,dp);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if(dt0==1)Adds<float>(data[off],tin.template ReinterpretCast<float>(),0.0f,clen);
                else Cast<float,T>(data[off],tin,RoundMode::CAST_NONE,clen);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);  // 防 WAR：下个 DataCopy 等本次读完 tin
            }
            if(Lp>L){ Duplicate<float>(data[L],3.0e38f,Lp-L); PipeBarrier<PIPE_V>(); }  // 尾 +INF：不计数
#if BIGSEL_PROBE
            { float le0=CountLE(data,L,ind,rdw,red,mk,0.0f); vf.SetValue(r-s,le0); io.SetValue(r-s,0); }  // 探针 count(<=0)
            continue;
#endif
            float lo=3.0e38f,hi=-3.0e38f; uint32_t nr=0;                                // 分块求紧范围：min/max 写不同槽，1 次同步
            for(uint32_t off=0;off<L;off+=C){ uint32_t clen=L-off; if(clen>C)clen=C;
                ReduceMin<float>(red[nr*16],data[off],rdw,clen);
                ReduceMax<float>(red[nr*16+8],data[off],rdw,clen); ++nr;
            }
            SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for(uint32_t i=0;i<nr;++i){ float mn=red[i*16].GetValue(0),mx=red[i*16+8].GetValue(0); if(mn<lo)lo=mn; if(mx>hi)hi=mx; }
            PipeBarrier<PIPE_V>();
            float mid1=(int)mid+1;
            for(int it=0;it<22;++it){ float m=(lo+hi)*0.5f; float le=CountLE(data,L,ind,rdw,red,mk,m); if(le>=mid1)hi=m;else lo=m; }
            float v; { float best=3.0e38f; uint32_t nc=0;                                 // 精确化：v = min{data>lo} = 第(mid+1)小（落在数据上）
                for(uint32_t off=0;off<L;off+=C){ uint32_t clen=L-off; if(clen>C)clen=C; uint32_t cl=(clen+63)/64*64;
                    CompareScalar(mk,data[off],lo,CMPMODE::GT,cl);
                    Select(ind,mk,data[off],3.0e38f,SELMODE::VSEL_TENSOR_SCALAR_MODE,cl);
                    ReduceMin<float>(red[nc*8],ind,rdw,cl); ++nc;
                }
                SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
                for(uint32_t i=0;i<nc;++i){ float b2=red[i*8].GetValue(0); if(b2<best)best=b2; }
                PipeBarrier<PIPE_V>(); v=best; }
            int32_t idx=0; { float best=3.0e38f; uint32_t nc=0;                          // 向量化 index-find：最小 j 使 data[j]==v
                for(uint32_t off=0;off<L;off+=C){ uint32_t clen=L-off; if(clen>C)clen=C; uint32_t cl=(clen+63)/64*64;
                    CompareScalar(mk,data[off],v,CMPMODE::EQ,cl);
                    CreateVecIndex(ind.ReinterpretCast<int32_t>(),(int32_t)off,cl);
                    Cast<float,int32_t>(ind,ind.ReinterpretCast<int32_t>(),RoundMode::CAST_RINT,cl);
                    Select(ind,mk,ind,3.0e38f,SELMODE::VSEL_TENSOR_SCALAR_MODE,cl);
                    ReduceMin<float>(red[nc*8],ind,rdw,cl); ++nc;
                }
                SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
                for(uint32_t i=0;i<nc;++i){ float b2=red[i*8].GetValue(0); if(b2<best)best=b2; }
                PipeBarrier<PIPE_V>();
                idx=(int32_t)best; }
            vf.SetValue(r-s,v); io.SetValue(r-s,idx);                                   // 攒 UB（fp32 直存 float；其余末尾统一 Cast）
        }
        uint32_t cnt=e-s; if(cnt==0) return;                                            // 整段 DataCopyPad 出（多核安全）
        if(dt0!=1){ SetFlag<HardEvent::S_V>(EVENT_ID1);WaitFlag<HardEvent::S_V>(EVENT_ID1); Cast<T,float>(vo,vf,RoundMode::CAST_RINT,cnt); PipeBarrier<PIPE_V>(); }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyExtParams c1{1,cnt*(uint32_t)sizeof(T),0,0,0}; DataCopyPad(gv[s],vo,c1);
        DataCopyExtParams c2{1,cnt*4u,0,0,0}; DataCopyPad(gi[s],io,c2);
    }
    // fp 大N：各核排自己段(降序 pair 写 GM) + 1 barrier + 每行 lead 核值二分选第 mid
    __aicore__ inline void BigSort(GlobalTensor<T>&gin,GlobalTensor<T>&gv,GlobalTensor<int32_t>&gi,
        LocalTensor<float>&sc,LocalTensor<T>&tin,GM_ADDR wsp,
        uint32_t batch,uint32_t L,uint32_t mid,uint32_t dt0,uint32_t nSeg,uint32_t bid,uint32_t bn){
        LocalTensor<int32_t> ixi=sc[P].ReinterpretCast<int32_t>();
        LocalTensor<uint32_t> ix=sc[P].ReinterpretCast<uint32_t>();
        LocalTensor<float> pa=sc[P*2]; LocalTensor<float> pb=sc;
        SetSysWorkspace(wsp); GM_ADDR uws=GetUserWorkspace(wsp);
        uint32_t row=bid/nSeg, seg=bid%nSeg;
        uint32_t segLen=(L+nSeg-1)/nSeg, segStart=seg*segLen;
        uint32_t myLen=0; if(row<batch && segStart<L){ myLen=segLen; if(segStart+myLen>L)myLen=L-segStart; }
        uint32_t Pad=(segLen<=128)?128:(segLen<=512)?512:(segLen<=2048)?2048:8192;
        uint32_t groups=Pad/32;
        GlobalTensor<float> gVal; gVal.SetGlobalBuffer((__gm__ float*)uws);          // 有序 value（每 run stride=segLen）
        uint64_t syncOff=(uint64_t)batch*nSeg*segLen;
        GlobalTensor<int32_t> gmSync; gmSync.SetGlobalBuffer((__gm__ int32_t*)uws + syncOff, 512);
        LocalTensor<int32_t> ubSync=sc[30000].ReinterpretCast<int32_t>();
        Duplicate<int32_t>(ubSync,0,8); SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        {DataCopyExtParams cz{1,32u,0,0,0}; DataCopyPad(gmSync[bid*8],ubSync,cz);} SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        uint64_t runOff=(uint64_t)(row*nSeg+seg)*segLen;
        if(myLen>0){
            Duplicate<float>(sc,NEG,Pad); CreateVecIndex(ixi,(int32_t)segStart,Pad); PipeBarrier<PIPE_V>();
            DataCopyExtParams cpi{1,myLen*(uint32_t)sizeof(T),0,0,0}; DataCopyPadExtParams<T> dp{false,0,0,0};
            DataCopyPad(tin,gin[(uint64_t)row*L+segStart],cpi,dp);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if(dt0==1)Adds<float>(sc,tin.template ReinterpretCast<float>(),0.0f,myLen);else Cast<float,T>(sc,tin,RoundMode::CAST_NONE,myLen);
            SetFlag<HardEvent::S_V>(EVENT_ID0);WaitFlag<HardEvent::S_V>(EVENT_ID0); PipeBarrier<PIPE_V>();
            for(uint32_t g=0;g<groups;g+=255){uint32_t rp=groups-g;if(rp>255)rp=255;Sort32<float>(pa[g*64],sc[g*32],ix[g*32],rp);}
            PipeBarrier<PIPE_V>();
            LocalTensor<float> src=pa,dst=pb; uint32_t segs=groups,sz=32;
            while(segs>1){uint32_t ns=segs/4; for(uint32_t i=0;i<ns;++i){MrgSortSrcList<float> sl;uint32_t o=i*4*sz*2;sl.src1=src[o];sl.src2=src[o+sz*2];sl.src3=src[o+sz*2*2];sl.src4=src[o+sz*2*3];MrgSort4Info pp;for(int k=0;k<4;k++)pp.elementLengths[k]=sz;pp.ifExhaustedSuspension=false;pp.validBit=15;pp.repeatTimes=1;MrgSort<float>(dst[i*4*sz*2],sl,pp);} sz*=4;segs=ns;LocalTensor<float> t=src;src=dst;dst=t;PipeBarrier<PIPE_V>();}
            LocalTensor<float> sorted=src;
            LocalTensor<float> vb=tin.template ReinterpretCast<float>();        // valbuf 复用 bin
            SetFlag<HardEvent::V_S>(EVENT_ID1);WaitFlag<HardEvent::V_S>(EVENT_ID1);
            for(uint32_t k=0;k<myLen;++k) vb.SetValue(k, sorted.GetValue(2*k));  // 抽 value（标量,但跨核并行）
            SetFlag<HardEvent::S_MTE3>(EVENT_ID1);WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
            {DataCopyExtParams cpo{1,myLen*4u,0u,0u,0u}; DataCopyPad(gVal[runOff],vb,cpo);}
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
        SyncAll<true>(gmSync,ubSync,bn);
        if(seg==0 && row<batch){
            LocalTensor<float> rv=sc; uint32_t off=0;
            for(uint32_t s2=0;s2<nSeg;++s2){ uint32_t ss=s2*segLen,ml=0; if(ss<L){ml=segLen; if(ss+ml>L)ml=L-ss;}
                if(ml>0){ uint64_t ro=(uint64_t)(row*nSeg+s2)*segLen;
                    DataCopyExtParams cl{1,ml*4u,0u,0u,0u}; DataCopyPadExtParams<float> dl{false,0,0,0};
                    DataCopyPad(rv[off],gVal[ro],cl,dl); off+=ml; }                  // 连续载 value（无标量抽取）
            }
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            float lo=-7.0e4f,hi=7.0e4f,mid1=(int)mid+1;
            for(int it=0;it<40;++it){ float m=(lo+hi)*0.5f; int32_t cnt=0; uint32_t o2=0;
                for(uint32_t s2=0;s2<nSeg;++s2){ uint32_t ss=s2*segLen,ml=0; if(ss<L){ml=segLen; if(ss+ml>L)ml=L-ss;}
                    if(ml>0){ int a=0,b=(int)ml; while(a<b){int c=(a+b)>>1; if(rv.GetValue(o2+c)<=m)b=c;else a=c+1;} cnt+=(int)ml-a; o2+=ml; }
                }
                if((float)cnt>=mid1)hi=m;else lo=m;
            }
            float v=hi; int32_t idx=0;                                                    // 出值走向量 Cast+DataCopyPad（避免标量 (T) 转换，bf16 编译器不支持）
            LocalTensor<float> ov=sc[31000]; LocalTensor<T> ovt=ov.ReinterpretCast<T>(); ov.SetValue(0,v);
            SetFlag<HardEvent::S_V>(EVENT_ID1);WaitFlag<HardEvent::S_V>(EVENT_ID1);
            if(dt0!=1){ Cast<T,float>(ovt,ov,RoundMode::CAST_RINT,1); PipeBarrier<PIPE_V>(); }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            {DataCopyExtParams co{1,(uint32_t)sizeof(T),0u,0u,0u}; DataCopyPad(gv[row],ovt,co);}
            LocalTensor<int32_t> oi=sc[31008].ReinterpretCast<int32_t>(); oi.SetValue(0,idx);
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            {DataCopyExtParams ci{1,4u,0u,0u,0u}; DataCopyPad(gi[row],oi,ci);}
        }
    }
    __aicore__ inline void Big(GlobalTensor<T>&gin,GlobalTensor<T>&gv,GlobalTensor<int32_t>&gi,
        LocalTensor<float>&vf,LocalTensor<T>&vo,LocalTensor<int32_t>&io,LocalTensor<float>&sc,LocalTensor<T>&tin,
        uint32_t s,uint32_t e,uint32_t L,uint32_t mid,uint32_t dt0){
        LocalTensor<float> red=sc[P*2]; LocalTensor<uint8_t> mk=sc[P*2+512].ReinterpretCast<uint8_t>();
        uint32_t nb=(L+P-1)/P;
        for(uint32_t r=s;r<e;++r){ float lo=3e38f,hi=-3e38f;
            for(uint32_t bk=0;bk<nb;++bk){ uint32_t off=bk*P,len=L-off; if(len>P)len=P;
                DataCopyExtParams cp{1,len*(uint32_t)sizeof(T),0,0,0}; DataCopyPadExtParams<T> dp{false,0,0,0};
                DataCopyPad(tin,gin[(uint64_t)r*L+off],cp,dp); SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if(dt0==1)Adds<float>(sc,tin.template ReinterpretCast<float>(),0.0f,len);else Cast<float,T>(sc,tin,RoundMode::CAST_NONE,len);
                ReduceMin<float>(red,sc,red[256],len);ReduceMax<float>(red[128],sc,red[256],len);
                SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
                float mn=red.GetValue(0),mx=red[128].GetValue(0); if(mn<lo)lo=mn; if(mx>hi)hi=mx; }
            float mid1=(int)mid+1; for(int it=0;it<40;++it){ float m=(lo+hi)*0.5f; float le=0;
                for(uint32_t bk=0;bk<nb;++bk){ uint32_t off=bk*P,len=L-off; if(len>P)len=P;
                    DataCopyExtParams cp{1,len*(uint32_t)sizeof(T),0,0,0}; DataCopyPadExtParams<T> dp{false,0,0,0};
                    DataCopyPad(tin,gin[(uint64_t)r*L+off],cp,dp); SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    if(dt0==1)Adds<float>(sc,tin.template ReinterpretCast<float>(),0.0f,len);else Cast<float,T>(sc,tin,RoundMode::CAST_NONE,len);
                    CompareScalar(mk,sc,m,CMPMODE::LE,(len+63)/64*64);
                    Duplicate<float>(sc,1.0f,len); Select(sc,mk,sc,0.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,len); ReduceSum<float>(red,sc,red[256],len);
                    SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0); le+=red.GetValue(0);}
                if(le>=mid1)hi=m;else lo=m;}
            float v=hi; int32_t idx=0;
            for(uint32_t bk=0;bk<nb;++bk){uint32_t off=bk*P,len=L-off;if(len>P)len=P; DataCopyExtParams cp{1,len*(uint32_t)sizeof(T),0,0,0};DataCopyPadExtParams<T> dp{false,0,0,0};DataCopyPad(tin,gin[(uint64_t)r*L+off],cp,dp);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);if(dt0==1)Adds<float>(sc,tin.template ReinterpretCast<float>(),0.0f,len);else Cast<float,T>(sc,tin,RoundMode::CAST_NONE,len);SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);for(uint32_t j=0;j<len;++j){if(sc.GetValue(j)==v){idx=off+j;bk=nb;break;}}}
            vf.SetValue(r-s,v); io.SetValue(r-s,idx);}
        uint32_t cnt=e-s; if(dt0!=1){SetFlag<HardEvent::S_V>(EVENT_ID1);WaitFlag<HardEvent::S_V>(EVENT_ID1);Cast<T,float>(vo,vf,RoundMode::CAST_RINT,cnt);PipeBarrier<PIPE_V>();}
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyExtParams c1{1,cnt*(uint32_t)sizeof(T),0,0,0};DataCopyPad(gv[s],vo,c1);DataCopyExtParams c2{1,cnt*4u,0,0,0};DataCopyPad(gi[s],io,c2);
    }
    __aicore__ inline void HeapI(GlobalTensor<T>&gin,GlobalTensor<T>&gv,GlobalTensor<int32_t>&gi,
        LocalTensor<float>&sc,LocalTensor<T>&tin,uint32_t s,uint32_t e,uint32_t L,uint32_t mid){
        if constexpr(sizeof(T)!=8) return; else {
        LocalTensor<int32_t> ix=sc.ReinterpretCast<int32_t>(); int n=(int)L;
        LocalTensor<T> vo=bo.Get<float>().ReinterpretCast<T>(); LocalTensor<int32_t> io=boi.Get<int32_t>();
        for(uint32_t r=s;r<e;++r){ DataCopyExtParams cp{1,L*(uint32_t)sizeof(T),0,0,0};DataCopyPadExtParams<T> dp{false,0,0,0};
            DataCopyPad(tin,gin[(uint64_t)r*L],cp,dp); SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            for(int j=0;j<n;++j)ix.SetValue(j,j);
            for(int i=n/2-1;i>=0;--i)sift(tin,ix,n,i);
            for(int j=n-1;j>0;--j){T t=tin.GetValue(0);tin.SetValue(0,tin.GetValue(j));tin.SetValue(j,t);int a=ix.GetValue(0);ix.SetValue(0,ix.GetValue(j));ix.SetValue(j,a);sift(tin,ix,j,0);}
            T v=tin.GetValue(mid);int32_t id=0;for(int j=0;j<n;++j)if(tin.GetValue(j)==v){id=ix.GetValue(j);break;}
            vo.SetValue(r-s,v);io.SetValue(r-s,id);}
            uint32_t cnt=e-s;SetFlag<HardEvent::S_MTE3>(EVENT_ID0);WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            DataCopyExtParams c1{1,cnt*8u,0,0,0};DataCopyPad(gv[s],vo,c1);DataCopyExtParams c2{1,cnt*4u,0,0,0};DataCopyPad(gi[s],io,c2);} }
    __aicore__ inline void sift(LocalTensor<T>&h,LocalTensor<int32_t>&x,int n,int i){
        if constexpr(sizeof(T)==8){while(1){int lg=i,l=2*i+1,rr=2*i+2;if(l<n&&h.GetValue(l)>h.GetValue(lg))lg=l;if(rr<n&&h.GetValue(rr)>h.GetValue(lg))lg=rr;if(lg==i)break;T t=h.GetValue(i);h.SetValue(i,h.GetValue(lg));h.SetValue(lg,t);int a=x.GetValue(i);x.SetValue(i,x.GetValue(lg));x.SetValue(lg,a);i=lg;}}}
    __aicore__ inline void BigMC(GlobalTensor<T>&gin,GlobalTensor<T>&gv,GlobalTensor<int32_t>&gi,
        LocalTensor<float>&sc,LocalTensor<T>&tin,GM_ADDR wsp,uint32_t L,uint32_t mid,uint32_t dt0,uint32_t bid,uint32_t bn){
        LocalTensor<float> red=sc[P*2]; LocalTensor<uint8_t> mk=sc[P*2+512].ReinterpretCast<uint8_t>();
        SetSysWorkspace(wsp); GM_ADDR uws = GetUserWorkspace(wsp);                            // 跳过 16MB 系统保留区
        GlobalTensor<int32_t> gmCnt; gmCnt.SetGlobalBuffer((__gm__ int32_t*)uws, 128);        // bn*8 计数槽
        GlobalTensor<int32_t> gmSync; gmSync.SetGlobalBuffer((__gm__ int32_t*)uws + 128, 128); // 软同步标志
        LocalTensor<int32_t> cu = sc[24000].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> cr = sc[24064].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> ubSync = sc[24200].ReinterpretCast<int32_t>();
        uint32_t seg=(L+bn-1)/bn, cs=bid*seg, ce=cs+seg; if(ce>L)ce=L; uint32_t sl=(cs<L)?(ce-cs):0;
        Duplicate<int32_t>(ubSync,0,8); SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        {DataCopyExtParams cpz{1,32u,0,0,0}; DataCopyPad(gmSync[bid*8],ubSync,cpz);} SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        uint32_t nb=(sl+P-1)/P; float lo=-6e4f,hi=6e4f; float mid1=(int)mid+1;
        for(int it=0;it<45;++it){float m=(lo+hi)*0.5f;float le=0;
            for(uint32_t bk=0;bk<nb;++bk){uint32_t off=cs+bk*P,len=ce-off;if(len>P)len=P;DataCopyExtParams cp{1,len*(uint32_t)sizeof(T),0,0,0};DataCopyPadExtParams<T> dp{false,0,0,0};DataCopyPad(tin,gin[off],cp,dp);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);if(dt0==1)Adds<float>(sc,tin.template ReinterpretCast<float>(),0.0f,len);else Cast<float,T>(sc,tin,RoundMode::CAST_NONE,len);CompareScalar(mk,sc,m,CMPMODE::LE,(len+63)/64*64);Duplicate<float>(sc,1.0f,len);Select(sc,mk,sc,0.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,len);ReduceSum<float>(red,sc,red[256],len);SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);le+=red.GetValue(0);}
            cu.SetValue(0,(int32_t)le); SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            {DataCopyExtParams cpw{1,32u,0,0,0}; DataCopyPad(gmCnt[bid*8],cu,cpw);} SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            SyncAll<true>(gmSync,ubSync,bn);
            {DataCopyExtParams cpr{1,(uint32_t)(bn*8*4),0,0,0}; DataCopyPadExtParams<int32_t> dpr{false,0,0,0}; DataCopyPad(cr,gmCnt,cpr,dpr);} SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            int32_t tot=0; for(uint32_t c=0;c<bn;++c)tot+=cr.GetValue(c*8); SyncAll<true>(gmSync,ubSync,bn);
            if((float)tot>=mid1)hi=m;else lo=m;}
        if(bid==0){ if(dt0==1)gv.SetValue(0,(T)hi); else{LocalTensor<float> ov=red[1024];LocalTensor<T> ovt=ov.ReinterpretCast<T>();ov.SetValue(0,hi);SetFlag<HardEvent::S_V>(EVENT_ID1);WaitFlag<HardEvent::S_V>(EVENT_ID1);Cast<T,float>(ovt,ov,RoundMode::CAST_RINT,1);SetFlag<HardEvent::V_S>(EVENT_ID1);WaitFlag<HardEvent::V_S>(EVENT_ID1);gv.SetValue(0,ovt.GetValue(0));} gi.SetValue(0,0);}
    }
private: TPipe pipe; TBuf<TPosition::VECCALC> b, bin, bo, boi;
};

} // namespace NsMedianCustom
