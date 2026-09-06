/*
 * Parameterized NPU driver for PoissonNllLoss (aclnn). Reads a manifest of cases
 * (cases.txt) + per-case raw fp32 binary inputs (<name>__in_x.bin/<name>__in_target.bin),
 * runs aclnnPoissonNllLoss on device, writes raw fp32 output (<name>__npu_y.bin).
 * fp16 cases: host-side rounds inputs to half then back to fp32 (so device sees fp16 tensors);
 * output read back as fp16 and upcast to fp32.
 */
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <cstdint>
#include <cstring>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_poisson_nll_loss.h"

#define CK(cond, msg) do { if (!(cond)) { printf("FAIL %s (ret=%d)\n", msg, (int)ret); return -1; } } while (0)

static int64_t ShapeSize(const std::vector<int64_t>& s){int64_t n=1;for(auto v:s)n*=v;return n;}

// half<->float helpers (IEEE754 binary16, round-to-nearest-even via float ops)
static uint16_t f2h(float f){
    uint32_t x; memcpy(&x,&f,4);
    uint32_t sign=(x>>16)&0x8000; int32_t exp=((x>>23)&0xff)-127+15; uint32_t man=x&0x7fffff;
    if(((x>>23)&0xff)==0xff){ return sign | 0x7c00 | (man?0x200:0); } // inf/nan
    if(exp>=0x1f) return sign|0x7c00; // overflow->inf
    if(exp<=0){ if(exp<-10) return sign; man|=0x800000; int shift=14-exp; uint32_t h=man>>shift;
        if((man>>(shift-1))&1) h++; return sign|h; }
    uint16_t h = sign | (exp<<10) | (man>>13);
    if((man>>12)&1) h++; return h;
}
static float h2f(uint16_t h){
    uint32_t sign=(h&0x8000)<<16; uint32_t exp=(h>>10)&0x1f; uint32_t man=h&0x3ff; uint32_t f;
    if(exp==0){ if(man==0){f=sign;} else { exp=127-15+1; while(!(man&0x400)){man<<=1;exp--;} man&=0x3ff; f=sign|(exp<<23)|(man<<13);} }
    else if(exp==0x1f){ f=sign|0x7f800000|(man<<13);}
    else { f=sign|((exp-15+127)<<23)|(man<<13);}
    float r; memcpy(&r,&f,4); return r;
}

static std::vector<float> readbin(const std::string& p, int64_t n){
    std::ifstream f(p, std::ios::binary); std::vector<float> v(n);
    f.read((char*)v.data(), n*4); return v;
}

int Init(int32_t dev, aclrtStream* st){
    auto ret=aclInit(nullptr); CK(ret==ACL_SUCCESS,"aclInit");
    ret=aclrtSetDevice(dev); CK(ret==ACL_SUCCESS,"setDevice");
    ret=aclrtCreateStream(st); CK(ret==ACL_SUCCESS,"createStream");
    return 0;
}

// create tensor from fp32 host data, using dtype fp32 or fp16
int MkTensor(const std::vector<float>& hostF32, const std::vector<int64_t>& shape,
             void** devAddr, bool isHalf, aclTensor** t){
    int64_t n=ShapeSize(shape);
    aclError ret;
    if(isHalf){
        std::vector<uint16_t> h(n); for(int64_t i=0;i<n;i++) h[i]=f2h(hostF32[i]);
        size_t sz=n*2; ret=aclrtMalloc(devAddr,sz,ACL_MEM_MALLOC_HUGE_FIRST); CK(ret==ACL_SUCCESS,"malloc");
        ret=aclrtMemcpy(*devAddr,sz,h.data(),sz,ACL_MEMCPY_HOST_TO_DEVICE); CK(ret==ACL_SUCCESS,"memcpy");
    } else {
        size_t sz=n*4; ret=aclrtMalloc(devAddr,sz,ACL_MEM_MALLOC_HUGE_FIRST); CK(ret==ACL_SUCCESS,"malloc");
        ret=aclrtMemcpy(*devAddr,sz,hostF32.data(),sz,ACL_MEMCPY_HOST_TO_DEVICE); CK(ret==ACL_SUCCESS,"memcpy");
    }
    std::vector<int64_t> strides(shape.size(),1);
    for(int64_t i=(int64_t)shape.size()-2;i>=0;i--) strides[i]=shape[i+1]*strides[i+1];
    aclDataType dt = isHalf?ACL_FLOAT16:ACL_FLOAT;
    *t=aclCreateTensor(shape.data(),shape.size(),dt,strides.data(),0,ACL_FORMAT_ND,
                       shape.data(),shape.size(),*devAddr);
    return 0;
}

int main(int argc, char** argv){
    std::string dir = argc>1 ? argv[1] : ".";
    int32_t deviceId=0; aclrtStream stream;
    auto ret=Init(deviceId,&stream); if(ret) return ret;

    std::ifstream mf(dir+"/cases.txt"); std::string line; int nok=0,ntot=0;
    while(std::getline(mf,line)){
        if(line.empty()||line[0]=='#') continue;
        // name dtype log_input full eps reduction ndim d0 d1 ...
        std::istringstream ss(line);
        std::string name,dtype,red; int logi,full,ndim; double eps;
        ss>>name>>dtype>>logi>>full>>eps>>red>>ndim;
        std::vector<int64_t> shape(ndim); for(int i=0;i<ndim;i++) ss>>shape[i];
        int64_t n=ShapeSize(shape); bool isHalf=(dtype=="float16");
        ntot++;

        auto xh=readbin(dir+"/"+name+"__in_x.bin",n);
        auto th=readbin(dir+"/"+name+"__in_target.bin",n);

        aclTensor *xt=nullptr,*tt=nullptr,*ot=nullptr;
        void *xd=nullptr,*td=nullptr,*od=nullptr;
        if(MkTensor(xh,shape,&xd,isHalf,&xt)) { printf("[npu] %s MkTensor x fail\n",name.c_str()); continue; }
        if(MkTensor(th,shape,&td,isHalf,&tt)) { printf("[npu] %s MkTensor t fail\n",name.c_str()); continue; }

        std::vector<int64_t> oshape;
        if(red=="none") oshape=shape; else oshape={1};
        int64_t on=ShapeSize(oshape);
        std::vector<float> oz(on,0.0f);
        if(MkTensor(oz,oshape,&od,isHalf,&ot)) { printf("[npu] %s MkTensor o fail\n",name.c_str()); continue; }

        std::vector<char> redbuf(red.begin(),red.end()); redbuf.push_back('\0');
        uint64_t wss=0; aclOpExecutor* exec=nullptr;
        ret=aclnnPoissonNllLossGetWorkspaceSize(xt,tt,(bool)logi,(bool)full,eps,redbuf.data(),ot,&wss,&exec);
        if(ret!=ACL_SUCCESS){ printf("[npu] %s GetWorkspaceSize FAIL ret=%d\n",name.c_str(),(int)ret); continue; }
        void* wsa=nullptr;
        if(wss>0){ ret=aclrtMalloc(&wsa,wss,ACL_MEM_MALLOC_HUGE_FIRST); if(ret!=ACL_SUCCESS){printf("[npu] %s ws malloc fail\n",name.c_str());continue;} }
        ret=aclnnPoissonNllLoss(wsa,wss,exec,stream);
        if(ret!=ACL_SUCCESS){ printf("[npu] %s exec FAIL ret=%d\n",name.c_str(),(int)ret); continue; }
        ret=aclrtSynchronizeStream(stream);
        if(ret!=ACL_SUCCESS){ printf("[npu] %s sync FAIL ret=%d\n",name.c_str(),(int)ret); continue; }

        std::vector<float> outF32(on);
        if(isHalf){
            std::vector<uint16_t> oh(on);
            ret=aclrtMemcpy(oh.data(),on*2,od,on*2,ACL_MEMCPY_DEVICE_TO_HOST);
            for(int64_t i=0;i<on;i++) outF32[i]=h2f(oh[i]);
        } else {
            ret=aclrtMemcpy(outF32.data(),on*4,od,on*4,ACL_MEMCPY_DEVICE_TO_HOST);
        }
        std::ofstream of(dir+"/"+name+"__npu_y.bin",std::ios::binary);
        of.write((char*)outF32.data(),on*4); of.close();
        printf("[npu] %s: y[0]=%f (n=%ld red=%s dt=%s)\n",name.c_str(),outF32[0],on,red.c_str(),dtype.c_str());
        nok++;

        aclDestroyTensor(xt);aclDestroyTensor(tt);aclDestroyTensor(ot);
        aclrtFree(xd);aclrtFree(td);aclrtFree(od); if(wss>0)aclrtFree(wsa);
    }
    printf("[npu] done %d/%d cases produced output\n",nok,ntot);
    aclrtDestroyStream(stream); aclrtResetDevice(deviceId); aclFinalize();
    return 0;
}
