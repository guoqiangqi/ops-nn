// Select the existing B1/B4/full-RS layout at build time.
#ifndef MC2_CHUNK_ROWS
#error "Define MC2_CHUNK_ROWS as 1 (B1), 4 (B4), or 0 (full RS)"
#endif
#if MC2_CHUNK_ROWS != 0 && MC2_CHUNK_ROWS != 1 && MC2_CHUNK_ROWS != 4
#error "Unsupported MC2_CHUNK_ROWS"
#endif

// Task-local CCU control and data missions. No AIV network transfer/reduction.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl_rt.h"
#include "hccl/hccl_ccu_res.h"
#include "hccl/hccl_res.h"
#include "ccu/ccu_launch.h"
#include "ccu/ccu_res.h"
#include "ccu/ccu_primitives.hpp"
#include "ccu/ccu_array.hpp"
namespace c=AscendC::ccu;
static thread_local std::string error;
static void Check(int code,const char* label){if(code)throw std::runtime_error(std::string(label)+" status="+std::to_string(code));}
struct Plan{
 HcclComm comm{};uint32_t rank{},world{},mb{},pubRows{},pubs{},packWorld{},die{};
 std::vector<uint64_t> channels;CcuInsHandle instance{};CcuKernelHandle control{},data{};
 uint64_t source{},target{},flags{},done{},sourceToken{},targetToken{};
};
#if MC2_CHUNK_ROWS == 0
static uint32_t FlagRow(const Plan& p,uint32_t chunk){(void)p;(void)chunk;return 0;}
#elif MC2_CHUNK_ROWS == 1
static uint32_t FlagRow(const Plan& p,uint32_t chunk){return (chunk+1)*(p.packWorld*8/p.pubRows)-1;}
#else
static uint32_t FlagRow(const Plan& p,uint32_t chunk){return (chunk+1)*(p.packWorld*32/p.pubRows)-1;}
#endif // MC2_CHUNK_ROWS
static void CheckLocalReady(c::Variable address,c::Variable& status){
 c::Variable ready,polls,one,value;one=1;ready=0;polls=0;
 CCU_WHILE(ready==0){c::Load(address,value);ready=1;CCU_IF(value!=1){ready=0;}polls+=one;CCU_IF(polls==1000000){ready=1;status=1;}}
}
static void PublishError(c::Variable done,c::Variable status){
 CCU_IF(status!=0){c::Variable address,offset;address=done;offset=8;address+=offset;c::Store(address,status);}
}
static CcuResult Control(CcuKernelArg raw){
 auto& p=*static_cast<Plan*>(raw);c::Variable flags,done,mode,status,one;one=1;status=0;
 c::LoadArg(flags,0);c::LoadArg(done,1);c::LoadArg(mode,2);
 CCU_IF(mode!=1){
  c::Variable sendBase,sendToken;c::LoadArg(sendBase,3);c::LoadArg(sendToken,4);
  for(auto channel:p.channels){c::WriteVariableWithNotify(channel,sendBase,0,0,1);c::WriteVariableWithNotify(channel,sendToken,2,0,4);}
  c::Variable address,offset;
  CCU_IF(mode==3){
   address=flags;offset=uint64_t(FlagRow(p,p.pubs-1))*64;address+=offset;
   CheckLocalReady(address,status);
  }
  for(uint32_t chunk=0;chunk<p.pubs;++chunk){
   address=flags;offset=uint64_t(FlagRow(p,chunk))*64;address+=offset;CheckLocalReady(address,status);
   uint16_t mask=uint16_t(1u<<chunk);for(auto channel:p.channels)c::NotifyRecord(channel,1,mask);
  }
  PublishError(done,status);
 }
 CCU_IF(mode==1){
  // This mode is queued only after a stream event joining the data task.
  for(auto channel:p.channels)c::NotifyRecord(channel,2,1);
  for(auto channel:p.channels)c::NotifyWait(channel,2,1);
  // MIX AIC0 clears its own publication words after observing done.
  // This task still completes the full-reader barrier before signaling.
  c::Store(done,one);
 }
 return CCU_SUCCESS;
}
static CcuResult Data(CcuKernelArg raw){
 auto& p=*static_cast<Plan*>(raw);std::vector<c::Variable> inputs(p.world),tokens(p.world);uint32_t ch=0;
 for(uint32_t peer=0;peer<p.world;++peer)if(peer!=p.rank){inputs[peer]=c::GetResByChannel<c::Variable>(p.channels[ch],0);tokens[peer]=c::GetResByChannel<c::Variable>(p.channels[ch],2);++ch;}
 c::Variable destination,destToken,flags,done,status,offset,length,loopParam,parallel,resourceOffset;
 c::LoadArg(inputs[p.rank],0);c::LoadArg(destination,1);c::LoadArg(tokens[p.rank],2);c::LoadArg(destToken,3);c::LoadArg(flags,4);c::LoadArg(done,5);c::Variable fullReady;c::LoadArg(fullReady,8);c::Variable chunk;c::LoadArg(chunk,6);c::LoadArg(offset,7);status=0;length=4096;
 CCU_IF(chunk==0){
 for(auto channel:p.channels)c::NotifyWait(channel,0,5);
 }
 CCU_IF(fullReady!=0){CheckLocalReady(fullReady,status);}
 CheckLocalReady(flags,status);
 for(uint32_t index=0;index<p.pubs;++index){CCU_IF(chunk==uint64_t(index)){for(auto channel:p.channels)c::NotifyWait(channel,1,uint16_t(1u<<index));}}
 PublishError(done,status);
 // The source base/token is exchanged once; only this task-local offset changes.
 std::vector<c::RemoteAddr> remote(p.world-1);c::LocalAddr local,out;uint32_t j=0;
 for(uint32_t peer=0;peer<p.world;++peer){
  if(peer==p.rank){local.addr=inputs[peer];local.addr+=offset;local.token=tokens[peer];}
  else{remote[j].addr=inputs[peer];remote[j].addr+=offset;remote[j].token=tokens[peer];++j;}
 }
 out.addr=destination;out.token=destToken;
#if MC2_CHUNK_ROWS == 0
 // A full local shard contains 28*MB 4KiB blocks; exact division, no tail is dropped.
#elif MC2_CHUNK_ROWS == 1
 // Each B1 output is 28 4KiB chunks: 28/fanout iterations on fanout independent engines.
#else
 // Each B4 output is 112 4KiB chunks: 112/fanout iterations on fanout independent engines.
#endif // MC2_CHUNK_ROWS
 #ifndef MC2_FANOUT
#if MC2_CHUNK_ROWS == 1
#define MC2_FANOUT 28
#else
#define MC2_FANOUT 112
#endif // MC2_CHUNK_ROWS
#endif
 constexpr uint32_t fanout=MC2_FANOUT;static_assert(fanout<=128,"native instance loop-engine limit");
#if MC2_CHUNK_ROWS == 0
 c::Array<c::CcuBuffer> buffers(p.world*fanout);c::Array<c::Event> events(fanout);
#else
 c::Array<c::CcuBuffer> buffers(8*fanout);c::Array<c::Event> events(fanout);
#endif // MC2_CHUNK_ROWS
 c::Func step([&](){
  for(uint32_t k=0;k<p.world-1;++k)c::Read(p.channels[k],buffers[k],remote[k],length,events[0],1u<<k);
  c::LocalCopy(buffers[p.world-1],local,length,events[0],1u<<(p.world-1));c::EventWait(events[0],(1u<<p.world)-1);
  c::LocalReduce(buffers.data(),p.world,HCCL_DATA_TYPE_BFP16,HCCL_DATA_TYPE_BFP16,HCCL_REDUCE_SUM,length,events[0],1);c::EventWait(events[0],1);
  c::LocalCopy(out,buffers[0],length,events[0],1);c::EventWait(events[0],1);
 });c::Loop loop(loopParam,step);
#if MC2_CHUNK_ROWS == 0
 if((28*p.mb)%fanout)throw std::runtime_error("rank chunk count is not divisible by fixed fanout");
 loopParam=(uint64_t(fanout*4096)<<13)|uint64_t(28*p.mb/fanout);
#elif MC2_CHUNK_ROWS == 1
 if(28%fanout)throw std::runtime_error("rank chunk count is not divisible by fixed fanout");
 loopParam=(uint64_t(fanout*4096)<<13)|uint64_t(28/fanout);
#else
 if((28*4)%fanout)throw std::runtime_error("rank chunk count is not divisible by fixed fanout");
 loopParam=(uint64_t(fanout*4096)<<13)|uint64_t(28*4/fanout);
#endif // MC2_CHUNK_ROWS
 parallel=(uint64_t(fanout-1)<<55)|(uint64_t(1)<<41);
#if MC2_CHUNK_ROWS == 0
 resourceOffset=(uint64_t(4096)<<21)|(uint64_t(p.world)<<10)|1;
#else
 resourceOffset=(uint64_t(4096)<<21)|(uint64_t(8)<<10)|1;
#endif // MC2_CHUNK_ROWS
 c::LoopGroup group(parallel,resourceOffset,fanout,std::vector<c::Loop>{loop});
 // No scalar Load/Store or address update while the hardware loop is active.
 return CCU_SUCCESS;
}
extern "C" const char* mc2_column_error(){return error.c_str();}
extern "C" void* mc2_column_prepare(void* comm,uint32_t rank,uint32_t world,uint32_t mb,uint32_t pubRows,uint32_t pubs,uint32_t packWorld,uint32_t die,const uint64_t* channels,uint64_t source,uint64_t target,uint64_t flags,uint64_t done){
 try{
#if MC2_CHUNK_ROWS == 0
  if(packWorld!=world || (world!=4 && world!=8 && world!=16) || rank>=world || mb<1 || mb>16 || pubs!=1 || !pubRows || (28*mb)%MC2_FANOUT)throw std::runtime_error("full nonzero TP4/8/16 MB1..16 natural-layout plan required");
#elif MC2_CHUNK_ROWS == 1
  if(packWorld<world || (packWorld!=2 && packWorld!=4 && packWorld!=8) || (mb!=4 && mb!=8) || pubs!=mb || !pubRows || (packWorld*8)%pubRows || (packWorld*mb*8)%pubRows)throw std::runtime_error("fixed B1 MB8 complete-layout plan required");
#else
  if(packWorld<world || (packWorld!=2 && packWorld!=4 && packWorld!=8) || (mb!=4 && mb!=8) || pubs!=mb/4 || !pubRows || (packWorld*32)%pubRows || (packWorld*mb*8)%pubRows)throw std::runtime_error("fixed B4 MB8/16 complete-layout plan required");
#endif // MC2_CHUNK_ROWS
  auto p=std::make_unique<Plan>();p->comm=comm;p->rank=rank;p->world=world;p->mb=mb;p->pubRows=pubRows;p->pubs=pubs;p->packWorld=packWorld;p->die=die;p->channels.assign(channels,channels+world-1);p->source=source;p->target=target;p->flags=flags;p->done=done;
  CcuInsHandle instances[8]={};uint32_t count=8;Check(HcclCommQueryCcuIns(comm,instances,&count),"query instance");if(count!=1)throw std::runtime_error("expected one CCU instance");p->instance=instances[0];
  Check((int)HcommCcuGetMemToken(source,uint64_t(packWorld)*mb*8*7168*2,&p->sourceToken),"source token");
  Check((int)HcommCcuGetMemToken(target,uint64_t(mb)*8*7168*2,&p->targetToken),"target token");
  Check((int)HcommCcuKernelRegisterStart(p->instance),"register start");const void* args[]={p.get()};
#if MC2_CHUNK_ROWS == 0
  auto name=std::string("MegaKDA_mc2_CCUMS_FULL_RS_GENERIC_TP")+std::to_string(world)+"_B"+std::to_string(mb);
#elif MC2_CHUNK_ROWS == 1
  auto name=std::string("MegaKDA_mc2_CCUMS_M64_B1_REUSE_BASE_DIRECT_TP")+std::to_string(world)+"_B"+std::to_string(mb);
#else
  auto name=std::string("MegaKDA_mc2_CCUMS_B4_REUSE_BASE_DIRECT_TP")+std::to_string(world)+"_B"+std::to_string(mb);
#endif // MC2_CHUNK_ROWS
  Check((int)HcommCcuKernelRegister(p->instance,p->die,(name+"_comparison_r25_B8_ready_base_send_ready_finish").c_str(),reinterpret_cast<const void*>(&Control),args,1,&p->control),"register ready/finish mission");
  Check((int)HcommCcuKernelRegister(p->instance,p->die,(name+"_comparison_r25_B8_ready_base_send_data"+std::to_string(MC2_FANOUT)).c_str(),reinterpret_cast<const void*>(&Data),args,1,&p->data),"register independent data mission");
  Check((int)HcommCcuKernelRegisterEnd(p->instance),"register end");uint32_t n=0;Check((int)HcommCcuGetTaskArgsNum(p->control,&n),"control argument count");if(n!=5)throw std::runtime_error("control requires 5 arguments");Check((int)HcommCcuGetTaskArgsNum(p->data,&n),"data argument count");if(n!=9)throw std::runtime_error("comparison data requires 9 arguments");return p.release();
 }catch(const std::exception& e){error=e.what();std::fprintf(stderr,"MC2_COLUMN_ERROR %s\n",error.c_str());return nullptr;}
}
static int Launch(void* handle,void* stream,uint32_t stage,uint32_t chunk=0){
 try{auto& p=*static_cast<Plan*>(handle);ThreadHandle thread=0;Check(HcclThreadAcquireWithStream(p.comm,COMM_ENGINE_CPU_TS,stream,0,&thread),"acquire thread");
#if MC2_CHUNK_ROWS == 0
  uint64_t controlArgs[]={p.flags,p.done,stage==2?1ULL:(stage==3?3ULL:0ULL),p.source,p.sourceToken};uint64_t chunkBytes=uint64_t(p.mb)*8*7168*2;uint64_t dataArgs[]={p.source,p.target+uint64_t(chunk)*chunkBytes,p.sourceToken,p.targetToken,p.flags+uint64_t(FlagRow(p,chunk))*64,p.done,chunk,(uint64_t(chunk)*p.packWorld+p.rank)*chunkBytes,stage==4?p.flags+uint64_t(FlagRow(p,p.pubs-1))*64:0ULL};
#elif MC2_CHUNK_ROWS == 1
  uint64_t controlArgs[]={p.flags,p.done,stage==2?1ULL:(stage==3?3ULL:0ULL),p.source,p.sourceToken};uint64_t chunkBytes=uint64_t(1)*8*7168*2;uint64_t dataArgs[]={p.source,p.target+uint64_t(chunk)*chunkBytes,p.sourceToken,p.targetToken,p.flags+uint64_t(FlagRow(p,chunk))*64,p.done,chunk,(uint64_t(chunk)*p.packWorld+p.rank)*chunkBytes,stage==4?p.flags+uint64_t(FlagRow(p,p.pubs-1))*64:0ULL};
#else
  uint64_t controlArgs[]={p.flags,p.done,stage==2?1ULL:(stage==3?3ULL:0ULL),p.source,p.sourceToken};uint64_t chunkBytes=uint64_t(4)*8*7168*2;uint64_t dataArgs[]={p.source,p.target+uint64_t(chunk)*chunkBytes,p.sourceToken,p.targetToken,p.flags+uint64_t(FlagRow(p,chunk))*64,p.done,chunk,(uint64_t(chunk)*p.packWorld+p.rank)*chunkBytes,stage==4?p.flags+uint64_t(FlagRow(p,p.pubs-1))*64:0ULL};
#endif // MC2_CHUNK_ROWS
  bool dataStage=(stage==1 || stage==4);Check((int)HcommCcuKernelLaunch(thread,dataStage?p.data:p.control,dataStage?dataArgs:controlArgs,dataStage?9:5),"launch CCU stage");return 0;
 }catch(const std::exception& e){error=e.what();return 1;}
}
extern "C" int mc2_column_launch_ready(void* handle,void* stream){return Launch(handle,stream,0);}
extern "C" int mc2_column_launch_data(void* handle,void* stream){auto& p=*static_cast<Plan*>(handle);for(uint32_t chunk=0;chunk<p.pubs;++chunk){auto ret=Launch(handle,stream,1,chunk);if(ret)return ret;}return 0;}
extern "C" int mc2_column_launch_ready_serial(void* handle,void* stream){return Launch(handle,stream,3);}
extern "C" int mc2_column_launch_data_serial(void* handle,void* stream){auto& p=*static_cast<Plan*>(handle);for(uint32_t chunk=0;chunk<p.pubs;++chunk){auto ret=Launch(handle,stream,4,chunk);if(ret)return ret;}return 0;}
extern "C" int mc2_column_launch_finish(void* handle,void* stream){return Launch(handle,stream,2);}
extern "C" int mc2_column_launch(void* handle,void* stream){int ret=mc2_column_launch_ready(handle,stream);if(ret)return ret;ret=mc2_column_launch_data(handle,stream);if(ret)return ret;return mc2_column_launch_finish(handle,stream);}
extern "C" void mc2_column_free(void* handle){delete static_cast<Plan*>(handle);}
