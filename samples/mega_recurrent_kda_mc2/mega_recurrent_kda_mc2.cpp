// TP8 CCU-MS transport derived from ReplaySSM MC2 at _8/51a8eae.
// OProj writes BF16 source in [local_batch, destination, sequence, hidden] order.
#include <algorithm>
#include <array>
#include <atomic>
#include <sstream>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include <dlfcn.h>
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
// BEGIN BORROWED_INSTANCE_SELECTION
using QueryCcuInstance=HcclResult (*)(HcclComm,CcuInsHandle*,uint32_t*);
struct BorrowedInstance { CcuInsHandle handle;const char* query; };
static BorrowedInstance SelectBorrowedInstance(HcclComm comm,QueryCcuInstance assigned,QueryCcuInstance legacy){
 if(assigned){
  CcuInsHandle handles[8]={};uint32_t count=8;
  const auto status=assigned(comm,handles,&count);
  if(status==HCCL_SUCCESS){
   if(count!=1 || handles[0]==0)throw std::runtime_error("assigned CCU query returned invalid instance set");
   return {handles[0],"HcclCommQueryAssignedCcuIns"};
  }
  // UNAVAIL means no explicit binding; NOT_SUPPORT covers older API stubs.
  // Any other error must propagate instead of creating a second instance.
  if(status!=HCCL_E_UNAVAIL && status!=HCCL_E_NOT_SUPPORT)Check((int)status,"query assigned CCU instance");
 }
 CcuInsHandle handles[8]={};uint32_t count=8;
 Check((int)legacy(comm,handles,&count),"query legacy caller CCU instance");
 if(count!=1 || handles[0]==0)throw std::runtime_error("legacy CCU query returned invalid instance set");
 return {handles[0],"HcclCommQueryCcuIns"};
}
// END BORROWED_INSTANCE_SELECTION
// BEGIN ASSIGNED_QUERY_RESOLUTION
static void* ResolveAssignedQuery(const void* legacyEntry){
 Dl_info owner{};
 if(!dladdr(legacyEntry,&owner) || !owner.dli_fname)throw std::runtime_error("cannot locate the loaded CCU query provider");
 void* library=dlopen(owner.dli_fname,RTLD_LAZY|RTLD_NOLOAD);
 if(!library)throw std::runtime_error("cannot borrow the loaded CCU query provider");
 // Resolve in the actual HCOMM provider, not the global scope: newer HCCL
 // can export a weak compatibility stub with this same function name.
 dlerror();void* result=dlsym(library,"HcclCommQueryAssignedCcuIns");
 if(dlerror())result=nullptr;
 dlclose(library);return result;
}
// END ASSIGNED_QUERY_RESOLUTION
struct TP8ChunkLayout {
 static constexpr uint32_t World=8, MaxBatch=16, TokenBytes=7168*2, BlockBytes=4096, FlagBytes=64;
 static constexpr uint32_t CompactB4Fanout=112;
 static_assert(4*8*TokenBytes==CompactB4Fanout*BlockBytes,"compact B4 must fill exactly one loop iteration");
 uint32_t mb, sequence, rowsPerFlag;
 TP8ChunkLayout(uint32_t mb, uint32_t sequence, uint32_t rowsPerFlag)
     : mb(mb), sequence(sequence), rowsPerFlag(rowsPerFlag) {
  if (!mb || mb>MaxBatch || (sequence!=4 && sequence!=8))
   throw std::runtime_error("TP8 CCU-MS requires per-rank batch 1..16 and sequence 4 or 8");
  const uint32_t chunkRows=World*sequence;
  if (rowsPerFlag<chunkRows || rowsPerFlag%chunkRows)
   throw std::runtime_error("OProj publication must cover whole TP8 chunks");
 }
 uint64_t ChunkBytes() const {return uint64_t(sequence)*TokenBytes;}
 uint64_t TargetBytes() const {return mb*ChunkBytes();}
 uint64_t SourceBytes() const {return World*TargetBytes();}
 uint64_t SourceOffset(uint32_t chunk,uint32_t rank) const {
  return (uint64_t(chunk)*World+rank)*ChunkBytes();
 }
 uint64_t TargetOffset(uint32_t chunk) const {return chunk*ChunkBytes();}
 uint32_t ChunksPerPublication() const {return rowsPerFlag/(World*sequence);}
 uint64_t FlagOffset(uint32_t chunk) const {return uint64_t(chunk/ChunksPerPublication())*FlagBytes;}
 bool CompactS8() const {return (sequence==8 && (mb==1 || mb==3 || mb==4 || mb==5)) || (sequence==4 && mb<=8);}
 uint32_t Fanout() const {return sequence==8 && mb==3?84:(sequence==8 && mb==5?70:(sequence==4 && mb<=8?TargetBytes()/BlockBytes:(sequence==8 && mb==4?CompactB4Fanout:ChunkBytes()/BlockBytes)));}
 uint64_t IterationBytes() const {return uint64_t(Fanout())*BlockBytes;}
 uint32_t DataIterations() const {return CompactS8()?TargetBytes()/IterationBytes():1;}
 uint64_t RankMajorSourceOffset(uint32_t rank) const {return uint64_t(rank)*TargetBytes();}
};

struct CommunicationPlan{
 TP8ChunkLayout layout;
 explicit CommunicationPlan(TP8ChunkLayout layout):layout(layout){}
 HcclComm comm{};uint32_t rank{},die{};
 std::vector<uint64_t> channels;CcuInsHandle instance{};CcuKernelHandle control{},data{};
 uint64_t source{},target{},flags{},done{},sourceToken{},targetToken{};
 bool peerSourcesPrepared=false;
 std::array<uint64_t,TP8ChunkLayout::World> peerSources{},peerTokens{};
 std::string peerSourcesEpoch;
 std::string resources;
 bool InlineReaderBarrier() const {return peerSourcesPrepared && ((layout.sequence==8 && (layout.mb==3 || layout.mb==4 || layout.mb==5)) || (layout.sequence==4 && layout.mb<=8));}
};
struct PollScratch { c::Variable ready,polls,one,value; PollScratch(){one=1;} };
static void CheckLocalReady(c::Variable address,c::Variable& status,PollScratch& scratch){
 auto& ready=scratch.ready;auto& polls=scratch.polls;auto& one=scratch.one;auto& value=scratch.value;
 ready=0;polls=0;
 CCU_WHILE(ready==0){
  c::Load(address,value);
  ready=1;
  CCU_IF(value!=1){
   ready=0;
   polls+=one;
   CCU_IF(polls==1000000){ready=1;status=1;}
  }
 }
}
static void PublishError(c::Variable done,c::Variable status){
 CCU_IF(status!=0){c::Variable address,offset;address=done;offset=8;address+=offset;c::Store(address,status);}
}
static CcuResult Control(CcuKernelArg raw){
 auto& p=*static_cast<CommunicationPlan*>(raw);PollScratch scratch;c::Variable flags,done,mode,status,one;one=1;status=0;
 c::LoadArg(flags,0);c::LoadArg(done,1);c::LoadArg(mode,2);
 CCU_IF(mode!=1){
  c::Variable sendBase,sendToken;c::LoadArg(sendBase,3);c::LoadArg(sendToken,4);
  for(auto channel:p.channels){c::WriteVariableWithNotify(channel,sendBase,0,0,1);c::WriteVariableWithNotify(channel,sendToken,2,0,4);}
  c::Variable address,offset;
  CCU_IF(mode==3){
   address=flags;offset=p.layout.FlagOffset(p.layout.mb-1);address+=offset;
   CheckLocalReady(address,status,scratch);
  }
  const auto chunksPerPublication=p.layout.ChunksPerPublication();
  for(uint32_t first=0;first<p.layout.mb;first+=chunksPerPublication){
   // A readiness timeout is sticky. A missed publication must never
   // release the peer DMA, including for subsequent chunks.
   CCU_IF(status==0){
    address=flags;offset=p.layout.FlagOffset(first);address+=offset;
    CheckLocalReady(address,status,scratch);
    CCU_IF(status==0){
     const auto end=std::min(p.layout.mb,first+chunksPerPublication);
     for(uint32_t chunk=first;chunk<end;++chunk){
      const uint16_t mask=uint16_t(1u<<chunk);
      for(auto channel:p.channels)c::NotifyRecord(channel,1,mask);
     }
    }
   }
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
template <bool CompactS8>
static CcuResult Data(CcuKernelArg raw){
 auto& p=*static_cast<CommunicationPlan*>(raw);
 struct Unused {};
 std::conditional_t<CompactS8,Unused,PollScratch> scratch;
 std::vector<c::Variable> inputs,tokens;inputs.reserve(TP8ChunkLayout::World);tokens.reserve(TP8ChunkLayout::World);uint32_t ch=0;
 for(uint32_t peer=0;peer<TP8ChunkLayout::World;++peer){
  if(peer==p.rank || p.peerSourcesPrepared){inputs.emplace_back();tokens.emplace_back();}
  else{inputs.emplace_back(c::GetResByChannel<c::Variable>(p.channels[ch],0));tokens.emplace_back(c::GetResByChannel<c::Variable>(p.channels[ch],2));++ch;}
 }
 using PublicationVariable=std::conditional_t<CompactS8,Unused,c::Variable>;
 c::Variable destination,destToken;
 PublicationVariable flags,done,status;
 c::Variable offset,length,loopParam,parallel,resourceOffset;
 c::LoadArg(inputs[p.rank],0);c::LoadArg(destination,1);c::LoadArg(tokens[p.rank],2);c::LoadArg(destToken,3);
 PublicationVariable fullReady,chunk;
 if constexpr(CompactS8){
  c::LoadArg(offset,4);length=TP8ChunkLayout::BlockBytes;
  if(p.peerSourcesPrepared){
   // Assign the immutable metadata on every execution. Captured replays do
   // not rely on CCU variables retaining values from an earlier mission.
   for(uint32_t peer=0;peer<TP8ChunkLayout::World;++peer)if(peer!=p.rank){
    inputs[peer]=p.peerSources[peer];tokens[peer]=p.peerTokens[peer];
   }
   for(auto channel:p.channels)c::NotifyRecord(channel,0,1);
   for(auto channel:p.channels)c::NotifyWait(channel,0,1);
  }else{
   // This mission follows the producer on the same stream. Each peer's
   // source base and token notifications also signal that its OProj has finished.
   for(auto channel:p.channels){
    c::WriteVariableWithNotify(channel,inputs[p.rank],0,0,1);
    c::WriteVariableWithNotify(channel,tokens[p.rank],2,0,4);
   }
   for(auto channel:p.channels)c::NotifyWait(channel,0,5);
  }
 }else{
  c::LoadArg(flags,4);c::LoadArg(done,5);c::LoadArg(fullReady,8);c::LoadArg(chunk,6);c::LoadArg(offset,7);status=0;length=TP8ChunkLayout::BlockBytes;
  CCU_IF(chunk==0){
   for(auto channel:p.channels)c::NotifyWait(channel,0,5);
  }
  CCU_IF(fullReady!=0){CheckLocalReady(fullReady,status,scratch);}
  CCU_IF(status==0){CheckLocalReady(flags,status,scratch);}
  // Record the local failure before trying to join with peers. On a
  // missing peer notification, the communicator can remain in flight.
  PublishError(done,status);
 }
 // The source base/token is exchanged once; only this task-local offset changes.
 std::vector<c::RemoteAddr> remote(TP8ChunkLayout::World-1);c::LocalAddr local,out;uint32_t j=0;
 for(uint32_t peer=0;peer<TP8ChunkLayout::World;++peer){
  if(peer==p.rank){local.addr=inputs[peer];local.addr+=offset;local.token=tokens[peer];}
  else{remote[j].addr=inputs[peer];remote[j].addr+=offset;remote[j].token=tokens[peer];++j;}
 }
 out.addr=destination;out.token=destToken;
 const uint32_t fanout=p.layout.Fanout();
 c::Array<c::CcuBuffer> buffers(TP8ChunkLayout::World*fanout);c::Array<c::Event> events(fanout);
 c::Func step([&](){
  for(uint32_t k=0;k<TP8ChunkLayout::World-1;++k)c::Read(p.channels[k],buffers[k],remote[k],length,events[0],1u<<k);
  c::LocalCopy(buffers[TP8ChunkLayout::World-1],local,length,events[0],1u<<(TP8ChunkLayout::World-1));c::EventWait(events[0],(1u<<TP8ChunkLayout::World)-1);
  c::LocalReduce(buffers.data(),TP8ChunkLayout::World,HCCL_DATA_TYPE_BFP16,HCCL_DATA_TYPE_BFP16,HCCL_REDUCE_SUM,length,events[0],1);c::EventWait(events[0],1);
  c::LocalCopy(out,buffers[0],length,events[0],1);c::EventWait(events[0],1);
 });c::Loop loop(loopParam,step);
 // Clones are 4 KiB apart. Each iteration advances by all lanes.
 // Compact B4 covers its 448 KiB contiguous shard in one iteration.
 loopParam=(p.layout.IterationBytes()<<13)|p.layout.DataIterations();
 parallel=(uint64_t(fanout-1)<<55)|(uint64_t(1)<<41);
 resourceOffset=(uint64_t(TP8ChunkLayout::BlockBytes)<<21)|(uint64_t(TP8ChunkLayout::World)<<10)|1;
 if constexpr(CompactS8){
  {c::LoopGroup group(parallel,resourceOffset,fanout,std::vector<c::Loop>{loop});}
  // This scope closes group construction; it is not a separate barrier instruction.
  if(p.InlineReaderBarrier()){
   // Keep the original final-copy EventWait inside every leaf. Following the
   // official GroupCopy organization, place the reader barrier after the group.
   c::Variable doneAddress,one;doneAddress=p.done;one=1;
   for(auto channel:p.channels)c::NotifyRecord(channel,2,1);
   for(auto channel:p.channels)c::NotifyWait(channel,2,1);
   c::Store(doneAddress,one);
  }
 }else{
  CCU_IF(status==0){
   for(uint32_t index=0;index<p.layout.mb;++index){
    CCU_IF(chunk==uint64_t(index)){
     for(auto channel:p.channels)c::NotifyWait(channel,1,uint16_t(1u<<index));
    }
   }
   c::LoopGroup group(parallel,resourceOffset,fanout,std::vector<c::Loop>{loop});
  }
 }
 // No scalar Load/Store or address update while the hardware loop is active.
 return CCU_SUCCESS;
}
static const void* DataProgram(const TP8ChunkLayout& layout){
 return reinterpret_cast<const void*>(layout.CompactS8()?&Data<true>:&Data<false>);
}
// Descriptor queries count a program's requirements without allocating another instance.
using ResourceCounts=std::array<uint32_t,7>;
static const char* resourceNames[]={"loop","buffer","variable","address","event","mission","instruction"};
struct ResourceDescriptor{
 HcommCcuResDescHandle handle{};
 explicit ResourceDescriptor(uint32_t die){Check((int)HcommCcuInsResDescCreate(die,&handle),"create resource descriptor");}
 ~ResourceDescriptor(){if(handle)(void)HcommCcuInsResDescDestroy(handle);}
 ResourceCounts Read(){ResourceCounts result{};for(uint32_t i=0;i<result.size();++i)Check((int)HcommCcuInsResDescQueryNum(handle,static_cast<HcommCcuResType>(i),&result[i]),"read resource descriptor");return result;}
};
static std::string CountsJSON(const ResourceCounts& values){std::ostringstream out;out<<"{";for(uint32_t i=0;i<values.size();++i){if(i)out<<",";out<<"\""<<resourceNames[i]<<"\":"<<values[i];}out<<"}";return out.str();}
static thread_local std::string lastResources;
static std::atomic<uint64_t> registrationCount{0};
extern "C" uint64_t mc2_column_registration_count(){return registrationCount.load();}
static void CheckResourceBudget(CommunicationPlan& p,const char* instanceQuery){
 ResourceDescriptor capacity(p.die),control(p.die),data(p.die);
 Check((int)HcommCcuInsQueryResDesc(p.instance,capacity.handle),"query caller CCU instance capacity");
 const void* args[]={&p};
 Check((int)HcommCcuKernelQueryResReq(reinterpret_cast<const void*>(&Control),args,1,control.handle),"query Control requirements");
 Check((int)HcommCcuKernelQueryResReq(DataProgram(p.layout),args,1,data.handle),"query Data requirements");
 auto cap=capacity.Read(),ctl=control.Read(),dat=data.Read();ResourceCounts required{};
 for(uint32_t i=0;i<required.size();++i)required[i]=ctl[i]+dat[i];
 p.resources=std::string("{\"instance\":")+std::to_string(p.instance)+",\"instance_query\":\""+instanceQuery+"\",\"die\":"+std::to_string(p.die)+
  ",\"capacity_kind\":\"instance_reserved_total_not_remaining\",\"capacity\":"+CountsJSON(cap)+
  ",\"control_request\":"+CountsJSON(ctl)+",\"data_request\":"+CountsJSON(dat)+
  ",\"combined_concurrent_request\":"+CountsJSON(required)+
  ",\"data_fanout\":"+std::to_string(p.layout.Fanout())+
  ",\"data_iterations\":"+std::to_string(p.layout.DataIterations())+
  ",\"data_iteration_bytes\":"+std::to_string(p.layout.IterationBytes())+
  ",\"rank\":"+std::to_string(p.rank)+
  ",\"producer_ready_in_data\":false,\"last_data_reader_barrier_inline\":false"+
  ",\"publication_rows\":"+std::to_string(p.layout.rowsPerFlag)+
  ",\"publication_count\":"+std::to_string((p.layout.mb+p.layout.ChunksPerPublication()-1)/p.layout.ChunksPerPublication())+
  ",\"chunks_per_publication\":"+std::to_string(p.layout.ChunksPerPublication())+
  ",\"chunk_bytes\":"+std::to_string(p.layout.ChunkBytes())+
  ",\"peer_sources_prepared\":"+(p.peerSourcesPrepared?"true":"false")+
  ",\"reader_barrier_inline\":"+(p.InlineReaderBarrier()?"true":"false")+
  ",\"peer_sources_epoch\":\""+p.peerSourcesEpoch+"\""+
  ",\"instructions_checked_during_registration\":true}";
 lastResources=p.resources;
 // INS is reported as zero by this API; its regions and pinned Var/Event
 // occupancy are checked by the actual Start/Register/Register/End transaction.
 for(uint32_t i=0;i<6;++i)if(required[i]>cap[i])throw std::runtime_error(std::string("CCU resource budget exceeded: ")+resourceNames[i]+" required="+std::to_string(required[i])+" instance_total="+std::to_string(cap[i])+"; use the intended CCU-MS communicator; no engine/fanout fallback");
}
struct RegistrationRound{
 CcuInsHandle instance;bool active=false;
 explicit RegistrationRound(CcuInsHandle value):instance(value){Check((int)HcommCcuKernelRegisterStart(instance),"register start");active=true;}
 void End(){active=false;Check((int)HcommCcuKernelRegisterEnd(instance),"register end");}
 ~RegistrationRound(){if(active)(void)HcommCcuKernelRegisterEnd(instance);}
};
extern "C" const char* mc2_column_resources(void* handle){return handle?static_cast<CommunicationPlan*>(handle)->resources.c_str():lastResources.c_str();}
extern "C" const char* mc2_column_error(){return error.c_str();}
extern "C" int mc2_column_source_token(uint64_t source,uint64_t bytes,uint64_t* token){
 try{
  if(!source || !bytes || !token)throw std::runtime_error("valid source, span and token output required");
  Check((int)HcommCcuGetMemToken(source,bytes,token),"export source token");return 0;
 }catch(const std::exception& e){error=e.what();return 1;}
}
static void* Prepare(void* comm,uint32_t rank,uint32_t mb,
    uint32_t sequence,uint32_t rowsPerFlag,uint32_t die,const uint64_t* channels,
    uint64_t source,uint64_t target,uint64_t flags,uint64_t done,
    const uint64_t* peerSources,const uint64_t* peerTokens,uint32_t peerCount,const char* peerSourcesEpoch){
 try{
  lastResources.clear();
  if(!comm || !channels || !source || !target || !flags || !done || rank>=TP8ChunkLayout::World)
   throw std::runtime_error("invalid TP8 CCU-MS communicator, rank or buffer");
  auto p=std::make_unique<CommunicationPlan>(TP8ChunkLayout(mb,sequence,rowsPerFlag));
  p->comm=comm;p->rank=rank;p->die=die;
  p->channels.assign(channels,channels+TP8ChunkLayout::World-1);
  p->source=source;p->target=target;p->flags=flags;p->done=done;
  // New HCOMM keeps the explicitly assigned Native instance separate from the
  // legacy communicator-owned instance. Querying legacy first can create an
  // extra instance, which may fall back to a 16-loop SCHED quota. Prefer the
  // existing assigned instance, without making the new symbol a load dependency.
  auto assignedQuery=reinterpret_cast<QueryCcuInstance>(ResolveAssignedQuery(reinterpret_cast<const void*>(&HcclCommQueryCcuIns)));
  const auto selectedInstance=SelectBorrowedInstance(comm,assignedQuery,&HcclCommQueryCcuIns);
  p->instance=selectedInstance.handle;
  std::fprintf(stdout,"MC2_CCU_INSTANCE query=%s instance=%llu\n",selectedInstance.query,static_cast<unsigned long long>(p->instance));std::fflush(stdout);
  Check((int)HcommCcuGetMemToken(source,p->layout.SourceBytes(),&p->sourceToken),"source token");
  Check((int)HcommCcuGetMemToken(target,p->layout.TargetBytes(),&p->targetToken),"target token");
  if(peerSources || peerTokens || peerCount){
   if(!peerSources || !peerTokens || peerCount!=TP8ChunkLayout::World || !p->layout.CompactS8())
    throw std::runtime_error("prepared peer sources require a complete rank-major table");
   if(!peerSourcesEpoch)throw std::runtime_error("prepared peer sources require a fresh epoch");
   p->peerSourcesEpoch=peerSourcesEpoch;
   if(p->peerSourcesEpoch.empty() || p->peerSourcesEpoch.size()>64 ||
       p->peerSourcesEpoch.find_first_not_of("0123456789abcdef-")!=std::string::npos)
    throw std::runtime_error("invalid prepared source metadata epoch");
   for(uint32_t peer=0;peer<TP8ChunkLayout::World;++peer){
    if(!peerSources[peer])throw std::runtime_error("prepared peer source address is zero");
    p->peerSources[peer]=peerSources[peer];p->peerTokens[peer]=peerTokens[peer];
   }
   if(p->peerSources[rank]!=source || p->peerTokens[rank]!=p->sourceToken)
    throw std::runtime_error("prepared local source metadata differs from the registered source");
   p->peerSourcesPrepared=true;
  }
  if(p->InlineReaderBarrier() && (!p->layout.DataIterations() || p->layout.IterationBytes()*p->layout.DataIterations()!=p->layout.TargetBytes()))
   throw std::runtime_error("inline reader finish requires exact complete-shard coverage");
  CheckResourceBudget(*p,selectedInstance.query);
  RegistrationRound registration(p->instance);const void* args[]={p.get()};
  auto name=std::string("MegaKDA_MC2_CCU_MS_TP8_B")+std::to_string(mb)+"_S"+std::to_string(sequence);
  if(p->peerSourcesPrepared)name+="_"+p->peerSourcesEpoch;
  if(p->InlineReaderBarrier())name+="_single_base_inline_finish";
  Check((int)HcommCcuKernelRegister(p->instance,p->die,(name+"_ready_finish").c_str(),reinterpret_cast<const void*>(&Control),args,1,&p->control),"register ready/finish mission");
  Check((int)HcommCcuKernelRegister(p->instance,p->die,(name+"_reduce_scatter_f"+std::to_string(p->layout.Fanout())).c_str(),DataProgram(p->layout),args,1,&p->data),"register independent data mission");
  registration.End();
  uint32_t n=0;
  Check((int)HcommCcuGetTaskArgsNum(p->control,&n),"control argument count");
  if(n!=5)throw std::runtime_error("control requires 5 arguments");
  Check((int)HcommCcuGetTaskArgsNum(p->data,&n),"data argument count");
  const uint32_t expectedDataArgs=p->layout.CompactS8()?5:9;
  if(n!=expectedDataArgs)throw std::runtime_error("data requires "+std::to_string(expectedDataArgs)+" arguments");
  ++registrationCount;
  return p.release();
 }catch(const std::exception& e){error=e.what();if(!lastResources.empty())error+=" resources="+lastResources;std::fprintf(stderr,"MC2_COLUMN_ERROR %s\n",error.c_str());return nullptr;}
}
extern "C" void* mc2_column_prepare_v2(void* comm,uint32_t rank,uint32_t mb,
    uint32_t sequence,uint32_t rowsPerFlag,uint32_t die,const uint64_t* channels,
    uint64_t source,uint64_t target,uint64_t flags,uint64_t done){
 return Prepare(comm,rank,mb,sequence,rowsPerFlag,die,channels,source,target,flags,done,nullptr,nullptr,0,nullptr);
}
extern "C" void* mc2_column_prepare_v3(void* comm,uint32_t rank,uint32_t mb,
    uint32_t sequence,uint32_t rowsPerFlag,uint32_t die,const uint64_t* channels,
    uint64_t source,uint64_t target,uint64_t flags,uint64_t done,
    const uint64_t* peerSources,const uint64_t* peerTokens,uint32_t peerCount,const char* peerSourcesEpoch){
 if(!peerSources || !peerTokens || peerCount!=TP8ChunkLayout::World){
  error="prepare_v3 requires all eight peer sources and tokens";return nullptr;
 }
 return Prepare(comm,rank,mb,sequence,rowsPerFlag,die,channels,source,target,flags,done,peerSources,peerTokens,peerCount,peerSourcesEpoch);
}
static int Launch(void* handle,void* stream,uint32_t stage,uint32_t chunk=0){
 try{auto& p=*static_cast<CommunicationPlan*>(handle);
  if(p.layout.CompactS8() && stage!=2)throw std::runtime_error("compact S8 requires mc2_column_launch_single_s8 after the producer");
  ThreadHandle thread=0;Check(HcclThreadAcquireWithStream(p.comm,COMM_ENGINE_CPU_TS,stream,0,&thread),"acquire thread");
  const auto& layout=p.layout;
  uint64_t controlArgs[]={p.flags,p.done,stage==2?1ULL:(stage==3?3ULL:0ULL),p.source,p.sourceToken};
  uint64_t dataArgs[]={p.source,p.target+layout.TargetOffset(chunk),p.sourceToken,p.targetToken,
   p.flags+layout.FlagOffset(chunk),p.done,chunk,layout.SourceOffset(chunk,p.rank),
   stage==4?p.flags+layout.FlagOffset(layout.mb-1):0ULL};
  bool dataStage=(stage==1 || stage==4);Check((int)HcommCcuKernelLaunch(thread,dataStage?p.data:p.control,dataStage?dataArgs:controlArgs,dataStage?9:5),"launch CCU stage");return 0;
 }catch(const std::exception& e){error=e.what();return 1;}
}
// The local result is a graph-managed tensor. Only its task arguments change;
// registered peer source memory, channels and synchronization buffers stay fixed.
extern "C" int mc2_column_set_target(void* handle,uint64_t target){
 try{
  if(!handle || !target)throw std::runtime_error("valid local destination required");
  auto& p=*static_cast<CommunicationPlan*>(handle);uint64_t token=0;
  Check((int)HcommCcuGetMemToken(target,p.layout.TargetBytes(),&token),"target token");
  p.target=target;p.targetToken=token;return 0;
 }catch(const std::exception& e){error=e.what();return 1;}
}
extern "C" int mc2_column_launch_ready(void* handle,void* stream){return Launch(handle,stream,0);}
extern "C" int mc2_column_launch_data(void* handle,void* stream){auto& p=*static_cast<CommunicationPlan*>(handle);for(uint32_t chunk=0;chunk<p.layout.mb;++chunk){auto ret=Launch(handle,stream,1,chunk);if(ret)return ret;}return 0;}
extern "C" int mc2_column_launch_ready_serial(void* handle,void* stream){return Launch(handle,stream,3);}
extern "C" int mc2_column_launch_data_serial(void* handle,void* stream){auto& p=*static_cast<CommunicationPlan*>(handle);for(uint32_t chunk=0;chunk<p.layout.mb;++chunk){auto ret=Launch(handle,stream,4,chunk);if(ret)return ret;}return 0;}
extern "C" int mc2_column_launch_finish(void* handle,void* stream){return Launch(handle,stream,2);}
extern "C" int mc2_column_launch_single_s8(void* handle,void* stream){
 try{
  if(!handle || !stream)throw std::runtime_error("compact S8 requires a valid plan and caller stream");
  auto& p=*static_cast<CommunicationPlan*>(handle);
  if(!p.layout.CompactS8())throw std::runtime_error("compact launch requires an enabled rank-major plan");
  ThreadHandle thread=0;
  Check(HcclThreadAcquireWithStream(p.comm,COMM_ENGINE_CPU_TS,stream,0,&thread),"acquire thread");
  uint64_t dataArgs[]={p.source,p.target,p.sourceToken,p.targetToken,p.layout.RankMajorSourceOffset(p.rank)};
  Check((int)HcommCcuKernelLaunch(thread,p.data,dataArgs,5),"launch compact CCU data");
  // Prepared B4 joins readers in the data program. Other compact plans retain
  // the separate finish mission before the next producer can reuse the source.
  if(!p.InlineReaderBarrier()){
   uint64_t finishArgs[]={p.flags,p.done,1,p.source,p.sourceToken};
   Check((int)HcommCcuKernelLaunch(thread,p.control,finishArgs,5),"launch compact CCU finish");
  }
  return 0;
 }catch(const std::exception& e){error=e.what();return 1;}
}
extern "C" int mc2_column_launch(void* handle,void* stream){int ret=mc2_column_launch_ready(handle,stream);if(ret)return ret;ret=mc2_column_launch_data(handle,stream);if(ret)return ret;return mc2_column_launch_finish(handle,stream);}
extern "C" void mc2_column_free(void* handle){delete static_cast<CommunicationPlan*>(handle);}
