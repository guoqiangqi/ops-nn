#include <algorithm>
#include <cstdlib>
#include <cstddef>
#include <sstream>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <string>
#include <tuple>
#include <vector>
#include "graph/types.h"
#define private public
#include "quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.h"
#undef private
#include "blaze/gemm/block/block_scheduler_matmul_swat_with_tail_split.h"
using U=uint64_t;
using Shape=asc::te::shape<int64_t,int64_t,int64_t>;
using Scheduler=Blaze::Gemm::Block::BlockSchedulerMatmulSwatWithTailSplit<Shape>;
using Record=std::pair<Scheduler::BlockCoord,Scheduler::BlockShape>;
static void need(bool good,const char* message){if(!good){std::cerr<<message<<'\n';std::abort();}}
static std::vector<Record> collect(const Shape& shape,const Scheduler::Params& p,U core,int sub)
{
 AscendC::isAiv=sub>=0;AscendC::blockIdx=sub<0?core:core*2+sub;
 Scheduler sched(shape,p);std::vector<Record> out;
 for(U i=core;i<sched.GetTileCount();i+=AscendC::blockNum){auto c=sched.GetBlockCoord(i);out.emplace_back(c,sched.GetBlockShape(c));}
 return out;
}
int main(int argc,char** argv)
{
 if(argc!=9)return 2;
 optiling::WeightQuantMxSwatPlatformParam p{std::stoull(argv[1]),std::stoull(argv[2]),std::stoull(argv[3]),std::stoull(argv[4]),std::stoull(argv[5]),std::stoull(argv[6]),std::stoull(argv[7])};
#if MODEL_BUFFERS_ABI == 120
 auto envDouble=[](const char* name,double fallback){const char* x=std::getenv(name);return x?std::stod(x):fallback;};
 p.hbmBytesPerCycle=envDouble("PROBE_HBM_BYTES_PER_CYCLE",0.0);
 p.l2BytesPerCycle=envDouble("PROBE_L2_BYTES_PER_CYCLE",0.0);
 p.coreFreqGHz=envDouble("PROBE_CORE_FREQ_GHZ",1.65);
 p.vectorFreqGHz=envDouble("PROBE_VECTOR_FREQ_GHZ",1.65);
#endif
 std::ifstream input(argv[8]);need(input.good(),"input not readable");std::string line,tag,dtype,mode;U m,k,n,nz,bias,bm,bn,bk,kl,sk,q,u;
 while(std::getline(input,line)){
  if(line.empty() || line[0]=='#')continue;
  std::istringstream row(line);need(bool(row>>tag>>m>>k>>n>>dtype>>nz>>bias>>mode>>bm>>bn>>bk>>kl>>sk>>q),"invalid case line");
  u=0;row>>u;
#if MODEL_BUFFERS_ABI == 120
  optiling::WeightQuantMxSwatTilingSolver solver(q,true,u);
#else
  need(u==0 || u==q,"old ABI has no independent UB buffers");
  optiling::WeightQuantMxSwatTilingSolver solver(q,true);
#endif
  qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData t{};std::memset(&t,0,sizeof(t));std::string why;
  const auto yDtype=dtype=="fp16"?ge::DT_FLOAT16:ge::DT_BF16;
  bool ok;
  if(mode=="auto") {
   ok=solver.Solve(p,{m,n,k},32,bias,true,true,nz,yDtype,t,why);
  } else {
   ok=solver.Init(p,{m,n,k},why);
   solver.hasBias_=bias;solver.weightNz_=nz;solver.biasDataSize_=2;
#if MODEL_BUFFERS_ABI == 120
   if(ok)solver.InitDataflowModel();
#endif
   if(ok && mode=="manual") {
    need(bm%16==0 && bn%16==0,"configured M/N alignment invalid");
    solver.RebuildBasicBlock(bm,bn,bk);
    auto& r=solver.runInfo_;r.tileShapeKL1=kl;r.tileShapeScaleKL1=sk;
    ok=solver.FindBubSize(std::min(n,bn),std::min(k,kl),r.nBubSize,r.kBubSize)
       && solver.ValidateTilingResult();
   } else if(ok) {
    ok=solver.CalcBasicBlock(why);
    if(ok) {
     solver.OptimizeEdgeBasicBlock();solver.CalcTailBasicBlock();
     optiling::WeightQuantMxSwatTilingSolver::Candidate candidate;
     ok=solver.SelectResources(solver.GetGeometryWork(),candidate);
     if(ok){solver.runInfo_=candidate.info;solver.l1BufferNum_=candidate.buffers;
#if MODEL_BUFFERS_ABI == 120
       solver.ubBufferNum_=candidate.ubBuffers;
#endif
     }
    }
   }
   if(ok)solver.BuildTilingData(32,bias,true,true,nz,yDtype,t);
  }
  if(!ok){std::cerr<<tag<<": "<<why<<'\n';return 1;}
  need(solver.ValidateTilingResult(),"actual host validation failed");
#if MODEL_BUFFERS_ABI == 120
  const U ubBuffers=t.ubBufferNum?t.ubBufferNum:t.l1BufferNum;
  static_assert(sizeof(t)==120 && offsetof(decltype(t),ubBufferNum)==112);
#else
  const U ubBuffers=t.l1BufferNum;
  static_assert(sizeof(t)==112 && offsetof(decltype(t),weightCachePolicy)==108);
#endif
  need((t.l1BufferNum==2 || t.l1BufferNum==4) && (ubBuffers==2 || ubBuffers==4),"buffer count invalid");
  U ub=solver.GetBubSize(ubBuffers,t.nBubSize,t.kBubSize);
  U half=(t.l1BufferNum/2)*((U(t.baseM)+t.baseN)*((U(t.tileShapeKL1)+63)/64*64)+(bias?t.baseN*2UL:0))+
      (U(t.baseM)+t.baseN)*((U(t.tileShapeScaleKL1)+63)/64*64)/32;
  need(ub<=p.ubSize && half<=p.l1Size/2,"explicit UB/L1 check failed");
  const auto work=solver.GetGeometryWork();
  const auto score=solver.GetCandidateScore(work);
  optiling::WeightQuantMxSwatTilingSolver::Candidate candidate{solver.runInfo_,work,score,t.l1BufferNum,true};
#if MODEL_BUFFERS_ABI == 120
  candidate.ubBuffers=ubBuffers;
#endif
  std::cout<<std::setprecision(17);
  Shape shape{int64_t(m),int64_t(n),int64_t(k)};
  Scheduler::Params sp{t.baseM,t.baseN,t.mTailTile,t.nTailTile,t.mBaseTailSplitCnt,t.nBaseTailSplitCnt,t.mTailMain,t.nTailMain};
  AscendC::blockNum=t.usedCoreNum;
  std::cout<<"{\"tag\":\""<<tag<<"\",\"dtype\":\""<<dtype<<"\",\"nz\":"<<nz<<",\"bias\":"<<bias
    <<",\"shape_mkn\":["<<m<<','<<k<<','<<n<<"],\"valid\":true,\"resources\":{\"ub\":"<<ub
    <<",\"l1_half\":"<<half<<",\"l0a_db\":"<<U(t.baseM)*t.baseK*2
    <<",\"l0b_db\":"<<U(t.baseN)*t.baseK*2<<",\"l0c\":"<<U(t.baseM)*t.baseN*4<<"},\"tiling_words\":[";
  for(U j=0;j<sizeof(t)/4;++j){uint32_t word;std::memcpy(&word,reinterpret_cast<const char*>(&t)+4*j,4);if(j)std::cout<<',';std::cout<<word;}
  std::cout<<"],\"mode\":\""<<mode<<"\",\"work\":{"
   <<"\"usedCores\":"<<work.usedCores<<",\"lastRoundCores\":"<<work.lastRoundCores
   <<",\"maxTileCount\":"<<work.maxTileCount<<",\"maxWeightN\":"<<work.maxWeightN
   <<",\"totalWeightN\":"<<work.totalWeightN<<",\"maxActivationM\":"<<work.maxActivationM
   <<",\"totalActivationM\":"<<work.totalActivationM<<",\"maxMNArea\":"<<work.maxMNArea
   <<",\"totalMNArea\":"<<work.totalMNArea<<",\"maxL0OperandMN\":"<<work.maxL0OperandMN

   <<"},\"abi_bytes\":"<<sizeof(t)<<",\"ub_buffer_effective\":"<<ubBuffers<<",\"score\":{";
#if MODEL_BUFFERS_ABI == 120
  std::cout<<"\"cycles\":"<<score.cycles<<",\"bound\":"<<int(solver.model_.bound)
    <<",\"hbmBytesPerCycle\":"<<solver.model_.hbmBytesPerCycle
    <<",\"l2BytesPerCycle\":"<<solver.model_.l2BytesPerCycle
    <<",\"vectorElementsPerCycle\":"<<solver.model_.vectorElementsPerCycle<<',';
#else
  std::cout<<"\"prCycles\":"<<score.prCycles<<",\"dtCycles\":"<<score.dtCycles<<',';
#endif
  std::cout<<"\"commands\":"<<score.commands<<",\"pipelineCommands\":"<<solver.GetPipelineCommandCount(candidate)
    <<",\"inputsFitL2\":"<<(solver.InputsFitL2()?"true":"false")<<"},\"cores\":[";
  U area=0;std::vector<std::tuple<U,U,U,U>> rectangles;std::vector<U> boundaries{0,m};
  for(U core=0;core<t.usedCoreNum;++core){
   auto tiles=collect(shape,sp,core,-1);
   need(tiles==collect(shape,sp,core,0)&&tiles==collect(shape,sp,core,1),"AIC/AIV scheduler mismatch");
   if(core)std::cout<<',';std::cout<<"[";
   for(U j=0;j<tiles.size();++j){
    auto [c,s]=tiles[j];auto m0=std::get<0>(c),n0=std::get<1>(c),dm=std::get<0>(s),dn=std::get<1>(s);
    need(m0>=0&&n0>=0&&dm>0&&dn>0&&U(m0+dm)<=m&&U(n0+dn)<=n,"tile range invalid");
    need(std::get<2>(s)==int64_t(k),"K length mismatch");
    area+=U(dm)*U(dn);rectangles.emplace_back(m0,m0+dm,n0,n0+dn);boundaries.push_back(m0);boundaries.push_back(m0+dm);
    if(j)std::cout<<',';std::cout<<'['<<m0<<','<<n0<<','<<dm<<','<<dn<<']';
   }
   std::cout<<']';
  }
  need(area==m*n,"area mismatch");
  std::sort(boundaries.begin(),boundaries.end());boundaries.erase(std::unique(boundaries.begin(),boundaries.end()),boundaries.end());
  for(U j=0;j+1<boundaries.size();++j){
   std::vector<std::pair<U,U>> spans;
   for(auto [m0,m1,n0,n1]:rectangles)if(m0<=boundaries[j]&&m1>=boundaries[j+1])spans.emplace_back(n0,n1);
   std::sort(spans.begin(),spans.end());U end=0;
   for(auto [lo,hi]:spans){need(lo==end,"M/N overlap or gap");end=hi;}need(end==n,"N coverage incomplete");
  }
  std::cout<<"],\"scheduler_aic_aiv_equal\":true,\"exact_cover\":true}\n";
 }
 return input.eof()?0:2;
}
