#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.h"
struct Case { std::string tag; uint64_t m,k,n; std::string dtype; bool nz,bias; };
int main(int argc,char** argv) {
 if(argc!=2)return 2;
 std::ifstream f(argv[1]);if(!f)return 3;
 std::vector<Case> cases;std::string line;
 while(std::getline(f,line)){Case c{};std::istringstream row(line);if(!(row>>c.tag>>c.m>>c.k>>c.n>>c.dtype>>c.nz>>c.bias))return 4;cases.push_back(c);}
 optiling::WeightQuantMxSwatPlatformParam platform{32,248UL*1024,512UL*1024,64UL*1024,64UL*1024,256UL*1024};
 platform.l2Size=128UL*1024*1024;platform.hbmBytesPerCycle=992;platform.l2BytesPerCycle=3200;
 uint64_t checksum=0;std::string reason;
 auto solve=[&](const Case& c){
  optiling::WeightQuantMxSwatTilingSolver solver;
  qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData result{};
  if(!solver.Solve(platform,{c.m,c.n,c.k},32,c.bias,true,true,c.nz,c.dtype=="fp16"?ge::DT_FLOAT16:ge::DT_BF16,result,reason)){std::cerr<<c.tag<<":"<<reason;std::exit(1);}
  checksum+=result.baseM+result.baseN+result.baseK+result.tileShapeKL1+result.tileShapeScaleKL1+result.weightCachePolicy;
 };
 for(size_t i=0;i<std::min(cases.size(),size_t(64));++i)solve(cases[i]);
 std::vector<double> times;times.reserve(cases.size());
 for(const auto& c:cases){auto start=std::chrono::steady_clock::now();solve(c);times.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count());}
 double total=0;for(auto t:times)total+=t;
 std::cout<<std::setprecision(17)<<"{\"total_us\":"<<total<<",\"checksum\":"<<checksum<<",\"times_us\":[";
 for(size_t i=0;i<times.size();++i){if(i)std::cout<<',';std::cout<<times[i];}std::cout<<"]}\n";
}
