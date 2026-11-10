// Task-local native HCCL selection; both AG and RS must be actual CCU-MS.
#include "hccl_tuner_plugin.h"
#include <cstdio>
#include <cstring>
static HcclResult Init(HcclComm,const hcclTunerCommInfo_t* x,const hcclTunerHostFunctions_t*) {
 return x && x->structSize==sizeof(*x)?HCCL_SUCCESS:HCCL_E_PARA;
}
static HcclResult Select(HcclComm,const hcclTunerCollInfo_t* x,hcclTunerAlgoEntry_t* rows,int n,int* matched) {
 if(!x || !rows || !matched || x->structSize!=sizeof(*x))return HCCL_E_PARA;
 *matched=0;
 const bool ag=x->collType==HCCL_CMD_ALLGATHER;
 const bool rs=x->collType==HCCL_CMD_REDUCE_SCATTER;
 if(!ag && !rs)return HCCL_SUCCESS;
 const char* desired=ag?"CcuMSAllGatherSoleMesh":"CcuMSReduceScatterSoleMesh";
 int hits=0;
 for(int i=0;i<n;++i) {
  if(rows[i].structSize!=sizeof(rows[i]))return HCCL_E_PARA;
  bool keep=rows[i].algName && std::strcmp(rows[i].algName,desired)==0;
  std::fprintf(stderr,"WHOLE_MS_CANDIDATE op=%s algo=%s keep=%d\n",ag?"AG":"RS",rows[i].algName,keep);
  rows[i].cost=keep?0.f:-1.f;hits+=keep;
 }
 *matched=1;
 std::fprintf(stderr,"WHOLE_MS_SELECT op=%s bytes=%zu hits=%d\n",ag?"AG":"RS",x->nBytes,hits);
 return hits?HCCL_SUCCESS:HCCL_E_PARA;
}
extern "C" {hcclTunerFuncs_v1_t hcclTunerPlugin_v1={Init,Select,sizeof(hcclTunerFuncs_v1_t)};}
