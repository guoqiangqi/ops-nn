// CPU-only policy regression using the real packaged tuner ABI.
#include "hccl_tuner_plugin.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
extern "C" int mc2_tuner_require_comm(HcclComm);
extern "C" int mc2_tuner_release_comm(HcclComm);
int main() {
    HcclComm comm = reinterpret_cast<HcclComm>(static_cast<uintptr_t>(1));
    hcclTunerCollInfo_t info{};
    info.structSize=sizeof(info); info.collType=HCCL_CMD_ALLGATHER; info.nBytes=24;
    hcclTunerAlgoEntry_t rows[2]{};
    for (auto& row:rows) { row.structSize=sizeof(row); row.cost=1.25f; }
    rows[0].algName="AicpuAllGatherSoleMesh";
    int matched=9;
    assert(hcclTunerPlugin_v1.getCollInfo(comm,&info,rows,1,&matched)==HCCL_SUCCESS);
    assert(matched==0 && rows[0].cost==1.25f);
    assert(mc2_tuner_require_comm(comm)==0);
    assert(mc2_tuner_require_comm(comm)==0);
    matched=9;
    assert(hcclTunerPlugin_v1.getCollInfo(comm,&info,rows,1,&matched)==HCCL_SUCCESS);
    assert(matched==0 && rows[0].cost==1.25f); // small AG on the target RS group
    info.collType=HCCL_CMD_REDUCE_SCATTER;
    rows[0].algName="AicpuReduceScatterSoleMesh";
    assert(hcclTunerPlugin_v1.getCollInfo(comm,&info,rows,1,&matched)!=HCCL_SUCCESS);
    assert(matched==1);
    rows[1].algName="CcuMSReduceScatterSoleMesh";
    assert(hcclTunerPlugin_v1.getCollInfo(comm,&info,rows,2,&matched)==HCCL_SUCCESS);
    assert(matched==1 && rows[0].cost<0 && rows[1].cost==0);
    assert(mc2_tuner_release_comm(comm)==0);
    assert(hcclTunerPlugin_v1.getCollInfo(comm,&info,rows,1,&matched)!=HCCL_SUCCESS);
    assert(mc2_tuner_release_comm(comm)==0);
    rows[0].cost=1.25f;
    assert(hcclTunerPlugin_v1.getCollInfo(comm,&info,rows,1,&matched)==HCCL_SUCCESS);
    assert(matched==0 && rows[0].cost==1.25f);
    assert(mc2_tuner_release_comm(comm)!=0);
    std::puts("TUNER_SCOPE_POLICY_PASSED");
}
