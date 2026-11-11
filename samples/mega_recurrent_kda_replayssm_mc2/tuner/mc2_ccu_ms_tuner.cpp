// Prefer CCU-MS when available; require it only for registered MC2 RS groups.
#include "hccl_tuner_plugin.h"
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace {
std::mutex scopeMutex;
std::unordered_map<HcclComm, unsigned> requiredComms;

bool RequiresMS(HcclComm comm) {
    std::lock_guard<std::mutex> lock(scopeMutex);
    return requiredComms.find(comm) != requiredComms.end();
}

HcclResult Init(HcclComm, const hcclTunerCommInfo_t* info,
                const hcclTunerHostFunctions_t*) {
    return info && info->structSize == sizeof(*info) ? HCCL_SUCCESS : HCCL_E_PARA;
}

HcclResult Select(HcclComm comm, const hcclTunerCollInfo_t* info,
                  hcclTunerAlgoEntry_t* rows, int count, int* matched) {
    if (!info || !rows || !matched || count < 0 || info->structSize != sizeof(*info))
        return HCCL_E_PARA;
    *matched = 0;
    const bool ag = info->collType == HCCL_CMD_ALLGATHER;
    const bool rs = info->collType == HCCL_CMD_REDUCE_SCATTER;
    if (!ag && !rs) return HCCL_SUCCESS;
    const bool scoped = RequiresMS(comm);
    const bool strict = rs && scoped;
    const char* desired = ag ? "CcuMSAllGatherSoleMesh" : "CcuMSReduceScatterSoleMesh";
    int hits = 0;
    for (int i = 0; i < count; ++i) {
        if (rows[i].structSize != sizeof(rows[i])) return HCCL_E_PARA;
        hits += rows[i].algName && std::strcmp(rows[i].algName, desired) == 0;
    }
    // Do not disable the fallback algorithms before discovering whether a
    // CCU-MS candidate exists. Auxiliary AGs commonly have only AICPU entries.
    if (!hits) {
        std::fprintf(stderr, "MC2_MS_SELECT op=%s bytes=%zu hits=0 strict=%d scoped=%d action=%s\n",
                     ag ? "AG" : "RS", info->nBytes, strict, scoped, strict ? "reject" : "default");
        if (strict) { *matched = 1; return HCCL_E_PARA; }
        return HCCL_SUCCESS;
    }
    for (int i = 0; i < count; ++i) {
        const bool preferred = rows[i].algName && std::strcmp(rows[i].algName, desired) == 0;
        if (preferred) rows[i].cost = 0.f;
        else if (strict) rows[i].cost = -1.f;
    }
    *matched = 1;
    std::fprintf(stderr, "MC2_MS_SELECT op=%s bytes=%zu hits=%d strict=%d scoped=%d action=prefer\n",
                 ag ? "AG" : "RS", info->nBytes, hits, strict, scoped);
    return HCCL_SUCCESS;
}
} // namespace

extern "C" {
int mc2_tuner_require_comm(HcclComm comm) {
    if (!comm) return -1;
    try { std::lock_guard<std::mutex> lock(scopeMutex); ++requiredComms[comm]; }
    catch (...) { return -1; }
    return 0;
}
int mc2_tuner_release_comm(HcclComm comm) {
    std::lock_guard<std::mutex> lock(scopeMutex);
    auto entry = requiredComms.find(comm);
    if (entry == requiredComms.end()) return -1;
    if (--entry->second == 0) requiredComms.erase(entry);
    return 0;
}
hcclTunerFuncs_v1_t hcclTunerPlugin_v1 = {Init, Select, sizeof(hcclTunerFuncs_v1_t)};
}
