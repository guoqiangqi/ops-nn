// Scoped tuner for the independent MegaKDA ReduceScatter comparison.
#include "hccl_tuner_plugin.h"

#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace {
constexpr const char* kAlgorithm = "CcuMSReduceScatterSoleMesh";

struct Scope {
    uint64_t expectedBytes;
    uint64_t calls = 0;
    uint64_t allowed = 0;
    uint64_t rejected = 0;
};

std::mutex scopeMutex;
std::unordered_map<HcclComm, Scope> scopes;

HcclResult Init(HcclComm, const hcclTunerCommInfo_t* info, const hcclTunerHostFunctions_t*)
{
    return info && info->structSize == sizeof(*info) ? HCCL_SUCCESS : HCCL_E_PARA;
}

HcclResult Select(HcclComm comm, const hcclTunerCollInfo_t* info, hcclTunerAlgoEntry_t* rows,
                  int count, int* matched)
{
    if (!matched) return HCCL_E_PARA;
    *matched = 0;
    std::lock_guard<std::mutex> lock(scopeMutex);
    auto entry = scopes.find(comm);
    if (entry == scopes.end()) return HCCL_SUCCESS;
    auto& scope = entry->second;
    if (!info || info->structSize != sizeof(*info)) {
        ++scope.calls;
        ++scope.rejected;
        return HCCL_E_PARA;
    }
    if (info->collType != HCCL_CMD_REDUCE_SCATTER) return HCCL_SUCCESS;

    *matched = 1;
    ++scope.calls;
    bool valid = info->nBytes == scope.expectedBytes && info->dataType == HCCL_DATA_TYPE_BFP16;
    int hits = 0;
    if (rows && count > 0 && valid) {
        for (int i = 0; i < count; ++i) {
            if (rows[i].structSize != sizeof(rows[i])) {
                valid = false;
                break;
            }
            if (rows[i].algName && std::strcmp(rows[i].algName, kAlgorithm) == 0) ++hits;
        }
    }
    if (!valid || !hits) {
        ++scope.rejected;
        std::fprintf(stderr, "MEGAKDA_RS_TUNER reject bytes=%zu expected=%llu hits=%d\n",
                     info->nBytes, static_cast<unsigned long long>(scope.expectedBytes), hits);
        return HCCL_E_PARA;
    }
    for (int i = 0; i < count; ++i) {
        rows[i].cost = rows[i].algName && std::strcmp(rows[i].algName, kAlgorithm) == 0 ? 0.f : -1.f;
    }
    ++scope.allowed;
    return HCCL_SUCCESS;
}
}  // namespace

extern "C" {
int megakda_rs_tuner_require_comm(HcclComm comm, uint64_t expectedBytes)
{
    if (!comm || !expectedBytes) return -1;
    try {
        std::lock_guard<std::mutex> lock(scopeMutex);
        return scopes.emplace(comm, Scope{expectedBytes}).second ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

int megakda_rs_tuner_snapshot(HcclComm comm, uint64_t* values, uint32_t count)
{
    if (!values || count != 4) return -1;
    std::lock_guard<std::mutex> lock(scopeMutex);
    const auto entry = scopes.find(comm);
    if (entry == scopes.end()) return -1;
    const auto& scope = entry->second;
    values[0] = scope.expectedBytes;
    values[1] = scope.calls;
    values[2] = scope.allowed;
    values[3] = scope.rejected;
    return 0;
}

int megakda_rs_tuner_release_comm(HcclComm comm)
{
    std::lock_guard<std::mutex> lock(scopeMutex);
    return scopes.erase(comm) == 1 ? 0 : -1;
}

hcclTunerFuncs_v1_t hcclTunerPlugin_v1 = {Init, Select, sizeof(hcclTunerFuncs_v1_t)};
}
