/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Host tiling contract for MuonBmmScaleAdd.
 */
#ifndef MUON_BMM_SCALE_ADD_TILING_H
#define MUON_BMM_SCALE_ADD_TILING_H

#include <cstddef>
#include <cstdint>

#include "exe_graph/runtime/tiling_context.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "graph/ge_error_codes.h"
#include "op_host/tiling_base.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../../op_kernel/arch35/muon_bmm_scale_add_tiling_data.h"

namespace optiling {
namespace muon_bmm_scale_add {

constexpr size_t X1_INDEX = 0;
constexpr size_t X2_INDEX = 1;
constexpr size_t BIAS_INDEX = 2;
constexpr size_t Y_INDEX = 0;

constexpr size_t ALPHA_ATTR_INDEX = 0;
constexpr size_t BETA_ATTR_INDEX = 1;

constexpr uint32_t EXPECTED_RANK = 3;
constexpr uint32_t BATCH_DIM = 0;
constexpr uint32_t M_DIM = 1;
constexpr uint32_t X1_K_DIM = 2;
constexpr uint32_t X2_K_DIM = 1;
constexpr uint32_t N_DIM = 2;

constexpr uint32_t N_TILE = 256;
constexpr uint32_t K_L1_TILE = 128;
constexpr uint32_t K_L0_TILE = 64;
constexpr uint32_t M_TILE_MAX = 256;
constexpr uint32_t M_TILE_ALIGN = 2;
constexpr uint32_t MIN_M_TILE = 2;
constexpr uint32_t L0A_BUF_NUM = 2;
constexpr uint32_t L0B_BUF_NUM = 2;
constexpr uint32_t EPILOGUE_BUF_NUM = 1;
constexpr uint32_t BATCH_SPLIT = 1;
constexpr uint64_t WORKSPACE_SIZE = 0;
constexpr uint64_t AIV_LOCAL_SIZE = 256ULL * 1024ULL;

// Resource requirements for the fixed V1 tile contract.  Values are bytes.
constexpr uint64_t L1_A_REQUIRED = static_cast<uint64_t>(M_TILE_MAX) * K_L1_TILE * sizeof(uint16_t);
constexpr uint64_t L1_B_REQUIRED = static_cast<uint64_t>(K_L1_TILE) * N_TILE * sizeof(uint16_t);
constexpr uint64_t L1_REQUIRED = L1_A_REQUIRED + L1_B_REQUIRED;
constexpr uint64_t L0A_REQUIRED = static_cast<uint64_t>(L0A_BUF_NUM) * M_TILE_MAX * K_L0_TILE * sizeof(uint16_t);
constexpr uint64_t L0B_REQUIRED = static_cast<uint64_t>(L0B_BUF_NUM) * K_L0_TILE * N_TILE * sizeof(uint16_t);
constexpr uint64_t L0C_REQUIRED = static_cast<uint64_t>(M_TILE_MAX) * N_TILE * sizeof(float);
constexpr uint64_t AIV_REQUIRED = AIV_LOCAL_SIZE;

struct MuonBmmScaleAddCompileInfo {
    platform_ascendc::SocVersion socVersion{};
    NpuArch npuArch{};
    uint32_t aicNum{0};
    uint32_t aivNum{0};
    uint64_t ubSize{0};
    uint64_t l1Size{0};
    uint64_t l0ASize{0};
    uint64_t l0BSize{0};
    uint64_t l0CSize{0};
    // AIV local storage is a Phase-0 contract, not an alias for UB size.
    uint64_t aivLocalSize{AIV_LOCAL_SIZE};
    bool supportBf16Mmad{false};
    bool supportL0cToAiv{false};
    bool supportMixAic1To2{false};
};

struct MuonBmmScaleAddAswCoord {
    uint64_t mIndex{0};
    uint64_t nIndex{0};
};

bool CheckedAdd(uint64_t lhs, uint64_t rhs, uint64_t& result);
bool CheckedMul(uint64_t lhs, uint64_t rhs, uint64_t& result);
uint32_t GetAswWindowLen(uint32_t coreNum);
bool DecodeAsw(uint64_t innerIndex, uint32_t mBlockNum, uint32_t nBlockNum, uint32_t aswWindowLen,
               MuonBmmScaleAddAswCoord& coord);

class MuonBmmScaleAddTiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit MuonBmmScaleAddTiling(gert::TilingContext* context) : Ops::NN::Optiling::TilingBaseClass(context) {}

protected:
    bool IsCapable() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    void DumpTilingInfo() override;

private:
    ge::graphStatus ReadTensorInfo();
    ge::graphStatus ReadAttrs();
    ge::graphStatus CheckTensorInfo();
    ge::graphStatus CalculateMBlock();
    ge::graphStatus CalculateTaskInfo();
    ge::graphStatus CalculateAsw();

    MuonBmmScaleAddCompileInfo compileInfo_{};
    MuonBmmScaleAddTilingData tilingData_{};
    float alpha_{0.0F};
    float beta_{1.0F};
    bool needBetaMul_{false};
    uint64_t batch_{0};
    uint64_t m_{0};
    uint64_t n_{0};
    uint64_t k_{0};
    uint64_t taskNum_{0};
    uint32_t mTile_{0};
    uint32_t mBlockNum_{0};
    uint32_t nBlockNum_{0};
    uint32_t activeCoreNum_{0};
    uint32_t roundNum_{0};
    uint32_t aswWindowLen_{0};
};

ge::graphStatus TilingPrepareForMuonBmmScaleAdd(gert::TilingParseContext* context);
ge::graphStatus TilingForMuonBmmScaleAdd(gert::TilingContext* context);

} // namespace muon_bmm_scale_add
} // namespace optiling

#endif // MUON_BMM_SCALE_ADD_TILING_H
