/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#ifndef MUON_BMM_SCALE_ADD_CUBE_COMPUTE_H_
#define MUON_BMM_SCALE_ADD_CUBE_COMPUTE_H_

#include "kernel_operator.h"
#include "muon_bmm_scale_add_block.h"
#include "muon_bmm_scale_add_cube_compute_tools.h"
#include "muon_bmm_scale_add_tiling_data.h"

namespace MuonBmmScaleAdd::Arch35 {

class MuonBmmScaleAddCubeCompute {
public:
    using Bf16 = bfloat16_t;

    __aicore__ inline void Init(__gm__ Bf16* x1, __gm__ Bf16* x2, const MuonBmmScaleAddTilingData* tiling)
    {
        x1Gm_.SetGlobalBuffer(x1);
        x2Gm_.SetGlobalBuffer(x2);
        tiling_ = tiling;
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1_FREE_EVENT);
        for (uint32_t i = 0; i < 2; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0_FREE_EVENT + i);
        }
    }

    __aicore__ inline void Compute(const MuonBmmScaleAddTask& task)
    {
        bool firstK = true;
        uint32_t kOffset = 0;
        while (kOffset < tiling_->k) {
            const uint32_t kSize = Min(tiling_->kL1Tile, tiling_->k - kOffset);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1_FREE_EVENT);
            CopyGmToL1(task, kOffset, kSize, 0);

            uint32_t l0Offset = 0;
            while (l0Offset < kSize) {
                const uint32_t l0K = Min(tiling_->kL0Tile, kSize - l0Offset);
                const uint32_t l0Stage = (l0Offset / tiling_->kL0Tile) & 1U;
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0_FREE_EVENT + l0Stage);
                LoadL1ToL0(task, 0, l0Stage, l0Offset, l0K);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(MTE1_M_EVENT);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(MTE1_M_EVENT);
                MuonCubeTileParams params;
                params.mSize = task.mSize;
                params.nSize = task.nSize;
                params.kSize = l0K;
                params.firstK = firstK;
                params.lastK = (kOffset + l0Offset + l0K >= tiling_->k);
                MuonMmad(cL0_, aL0_[l0Stage * L0A_STAGE_ELEM], bL0_[l0Stage * L0B_STAGE_ELEM], params);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0_FREE_EVENT + l0Stage);
                firstK = false;
                l0Offset += l0K;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1_FREE_EVENT);
            kOffset += kSize;
        }
        FixpipeToAiv(task);
    }

    __aicore__ inline void End()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1_FREE_EVENT);
        for (uint32_t i = 0; i < 2; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0_FREE_EVENT + i);
        }
    }

private:
    __aicore__ inline uint32_t Min(uint64_t lhs, uint64_t rhs) const
    {
        return static_cast<uint32_t>(lhs < rhs ? lhs : rhs);
    }

    __aicore__ inline void CopyGmToL1(const MuonBmmScaleAddTask& task, uint32_t kOffset, uint32_t kSize, uint32_t stage)
    {
        const uint32_t mAlign = Ops::Base::CeilAlign(task.mSize, 16U);
        auto aL1 = aL1_[stage * A_STAGE_ELEM];
        auto bL1 = bL1_[stage * B_STAGE_ELEM];
        AscendC::Nd2NzParams aParams;
        aParams.ndNum = 1;
        aParams.nValue = task.mSize;
        aParams.dValue = kSize;
        aParams.srcNdMatrixStride = 0;
        aParams.srcDValue = tiling_->k;
        aParams.dstNzC0Stride = mAlign;
        aParams.dstNzNStride = 1;
        aParams.dstNzMatrixStride = 0;
        AscendC::DataCopy(aL1, x1Gm_[task.x1Base + kOffset], aParams);

        AscendC::Nd2NzParams bParams;
        bParams.ndNum = 1;
        bParams.nValue = kSize;
        bParams.dValue = task.nSize;
        bParams.srcNdMatrixStride = 0;
        bParams.srcDValue = tiling_->n;
        bParams.dstNzC0Stride = Ops::Base::CeilAlign(kSize, 16U);
        bParams.dstNzNStride = 1;
        bParams.dstNzMatrixStride = 0;
        AscendC::DataCopy(bL1, x2Gm_[task.x2Base + static_cast<uint64_t>(kOffset) * tiling_->n], bParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
    }

    __aicore__ inline void LoadL1ToL0(const MuonBmmScaleAddTask& task, uint32_t l1Stage, uint32_t l0Stage,
                                      uint32_t kOffset, uint32_t kSize)
    {
        AscendC::LoadData2DParamsV2 aParams;
        aParams.mStartPosition = 0;
        aParams.kStartPosition = 0;
        aParams.mStep = Ops::Base::CeilAlign(task.mSize, 16U) / 16U;
        aParams.kStep = Ops::Base::CeilAlign(kSize, 16U) / 16U;
        aParams.srcStride = Ops::Base::CeilAlign(task.mSize, 16U) / 16U;
        aParams.dstStride = Ops::Base::CeilAlign(task.mSize, 16U) / 16U;
        aParams.ifTranspose = false;
        AscendC::LoadData(aL0_[l0Stage * L0A_STAGE_ELEM],
                          aL1_[l1Stage * A_STAGE_ELEM + kOffset * Ops::Base::CeilAlign(task.mSize, 16U)], aParams);

        AscendC::LoadData2DParamsV2 bParams;
        bParams.mStartPosition = 0;
        bParams.kStartPosition = 0;
        bParams.mStep = Ops::Base::CeilAlign(kSize, 16U) / 16U;
        bParams.kStep = Ops::Base::CeilAlign(task.nSize, 16U) / 16U;
        bParams.srcStride = Ops::Base::CeilAlign(kSize, 16U) / 16U;
        bParams.dstStride = Ops::Base::CeilAlign(task.nSize, 16U) / 16U;
        bParams.ifTranspose = true;
        AscendC::LoadData(bL0_[l0Stage * L0B_STAGE_ELEM],
                          bL1_[l1Stage * B_STAGE_ELEM + kOffset * Ops::Base::CeilAlign(task.nSize, 16U)], bParams);
    }

    __aicore__ inline void FixpipeToAiv(const MuonBmmScaleAddTask& task)
    {
        // dualDstCtl routes the two M halves to the paired AIVs.  Each AIV
        // receives at most ceil(256 / 2) * 256 FP32 values = 128 KiB.
        MuonFixpipe(aivAcc_, cL0_, task.mSize, task.nSize);
    }

    static constexpr uint32_t L1_FREE_EVENT = 2;
    static constexpr uint32_t L0_FREE_EVENT = 3;
    static constexpr uint32_t MTE1_M_EVENT = 0;
    static constexpr uint32_t MTE2_MTE1_EVENT = 1;
    static constexpr uint32_t A_STAGE_ELEM = 256 * 128;
    static constexpr uint32_t B_STAGE_ELEM = 128 * 256;
    static constexpr uint32_t L0A_STAGE_ELEM = 256 * 64;
    static constexpr uint32_t L0B_STAGE_ELEM = 64 * 256;

    static_assert((A_STAGE_ELEM + B_STAGE_ELEM) * sizeof(Bf16) <= 512 * 1024, "L1 A/B tile exceeds 512 KiB");
    static_assert(2 * L0A_STAGE_ELEM * sizeof(Bf16) <= 64 * 1024, "L0A ping-pong exceeds 64 KiB");
    static_assert(2 * L0B_STAGE_ELEM * sizeof(Bf16) <= 64 * 1024, "L0B ping-pong exceeds 64 KiB");
    static_assert(256 * 256 * sizeof(float) <= 256 * 1024, "L0C tile exceeds 256 KiB");

    const MuonBmmScaleAddTilingData* tiling_{nullptr};
    AscendC::GlobalTensor<Bf16> x1Gm_;
    AscendC::GlobalTensor<Bf16> x2Gm_;
    AscendC::LocalTensor<Bf16> aL1_{AscendC::TPosition::A1, 0, A_STAGE_ELEM * sizeof(Bf16)};
    AscendC::LocalTensor<Bf16> bL1_{AscendC::TPosition::B1, 0, B_STAGE_ELEM * sizeof(Bf16)};
    AscendC::LocalTensor<Bf16> aL0_{AscendC::TPosition::A2, 0, 2 * L0A_STAGE_ELEM * sizeof(Bf16)};
    AscendC::LocalTensor<Bf16> bL0_{AscendC::TPosition::B2, 0, 2 * L0B_STAGE_ELEM * sizeof(Bf16)};
    AscendC::LocalTensor<float> cL0_{AscendC::TPosition::CO1, 0, 256 * 256 * sizeof(float)};
    AscendC::LocalTensor<float> aivAcc_{AscendC::TPosition::VECIN, 0, 128 * 256 * sizeof(float)};
};

} // namespace MuonBmmScaleAdd::Arch35

#endif // MUON_BMM_SCALE_ADD_CUBE_COMPUTE_H_
