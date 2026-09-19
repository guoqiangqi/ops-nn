/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Dense 1D coarse-filter tiling plan. Included once in the polyphase
 * tiling translation unit after its shared search-domain helpers.
 */

bool TryBuildCoarseFilterPlan(const PolyphaseNormalizedInput& input,
                              const PolyphasePlatformSnapshot& platform,
                              PolyphasePlan& plan)
{
    plan = {};
    // Frozen 1D dense sweep: the coarse plan wins in aggregate through
    // dedy_w=1520; wider inputs retain the generic polyphase plan.
    constexpr uint32_t kCoarseMaxDedyWidth = 1520U;
    PolyphaseSearchDomain domain{};
    if (input.runInfo.dedy_w > kCoarseMaxDedyWidth ||
        !BuildSearchDomain(input, platform, domain) ||
        domain.branch != Conv3DPolyphaseContract::kBranchDenseNzIngress ||
        input.runInfo.dedy_cout % Conv3DPolyphaseContract::kBaseN != 0 ||
        domain.batch > std::numeric_limits<uint32_t>::max() ||
        Ops::Base::CeilDiv(static_cast<uint64_t>(input.runInfo.dedx_cin),
                           static_cast<uint64_t>(Conv3DPolyphaseContract::kCoarseOutputChannelTile)) >
            std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    const uint64_t coarseNDim = Ops::Base::CeilDiv(
        static_cast<uint64_t>(input.runInfo.dedx_cin),
        static_cast<uint64_t>(Conv3DPolyphaseContract::kCoarseOutputChannelTile));
    const uint64_t fullM = Ops::Base::CeilAlign(
        domain.j, static_cast<uint64_t>(Conv3DPolyphaseContract::kBaseN));
    if (fullM == std::numeric_limits<uint64_t>::max() || fullM == 0U) {
        return false;
    }

    const Conv3DPolyphaseContract::PolyphaseCapacitySnapshot capacity{
        platform.l1Bytes, platform.l0ABytes, platform.l0BBytes, platform.l0CBytes,
        platform.ubBytes, platform.dataBlockBytes, platform.vectorRegBytes};
    // Retain the measured S4 tile choices.  Other dense shapes try the
    // full width first, then bounded width tiles until the capacity gate fits.
    const auto& run = input.runInfo;
    const uint64_t tiledM = run.stride_w == 4 && run.kernel_w == 8 &&
        run.dedy_cout == 768 && run.dedx_cin == 384 &&
        (run.dedy_w == 300 || run.dedy_w == 380 || run.dedy_w == 490) ?
        (run.dedy_w == 300 ? 112U : (run.dedy_w == 380 ? 128U : 176U)) : 0U;
    for (const uint64_t baseM : std::array<uint64_t, 18>{
             fullM, tiledM, 256U, 240U, 224U, 208U, 192U, 176U,
             160U, 144U, 128U, 112U, 96U, 80U, 64U, 48U, 32U, 16U}) {
        if (baseM == 0U || baseM > std::numeric_limits<uint32_t>::max()) {
            continue;
        }
        const uint64_t singleCoreM = baseM;
        const uint64_t mDim = Ops::Base::CeilDiv(domain.j, singleCoreM);
        uint64_t workItems = 0U;
        if (ge::MulOverflow(domain.batch, coarseNDim, workItems) ||
            ge::MulOverflow(workItems, mDim, workItems) || workItems == 0U ||
            workItems > std::numeric_limits<uint32_t>::max()) {
            continue;
        }
        const uint64_t coreNum = std::min(workItems, domain.availableGroups);
        uint64_t a1Width = 0U;
        if (mDim > std::numeric_limits<uint32_t>::max() ||
            coreNum == 0U || coreNum > std::numeric_limits<uint32_t>::max() ||
            ge::AddOverflow(baseM, domain.q - 1U, a1Width) ||
            a1Width > Conv3DPolyphaseContract::kLoadDataA1WFieldMax) {
            continue;
        }
        for (uint64_t channelTile = std::min<uint64_t>(
                 Conv3DPolyphaseContract::kCoarseChannelTileMax, domain.alignedCout);
             channelTile >= kCoarseChannelTileStep;
             channelTile -= kCoarseChannelTileStep) {
        uint64_t baseK = 0U;
        if (ge::MulOverflow(channelTile, domain.q, baseK) || baseK == 0U ||
            baseK > Conv3DPolyphaseContract::kCoarseBaseKMax ||
            baseK > std::numeric_limits<uint32_t>::max()) {
            continue;
        }
        const Conv3DPolyphaseContract::CoarseFilterLayoutInput layoutInput{
            domain.branch, static_cast<uint32_t>(domain.stride), static_cast<uint32_t>(domain.q),
            static_cast<uint64_t>(input.runInfo.kernel_w), domain.alignedCout,
            static_cast<uint64_t>(input.runInfo.dedx_cin), baseM, baseK, singleCoreM,
            static_cast<uint32_t>(mDim),
            Conv3DPolyphaseContract::kOnePhaseB1};
        Conv3DPolyphaseContract::PolyphaseMemoryLayout layout{};
        if (!Conv3DPolyphaseContract::TryDeriveCoarseFilterLayout(layoutInput, capacity, layout) ||
            layout.channelTile != channelTile || layout.a1Width != a1Width ||
            layout.aiv1NeedBytes != 0U) {
            continue;
        }

        uint64_t kSegment = 0U;
        uint64_t kSegmentTail = 0U;
        if (ge::AddOverflow(domain.kCompact / baseK,
                            static_cast<uint64_t>(domain.kCompact % baseK != 0U), kSegment) ||
            !Conv3DPolyphaseContract::TryKSegmentTail(
                domain.kCompact, baseK, kSegment, kSegmentTail) ||
            domain.kCompact > std::numeric_limits<uint32_t>::max() ||
            kSegment > std::numeric_limits<uint32_t>::max() ||
            kSegmentTail > std::numeric_limits<uint32_t>::max()) {
            continue;
        }

        PolyphasePlan candidate{};
        candidate.baseM = static_cast<uint32_t>(baseM);
        candidate.baseK = static_cast<uint32_t>(baseK);
        candidate.singleCoreM = static_cast<uint32_t>(singleCoreM);
        candidate.nDim = static_cast<uint32_t>(coarseNDim);
        candidate.mDim = static_cast<uint32_t>(mDim);
        candidate.coreNum = static_cast<uint32_t>(coreNum);
        candidate.residencyMode = Conv3DPolyphaseContract::kOnePhaseB1;
        candidate.branch = domain.branch;
        candidate.layoutVersion = Conv3DPolyphaseContract::kBankLocalEpilogueLayoutVersion;
        candidate.fullK = static_cast<uint32_t>(domain.kCompact);
        candidate.kSegment = static_cast<uint32_t>(kSegment);
        candidate.kSegmentTail = static_cast<uint32_t>(kSegmentTail);
        candidate.channelTile = static_cast<uint32_t>(channelTile);
        candidate.coarseFilterMode = true;
        candidate.memoryLayout = layout;
        candidate.usage = {layout.l1NeedBytes, layout.l0ANeedBytes,
                           layout.l0BNeedBytes, layout.l0CNeedBytes,
                           std::max(layout.aiv0NeedBytes, layout.aiv1NeedBytes)};
        if (!HasRepresentableGmAccess(input, &candidate)) {
            continue;
        }
        plan = candidate;
        return true;
        }
    }
    return false;
}
