double AdaptiveSlidingWindowTiling::GetBalanceRate(uint64_t baseM, uint64_t baseN) const
{
    // 采用何种负载均衡率计算方法待定
    // 方法一：粗略计算，会放大尾块的影响
    uint64_t singleCoreMaxRound = MathUtil::CeilDivision(MathUtil::CeilDivision(inputParams_.mSize, baseM) *
                                                             MathUtil::CeilDivision(inputParams_.nSize, baseN),
                                                         aicoreParams_.aicNum);
    return static_cast<double>(inputParams_.mSize) * inputParams_.nSize / aicoreParams_.aicNum /
           (static_cast<double>(singleCoreMaxRound) * baseM * baseN);
}


void AdaptiveSlidingWindowTiling::FormulateBasicBlock()
{
    uint64_t singleCoreMaxRound = MathUtil::CeilDivision(MathUtil::CeilDivision(inputParams_.mSize, adaptiveWin_.baseM) *
                                                             MathUtil::CeilDivision(inputParams_.nSize, adaptiveWin_.baseN),
                                                         aicoreParams_.aicNum);
    if (singleCoreMaxRound <= 1) {
        return;
    }
    // 芯片能力
    const double hbmBw = 1.6;
    const double l2Bw = 5.2;
    // 这里的单核算力是性能建模式子中的单核算力（不是实际的），化简后的分母 T/C
    const double singleCubeCoreComputePower = 13.2;
    // 全量化中，mte2 还需要传量化的数据，性能建模需要缩放，目前这里先写死为 mx 的
    // const double mxQuantScaling = 32.0 / 33.0;
    const double balanceRateEdge = 0.9;

    // M, N 为內轴时，128B 对齐
    uint64_t baseMAlignUnit =
        inputParams_.transA ? GetShapeWithDataType(L2_ALIGN_SIZE, inputParams_.aDtype) : CUBE_BLOCK;
    uint64_t baseNAlignUnit =
        inputParams_.transB ? CUBE_BLOCK : GetShapeWithDataType(L2_ALIGN_SIZE, inputParams_.bDtype);
    uint64_t maxBaseM = GetMaxBaseBlockWithLimit(inputParams_.mSize, baseMAlignUnit, compileInfo_.l0aSize, false);
    uint64_t maxBaseN =
        GetMaxBaseBlockWithLimit(inputParams_.nSize, baseNAlignUnit, compileInfo_.l0bSize, inputParams_.hasBias);

    double totalComputePower = singleCubeCoreComputePower * aicoreParams_.aicNum;
    double cubeBoundEdge =
        (l2Bw / totalComputePower) +
                          (1UL - l2Bw / hbmBw) * (static_cast<double>(inputParams_.mSize) + inputParams_.nSize) /
                              (static_cast<double>(inputParams_.mSize) * inputParams_.nSize);

    // adaptiveWin_.baseM = std::min(maxBaseM, BASIC_BLOCK_SIZE_256);
    // adaptiveWin_.baseN =
    //     std::min(maxBaseN, ops::FloorAlign(compileInfo_.l0cSize / DATA_SIZE_L0C / adaptiveWin_.baseM, baseNAlignUnit));
    double cubeBoundParam =
        (static_cast<double>(adaptiveWin_.baseM) + adaptiveWin_.baseN) / (static_cast<double>(adaptiveWin_.baseM) * adaptiveWin_.baseN);
    double balanceRate = GetBalanceRate(adaptiveWin_.baseM, adaptiveWin_.baseN);
    for (uint64_t curBaseM = maxBaseM; curBaseM >= 1 && curBaseM <= maxBaseM; curBaseM -= baseMAlignUnit) {
        uint64_t curMaxBaseN =
            std::min(maxBaseN, ops::FloorAlign(compileInfo_.l0cSize / DATA_SIZE_L0C / curBaseM, baseNAlignUnit));
        for (uint64_t curBaseN = curMaxBaseN; curBaseN >= 1UL && curBaseN <= curMaxBaseN; curBaseN -= baseNAlignUnit) {
            double curCubeBoundParam = (static_cast<double>(curBaseM) + curBaseN) / (static_cast<double>(curBaseM) * curBaseN);
            double curBalanceRate = GetBalanceRate(curBaseM, curBaseN);
            uint64_t singleCoreRound = MathUtil::CeilDivision(MathUtil::CeilDivision(inputParams_.mSize, curBaseM) *
                                                             MathUtil::CeilDivision(inputParams_.nSize, curBaseN),
                                                         aicoreParams_.aicNum);

            // if (singleCoreRound != singleCoreMaxRound && singleCoreRound != singleCoreMaxRound - 1UL) {
            //     continue;
            // }
            // 条件一：负载均衡率已经够高了，不再为了负载均衡而增加载入量和降低 cube bound 的概率
            if (balanceRate >= balanceRateEdge && curCubeBoundParam > cubeBoundParam) {
                break;
            }
            // 条件二：满足 CubeBound 后，就选择负载均衡率更高的解（这里存在假性 cube bound 并且可能会导致载入量增加 & 带宽下降）
            bool cubeBoundCond = curCubeBoundParam <= cubeBoundEdge && curBalanceRate > balanceRate;
            // 条件三：若不满足条件二，选择计算访存系数/负载均衡率小的解（计算访存系数/负载均衡率受负载均衡率的影响大，认为这里还是偏向于负载均衡率）
            bool balanceCond =
                ((curCubeBoundParam / curBalanceRate) < (cubeBoundParam / balanceRate)) ||
                ((curCubeBoundParam / curBalanceRate == cubeBoundParam / balanceRate) && curCubeBoundParam < cubeBoundParam);
            if (cubeBoundCond || balanceCond) {
                adaptiveWin_.baseM = curBaseM;
                adaptiveWin_.baseN = curBaseN;
                cubeBoundParam = curCubeBoundParam;
                balanceRate = curBalanceRate;
            }
        }
    }
    GetBaseK();
}