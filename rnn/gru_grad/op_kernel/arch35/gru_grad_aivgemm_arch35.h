#ifndef _GRU_GRAD_AIVGEMM_ARCH35_
#define _GRU_GRAD_AIVGEMM_ARCH35_

constexpr int64_t AG_ROW_ALIGN = 8;

// MatvecGateVF: cRow[0..nSize) (+)= Σ_{k<kCnt} aRow[k] × w[k*wPitch][0..nSize)
// 单门块调用(kCnt=H): aRow=ubReset[g*hA] 32B 对齐, wAddr=ubWHh[g*H*wPitch] 32B 对齐,
// cRow=ubGemmRes[r*hA] 32B 对齐——全程无 UB→UB 拷贝/compaction。
// Reg::Gather 为寄存器内按元素索引(bn3d Kahan 同款)。
template <typename T>
__simd_vf__ inline void MatvecGateVF(__ubuf__ T* cRow, __ubuf__ T* aRow, __ubuf__ T* wAddr,
                                     uint32_t kCnt, uint32_t nSize, uint32_t wPitch, bool zeroInit)
{
    AscendC::Reg::RegTensor<T> cReg, wReg, aRowReg, aKReg, vTmp;
    AscendC::Reg::RegTensor<uint32_t> idxReg;
    uint32_t vlCnt = nSize;
    AscendC::Reg::MaskReg full = AscendC::Reg::UpdateMask<T>(vlCnt);
    if (zeroInit) {
        AscendC::Reg::Duplicate(cReg, (T)0);
    } else {
        AscendC::Reg::LoadAlign(cReg, cRow);
    }
    AscendC::Reg::LoadAlign(aRowReg, aRow);
    for (uint32_t k = 0; k < kCnt; ++k) {
        AscendC::Reg::Duplicate(idxReg, (uint32_t)k);
        AscendC::Reg::Gather(aKReg, aRowReg, idxReg);
        AscendC::Reg::LoadAlign(wReg, wAddr + (int64_t)k * wPitch);
        AscendC::Reg::Mul(vTmp, wReg, aKReg, full);
        AscendC::Reg::Add(cReg, cReg, vTmp, full);
    }
    AscendC::Reg::StoreAlign(cRow, cReg, full);
}

template <typename DTYPE>
__aicore__ inline void GruGradKernel<DTYPE>::InitAivGemmDomain()
{
    this->aivGemmDomain_ = false;
    if constexpr (sizeof(DTYPE) != FLOAT_BYTES) { return; }
    // bandPath_/s1Usable_ 在 InitFastPathCache/PlanDgateResident 才就绪(晚于本函数),
    // 不可读取——域覆盖与带单带域对齐(H≤AIVGEMM_MAX_HIDDEN): 域内形状恒走带路径
    // (带域门 H<=64 ⊇ 本域), matvec 直供 gemmRes 取代 AIC 逐步 GEMM+C2V 往返。
    // T>=2 门: T<2 无带路径, generic AIV 的 C2V 等待无 AIC set 配对(防挂死)。
    if (this->tiling->isSeqLength != 0 || this->s1Usable_ || this->T < 2 ||
        this->H > AIVGEMM_MAX_HIDDEN || this->H < 8) { return; }
    const int64_t hA = ((this->H + this->alignMask) / this->alignPara) * this->alignPara;
    const int64_t blockDim = static_cast<int64_t>(GetBlockNum()) * AIV_PER_AIC;
    const int64_t bPerCoreMax = (this->B + blockDim - 1) / blockDim;
    if (bPerCoreMax > this->vecBTile_ || bPerCoreMax * hA > this->allocLength ||
        bPerCoreMax > this->allocLength / (GRU_GATE_SIZE * hA)) { return; }
    this->vgPrefetchRows_ = bPerCoreMax;
    this->aivGemmDomain_ = true;
}

// wUB 直载: wUB[k][n] = wHiddenGm[k*H + n] = w_hh[k][n]（GM 为 [3H,H] 行主, DgateStep
// bRowPitch=H 实证; 无需任何转置——原 [H,3H] 假设错误, 整套 staging/Gather 机制删除）
template <typename DTYPE>
__aicore__ inline void GruGradKernel<DTYPE>::PreloadWHhUB()
{
    const int64_t wPitch = ((this->H + AG_ROW_ALIGN - 1) / AG_ROW_ALIGN) * AG_ROW_ALIGN;
    CopyInRow(this->inputGm.wHiddenGm, this->ubWHh, 0, this->H * GRU_GATE_SIZE, this->H, wPitch, 0);
    SyncM2toV();
}

template <typename DTYPE>
__aicore__ inline void GruGradKernel<DTYPE>::RunAivGemmStep(int64_t tIdx)
{
    int64_t mStart = 0, mCnt = 0;
    if (!this->GetCoreRows(mStart, mCnt) || mCnt <= 0) { return; }
    const int64_t hA = ((this->H + this->alignMask) / this->alignPara) * this->alignPara;
    const int64_t wPitch = ((this->H + AG_ROW_ALIGN - 1) / AG_ROW_ALIGN) * AG_ROW_ALIGN;
    const int64_t cols3H = this->H * GRU_GATE_SIZE;
    const int64_t aP = ((cols3H + AG_ROW_ALIGN - 1) / AG_ROW_ALIGN) * AG_ROW_ALIGN;
    const int64_t gateIdx = (this->tiling->direction != 0) ? (this->T - 1 - tIdx) : tIdx;
    SyncM3toM2(); // ProcessVector 的 dGh M3 写 → 本函数 MTE2 读
    // a 侧: dGhGm [mCnt,3H] 整行直载 ubA（行距 aP=64, 32B 对齐; VL=64 覆盖 3H=60）
    CopyInRow(this->workGm.dGhGm, this->ubA, (gateIdx * this->B + mStart) * cols3H, mCnt, cols3H, aP, 0);
    SyncM2toV();
    for (int64_t r = 0; r < mCnt; ++r) {
        asc_vf_call<MatvecGateVF<float>>(
            (__ubuf__ float*)(this->ubGemmRes[r * hA].GetPhyAddr()),
            (__ubuf__ float*)(this->ubA[r * aP].GetPhyAddr()),
            (__ubuf__ float*)this->ubWHh.GetPhyAddr(), static_cast<uint32_t>(cols3H),
            static_cast<uint32_t>(this->H), static_cast<uint32_t>(wPitch), true);
    }
}

#endif
