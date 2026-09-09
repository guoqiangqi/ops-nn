/**
 * =============================================================================
 * thnn_fused_gru_cell_package/op_kernel/arch35/thnn_fused_gru_cell_kernel.h
 * =============================================================================
 * Role: Ascend C device-side kernel class for ThnnFusedGruCell on arch35
 *        (Ascend 950), implementing docs/thnn_fused_gru_cell/DESIGN.md §10
 *        (Kernel 侧计算方案) + develop/design/DESIGN-BRANCH-0.md §3–§5
 *        (流水线 / 内存规划 / Kernel 计算链):
 *
 *          - §10.2 Kernel class: TBuf-only (no TQue / bare pointers),
 *            PHYS_NODES=5 slots of perBufBytes each, no Double Buffer
 *            (Copy and Compute serial, SetFlag/WaitFlag manual ordering);
 *          - §10.4 Init: biasFlags decode → hasB1_/hasB2_ / GM binding
 *            (optional bias slots bound only when present; null ≡ all-zero)
 *            / TBuf allocation / segment geometry derivation
 *            (segOff_[r,z,n] = {0,H,2H}; stOff_[rg,zg,ng,hx,gh_n+b2_n] =
 *            {0,H,2H,3H,4H}) / NDDMA five-field precompute
 *            (loopLpSize/loopRpSize zeroed);
 *          - §10.5/§10.6 Process: per-tile six-phase chain
 *            R → HN → RHN → N → Z → HY with five event classes
 *            (MTE2_V / V_MTE2 / V_MTE3 / MTE3_MTE2 / MTE3_V — the last one
 *            is the early-store-specific MTE3→V transition), per-tile early
 *            stores of the five storage segments, cross-tile boundary
 *            double pair (MTE3_MTE2 + MTE3_V, last round skips Set /
 *            first round skips Wait), PipeBarrier<PIPE_ALL> before exit;
 *          - §10.7 CopyInBrc: NDDMA DataCopy<T, ND, cfg> with in-flight bias
 *            broadcast (batch-dim loopSrcStride=0), NdDmaDci() cache refresh
 *            before every copy, segment column offset colOff;
 *          - §10.8 CopyOutOne: DataCopyPad with the 2-path decision
 *            (path 1 single contiguous block; path 2 multi-block 2D for
 *            32B-aligned storage rows; unaligned multi-row is eliminated
 *            by the host tiling coupling constraint and caught by a
 *            defensive assertion).
 *
 *        dtype: DTYPE_INPUT_GATES (def-driven: bf16/fp16/fp32, one .o each).
 *        bf16/fp16 (NEED_CAST=true) walk the fp32 compute domain via
 *        Cast CAST_NONE (in) / CAST_RINT (out); fp32 computes natively.
 *        tanh uses TanhAlgo::SUBSECTION_COMPENSATION (DESIGN §1.4 red line:
 *        the default INTRINSIC form hard-zeros |x|≲6e-8 with ~1.67e7 ULP
 *        near-zero error and is forbidden); sigmoid keeps the true-division
 *        form 1/(1+exp(−x)) (vrec fast reciprocal is forbidden for gate
 *        values, §1.4) and is realized by the local SigmoidVF VF chain with
 *        the 0-ULP correctly-rounded Reg::Div (DivSpecificMode
 *        {precisionMode=true, algo=PRECISION_0ULP_FTZ_FALSE}) — the option
 *        DESIGN §9.2 records as preferred for the sigmoid division step;
 *        measured against the fp64 truth this halves the gate-value error of
 *        the HL AscendC::Sigmoid fallback (whose internal Div runs the
 *        default ~1-ULP INTRINSIC mode, §10.5 差异声明 2).  hy keeps the
 *        incremental form
 *        ng + zg*(hx - ng) via the HyTailVF Sub+MulAddDst fused register
 *        chain (§1.3 semantic constraint 1 — must NOT be rewritten into the
 *        merged form); b1_n stays OUTSIDE / b2_n INSIDE the reset-gate
 *        product (§1.3 constraint 2); gate order [r, z, n] is fixed.
 *
 * Contents:
 *   - Generic scheduling helpers (GetCoreRange / GetUBSplitRange /
 *     FlatToEffectiveCoord / CalcInputOffset / CalcOutputOffset) — paradigm
 *     verbatim int64_t free functions.
 *   - THNN_TANH_SUBSECTION / THNN_DIV_0ULP / GATE_SEGMENTS / ST_SEGMENTS
 *     constants.
 *   - HyTailVF: the §10-pinned __simd_vf__ function (HY tail chain,
 *     Sub + MulAddDst hardware fusion), invoked via asc_vf_call.
 *   - SigmoidVF: the true-division sigmoid VF chain (Muls(-1)→Exp→Adds(1)→
 *     Duplicate(1)→Div 0-ULP; §4.1 口径 4 form, §9.2 preferred Div mode),
 *     invoked via asc_vf_call at the rg/zg gate sites.
 *   - ThnnFusedGruCellKernel<T, RANK>: Init / Process / CopyInBrc /
 *     CopyOutOne / ZeroFillBias.
 *   - [REF_SAMPLE] block: the original sample kernel class (Add-custom
 *     style z[i]=x[i]+y[i]) preserved verbatim in comments.  Do not delete.
 *
 * Operator name variants:
 *   - PascalCase:   ThnnFusedGruCell
 *   - snake_case:   thnn_fused_gru_cell
 *   - UPPER_SNAKE:  THNN_FUSED_GRU_CELL
 *   - camelCase:    thnnFusedGruCell
 * =============================================================================
 */

#ifndef THNN_FUSED_GRU_CELL_KERNEL_H
#define THNN_FUSED_GRU_CELL_KERNEL_H

#include "kernel_operator.h"
#include "thnn_fused_gru_cell_tiling_struct.h"
// thnn_fused_gru_cell_struct.h: ASCENDC_TPL declarations backing
// GET_TPL_TILING_KEY — must be included so the build system takes the
// template compile path instead of the #define wrapper (otherwise FATBIN
// reports "no matching function", DESIGN §10.1 pit list).
#include "thnn_fused_gru_cell_struct.h"
// SDK adv_api activation (register-path implementation, DESIGN §10.5 API
// table: Tanh SUBSECTION_COMPENSATION; TanhConfig 定义随 tanh.h 引入).
// Sigmoid 不再走 HL AscendC::Sigmoid（其内部 Reg::Div 为默认 ~1-ULP
// INTRINSIC 模式），改由本文件 SigmoidVF 以 §9.2 首选的 0-ULP 真除法实现。
#include "adv_api/math/tanh.h"

// [REF_SAMPLE] BEGIN — original sample kernel implementation class (Add-custom
// style z[i] = x[i] + y[i] via a double-buffered DataCopyPad pipeline).
// Preserved verbatim as comments; superseded by the ThnnFusedGruCell
// implementation below (DESIGN §10).  Do not delete.
//
// constexpr int32_t BUFFER_NUM = 2;
//
// template <typename T>
// class KernelThnnFusedGruCell {
// public:
//     __aicore__ inline KernelThnnFusedGruCell() {}
//
//     __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* y, __gm__ uint8_t* z,
//         uint32_t totalLength, uint32_t blockLength, uint32_t tileLength)
//     {
//         this->tileLength = tileLength;
//
//         uint32_t offset = blockLength * AscendC::GetBlockIdx();
//         if (offset >= totalLength) {
//             this->blockLength = 0;
//         } else {
//             uint32_t remain = totalLength - offset;
//             this->blockLength = (remain < blockLength) ? remain : blockLength;
//         }
//
//         xGm.SetGlobalBuffer((__gm__ T*)x + offset, this->blockLength);
//         yGm.SetGlobalBuffer((__gm__ T*)y + offset, this->blockLength);
//         zGm.SetGlobalBuffer((__gm__ T*)z + offset, this->blockLength);
//
//         pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(T));
//         pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(T));
//         pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(T));
//     }
//
//     __aicore__ inline void Process()
//     {
//         if (this->blockLength == 0) {
//             return;
//         }
//
//         uint32_t tileNum = this->blockLength / this->tileLength;
//         uint32_t tailLength = this->blockLength - tileNum * this->tileLength;
//
//         for (uint32_t i = 0; i < tileNum; i++) {
//             ComputeTile(i * this->tileLength, this->tileLength);
//         }
//
//         if (tailLength > 0) {
//             ComputeTile(tileNum * this->tileLength, tailLength);
//         }
//     }
//
// private:
//     __aicore__ inline void ComputeTile(uint32_t offset, uint32_t calCount)
//     {
//         AscendC::DataCopyExtParams copyParams;
//         copyParams.blockCount = 1;
//         copyParams.blockLen = calCount * sizeof(T);
//         copyParams.srcStride = 0;
//         copyParams.dstStride = 0;
//
//         AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
//
//         AscendC::LocalTensor<T> xLocal = inQueueX.template AllocTensor<T>();
//         AscendC::LocalTensor<T> yLocal = inQueueY.template AllocTensor<T>();
//
//         AscendC::DataCopyPad(xLocal, xGm[offset], copyParams, padParams);
//         AscendC::DataCopyPad(yLocal, yGm[offset], copyParams, padParams);
//
//         inQueueX.EnQue(xLocal);
//         inQueueY.EnQue(yLocal);
//
//         xLocal = inQueueX.template DeQue<T>();
//         yLocal = inQueueY.template DeQue<T>();
//
//         AscendC::LocalTensor<T> zLocal = outQueueZ.template AllocTensor<T>();
//
//         AscendC::Add(zLocal, xLocal, yLocal, calCount);
//
//         outQueueZ.EnQue(zLocal);
//
//         inQueueX.FreeTensor(xLocal);
//         inQueueY.FreeTensor(yLocal);
//
//         zLocal = outQueueZ.template DeQue<T>();
//
//         AscendC::DataCopyPad(zGm[offset], zLocal, copyParams);
//
//         outQueueZ.FreeTensor(zLocal);
//     }
//
//     AscendC::TPipe pipe;
//     AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX;
//     AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueY;
//     AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueZ;
//
//     AscendC::GlobalTensor<T> xGm;
//     AscendC::GlobalTensor<T> yGm;
//     AscendC::GlobalTensor<T> zGm;
//
//     uint32_t blockLength;
//     uint32_t tileLength;
// };
//
// [REF_SAMPLE] END

// ============================================================
// Kernel 侧泛型辅助函数（范式原样，int64_t* 版本，无 std::vector；
// adam_apply_one_assign_kernel.h 参考源逐行，DESIGN §10.3）
// ============================================================

// 核间偏移：blockIdx → 本核 tile 区间 [start, end)（前 coresTail 个核各多
// 1 tile，§9.9 均衡模型）。空 Tensor 防御：totalTiles=0 → tilesMain=
// coresTail=0 → [0,0) 空区间，循环体不执行即返回（§9.7）。
__aicore__ inline void GetCoreRange(int64_t coreId, int64_t tilesMain, int64_t coresTail,
    int64_t& start, int64_t& end)
{
    if (coreId < coresTail) {
        start = coreId * (tilesMain + 1);
        end = start + tilesMain + 1;
    } else {
        start = coresTail * (tilesMain + 1) + (coreId - coresTail) * tilesMain;
        end = start + tilesMain;
    }
}

// 核内循环间偏移：tile 序号 → 本 tile 切分轴长度（末块取 aITail，
// H=1 / 奇数 H / 非整除 B 非整块场景，§9.8）。
__aicore__ inline int64_t GetUBSplitRange(
    int64_t aOOff, int64_t aO, int64_t aI, int64_t aITail)
{
    return (aOOff == aO - 1) ? aITail : aI;
}

// flat tile 序号 → 门控元素空间 (1,1,B,H) 坐标（UB 外轴解码 + 切分轴基址）
__aicore__ inline bool FlatToEffectiveCoord(int64_t flat, const int64_t* maxBroShape,
    int64_t rank, int64_t splitAxis, int64_t aI, int64_t aO, int64_t* effCoord)
{
    for (int64_t d = 0; d < rank; d++)
        effCoord[d] = 0;
    int64_t aOOff = flat % aO;
    int64_t outer = flat / aO;
    for (int64_t d = splitAxis - 1; d >= 0; d--) {
        effCoord[d] = outer % maxBroShape[d];
            outer /= maxBroShape[d];
    }
    effCoord[splitAxis] = aOOff * aI;
    return true;
}

// 坐标 → 输入 i 的 GM 偏移（元素个数；broadcast 轴 stride=0 → 随路广播，
// §7.2 inputStrides）。⚠ 返回元素个数：GlobalTensor<T>::operator[] 取元素
// 索引，非字节偏移（范式错题集：误乘 sizeof(T) 会地址错位 ×4）。
__aicore__ inline int64_t CalcInputOffset(
    const int64_t* effCoord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++)
        offset += effCoord[d] * strides[d];
    return offset;  // 元素个数，gmIn_[] 的 index
}

// 坐标 → 输出 i 的 GM 偏移（元素个数；hy stride=(H,1)、storage
// stride=(5H,1)，§7.2 outputStrides）。
__aicore__ inline int64_t CalcOutputOffset(
    const int64_t* effCoord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++)
        offset += effCoord[d] * strides[d];
    return offset;  // 元素个数，gmOut_[] 的 index
}

// ---------------------------------------------------------------------------
// tanh 分段算法配置（DESIGN §1.4 红线：默认 INTRINSIC 近零区 ~1.67e7 ULP
// 且 |x|≲6e-8 硬性归零，禁用；SUBSECTION_COMPENSATION = SDK 寄存器路径分段
// 实现，近零奇次多项式 + 远区 exp 形式 + Select 拼接，分段点 0.55，实测 2 ULP）
// ---------------------------------------------------------------------------
constexpr AscendC::TanhConfig THNN_TANH_SUBSECTION = {AscendC::TanhAlgo::SUBSECTION_COMPENSATION};

// ---------------------------------------------------------------------------
// sigmoid 真除法 0-ULP 模式（DESIGN §9.2 对 sigmoid 分解链 Div 步的首选记录：
// 「DivSpecificMode{precisionMode=true, algo=PRECISION_0ULP_FTZ_FALSE} …选
// 0-ULP 模式压住 fp32 容差域」；§10.5 差异声明 2 落地 HL Sigmoid 时因「HL 不
// 暴露该参数」退回默认 ~1-ULP Div——本实现回到 §9.2 首选形态，Div 步为
// correctly-rounded（DivPrecisionImpl 误差补偿路径），NaN/±Inf/0 语义与
// DivIEEE754FloatImpl 默认路径一致（S1/S2/S3 特殊值用例覆盖）。
// ---------------------------------------------------------------------------
constexpr AscendC::Reg::DivSpecificMode THNN_DIV_0ULP = {
    AscendC::Reg::MaskMergeMode::ZEROING, true, AscendC::DivAlgo::PRECISION_0ULP_FTZ_FALSE};

// 门控分段几何常量（DESIGN §7.3 约束 1：段偏移不进 TilingData，由 Init
// 从 shapes 确定性推导）
constexpr int64_t GATE_SEGMENTS = 3;   // 门序 [r, z, n]（固定，spec shape_constraints.notes）
constexpr int64_t ST_SEGMENTS   = 5;   // storage 五段 [rg, zg, ng, hx, gh_n+b2_n]

// ---------------------------------------------------------------------------
// SigmoidVF: gate = 1 / (1 + exp(−x)) —— 真除法寄存器链（§4.1 口径 4 形式；
// vrec 快速倒数禁用于门值，§1.4 红线）：
//   Muls(−1) → Exp → Adds(+1) → Duplicate(1) → Div(0-ULP correctly-rounded)。
// 与 SDK sigmoid_3510_impl.h 同构，唯一差异是 Div 步取 THNN_DIV_0ULP
// （默认 INTRINSIC ~1 ULP → 0 ULP，§9.2 首选）。dst≠src 使用（源仅 LoadAlign
// 读、目的仅 StoreAlign 写，槽位不别名）。
// ⚠ VF 调用层次约束：__simd_vf__ 内只调 __simd_callee__ / constexpr aicore
//   函数（本函数全部为 AscendC::Reg::* VF-safe 调用，无 VF 嵌套）。
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void SigmoidVF(
    __ubuf__ T* dstAddr,        // dst: gate 值（rg / zg）
    __ubuf__ T* srcAddr,        // src: 门预激活和（r_sum / z_sum，fp32 计算域）
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

// ---------------------------------------------------------------------------
// HyTailVF: hy = zg * (hx − ng) + ng —— Sub + MulAddDst 硬件融合（2 op 单链，
// 不拆分，DESIGN §9.2 穷举 #8/#9 / §11.1 签名）。
//   dst 就地覆写 ng → hy（ng 的 st 段已早存、链内为最后消费，覆写安全）。
//   保持增量求值形式 ng + zg·(hx−ng)（§1.3 语义约束 1：不得改写为合并形式）。
// ⚠ VF 调用层次约束：__simd_vf__ 内只调 __simd_callee__ / constexpr aicore
//   函数（本函数全部为 AscendC::Reg::* VF-safe 调用，无 VF 嵌套）。
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void HyTailVF(
    __ubuf__ T* dstAddr,        // dst: ng32 → hy32（就地覆写）
    __ubuf__ T* src0Addr,       // src0: zg32
    __ubuf__ T* src1Addr,       // src1: hx32
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

// ============================================================
// ThnnFusedGruCellKernel — Broadcast Standard 单模板（DESIGN §5 开发视图）
//   kPhysNodes = PHYS_NODES = 5（= §9.2 P 结论表 P 值 = §7.1 回填值，§9.14）；
//   ND = min(RANK, 5)：NDDMA 硬件上限 5 维（NdDmaLoopInfo dim ∈ [1,5]），
//   RANK=4 → ND=4 单次 DataCopy 覆盖全部维。
// ============================================================
template <typename T, int64_t RANK>
class ThnnFusedGruCellKernel {
    static constexpr int64_t MAX_RANK       = 8;    // 坐标缓冲上限（RANK DECL 枚举域，§6.1）
    static constexpr int64_t MAX_NDDMA_DIMS = 5;    // NDDMA 硬件维度上限
    static constexpr int64_t ND = (RANK <= MAX_NDDMA_DIMS) ? RANK : MAX_NDDMA_DIMS;
    static constexpr bool NEED_CAST = !std::is_same<T, float>::value;  // fp32 中间精度开关
                                                    //   （§9.2；T = DTYPE_INPUT_GATES，
                                                    //   def 驱动：bf16/fp16→true，fp32→false）
    static constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(float);  // asc_vf_call repeat
                                                    //   计数按 fp32 计算域口径（VF 恒以
                                                    //   <float> 实例化，§9.2 Cast 知识）

    AscendC::TPipe pipe_;                              // ⛔ TBuf-only（禁 TQue / 裸指针，范式红线）
    const ThnnFusedGruCellTilingData<RANK>* td_;
    AscendC::GlobalTensor<T> gmIn_[MAX_INPUT_SLOTS];   // 5 槽：gates/hx/b1/b2（缺省 bias 槽不绑定，§10.4）
    AscendC::GlobalTensor<T> gmOut_[MAX_OUTPUT_SLOTS]; // 2 槽：hy / storage
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_[PHYS_NODES];   // 5 槽均分 UB（perBufBytes）
    AscendC::MultiCopyParams<T, ND> nddmaParams_[MAX_INPUT_SLOTS]; // NDDMA 静态参数（Init 预计算）
    int64_t nddmaOuterIters_[MAX_INPUT_SLOTS];        // >5 维逐段搬运迭代数（RANK=4 恒 1，模板形状保留）
    int64_t nddmaDims_;

    // —— 本算子扩展成员（§7.3 约束 1/2；相对范式模板的差异在此隔离）——
    int64_t segOff_[GATE_SEGMENTS];   // gates r/z/n 段列偏移 {0, H, 2H}（Init 从 inputShapes[0] 推导）
    int64_t stOff_[ST_SEGMENTS];      // storage 五段列偏移 {0, H, 2H, 3H, 4H}（Init 从 outputShapes[1] 推导）
    bool    hasB1_;                   // biasFlags bit0（input_bias 在位；缺省 ≡ 全零，§2.1）
    bool    hasB2_;                   // biasFlags bit1（hidden_bias 在位）

public:
    __aicore__ inline void Init(GM_ADDR inputs[MAX_INPUT_SLOTS], GM_ADDR outputs[MAX_OUTPUT_SLOTS],
                                const ThnnFusedGruCellTilingData<RANK>* td);
    __aicore__ inline void Process();

private:
    // 搬运原语（§10.7 / §10.8）与缺省 bias 辅助（§10.5）
    __aicore__ inline void CopyInBrc(const int64_t* coord, int inputIdx, int slot,
                                     int64_t aISeg, int64_t colOff);   // colOff = 分段视图列偏移（§7.3 约束 1）
    __aicore__ inline void CopyOutOne(const int64_t* coord, int outputIdx, int slot,
                                      int64_t count, int64_t colOff);
    __aicore__ inline void ZeroFillBias(int slot, int64_t count);       // 缺省 bias ≡ 全零段（Duplicate，§10.5）
};

// ---------------------------------------------------------------------------
// Init — GM 绑定 + biasFlags 解码 + TBuf 分配 + 分段几何推导 + NDDMA 参数
// 预计算（DESIGN §10.4 六步）
// ---------------------------------------------------------------------------
template <typename T, int64_t RANK>
__aicore__ inline void ThnnFusedGruCellKernel<T, RANK>::Init(
    GM_ADDR inputs[MAX_INPUT_SLOTS], GM_ADDR outputs[MAX_OUTPUT_SLOTS],
    const ThnnFusedGruCellTilingData<RANK>* td)
{
    td_ = td;
    // 1) biasFlags 解码（§7.2：aclnn 空指针 ≡ 全零语义的唯一 kernel 侧表达）
    hasB1_ = (td->biasFlags & 0x1) != 0;      // bit0 = input_bias（槽 3）
    hasB2_ = (td->biasFlags & 0x2) != 0;      // bit1 = hidden_bias（槽 4）

    // 2) GM 绑定（SetGlobalBuffer）：必选槽 + 输出无条件；可选 bias 在位才
    //    绑定（空指针槽跳过，§7.2 kernel 消费点）
    for (int i = 0; i < 3; i++)               // input_gates / hidden_gates / hx
        gmIn_[i].SetGlobalBuffer((__gm__ T*)inputs[i]);
    if (hasB1_) gmIn_[3].SetGlobalBuffer((__gm__ T*)inputs[3]);
    if (hasB2_) gmIn_[4].SetGlobalBuffer((__gm__ T*)inputs[4]);
    for (int i = 0; i < MAX_OUTPUT_SLOTS; i++)   // hy / storage
        gmOut_[i].SetGlobalBuffer((__gm__ T*)outputs[i]);

    // 3) TBuf 初始化：P=5 槽位均分 UB、统一 perBufBytes（角色运行期动态复用，§9.2 trace）
    for (int i = 0; i < PHYS_NODES; i++)
        pipe_.InitBuffer(buf_[i], td->perBufBytes);

    // 4) 分段几何推导（§7.3 约束 1：段偏移不进 TilingData，从 shapes 确定性推导）
    const int64_t H = td->inputShapes[2][RANK - 1];       // hx.shape[1]（§3.1 锚点；3H/5H 关系 Host 校验链已保证）
    segOff_[0] = 0;   segOff_[1] = H;     segOff_[2] = 2 * H;    // gates 段：r / z / n（门序固定，§1.3）
    stOff_[0]  = 0;   stOff_[1]  = H;     stOff_[2]  = 2 * H;    // st 段：rg / zg / ng
    stOff_[3]  = 3 * H;   stOff_[4]  = 4 * H;                    // st 段：hx / gh_n+b2_n

    // 5) NDDMA 参数预计算（adam Init 逐行适配；五字段全初始化——loopLpSize /
    //    loopRpSize 不置 0 则随机值进硬件，范式错题集实战案例）
    const int64_t* dstShape = td->maxBroShape;   // 目标 shape = 门控元素空间 (1,1,B,H)（NDDMA 三原则 1）
    int64_t k = td->split.axis;                   // 切分轴（Host 已随前补 1 右移至 RANK=4 坐标系，§9.11）
    nddmaDims_ = (RANK - k <= ND) ? (RANK - k) : ND;
    for (int inp = 0; inp < MAX_INPUT_SLOTS; inp++) {
        int64_t inner = 1;
        int64_t nd = 0;
        for (int64_t d = RANK - 1; d >= k && nd < ND; d--) {     // nd=0 ↔ 最内维（NDDMA 三原则 3）
            nddmaParams_[inp].loopInfo.loopSize[nd]      = (d == k) ? 0 : dstShape[d];
                                                  // 切分轴 loopSize 留 0，CopyInBrc 按本 tile aISeg 覆写（§10.7）
            nddmaParams_[inp].loopInfo.loopSrcStride[nd] = td->inputStrides[inp][d];
                                                  // gates=3H 行距 / hx=H / bias batch 维=0 → 随路广播（§9.6 产出表）
            nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;   // UB 侧连续排布
            nddmaParams_[inp].loopInfo.loopLpSize[nd]    = 0;       // ⛔ 五字段全初始化
            nddmaParams_[inp].loopInfo.loopRpSize[nd]    = 0;
            inner *= (d == k) ? td->split.aI : dstShape[d];
            nd++;
        }
        for (; nd < ND; nd++) {                   // 补齐剩余维度（nddmaDims_ < ND 时，loopSize=1 空转维）
            nddmaParams_[inp].loopInfo.loopSize[nd]      = 1;
            nddmaParams_[inp].loopInfo.loopSrcStride[nd] = 0;
            nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;
            nddmaParams_[inp].loopInfo.loopLpSize[nd]    = 0;
            nddmaParams_[inp].loopInfo.loopRpSize[nd]    = 0;
        }
        // 6) outer loop 迭代数：RANK=4 ≤ ND=5 → 恒 1（>5 维逐段搬运分支不可达，模板形状保留）
        nddmaOuterIters_[inp] = 1;
        for (int64_t d = k; d < RANK - nddmaDims_; d++)
            nddmaOuterIters_[inp] *= (d == k) ? td->split.aI : dstShape[d];
    }
}

// ---------------------------------------------------------------------------
// Process — 多核 tile 循环 + 每 tile 六相位链 R → HN → RHN → N → Z → HY
// （DESIGN §10.5 计算链 + §10.6 同步；bf16/fp16 与 fp32 两形态经 NEED_CAST
// 编译期分派，def 驱动 3 个 .o）
// ---------------------------------------------------------------------------
template <typename T, int64_t RANK>
__aicore__ inline void ThnnFusedGruCellKernel<T, RANK>::Process()
{
    // EventID 统一获取（5 类；同类型全程复用 1 个 ID，不可硬编码，3510 每类
    // 8 slot、6/7 不可用）。MTE3_V 为早存特有扩展（3510 枚举 + SDK 先例，
    // §10.6 差异声明）。
    int32_t evMTE2toV    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
    int32_t evVtoMTE2    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2));
    int32_t evVtoMTE3    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
    int32_t evMTE3toMTE2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
    int32_t evMTE3toV    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V));

    int64_t start, end;
    GetCoreRange(AscendC::GetBlockIdx(), td_->multicore.tilesMain, td_->multicore.coresTail, start, end);
    //   空 Tensor 防御路径（§9.7）：totalTiles=0 → [0,0) 空区间，循环体不
    //   执行即返回（Kernel 退出前 PipeBarrier 排空）

    int64_t innerCount = 1;                    // axis=3→1；axis=2→H；axis=0→B·H（单 tile 全量）
    for (int64_t d = td_->split.axis + 1; d < RANK; d++)
        innerCount *= td_->maxBroShape[d];

    // 槽位别名（§10.5 listing 的角色锚点）
    constexpr int B0 = 0, B1 = 1, B2 = 2, B3 = 3, B4 = 4;
    constexpr int IN_GI = 0, IN_GH = 1, IN_HX = 2, IN_B1 = 3, IN_B2 = 4;
    constexpr int OUT_HY = 0, OUT_ST = 1;
    constexpr int64_t R_ = 0, Z_ = 1, N_ = 2;  // 门序 [r, z, n]

    int64_t coord[MAX_RANK] = {};

    for (int64_t flat = start; flat < end; flat++) {
        int64_t aISeg = GetUBSplitRange(flat % td_->split.aO, td_->split.aO,
                                        td_->split.aI, td_->split.aITail);
        int64_t count = aISeg * innerCount;    // 本 tile 门控元素数 ≤ perBufElems=13104
        uint32_t cnt = (uint32_t)count;
        FlatToEffectiveCoord(flat, td_->maxBroShape, RANK,
                             td_->split.axis, td_->split.aI, td_->split.aO, coord);

        // ===== 跨 tile 边界：上轮全部 CopyOut（MTE3 读 B0–B3）→ 本轮覆写 =====
        // 首轮跳过 Wait（无上轮）；MTE3_MTE2 护 MTE2 向（adam 边界模式），
        // MTE3_V 护 V 向（本轮 Phase R 的 Cast 将 V 写 B1–B4，adam 无此形态，补 V 向直接事件对）
        if (flat != start) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMTE3toV);
        }

        if constexpr (NEED_CAST) {
            // ══════════════════════════════════════════════════════════════
            // 形态一：bf16 / fp16（NEED_CAST=true；fp32 计算域，Cast 入
            // CAST_NONE / 出 CAST_RINT；DESIGN §10.5.1/§10.5.2 逐行同构、
            // §10.6 同步版全量 listing S1–S45）
            // ══════════════════════════════════════════════════════════════

            // ─── Phase R：rg = sigmoid(((gi_r+gh_r)+b1_r)+b2_r)；早存 st r 段 ───
            CopyInBrc(coord, IN_GI, B0, aISeg, segOff_[R_]);            // S1: gi_r → B0(T)
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);    // RAW(B0): MTE2→V
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Cast(buf_[B1].template Get<float>(), buf_[B0].template Get<T>(),
                          AscendC::RoundMode::CAST_NONE, cnt);          // S2: gi_r32
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);    // WAR(B0): S2 读毕 → S3 覆写
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            CopyInBrc(coord, IN_GH, B0, aISeg, segOff_[R_]);            // S3: gh_r → B0(T)
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Cast(buf_[B2].template Get<float>(), buf_[B0].template Get<T>(),
                          AscendC::RoundMode::CAST_NONE, cnt);          // S4: gh_r32
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);    // WAR(B0): S4 读毕 → S5 覆写
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            if (hasB1_) {                                               // S5-S6: b1_r 段（缺省 ZeroFillBias(B3)）
                CopyInBrc(coord, IN_B1, B0, aISeg, segOff_[R_]);        //   bias NDDMA：batch 维 srcStride=0 随路广播
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
                AscendC::Cast(buf_[B3].template Get<float>(), buf_[B0].template Get<T>(),
                              AscendC::RoundMode::CAST_NONE, cnt);      // S6: b1_r32
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);// WAR(B0): S6 读毕 → S7 覆写
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            } else {
                ZeroFillBias(B3, count);                                // V 写 B3（无 MTE3 读历史，免同步）
            }
            if (hasB2_) {                                               // S7-S8: b2_r 段 ← P=5 峰值（第 4 路 Cast）
                CopyInBrc(coord, IN_B2, B0, aISeg, segOff_[R_]);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
                AscendC::Cast(buf_[B4].template Get<float>(), buf_[B0].template Get<T>(),
                              AscendC::RoundMode::CAST_NONE, cnt);      // S8: b2_r32
            } else {
                ZeroFillBias(B4, count);
            }
            AscendC::Add(buf_[B1].template Get<float>(), buf_[B1].template Get<float>(),
                         buf_[B2].template Get<float>(), cnt);          // S9 链: u1r（in-place，B2 释放）
            AscendC::Add(buf_[B1].template Get<float>(), buf_[B1].template Get<float>(),
                         buf_[B3].template Get<float>(), cnt);          //         u2r（B3 释放）
            AscendC::Add(buf_[B1].template Get<float>(), buf_[B1].template Get<float>(),
                         buf_[B4].template Get<float>(), cnt);          //         r_sum（B4 释放）
            {                                                           // S9b: rg32 → B0（SigmoidVF 真除法，
                                                                        //   Div 0-ULP，§9.2 首选形态）
                uint16_t repSig = static_cast<uint16_t>(
                    AscendC::CeilDivision(static_cast<int32_t>(cnt), static_cast<int32_t>(VL)));
                asc_vf_call<SigmoidVF<float>>(
                    (__ubuf__ float*)buf_[B0].template Get<float>().GetPhyAddr(),
                    (__ubuf__ float*)buf_[B1].template Get<float>().GetPhyAddr(),
                    cnt, VL, repSig);
            }
            AscendC::Cast(buf_[B1].template Get<T>(), buf_[B0].template Get<float>(),
                          AscendC::RoundMode::CAST_RINT, cnt);          // S10: rg16 副本（rg32 仍被 S19 引用）
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);    // RAW(B1): V 写毕 → MTE3 读
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            CopyOutOne(coord, OUT_ST, B1, count, stOff_[0]);            // S11: 早存 st r 段

            // ─── Phase HN：hn_inner = gh_n + b2_n；早存 st hn 段（stOff_[4]）───
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);  // WAR(B1): S11 读毕 → S12 覆写
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            CopyInBrc(coord, IN_GH, B1, aISeg, segOff_[N_]);            // S12: gh_n → B1(T)
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Cast(buf_[B2].template Get<float>(), buf_[B1].template Get<T>(),
                          AscendC::RoundMode::CAST_NONE, cnt);          // S13: gh_n32
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);    // WAR(B1): S13 读毕 → S14 覆写
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            if (hasB2_) {                                               // S14-S15: b2_n 段（缺省 ZeroFillBias(B3)）
                CopyInBrc(coord, IN_B2, B1, aISeg, segOff_[N_]);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
                AscendC::Cast(buf_[B3].template Get<float>(), buf_[B1].template Get<T>(),
                              AscendC::RoundMode::CAST_NONE, cnt);      // S15: b2_n32
            } else {
                ZeroFillBias(B3, count);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evMTE3toV);    // WAR(B1): S11 MTE3 读毕 → S16 V 覆写
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMTE3toV);
            AscendC::Add(buf_[B1].template Get<float>(), buf_[B2].template Get<float>(),
                         buf_[B3].template Get<float>(), cnt);           // S16: hn_inner32（B2/B3 释放）
            AscendC::Cast(buf_[B2].template Get<T>(), buf_[B1].template Get<float>(),
                          AscendC::RoundMode::CAST_RINT, cnt);          // S17: hn16 副本（hn32 仍被 S19 引用）
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);    // RAW(B2)
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            CopyOutOne(coord, OUT_ST, B2, count, stOff_[4]);            // S18: 早存 st hn 段

            // ─── Phase RHN：r_hn = rg × hn_inner（V→V 免同步）───
            AscendC::Mul(buf_[B3].template Get<float>(), buf_[B0].template Get<float>(),
                         buf_[B1].template Get<float>(), cnt);           // S19: r_hn32 → B3（槽位细化：B2 的
                                                                        //   hn16 早存 MTE3 读在飞，四事件无
                                                                        //   MTE3→V，改写空闲 B3）

            // ─── Phase N：ng = tanh((gi_n+b1_n)+r_hn)；早存 st n 段（stOff_[2]）───
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);  // WAR(B2): S18 读毕 → S20 覆写
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            CopyInBrc(coord, IN_GI, B2, aISeg, segOff_[N_]);            // S20: gi_n → B2(T)
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Cast(buf_[B1].template Get<float>(), buf_[B2].template Get<T>(),
                          AscendC::RoundMode::CAST_NONE, cnt);          // S21: gi_n32
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);    // WAR(B2): S21 读毕 → S22 覆写
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            if (hasB1_) {                                               // S22-S23: b1_n 段（缺省 ZeroFillBias(B4)）
                CopyInBrc(coord, IN_B1, B2, aISeg, segOff_[N_]);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
                AscendC::Cast(buf_[B4].template Get<float>(), buf_[B2].template Get<T>(),
                              AscendC::RoundMode::CAST_NONE, cnt);      // S23: b1_n32 → B4
            } else {
                ZeroFillBias(B4, count);
            }
            AscendC::Add(buf_[B1].template Get<float>(), buf_[B1].template Get<float>(),
                         buf_[B4].template Get<float>(), cnt);          // S24a: a1（in-place；b1_n 乘法外，§1.3 约束 2）
            AscendC::Add(buf_[B0].template Get<float>(), buf_[B1].template Get<float>(),
                         buf_[B3].template Get<float>(), cnt);          // S24b: n_sum → B0（B3/B1 释放）
            AscendC::Tanh<float, false, THNN_TANH_SUBSECTION>(
                buf_[B1].template Get<float>(), buf_[B0].template Get<float>(), cnt);   // S25: ng32（红线分段）
            AscendC::Cast(buf_[B3].template Get<T>(), buf_[B1].template Get<float>(),
                          AscendC::RoundMode::CAST_RINT, cnt);          // S26: ng16 副本（ng32 仍被 S43 引用）
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);    // RAW(B3)
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            CopyOutOne(coord, OUT_ST, B3, count, stOff_[2]);            // S27: 早存 st n 段

            // ─── Phase Z：zg = sigmoid(((gi_z+gh_z)+b1_z)+b2_z)；早存 st z 段（stOff_[1]）───
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);  // WAR(B3): S27 读毕 → S28 覆写
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            CopyInBrc(coord, IN_GI, B3, aISeg, segOff_[Z_]);            // S28: gi_z → B3(T)
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evMTE3toV);    // S29 前置：WAR(B2): S18 MTE3 读毕 →
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMTE3toV);   //   S29 V 覆写（Cast 写 B2 —— gi_z32 目的槽）
            AscendC::Cast(buf_[B2].template Get<float>(), buf_[B3].template Get<T>(),
                          AscendC::RoundMode::CAST_NONE, cnt);          // S29: gi_z32
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);    // WAR(B3): S29 读毕 → S30 覆写
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            CopyInBrc(coord, IN_GH, B3, aISeg, segOff_[Z_]);            // S30: gh_z → B3(T)
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Cast(buf_[B4].template Get<float>(), buf_[B3].template Get<T>(),
                          AscendC::RoundMode::CAST_NONE, cnt);          // S31: gh_z32
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);    // WAR(B3): S31 读毕 → S32 覆写
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            if (hasB1_) {                                               // S32-S33: b1_z 段（缺省 ZeroFill(B0)）
                CopyInBrc(coord, IN_B1, B3, aISeg, segOff_[Z_]);        //   ← P=5 峰值（上下文 ng32 + 3 fp32 源 + T 暂存/目的）
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
                AscendC::Cast(buf_[B0].template Get<float>(), buf_[B3].template Get<T>(),
                              AscendC::RoundMode::CAST_NONE, cnt);      // S33: b1_z32 → B0
            } else {
                ZeroFillBias(B0, count);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evMTE3toV);    // S34 前置：WAR(B3): S27 MTE3 读毕 →
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMTE3toV);   //   S34 V 覆写（Add2 写 B3 —— u2z 目的槽）
            AscendC::Add(buf_[B2].template Get<float>(), buf_[B2].template Get<float>(),
                         buf_[B4].template Get<float>(), cnt);          // S34a: u1z（in-place B2）
            AscendC::Add(buf_[B3].template Get<float>(), buf_[B2].template Get<float>(),
                         buf_[B0].template Get<float>(), cnt);          // S34b: u2z → B3（B2/B0 释放）
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);    // WAR(B2): S34 读毕 → S35 覆写
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            if (hasB2_) {                                               // S35-S36: b2_z 段（缺省 ZeroFill(B4)）
                CopyInBrc(coord, IN_B2, B2, aISeg, segOff_[Z_]);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
                AscendC::Cast(buf_[B4].template Get<float>(), buf_[B2].template Get<T>(),
                              AscendC::RoundMode::CAST_NONE, cnt);      // S36: b2_z32 → B4
            } else {
                ZeroFillBias(B4, count);
            }
            AscendC::Add(buf_[B3].template Get<float>(), buf_[B3].template Get<float>(),
                         buf_[B4].template Get<float>(), cnt);          // S37a: z_sum（in-place B3，B4 释放）
            {                                                           // S37b: zg32（SigmoidVF 真除法，
                                                                        //   Div 0-ULP；B3 释放）
                uint16_t repSig = static_cast<uint16_t>(
                    AscendC::CeilDivision(static_cast<int32_t>(cnt), static_cast<int32_t>(VL)));
                asc_vf_call<SigmoidVF<float>>(
                    (__ubuf__ float*)buf_[B2].template Get<float>().GetPhyAddr(),
                    (__ubuf__ float*)buf_[B3].template Get<float>().GetPhyAddr(),
                    cnt, VL, repSig);
            }
            AscendC::Cast(buf_[B3].template Get<T>(), buf_[B2].template Get<float>(),
                          AscendC::RoundMode::CAST_RINT, cnt);          // S38: zg16 副本（zg32 仍被 S43 引用）
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);    // RAW(B3)
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            CopyOutOne(coord, OUT_ST, B3, count, stOff_[1]);            // S39: 早存 st z 段（B3 下次写在下轮 tile
                                                                        //   → 边界双对兜底，tile 内不再覆写 B3）

            // ─── Phase HY：hy = ng + zg·(hx−ng)；早存 st hx 段（T 原样直存）───
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);    // WAR(B0): S34b 读毕 → S40 覆写
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            CopyInBrc(coord, IN_HX, B0, aISeg, 0);                      // S40: hx → B0(T)
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);    // RAW(B0): MTE2→V（S41 Cast 读）
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Cast(buf_[B4].template Get<float>(), buf_[B0].template Get<T>(),
                          AscendC::RoundMode::CAST_NONE, cnt);          // S41: hx32（先于 st 直存——借 V 传递
                                                                        //   MTE2→MTE3 序，§10.6）
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);    // 传递序：MTE2 写 B0 →(MTE2_V)→ V 读 B0
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);   //   （S41）→(V_MTE3)→ MTE3 读 B0（S42）
            CopyOutOne(coord, OUT_ST, B0, count, stOff_[3]);            // S42: st hx 段 T 原样直存（零 Cast/VF）
            {                                                           // S43: asc_vf_call<HyTailVF>（读 B4/B1/B2
                                                                        //   均 V 域产出，免前置同步）
                uint16_t repHy = static_cast<uint16_t>(
                    AscendC::CeilDivision(static_cast<int32_t>(cnt), static_cast<int32_t>(VL)));
                asc_vf_call<HyTailVF<float>>(
                    (__ubuf__ float*)buf_[B1].template Get<float>().GetPhyAddr(),  // dst: ng32 → hy32 就地覆写
                    (__ubuf__ float*)buf_[B2].template Get<float>().GetPhyAddr(),  // src0: zg32
                    (__ubuf__ float*)buf_[B4].template Get<float>().GetPhyAddr(),  // src1: hx32
                    cnt, VL, repHy);
            }
            AscendC::Cast(buf_[B2].template Get<T>(), buf_[B1].template Get<float>(),
                          AscendC::RoundMode::CAST_RINT, cnt);          // S44: hy16 → B2（B3 的 zg16 早存读在飞，
                                                                        //   用 B2；其 S18 读已由 S29 前置对同步）
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);    // RAW(B2)
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            CopyOutOne(coord, OUT_HY, B2, count, 0);                    // S45: 写回 hy
        } else {
            // ══════════════════════════════════════════════════════════════
            // 形态二：fp32（NEED_CAST=false，<float> 直算、无 Cast 步；
            // NDDMA 直载 fp32 计算域，多路连续 CopyIn 到不同 buffer 合用
            // 一次 MTE2_V；DESIGN §10.5.3 listing + §10.6 fp32 差异表）
            // ══════════════════════════════════════════════════════════════

            // ─── Phase R：rg = sigmoid(((gi_r+gh_r)+b1_r)+b2_r)；早存 st r 段 ───
            CopyInBrc(coord, IN_GI, B0, aISeg, segOff_[R_]);            // S1: gi_r → B0
            CopyInBrc(coord, IN_GH, B1, aISeg, segOff_[R_]);            // S2: gh_r → B1
            if (hasB1_) {                                               // S3: b1_r → B2（缺省 ZeroFill(B2)）
                CopyInBrc(coord, IN_B1, B2, aISeg, segOff_[R_]);
            } else {
                ZeroFillBias(B2, count);
            }
            if (hasB2_) {                                               // S4: b2_r → B3（缺省 ZeroFill(B3)）
                CopyInBrc(coord, IN_B2, B3, aISeg, segOff_[R_]);
            } else {
                ZeroFillBias(B3, count);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);    // RAW(B0,B1,B2,B3): 批量 MTE2→V
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Add(buf_[B0].template Get<float>(), buf_[B0].template Get<float>(),
                         buf_[B1].template Get<float>(), cnt);           // S5 链: u1r（in-place B0，B1 释放）
            AscendC::Add(buf_[B0].template Get<float>(), buf_[B0].template Get<float>(),
                         buf_[B2].template Get<float>(), cnt);           //         u2r（B2 释放）
            AscendC::Add(buf_[B0].template Get<float>(), buf_[B0].template Get<float>(),
                         buf_[B3].template Get<float>(), cnt);           //         r_sum（B3 释放）
            {                                                           // S5b: rg → B4（SigmoidVF 真除法，
                                                                        //   Div 0-ULP，§9.2 首选形态；B0 释放）
                uint16_t repSig = static_cast<uint16_t>(
                    AscendC::CeilDivision(static_cast<int32_t>(cnt), static_cast<int32_t>(VL)));
                asc_vf_call<SigmoidVF<float>>(
                    (__ubuf__ float*)buf_[B4].template Get<float>().GetPhyAddr(),
                    (__ubuf__ float*)buf_[B0].template Get<float>().GetPhyAddr(),
                    cnt, VL, repSig);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);    // RAW(B4)
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            CopyOutOne(coord, OUT_ST, B4, count, stOff_[0]);            // S6: 早存 st r 段（rg 仍被 S11 引用）

            // ─── Phase HN：hn_inner = gh_n + b2_n；早存 st hn 段 ───
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);    // WAR(B0,B1): S5 读者 → S7/S8 覆写
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            CopyInBrc(coord, IN_GH, B0, aISeg, segOff_[N_]);            // S7: gh_n → B0
            if (hasB2_) {                                               // S8: b2_n → B1（缺省 ZeroFill(B1)）
                CopyInBrc(coord, IN_B2, B1, aISeg, segOff_[N_]);
            } else {
                ZeroFillBias(B1, count);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);    // RAW(B0,B1)
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Add(buf_[B2].template Get<float>(), buf_[B0].template Get<float>(),
                         buf_[B1].template Get<float>(), cnt);           // S9: hn_inner（B0/B1 释放）
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);    // RAW(B2)
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            CopyOutOne(coord, OUT_ST, B2, count, stOff_[4]);            // S10: 早存 st hn 段（hn 仍被 S11 引用）

            // ─── Phase RHN：r_hn = rg × hn_inner（V→V 免同步）───
            AscendC::Mul(buf_[B0].template Get<float>(), buf_[B4].template Get<float>(),
                         buf_[B2].template Get<float>(), cnt);           // S11: r_hn → B0（B4/B2 释放，st 段已早存）

            // ─── Phase N：ng = tanh((gi_n+b1_n)+r_hn)；早存 st n 段 ───
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);    // WAR(B1): S9 读者 → S12 覆写
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            CopyInBrc(coord, IN_GI, B1, aISeg, segOff_[N_]);            // S12: gi_n → B1
            if (hasB1_) {                                               // S13: b1_n → B3（缺省 ZeroFill(B3)）
                CopyInBrc(coord, IN_B1, B3, aISeg, segOff_[N_]);
            } else {
                ZeroFillBias(B3, count);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);    // RAW(B1,B3)
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Add(buf_[B1].template Get<float>(), buf_[B1].template Get<float>(),
                         buf_[B3].template Get<float>(), cnt);           // S14a: a1（in-place B1，B3 释放）
            AscendC::Add(buf_[B3].template Get<float>(), buf_[B1].template Get<float>(),
                         buf_[B0].template Get<float>(), cnt);           // S14b: n_sum → B3（不用 B2——其 st hn 早存
                                                                        //   MTE3 读在飞，§10 槽位细化表）
            AscendC::Tanh<float, false, THNN_TANH_SUBSECTION>(
                buf_[B1].template Get<float>(), buf_[B3].template Get<float>(), cnt);   // S15: ng（红线分段）
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);    // RAW(B1)
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            CopyOutOne(coord, OUT_ST, B1, count, stOff_[2]);            // S16: 早存 st n 段（ng 仍被 S25 引用）

            // ─── Phase Z：zg = sigmoid(((gi_z+gh_z)+b1_z)+b2_z)；早存 st z 段 ───
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);  // WAR(B2/B4): S10/S6 MTE3 读毕 →
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);//   S17/S18/S19 MTE2 覆写
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);    // WAR(B2,B3,B4): S11/S15 读者 → 覆写
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            CopyInBrc(coord, IN_GI, B2, aISeg, segOff_[Z_]);            // S17: gi_z → B2
            CopyInBrc(coord, IN_GH, B3, aISeg, segOff_[Z_]);            // S18: gh_z → B3
            if (hasB1_) {                                               // S19: b1_z → B4（缺省 ZeroFill(B4)）
                CopyInBrc(coord, IN_B1, B4, aISeg, segOff_[Z_]);
            } else {
                ZeroFillBias(B4, count);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);    // RAW(B2,B3,B4)
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evMTE3toV);    // WAR(B2): S10 MTE3 读毕 → S20 Add1 V 覆写
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMTE3toV);   //   （in-place u1z 写 B2）
            AscendC::Add(buf_[B2].template Get<float>(), buf_[B2].template Get<float>(),
                         buf_[B3].template Get<float>(), cnt);           // S20a: u1z（in-place B2，B3 释放）
            AscendC::Add(buf_[B0].template Get<float>(), buf_[B2].template Get<float>(),
                         buf_[B4].template Get<float>(), cnt);           // S20b: u2z → B0（B2/B4 释放）
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);    // WAR(B2): S20b 读毕 → S21 覆写
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            if (hasB2_) {                                               // S21: b2_z → B2（缺省 ZeroFill(B2)）
                CopyInBrc(coord, IN_B2, B2, aISeg, segOff_[Z_]);
            } else {
                ZeroFillBias(B2, count);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);    // RAW(B2)
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Add(buf_[B0].template Get<float>(), buf_[B0].template Get<float>(),
                         buf_[B2].template Get<float>(), cnt);           // S22a: z_sum（in-place B0，B2 释放）
            {                                                           // S22b: zg → B3（SigmoidVF 真除法，
                                                                        //   Div 0-ULP；B0 释放）
                uint16_t repSig = static_cast<uint16_t>(
                    AscendC::CeilDivision(static_cast<int32_t>(cnt), static_cast<int32_t>(VL)));
                asc_vf_call<SigmoidVF<float>>(
                    (__ubuf__ float*)buf_[B3].template Get<float>().GetPhyAddr(),
                    (__ubuf__ float*)buf_[B0].template Get<float>().GetPhyAddr(),
                    cnt, VL, repSig);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);    // RAW(B3)
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            CopyOutOne(coord, OUT_ST, B3, count, stOff_[1]);            // S23: 早存 st z 段

            // ─── Phase HY：hy = ng + zg·(hx−ng)；早存 st hx 段（fp32 原样直存）───
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);    // WAR(B0): S22a 读毕 → S24 覆写
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            CopyInBrc(coord, IN_HX, B0, aISeg, 0);                      // S24: hx → B0
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);    // RAW(B0): S25 asc_vf_call 读
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evMTE3toV);    // WAR(B1): S16 MTE3 读毕 → S25 VF dst 覆写
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMTE3toV);
            {                                                           // S25: asc_vf_call<HyTailVF>（Sub+MulAddDst
                                                                        //   单链，读 B0(hx)/B1(ng)/B3(zg)）
                uint16_t repHy = static_cast<uint16_t>(
                    AscendC::CeilDivision(static_cast<int32_t>(cnt), static_cast<int32_t>(VL)));
                asc_vf_call<HyTailVF<float>>(
                    (__ubuf__ float*)buf_[B1].template Get<float>().GetPhyAddr(),  // dst: ng → hy（就地覆写）
                    (__ubuf__ float*)buf_[B3].template Get<float>().GetPhyAddr(),  // src0: zg
                    (__ubuf__ float*)buf_[B0].template Get<float>().GetPhyAddr(),  // src1: hx
                    cnt, VL, repHy);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);    // RAW(B1 hy, B0 hx 直存传递序：
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);   //   MTE2 写 B0 →(MTE2_V)→ V 读 B0（S25）
                                                                        //   →(V_MTE3)→ MTE3 读 B0（S26）
            CopyOutOne(coord, OUT_ST, B0, count, stOff_[3]);            // S26a: st hx 段原样直存
            CopyOutOne(coord, OUT_HY, B1, count, 0);                    // S26b: 写回 hy（两连 CopyOut 共用一次
                                                                        //   V_MTE3，MTE3 顺序执行）
        }

        // ===== 跨 tile 边界 Set：末轮跳过（adam 模式；MTE3_MTE2 护 MTE2 向 +
        // MTE3_V 护 V 向——上轮 CopyOut 读 B0–B3，本轮 Phase R 覆写）=====
        if (flat != end - 1) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evMTE3toV);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();   // Kernel 退出前排空所有流水线（范式要求；
                                        //   空 Tensor 短路路径同样经过）
}

// ---------------------------------------------------------------------------
// CopyInBrc — NDDMA 搬入（GM→UB），分段视图列偏移 colOff（DESIGN §10.7）。
//   off = 该输入 (B,H) 元素空间 tile 基址（CalcInputOffset，元素个数）+ colOff；
//   bias 的 batch 维 inputStrides=0 → loopSrcStride=0 随路广播（§9.6 产出表）。
// ---------------------------------------------------------------------------
template <typename T, int64_t RANK>
__aicore__ inline void ThnnFusedGruCellKernel<T, RANK>::CopyInBrc(
    const int64_t* coord, int inputIdx, int slot, int64_t aISeg, int64_t colOff)
{
    AscendC::NdDmaDci();      // ⛔ 搬运前刷新 NDDMA Cache(32KB)：多核必调、单核建议保留
                              //   （broadcast-standard-kernel-template §4.1 NDDMA 约束）
    int64_t k = td_->split.axis;
    int64_t off = CalcInputOffset(coord, td_->inputStrides[inputIdx], RANK) + colOff;  // 元素个数
    const int64_t* dstShape = td_->maxBroShape;

    auto params = nddmaParams_[inputIdx];      // Init 预计算静态五字段（§10.4）
    int64_t kNd = RANK - 1 - k;                // 切分轴的 NDDMA 维号（nd=0 为最内维，三原则 3）
    int64_t inner = 1;
    for (int64_t nd = 0; nd < ND; nd++) {
        if (nd == kNd) params.loopInfo.loopSize[nd] = aISeg;   // 切分轴按本 tile 长度覆写（末块 = aITail）
        params.loopInfo.loopDstStride[nd] = inner;             // UB 侧紧凑排布（tile 连续，供 V 计算整段消费）
        inner *= params.loopInfo.loopSize[nd];
    }

    static constexpr AscendC::NdDmaConfig cfg = { false, AscendC::NdDmaConfig::unsetPad,
                                                  AscendC::NdDmaConfig::unsetPad, false };

    if constexpr (RANK <= MAX_NDDMA_DIMS) {    // RANK=4 恒真：单次 DataCopy 覆盖全部维
        AscendC::DataCopy<T, ND, cfg>(
            buf_[slot].template Get<T>(), gmIn_[inputIdx][off], params);
    } else {                                    // >5 维：nddmaOuterIters 逐段搬运（本算子静态不可达，
                                                //   范式模板形状保留，§6.2 注 1）
        AscendC::LocalTensor<T> buf = buf_[slot].template Get<T>();
        int64_t elemBase = off;
        for (int64_t oi = 0; oi < nddmaOuterIters_[inputIdx]; oi++) {
            int64_t elemAdj = 0, tmp = oi;
            for (int64_t d = RANK - nddmaDims_ - 1; d >= k; d--) {
                int64_t sz = (d == k) ? aISeg : dstShape[d];
                elemAdj += (tmp % sz) * td_->inputStrides[inputIdx][d];
                tmp /= sz;
            }
            AscendC::DataCopy<T, ND, cfg>(
                buf[oi * inner], gmIn_[inputIdx][elemBase + elemAdj], params);
        }
    }
}

// ---------------------------------------------------------------------------
// CopyOutOne — DataCopyPad 搬出（UB→GM），分段视图列偏移 colOff（hy=0；st 段
// = stOff_[c]，DESIGN §10.8 路径决策表）。
//   off = 该输出 (B,H) 元素空间 tile 基址 + colOff；rowStride：hy=H、st=5H
//   （§7.2 outputStrides）；rowElems = 行内连续元素数（k=3 → count=aISeg 段长；
//   否则 H 全宽）；tileRows = count / rowElems。
// ---------------------------------------------------------------------------
template <typename T, int64_t RANK>
__aicore__ inline void ThnnFusedGruCellKernel<T, RANK>::CopyOutOne(
    const int64_t* coord, int outputIdx, int slot, int64_t count, int64_t colOff)
{
    int64_t off = CalcOutputOffset(coord, td_->outputStrides[outputIdx], RANK) + colOff;  // 元素个数
    const int64_t rowStride = td_->outputStrides[outputIdx][RANK - 2];   // 行 stride（元素）
    const int64_t H = td_->maxBroShape[RANK - 1];
    const int64_t rowElems = (td_->split.axis == RANK - 1) ? count : H;  // k=3 单行段 / 其余全宽行
    const int64_t tileRows = count / rowElems;
    const int64_t rowBytes = rowElems * sizeof(T);
    const bool rowContig = (rowStride == rowElems);                      // hy 恒真（stride H == 段宽 H）

    AscendC::DataCopyExtParams extParams;
    extParams.rsv = 0;                            // ⛔ 永远显式末尾补 0（datacopypad-rules 陷阱表）
    if (rowContig || tileRows == 1) {
        // 路径 1（单块连续）：UB 源 = buffer 基址（32B 对齐 ✓）；blockLen 有效
        // 字节不要求 32B 对齐（硬件只写有效字节）
        extParams.blockCount = 1;
        extParams.blockLen   = (uint32_t)(count * sizeof(T));
        extParams.srcStride  = 0;
        extParams.dstStride  = 0;
        AscendC::DataCopyPad(gmOut_[outputIdx][off], buf_[slot].template Get<T>(), extParams);
    } else if (rowBytes % AscendC::ONE_BLK_SIZE == 0) {
        // 路径 2（多块 2D）：st 段多行 tile，行 32B 对齐 ⇒ UB 行连续即 32B 节距
        // （srcStride=0 正确）；GM 侧 gap = 行 stride 字节 − blockLen =
        // (5H−H)·sizeof(T)（gap 语义：块尾→下一块块头）
        extParams.blockCount = (uint16_t)tileRows;
        extParams.blockLen   = (uint32_t)rowBytes;
        extParams.srcStride  = 0;
        extParams.dstStride  = (rowStride - rowElems) * (int64_t)sizeof(T);
        AscendC::DataCopyPad(gmOut_[outputIdx][off], buf_[slot].template Get<T>(), extParams);
    } else {
        // 路径 3（rowBytes 非 32B 对齐的多行 tile）：由 Host 切分耦合约束消除——
        // kernel 侧不可达。防御性 fail-fast（Host 违约时不静默写错 GM；
        // DataCopyPad UB 源起始地址必须 32B 对齐，逐行回退不可行）。
        ASCENDC_ASSERT(false, {
            KERNEL_LOG(KERNEL_ERROR, "unaligned multi-row st tile (rowBytes=%ld) forbidden by tiling",
                       (long)rowBytes);
        });
    }
}

// ---------------------------------------------------------------------------
// ZeroFillBias — 缺省 bias ≡ 全零段（aclnn 空指针，§2.1）：fp32 计算域直接
// 置零，门控加法链保持 operand 结构不变（§9.3「流内以全零段参与」；
// ZeroFill 为 V 写，目标槽无在飞 MTE3 读，免同步）。
// ---------------------------------------------------------------------------
template <typename T, int64_t RANK>
__aicore__ inline void ThnnFusedGruCellKernel<T, RANK>::ZeroFillBias(int slot, int64_t count)
{
    AscendC::Duplicate(buf_[slot].template Get<float>(), (float)0.0, (int32_t)count);
}

// ---------------------------------------------------------------------------
// HyTailVF 实现（声明见上；adam MulAddVF 逐行 + SDK 已验证的 Reg::Sub 签名，
// DESIGN §10.5 / §11.1 逐行一致）
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void HyTailVF(
    __ubuf__ T* dstAddr,        // dst: ng → hy（就地覆写）
    __ubuf__ T* src0Addr,       // src0: zg
    __ubuf__ T* src1Addr,       // src1: hx
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> srcReg0, srcReg1, dstReg, tmpReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(srcReg0, src0Addr, aReg);         // zg
        AscendC::Reg::LoadAlign(srcReg1, src1Addr, aReg);         // hx
        AscendC::Reg::LoadAlign(dstReg, dstAddr, aReg);           // ng（旧值读入）
        AscendC::Reg::Sub(tmpReg, srcReg1, dstReg, mask);         // t = hx − ng（寄存器链内，不落 UB）
        AscendC::Reg::MulAddDst(dstReg, srcReg0, tmpReg, mask);   // dst = zg×t + dst（硬件融合）
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);    // hy 就地覆写
    }
}

// ---------------------------------------------------------------------------
// SigmoidVF 实现（声明见上；SDK sigmoid_3510_impl.h SigmoidImplVF 同构，唯一
// 差异：Div 步带 THNN_DIV_0ULP 模式 —— correctly-rounded 误差补偿除法）
// ---------------------------------------------------------------------------
template <typename T>
__simd_vf__ inline void SigmoidVF(
    __ubuf__ T* dstAddr,        // dst: gate（rg / zg）
    __ubuf__ T* srcAddr,        // src: 门预激活和（fp32 计算域）
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> srcReg, dstReg, tmpReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(srcReg, srcAddr, aReg);           // x（门预激活和）
        AscendC::Reg::Muls(dstReg, srcReg, -1.0f, mask);          // −x
        AscendC::Reg::Exp(tmpReg, dstReg, mask);                  // e^{−x}
        AscendC::Reg::Adds(tmpReg, tmpReg, 1.0f, mask);           // 1 + e^{−x}
        AscendC::Reg::Duplicate(dstReg, 1.0f, mask);              // 分子 1
        AscendC::Reg::Div<T, &THNN_DIV_0ULP>(dstReg, dstReg, tmpReg, mask);  // 1/(1+e^{−x})，0-ULP 真除法
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);    // gate
    }
}

#endif // THNN_FUSED_GRU_CELL_KERNEL_H
