/* gemma_rms_norm_v2 — broadcast 半边 Tiling 落地（host 端 .cpp）。
 *
 * 复合算子 class = broadcast + reduce / Ascend950 / arch35 / RegBase。
 *
 * 本 .cpp 落地 broadcast 标准 Tiling 流程的「调用点」，与 tiling_func.h 的自由函数定义配套：
 *   PadAndSqueeze → CheckBroadcastShape → PrecomputeInputStrides → FindSplitAxis → MultiCoreSplit。
 *
 * ⚠ H16 / trap-021（256B 对齐安全口径）：FindSplitAxis 的单 tile 上界必须用
 *   per_buf_elems_safe = floor(per_buf_elems / 64) * 64（向下对齐到 64 元素 = 256B / fp32），
 *   绝不用未对齐的 per_buf_elems(_dyn|_raw)——否则 fp32 VF LoadAlign 末段 256B 块读越界（errcode 341 / 507035）。
 */

#include "gemma_rms_norm_v2_tiling_func.h"

namespace gemma_tiling {

// BroadcastTilingResult：broadcast 半边 Tiling 调用结果（供 op_host 写 POD / UT 断言）。
struct BroadcastTilingResult {
    int64_t squeezedRank;        // PadAndSqueeze 压缩后轴数
    bool    shapeCompatible;     // CheckBroadcastShape 广播兼容
    int64_t perBufElems;         // 未对齐 per_buf 元素数（审计）
    int64_t perBufElemsSafe;     // 对齐安全口径（FindSplitAxis 真正使用的上限）
    int64_t splitAxis;           // FindSplitAxis 选中的切轴（A 轴）
    int64_t usedCoreNum;         // MultiCoreSplit 实际核数
};

// RunBroadcastTiling：执行 broadcast 半边 Tiling 全流程（host TilingFunc 复用此调用序）。
//   xShape/xRank：x 形状；gammaShape/gammaRank：gamma 形状；netBytes：扣 cacheBuf 后 UB 净预算；
//   coreNum：可用核数；axisType/axisNum：reduce 4 步归一化后的轴类型序列（A/R）。
//   inStride/outStride：[slot][axis] 输出，由 PrecomputeInputStrides 填。
inline BroadcastTilingResult RunBroadcastTiling(
        int64_t xShape[], int64_t xRank,
        const int64_t gammaShape[], int64_t gammaRank,
        int64_t netBytes, int64_t coreNum,
        const int axisType[], int64_t axisNum,
        const int64_t shapeF[], int64_t mPrefix,
        int64_t inStride[][8], int64_t outStride[][8]) {
    BroadcastTilingResult r{};

    // Step1：压缩 size-1 轴（降坐标系 rank）。
    r.squeezedRank = PadAndSqueeze(xShape, xRank);

    // Step2：gamma vs x 广播兼容校验（trap-031）。
    r.shapeCompatible = CheckBroadcastShape(xShape, r.squeezedRank, gammaShape, gammaRank);

    // Step3：逐输入 stride 预计算入 TilingData（kernel 主循环直读不重算，B6）。
    PrecomputeInputStrides(shapeF, xRank, mPrefix, inStride, outStride);

    // Step4：256B 对齐安全口径——per_buf_elems → per_buf_elems_safe（向下对齐 64 元素）。
    //   per_buf_elems 取净预算按 fp32 4B / 物理槽峰值平摊（与 PerBufElemsCap 同口径）。
    int64_t per_buf_elems = (netBytes / (kPoolSlots <= 0 ? 1 : kPoolSlots)) / kSizeofFp32;
    int64_t per_buf_elems_safe = (per_buf_elems / kVfOneRepeatElems) * kVfOneRepeatElems;  // floor(/64)*64
    if (per_buf_elems_safe < kVfOneRepeatElems) {
        per_buf_elems_safe = kVfOneRepeatElems;   // 守卫：至少一个 256B 块
    }
    r.perBufElems     = per_buf_elems;
    r.perBufElemsSafe = per_buf_elems_safe;

    // Step5：FindSplitAxis 用 per_buf_elems_safe 作单 tile 上界（禁用未对齐 per_buf_elems）。
    SplitAxisResult sa = FindSplitAxis(axisType, axisNum, per_buf_elems_safe);
    r.splitAxis = sa.axis;

    // Step6：多核切分（只切 A，Normal 模板）。
    int64_t aSplitChunkCnt = 1;
    for (int64_t k = 0; k < axisNum; k += 2) {
        if (axisType[k] == AX_A) {
            aSplitChunkCnt = aSplitChunkCnt;   // outerAProd 由 ComputeALoopCntTotal 在主流程合并，此处占位
        }
    }
    MultiCoreSplitResult mc = MultiCoreSplit(coreNum > 0 ? coreNum : 1, coreNum);
    r.usedCoreNum = mc.usedCoreNum;

    return r;
}

}  // namespace gemma_tiling
