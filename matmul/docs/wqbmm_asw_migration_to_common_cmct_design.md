# wqbmm_asw 组件迁入 matmul/common/cmct 方案

> 说明：本组件即 `matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/wqbmm_cmct/` 下的自研 ASW 组件，
> 文档及迁移后产物统一以 **wqbmm_asw** 命名（原 wqbmm_cmct 叫法废弃）；下文中 `wqbmm_cmct_*` 均为当前仓库中的实际文件名。

## 目标

将 `matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/wqbmm_cmct/` 下 8 个头文件全部按层迁入
`matmul/common/cmct/`，命名空间从 `WeightQuantBatchMatmulV2::Arch35::WqbmmCmct` 改为 `Cmct::Gemm[::Block/::Kernel]`，
并最大限度复用公共库已有代码。算子侧只保留入口 `weight_quant_batch_matmul_v2_asw_cmct.h`。

## 已确认的公共库事实（调查结论）

- 分层：`utils/ policy/ block/ kernel/ epilogue/ prologue/ tile/`；quant 类组件不建子目录，以文件名区分
  （先例：`block/block_scheduler_qbmm.h`、`kernel/kernel_qbmm_cube.h`、`block/block_mmad_a8w8_fixpipe_quant.h`）。
- 命名空间：policy/scheduler tag/coord/layout 等在 `Cmct::Gemm`；block 实现类在 `Cmct::Gemm::Block`；
  kernel 类在 `Cmct::Gemm::Kernel`。
- include 方式：引用方写 `#include "cmct/<layer>/<file>.h"`；构建时 `cmake/gen_ops_info.cmake:536` 把整个
  `matmul/common/cmct` 拷到 build 树（UT 由 `cmake/ut.cmake:494` 同样拷贝），**新增/删除文件无需改 CMake，
  但需重跑 cmake 让拷贝生效**。
- 调度器扩展既定模式：tag 在 `block/block_scheduler_policy.h`（空 struct），selector 基模板在
  `block/block_scheduler_utils.h:28`（7 参 `BlockSchedulerSelector`，含 `WINDOW_LEN=4UL`），
  本体+偏特化注册放本体头文件末尾（先例：`block/block_scheduler_qbmm.h:314`）。
- `utils/layout_utils.h` 已有 `layout::RowMajor/ColumnMajor` 与 `TagToTrans`——wqbmm_cmct_layout.h 完全冗余。
- `utils/coord_utils.h:63 GetOffsetForNDLayout` 在 `nonContinuousParams={0,1,1}`、`isSplitSingleK=false` 时
  逐行退化为 wqbmm 的 `GetOffsetNd`（已逐分支核对）——wqbmm_cmct_coord.h 可整体删除。
- `block_scheduler_utils.h` 已有 `WINDOW_LEN = 4UL` 与 `GetPerBlockNum`。
- 公共库 **没有** per-channel fixpipe 随路反量化的 pingpong mmad（`BlockMmadA8W8FixpipeQuant` 是另一框架，
  不可直接复用），也没有 bool/枚举驱动的 SetL2CacheHint 公共 helper（kernel_qbmm_mx.h 是就地手写）。
- 公共库约束：cmct 头文件**不得 include 算子自己的头**（如 `weight_quant_batch_matmul_v2_arch35_tiling_data.h`）。
  当前 wqbmm scheduler/utils 直接依赖 `wqbmmv2_tiling::WqbmmV2AswBasicTilingData` 和 `L2CacheMode`，
  迁移时必须切断（见下）。

## 文件去向总表

| 现文件（wqbmm_cmct/） | 去向 | 复用/处理方式 |
|---|---|---|
| `wqbmm_cmct_layout.h` | **删除** | 全部用 `utils/layout_utils.h` 的 `Cmct::Gemm::layout::RowMajor/ColumnMajor` + `TagToTrans` |
| `wqbmm_cmct_coord.h` | **删除** | 改用 `utils/coord_utils.h` 的 `GetOffsetForNDLayout(coord, shape, transA, transB, isBias, {0,1,1}, blockShape, false)` |
| `wqbmm_cmct_utils.h` | **删除** | 枚举 `WqbmmAntiQuantMode` → `policy/dispatch_policy.h`；`SetL2CacheHint` 改 bool 签名 → `utils/device_utils.h`；枚举→bool 映射上移到算子入口 |
| `wqbmm_cmct_policy.h` | 拆分后删除 | tag `WqbmmAswtScheduler` → `block/block_scheduler_policy.h`；policy `WqbmmMatmulWithoutQuePolicy` → `policy/dispatch_policy.h`；自家 selector 前向声明废弃（用公共基模板） |
| `wqbmm_cmct_block_scheduler.h` | → `block/block_scheduler_wqbmm_asw.h` | 移入 `Cmct::Gemm::Block`；tiling 依赖改嵌套模板 `Params<TilingData>`（类型推导，无 void* 抹型）；`WINDOW_LEN` 用 `block_scheduler_utils.h` 的；末尾注册公共 `BlockSchedulerSelector` 偏特化 |
| `wqbmm_cmct_block_mmad.h` | → `block/block_mmad_a16w8_fixpipe_antiquant.h` | 移入 `Cmct::Gemm::Block`；工具函数去掉 `Cmct::Gemm::` 前缀（嵌套命名空间直接可见）；无公共替代，本体搬移 |
| `wqbmm_cmct_block_mmad_builder.h` | → `block/block_mmad_wqbmm_asw_builder.h` | 移入 `Cmct::Gemm::Block`；`TagToTrans` 用公共版；不复用公共 builder（其 enable_if 清单与 `AscendC::MatmulType` 产出与本 mmad 接口不兼容） |
| `wqbmm_cmct_kernel.h` | → `kernel/kernel_wqbmm_asw_without_que.h` | 移入 `Cmct::Gemm::Kernel`；offset 改调公共 `GetOffsetForNDLayout`；L2 hint 改调公共 bool 版 helper |
| `weight_quant_batch_matmul_v2_asw_cmct.h`（算子侧，位置不动） | 原地更新 | include 与符号名全部换公共库；负责 tiling→scheduler Params（含 L2 枚举→bool 映射） |

## 步骤 1：公共库小件增补（3 处）

1. `policy/dispatch_policy.h`（`Cmct::Gemm`）追加：
   - `enum class WqbmmAntiQuantMode : uint8_t { PER_TENSOR = 0, PER_CHANNEL = 1 };`（保留原名，调用点零改动）
   - `WqbmmMatmulWithoutQuePolicy<SingleCoreShape, ANTIQUANT_MODE>`：成员与现 wqbmm_cmct_policy.h 完全一致
     （`fullLoadMode/antiQuantMode/enablePerTensorScale/enablePerChannelScale`），默认 `SingleCoreShape = AscendC::Shape<_0,_0,_0,_0>`。
2. `block/block_scheduler_policy.h`（`Cmct::Gemm`）追加空 tag：
   `struct WqbmmAswtScheduler { static constexpr uint64_t FULL_LOAD_MODE = 0; };`
   ——不复用 `BuiltInAswtScheduler<0>`：mat_mul_v3 的 `block_scheduler_aswt.h` 已对 `BuiltInAswtScheduler<0>`
   注册了偏特化，共用同一 tag 会在"两个头同时可见"时产生二义性，专用 tag 一行成本、零风险。
3. `utils/device_utils.h`（`Cmct::Gemm`）追加 bool 签名 helper（逻辑照抄现 wqbmm_cmct_utils.h 的
   `SetL2CacheHint`，仅把枚举参数换成两个 bool）：

   ```cpp
   template <typename xType, typename wType>
   __aicore__ inline void SetL2CacheHint(bool aL2CacheDisable, bool bL2CacheDisable,
                                         AscendC::GlobalTensor<xType>& aGlobal, AscendC::GlobalTensor<wType>& bGlobal)
   {
   #if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
       if (aL2CacheDisable) { aGlobal.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE); }
       if (bL2CacheDisable) { bGlobal.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE); }
   #endif
   }
   ```

## 步骤 2：迁移 scheduler → `block/block_scheduler_wqbmm_asw.h`

- 命名空间 `Cmct::Gemm::Block`；类名保留 `WqbmmBlockSchedulerAswt`（减少 diff）。
- 切断算子 tiling 依赖：
  - 删除 `#include "../weight_quant_batch_matmul_v2_arch35_tiling_data.h"`；
  - `Params` 改为嵌套模板 `template <class TilingData> struct Params { const TilingData* tilingData; bool
    aL2CacheDisable{false}; bool bL2CacheDisable{false}; }`（实施时对原方案的调整：`const void*` 抹型后
    下游无法在不点名算子类型的前提下还原指针类型，改为全链路模板参数推导——scheduler 的 Params 与 ctor、
    kernel 的 Params 与 `operator()` 均为 `TilingData` 模板，由算子入口在实参中一次性指定类型）；
  - 构造函数同为 `template <class TilingData>` 模板，直接经 `params.tilingData->` 读字段
    （mL1/nL1/kL1/baseM/baseN/baseK/mmadParam/l1BufferNum/l0cDB/ubDB/mBaseTailSplitCnt/nBaseTailSplitCnt/
    mTailMain/nTailMain/mTailCnt/nTailCnt，duck typing，实例化时才解析类型）；
  - 成员 `l2CacheDisable_`（枚举类型）删除，改为直接存两个 bool；
    `GetAL2CacheDisable()/GetBL2CacheDisable()` 改为直接返回这两个 bool（枚举比较逻辑移到算子入口，见步骤 5）。
- 复用：删本地 `WINDOW_LEN`，用 `block_scheduler_utils.h` 的；`CeilDiv/Min/Max` 去掉 `Cmct::Gemm::` 前缀
  （`Cmct::Gemm::Block` 嵌套于 `Cmct::Gemm`，直接可见）。
- 文件末尾注册公共 selector 偏特化（替代自家 `WqbmmBlockSchedulerSelector`）：

  ```cpp
  template <class ProblemShape_, class L1TileShape_, class L0TileShape_, bool TransA_, bool TransB_>
  struct BlockSchedulerSelector<ProblemShape_, L1TileShape_, L0TileShape_, WqbmmAswtScheduler, TransA_, TransB_> {
      using SchedulerOp = WqbmmBlockSchedulerAswt<ProblemShape_, L1TileShape_, L0TileShape_>;
  };
  ```

- include：`cmct/block/block_scheduler_policy.h`（tag）、`cmct/block/block_scheduler_utils.h`（基模板+WINDOW_LEN）、
  `cmct/utils/common_utils.h`。

## 步骤 3：迁移 block mmad → `block/block_mmad_a16w8_fixpipe_antiquant.h`

- 命名空间 `Cmct::Gemm::Block`；类名保留 `WqbmmBlockMmad`。
- 内容不变，仅：
  - 所有 `Cmct::Gemm::` 前缀删除（同嵌套命名空间）；`WqbmmAntiQuantMode` 来自 `policy/dispatch_policy.h`，
    经 `Cmct::Gemm` 直接可见；
  - include 换成 `cmct/utils/arch.h`、`cmct/utils/common_utils.h`、`cmct/utils/quant_batch_matmul_constant.h`、
    `cmct/utils/tuple_utils.h`、`cmct/policy/dispatch_policy.h`；
  - 不继承/偏特化公共 `BlockMmad` 基模板——其 enable_if policy 清单不覆盖本 policy，且公共版无
    per-channel 随路反量化概念；保持独立类（与 `BlockMmadA8W8FixpipeQuant` 先例一致）。

## 步骤 4：迁移 builder → `block/block_mmad_wqbmm_asw_builder.h`

- 命名空间 `Cmct::Gemm::Block`；`WqbmmTensorType`、`WqbmmBlockMmadBuilder` 类名保留。
- `TagToTrans` 改用 `cmct/utils/layout_utils.h` 的公共版（RowMajor→false / ColumnMajor→true 语义一致）；
  include `cmct/utils/layout_utils.h` + 步骤 3 的 mmad 头。

## 步骤 5：迁移 kernel → `kernel/kernel_wqbmm_asw_without_que.h`

- 命名空间 `Cmct::Gemm::Kernel`；类名保留 `WqbmmKernelMatmul`。
- `GetOffsetNd(...)` 调用改为：

  ```cpp
  auto blockOffset = GetOffsetForNDLayout(blockCoord, problemShape_, transA, transB, isBias_,
                                          {0, 1, 1}, blockShape, false);
  ```

  （`{0,1,1}` = sliceM 0 / srcNdStride 1 / innerBatch 1 时公共版逐行等价于原自研版，已核对四个 offset 全部分支；
  `blockShape` 是现成的局部变量，满足非 const 引用形参。）
- `SetL2CacheHint<AType, BType>(bs.l2CacheDisable_, aGlobal_, bGlobal_)` 改为
  `SetL2CacheHint(bs.GetAL2CacheDisable(), bs.GetBL2CacheDisable(), aGlobal_, bGlobal_)`（步骤 1 的 bool 版，
  同 `Cmct::Gemm` 可见）。
- include：`cmct/utils/coord_utils.h`、`cmct/utils/common_utils.h`、`cmct/utils/device_utils.h`、
  步骤 2/3/4 的头；删除对 `wqbmm_cmct_*` 与算子 tiling 头的 include。

## 步骤 6：算子入口 `weight_quant_batch_matmul_v2_asw_cmct.h` 更新（位置不动）

- include：`cmct/utils/layout_utils.h`、`cmct/utils/integral_constant.h`、`cmct/utils/common_utils.h`、
  `cmct/policy/dispatch_policy.h`、`cmct/block/block_scheduler_policy.h`、
  `cmct/block/block_mmad_wqbmm_asw_builder.h`、`cmct/kernel/kernel_wqbmm_asw_without_que.h`；
  保留 `../weight_quant_batch_matmul_v2_constant.h` 与 `weight_quant_batch_matmul_v2_arch35_tiling_data.h`。
- 符号替换：
  - `layout::ColumnMajor/RowMajor` → `Cmct::Gemm::layout::...`（`using namespace WqbmmCmct;` 删除）；
  - `WqbmmAntiQuantMode`、`WqbmmMatmulWithoutQuePolicy`、`WqbmmAswtScheduler` → `Cmct::Gemm::` 限定；
  - `Cmct::Gemm::MatmulShape` 已在使用，不变。
- schParams 填充增加 L2 枚举→bool 映射（原 scheduler 内 `GetAL2CacheDisable` 的比较逻辑上移）：

  ```cpp
  const auto l2 = basicTiling.l2CacheDisable;
  using L2Mode = wqbmmv2_tiling::L2CacheMode;
  bool aL2Dis = (l2 == L2Mode::ALL_L2_CACHE_DISABLE || l2 == L2Mode::A_L2_CACHE_DISABLE);
  bool bL2Dis = (l2 == L2Mode::ALL_L2_CACHE_DISABLE || l2 == L2Mode::B_L2_CACHE_DISABLE);
  // schParams = {&basicTiling, aL2Dis, bL2Dis}
  ```

- `weight_quant_batch_matmul_v2.cpp`（kernel 入口）无需改动（只 include asw_cmct.h）。

## 步骤 7：删除与验证

1. `git rm -r matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/wqbmm_cmct/`（8 个文件）。
2. grep 验证：全仓无 `wqbmm_cmct`、`WqbmmCmct`、`GetOffsetNd`、`WQBMM_` 残留；
   无对 `weight_quant_batch_matmul_v2_arch35_tiling_data.h` 的 cmct 目录内引用（公共库纯度检查：
   `grep -rn "weight_quant_batch_matmul_v2" matmul/common/cmct/` 应为空）。
3. 对全部改动文件跑 `clang-format -i`（仓库 .clang-format，120 列）。
4. 编译验证（当前 build 树 `ENABLE_TEST=FALSE`，需要重新配置）：
   - 重跑 cmake（让 `gen_ops_info.cmake` 重新拷贝 cmct 目录到 build 树）后全量构建；
   - 重点跑 `tests/ut/op_kernel/test_weight_quant_batch_matmul_v2.cpp`（`__CCE_KT_TEST__` CPU 调试编译会
     实例化整条 asw_cmct 链路，是最有效的编译验证）+ host 侧 adaptive_sliding_window tiling UT。

## 风险与说明

- **tiling duck typing**：scheduler 经嵌套模板 `Params<TilingData>` 读 `WqbmmV2AswBasicTilingData` 字段，
  字段名拼写错误只能在实例化时发现——靠步骤 7 的 kernel UT 兜底。
- **selector 冲突**：`WqbmmAswtScheduler` 专用 tag 与 mat_mul_v3 的 `BuiltInAswtScheduler` 体系互不干扰；
  两算子 kernel 独立编译，即使 tag 相同也不会 ODR 冲突，专用 tag 只是更干净。
- **mat_mul_v3 的 `block_scheduler_aswt.h`（BlockSchedulerAswtBuiltIn）与本次迁移的 wqbmm ASW scheduler
  功能重叠**：两者 tiling 结构不同，本次不做统一（非目标），后续可独立立项收敛。
- **类名保留 Wqbmm 前缀**（`WqbmmBlockMmad` 等）是有意的：最小 diff、审查聚焦迁移本身；
  如后续要统一命名风格（如 `BlockMmadA16W8FixpipeAntiquant`）可单独做。
