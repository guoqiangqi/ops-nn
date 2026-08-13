# WQBMMV2 ASW CMCT tiling 直传（&tilingData）改造技术方案

## 1. 背景与目标

当前 `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_cmct.h` 中，装配 cmct kernel 的
`Params` 时必须先手工构造一个 `WQBmmTiling wqParams{...}`（约 24 个字段的逐项映射：
uint64→uint32 窄化、`kAL1 = stepKa * baseK` 现算、`nBufferNum = 2` 硬编码、
`antiQuantType` 模板参数映射为 `QuantMode` 等），再按值塞进 `Params`。

而 mat_mul_v3 的 `mat_mul_pingpong_basic_cmct.h` 可以直接写：

```cpp
Params params = {{tilingData.m, tilingData.n, tilingData.k, batch},
                 {aGM, bGM, cGM, biasGM, nullptr, nullptr, x3GM},
                 {},
                 {&tilingData}};
```

原因：mat_mul_v3 的 scheduler Params 是"指向 host tiling 结构体的指针"
（`block_scheduler_aswt.h:97` 的 `const MatMulV3BasicTilingData* tilingData`），
kernel 内部自行解引用；而 WQBMM 的 `WeightQuantBmmV2AswCubeKernel::Params` 第 4 个成员是
kernel 自定义的**值类型** `WQBmmTiling`（`weight_quant_batch_matmul_v2_asw_cube_kernel.h:72-104`），
与 host 侧 `WeightQuantBatchMatmulV2ASWTilingDataParams` 布局不一致，只能手工转换。

**目标**：重新设计 tiling 结构体与 kernel Params，使 asw_cmct.h 能以
`{&tilingData}`（或 `{&tilingData->xxx}`）的指针方式把 tiling 透传下去，消除 wqParams 适配层。

## 2. 现状梳理

### 2.1 host 侧 tiling 结构体（`weight_quant_batch_matmul_v2_arch35_tiling_data.h:95-104`）

```cpp
struct WeightQuantBatchMatmulV2ASWTilingDataParams {   // #pragma pack(8)
    uint32_t hasBias;
    uint32_t mTailTile;
    uint32_t nTailTile;
    L2CacheMode l2CacheDisable;                        // uint32_t
    uint32_t shiftValue;
    uint32_t reserved1;
    AscendC::tiling::TCubeTiling matmulTiling;         // M/N/Ka/baseM/baseN/baseK/stepKa/stepKb/dbL0C/isBias...
    WeightQuantBatchMatmulV2BatchParams params;        // uint64 batchA/B/C, batchA1..C4, biasWithBatch
};
```

### 2.2 该结构体的消费方（改动影响面）

| 消费方 | 说明 |
| --- | --- |
| `weight_quant_batch_matmul_v2_asw_cmct.h` | 本次改造对象（cmct 路径，WQBMMV2_ASW_CMCT=1） |
| `weight_quant_batch_matmul_v2_adaptive_sliding_window.h` | 旧手写 ASW kernel（WQBMMV2_ASW_CMCT=0 回退路径） |
| `weight_quant_batch_matmul_v2_iterbatch.h` / `_iterbatch_block.h` | iterbatch 模板共用同一 tiling 结构体 |
| `weight_quant_batch_matmul_v2_asw_block.h` / `_kernel_util.h` | ASW 分块/工具函数 |
| `weight_quant_batch_matmul_v2.cpp` | `REGISTER_TILING_DEFAULT` / `GET_TILING_DATA_WITH_STRUCT` |

结论：**不能原地重排/改类型已有字段**，否则旧 ASW 回退路径和 iterbatch 全部要跟着改。
安全做法是**在尾部追加**一个为 cmct 设计的新子结构。

### 2.3 kernel 侧真正需要的字段（`WeightQuantBmmV2AswCubeKernel` 内 `wqbmmParams` 的全部使用点）

- 调度/batch 广播：`batchA1..A4, batchB1..B4, batchC1..C4`（uint32 即可，checker 限制单维 ≤ 65535）、`biasThreeDim`（即 host 的 `biasWithBatch`）；
- mmad 初始化：`kAL1, kBL1, nBufferNum, baseM, baseN, baseK, isBias, dbL0C, x2QuantMode, shiftValue`；
- L2 控制：`l2CacheDisable`；
- scheduler（`BlockSchedulerQuantBatchMatmulV3::Params`，`block_scheduler_qbmm.h:69-78`）：
  `baseM, baseN, mTailTile, nTailTile, mBaseTailSplitCnt, nBaseTailSplitCnt, mTailMain, nTailMain`（8 × int64）。

## 3. 方案设计

### 3.1 推荐方案：共享 POD 子结构 + kernel Params 改指针

#### 步骤 1：在共享头文件中新增 cmct 专用 tiling 块

在 `weight_quant_batch_matmul_v2_arch35_tiling_data.h`（host/kernel 共同包含）新增：

```cpp
#pragma pack(push, 8)
// 与 WeightQuantBmmV2AswCubeKernel 消费字段一一对应，host 填好后 kernel 零转换使用
struct WeightQuantBatchMatmulV2AswCmctTilingParams {
    // --- kernel WQBmmTiling 部分（原 wqParams 的 24 个 uint32 字段） ---
    uint32_t batchA1 = 0;
    uint32_t batchA2 = 0;
    uint32_t batchA3 = 0;
    uint32_t batchA4 = 0;
    uint32_t batchB1 = 0;
    uint32_t batchB2 = 0;
    uint32_t batchB3 = 0;
    uint32_t batchB4 = 0;
    uint32_t batchC1 = 0;
    uint32_t batchC2 = 0;
    uint32_t batchC3 = 0;
    uint32_t batchC4 = 0;
    uint32_t biasThreeDim = 0;   // 原 biasWithBatch
    uint32_t x2QuantMode = 0;    // host 按 antiQuantType 填 QuantMode::PERTENSOR_MODE/PERCHANNEL_MODE
    uint32_t kAL1 = 0;           // host 预算：stepKa * baseK
    uint32_t kBL1 = 0;           // host 预算：stepKb * baseK
    uint32_t nBufferNum = 2;     // A/B L1 双 buffer，常量
    uint32_t baseM = 0;
    uint32_t baseN = 0;
    uint32_t baseK = 0;
    uint32_t isBias = 0;
    uint32_t dbL0C = 0;
    uint32_t shiftValue = 0;
    uint32_t l2CacheDisable = 0;
    // --- scheduler 部分（对应 BlockSchedulerQuantBatchMatmulV3::Params 的 8 个 int64） ---
    int64_t schBaseM = 0;
    int64_t schBaseN = 0;
    int64_t schMTailTile = 0;
    int64_t schNTailTile = 0;
    int64_t schMBaseTailSplitCnt = 1;  // 本场景固定 1
    int64_t schNBaseTailSplitCnt = 1;  // 本场景固定 1
    int64_t schMTailMain = 0;
    int64_t schNTailMain = 0;
};
#pragma pack(pop)
```

然后把它**追加**为 `WeightQuantBatchMatmulV2ASWTilingDataParams` 的最后一个成员：

```cpp
struct WeightQuantBatchMatmulV2ASWTilingDataParams {
    ... 已有字段保持不变 ...
    WeightQuantBatchMatmulV2BatchParams params;
    WeightQuantBatchMatmulV2AswCmctTilingParams cmctParams;  // 新增，尾部追加
};
```

要点：

- 所有"派生值"（kAL1/kBL1、x2QuantMode、nBufferNum、尾块固定值）在 host tiling 阶段算好，
  kernel 侧不再有任何换算逻辑；
- 字段类型直接用 kernel 最终消费的宽度（uint32/int64），窄化发生在 host（batch 单维 ≤ 65535，
  由 checker 的 `MAX_SHAPE_DIM` 保证，无溢出风险）；
- 尾部追加保证旧 ASW 回退 kernel 与 iterbatch kernel 对前序字段的偏移完全不变。

#### 步骤 2：kernel cube 类 Params 改为指针

修改 `weight_quant_batch_matmul_v2_asw_cube_kernel.h`：

```cpp
// 删除类内 WQBmmTiling 定义，改用共享 tiling 结构
using WQBmmTiling = wqbmmv2_tiling::WeightQuantBatchMatmulV2AswCmctTilingParams;

struct Params {
    ProblemShape problemShape;
    BlockMmadParams mmadParams;
    const int64_t* schParams;      // 指向 cmctParams 中 8 个连续 int64 的调度参数
    const WQBmmTiling* wqbmmParams; // 值类型 → 指针
};
```

类内所有 `params.wqbmmParams.xxx` 改为 `params.wqbmmParams->xxx`；
scheduler 构造处 `BlockSchedulerOp bs(params.problemShape, params.schParams)` 适配为指针解引用
（或在 Run 内构造一个 `BlockSchedulerParams` 局部拷贝，8 个 int64 的拷贝开销可忽略，
可进一步避免改动 scheduler 模板本身）。

注意：`BlockSchedulerQuantBatchMatmulV3` 与 quant_batch_matmul_v3/v4 等算子共用，
**不修改它的 `Params` 定义**，只在 wqbmm 自己的 kernel 类里做适配，影响面控制在单算子内。

#### 步骤 3：host tiling 填充新字段

在 `weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp` 的
`SetTilingData()` / `SetBatchParams()` / `DoLibApiTiling()` 末尾追加填充 `cmctParams`：

- batch 系列：`static_cast<uint32_t>(matmulInfoPtr_->batchX0)` 等（源数据即 uint64 的 batchA1..C4）；
- `kAL1 = basicTiling_.stepKa * basicTiling_.baseK`，`kBL1 = basicTiling_.stepKb * basicTiling_.baseK`
  （CalL1Tiling 完成后即为终值）；
- `x2QuantMode`：由 `matmulInfoPtr_->antiQuantType` 映射；
- `baseM/baseN/baseK/isBias/dbL0C/shiftValue/l2CacheDisable/mTailTile/nTailTile`：直接拷贝已算好的值。

#### 步骤 4：asw_cmct.h 简化为直传

```cpp
const auto* tiling =
    static_cast<const wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWTilingDataParams*>(tilingData);
const auto& mmTiling = tiling->matmulTiling;

using Params = typename MatmulKernel::Params;
Params params = {{mmTiling.M, mmTiling.N, mmTiling.Ka, static_cast<int64_t>(tiling->params.batchC)},
                 {x, weight, y, bias, nullptr, antiquantScale},
                 &tiling->cmctParams.schBaseM,   // 8 个连续 int64 的首地址
                 &tiling->cmctParams};           // tiling 指针直传
MatmulKernel mm;
mm(params);
```

### 3.2 备选方案对比

| 方案 | 做法 | 评价 |
| --- | --- | --- |
| A（推荐） | 新增共享 POD 子结构 + kernel Params 改指针 | 改动可控；旧回退/iterbatch 不受影响；host 一次填充多处受益 |
| B | 让 `WQBmmTiling` 与 host tiling 某段内存布局完全一致，reinterpret_cast | 零拷贝但强耦合内存布局，脆弱、难维护，否决 |
| C | 彻底重构 `WeightQuantBatchMatmulV2ASWTilingDataParams`，旧字段全部替换 | 需同步改旧 ASW 回退 kernel、iterbatch kernel/block、kernel_util，影响面大；待 WQBMMV2_ASW_CMCT=0 回退路径下线后可作为二期清理 |
| D | 连 scheduler 也改为 tiling 指针（模仿 mat_mul_v3） | 需给 `BlockSchedulerQuantBatchMatmulV3` 加新的 Params 形态或新 scheduler，该 scheduler 与 qbmm v3/v4 共用，跨算子风险大，暂不做 |

## 4. 风险与检查项

1. **tiling buffer 容量**：结构体变大后需确认 `context_->GetRawTilingData()->GetCapacity()`
   仍 ≥ 新 `sizeof`（host 侧 `InstantiateTilingData` 已有该检查，若容量来自框架按注册结构体
   计算则天然一致；若容量在某处硬编码，需同步调大）。编译期可加
   `static_assert(sizeof(...) % 8 == 0)`。
2. **host/kernel 定义一致性**：新结构体必须只放在共享头
   `weight_quant_batch_matmul_v2_arch35_tiling_data.h` 中定义一次，禁止两处重复定义。
3. **对齐**：保持 `#pragma pack(8)`；uint32 区 24 个字段（96B）+ int64 区 8 个字段（64B），
  总长 160B，天然 8 字节对齐。
4. **回退路径**：`WQBMMV2_ASW_CMCT=0` 的旧 kernel 不读 `cmctParams`，行为不变；
   iterbatch 路径不读 `cmctParams`，行为不变。
5. **数值一致性**：host 窄化/预计算逻辑须与原 kernel 内换算逻辑逐字段对拍
   （尤其 `kAL1 = stepKa * baseK` 要在 `CalStepKs()` 收敛之后取值）。

## 5. 验证计划

1. 编译：arch35（950）target 全量编译通过；
2. 功能：跑 `examples/arch35/test_aclnn_weight_quant_batch_matmul_v2_f16s8_pure.cpp`、
   `test_aclnn_weight_quant_batch_matmul_v2_f16s8_nd.cpp` 等 A16W8 用例，结果与改造前 bit 级一致；
3. 双跑对比：`WQBMMV2_ASW_CMCT=1`（新直传）与 `=0`（旧手写 kernel）结果一致；
4. 覆盖 ASW 走入条件组合：transA/transB × {per-tensor, per-channel} × {有/无 bias} ×
   多 batch 广播场景。
