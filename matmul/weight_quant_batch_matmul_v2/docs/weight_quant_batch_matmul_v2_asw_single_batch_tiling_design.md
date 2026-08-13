# WQBMMV2 ASW 单 batch（batch==1）独立 tiling 模板技术方案

## 1. 背景与目标

前两步改造完成后，cmct 路径的 kernel（`WeightQuantBmmV2AswCmctKernel` /
`WeightQuantBmmV2AswCubeKernel` / `BlockSchedulerWqbmmAsw`）已收敛为**仅支持 batch == 1**，
但 host 侧 ASW tiling 仍是多 batch 的兜底模板，存在"多 batch 漏进单 batch kernel"的隐患；
同时 `asw_cmct.h` 中仍保留 `wqParams` 手工适配层（uint64→uint32 窄化、kAL1/kBL1 现算等）。

本方案：

1. **新增一个 host tiling 模板文件**，专门处理 batch==1 / 无 batch 场景，调度顺序为
   iterbatch(9) → 新模板(10) → ASW(11)：iterbatch `IsCapable()` 失败后先试新模板，
   batch==1 命中新模板，否则才落 ASW（多 batch 兜底，走旧手写 kernel）；
2. **新模板的 tiling data 结构体与 kernel 侧 `WQBmmTiling` / scheduler `Params` 布局一致**，
   kernel 装配层按 `&tilingData->xxx` 指针直传，彻底删除 wqParams 适配层；
3. 新模板产出**新的 tiling key（新 SUB_ALGORITHM）**，kernel 入口按子算法分发：
   新子算法 → cmct 无 batch kernel；原 `SUB_ALGO_ASW` → 旧手写 ASW kernel（多 batch 能力保留）。

本方案取代此前的 `weight_quant_batch_matmul_v2_asw_cmct_tiling_redesign.md`
（该文档采用"在既有 ASWTilingDataParams 尾部追加 cmctParams"的路线；本方案改为独立 tiling
数据结构，不再与旧 ASW/iterbatch 共用结构体，耦合更小）。

## 2. 模板路由设计

### 2.1 priority 调整（`weight_quant_batch_matmul_v2_tiling_registry.cpp`）

现状：s8s4 平台 `registerList = {ITERBATCH_PRIORITY(9), ASW_PRIORITY(10)}`，
`TilingRegistry::DoTilingImpl(context, registerList)` 按列表顺序尝试，
`GRAPH_PARAM_INVALID` 则试下一个（`common/inc/op_host/tiling_templates_registry.h:442`）。

调整为：

```cpp
constexpr int32_t ITERBATCH_PRIORITY = 9;
constexpr int32_t ASW_SINGLE_BATCH_PRIORITY = 10;  // 新增
constexpr int32_t ASW_PRIORITY = 11;               // 由 10 改为 11
...
std::vector<int32_t> registerList = {ITERBATCH_PRIORITY, ASW_SINGLE_BATCH_PRIORITY, ASW_PRIORITY};
return TilingRegistry::GetInstance().DoTilingImpl(context, registerList);
```

注意两处同步点：

- `arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp:38` 局部定义的
  `ASW_PRIORITY = 10` 要同步改为 11（该文件自行 `REGISTER_TILING_TEMPLATE` 注册 ASW 模板）；
- `CUSTOM_DEPRECATED_PRIORITY = 11` 注册在 `TilingRegistryArch`（另一张 registry 表，
  仅 DAV_3510 非 s8s4 分支使用），与本方案的 `TilingRegistry` 不冲突，无需改动。

### 2.2 命中条件

| 场景 | iterbatch(9) | 新模板(10) | ASW(11) |
| --- | --- | --- | --- |
| 多 batch 且 iterbatch 可接（单轴单侧广播、iterBatch>1 等） | 命中 | — | — |
| batch==1 / 无 batch | 必失败（`batchX==1 && batchWeight==1` 直接返回 false） | **命中** | — |
| 多 batch 但 iterbatch 接不住（双侧/多轴广播、iterBatch<=1） | 失败 | `IsCapable()` false | 命中（旧手写 kernel） |

batch==1 时 iterbatch 必然失败（`weight_quant_batch_matmul_v2_iterbatch_tiling.cpp:176`），
因此新模板稳定接管全部单 batch 输入；此前"多 batch 漏进单 batch cmct kernel 算错"的隐患
由路由结构本身消除。

## 3. 新 host tiling 文件

新文件：`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_asw_single_batch_tiling.h/.cpp`

```cpp
class WeightQuantBatchMatmulV2TilingAswSingleBatch : public WeightQuantBatchMatmulV2TilingASW {
protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;   // 新结构体无 TCubeTiling，空实现返回 SUCCESS
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override; // 与 ASW 相同，16MB
    ge::graphStatus PostTiling() override;       // memcpy 新结构体 + SetBlockDim(usedCoreNum)
private:
    std::unique_ptr<wqbmmv2_tiling::WeightQuantBatchMatmulV2AswCmctTilingData> tilingData_;
    size_t tilingDataSize_ = sizeof(wqbmmv2_tiling::WeightQuantBatchMatmulV2AswCmctTilingData);
};
REGISTER_TILING_TEMPLATE("WeightQuantBatchMatmulV2", WeightQuantBatchMatmulV2TilingAswSingleBatch,
                         ASW_SINGLE_BATCH_PRIORITY);
```

要点：

- **切分逻辑完全复用 ASW**：`AnalyseSlidingWinInfo()`（滑窗基本块/尾窗口分析）与
  `CalL1Tiling()`（L1 depth/stepK 计算）直接调用基类保护成员，结果一致；
  `DoOpTiling()` = InstantiateTilingData + AnalyseSlidingWinInfo + CalL1Tiling + SetTilingData（新），
  不再调用 `SetBatchParams()`（无 batch 字段要填）；
- `IsCapable()`：
  ```cpp
  return compileInfoPtr_->supportMmadS8S4 &&      // 防御：910B 全表遍历兜底时不误命中
         matmulInfoPtr_->batchX == 1UL && matmulInfoPtr_->batchWeight == 1UL;
  ```
- 基类适配：`WeightQuantBatchMatmulV2TilingASW` 头文件中 `adaptiveWin_` 目前是 private，
  需改为 protected（`algorithmSubCategory_`/`mte2Config_` 新类不用，可不动）；
- `GetTilingKey()`：与 ASW 相同，仅 `subAlgorithm` 换成新枚举（见 §5）；
- `SetTilingData()`（新）：按下表填充新结构体——

| 字段 | 来源 |
| --- | --- |
| `mSize/nSize/kSize` | `matmulInfoPtr_->mSize/nSize/kSize` |
| `schParams.baseM/baseN` | `basicTiling_.baseM/baseN` |
| `schParams.mTailTile/nTailTile` | `adaptiveWin_.mTailTile/nTailTile` |
| `wqTiling.x2QuantMode` | `antiQuantType == PER_CHANNEL ? PERCHANNEL_MODE : PERTENSOR_MODE` |
| `wqTiling.kAL1 / kBL1` | `basicTiling_.stepKa * baseK` / `stepKb * baseK`（CalL1Tiling 收敛后取值） |
| `wqTiling.nBufferNum` | 常量 2（A/B L1 双 buffer） |
| `wqTiling.baseM/baseN/baseK` | `basicTiling_.baseM/baseN/baseK` |
| `wqTiling.isBias` | `matmulInfoPtr_->hasBias` |
| `wqTiling.dbL0C` | `basicTiling_.dbL0c` |
| `wqTiling.shiftValue / l2CacheDisable` | `shiftValue_` / `SetDisableL2cache(...)`（复用基类方法） |

所有派生值在 host 一次算好，kernel 侧零换算。

## 4. 新 tiling data 结构体（host/kernel 共享）

放在 `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`（两侧共同包含）：

```cpp
#pragma pack(push, 8)
// 与 kernel 侧 BlockSchedulerWqbmmAsw::Params 布局一致（int64 x 4）
struct WeightQuantBatchMatmulV2AswSchParams {
    int64_t baseM = 0;
    int64_t baseN = 0;
    int64_t mTailTile = 0;
    int64_t nTailTile = 0;
};

// 与 kernel 侧 WQBmmTiling 布局一致（uint32 x 11 + 对齐保留位）
struct WeightQuantBatchMatmulV2AswKernelTiling {
    uint32_t x2QuantMode = 0;
    uint32_t kAL1 = 0;
    uint32_t kBL1 = 0;
    uint32_t nBufferNum = 0;
    uint32_t baseM = 0;
    uint32_t baseN = 0;
    uint32_t baseK = 0;
    uint32_t isBias = 0;
    uint32_t dbL0C = 0;
    uint32_t shiftValue = 0;
    uint32_t l2CacheDisable = 0;
    uint32_t reserved = 0;
};

struct WeightQuantBatchMatmulV2AswCmctTilingData {
    uint64_t mSize = 0;   // problemShape 用（batch 恒为 1，不落盘）
    uint64_t nSize = 0;
    uint64_t kSize = 0;
    WeightQuantBatchMatmulV2AswSchParams schParams;
    WeightQuantBatchMatmulV2AswKernelTiling wqTiling;
};
#pragma pack(pop)
```

说明：

- 不再内嵌 `TCubeTiling` 与 `BatchParams`——cmct kernel 需要的全部字段已扁平化
  （M/N/K、baseM/N/K、kAL1/kBL1、isBias、dbL0C、mTailTile/nTailTile、shiftValue、l2CacheDisable、
  x2QuantMode、nBufferNum），结构体仅 24 + 32 + 48 = 104 字节；
- 结构体只在共享头文件定义一次，kernel 侧用 `using` 别名引用，禁止两处定义；
- `WQBmmTiling` 中 baseM/baseN 与 `schParams` 中 baseM/baseN 的冗余是有意保留：
  两处类型不同（uint32 vs int64），且分别对应 kernel 两个独立组件的参数布局。

## 5. tiling key 与 kernel 侧配套改动

### 5.1 新增子算法枚举（`weight_quant_batch_matmul_v2_arch35_tiling_key.h`）

- 新增 `#define WQBMMV2_SUB_ALGO_ASW_SINGLE_BATCH 9`（SUB_ALGORITHM 位宽 4 bit，上限 15，够用）；
- 加入第 138-141 行 `ASCENDC_TPL_UINT_SEL(SUB_ALGORITHM, ...)` 的总表；
- 第 590-606 行的 ASW 模板声明保持 `SUB_ALGO_ASW / ITERATE_BATCH / ITERATE_BATCH_NO_BATCH_OUT`
  + `WeightQuantBatchMatmulV2ASWTilingDataParams` 不变；**另起一条 `ASCENDC_TPL_ARGS_SEL`**：
  `SUB_ALGORITHM = ASW_SINGLE_BATCH`，其余选择子与 ASW 条目相同
  （AIC_ONLY、SUPPORT_MMAD_S8S4、FIXPIPE_ANTIQUANT、MTE2_INNER_SIZE_512_BUF_NUM_2、
  TRANS_A/TRANS_B 任意、PER_TENSOR/PER_CHANNEL、HAS_BIAS 0/1），
  `ASCENDC_TPL_TILING_STRUCT_SEL` 指向新的 `WeightQuantBatchMatmulV2AswCmctTilingData`；
- host 侧 `weight_quant_batch_matmul_v2_tiling_key.h` 的
  `enum class OptimizationAlgorithmSubCategory` 同步新增取值，与 kernel 侧数值 9 保持一致。

### 5.2 kernel 入口分发（`weight_quant_batch_matmul_v2.cpp`）

- `SUB_ALGORITHM == WQBMMV2_SUB_ALGO_ASW_SINGLE_BATCH`：新增 if-constexpr 分支链
  （transA/transB × PER_TENSOR/PER_CHANNEL × hasBias，共 16 组合，与现 ASW 分支表同构），
  调用 `WeightQuantBmmV2AswCmctKernel`，tiling 结构用
  `GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2AswCmctTilingData, ...)`；
- `SUB_ALGORITHM == WQBMMV2_SUB_ALGO_ASW` 的既有分支**改回旧手写 kernel**
  （`WeightQuantBatchMatmulV2ASWKernel`，多 batch 能力在它身上）；
- `WQBMMV2_ASW_CMCT` 双跑开关完成历史使命，随本方案移除（新旧实现改为按子算法静态分流）。

### 5.3 kernel 类与装配层直传

`weight_quant_batch_matmul_v2_asw_cube_kernel.h`：

```cpp
using WQBmmTiling = wqbmmv2_tiling::WeightQuantBatchMatmulV2AswKernelTiling;  // 删除类内结构体定义
using BlockSchedulerParams = wqbmmv2_tiling::WeightQuantBatchMatmulV2AswSchParams;

struct Params {
    ProblemShape problemShape;
    BlockMmadParams mmadParams;
    const BlockSchedulerParams* schParams;   // 值 → 指针
    const WQBmmTiling* wqbmmParams;          // 值 → 指针
};
// Run 内：BlockSchedulerOp bs(params.problemShape, *params.schParams);  // scheduler 本身不改
// 成员访问 params.wqbmmParams.xxx → params.wqbmmParams->xxx，schParams 同理
```

`BlockSchedulerWqbmmAsw` 的 `Params` 改为 `using Params = wqbmmv2_tiling::WeightQuantBatchMatmulV2AswSchParams;`
（构造函数签名不变，kernel 解引用后按值传入，8×int64 拷贝开销可忽略）。

`weight_quant_batch_matmul_v2_asw_cmct.h` 最终形态：

```cpp
const auto* tiling =
    static_cast<const wqbmmv2_tiling::WeightQuantBatchMatmulV2AswCmctTilingData*>(tilingData);
using Params = typename MatmulKernel::Params;
Params params = {{static_cast<int64_t>(tiling->mSize), static_cast<int64_t>(tiling->nSize),
                  static_cast<int64_t>(tiling->kSize), 1},
                 {x, weight, y, bias, nullptr, antiquantScale},
                 &tiling->schParams,   // scheduler 参数指针直传
                 &tiling->wqTiling};   // WQBmmTiling 指针直传，wqParams 适配层删除
MatmulKernel mm;
mm(params);
```

## 6. 影响面与检查项

1. **旧 ASW/iterbatch 路径零影响**：新 tiling data 是独立结构体，`WeightQuantBatchMatmulV2ASWTilingDataParams`
   及其所有消费方（旧 ASW kernel、iterbatch kernel/block、kernel_util）均不动；
2. **tiling buffer 容量**：新结构体（104B）小于既有 ASWTilingDataParams，容量检查无风险；
3. **tiling key 位宽**：SUB_ALGORITHM 4 bit，新增值 9 合法；总表与 ASW 模板声明两处都要登记，
   漏登会出现"host 产出 key 在 kernel 侧无匹配模板"的运行期错误；
4. **binary 配置**：新增 ASCENDC_TPL_ARGS_SEL 条目后，需确认
   `op_host/config/ascend950/weight_quant_batch_matmul_v2_binary.json` 是否需同步 regenerated
   （构建期按模板声明展开，若 json 为手工维护则需补条目）；
5. **910B 全表遍历防御**：`ArchNotSupportMmadS8S4` 的 910B 分支会无列表遍历 TilingRegistry 全部模板，
   新模板 `IsCapable()` 中的 `supportMmadS8S4` 检查保证其不会在该平台误命中
   （既有 ASW 模板无此检查，属历史遗留，不在本方案范围）；
6. **priority 唯一性**：TilingRegistry 内 0-6/9/10/11 不重复；改 ASW_PRIORITY 的两处定义必须同步。

## 7. 验证计划

1. arch35 全量编译通过（重点：tiling key 模板展开、新旧结构体定义唯一性）；
2. `examples/arch35/test_aclnn_weight_quant_batch_matmul_v2_f16s8_pure.cpp`、
   `test_aclnn_weight_quant_batch_matmul_v2_f16s8_nd.cpp` 等单 batch 用例：
   结果与改造前（走 cmct 单 batch kernel）bit 级一致；
3. 多 batch 用例（广播、iterbatch 不可接形状）：确认落 ASW(11) + 旧手写 kernel，结果与基线一致；
4. 打日志/调 tiling key 确认路由三分流符合 §2.2 表格；
5. UT：tests/ut 下 tiling 用例补充新模板的 priority 顺序与 IsCapable 判定。
