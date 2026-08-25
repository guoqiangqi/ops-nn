# WeightQuantBatchMatmulV2 ASW 拆分改造方案：asw_cmct（新）+ adaptive_sliding_window（恢复 master）

## 背景与现状

- 当前 `bmm` 分支把 master 的 ASW 模板**原地替换**成了自研 cmct 实现：host 类仍叫 `WeightQuantBatchMatmulV2TilingASW`、优先级仍用 `ASW_PRIORITY`、tiling key 仍发 `SUB_ALGO_ASW(4)`，但 tiling data 换成了 `WqbmmV2AswTilingData`，kernel 换成了 `wqbmm_cmct/` 组件（旧手写 kernel 及其依赖 `weight_quant_batch_matmul_v2_asw_block.h` 已删除）。
- master 的 ASW 是 libapi/手写 kernel 路线：`WeightQuantBatchMatmulV2ASWTilingDataParams`（内嵌 `TCubeTiling`）+ `weight_quant_batch_matmul_v2_asw_block.h`，优先级 10，不 override `IsCapable`（恒可承接，天然兜底）。
- 关键约束：两个模板同平台共存时，**tiling key 必须可区分**（kernel 入口按 `SUB_ALGORITHM` 做 if-constexpr 分发），且 **TilingRegistry 优先级必须唯一**。当前 0–9、11 已占用，10 空闲。
- 仓库里 `matmul/weight_quant_batch_matmul_v2/docs/weight_quant_batch_matmul_v2_asw_single_batch_tiling_design.md` 已预演过同样的拆分结构（新子算法 = 9、新优先级 = 10、registerList = {9, 10, 11}），且 UT 期望 key 已提前改成 `SUB_ALGO=9`——本方案与该设计同构，只是新模板命名为 asw_cmct 且保留多 batch 能力（batchA == batchB == batchC）。

目标终态：

| 模板 | 优先级 | SUB_ALGO | tiling 结构 | kernel |
|---|---|---|---|---|
| iterbatch | 9 | 6 / 8 | `ASWTilingDataParams` | 不变 |
| **asw_cmct**（现有 cmct 实现改名） | **10（新增）** | **9（新增）** | `WqbmmV2AswTilingData` | cmct 自研 kernel |
| adaptive_sliding_window（恢复 master） | 11 | 4 | `ASWTilingDataParams` | 旧手写 kernel（恢复） |

分发语义：`TilingRegistry::DoTilingImpl(context, registerList)` 按 registerList 顺序尝试、第一个 `IsCapable()` 通过者胜出。asw_cmct 只接 `batchA == batchB == batchC` 且无 `biasWithBatch`；不满足的（batch 广播等）落回旧 ASW 兜底。

## 步骤 1：现有三文件改名为 asw_cmct

```bash
cd matmul/weight_quant_batch_matmul_v2
git mv op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.h \
       op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_asw_cmct_tiling.h
git mv op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp \
       op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_asw_cmct_tiling.cpp
git mv op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h \
       op_kernel/arch35/weight_quant_batch_matmul_v2_asw_cmct.h
```

文件内同步修改（`asw_cmct_tiling.h/.cpp`、`asw_cmct.h`）：

- 类名 `WeightQuantBatchMatmulV2TilingASW` → `WeightQuantBatchMatmulV2TilingAswCmct`（构造/析构/全部成员函数定义处）；kernel 类 `WeightQuantBatchMatmulV2ASWKernel` → `WeightQuantBatchMatmulV2AswCmctKernel`（模板声明、Init/Process 定义处）。
- host cpp 中 `constexpr int32_t ASW_PRIORITY = 11;` → `constexpr int32_t ASW_CMCT_PRIORITY = 10;`；末尾注册改为 `REGISTER_TILING_TEMPLATE("WeightQuantBatchMatmulV2", WeightQuantBatchMatmulV2TilingAswCmct, ASW_CMCT_PRIORITY);`
- `#include` 与 `\file` 注释、文件头部的路径引用同步改新文件名；`asw_cmct_tiling.cpp` 注释里的 "ASW" 字样建议统一改为 "ASW_CMCT"，以免与恢复后的旧 ASW 混淆（纯注释，可选）。
- `algorithmSubCategory_ = OptimizationAlgorithmSubCategory::ASW` → 新增枚举 `ASW_CMCT`（见步骤 3）。
- host 侧 `WeightQuantBatchMatmulV2TilingAswCmct` 的 `IsCapable`/`DoOpTiling`/各计算函数**逻辑不动**。

## 步骤 2：恢复 master 的三文件（外加一个隐藏依赖）

```bash
git checkout master -- \
  matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.h \
  matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp \
  matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h \
  matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h
```

注意第四项：master 的 kernel `adaptive_sliding_window.h` include 了 `weight_quant_batch_matmul_v2_asw_block.h`，该文件在当前分支已删除，**必须一并恢复**。它的其它依赖（`../tool.h`、`lib/matmul_intf.h`、`weight_quant_batch_matmul_v2_kernel_util.h`、`arch35_tiling_data.h` 中的 `WeightQuantBatchMatmulV2ASWTilingDataParams`）在当前分支都还在，可直接编译。

恢复后唯一需要手改的地方：恢复出的 `adaptive_sliding_window_tiling.cpp:38` 的 `constexpr int32_t ASW_PRIORITY = 10;` 改为 `11`，与 `weight_quant_batch_matmul_v2_tiling_registry.cpp:43` 的 `ASW_PRIORITY = 11` 保持同步（这是 master 上的旧值，不改就会和 asw_cmct 的 10 撞车）。

## 步骤 3：tiling key 新增子算法 ASW_CMCT = 9

host 侧 `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_key.h`：

```cpp
enum class OptimizationAlgorithmSubCategory : uint8_t {
    ...
    ITERATE_BATCH_NO_BATCH_OUT = 8,
    ASW_CMCT = 9,   // 新增，与 kernel 侧 WQBMMV2_SUB_ALGO_ASW_CMCT 数值一致
};
```

kernel 侧 `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h`：

- 新增 `#define WQBMMV2_SUB_ALGO_ASW_CMCT 9`（SUB_ALGORITHM 位宽 4 bit，上限 15，合法）；
- 第 138–141 行 `ASCENDC_TPL_UINT_DECL(SUB_ALGORITHM, ...)` 的总表 UI_LIST 末尾加 `WQBMMV2_SUB_ALGO_ASW_CMCT`；
- 第 590–606 行的 s8s4 `ASCENDC_TPL_ARGS_SEL` 条目**拆成两条**：
  - 原条目保持 `SUB_ALGORITHM ∈ {ASW, ITERATE_BATCH, ITERATE_BATCH_NO_BATCH_OUT}` + `TILING_STRUCT_SEL(ASWTilingDataParams)` 不变；
  - 新增一条 `SUB_ALGORITHM = WQBMMV2_SUB_ALGO_ASW_CMCT`，其余 selector（TRANS_A/B、ANTIQUANT_TYPE、HAS_BIAS 0/1 等）照抄原条目，`TILING_STRUCT_SEL` 换成 `wqbmmv2_tiling::WqbmmV2AswTilingData`。拆两条而不是在一条里塞两个 struct，是因为 ASCENDC_TPL_TILING_STRUCT_SEL 的多结构体支持在该宏体系下不稳妥，拆开最保险。

asw_cmct 的 `GetTilingKey()` 只需把 `algorithmSubCategory_` 换成 `ASW_CMCT`，其余字段（soc = MMAD_S8S4、algo = FIXPIPE_ANTIQUANT、templateCustom = MTE2_512_BUF_NUM_2 等）不变。

## 步骤 4：kernel 入口 `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp`

- include 区（`#if __CUBE_S8S4_S4S4__` 下）改为两个头：`adaptive_sliding_window.h`（恢复的旧 kernel）+ `weight_quant_batch_matmul_v2_asw_cmct.h`。
- `INVOKE_WEIGHT_QUANT_BMM_OP_ASW_IMPL` 宏**恢复 master 版本**：用 `ASWTilingDataParams` 解析、带 `AscendC::TPipe tPipe;`、`Init(..., &tPipe)`——配套旧手写 kernel `WeightQuantBatchMatmulV2ASWKernel`。
- 新增 `INVOKE_WEIGHT_QUANT_BMM_OP_ASW_CMCT_IMPL` 宏：即当前分支的 ASW 宏原样（`WqbmmV2AswTilingData`、无 TPipe），类名换成 `WeightQuantBatchMatmulV2AswCmctKernel`。
- 分发链：现有 `SUB_ALGORITHM == WQBMMV2_SUB_ALGO_ASW` 的一整串 if-constexpr 分支（约 10 组 transA × transB × antiquantType 组合）改回调用 `INVOKE_WEIGHT_QUANT_BMM_OP_ASW_IMPL`；然后**整串复制**，仅把条件里的 `WQBMMV2_SUB_ALGO_ASW` 换成 `WQBMMV2_SUB_ALGO_ASW_CMCT`、宏换成 CMCT 版。可用 sed 块复制后批量替换，再人工核对。
- 注意 cmct kernel 的 `static_assert(!hasAntiQuantOffset)`：host 侧 ASW_CMCT 的 key 条目与 IsCapable 已保证无 offset，分发链条件沿用现有组合即可。

## 步骤 5：注册表 `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_registry.cpp`

```cpp
constexpr int32_t ASW_CMCT_PRIORITY = 10;  // 新增，插在 ITERBATCH(9) 与 ASW(11) 之间
...
std::vector<int32_t> registerList = {ITERBATCH_PRIORITY, ASW_CMCT_PRIORITY, ASW_PRIORITY};  // s8s4 分支，约 104 行
```

`CUSTOM_DEPRECATED_PRIORITY = 11` 注册在 `TilingRegistryArch`（另一张表），与 TilingRegistry 的 ASW_PRIORITY = 11 不冲突，不动。

## 步骤 6：UT 与构建

- `tests/ut/op_host/test_weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp`：当前分支的期望 key 已是 `SUB_ALGO=9`（提前按新子算法写过），改造后这些等 batch 用例由 asw_cmct 命中，**理论上无需改动**；跑一遍验证。若其中有 batch 广播/`biasWithBatch` 用例，改造后会改由旧 ASW（subalgo = 4）命中，期望值需按旧 key 核对补齐。
- `tests/ut/op_host/CMakeLists.txt`：确认测试源是 glob 还是显式列表；若显式，登记新文件名（host 侧 `op_host/CMakeLists.txt` 是 `add_modules_sources(DIR ...)` 自动收集，改名无需动 CMake；kernel 入口只编译 `weight_quant_batch_matmul_v2.cpp` 一个文件，也无需动）。
- 全量编译 host + kernel，重点确认：恢复的旧 kernel 与 `asw_block.h` 在 `__CUBE_S8S4_S4S4__` 下编译通过；两个模板结构体大小不同但各自走 `tilingDataSize_` memcpy，无冲突。

## 步骤 7：文档同步

`matmul/weight_quant_batch_matmul_v2/docs/weight_quant_batch_matmul_v2_asw_single_batch_tiling_design.md` 中 "ASW_SINGLE_BATCH_PRIORITY = 10 / 新 SUB_ALGO = 9" 的方案与本方案占用同一槽位，需更新该文档（改名为 asw_cmct、能力范围从单 batch 改为等 batch）或标注已被本方案取代。

## 风险与检查点

- **优先级撞车**：恢复的旧 ASW cpp 自带 `ASW_PRIORITY = 10`，不改 11 会同时撞 asw_cmct 和 registry 定义——这是整个改造最容易漏的一处。
- **key 冲突**：漏改 `GetTilingKey` 的 subAlgorithm 或漏加 kernel 分发链，会导致两个模板发同一个 key、kernel 用错 tiling 结构体解析（`ASWTilingDataParams` 与 `WqbmmV2AswTilingData` 布局完全不同，运行期必崩）。
- **iterbatch 无影响**：当前分支已把 iterbatch 从旧 ASW 基类解耦（方法整体搬入自身，见 `weight_quant_batch_matmul_v2_iterbatch_tiling.h:22` 注释），恢复旧 ASW 类不会形成循环依赖。
- 验证顺序建议：先编译 → 跑 adaptive_sliding_window UT（期望 key 已就绪）→ 补充一组 batch 广播用例确认落到旧 ASW。
