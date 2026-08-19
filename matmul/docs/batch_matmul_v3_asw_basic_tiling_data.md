# BatchMatMulV3 ASW Basic Tiling — tilingData 字段生成逻辑

> 入口文件：`matmul/batch_mat_mul_v3/op_host/op_tiling/arch35/batch_matmul_v3_asw_basic_tiling.cpp`
> 结构体定义：`matmul/mat_mul_v3/op_kernel/arch35/mat_mul_tiling_data.h:106-141`

## 整体调用链

`batch_matmul_v3_asw_basic_tiling.cpp` 本身不直接写字段，流程分两段：

1. **`DoOpTiling()`**（`batch_matmul_v3_asw_basic_tiling.cpp:53-79`）计算 `runInfo_`：
   - `MatMulV3TilingHelper::ResetBase`（初始化 baseM/baseN/baseK/usedCoreNum 等）
   - `MatMulV3TilingHelper::GetRebalanceBlock`（负载均衡搜索最优 baseM/baseN，决定 dbL0C/ubDB）
   - `MatMulV3TilingHelper::CalL1Tiling`（L1 深度 stepKa/stepKb）
   - 本文件额外决定 `l1BufferNum`（2db/4db）和 `innerBatch`（3D 非连续特判）
   - 之后 `CheckTensorApiSupport` 决定 apiLevel（影响 tilingKey，不影响 tilingData）
2. **`GetTilingDataImpl<BatchMatMulV3BasicTilingData>`**（`matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_base_tiling_advanced.h:197-211`）经两层 `GetTilingDataProcess` 重载把 `runInfo_`/`args_` 拷进 tilingData：
   - 外层（`matmul_v3_base_tiling_advanced.h:447-456`）写 `batchDimAll`、`batchX3`
   - 内层（`matmul_v3_base_tiling_advanced.h:459-520`）写 `matMulTilingData` 全部字段

tilingData 结构：

```cpp
struct BatchMatMulV3BasicTilingData {
    MatMulV3BasicTilingData matMulTilingData;
    uint32_t batchDimAll = 1;
    uint32_t batchX3 = 1;
};
```

## 顶层字段

| 字段 | 生成逻辑 |
|---|---|
| `batchDimAll` | = `batchInfo_->batchC`，即 `batchC0*batchC1*batchC2*batchC3`（单边 batch 总数） |
| `batchX3` | = `args_.batchX3`，本路径从不赋值，恒为默认值 1（仅 FusedMatMul 会设置） |

## matMulTilingData（MatMulV3BasicTilingData）字段

| 字段 | 生成逻辑 |
|---|---|
| `usedCoreNum` | 初始 = `aicNum`，经 `GetRebalanceBlock` 收敛为 `min(batch*mCore*nCore, aicNum)`（`matmul_v3_tiling_helper.cpp:469`） |
| `m` / `n` / `k` | 直接取 `args_.mValue/nValue/kValue`（来自输入 shape；BatchB==1 时 batchA 会折进 mValue，见 `batch_mat_mul_v3_base_tiling.cpp:192-207`） |
| `baseM` / `baseN` | ResetBase 给初值（3510 平台 baseM=256、baseN=256），`GetRebalanceBlock` 双重循环按"负载均衡率 + `1/baseM+1/baseN` 访存代价"搜索最优解，并截断到 `ceilAlign(m/n, 16)`；有 bias 时 `AdjustOpTiling` 还会按 bias table 大小截断 baseN |
| `baseK` | 初值 `128B / aDtypeSize`，由 `GetBaseK` 按 L0A 容量与对齐重写 |
| `mL1` / `nL1` | `min(ceilAlign(m,16), baseM*stepM)`；stepM/stepN 恒为 1，故即 `min(align16(m), baseM)` |
| `kL1` | `baseK * min(4, min(stepKa, stepKb))`；stepKa/stepKb 由 `CalL1TilingDefault` 在 L1 容量约束下枚举 stepK 选出最大 `baseK*stepK`（要求双 buffer 放得下、单边不超一半 L1、优先 256B 对齐） |
| `skSingleCoreK` | = `runInfo_.singleCoreK` = `kValue`（本路径不切 K，即整根 K） |
| `l1BufferNum` | 本文件 :60-69 计算：`abL1TensorSize = baseK*stepKa*(baseM+baseN)*aDtypeSize`（有 bias 再加 `baseN*sizeof(biasType)`）；若其 4 倍仍 ≤ L1 则开 4db 取 4，否则取 2 |
| `l0cDB` | `baseM*baseN*4*2 <= l0CSize ? 2 : 1`（`matmul_v3_tiling_helper.cpp:470`） |
| `ubDB` | `baseM*baseN*4 <= ubSize ? 2 : 1`（`matmul_v3_tiling_helper.cpp:471`） |
| `mmadParam` | 3510 平台恒为 `args_.isHf32`（FP32 是否使能 HF32 的标志）；DAV_RESV 平台才是 mmadS8S4 定点化的 shiftValue |
| `mTailCnt` / `nTailCnt` | 本路径无专门计算逻辑，保持默认值 1 |
| `mBaseTailSplitCnt` / `nBaseTailSplitCnt` | ResetBase 置为 `INIT_SPLIT_CNT = 1`，本路径不再修改，恒为 1 |
| `mTailMain` / `nTailMain` | ResetBase 置为 `INIT_SPLIT_VALUE = 0`，本路径恒为 0 |
| `l2CacheDisable` | 由 `SetDisableL2cache(mL1, kL1, kL1, nL1)`（`matmul_v3_base_tiling_advanced.h:134-191`）决定：数据总量 < L2 时用默认；否则按"A/B 是否整块不切内轴且内轴 128B 对齐"分别禁用 A/B 的 L2 cache，可取 `ALL_L2_CACHE_DISABLE / A_L2_CACHE_DISABLE / B_L2_CACHE_DISABLE / L2_CACHE_DEFAULT` |
| `sliceM` / `srcNdStride` | 非连续 slice 特判（self 为 3D view、mat2 为 2D、storageShape 为 1D）时 = `viewShape[1]` 和 `stride[0]`；否则 sliceM=baseM、srcNdStride=1 |
| `innerBatch` | 默认 0；仅当两个输入都是 3D 非连续 transpose view 时在 `DoOpTiling`（本文件 :71-75）被设为 `batchC` |

> 注：`mTailCnt/nTailCnt/mBaseTailSplitCnt/nBaseTailSplitCnt/mTailMain/nTailMain` 这组尾块字段是 ASW 高阶 API（`BatchMatMulV3AswTiling` 滑窗路径）使用的，基础 API 场景保持默认值，不参与计算。

## 关键辅助函数位置

| 函数 | 位置 | 作用 |
|---|---|---|
| `MatMulV3TilingHelper::ResetBase` | `matmul_v3_tiling_helper.cpp:276-283`（3510 走 `ResetBaseDav3510`，:144-149） | 初始化 baseM/baseN/baseK、usedCoreNum、singleCoreK、tail 默认值 |
| `MatMulV3TilingHelper::GetRebalanceBlock` | `matmul_v3_tiling_helper.cpp:367-472` | 负载均衡/访存权衡搜索最优 baseM/baseN，重写 usedCoreNum、dbL0C、ubDB |
| `MatMulV3TilingHelper::CalL1Tiling` | `matmul_v3_tiling_helper.cpp:285-292`（3510 走 `CalL1TilingDefault`，:45-80） | L1 容量约束下枚举 stepK，得 stepKa/stepKb |
| `GetTilingDataProcess(BatchMatMulV3BasicTilingData&)` | `matmul_v3_base_tiling_advanced.h:447-456` | 写 batchDimAll、batchX3 |
| `GetTilingDataProcess(MatMulV3BasicTilingData&)` | `matmul_v3_base_tiling_advanced.h:459-520` | 写 matMulTilingData 全部字段 |

## 已知问题

- `batch_matmul_v3_asw_basic_tiling.h:43` 声明的成员函数 `CalL1Tiling` 没有定义也没有被调用（实际调用的是 `MatMulV3TilingHelper::CalL1Tiling` 静态函数），属于死代码。

## 实例演算：A=(1,35,768)，W=(768,2)，bias=(2,)

前提假设：A/W 均为 FP16、ND 格式、不转置（`isATrans=isBTrans=false`），bias FP16，平台 DAV_3510。平台常量取典型值（aicNum=24、L0A=64KB、L0C=256KB、L1=512KB）——本例 shape 很小，最终结果不依赖这些具体取值。

由输入推出：`m=35, n=2, k=768, batchA=batchB=batchC=1, hasBias=true`。

### 0. IsCapable

batch 相等（1==1）✓；batchBias=1 ✓；FP16 在支持列表 ✓ → 选中本模板。

### 1. ResetBaseDav3510

`usedCoreNum=24`，`baseM=256, baseN=256, baseK=128B/2B=64`，`singleCoreK=768`，tail 字段置默认值。

### 2. GetRebalanceBlock（核心）

- `baseMNBufferLimit = L0C = 256KB`；`l2CacheUsage = max(1×37×768×2/L2, 1) = 1`（数据仅 ~56KB，远小于 L2）
- 初值：`baseMBest = min(align16(35), 256) = 48`，`baseNBest = 16`，`cubeBoundParamBest = 1/48+1/16 ≈ 0.083`
- `cubeBoundEdge ≈ l2BW/computePower + 0.53×(1−l2BW/hbmBW) − …`：N=2 使 `cmr=37/70≈0.53` 很大，edge 远小于 0.083 → **memory bound**，`baseNAlignUnit = 128B/2B = 64`
- 候选上界：`maxBaseM = min(align16(35)=48, L0/L1 约束) = 48`；`maxBaseN` 因 `n=2 < alignUnit` 被 shape 约束截为 **16**；bias table 约束（`btSize/2/4`）不生效
- 搜索空间：`baseM ∈ {48,32,16}`（步长 16），`baseN = 16`（唯一）。因 `batchInfo != nullptr`，负载均衡率 = `(batch·m·n/usedCoreNum)/((mainRound+1)·baseM·baseN)`（n≤16 时 baseN 按 2 代入）。所有候选 totalRound=1、mainRound=0，评分指标 `cubeBoundParam/balanceRate ∝ 2×(1+baseM/16)`：48→8，32→6，**16→4 最小**
- 选出 **baseM=16, baseN=16**，shape 截断后不变
- `GetBaseK`：`maxBaseK = 64KB/2/2B/max(16,16) = 1024 ≥ align16(768)=768` → **baseK=768**（K 一次全载）
- `usedCoreNum = min(1×⌈35/16⌉×⌈2/16⌉, 24) = min(3, 24) = `**3**
- `dbL0C`：16×16×4×2=2048 ≤ L0C → **2**；`ubDB`：16×16×4=1024 ≤ UB → **2**

### 3. CalL1TilingDefault

`maxStepK = min(⌈768/768⌉, 8) = 1`；stepK=1 时 A/B 各 16×768×2=24KB，双 buffer 共 96KB ≤ L1（已扣 bias 预留 `baseN×2×4=128B`）✓ → `stepKa=stepKb=1, depthA1=depthB1=2`。

### 4. l1BufferNum

`abL1TensorSize = 768×1×(16+16)×2 + 16×4 = 49216B`，×4 = 192KB ≤ 512KB → **l1BufferNum=4**（L1 开 4db）。

> 注：`sizeof(args.biasType)` 取的是枚举类型大小（4 字节），并非 bias 实际 dtype 大小。

### 5. innerBatch

输入连续 → 保持 **0**。

### 6. AdjustOpTiling

`baseN = min(max(btSize,256), 16) = 16`，不变。

### 7. CheckTensorApiSupport

非 FP32、连续、节点为 BatchMatMulV3 → `apiLevel=TENSOR_LEVEL`（只影响 tilingKey，不影响 tilingData）。

### 最终 tilingData

| 字段 | 值 | 字段 | 值 |
|---|---|---|---|
| usedCoreNum | **3** | m / n / k | 35 / 2 / 768 |
| baseM / baseN / baseK | **16 / 16 / 768** | mL1 / nL1 / kL1 | 16 / 16 / 768 |
| skSingleCoreK | 768 | l1BufferNum / l0cDB / ubDB | 4 / 2 / 2 |
| mTailCnt / nTailCnt | 1 / 1（默认） | mBaseTailSplitCnt / nBaseTailSplitCnt | 1 / 1（默认） |
| mTailMain / nTailMain | 0 / 0（默认） | mmadParam | 0（非 HF32） |
| l2CacheDisable | 0（总量 ~57KB < L2） | sliceM / srcNdStride | 16 / 1 |
| innerBatch | 0 | batchDimAll / batchX3 | 1 / 1 |

tilingKey = `SetTrans(false,false) + BASIC + TENSOR_LEVEL`。

### Kernel 侧执行

`GetNumBlocks()` 返回 aicNum=24（blockDim），但 `usedCoreNum=3`，实际只有 3 个 cube 核参与计算：M 方向 ⌈35/16⌉=3 块（core0 行 0-15，core1 行 16-31，core2 行 32-34 尾块仅 3 行有效），N 方向 1 块。每核流程：A tile 16×768 与 B tile 16×768 从 GM→L1（4db 流水），L1→L0A/L0B，MMAD 累加到 L0C 的 16×16 FP32，加 bias 后经 fixpipe cast 成 FP16 写出。K=768=baseK 一次性算完，无 K 方向循环。
