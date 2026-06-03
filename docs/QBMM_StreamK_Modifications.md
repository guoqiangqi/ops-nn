# QBMM V3 MX StreamK 修改说明

本文档整理 `/home/guiruoyu/ops-nn` 中为 `QuantBatchMatmulV3` 的 MX 量化 StreamK 模板所做的修改，覆盖 host tiling 准入、base block、L1 tiling、tiling data、`third_party/ops-tensor` kernel 执行链、代码结构和类图。

当前验证环境：

| 项目 | 内容 |
| --- | --- |
| ops-nn 仓库 | `/home/guiruoyu/ops-nn` |
| ops-nn 分支 | `pr_3270` |
| ops-tensor 源 | `https://gitcode.com/guiruoyu/ops-tensor.git` |
| ops-tensor 基准 commit | `9824056ae84c53a4105a834f9dbd779ea0f3d222` |
| 已验证构建 | `bash build.sh --pkg --soc=ascend950 --ops=quant_batch_matmul_v3 --no_force -j1` |
| 构建结果 | `/home/guiruoyu/ops-nn/build/libophost_nn.so` 和 `/home/guiruoyu/ops-nn/build_out/cann-ops-nn-custom_linux-x86_64.run` 均已生成 |

## 1. 代码组织

### 1.1 ops-nn host tiling 侧

| 文件 | 修改内容 |
| --- | --- |
| `matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/qbmm_streamk_tiling.h` | 新增 `QBMMV3StreamKTiling` 类声明，继承 `QuantBatchMatmulV3TilingBase`。 |
| `matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/qbmm_streamk_tiling.cpp` | 新增完整 StreamK tiling 流程，包含准入、base block、L1、tiling data、workspace、日志和模板注册。 |
| `matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/quant_batch_matmul_v3_tiling_strategy.h` | 新增 `strategy::MX_STREAMK = 1`，并把它放到 DAV_3510 的 QBMM V3 tiling 优先级首位。 |
| `matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/base_block_calculator.h/.cpp` | 扩展 `BaseBlockMode::STREAMK`，新增 StreamK 专用输出字段和 base block 计算流程。 |
| `matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/l1_tiling_data_calculator.h/.cpp` | 扩展 `L1TilingMode::STREAMK`，新增 StreamK 专用 L1 step/depth 选择逻辑。 |
| `matmul/quant_batch_matmul_v3/op_kernel/arch35/quant_batch_matmul_v3_tiling_data.h` | `BasicAPICubeTiling` 新增 `singleCoreK`、`kL1`、`usedCoreNum`。 |
| `matmul/quant_batch_matmul_v3/op_kernel/arch35/qbmm_mx_tensor_api_blaze.h` | QBMM MX Basic API kernel 接入 StreamK tiling 结果，去掉 baseM/baseN/baseK stub，新增 workspace 入参。 |
| `cmake/third_party/ops-tensor.cmake` | ops-tensor 拉取源切到 `guiruoyu/ops-tensor.git`，目标 commit 切到 `9824056ae84c53a4105a834f9dbd779ea0f3d222`，已有本地 repo 时会设置 origin、fetch 指定 commit 并 checkout。 |

### 1.2 ops-tensor kernel 侧

| 文件 | 修改内容 |
| --- | --- |
| `third_party/ops-tensor/include/blaze/gemm/kernel/kernel_qbmm_streamk.h` | QBMM StreamK kernel 主流程接入 QBMM scheduler、MX MMAD、workspace、AIC/AIV 同步和 epilogue。 |
| `third_party/ops-tensor/include/blaze/gemm/block/block_scheduler_qbmm_streamk.h` | QBMM scheduler 改为继承非量化 `BlockSchedulerMatmulStreamK`，保留 QBMM batch 维度参数。 |
| `third_party/ops-tensor/include/blaze/gemm/block/block_scheduler_matmul_streamk.h` | 返回类型显式改为 `AscendC::Te::Shape`，便于 QBMM kernel 复用。 |
| `third_party/ops-tensor/include/blaze/gemm/block/block_mmad_mx_streamk.h` | MX StreamK block MMAD 接入 `kL1`、`scaleKL1`、L1 buffer 布局、L1->L0ScaleA/B scale 搬运、MX MMAD trait。 |
| `third_party/ops-tensor/include/blaze/epilogue/block_epilogue_qbmm_streamk.h` | 调整 include 路径和命名空间限定，AIV 侧从 workspace 汇总 split-K partial 并写回 C。 |
| `third_party/ops-tensor/include/blaze/gemm/policy/dispatch_policy.h` | 补充 `common_utils.h` 依赖。 |
| `third_party/ops-tensor/include/blaze/gemm/tile/copy_scale_l1_to_l0a.h` | 新增 L1 到 L0A scale copy tile header。当前工作树中为 untracked 文件，需要随 ops-tensor 修改一并提交。 |
| `third_party/ops-tensor/include/blaze/gemm/tile/copy_scale_l1_to_l0b.h` | 新增 L1 到 L0B scale copy tile header。当前工作树中为 untracked 文件，需要随 ops-tensor 修改一并提交。 |

## 2. Host Tiling 总流程

`QBMMV3StreamKTiling` 是独立文件和独立类，不侵入原有 QBMM ASW tiling 类。模板注册如下：

```cpp
REGISTER_TILING_TEMPLATE_WITH_ARCH(
    QuantBatchMatmulV3, QBMMV3StreamKTiling, supportedNpuArch, strategy::MX_STREAMK);
```

完整流程：

```mermaid
flowchart TD
    A["Tiling registry: MX_STREAMK priority"] --> B["GetPlatformInfo"]
    B --> C["GetShapeAttrsInfo"]
    C --> D["CheckDtype / CheckShape"]
    D --> E["IsCapable"]
    E --> F{"SK or tail/DPSK capable?"}
    F -- no --> Z["fallback to lower priority tiling"]
    F -- yes --> G["CalcBaseBlock(BaseBlockMode::STREAMK)"]
    G --> H["CalcL1Tiling(L1TilingMode::STREAMK)"]
    H --> I["SetTilingData"]
    I --> J["GetTilingKey"]
    J --> K["GetWorkspaceSize"]
    K --> L["PostTiling"]
```

主要输出写入 `DequantBmm::QuantBatchMatmulV3BasicAPITilingData`，供 `QbmmMxBasicApiKernel` 解析。

## 3. StreamK 准入条件

StreamK 准入由 `QBMMV3StreamKTiling::IsCapable()` 完成，分通用条件和两条收益路径。

### 3.1 通用条件

必须同时满足：

1. 仅支持 MX per-group 输入。
   - mxfp8：`A/B` dtype 均属于 `DT_FLOAT8_E4M3FN` 或 `DT_FLOAT8_E5M2`，且 `isMxPerGroup = true`。
   - mxfp4：`A/B` dtype 均为 `DT_FLOAT4_E2M1`，且 `isMxPerGroup = true`。
2. 仅支持 `A/B/C` 都是 `FORMAT_ND`。
3. 仅支持 `aivNum == aicNum * 2`，与当前 QBMM StreamK kernel 的 AIC/AIV 协同方式一致。
4. dtype 和 shape 仍复用 `QuantBatchMatMulV3TilingUtil::CheckDtype` 与 `CheckShape`。
5. 仅在 DAV_3510 架构注册。

### 3.2 SK 小 MN 大 K 路径

对应 `CheckStreamKSKTiling()`，用于 MN tile 数很少、K 足够大的场景。

定义：

```text
dtypeSize = sizeof(A dtype)
fp4 dtypeSize 按 1 处理，用于收益阈值估算
kThreshold = max(8192, aicNum * 256) / dtypeSize
mCnt = ceil(M / 256)
nCnt = ceil(N / 256)
totalMNCnt = batchC * mCnt * nCnt
```

准入：

```text
ceil_align(K, 256) >= kThreshold
totalMNCnt <= aicNum / 2
```

这个路径认为 MN 方向不足以吃满核，因此把每个 MN tile 沿 K 方向拆给多个 AIC core。

### 3.3 tail/DPSK 路径

对应 `CheckStreamKDPSKTiling()`，用于主 MN tile 已能覆盖至少一轮 DP，但最后一轮 tail core 数较少的场景。

定义：

```text
dtypeSize = sizeof(A dtype)
fp4 dtypeSize 按 1 处理
kThreshold = max(8192, aicNum * 128) / dtypeSize
mCnt = ceil(M / 256)
nCnt = ceil(N / 256)
totalMNCnt = batchC * mCnt * nCnt
tailMnCnt = totalMNCnt % aicNum
```

准入：

```text
M % 256 == 0
N % 256 == 0
K >= kThreshold
totalMNCnt >= aicNum
tailMnCnt != 0
tailMnCnt <= aicNum / 2
```

这个路径和非量化 StreamK 的收益判断方向一致：主循环仍按 MN 做 DP，只有最后核利用率较低的 tail MN tile 进入 split-K。

## 4. Base Block 计算逻辑

base block 逻辑放在 `BaseBlockCalculator::ComputeBaseBlockStreamK()`，由 `QBMMV3StreamKTiling::CalcBaseBlock()` 调用。

### 4.1 对齐规则

```text
baseMAlign = transA ? elements_in_32B(A dtype) : 16
baseNAlign = transB ? 16 : elements_in_32B(B dtype)
baseKAlign = isMxPerGroup ? 64 : elements_in_32B(A dtype over 32B reduce block)
```

MX per-group 固定 `baseKAlign = 64`。这是因为 MX scale 的 K 维组织按 32 group，但 kernel 侧以 `ceil(K / 64) * 2` 表示两个 32-group scale，host 与 device 都需要在 64 粒度上保持一致。

### 4.2 初始 MN block

```text
baseM = ceil_align(min(M, 256), baseMAlign)
baseN = ceil_align(min(N, 256), baseNAlign)
mCnt = ceil(M / baseM)
nCnt = ceil(N / baseN)
mnCnt = batchC * mCnt * nCnt
```

### 4.3 SK 小 MN 分支

条件：

```text
mnCnt <= aicNum / 2
```

处理：

```text
if aicNum/3 < mCnt < aicNum/2:
    mCnt = aicNum/2
if aicNum/3 < nCnt < aicNum/2:
    nCnt = aicNum/2

baseM = ceil_align(ceil(M / mCnt), baseMAlign)
baseN = ceil_align(ceil(N / nCnt), baseNAlign)
mnCnt = batchC * mCnt * nCnt
streamKCnt = max(aicNum / mnCnt, 1)
singleCoreK = ceil(K / streamKCnt)
```

这里和非量化 StreamK 的思路一致：当 MN tile 远少于 core 数时，用 `streamKCnt` 把 K 拆开，补齐 core 并提升核利用率。额外的 `mCnt/nCnt` 调整用于避免某个单轴 tile 数刚好落在 `aicNum/3` 到 `aicNum/2` 之间时过度 split-K，尽量让 MN tile 接近半核规模。

### 4.4 tail/DPSK 分支

条件：

```text
mnCnt > aicNum / 2
```

处理：

```text
tailMnCnt = mnCnt % aicNum
streamKCnt = max(aicNum / tailMnCnt, 1)
skSingleCoreK = ceil(K / streamKCnt)
streamKCnt = ceil(K / skSingleCoreK)
singleCoreK = skSingleCoreK
```

这条路径只服务 tail MN tile。device scheduler 会把主 MN tile 当 DP 计算，tail MN tile 按 `skKTileNum = ceil(K / singleCoreK)` 拆成多个 K tile，并由 AIV epilogue 对 workspace partial 做累加。

### 4.5 baseK 与 L0 约束

两条路径汇合后：

```text
singleCoreK = ceil_align(singleCoreK, baseKAlign)
kValueMax = floor_align(elements_in_l0a_half / max(baseM, baseN), baseKAlign)
kValueAlign = ceil_align(K, baseKAlign)
baseK = min(singleCoreK, kValueMax, kValueAlign)
useTailWinLogic = false
```

其中：

```text
elements_in_l0a_half = GetShapeWithDataType(l0aSize / 2, A dtype)
```

`baseK` 不能超过单个 StreamK core 负责的 `singleCoreK`，也不能超过 L0A 半 buffer 容量。`useTailWinLogic=false` 表示 StreamK 不走原 ASW 的 tail-window 分裂规则。

### 4.6 写回 basic tiling

`QBMMV3StreamKTiling::CalcBaseBlock()` 会把结果写入 `BasicRunInfoTiling`：

```text
baseM/baseN/baseK
singleCoreM = min(M, baseM)
singleCoreN = min(N, baseN)
singleCoreK
usedCoreNum = aicNum
stepM = 1
stepN = 1
iterateOrder = 0
dbL0c = (baseM * baseN * sizeof(float) * 2 <= l0cSize) ? 2 : 1
```

## 5. L1 Tiling 计算逻辑

L1 逻辑放在 `L1TilingDataCalculator::ComputeL1TilingStreamK()`，由 `QBMMV3StreamKTiling::CalcL1Tiling()` 调用。

### 5.1 输入和目标

```text
targetK = singleCoreK != 0 ? singleCoreK : K
stepKMax = max(ceil(targetK / baseK), 1)
if isMxPerGroup:
    stepKMax = min(stepKMax, 4)
```

`stepKMax` 从大到小枚举，目标是在 L1 容量允许的前提下让一次 L1 装载覆盖更长 K，减少循环次数。MX 场景把 `stepK` 上限限制为 4，避免 issue queue stall。

### 5.2 L1 容量估算

对每个候选 `stepK`：

```text
kL1 = min(stepK * baseK, targetK)
baseASize = size(baseM * kL1, A dtype)
baseBSize = size(baseN * kL1, B dtype)
usedL1Size = (baseASize + baseBSize) * 2
```

MX per-group 还要加 scale：

```text
scaleBaseK = ceil_align(ceil(kL1 / 32), 2)
baseScaleASize = size(scaleBaseK * baseM, perTokenScale dtype)
baseScaleBSize = size(scaleBaseK * baseN, scale dtype)
usedL1Size += (baseScaleASize + baseScaleBSize) * 2
```

其中 `* 2` 对应 A/B 和 scale 的 double buffer 估算。

### 5.3 选择结果

第一个满足：

```text
usedL1Size <= leftL1Size
```

的 `stepK` 被采用：

```text
stepKa = stepKb = stepK
depthA1 = depthB1 = stepK * 2
scaleFactorA = scaleFactorB = 1
kL1 = min(stepKa * baseK, singleCoreK)
```

StreamK 路径当前不做 `scaleFactorA/B > 1` 的 scale 预取扩展，而是让 scale 与 `kL1` 同步搬运。这样实现更贴合 kernel 当前的 `scaleKL1 = ceil(kL1 / 64) * 2` 组织方式。

### 5.4 nBufferNum 估算

`QBMMV3StreamKTiling::CalculateNBufferNum4MX()` 会基于 `kL1` 再估一次 L1：

```text
B data      : size(baseN * kL1, B dtype) * 4
B scale     : size(baseN * ceil(kL1 / 32), scale dtype) * 2
bias        : size(baseN, bias dtype) * 2
A data      : size(baseM * kL1, A dtype) * 4
A scale     : size(baseM * ceil(kL1 / 32), perTokenScale dtype) * 2
nBufferNum  : usedL1Size < l1Size ? 4 : 2
```

注意：当前 `qbmm_mx_tensor_api_blaze.h` 调 `BlockMmadOp::Init()` 时 L1 参数第三项仍固定传 `2`，即 device 侧实际 L1 buffer 数目前固定为 2。`nBufferNum` 已写入 tiling data 并有日志，但后续如果要启用 4 buffer，需要继续把该字段传入 ops-tensor 的 `L1Params`。

## 6. Tiling Data 和 Workspace

`BasicAPICubeTiling` 新增：

```cpp
uint32_t singleCoreK;
uint32_t kL1;
uint32_t usedCoreNum;
```

StreamK tiling 写入：

```text
m/n/k
baseM/baseN/baseK
singleCoreK
kL1
usedCoreNum
isBias
dbL0C
stepKa = stepKb = min(host stepKa, host stepKb)
scaleKL1 = kL1
scaleFactorA/B = host value in [1, 127], otherwise fallback 1
nBufferNum
x1QuantMode = MX_PERGROUP_MODE
x2QuantMode = MX_PERGROUP_MODE
```

workspace 计算：

```text
workspaceSize =
    libApiWorkSpaceSize
  + aicNum * 256 * 256 * sizeof(float)
  + 16 MB
```

其中 `aicNum * 256 * 256 * sizeof(float)` 用于 StreamK partial workspace，`16 MB` 是 RPC workspace 预留。

## 7. ops-tensor Kernel 执行逻辑

### 7.1 Kernel wrapper

`qbmm_mx_tensor_api_blaze.h` 的 `QbmmMxBasicApiKernel` 做了以下接入：

1. include 路径改为 `blaze/gemm/...`。
2. kernel 入参新增 `workspaceGm`。
3. `ProblemShape` 改为 `AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>`，第四维表示 `batchC`。
4. `QBMMStreamKParams` 中的 `baseM/baseN/baseK` 使用 tiling data，不再写死 `128/128/256`。
5. `BlockSchedulerParams` 使用 tiling data：

```text
usedCoreNum
baseM
baseN
baseK
singleCoreK
kL1
```

### 7.2 Scheduler

QBMM scheduler 继承非量化 StreamK scheduler：

```cpp
class BlockSchedulerQBmmStreamK
    : public BlockSchedulerMatmulStreamK<ProblemShape_>
```

非量化 scheduler 的核心逻辑被复用：

```text
mTileNum = ceil(M / baseM)
nTileNum = ceil(N / baseN)
skKTileNum = ceil(K / singleCoreK)
tailMNTileNum = (mTileNum * nTileNum) % usedCoreNum
tileNum = (mTileNum * nTileNum - tailMNTileNum) + tailMNTileNum * skKTileNum
totalMNTileNumInDP = mTileNum * nTileNum - tailMNTileNum
```

`CheckIsSkScene(tileIdx)` 判断当前 tile 是否属于最后一轮 SK 区间。DP 区间 `curKTileNum=1`，SK 区间 `curKTileNum=skKTileNum`。

QBMM scheduler 额外保存 `batchA1..batchC4`，为 batch offset 计算保留接口。

### 7.3 AIC 主循环

`KernelQBmmStreamK::operator()` 中 AIC 部分流程：

1. 构造 `BlockSchedulerQBmmStreamK`。
2. 读取 `tileL1 = {baseM, baseN, kL1, 1}` 和 `tileL0 = {baseM, baseN, baseK, 1}`。
3. 初始化 `BlockMmadOp`：

```text
l1Params.kL1 = schParams.kL1
l1Params.scaleKL1 = ceil(kL1 / 64) * 2
l1Params.l1BufNum = 2
dbL0C = qbmmParams.dbL0C > 1
```

4. 计算 tail SK tile 数：

```text
tailSKTotalTileNum = ((mTileNum * nTileNum) % usedCoreNum) * skKTileNum
```

5. 对每个 `tileIdx = blockIdx; tileIdx < tileNum; tileIdx += usedCoreNum`：
   - DPSK 场景下对最后两轮 tail SK tile 做 `tmpTileIdx` 交换，保持 tail split-K 和 epilogue 时序。
   - 通过 scheduler 得到 `singleCoreShape`、`singleCoreCoord`、`kSingleCore`。
   - 按 `(core slot, k tile)` 计算 workspace offset。
   - slice 出当前 A、B、scaleA、scaleB、bias、C 和 workspace。
   - 调 `blockMmadOp(..., bs.CheckIsSkScene(tmpTileIdx))`。
6. AIC 最后通过 `CrossCoreSetFlag` 通知 AIV epilogue。

### 7.4 MX BlockMmad

`block_mmad_mx_streamk.h` 负责单个 tile 的 MX MMAD pipeline：

1. specialization 改为明确匹配 `MatmulMultiBlockWithStreamK<FixpOpti_, FUSED_OP_TYPE_>`。
2. `Init()` 保存：

```text
kL1
scaleKL1
l1BufNum
kL1Iter = ceil(K / kL1)
baseM/baseN/baseK
dbL0C
```

3. L1 buffer 布局同时考虑：
   - A data
   - B data
   - A scale
   - B scale
   - bias
   - fullLoadMode 和非 fullLoadMode

4. GM 到 L1：
   - A/B 按 `kL1` slice。
   - scale 按 `scaleKL1` slice，scale K 长度为 `ceil(K / 64) * 2`。
   - fp4 场景通过 `sizeShift` 处理半字节存储。

5. L1 到 L0：
   - A/B data 使用 `CopyL12L0A/B`。
   - scale 使用 `CopyL12L0ScaleA/B`。
   - scale 目的地改为 `Location::L0ScaleA` 和 `Location::L0ScaleB`，不再把 scale 当作普通 L0A/L0B 数据地址。
   - 每个 L0 K tile 只 slice 当前 `curKL0` 对应的 scale。

6. MMAD：
   - `MmadParams.k` 使用 `ceil_align(curKL0, 64)`。
   - MX trait 改为 `Blaze::Gemm::Tile::MmadTraitMX`。
   - 有 bias 且是第一个 K tile 时走带 bias 的 MMAD，否则走普通累加。

### 7.5 AIV Epilogue

AIV 侧逻辑：

```text
lastLoopTotalCnt = (mTileNum * nTileNum % usedCoreNum) * skKTileNum
```

只有 `blockIdx < lastLoopTotalCnt * taskRatio` 的 AIV 参与 epilogue，其余 AIV 等待 AIC flag 后直接返回。参与 epilogue 的 AIV 等 AIC 完成后，调用 `BlockEpilogueQBmmStreamK` 从 workspace 读 split-K partial，做累加和 cast，再写回 C。

## 8. 与非量化 StreamK 的一致点和 MX 差异

一致点：

1. 复用非量化 `BlockSchedulerMatmulStreamK` 的 tile 组织。
2. 小 MN 大 K 场景通过 `streamKCnt` 把 K 拆给多个 core。
3. tail/DPSK 场景只把最后不满一轮的 MN tile 进入 split-K。
4. AIC 写 workspace partial，AIV epilogue 汇总 partial 并写 C。

MX 差异：

1. 准入限定 MX per-group、ND format、AIV:AIC = 2:1。
2. K 方向对齐固定为 64，用于匹配 MX scale 的 `ceil(K / 64) * 2` 表达。
3. L1 计算要同时考虑 A/B data 和 A/B scale。
4. StreamK L1 `stepK` 最大限制为 4。
5. device 侧需要独立搬运 scale 到 `L0ScaleA/B`，MMAD 使用 MX trait。
6. tiling data 额外携带 `singleCoreK`、`kL1`、`usedCoreNum`。

## 9. 类图

### 9.1 Host tiling 类关系

```mermaid
classDiagram
direction LR

class QuantBatchMatmulV3TilingBase {
  +GetPlatformInfo()
  +GetShapeAttrsInfo()
  +DoOpTiling()
  +DoLibApiTiling()
  +GetWorkspaceSize()
  +PostTiling()
}

class QBMMV3StreamKTiling {
  -QuantBatchMatmulV3BasicAPITilingData tilingDataSelf_
  -BasicRunInfoTiling basicTiling_
  -uint64_t mCnt_
  -uint64_t nCnt_
  -uint64_t mnCnt_
  -uint64_t streamKCnt_
  -uint64_t kL1_
  +IsCapable()
  -CheckStreamKSKTiling()
  -CheckStreamKDPSKTiling()
  -CalcBaseBlock()
  -CalcL1Tiling()
  -SetTilingData()
}

class BaseBlockCalculator {
  +Compute(BaseBlockMode)
  +GetOutput()
  -ComputeBaseBlockStreamK()
}

class BaseBlockRes {
  +baseM
  +baseN
  +baseK
  +mCnt
  +nCnt
  +mnCnt
  +streamKCnt
  +singleCoreK
}

class L1TilingDataCalculator {
  +Compute(L1TilingMode)
  +GetOutput()
  -ComputeL1TilingStreamK()
}

class L1TilingData {
  +depthKa
  +depthKb
  +stepKa
  +stepKb
  +scaleFactorA
  +scaleFactorB
}

QuantBatchMatmulV3TilingBase <|-- QBMMV3StreamKTiling
QBMMV3StreamKTiling --> BaseBlockCalculator
QBMMV3StreamKTiling --> L1TilingDataCalculator
BaseBlockCalculator --> BaseBlockRes
L1TilingDataCalculator --> L1TilingData
QBMMV3StreamKTiling --> QuantBatchMatmulV3BasicAPITilingData
```

### 9.2 Kernel 类关系

```mermaid
classDiagram
direction LR

class QbmmMxBasicApiKernel {
  <<function>>
  parses tiling data
  builds Params
}

class KernelQBmmStreamK {
  +operator()(Params)
  -AIC main loop
  -AIV epilogue
}

class BlockSchedulerMatmulStreamK {
  +GetTileL1Shape()
  +GetTileL0Shape()
  +GetMNKTileNum()
  +GetSingleCoreShape()
  +CheckIsSkScene()
}

class BlockSchedulerQBmmStreamK {
  +GetBatchCOffset()
}

class BlockMmadMXStreamK {
  +Init()
  +operator()
  -CopyScalesInL1()
  -Iterate()
  -Mmad()
}

class BlockEpilogueQBmmStreamK {
  +Init()
  +operator()
  -Run()
}

QbmmMxBasicApiKernel --> KernelQBmmStreamK
KernelQBmmStreamK --> BlockSchedulerQBmmStreamK
BlockSchedulerMatmulStreamK <|-- BlockSchedulerQBmmStreamK
KernelQBmmStreamK --> BlockMmadMXStreamK
KernelQBmmStreamK --> BlockEpilogueQBmmStreamK
BlockMmadMXStreamK --> "L0ScaleA/B copy"
BlockEpilogueQBmmStreamK --> "workspace partial reduce"
```

## 10. 运行时日志点

可以搜索日志关键字 `QBMM StreamK` 观察 tiling 流程。

| 日志 | 含义 |
| --- | --- |
| `QBMM StreamK only supports MX per-group input` | 非 MX per-group，StreamK 拒绝。 |
| `QBMM StreamK only supports ND A/B/C format` | 输入输出 format 不满足 ND 限制。 |
| `QBMM StreamK only supports aivNum == aicNum * 2` | AIV/AIC 比例不满足 kernel 要求。 |
| `QBMM StreamK SK reject` | 小 MN 大 K 路径因 K 阈值或 MN tile 数不满足被拒绝。 |
| `QBMM StreamK SK capable` | 小 MN 大 K 路径准入成功。 |
| `QBMM StreamK tail check` | tail/DPSK 路径准入检查结果，包含 `tailMnCnt`。 |
| `QBMM StreamK capability result` | 最终准入结果。 |
| `QBMM StreamK SK base path` | base block 进入 SK 分支，输出 `mCnt/nCnt/mnCnt/streamKCnt/singleCoreK`。 |
| `QBMM StreamK tail base path` | base block 进入 tail/DPSK 分支，输出 `tailMnCnt/streamKCnt/singleCoreK`。 |
| `QBMM StreamK base result` | baseM/baseN/baseK 和 L0 约束后的最终 base 结果。 |
| `QBMM StreamK CalcBaseBlock` | 写回 host basic tiling 后的 base 汇总。 |
| `QBMM StreamK L1 result` | L1 calculator 选出的 `stepK/depth/kL1/usedL1Size`。 |
| `QBMM StreamK CalcL1Tiling` | 写回 host basic tiling 后的 L1 汇总。 |
| `QBMM StreamK nBufferNum` | host 估算的 L1 buffer 数。 |
| `QBMM StreamK SetTilingData` | 最终写入 tiling data 的 M/N/K/base/singleCoreK/kL1/usedCore/stepK/nBuffer。 |
| `QBMM StreamK workspace size` | workspace 最终大小。 |

## 11. 构建和集成注意事项

1. `cmake/third_party/ops-tensor.cmake` 已切到 `guiruoyu/ops-tensor.git` 的 `9824056ae84c53a4105a834f9dbd779ea0f3d222`。
2. 当前 `third_party/ops-tensor` 工作树仍有本地未提交 kernel 修改，以及两个 untracked scale copy header。若要让干净环境也自动拉到这些 kernel 修改，需要先把它们提交到 `guiruoyu/ops-tensor`，再更新 `OPTENSOR_TAG_ID`。
3. 当前 `ops-nn` 工作树中 `qbmm_streamk_tiling.h/.cpp` 也是 untracked 新文件，需要随 host 修改一起提交。
4. 已验证可生成：
   - `build/libophost_nn.so`
   - `build_out/cann-ops-nn-custom_linux-x86_64.run`
5. 已验证 package 日志包含 `[SUCCESS] Build package success!`。

