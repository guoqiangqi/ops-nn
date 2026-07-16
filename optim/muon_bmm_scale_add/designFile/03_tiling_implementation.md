# MuonBmmScaleAdd Host Tiling 详细实现

## 1. 文档目的

本文档单独定义 `MuonBmmScaleAdd` V1 的 Host Tiling 实现，作为以下文档的下沉设计：

- [01_operator_overview.md](./01_operator_overview.md)：算子语义与总体方案；
- [02_implementation_plan.md](./02_implementation_plan.md)：完整工程实施计划。

设计约束以 `01_operator_overview.md` 为准；`02_implementation_plan.md` 只作为工程布局参考。若二者与本文存在冲突，应先按 overview 修正本文。实现侧统一使用内部 Op 名 `MuonBmmScaleAdd`、文件前缀 `muon_bmm_scale_add_` 和公开 aclnn API 名 `aclnnMuonBmmScaleAdd*`。

本文只展开 Tiling：输入和属性读取、平台资源解析、数据结构、`mTile` 选择、task 切分、ASW、tiling key、序列化、错误处理和 UT。ASW 的 Host/Kernel 共享公式以 [08_asw_algorithm_implementation.md](./08_asw_algorithm_implementation.md) 为准；AIC/AIV 指令流水与 CrossCore flag 的实现由后续 Kernel 详细设计负责。

当前 aclnn 第一段接口为：

```cpp
aclnnStatus aclnnMuonBmmScaleAddGetWorkspaceSize(
    const aclTensor *x1,
    const aclTensor *x2,
    const aclTensor *bias,
    float alpha,
    const aclScalar *beta,
    aclTensor *y,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);
```

aclnn 层将参数转换为内部 Op 属性：

```text
alpha: required float attr
beta:  required float attr
```

`beta==nullptr` 时 aclnn 下沉 `1.0f`，非空时下沉 `beta->ToFloat()`。Tiling 不接触 `aclScalar`，只读取 alpha/beta 两个 float 属性，并用局部 `needBetaMul = (beta != 1.0f)` 选择 tilingKey。

## 2. V1 Tiling 边界

### 2.1 支持范围

```text
x1:   [Batch, M, K], BF16, ND
x2:   [Batch, K, N], BF16, ND
bias: [Batch, M, N], BF16, ND
y:    [Batch, M, N], BF16, ND
```

约束：

- rank 固定为 3；
- `Batch/M/N/K > 0`；
- `transA=false`、`transB=false`，不支持 transpose，Tiling 不读取 transpose 属性；
- 不支持 batch/bias broadcast；
- tensor dtype 仅 BF16；
- `y` 不允许与 `x1`、`x2` 或 `bias` 共享存储；
- `Batch/M/N/K` 不要求整除 tile，M/N/K 尾块都属于合法 V1 输入；
- alpha 是必选 `float` 值属性；
- beta 是 aclnn 归一化后的必选 float 属性；
- kernel 按 overview 推荐的 MIX AIC 1:2 方案设计，目标产品和 kernel 类型须在 Phase 0 确认；
- MuonBmmScaleAdd Tiling/Kernel 自有 workspace 为 0；公开 aclnn workspace 仍按 executor 实际图返回。

公开 aclnn 接口的 x1/x2/bias 可以连续，也可以是非连续 ND view。必选指针判空后，aclnn 不做连续性检查，直接对三者分别调用 `l0op::Contiguous`。因此 Level-0、Host Tiling 和 Kernel 的内部契约固定为连续 ND x1/x2/bias，TilingData 不下发 view stride；y 由 Kernel 直接写回，必须为连续 ND。

直接图调用若绕过 aclnn，必须由其运行时入口在进入 MuonBmmScaleAdd 前保证四个 tensor 满足上述内部连续性契约。当前 V1 不接受把非连续 view 直接交给 Muon 节点，也不在 Tiling/Kernel 内补救 stride。

aclnn 已做第一层校验，Tiling 必须再次校验直接图调用可能传入的非法 shape、dtype、format 和 attr，不能依赖 aclnn 一定是唯一入口。

内存重叠校验需要实际存储区间；若 TilingContext 不提供地址或区间信息，该项由 aclnn 或直接图调用的运行时入口负责，不能伪装成 Host Tiling 已重复校验。直接图调用仍必须遵守“不原地写”的 V1 契约。

### 2.2 固定策略

```text
nTile       = 256
kL1Tile     = 128
kL0Tile     = 64
mTileMax    = 256
mTileAlign  = 2
minMTile    = 2
l0ABufNum   = 2
l0BBufNum   = 2
epilogueBuf = 1
batchSplit  = 1
```

V1 只动态计算 `mTile`、task/core/round 数和 ASW 窗口长度。小 N tile、尾轮跨核再切分、split-K、batch 内拆分、Stream-K 和多 dtype 不进入本实现。

## 3. 计划文件

```text
op_host/op_tiling/arch35/
├── muon_bmm_scale_add_tiling.h
└── muon_bmm_scale_add_tiling.cpp

op_kernel/arch35/
├── muon_bmm_scale_add_tiling_data.h
└── muon_bmm_scale_add_tiling_key.h
```

职责：

- `muon_bmm_scale_add_tiling.h`：输入/属性索引、常量、CompileInfo、Host Tiling 类声明和辅助结构；
- `muon_bmm_scale_add_tiling.cpp`：TilingParse、校验、算法、数据提交和 `IMPL_OP_OPTILING` 注册；
- `muon_bmm_scale_add_tiling_data.h`：Host/Kernel 共用的 8 字节对齐数据结构；
- `muon_bmm_scale_add_tiling_key.h`：目标产品确认 MIX AIC 1:2 后，定义 `HAS_BETA=0/1` 两个模板组合。

实现命名固定为 `MuonBmmScaleAdd`/`muon_bmm_scale_add_*`；公开 aclnn API 使用 `aclnnMuonBmmScaleAdd*`。文件、结构体、注册名和测试必须保持同一命名体系，不使用缩写。

## 4. 常量与索引

建议在 `muon_bmm_scale_add_tiling.h` 集中定义：

```cpp
namespace optiling::muon_bmm_scale_add {
constexpr size_t X1_INDEX = 0;
constexpr size_t X2_INDEX = 1;
constexpr size_t BIAS_INDEX = 2;
constexpr size_t Y_INDEX = 0;

constexpr size_t ALPHA_ATTR_INDEX = 0;
constexpr size_t BETA_ATTR_INDEX = 1;
constexpr size_t HAS_BETA_ATTR_INDEX = 2;

constexpr uint32_t EXPECTED_RANK = 3;
constexpr uint32_t BATCH_DIM = 0;
constexpr uint32_t M_DIM = 1;
constexpr uint32_t X1_K_DIM = 2;
constexpr uint32_t X2_K_DIM = 1;
constexpr uint32_t N_DIM = 2;

constexpr uint32_t N_TILE = 256;
constexpr uint32_t K_L1_TILE = 128;
constexpr uint32_t K_L0_TILE = 64;
constexpr uint32_t M_TILE_MAX = 256;
constexpr uint32_t M_TILE_ALIGN = 2;
constexpr uint32_t MIN_M_TILE = 2;
constexpr uint32_t L0A_BUF_NUM = 2;
constexpr uint32_t L0B_BUF_NUM = 2;
constexpr uint32_t EPILOGUE_BUF_NUM = 1;
constexpr uint32_t BATCH_SPLIT = 1;
constexpr uint64_t WORKSPACE_SIZE = 0;
}
```

Cube/Fixpipe 的 M/N/K 物理对齐值不得在 Phase 0 前凭经验写死。验证完成后再增加：

```text
CUBE_M_ALIGN
CUBE_N_ALIGN
CUBE_K_ALIGN
FIXPIPE_M_ALIGN
FIXPIPE_N_ALIGN
```

并将验证来源记录在代码注释和本文档中。

## 5. CompileInfo 与 TilingParse

### 5.1 CompileInfo

```cpp
struct MuonBmmScaleAddCompileInfo {
    platform_ascendc::SocVersion socVersion;
    NpuArch npuArch;

    uint32_t aicNum;
    uint32_t aivNum;

    uint64_t ubSize;
    uint64_t l1Size;
    uint64_t l0ASize;
    uint64_t l0BSize;
    uint64_t l0CSize;

    bool supportBf16Mmad;
    bool supportL0cToAiv;
    bool supportMixAic1To2;
};
```

`aivLocalSize` 不预先等同于 UB：overview 使用的是 AIV 可见本地空间口径，而仓库部分平台信息中的 UB 可能小于 256 KiB。Phase 0 必须确认 `accChunk/biasChunk/outChunk` 实际使用的存储位置及其可查询资源；确认后再增加对应 CompileInfo 字段。

### 5.2 TilingParse 流程

```cpp
ge::graphStatus TilingPrepareForMuonBmmScaleAdd(gert::TilingParseContext *context)
{
    // 1. context/platform/compileInfo 判空
    // 2. PlatformAscendC(platformInfo)
    // 3. 读取 SoC/NPU arch、AIC/AIV 数
    // 4. 读取 UB/L1/L0A/L0B/L0C
    // 5. 从平台能力表读取 BF16 MMAD、L0C->AIV、MIX 1:2 能力
    // 6. 返回 GRAPH_SUCCESS；能力是否满足由 DoTiling 报出明确错误
}
```

平台解析写法参考：

- `matmul/batch_mat_mul_v3/op_host/op_tiling/batch_mat_mul_v3_tiling.cpp`；
- `PlatformAscendC::GetCoreNumAic/GetCoreNumAiv/GetCoreMemSize`。

### 5.3 资源检查口径

Tiling 需要检查实际分配需求，而不是只比较产品宣传总容量：

```text
l1ARequired  = mTileMax * kL1Tile * sizeof(bfloat16) = 64 KiB
l1BRequired  = kL1Tile * nTile * sizeof(bfloat16)    = 64 KiB
l1Required   = l1ARequired + l1BRequired             = 128 KiB

l0ARequired  = 2 * mTileMax * kL0Tile * 2            = 64 KiB
l0BRequired  = 2 * kL0Tile * nTile * 2               = 64 KiB
l0CRequired  = mTileMax * nTile * sizeof(float)       = 256 KiB

aivRequired = accChunk 128 KiB + biasChunk 64 KiB + outChunk 64 KiB
            = 256 KiB
```

同时验证：

```text
aicNum > 0
aivNum >= 2 * aicNum（或平台提供等价的 MIX 1:2 能力保证）
supportBf16Mmad == true
supportL0cToAiv == true
supportMixAic1To2 == true
```

AIV 本地空间和 Fixpipe 能力在 Phase 0 未闭合前，Tiling 代码不得以占位 true 绕过。

## 6. TilingData 设计

### 6.1 序列化结构

```cpp
#pragma pack(push, 8)
struct alignas(8) MuonBmmScaleAddTilingData {
    // 问题规模
    uint64_t batch;
    uint64_t m;
    uint64_t n;
    uint64_t k;

    // 调度
    uint64_t taskNum;
    uint32_t coreNum;
    uint32_t activeCoreNum;
    uint32_t roundNum;
    uint32_t batchSplit;
    uint32_t mBlockNum;
    uint32_t nBlockNum;

    // 逻辑 tile
    uint32_t mTile;
    uint32_t nTile;
    uint32_t kL1Tile;
    uint32_t kL0Tile;

    // 物理约束，值由 Phase 0 确认
    uint32_t cubeMAlign;
    uint32_t cubeNAlign;
    uint32_t cubeKAlign;
    uint32_t fixpipeMAlign;
    uint32_t fixpipeNAlign;

    // buffer
    uint32_t l0ABufNum;
    uint32_t l0BBufNum;
    uint32_t epilogueBufNum;

    // ASW
    uint32_t aswWindowLen;
    uint32_t scheduleReserved;

    // epilogue；是否执行 beta 乘法仅由 tilingKey 表达
    float alpha;
    float beta;
};
#pragma pack(pop)

static_assert(sizeof(MuonBmmScaleAddTilingData) % sizeof(uint64_t) == 0);
```

具体 `sizeof` 由最终编译器和字段顺序确认，Host UT 必须断言 8 字节对齐，并校验 raw tiling data 的完整字节布局。

### 6.2 字段约束

| 字段 | 约束 |
| --- | --- |
| `batch/m/n/k` | 全部大于 0 |
| `taskNum` | `batch*mBlockNum*nBlockNum`，checked multiply |
| `coreNum` | 平台 AIC 数 |
| `activeCoreNum` | `min(coreNum, taskNum)`，大于 0 |
| `roundNum` | `ceil_div(taskNum, activeCoreNum)`，大于 0 |
| `batchSplit` | V1 固定 1，表示一个 task 只属于一个 batch |
| `mTile` | 偶数且 `2 <= mTile <= 256`；M=1 时允许逻辑 tile 大于 M |
| `nTile/kL1Tile/kL0Tile` | 固定 256/128/64 |
| `aswWindowLen` | `coreNum` 的不大于 `sqrt(coreNum)` 的最大因子，大于 0 |
| `scheduleReserved` | V1 固定 0，作为布局保留字段，不参与分支 |
| `alpha` | 原样保存 aclnn 的 `float alpha` |
| `beta` | 保存 aclnn 归一化后的实际值 |

`mTileAlign`、`minMTile`、固定 buffer 数等算法常量不必重复序列化；只有 kernel 实际使用的值才写入 TilingData。overview 中的这些字段作为 Host 策略可观测量，可通过日志和 UT 验证。

## 7. Host Tiling 主流程

实现一个继承仓库统一 Tiling 基类的单一策略类：

```cpp
class MuonBmmScaleAddTiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit MuonBmmScaleAddTiling(gert::TilingContext *context)
        : Ops::NN::Optiling::TilingBaseClass(context) {}

protected:
    bool IsCapable() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    void DumpTilingInfo() override;

private:
    ge::graphStatus ReadTensorInfo();
    ge::graphStatus ReadAttrs();
    ge::graphStatus CheckTensorInfo();
    ge::graphStatus CalculateMBlock();
    ge::graphStatus CalculateTaskInfo();
    ge::graphStatus CalculateAsw();
};
```

`TilingBaseClass::DoTiling()` 统一执行以下顺序：

```text
GetShapeAttrsInfo
  -> ReadTensorInfo + ReadAttrs + CheckTensorInfo
GetPlatformInfo
IsCapable
DoOpTiling
  -> CalculateMBlock + CalculateTaskInfo + CalculateAsw
DoLibApiTiling
GetWorkspaceSize
PostTiling
context->SetTilingKey(GetTilingKey())
DumpTilingInfo
```

参数、shape、计算或提交失败返回 `ge::GRAPH_FAILED`；平台能力不匹配时 `IsCapable()` 返回 false，基类返回
`ge::GRAPH_PARAM_INVALID`。V1 只有一个派生类并由入口直接构造，不需要引入 `TilingRegistry`。

## 8. 输入、输出和属性读取

### 8.1 Tensor 信息

Tiling 从 context 读取：

```text
InputShape(0): x1
InputShape(1): x2
InputShape(2): bias
OutputShape(0): y

InputDesc(0..2)
OutputDesc(0)
```

检查：

1. shape/desc 均非空；
2. origin/storage rank 均符合 V1；
3. dtype 均为 BF16；
4. origin/storage format 均为 ND；
5. shape 关系：

```text
x1 = [B, M, K]
x2 = [B, K, N]
bias = [B, M, N]
y = [B, M, N]
```

6. 所有维度大于 0；
7. 维度转换为 `uint64_t` 前检查非负；
8. 计算元素数和 GM offset 上界时使用 checked multiply/add。

连续性策略按第 2.1 节处理：aclnn 路径在进入 Level-0 前完成 x1/x2/bias 的 Contiguous 预处理；直接图调用由其运行时入口保证连续性。若 TilingContext 能提供 stride/连续性信息，应再次校验四个 tensor 连续；若不能提供，则把该条件明确记录为调用前置契约。TilingData 和 Kernel 均不携带或解码 view stride。

### 8.2 属性读取

属性和输入索引固定为：

```text
attr 0: alpha required float
attr 1: beta  required float
```

伪代码：

```cpp
auto attrs = context_->GetAttrs();
OP_TILING_CHECK(attrs == nullptr, ..., return ge::GRAPH_FAILED);

const float *alpha = attrs->GetAttrPointer<float>(ALPHA_ATTR_INDEX);
const float *beta = attrs->GetAttrPointer<float>(BETA_ATTR_INDEX);
OP_TILING_CHECK(alpha == nullptr || beta == nullptr, ..., return ge::GRAPH_FAILED);

alpha_ = *alpha;
beta_ = *beta;
needBetaMul_ = beta_ != 1.0f;
```

`alpha` 和 `beta` 属性都必须存在。Graph/OpDef/Level-0 不传递 `has_beta` 参数；Tiling 根据 beta 值选择 tilingKey。

不对 alpha/beta 做有限值校验或 0/1 特化，按 FP32 bit/value 语义传递。

参考：

- `optim/apply_adam_w_v2/op_host/apply_adam_w_v2_tiling_arch35.cpp` 的 `GetAttrPointer<float/bool>`。

## 9. Checked Arithmetic

实现统一辅助函数，禁止散落未检查乘法：

```cpp
bool CheckedAdd(uint64_t a, uint64_t b, uint64_t &out);
bool CheckedMul(uint64_t a, uint64_t b, uint64_t &out);
uint64_t CeilDiv(uint64_t value, uint64_t divisor); // divisor 已验证 > 0
```

至少检查：

```text
Batch * mBlockNum
(Batch * mBlockNum) * nBlockNum
M * K
K * N
M * N
Batch * M * K
Batch * K * N
Batch * M * N
max GM element offset + 1
元素数 * sizeof(bfloat16/float)
```

TilingData 中窄字段赋值前检查不超过 `uint32_t` 上限。不能依赖 `static_cast<uint32_t>` 截断。

## 10. mTile 选择算法

### 10.1 目标 block 数

```text
nBlockNum = ceil_div(N, nTile)
outerParallel = Batch * nBlockNum

minMBlockNum = ceil_div(M, mTileMax)
targetMBlockNum = max(minMBlockNum, ceil_div(coreNum, outerParallel))
maxMBlockNum = ceil_div(M, minMTile)
targetMBlockNum = min(targetMBlockNum, maxMBlockNum)
```

含义：

- `minMBlockNum` 满足 `mTile<=256` 的容量要求；
- `ceil_div(coreNum, outerParallel)` 尝试通过 M 维补充铺核；
- `maxMBlockNum` 避免要求小于最小 tile；
- 如果 `mTile=2` 后仍铺不满，不再拆 N/K/Batch。

`outerParallel`、target 计算全部使用 checked arithmetic；因 Batch/N 均大于 0，`outerParallel` 必须大于 0。

### 10.2 候选遍历

```cpp
struct MTileCandidate {
    uint32_t tile;
    uint64_t blockNum;
    uint64_t tailRows;
    uint64_t extraBlocks;
    uint64_t imbalance;
};

bool Better(const MTileCandidate &lhs, const MTileCandidate &rhs)
{
    return std::tie(lhs.extraBlocks, lhs.imbalance, -lhs.tile) <
           std::tie(rhs.extraBlocks, rhs.imbalance, -rhs.tile);
}
```

实现时避免对无符号 `tile` 直接取负，可按以下显式比较：

```cpp
if (lhs.extraBlocks != rhs.extraBlocks) {
    return lhs.extraBlocks < rhs.extraBlocks;
}
if (lhs.imbalance != rhs.imbalance) {
    return lhs.imbalance < rhs.imbalance;
}
return lhs.tile > rhs.tile;
```

候选：

```cpp
for (uint32_t tile = MIN_M_TILE; tile <= M_TILE_MAX; tile += M_TILE_ALIGN) {
    uint64_t blockNum = CeilDiv(m_, tile);
    if (blockNum < targetMBlockNum) {
        continue;
    }
    uint64_t tailRows = m_ - (blockNum - 1) * tile;
    candidate.extraBlocks = blockNum - targetMBlockNum;
    candidate.imbalance = tile - tailRows;
    ...
}
```

至少会有 `tile=2` 候选；M=1 时该候选得到 `blockNum=1, tailRows=1`，最终选择 `mTile=2`。因此 M=1 是正常候选结果，不是单独的无候选回退路径。

### 10.3 样例

| M | targetMBlockNum | 结果 | 切分 |
| ---: | ---: | ---: | --- |
| 1 | 1 | `mTile=2` | 1 个有效行 tile |
| 2 | 1 | `mTile=2` | 2 |
| 257 | 2 | `mTile=130` | 130 + 127 |
| 300 | 2 | `mTile=150` | 150 + 150 |
| 511 | 2 | `mTile=256` | 256 + 255 |
| 513 | 3 | `mTile=172` | 172 + 172 + 169 |

`M=300 -> 150+150` 只在 `targetMBlockNum=2` 时成立。例如 `Batch=1,N<=256,coreNum=32` 时 target 会提高，算法会选择更多 M blocks；UT 必须同时给出 `Batch/N/coreNum`，不能只给 M 就断言固定结果。

## 11. Task 与核数计算

mTile 确定后重新计算：

```text
mBlockNum = ceil_div(M, mTile)
nBlockNum = ceil_div(N, nTile)
taskNum = Batch * mBlockNum * nBlockNum
activeCoreNum = min(coreNum, taskNum)
roundNum = ceil_div(taskNum, activeCoreNum)
batchSplit = 1
```

约束：

- `taskNum > 0`；
- `activeCoreNum > 0`；
- `activeCoreNum <= aicNum`；
- 平台能为每个 active AIC 配套两个 AIV；
- `mBlockNum/nBlockNum/activeCoreNum/roundNum` 写入 uint32 前检查范围。

Kernel ASW round：

```text
for roundIdx in [0, roundNum):
  taskId = logicalCoreId + roundIdx * activeCoreNum
  if taskId >= taskNum:
    skip before BasicBlock/Sync
```

每个 `taskId` 的解码和 tail 合同如下；这些有效长度由 Kernel 根据 TilingData 计算，不需要额外序列化：

```text
batchIdx = taskId / (mBlockNum * nBlockNum)
innerIdx = taskId % (mBlockNum * nBlockNum)
(mIdx, nIdx) = ASW(innerIdx)

mOffset = mIdx * mTile
nOffset = nIdx * nTile
mValid = min(mTile, M - mOffset)
nValid = min(nTile, N - nOffset)

for kL1Offset in range(0, K, kL1Tile):
  kValidL1 = min(kL1Tile, K - kL1Offset)
  for kL0Offset in range(0, kValidL1, kL0Tile):
    kValidL0 = min(kL0Tile, kValidL1 - kL0Offset)
```

`mBlockNum*nBlockNum`、offset 和剩余长度的计算同样使用 checked arithmetic。Kernel 只能写回 `mValid*nValid` 有效区域，不能要求 M/N/K 对 tile 整除。

Host UT 应证明所有 `[0, taskNum)` 恰好分配一次，并检查 `taskNum` 不能整除 `activeCoreNum` 的场景；同时覆盖 M/N/K 分别产生尾块和三者同时产生尾块的组合。

## 12. ASW Host 决策

### 12.1 输出字段

```text
aswWindowLen = largest factor of coreNum not greater than sqrt(coreNum)
roundNum = ceil_div(taskNum, activeCoreNum)
```

Kernel 坐标恢复主参考：

- `matmul/batch_mat_mul_v3/op_kernel/arch35/batch_mat_mul_v3_asw_block_advanced.h`；
- overview 第 5.2 节。

### 12.2 窗口长度

```cpp
uint32_t GetAswWindowLen(uint32_t coreNum)
{
    uint32_t factor = static_cast<uint32_t>(sqrt(coreNum));
    while (factor > 1 && coreNum % factor != 0) {
        --factor;
    }
    return factor;
}
```

32 个 AIC 时得到 `aswWindowLen=4`。使用平台 `coreNum` 而不是当前 shape 的 `activeCoreNum`，与 BatchMatMulV3 保持一致。

### 12.3 坐标与合法性

Kernel 按第 11 章恢复 `taskId/batchIdx/innerIdx` 后：

```text
mainWindow = min(aswWindowLen, mBlockNum)
mainRow = mBlockNum / mainWindow - 1
tailWindow = mBlockNum - mainRow * mainWindow

rowIdx = innerIdx / (nBlockNum * mainWindow)
if rowIdx < mainRow:
  mIdx = rowIdx * mainWindow + innerIdx % mainWindow
  nIdx = (innerIdx / mainWindow) % nBlockNum
else:
  rowIdx = mainRow
  tailIndex = innerIdx - mainRow * mainWindow * nBlockNum
  mIdx = mainRow * mainWindow + tailIndex % tailWindow
  nIdx = (tailIndex / tailWindow) % nBlockNum

if rowIdx is odd:
  nIdx = nBlockNum - 1 - nIdx
```

完整公式、不变式和样例见 [08_asw_algorithm_implementation.md](./08_asw_algorithm_implementation.md)。UT 对小规模 `Batch/mBlockNum/nBlockNum/coreNum` 穷举，验证：

- 坐标均在范围内；
- 无重复；
- 无遗漏；
- 访问数等于 `Batch*mBlockNum*nBlockNum`；
- Batch 位于 ASW 外层；
- `taskNum=52,coreNum=32` 的最后 12 个物理位置被过滤，不映射回已有坐标。

## 13. Tiling Key

### 13.1 Key 定义

目标产品确认支持 overview 推荐的 MIX AIC 1:2 后，V1 只有一个编译期布尔参数：

```cpp
ASCENDC_TPL_ARGS_DECL(
    MuonBmmScaleAdd,
    ASCENDC_TPL_BOOL_DECL(HAS_BETA, 0, 1));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_BOOL_SEL(HAS_BETA, 0),
        ASCENDC_TPL_TILING_STRUCT_SEL(MuonBmmScaleAddTilingData)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_BOOL_SEL(HAS_BETA, 1),
        ASCENDC_TPL_TILING_STRUCT_SEL(MuonBmmScaleAddTilingData)));
```

具体宏签名以当前 CANN 头文件为准，参考：

- `conv/conv3d_backprop_filter_v2/.../conv3d_backprop_filter_v2_tiling_key.h`；
- `experimental/matmul/weight_quant_batch_matmul_experiment/..._tiling_key.h`；
- `matmul/batch_mat_mul_v3/op_kernel/arch35/batch_mat_mul_v3_tiling_key.h`。

BF16 是 V1 唯一允许的 dtype，因此 overview 中的 `dtype key = bf16` 在 Op 配置和模板实例中固定，不增加运行时 key 分支；非 BF16 输入必须在选择 key 前失败。若 Phase 0 最终未确认 MIX AIC 1:2，本节的 kernel type 不能直接落地，应先回到 overview 确认替代 kernel 类型。

### 13.2 Key 选择

```cpp
uint64_t tilingKey = GET_TPL_TILING_KEY(needBetaMul_ ? 1 : 0);
// TilingBaseClass 在 PostTiling 成功后统一执行 context_->SetTilingKey(GetTilingKey())。
```

规则：

| aclnn beta | 内部 beta attr | key |
| --- | ---: | --- |
| nullptr | 1.0 | NO_BETA |
| 非空且值为 1 | 1.0 | NO_BETA |
| 非空且值为 0/-1/其他值 | 原值 | HAS_BETA |

ASW 不进入 key，Block 在每个 task 坐标更新时执行运行时解码；VF hot loop 的 beta 分支必须由 `HAS_BETA` 模板消除。

## 14. TilingData 提交

`PostTiling()` 显式提交 raw data，行为参考 GemmV3：

```cpp
ge::graphStatus MuonBmmScaleAddTiling::PostTiling()
{
    auto *raw = context_->GetRawTilingData();
    OP_TILING_CHECK(raw == nullptr, ..., return ge::GRAPH_FAILED);

    constexpr size_t dataSize = sizeof(MuonBmmScaleAddTilingData);
    static_assert(dataSize % sizeof(uint64_t) == 0);
    OP_TILING_CHECK(raw->GetCapacity() < dataSize, ..., return ge::GRAPH_FAILED);

    raw->SetDataSize(dataSize);
    auto *data = static_cast<MuonBmmScaleAddTilingData *>(raw->GetData());
    OP_TILING_CHECK(data == nullptr, ..., return ge::GRAPH_FAILED);

    *data = tilingData_;

    context_->SetBlockDim(activeCoreNum_);

    size_t *workspace = context_->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workspace == nullptr, ..., return ge::GRAPH_FAILED);
    workspace[0] = WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}
```

如果仓库当前基础设施要求使用 `GetTilingData<MuonBmmScaleAddTilingData>()` 而不是 raw data，保持同样的字段填充、size、block dim、key 和 workspace 语义即可，不混用两种写入方式。

注意：此处 `workspace[0]=0` 仅表示 MuonBmmScaleAdd 节点自身不申请 Tiling/Kernel workspace。公开 aclnn 固定发起三次 Contiguous 调用，其实际节点、中间 tensor 和 executor 系统需求可能产生非零 workspace，第一段接口必须返回 `uniqueExecutor->GetWorkspaceSize()`。不得把节点自身的 0 误写成公开 API 固定返回 0，也不得未经验证直接复制其他算子的 `SYS_WORKSPACE`。

参考：

- `matmul/gemm_v3/op_host/op_tiling/gemm_v3_base_tiling.cpp::PostTiling`；
- `optim/apply_adam_w_v2/op_host/apply_adam_w_v2_tiling_arch35.cpp::SetTilingData`。

## 15. 注册入口

```cpp
static ge::graphStatus MuonBmmScaleAddTilingFunc(gert::TilingContext *context)
{
    OP_TILING_CHECK(context == nullptr, ..., return ge::GRAPH_FAILED);
    return MuonBmmScaleAddTiling(context).DoTiling();
}

IMPL_OP_OPTILING(MuonBmmScaleAdd)
    .Tiling(MuonBmmScaleAddTilingFunc)
    .TilingParse<MuonBmmScaleAddCompileInfo>(TilingPrepareForMuonBmmScaleAdd);
```

若 overview 后续修改内部 Op 名，`IMPL_OP_OPTILING`、OpDef、proto、kernel template name 和测试 faker 的 op type 必须同步改名。

V1 只有一套策略，因此直接构造派生类并调用基类 `DoTiling()`，不引入多 template registry 或 fallback tiling 类。

## 16. 参考实现映射

| MuonBmmScaleAdd 需求 | 参考路径 | 复用方式 |
| --- | --- | --- |
| 平台资源解析 | `matmul/batch_mat_mul_v3/op_host/op_tiling/batch_mat_mul_v3_tiling.cpp` | 复用模式 |
| float/bool attr | `optim/apply_adam_w_v2/op_host/apply_adam_w_v2_tiling_arch35.cpp` | 复用读取方式 |
| raw data 提交 | `matmul/gemm_v3/op_host/op_tiling/gemm_v3_base_tiling.cpp` | 复用 size/alignment/commit 模式 |
| alpha/beta tiling 字段 | `matmul/gemm_v3/op_kernel/gemm_v3_tiling_data.h` | 参考字段类型 |
| Batch ASW Host | `matmul/batch_mat_mul_v3/op_host/op_tiling/arch35/batch_matmul_v3_asw_tiling.cpp` | 适配 Batch/task/core 结构 |
| Batch ASW Kernel | `matmul/batch_mat_mul_v3/op_kernel/arch35/batch_mat_mul_v3_asw_block_advanced.h` | 适配窗口、蛇形坐标和 ND offset |
| Muon ASW 契约 | [08_asw_algorithm_implementation.md](./08_asw_algorithm_implementation.md) | 直接作为 V1 Host/Kernel 调度依据 |
| 量化 ASW 分析 | [07_asw_algorithm_reference.md](./07_asw_algorithm_reference.md) | 只参考尾轮风险和测试不变式 |
| MIX 1:2 key | `matmul/batch_mat_mul_v3/op_kernel/arch35/batch_mat_mul_v3_tiling_key.h` | 复用宏结构 |
| bool key | `conv/conv3d_backprop_filter_v2/..._tiling_key.h` | 复用声明/选择方式 |
| Tiling UT | `matmul/fused_mat_mul/tests/ut/op_host/test_fused_matmul_tiling.cpp` | 复用 faker 和结果校验模式 |

不复用 BatchMatMulV3 的通用 Matmul API、broadcast、transpose、Stream-K、full-load、split-K、向量 bias 或复杂 key。V1 只启用 ASW，不保留 SWAT 运行时分支。

## 17. Host Tiling UT

### 17.1 Context 和输入校验

覆盖：

- context/platform/compileInfo/raw data/workspace 为空；
- x1/x2/bias/y shape 或 desc 为空；
- rank 非 3；
- 任一维度为 0/负数；
- batch、K、bias、y shape 不匹配；
- dtype 非 BF16；
- format 非 ND；
- attr 列表为空或 alpha 属性缺失/类型错误；
- alpha/beta 属性缺失或类型错误；
- 尺寸乘积或窄字段溢出。

### 17.2 平台资源

逐项构造：

- AIC=0；
- AIV 数不足；
- L1/L0A/L0B/L0C 任一小于计算需求；
- BF16 MMAD 不支持；
- L0C→AIV 不支持；
- MIX AIC 1:2 不支持；
- AIV 本地空间不足。

每项必须返回 `GRAPH_FAILED`，日志指出实际值和要求值。

### 17.3 mTile

每个 case 显式提供 `Batch/M/N/coreNum`，并校验 target：

| Batch | M | N | coreNum | targetMBlockNum | 期望 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 256 | 1 | 1 | tile=2, blocks=1 |
| 1 | 257 | 256 | 2 | 2 | tile=130, blocks=2 |
| 1 | 300 | 256 | 2 | 2 | tile=150, blocks=2 |
| 16 | 300 | 512 | 32 | 2 | tile=150, blocks=2 |
| 1 | 511 | 256 | 2 | 2 | tile=256, blocks=2 |
| 1 | 513 | 256 | 3 | 3 | tile=172, blocks=3 |

另覆盖 coreNum 提高导致 target 大于容量最小 block 数的情况，验证算法按规则增加 M blocks，而不是错误锁死 150。

### 17.4 Task 与轮转

覆盖：

- `taskNum < coreNum`；
- `taskNum == coreNum`；
- `taskNum > coreNum`；
- taskNum 不能整除 activeCoreNum；
- 单 core 处理超过 15 个 task；
- Batch 和 M/N blocks 联合展开。

校验 `activeCoreNum/roundNum/blockDim`、尾轮 valid 过滤和 task 覆盖。

### 17.5 ASW

- `coreNum=1/8/16/20/24/32` 的窗口长度；
- `mBlockNum/nBlockNum` 为 1；
- `mBlockNum` 小于、等于、大于 `aswWindowLen`；
- 多 Batch；
- 正向/反向 N 蛇形窗口；
- `taskNum=52,coreNum=32` 的尾轮 12 个 invalid 位置；
- Batch/M/N 坐标双射。

### 17.6 Key、属性与提交

- beta=1.0f（包括 aclnn beta=nullptr）：key=NO_BETA；
- beta=0/-1/random：key=HAS_BETA；
- alpha 和 beta 的 `-0/NaN/Inf` bit/value 传递；
- `sizeof(MuonBmmScaleAddTilingData)%8==0`；
- raw data size 正确；
- block dim 正确；
- MuonBmmScaleAdd 节点的 `workspace[0]=0`，公开 aclnn workspace 由 executor 实际图决定。

## 18. 日志与错误处理

成功日志至少打印：

```text
B/M/N/K
coreNum/activeCoreNum/taskNum/roundNum
mTile/nTile/kL1Tile/kL0Tile
mBlockNum/nBlockNum
aswWindowLen/scheduleReserved
alpha/beta/tilingKey
tilingKey/workspace
```

错误日志必须包含 node name，并区分：

- 参数错误；
- shape/dtype/format 错误；
- attr 错误；
- 平台能力不足；
- 资源不足；
- 算术溢出；
- raw tiling data/workspace 提交失败。

日志打印 alpha/beta 时只用于调试；key 仅按 `beta == 1.0f` 是否可消除乘法选择。

## 19. 实现顺序

1. 完成 Phase 0 的目标产品、aclnn Contiguous/直接图连续性入口、AIV 本地空间、Fixpipe 和 MIX 1:2 验证；
2. 定义 `MuonBmmScaleAddCompileInfo` 和 TilingParse；
3. 定义并静态检查 `MuonBmmScaleAddTilingData`；
4. 完成 context、shape、dtype、format 和 attr 校验；
5. 实现 checked arithmetic；
6. 实现 mTile 和 task/core 算法并完成独立 UT；
7. 实现 ASW 窗口、尾轮 valid 过滤和坐标双射 UT；
8. 定义 HAS_BETA key；
9. 实现基类 `GetTilingKey/GetWorkspaceSize/PostTiling/DumpTilingInfo`；
10. 完成完整 TilingContext faker UT；
11. 与 Kernel Controller/Block 联调 raw data、key 和 block dim。

## 20. Tiling 完成标准

满足以下条件才认为 Tiling 实现完成：

- overview 待确认的目标产品和 kernel 类型已经闭合，aclnn Contiguous 路径及内部连续 ND 契约已经验证；
- 所有 V1 合法 shape 能生成唯一、稳定的 tiling；
- `M=300,targetMBlockNum=2` 得到 150+150；
- mTile、task、ASW 无重复、无遗漏、无越界；
- 两个 beta key 严格按 beta 是否等于 1.0f 选择；
- alpha 为直接传入的 float，beta 为 aclnn 转换后的内部 float；
- 平台资源不足和所有溢出明确失败；
- raw data 8 字节对齐，Host/Kernel 结构一致；
- block dim 等于有效 AIC 数；
- Tiling 自有 workspace 为 0，且 aclnn executor 的 Contiguous 中间张量和系统 workspace 行为已经验证；
- Host Tiling UT 全部通过；
- kernel 能读取所有字段并完成 task 坐标恢复。
