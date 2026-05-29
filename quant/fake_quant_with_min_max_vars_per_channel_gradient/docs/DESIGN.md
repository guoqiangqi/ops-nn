# FakeQuantWithMinMaxVarsPerChannelGradient 方案设计（tiling + kernel）

> 范围：仅覆盖 op_host 的 tiling 与 op_kernel 的 regbase（MicroAPI）实现，目标：编译通过 + 算法等价于 TF 参考。
> 目标芯片：Ascend 950（arch35 / DAV_3510）；toolkit：`/home/developer/Ascend/cann-9.0.0-beta.2`。
> dtype：仅 float（FP32）。

---

## 1. 算子算法

### 1.1 IR 摘要

| 类型 | 名称 | shape | dtype | 说明 |
|------|------|-------|-------|------|
| INPUT | gradients | 1D~8D，与 x 同 shape | float | 反向梯度 |
| INPUT | x | 1D~8D，ND | float | 前向 quantize 时的输入 |
| INPUT | min | 1D，长度 = `D = x.dim[-1]` | float | per-channel 最小值 |
| INPUT | max | 1D，长度 = `D = x.dim[-1]` | float | per-channel 最大值 |
| OUTPUT | backprops_wrt_x | 与 x 同 shape | float | x 的梯度 |
| OUTPUT | backprops_wrt_min | 1D，长度 = D | float | min 的梯度 |
| OUTPUT | backprops_wrt_max | 1D，长度 = D | float | max 的梯度 |
| ATTR | num_bits | int | 默认 8 | 量化比特位 |
| ATTR | narrow_range | bool | 默认 false | 是否 narrow_range（quant_min=1） |

### 1.2 计算逻辑（严格对齐 TF）

记 `D = x.shape[-1]`，把 x reshape 为 `[N, D]`，`N = numel(x) / D`。channel 维即最后一维。

Host 阶段对每个 channel c ∈ [0, D) 计算 nudged_min[c]、nudged_max[c]（也可以 kernel 内一次性算好后驻留 UB；本设计选 **kernel 内算**，避免 tiling 把浮点计算写入 TilingData）：

```
quant_min = narrow_range ? 1 : 0
quant_max = (1 << num_bits) - 1
scale[c]  = (max[c] - min[c]) / (quant_max - quant_min)
zpf[c]    = quant_min - min[c] / scale[c]
nudged_zp[c] = clamp(round(zpf[c]), quant_min, quant_max)   // 三段判定
nudged_min[c] = (quant_min - nudged_zp[c]) * scale[c]
nudged_max[c] = (quant_max - nudged_zp[c]) * scale[c]
```

对 `[N, D]` 中每个元素 `(n, c)`：

```
g  = gradients[n, c]
xv = x[n, c]
lo = nudged_min[c]
hi = nudged_max[c]
if   xv < lo: backprops_wrt_x[n, c] = 0;  backprops_wrt_min[c] += g
elif xv > hi: backprops_wrt_x[n, c] = 0;  backprops_wrt_max[c] += g
else        : backprops_wrt_x[n, c] = g
```

注：`backprops_wrt_min/max` 在 `(N, D)` 上沿 `N` 维做累加，结果是长度 D 的向量 → 多核场景必须做跨核归约。

---

## 2. Tiling 设计

### 2.1 数据布局

- 把 x 视作 `[N, D]`：`D = x.dim[-1]`，`N = numel(x) / D`（前置维度全部折叠）。
- gradients 与 x 完全同 shape，做相同折叠。
- min/max/backprops_wrt_min/max 天然就是长度 D 的 1D 向量。
- 优势：channel 在最内一维 → 一行 D 个元素天然对应 D 个 nudged_min/max，无需 gather/broadcast。

### 2.2 多核切分

- 目标芯片 Ascend950 → 走 AIV（vector cube），核数 `coreNumPlatform = ascendcPlatform.GetCoreNumAiv()`，**禁止写死核数**。
- 沿 `N` 维度切分到各 AIV 核：
  - `usedCoreNum = min(N, coreNumPlatform)`
  - `rowsPerCore = N / usedCoreNum`，`tailRows = N % usedCoreNum`
  - 前 `tailRows` 核多分 1 行（normal/tail 两段式），与参考工程 `fake_quant_affine_cachemask` 一致。

### 2.3 UB 内分块（D 维 tile）

- 单核每次处理一行（D 个元素）；若 D 较大无法一次塞进 UB，则在行内按 `tileLen` 二次切分（D 方向 chunk）。
- `tileLen` 取值规则（FP32）：
  - 一次循环内 UB 同时驻留：`gradients_chunk[tileLen] + x_chunk[tileLen] + bpx_chunk[tileLen]` 共 `3 * tileLen * 4 B`，加 DoubleBuffer 系数 2 ≈ `24 * tileLen B`；
  - 全程驻留 UB 的还有 `nudged_min[D] + nudged_max[D] + bp_min_acc[D] + bp_max_acc[D]` 共 `16 * D B`；
  - 留 `RESERVED = 8 KB` 给临时寄存器对齐与 select 临时空间；
  - 给定 UB 总量 `ubSizePlatForm`：`tileLen = floor((ubSizePlatForm - 16*D - RESERVED) / 24)`，再向下取整到 `VL = 64`（FP32 一个 vector reg 容量）。
- 若 `D ≤ tileLen` → 一行一次 chunk 搞定；否则按 D 维分 `ceil(D / tileLen)` 个 chunk。

### 2.4 TilingKey

仅 FP32 一种 dtype，用一个 key：

| TilingKey | 含义 |
|-----------|------|
| 1001      | float32（per-channel last-dim） |

### 2.5 TilingData 字段

```cpp
BEGIN_TILING_DATA_DEF(FakeQuantWithMinMaxVarsPerChannelGradientTilingData)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);        // 实际使用的 AIV 核数
TILING_DATA_FIELD_DEF(uint32_t, rowsPerCore);        // 普通核处理的行数
TILING_DATA_FIELD_DEF(uint32_t, tailRows);           // 前 tailRows 个核多 1 行
TILING_DATA_FIELD_DEF(uint32_t, totalRows);          // N
TILING_DATA_FIELD_DEF(uint32_t, channelNum);         // D = x.dim[-1]
TILING_DATA_FIELD_DEF(uint32_t, tileLen);            // 行内 D 维 chunk 长度（VL 对齐）
TILING_DATA_FIELD_DEF(int32_t,  quantMin);           // narrow_range ? 1 : 0
TILING_DATA_FIELD_DEF(int32_t,  quantMax);           // (1<<num_bits) - 1
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(FakeQuantWithMinMaxVarsPerChannelGradient,
                           FakeQuantWithMinMaxVarsPerChannelGradientTilingData)
```

> 说明：`scale / nudged_*` 不放进 TilingData（per-channel 共 D 个，不适合 host 计算后传），由 kernel 在 Init 阶段一次性算好驻留 UB。

### 2.6 Workspace

`backprops_wrt_min/max` 是跨核归约结果，方案：

- 不开自建 workspace，直接对**输出 GM** 做 `SetAtomicAdd<float>()` + `DataCopyPad`。
- 跨核 race 处理：
  1. 在 kernel `Process()` 起始处由 `blockIdx == 0` 的核调用 `InitGlobalMemory(bpMinGm, D, 0.0f)` 与 `InitGlobalMemory(bpMaxGm, D, 0.0f)` 把两条输出向量清零；
  2. `SyncAll()` 屏障；
  3. 每核完成本地累加后，`SetAtomicAdd<float>()` → `DataCopyPad` 把 `bp_min_acc[D] / bp_max_acc[D]` 原子加回输出；
  4. `SetAtomicNone()` 复位。
- `tilingContext->GetWorkspaceSizes(1)[0] = 16 MB`（沿用框架 sysWorkspaceSize；本算子不额外申请用户 workspace）。

### 2.7 Tiling 主流程（伪代码）

```
Init():
  read shape -> totalRows = numel/D, channelNum = D
  read attrs num_bits, narrow_range -> quantMin, quantMax
  usedCoreNum = min(totalRows, coreNumAiv)
  rowsPerCore = totalRows / usedCoreNum
  tailRows    = totalRows % usedCoreNum
  tileLen     = floor((ubSize - 16*D - 8KB) / 24) 向下取整到 64
  SetTilingKey(1001)
  workspace[0] = 16MB
RunKernelTiling():
  setBlockDim(usedCoreNum)
  fill tilingData; SaveToBuffer
```

边界保护：`totalRows == 0 || channelNum == 0` 直接返回 GRAPH_FAILED；`tileLen == 0`（D 太大撑不下）暂判 GRAPH_FAILED 并打 OP_LOGE，初版不做切核（用户给的是编译通过为目标）。

---

## 3. Kernel 设计（regbase / MicroAPI）

文件布局：

```
op_kernel/
  fake_quant_with_min_max_vars_per_channel_gradient.cpp     # 入口
  arch35/
    fake_quant_with_min_max_vars_per_channel_gradient_regbase.h
```

入口分发（沿用 gelu_quant 风格）：

```cpp
extern "C" __global__ __aicore__ void
fake_quant_with_min_max_vars_per_channel_gradient(
    GM_ADDR gradients, GM_ADDR x, GM_ADDR min, GM_ADDR max,
    GM_ADDR bp_x, GM_ADDR bp_min, GM_ADDR bp_max,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
#if (__CCE_AICORE__ == 220) || defined(__DAV_C220_VEC__)
    // 仅 arch35 实现
#endif
#if defined(__DAV_M310__) || (__NPU_ARCH__ == 3510)
    if (TILING_KEY_IS_OR_DEFAULT(1001)) {
        FakeQuantWMMVPCG::Kernel<float> op;
        op.Init(gradients, x, min, max, bp_x, bp_min, bp_max, workspace, tilingData);
        op.Process();
    }
#endif
}
```

> 注：上面 `TILING_KEY_IS_OR_DEFAULT` 仅作伪代码占位；实际按 ops-nn_qy 通用入口宏写。本算子单 key，用模板分发即可，不依赖 `TILING_KEY_IS` 宏。

### 3.1 类结构

```cpp
namespace FakeQuantWMMVPCG {
template <typename T>  // T = float (v1)
class Kernel {
public:
    __aicore__ inline void Init(...);
    __aicore__ inline void Process();

private:
    __aicore__ inline void PrepareNudged();          // 计算 nudged_min/max[D] 入 UB
    __aicore__ inline void ProcessOneRow(uint32_t rowIdx);
    __aicore__ inline void ComputeChunkRegbase(
        __ubuf__ T* gPtr, __ubuf__ T* xPtr,
        __ubuf__ T* loPtr, __ubuf__ T* hiPtr,
        __ubuf__ T* bpxPtr,
        __ubuf__ T* bpMinAccPtr, __ubuf__ T* bpMaxAccPtr,
        uint32_t calCount);
    __aicore__ inline void EpilogueAtomicAdd();      // 局部累加 -> 输出 GM 原子加

    TPipe  pipe_;
    GlobalTensor<T> gradGm_, xGm_, minGm_, maxGm_;
    GlobalTensor<T> bpxGm_, bpMinGm_, bpMaxGm_;
    LocalTensor<T> nudgedMinUb_, nudgedMaxUb_;       // 长度 D，全程驻留
    LocalTensor<T> bpMinAccUb_, bpMaxAccUb_;         // 长度 D，本核累加器
    LocalTensor<T> gUb_, xUb_, bpxUb_;               // 长度 tileLen（双缓冲）

    uint32_t blockIdx_, usedCoreNum_;
    uint32_t rowsThisCore_, rowOffset_;
    uint32_t channelNum_, tileLen_;
    int32_t  quantMin_, quantMax_;
};
}
```

### 3.2 Init

1. 解析 TilingData → 成员变量。
2. `blockIdx_ = GetBlockIdx()`；早退 `if (blockIdx_ >= usedCoreNum_) return;`。
3. 计算本核 rowOffset_ 与 rowsThisCore_（前 `tailRows` 个核多 1 行）。
4. `xGm_/gradGm_/bpxGm_` 设 GM 偏移 `rowOffset_ * channelNum_`；min/max/bpMin/bpMax 不偏移。
5. `pipe_.InitBuffer` 申请：
   - `nudgedMinUb_ / nudgedMaxUb_`：`D * 4B` 各一份（TBuf，常驻）；
   - `bpMinAccUb_ / bpMaxAccUb_`：`D * 4B` 各一份（TBuf，常驻，初始 0）；
   - `gUb_ / xUb_ / bpxUb_`：`tileLen_ * 4B`，可走 TQue 双缓冲。

### 3.3 PrepareNudged（避免 SetValue/GetValue）

min/max 是长度 D 的小向量，**用 `DataCopyPad` 整体读到 UB**，整段做 vector 运算得到 `nudged_min / nudged_max`：

```cpp
// 1. 从 GM 拉 min/max 到临时 UB（也可以复用 nudgedMin/MaxUb 自身）
DataCopyExtParams cp{1, channelNum_ * sizeof(float), 0, 0, 0};
DataCopyPadExtParams<float> pad{false, 0, 0, 0.f};
DataCopyPad(nudgedMinUb_, minGm_, cp, pad);    // 暂存 min
DataCopyPad(nudgedMaxUb_, maxGm_, cp, pad);    // 暂存 max

// 2. 用 MicroAPI 算 scale = (max - min) / (qmax - qmin)
const float qRange = float(quantMax_ - quantMin_);
const float invQRange = 1.0f / qRange;
__VEC_SCOPE__ {
  // for chunkD in ceil(D / VL):
  //   load min/max regs;
  //   scale = (max - min) * invQRange;
  //   zpf   = quantMin - min / scale;
  //   nzp   = clamp(round(zpf), quantMin, quantMax);   // 用 Cmple/Select 代替 if
  //   nMin  = (quantMin - nzp) * scale;  store -> nudgedMinUb_
  //   nMax  = (quantMax - nzp) * scale;  store -> nudgedMaxUb_
}
```

clamp 三段判定全走 vector 比较 + Select：

```
nzp_round = Round(zpf)
mask_lo   = Cmplt(zpf, vec(quantMin))    -> nzp = vec(quantMin)
mask_hi   = Cmpgt(zpf, vec(quantMax))    -> nzp = vec(quantMax)
else                                       nzp = nzp_round
```

用两次 Select 完成。**全程不使用 SetValue/GetValue**。

bpMinAccUb_ / bpMaxAccUb_ 用 `Duplicate(0.0f, channelNum_)` 清零（也可以走 MicroAPI Duplicate）。

### 3.4 主循环

```
for r in [0, rowsThisCore_):
  for chunk in ceil(D / tileLen_):
    chunkLen = min(tileLen_, D - chunk*tileLen_)
    CopyIn  : DataCopyPad gradGm_[r,offset..]  -> gUb_
              DataCopyPad xGm_[r,offset..]     -> xUb_
    Compute : ComputeChunkRegbase(...)
    CopyOut : DataCopyPad bpxUb_ -> bpxGm_[r,offset..]
EpilogueAtomicAdd()
```

### 3.5 ComputeChunkRegbase（核心 vector 段）

`__VEC_SCOPE__` 内逐 VL=64 处理：

```cpp
constexpr uint32_t VL = 64;  // FP32: 256B/4B
uint16_t loops = (calCount + VL - 1) / VL;
__VEC_SCOPE__ {
  for (uint16_t i = 0; i < loops; i++) {
    MaskReg p = MicroAPI::UpdateMask<float>(calCount);   // 自动处理尾块

    RegTensor<float> vG, vX, vLo, vHi;
    RegTensor<float> vBpMinAcc, vBpMaxAcc;
    RegTensor<float> vBpx;
    MaskReg pLt, pGt, pMid;

    MicroAPI::DataCopy(vG,  gPtr  + i*VL);
    MicroAPI::DataCopy(vX,  xPtr  + i*VL);
    MicroAPI::DataCopy(vLo, loPtr + i*VL);   // nudgedMin 切片
    MicroAPI::DataCopy(vHi, hiPtr + i*VL);   // nudgedMax 切片
    MicroAPI::DataCopy(vBpMinAcc, bpMinAccPtr + i*VL);
    MicroAPI::DataCopy(vBpMaxAcc, bpMaxAccPtr + i*VL);

    // 三段 mask
    pLt = MicroAPI::Cmplt(vX, vLo, p);   // x < lo
    pGt = MicroAPI::Cmpgt(vX, vHi, p);   // x > hi
    // pMid = p AND NOT pLt AND NOT pGt   （用 mask 运算 / Select 暗含）

    // bpx = where(pLt | pGt, 0, g)
    RegTensor<float> vZero;
    MicroAPI::Duplicate(vZero, 0.f, p);
    MicroAPI::Select(vBpx, vZero, vG, pLt, p);    // x<lo -> 0
    MicroAPI::Select(vBpx, vZero, vBpx, pGt, p);  // x>hi -> 0
    MicroAPI::DataCopy(bpxPtr + i*VL, vBpx, p);

    // bp_min_acc += where(pLt, g, 0)
    RegTensor<float> vAddMin, vAddMax;
    MicroAPI::Select(vAddMin, vG, vZero, pLt, p);
    MicroAPI::Add(vBpMinAcc, vBpMinAcc, vAddMin, p);
    MicroAPI::DataCopy(bpMinAccPtr + i*VL, vBpMinAcc, p);

    // bp_max_acc += where(pGt, g, 0)
    MicroAPI::Select(vAddMax, vG, vZero, pGt, p);
    MicroAPI::Add(vBpMaxAcc, vBpMaxAcc, vAddMax, p);
    MicroAPI::DataCopy(bpMaxAccPtr + i*VL, vBpMaxAcc, p);
  }
}
```

> MicroAPI 名称按 arch35 实际 SDK 暴露的为准（`Cmplt/Cmpgt/Select/Duplicate/Add/DataCopy/UpdateMask/MaskReg/RegTensor`），如有命名差异在实现阶段以 `gelu_quant_base_regbase.h` 同步。

要点：
- 整个内层无 SetValue/GetValue，完全 vector 寄存器化；
- nudgedMin/Max 与 bp_min/max_acc 都按 D 排布在 UB 上，索引与 chunk 偏移完全一致，免 broadcast；
- VL=64 + UpdateMask 自动处理 D 不整 64 的尾。

### 3.6 EpilogueAtomicAdd（跨核归约）

```cpp
PipeBarrier<PIPE_ALL>();
SetAtomicAdd<float>();
DataCopyExtParams cp{1, channelNum_ * sizeof(float), 0, 0, 0};
DataCopyPad(bpMinGm_, bpMinAccUb_, cp);   // local D 元素 -> 输出 GM 原子加
DataCopyPad(bpMaxGm_, bpMaxAccUb_, cp);
SetAtomicNone();
```

整体 Process() 顺序：

```
PrepareNudged();
if (blockIdx_ == 0) {
    InitGlobalMemory(bpMinGm_, channelNum_, 0.f);
    InitGlobalMemory(bpMaxGm_, channelNum_, 0.f);
}
SyncAll();
for r in rowsThisCore_: chunk loop -> compute
EpilogueAtomicAdd();
```

### 3.7 边界处理

| 边界 | 处理 |
|------|------|
| D 不整 32B（FP32 → 不整 8） | `DataCopyPad` 搬运 + `UpdateMask` 自动尾块掩码；写回 bpx 也用 `DataCopyPad` |
| N 不能整除 usedCoreNum | tiling 用 normal/tail 两段式分行 |
| N == 0 / D == 0 | tiling 阶段返回 GRAPH_FAILED |
| 一行 D > tileLen_ | 行内 chunk 二次循环 |
| min[c] == max[c]（scale=0） | 复刻 TF 行为：`scale=0` 时 `1/scale=±inf`，clamp 后 `nudged_zp` 落到 quantMin/quantMax，`nudged_min=nudged_max=0`；TF 实测会把所有元素 → mid 分支或边界，不在本设计里特殊处理（与 TF 一致即视为正确） |

### 3.8 不使用 SetValue/GetValue 的具体做法清单

| 场景 | 替代方案 |
|------|----------|
| 读取 min[c] / max[c] 标量 | `DataCopyPad(min/maxGm)` 整段拉到 UB 后做 vector 运算 |
| 标量 quantMin/quantMax 参与计算 | 通过 `Duplicate` 生成常量 vector，或用 MicroAPI `Adds/Muls` 接收 scalar 立即数 |
| 累加器初始化 | `Duplicate(0.f, D)` |
| 三段 if-elif-else 分支 | `Cmplt + Cmpgt + Select` 全 vector |

---

## 4. spec.yaml 一致性映射

> 本任务用户明确不要求 spec.yaml；本节占位说明字段对应关系，便于后续补 spec：

| 概念 | 对应位置 |
|------|----------|
| dtype 矩阵 | 仅 fp32（TilingKey 1001） |
| shape 约束 | 节 1.1 |
| invariant | 节 1.2 公式 + 节 3.5 vector 流程 |
| boundary case | 节 3.7 |
| tolerance | 与 TF bit-exact 不强求；FP32 默认 1e-6（运算等价，仅顺序不同时按 fp32 ULP 检查） |

---

## 5. API 验证记录

| API | 文档 / 出处 | 平台 | 状态 |
|-----|-------------|------|------|
| `MicroAPI::DataCopy / UpdateMask / Add / Mul / Adds / Muls / Cmplt / Cmpgt / Select / Duplicate` | `gelu_quant_base_regbase.h` 实证可用（arch35 / DAV_3510 / FP32） | Ascend950 | ✅ 已在参考工程中验证 FP32 路径 |
| `DataCopyPad / DataCopyExtParams / DataCopyPadExtParams` | `gelu_static_quant_regbase.h` 中 FP32 路径 | Ascend910B/950 | ✅ |
| `SetAtomicAdd<float>() / SetAtomicNone()` | CANN 通用 vector API | Ascend950 支持 fp32 atomic | ✅ |
| `InitGlobalMemory<T>(GlobalTensor<T>&, count, value)` | CANN 通用 | 全平台 | ✅ |
| `SyncAll()` | CANN 通用 | 全平台 | ✅ |

> 实现阶段如发现 `MicroAPI::Cmplt/Cmpgt/Select` 命名与 SDK 不一致，按 SDK 头文件 `kernel_operator.h` 与 `tikicpulib` 对齐，不改本文档算法逻辑。

---

## 6. 风险与注意事项

1. **fp32 atomic add 的非确定性**：多核原子加导致 `bp_min/bp_max` 浮点累加顺序不确定，与 TF CPU 实现存在 ULP 级误差。本算子允许，验收按相对误差 1e-5 容忍。
2. **InitGlobalMemory + SyncAll 的开销**：`bp_min/max` 长度仅 D，开销可忽略。
3. **D 极大（> tileLen 数倍）**：本设计支持行内多 chunk；但若 `D > UB - 16*D - 8KB` 自相矛盾（D 自身就撑不下 nudged + acc 共 16*D B），tiling 会判 fail。Ascend950 UB 192KB，能容纳的 D 上限约 `192KB / 16B = 12K`，覆盖典型 per-channel 场景。
