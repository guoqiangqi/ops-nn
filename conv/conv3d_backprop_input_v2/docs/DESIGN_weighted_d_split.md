# 方案D：Skip计算量预补偿 — 加权D切分 详细设计

## 1. 问题背景

### 1.1 现象

`conv3d_backprop_input_v2` FullLoad 模板在 `kernel_d > 1 && stride_d > 1` 场景下，D 方向按 `singleCoreDin` 均匀切分时，各核间实际 MMAD 计算量严重不均衡。原因是 stride > 1 导致大量 skip（`dTmp % stride_d != 0`），边界层的有效 MMAD 次数显著少于内层，而均匀切分让不同核分到不同比例的边界/内层 D 位置。

### 1.2 均匀切分下的核间差异

| D 属性 | 内层（interior） | 边界层（head/tail） |
|--------|------------------|---------------------|
| Skip 条件 | `dTmp % stride_d` 对所有 di 相同 | pad/outBackprop 改变 dkLow/dkHigh |
| effectiveDk | 全部相同 | 显著偏低甚至为 0 |

举例：`dedx_d=10, kernel_d=3, stride_d=2, dilation_d=1, pad_h=0, dout=5`

| di | effectiveDk |
|----|-------------|
| 0 | 2 |
| 1 | 1 |
| 2~7 | 2 (interior) |
| 8 | 2 |
| 9 | 1 |

`singleCoreDin=5` 均匀切分：核0 覆盖 di[0,5]（含边界层 di=1），核1 覆盖 di[5,10]（含边界层 di=9）。两者 effectiveDk 总量不同，导致核间耗时差异。

### 1.3 原有准入限制

原 FullLoad `IsCapable()` 中有 `kernel_d > 1` 硬排除条件，直接拒绝 `kernel_d > 1` 的 case 进入 FullLoad 模板。这使得部分本可受益于右矩阵全载的 case 降级到 InnerProduct 模板（`singleCoreDin=1`），性能更差。

## 2. 方案设计

### 2.1 核心思路

**Skip 计算量预补偿**：在 tiling 阶段预计算每层 D 的有效 MMAD 权重（effectiveDk），按累计有效计算量贪心分配 D 层到各核，使各核的总 effectiveDk 尽量相等，从而均衡实际 MMAD 计算时间。

### 2.2 启用条件

```
useWeightedDSplit = (kernel_d > 1) && (stride_d > 1) && (singleCoreDin > 1)
```

- `kernel_d > 1`：D 方向有 MMAD 循环，skip 才有意义
- `stride_d > 1`：stride=1 时所有 D 层 effectiveDk 相同，加权无意义
- `singleCoreDin > 1`：InnerProduct/KernelSplit 模板 `singleCoreDin=1`，核内无法通过加权补偿层内差异

### 2.3 TilingData 新增字段

| 字段 | 类型 | 位置 | 说明 |
|------|------|------|------|
| `useWeightedDSplit` | `uint8_t` | `TConv3DInputV2Tiling` (line 77) | 0=均匀切分, 1=加权切分 |
| `dBoundariesLen` | `uint32_t` | `TConv3DInputV2Tiling` (line 78) | dBoundaries 数组长度 = dDim + 1 |

### 2.4 dBoundaries 数组格式

```
dBoundaries[dDim+1]: core_k 负责 D 层 [dBoundaries[k], dBoundaries[k+1])
```

- `dBoundaries[0] = 0`
- `dBoundaries[dDim] = dedx_d`
- 中间值由加权贪心算法决定

dBoundaries 不嵌入 TilingData 结构体，而是紧接结构体之后单独序列化：

```
RawTilingData layout:
  [0, sizeof(Conv3DBackpropInputV2TilingData))  → 主结构体
  [sizeof(Conv3DBackpropInputV2TilingData), +dBoundariesLen*4) → dBoundaries 数组
```

## 3. Host 侧实现

### 3.1 CalcEffectiveDk — 有效 MMAD 权重计算

```cpp
uint32_t CalcEffectiveDk(int32_t di, int32_t kernelD, int32_t dilationD,
                         int32_t strideD, int32_t padHead, int32_t dout)
```

**功能**：计算 dedx_D 第 `di` 层的有效 dk 数量（即该层需要执行 MMAD 的 kernel_d 位置数）。

**算法**：

1. 计算 dk 范围 `[dkLow, dkHigh]`
   - `dkLow = ceilDiv(padHead - di*strideD, dilationD)` （若 `padHead > di*strideD`）
   - `dkHigh = min(kernelD-1, (strideD*dout - 1 + padHead - di*strideD) / dilationD)`
2. 若 `dkHigh < dkLow` → 返回 0（该层完全 skip）
3. **stride_d=1 路径**：`effectiveDk = dkHigh - dkLow + 1`（所有 dk 位置均有效）
4. **stride_d>1 路径**：使用等差序列计数
   - 计算 `g = gcd(dilationD, strideD)`
   - 计算 `period = strideD / g`（dk 的循环周期）
   - 找到满足 `dk*dilationD ≡ padHead (mod strideD)` 的最小 dk0
   - 计算 dkLow 之后第一个对齐周期的 dkFirst
   - `effectiveDk = (dkHigh - dkFirst) / period + 1`

**数学依据**：Skip 条件 `dTmp % stride_d != 0` 等价于 `dk * dilationD + di * stride_d - padHead ≡ 0 (mod stride_d)`。对 di 固定，dk 有效位置构成步长为 `strideD/gcd(dilationD, strideD)` 的等差序列。

### 3.2 SetWeightedDSplit — 加权贪心分配

```cpp
void SetWeightedDSplit(int32_t dedxD, int32_t dDim,
                       int32_t kernelD, int32_t dilationD,
                       int32_t strideD, int32_t padHead, int32_t dout,
                       std::vector<int32_t>& dBoundaries)
```

**功能**：根据 effectiveDk 权重贪心分配 D 层到各核。

**算法**：

1. **退化场景快速路径**（直接回退均匀切分）：
   - `strideD <= 1 || kernelD <= 1 || dDim <= 1 || dedxD <= dDim`
2. **计算权重**：遍历所有 di，调用 `CalcEffectiveDk` 得到 `effectiveDk[di]`，累加 `totalEffective`
3. **空核兜底**：若 `totalEffective == 0` → 回退均匀切分
4. **贪心分配**：
   - `targetPerCore = ceilDiv(totalEffective, dDim)`
   - 从 di=0 开始累加 effectiveDk，当 `accumulated >= targetPerCore` 时切分边界
   - 每次切分后重新计算剩余 effectiveDk 的 `targetPerCore`（动态调整，避免尾部核负载不足）
5. **空核检测兜底**：若贪心结果产生空核（`dBoundaries[i+1] == dBoundaries[i]`）→ 回退均匀切分

### 3.3 FullLoad SetSingleCoreInfo — 加权逻辑集成

```cpp
// conv3d_backprop_input_v2_fullLoad_tiling.cpp, SetSingleCoreInfo()
bool useWeightedD = (runInfo_.kernel_d > 1 && runInfo_.stride_d > 1 && coreParams.singleCoreDin > 1);
if (useWeightedD) {
    uint32_t dDim = CeilDiv(dedx_d, singleCoreDin);
    SetWeightedDSplit(dedx_d, dDim, kernel_d, dilation_d, stride_d, pad_h, dedy_d, dBoundaries_);
    tilingData_.conv3DDxTiling.useWeightedDSplit = 1;
    tilingData_.conv3DDxTiling.dBoundariesLen = dBoundaries_.size();
} else {
    tilingData_.conv3DDxTiling.useWeightedDSplit = 0;
    tilingData_.conv3DDxTiling.dBoundariesLen = 0;
}
```

### 3.4 FullLoad IsCapable — 准入放宽

原条件 `kernel_d > 1` 硬排除已删除：

```cpp
// 旧: if (runInfo_.kernel_d > 1 || mValue <= nValue || ...)
// 新: if (mValue <= nValue || ...)
```

`kernel_d > 1` 的 case 现在可进入 FullLoad，由加权 D 切分补偿 skip 不均衡。

### 3.5 PostTiling — dBoundaries 序列化

```cpp
// base_tiling_arch35.cpp, PostTiling()
if (tilingData_.conv3DDxTiling.useWeightedDSplit && dBoundaries_.size() > 0) {
    size_t dBoundariesBytes = dBoundaries_.size() * sizeof(int32_t);
    size_t offset = sizeof(Conv3DBackpropInputV2TilingData);
    // capacity overflow check
    memcpy_s(rawData + offset, capacity - offset, dBoundaries_.data(), dBoundariesBytes);
    context_->GetRawTilingData()->SetDataSize(offset + dBoundariesBytes);
}
```

不启用加权时 (`useWeightedDSplit=0`)，dBoundaries_ 为空 vector，此分支不执行，RawTilingData 尺寸不变。

### 3.6 其他模板的影响

| 模板 | singleCoreDin | useWeightedDSplit | 说明 |
|------|---------------|-------------------|------|
| InnerProduct | 1 (固定) | 0 (默认) | `tilingData_ = {}` 零初始化，无需显式设置 |
| KernelSplit | 1 (固定) | 0 (默认) | 同上 |
| SmallShape | 1 (固定) | 0 (默认) | 同上 |
| KernelSplitFullLoad | 1 (固定) | 0 (默认) | 同上 |
| **FullLoad** | 动态 | **0 或 1** | SetSingleCoreInfo 中判断并设置 |

所有非 FullLoad 模板因 `singleCoreDin=1` 永远不会启用加权，`tilingData_ = {}` 零初始化确保 `useWeightedDSplit=0` 和 `dBoundariesLen=0`。

## 4. Kernel 侧实现

### 4.1 新增成员变量

```cpp
// conv3d_backprop_input_v2.h
uint32_t dStart_ = 0;           // 当前核的 D 起始层索引
uint32_t dEnd_ = 0;             // 当前核的 D 结束层索引（不含）
const Conv3DBackpropInputV2TilingData* tilingData_;  // 完整 tilingData 指针
```

`tilingData_` 在 `InitTilingData()` 中存储，用于 kernel 侧读取 dBoundaries 偏移数据。

### 4.2 CalSingleCoreShape — 加权/兼容双路径

```cpp
uint32_t dTail;
if (tiling_->useWeightedDSplit) {
    // 加权路径：从 dBoundaries 偏移读取本核的 D 范围
    const int32_t* dBoundaries = reinterpret_cast<const int32_t*>(
        reinterpret_cast<const uint8_t*>(tilingData_) +
        sizeof(Conv3DBackpropInputV2TilingData));
    dStart_ = dBoundaries[dCoreIdx_];
    dEnd_ = (dCoreIdx_ + 1 < tiling_->dBoundariesLen)
            ? dBoundaries[dCoreIdx_ + 1] : tiling_->di;
    singleShapeDin_ = dEnd_ - dStart_;
    dTail = singleShapeDin_;
} else {
    // 原路径：均匀切分
    dTail = tiling_->di - dCoreIdx_ * tiling_->singleCoreDin;
    singleShapeDin_ = Min(dTail, tiling_->singleCoreDin);
    dStart_ = dCoreIdx_ * tiling_->singleCoreDin;
    dEnd_ = Min(dStart_ + singleShapeDin_, tiling_->di);
}
```

加权路径的关键变化：
- `dStart_` / `dEnd_` 由 dBoundaries 数组决定，而非 `dCoreIdx_ * singleCoreDin`
- `singleShapeDin_` 直接赋值 `dEnd_ - dStart_`，而非 `Min(dTail, singleCoreDin)`
- `dTail` = 实际 Din（而非"剩余总量"）

### 4.3 curDinStartIdx 统一入口

```cpp
uint32_t curDinStartIdx = tiling_->useWeightedDSplit ? dStart_ : (dCoreIdx_ * tiling_->singleCoreDin);
```

D 循环 (`conv3d_bp_func.h`) 已使用 `curDinStartIdx_`（由 `SetStartIdx` 传入），无需额外修改。

### 4.4 conv3d_bp_func.h — 无需修改

D 循环逻辑在 `conv3d_bp_func.h` 中已统一使用 `curDinStartIdx_` 和 `singleShapeDin_` 控制迭代范围和起点。CalSingleCoreShape 正确赋值后，下游自动适配。

### 4.5 InitFirstIterState 前向声明修复

`conv3d_bp_func.h` 中 `InitFirstIterState` 定义在 line 943，但 `CalcSplitK_`（line 761）在其之前调用了 `InitFirstIterState<Intf>(self)`（line 776）。C++ 两阶段查找规则下，模板定义点 Phase 1 找不到尚未声明的函数名，ADL Phase 2 也找不到（自由函数模板，无 Intf 关联命名空间）。

**修复**：在 `CalcSplitK_` 定义之前添加前向声明：

```cpp
template <class Intf>
static __aicore__ inline void InitFirstIterState(Intf *self);
```

## 5. 数据流总览

```
Host 侧 (Tiling):
  ┌─────────────────────────────────────┐
  │ IsCapable()                          │
  │   删除 kernel_d>1 硬排除             │
  ├─────────────────────────────────────┤
  │ SetSingleCoreInfo()                  │
  │   判断 useWeightedD 条件             │
  │   → SetWeightedDSplit()              │
  │     → CalcEffectiveDk() × dedx_d    │
  │     → 贪心分配 → dBoundaries_        │
  │   → 设置 useWeightedDSplit / len     │
  ├─────────────────────────────────────┤
  │ PostTiling()                         │
  │   memcpy 主结构体                    │
  │   if useWeightedDSplit:              │
  │     append dBoundaries_ 到 RawData   │
  └─────────────────────────────────────┘
           │
           │  RawTilingData = [TilingData struct] + [dBoundaries array]
           ▼
Kernel 侧 (NPU):
  ┌─────────────────────────────────────┐
  │ InitTilingData()                     │
  │   存储 tilingData_ 指针              │
  ├─────────────────────────────────────┤
  │ CalSingleCoreShape()                 │
  │   if useWeightedDSplit:              │
  │     读 dBoundaries 偏移              │
  │     dStart_ = dBoundaries[dCoreIdx]  │
  │     dEnd_   = dBoundaries[dCoreIdx+1]│
  │     singleShapeDin_ = dEnd_ - dStart_│
  │   else:                              │
  │     原均匀切分路径                    │
  │   curDinStartIdx = dStart_ / 原路径  │
  ├─────────────────────────────────────┤
  │ D 循环 (conv3d_bp_func.h)            │
  │   dinIdx: curDinStartIdx → +Din      │
  │   无需修改，自动适配                  │
  └─────────────────────────────────────┘
```

## 6. 修改文件清单

| 文件 | 修改内容 |
|------|---------|
| `conv3d_backprop_input_v2_tiling_data.h` | 新增 `useWeightedDSplit`(uint8_t) / `dBoundariesLen`(uint32_t) 字段 |
| `conv_backprop_input_context_utils.h` | 新增 `CalcEffectiveDk` / `SetWeightedDSplit` 声明 |
| `conv_backprop_input_context_utils.cpp` | 新增 `CalcEffectiveDk` (闭式公式) / `SetWeightedDSplit` (贪心加权分配+兜底) 实现 |
| `conv3d_backprop_input_v2_base_tiling_arch35.h` | 新增 `#include <vector>` / `std::vector<int32_t> dBoundaries_` 成员 |
| `conv3d_backprop_input_v2_base_tiling_arch35.cpp` | PostTiling: dBoundaries 序列化追加 (memcpy_s + SetDataSize) |
| `conv3d_backprop_input_v2_fullLoad_tiling.cpp` | IsCapable 删除 `kernel_d>1` 排除; SetSingleCoreInfo 加权 D 切分逻辑; include context_utils |
| `conv3d_backprop_input_v2.h` (kernel) | 新增 `dStart_`/`dEnd_`/`tilingData_`; InitTilingData 存储 tilingData_; CalSingleCoreShape 加权/兼容双路径; curDinStartIdx 统一入口 |
| `conv3d_bp_func.h` | InitFirstIterState 前向声明 (修复两阶段查找) |

## 7. 兜底机制

| 场景 | 兜底行为 |
|------|---------|
| `totalEffective == 0` (所有层 effectiveDk=0) | 回退均匀 CeilDiv 切分 |
| 贪心分配产生空核 (`dBoundaries[i+1]==dBoundaries[i]`) | 回退均匀 CeilDiv 切分 |
| `stride_d<=1 || kernel_d<=1 || dDim<=1 || dedxD<=dDim` | 快速路径，直接均匀切分 |
| 非 FullLoad 模板 (`singleCoreDin=1`) | `useWeightedDSplit=0`，原路径不受影响 |
| `useWeightedDSplit=0` 时 PostTiling | 不追加 dBoundaries，RawTilingData 尺寸不变 |

## 8. 潜在风险与后续关注

| 风险项 | 说明 | 建议 |
|--------|------|------|
| RawTilingData 容量溢出 | dBoundaries 最多 `dDim+1 ≤ coreNum+1` 个 int32_t，约 4KB | 已有 OP_TILING_CHECK 容量校验 |
| struct 对齐变化 | 新增 uint8_t + 3 bytes padding + uint32_t = 8 bytes | sizeof 增加 8，仍满足 8-byte 对齐检查 |
| ReCalSingleCoreShapeForOutputPad | 加权路径 `dTail=singleShapeDin_`（实际 Din），原路径 `dTail=剩余总量` | 加权路径 `singleShapeDin_` 不再受 `Min(dTail, singleCoreDin)` 限制，后续需验证 output padding 场景 |
| knowledge_tiling 兜底 | InnerProduct 从 repo 获取 tiling 时无 `useWeightedDSplit` 字段 | repo tiling 默认 0（旧数据不含新字段），零初始化兼容 |
