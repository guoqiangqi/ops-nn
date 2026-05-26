# fake_quant_affine_cachemask 精度修复记录（arch35 / ascend950）

> 修复区间：100 条全量回归 PASS 77 → 100。
> 调试链：77/100 → 91/100 → 95/100 → **100/100**。
> 修复期间在当前 branch（不新建分支）。golden（`/workspace/ttk/ops-test-kit/quant_golden.py`）已在 fp64 精度下用 numpy 手写公式校验，`max_diff = 0.0`，**标杆正确**，所有问题均在 kernel/tiling 实现侧。

涉及文件：
- `ops-nn/quant/fake_quant_affine_cachemask/op_host/arch35/fake_quant_affine_cachemask_tiling_arch35.cpp`
- `ops-nn/quant/fake_quant_affine_cachemask/op_kernel/arch35/fake_quant_affine_cachemask_ph.h`

---

## 修复点 1 ｜ VEC_ERROR：UB 行间字节非 32B 对齐

### 现象
PH 路径 10 条用例在 NPU 上抛 `VEC_ERROR encountered`：
```
fq_ph_fp16_int32_8d_axis4, fq_ph_fp32_fp32_axis2_dim2_65,
fq_ph_fp32_int32_axis2_dim2_63, fq_ph_fp32_fp32_axis2_dim2_15,
fq_ph_fp16_fp16_axis2_dim2_7, fq_ph_fp32_int32_axis2_dim2_17,
fq_ph_fp32_int32_axis1_dim256, fq_ph_fp16_fp16_axis2_dim2_33,
fq_ph_fp16_int32_axis2_dim2_31, fq_ph_fp16_int32_axis2_dim2_15
```

### 根因
PH kernel `ComputeMulti` 的 VF 内对每行 `j` 用：
```cpp
int64_t rowOffElems = j * segLen;
Reg::DataCopy<T, DIST_UNPACK_B16>(vregX, xPtr + rowOffElems + i * VL_FP32);
Reg::DataCopy<T, DIST_PACK_B32 >(yPtr + rowOffElems + i * VL_FP32, vregY, mask);
```
`Reg::DataCopy` 微 API 要求源/目地址 **32B 对齐**。当 UB 行间距 `segLen * sizeof(T)` 不是 32B 倍数时（例如 `segLen=7/15/17/31/33/63/65` fp16/fp32 组合、`segLen=4` fp32、`segLen=8` fp16），`j ≥ 1` 的行起始地址落到未对齐 lane，触发 VEC_ERROR。

### 修复
**文件**：`op_host/arch35/fake_quant_affine_cachemask_tiling_arch35.cpp`（`CalcPHTiling` 末尾）

```cpp
// VEC_ERROR 规避：PH kernel ComputeMulti 内 VF 对每行 j 使用
// `Reg::DataCopy<DIST_UNPACK_B16/PACK_B32>` 这种微 API，要求 UB 行起始地址
// 32B 对齐。当 dim2 * sizeof(T) 不是 32B 倍数时，j>=1 的行偏移落到未对齐
// lane，会触发 VEC_ERROR。这里强制 baseN=1，保证 VF 每次只处理 1 行，
// rowOffElems=0，DataCopy 地址始终 32B 对齐。
// 注：blockAxis==2 时 baseN 本就为 1，不受影响。
if ((dim2 * xBytes) % BLOCK_SIZE != 0) {
    r.baseN = 1;
}
```

**效果**：10 条 VEC_ERROR 全部消除（PASS 或转为 GOLDEN_MISMATCH 进入后续修复点）。
**代价**：未对齐 dim2 场景多核单行处理，性能小幅下降；功能正确性优先。

---

## 修复点 2 ｜ PH `FillScaleZpNSeg` 缺 MTE2 ↔ V 同步导致 nb 行 scale 错位

### 现象
原本 `axis2_dim2_*` 类用例在 baseN=1 修复 VEC_ERROR 后仍精度仅 12–50%。具体表现：相邻 row 的 y 输出**互换**（如 `Actual[row0] ≈ Expected[row1]`、`Actual[row1] ≈ Expected[row0]`），呈 XOR-1 配对错位。

### 根因
`scaleSegBuf_` / `zpSegBuf_` 是 `TBuf`（不是 `TQue`），不会自动插入 MTE2 ↔ V 队列保护：

```
DataCopyPad(sSeg, ...)    // MTE2 pipe 写 sSeg
   ↓ 无同步
Cast<float, T>(sFp32, sSeg, ...)  // V pipe 读 sSeg
```

后一条 V 指令可能在 MTE2 写回之前就读 `sSeg`；同时下一轮 `nb` 迭代的 MTE2 写也可能与上一轮的 V 读重叠（V → MTE2 也缺）。导致相邻 nb 行 scale/zp 错位。

### 修复
**文件**：`op_kernel/arch35/fake_quant_affine_cachemask_ph.h`（`FillScaleZpNSeg`）

在 scale 和 zp 的 `DataCopyPad` 前后各插入一对 HardEvent 同步：

```cpp
AscendC::DataCopyPad(sSeg, inputGMScale_[0], sp, sPad);
AscendC::TEventID eventS = pipe_.template FetchEventID<AscendC::HardEvent::MTE2_V>();
AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventS);
AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventS);
// ...Cast/Adds 到 fp32 buf
AscendC::TEventID eventSBack = pipe_.template FetchEventID<AscendC::HardEvent::V_MTE2>();
AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventSBack);
AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventSBack);
```

zp 路径同样插入（在 `if constexpr (HAS_ZP == 1)` 块内）。

**效果**：PH 大量 nb 行错位类失败修复。

---

## 修复点 3 ｜ `DataCopyPad` 小 segN + 非 32B 对齐源导致整块错位

### 现象
PH `axis1_dim15/17/31/33/65` 等用例：scale segN 较小（fp32 segN<8 / fp16 segN<16）且 `gmSOff` 非 32B 对齐时，`sSeg[0]` 拿到的是 **floor 32B 对齐位置**的 scale，而非 `gmSOff` 起始的 scale。

### 根因
`DataCopyPad(sSeg, inputGMScale_[gmSOff], blockLen=segN*sizeof(T))` 的 MTE2 GM 读以 32B granule 发起。当 `gmSOff * sizeof(T) % 32 != 0` 时，硬件按 `floor_align(gmSOff, 32B)` 起送数据到 UB，`sSeg[0]` 实际持有的是 `scale[floor_aligned_index]`，不是 `scale[gmSOff]`。

### 修复
**文件**：`op_kernel/arch35/fake_quant_affine_cachemask_ph.h`（`Init` + `FillScaleZpNSeg` + `ComputeMulti`）

采用"**整张 scale/zp 加载**"方案——`dim1` 通常很小（≤ 4096 即 16 KB），UB 容得下：

1. `Init()` 中 `scaleSegBuf_` / `zpSegBuf_` / `scaleNFp32Buf_` / `zpNFp32Buf_` 容量按 **整张 `dim1`** 分配（按 32B/VL_FP32 对齐 ceil）：
   ```cpp
   int64_t scaleNumRaw = (dim1_ > 0) ? dim1_ : 1;
   int64_t scaleNumAlignedFp32 = ceil_align(scaleNumRaw, VL_FP32);
   int64_t scaleNumAligned_T   = ceil_align(scaleNumRaw, lanesPerBlock_T);
   int64_t scaleNumAligned_ZpT = ceil_align(scaleNumRaw, lanesPerBlock_ZpT);
   ```

2. `FillScaleZpNSeg()` 改为统一从 GM 起点加载整张 scale/zp（gm[0] 天然 32B 对齐）：
   ```cpp
   AscendC::DataCopyPad(sSeg, inputGMScale_[0], sp, sPad);
   // ...Cast/Adds 到 sFp32[0..scaleNum)
   ```

3. `ComputeMulti` 签名新增 `scaleBaseOff` / `zpBaseOff`，VF 内显式按全局 index 取 scale，不再用 `nRow` 相对索引：
   ```cpp
   Reg::DataCopy<float, DIST_BRC_B32>(vregSc, sPtr + scaleBaseOff + j);
   ```

4. `Process` 调用 `ComputeMulti` 时传入 `scaleBaseOff = (gmSBaseOff_ + nBase) % dim1_`。

**效果**：sub-32B 错位类 5 条 PH 用例修复。

---

## 修复点 4 ｜ PH `Init()` tail 判定漏 per-union 边界

### 现象
剩余 4 条 fp32 PH 用例（`axis0_3d`, `5d_axis0`, `axis0_5d`, `axis1_dim128`）：dim2 已 32B 对齐 → baseN > 1，y 精度 94–99%（非全错，但有约数 % 元素偏差）。

### 根因
原 `Init()` 中 tail 判定：
```cpp
bool isTail = (blockIdx_ == numCore_ - 1);  // ❌ 仅全局最后一核
```
当 `blockUnion > 1`（即 `blockAxis ∈ {1, 2}` 的双切场景），**每个 union 内部都有自己的 tail**。例如 `axis1_dim128` 用例：`dim1=128, blockUnion=26, blockFactor=5, blockTailFactor=3`，每个 union 内 `inner == 25` 的核应取 `btf=3`，但原代码全部按 `bf=5` 处理，导致 `outer=0` union 的最后一核越界写到 `outer=1` 的数据起点。

### 修复
**文件**：`op_kernel/arch35/fake_quant_affine_cachemask_ph.h`（`Init`）

```cpp
int64_t innerForTail = (blockUnion_ > 1) ? (blockIdx_ % blockUnion_) : 0;
bool isTail = (blockUnion_ > 1)
                  ? (innerForTail == blockUnion_ - 1)
                  : (blockIdx_ == numCore_ - 1);
```

**效果**：剩余 4 条 fp32 PH 用例全部 PASS。

---

## 标杆校验（仅为验证目的，未修改业务逻辑）

`/workspace/ttk/ops-test-kit/quant_golden.py` 在排查初期被怀疑。校验方法（`/tmp/check_golden.py`）：以 fp64 numpy 手写 round-to-nearest-even / clip / mask 公式作为 ground truth，对 5 个具有代表性的失败 case 比对，结果 `max_diff = 0.0`，mask 全 elem 一致 → **golden 正确**，定位转向 kernel/tiling。

补充：bf16 路径通过 `ml_dtypes.bfloat16` 检测 + `astype(np.float32)` 中转处理（早期已修复）。

---

## 最终结果

| 阶段 | PASS / 100 |
|------|-----------|
| 初始 | 67 (内含 bf16 GOLDEN_FAILURE) |
| bf16 golden 修复后 | 77 |
| 修复点 1（VEC_ERROR）后 | 81 |
| 修复点 2（MTE2/V 同步）后 | 91 |
| 修复点 3（整张 scale 加载）后 | 95 |
| 修复点 4（per-union tail）后 | **100** |

所有用例均在 NPU（Ascend950PR_9579）实测通过，非 Mock。
