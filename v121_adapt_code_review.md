# v121 适配代码 Review 文档（TQBMM / TBMM 及相关框架）

> 适用范围：`/home/h00940336/code/v121_adapt` 下两仓当前 `v121` 分支的最新适配提交
>
> | 仓库 | 提交 | 说明 | 代码量 |
> |---|---|---|---|
> | ops-tensor | `bd79df7` `v121 adapt` | blaze 内核层 960（DAV_9201/9202）适配 | 15 文件，+309/-120 |
> | ops-nn | `5580bae6d` `v121 adapt` | host tiling / kernel 入口 / 配置适配 | 约 45 文件 + 6 个配置资产 |
>
> 阅读方式：`git show bd79df7` / `git show 5580bae6d` 对照本文逐段阅读。每处改动给出「改了什么 + 为什么这么改 + 评审关注点」。
>
> 不在本文范围：CMCT hifp4 实现（在 PR 分支 `add_tqbmm_960_hifp4_cmct`，MR `cann/ops-nn!12033`）；更早的 960 修复若已被本提交包含则只讲本提交引入的差异。
>
> 背景一句话：960 系列（9201=960dt / 9202=960pr）硬件为 **fixpipe 1v1（AIC:AIV = 1:1）**，与 3510（1:2）不同；本适配要解决：L0C→UB 单目的拷贝、CV 同步机制、FP8 dequant 的 UB 预算、hifp4 数据类型打通、以及 tiling/框架侧把 9201 纳入既有 3510 体系。

---

## 第 1 章 ops-tensor @ bd79df7（blaze 内核层）

### 1.1 `include/blaze/epilogue/block/block_epilogue_dequant.h`

**改动 1：CV_RATIO 按架构门控（+6 行）**

```cpp
// 960 系列（9201/9202）AIC:AIV 核数比为 1:1，每个 AIC 只配 1 个 AIV；
// 3510 及更早平台为 1:2，AIV 按 subBlockIdx 各处理一半 M。
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    static constexpr uint32_t CV_RATIO = 1;
#else
    static constexpr uint32_t CV_RATIO = 2;
#endif
```

- **为什么**：原实现硬编码 `CV_RATIO=2`，`Process()` 里按 `halfSingleM = CeilDiv(singleCoreM, CV_RATIO)` 计算「本 AIV 处理的 M」。在 960 上只有一个 AIV，若仍按 2 分，单个 AIV 只处理一半 M，**结果错误且 UB 只按半 M 预留**。按 `__NPU_ARCH__` 门控（编译期常量，不引入运行期开销），3510 行为不变。
- **评审点**：用 `__NPU_ARCH__` 而非运行期 `GetTaskRation()`——与全仓其他 9201 门控风格一致，且能被编译器完全裁剪；后续若出 1:2 的 960 衍生形态需重新评估。

**改动 2：`isValid_` 早退 + UB 预算兜底（+8 行）**

```cpp
if (!isValid_) { return; }                    // Process() 开头
...
ubTotalBytes_ = offset + CeilAlign(outOnceSize, DATA_BLOCK);
const bool isUbBudgetEnough = ubTotalBytes_ <= static_cast<uint64_t>(AscendC::TOTAL_UB_SIZE);
isValid_ = isUbBudgetEnough;
```

- **为什么**：CV=1 时单个 AIV 的 UB 必须同时容纳「整块 fp32 L0C（fixpipe 落 UB）+ scale/bias + 输出（2 buffer）」。baseM=baseN=256 时 L0C 单独 256KB > 248KB，必然越界。host tiling（见 2.8 `CapBaseMForDequantUb`）已按同一公式收敛 baseM；kernel 侧再算一次同样的预算做**兜底断言**：不满足时 `isValid_=false`，`Process` 直接返回（不写坏内存，现象是输出缺失/日志可查），便于问题定位。
- **评审点**：`isValid_` 早退是「静默跳过」而非 trap，正式评审可考虑在首次进入时 `ASCENDC_ASSERT` 或者在非 UB 预算失败时降级；另注意该公式与 host 端公式必须同步维护（两边注释已互相引用）。

**改动 3：新增成员 `ubTotalBytes_ / isValid_`（+2 行）**：承载上面两步的状态，`isValid_` 默认 true，非 9201 场景不触发（预算天然满足）。

### 1.2 `include/blaze/epilogue/block/block_epilogue_finalize_routing.h`

**改动：类内 `static constexpr` 常量下沉到文件级匿名 namespace（+15/-14）**

```cpp
namespace {
constexpr int64_t OUT_ELE_NUM_ONE_BLK = 64L;
constexpr uint32_t DOUBLE_BUFFER_COUNT = 2U;
... // L0C_MAX_M/L0C_MAX_N/BLOCK_BYTES/VEC_MAX_M/UB_TO_GM_ALIGN_BYTES/MAX_SINGLE_MN/...
} // namespace
class BlockEpilogueFinalizeRouting { ... };
```

- **为什么**：`static constexpr` 成员会在每个实例化点上生成符号，作为模板类在多个 TU 包含时存在 ODR/符号膨胀隐患；下沉到匿名 namespace 后每个 TU 一份常量，类体变薄。同时 `GetL0c2UbTensor` 里的 `splitMAlign` 改用本地 `DOUBLE_BUFFER_COUNT`，避免依赖 `Blaze::Gemm::DOUBLE_BUFFER_COUNT` 的可见性。
- **评审点**：与 tqbmm/tbmm 无直接关系，属该提交携带的清理性修改（若 PR 要最小化，可拆出）；数值完全等价（`DOUBLE_BUFFER_COUNT` 均为 2）。

### 1.3 `include/blaze/epilogue/tile/compute.h`、`include/blaze/gemm/tile/compute.h`、`include/blaze/gemm/tile/datamove.h`

**改动：arch35 tile 头文件的包含条件从「仅 3510」放宽到「3510 或 9201」（各 +2/-1）**

```cpp
#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201))
#include "blaze/gemm/tile/arch35/fill_ub.h" ...
```

- **为什么**：960 复用了 3510 的 arch35 tile 实现（ND2NZ 参数、pad_mx_kl1、scale_mx_bias、copy_gm_to_l1 等）。若不放宽，9201 上 `asc::te` 走不到这些实现，MX/dequant 路径无法编译或退化。
- **评审点**：9202 未加（与 960pr 未闭环的整体状态一致）；若 9202 后续启用，这里需要补 `|| __NPU_ARCH__ == 9202`，建议集中定义宏（如 `BLAZE_ARCH35_LIKE`）减少散点。

### 1.4 `include/blaze/gemm/block/block_mmad_a8w8_mix.h`

**改动：L0C→UB 拷贝按架构区分单目的/双目的 split M（+12/-2）**

```cpp
if constexpr (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) {
    // 960 系列仅支持 fixpipe 1v1（单 AIV），L0C->UB 必须单目的；
    // dual dst split_m 会按双 AIV 语义拆分 M，与 1v1 的 epilogue 不匹配。
    auto copyL0C2UB = asc::te::make_copy(asc::te::copy_l0c_to_ub{});
    ...
} else {
    auto copyL0C2UB = asc::te::make_copy(asc::te::copy_l0c_to_ub{},
                                         Blaze::Gemm::Tile::CopyL0C2UBTraitMixSplitM{});
    ...
}
```

- **为什么**：`CopyL0C2UBTraitMixSplitM` 是 1:2 形态的 fixpipe trait（双目的、按 AIV 子块拆 M）。960 只有 1 个 AIV，单目的才是正确语义；保持 3510 分支不变。
- **评审点**：两个分支有重复的 `make_copy(...).with(...)` 样板，可提取公共语句（风格）；功能上单目的路径少了一半 fixpipe 描述符，性能中性偏正向。

### 1.5 `include/blaze/gemm/block/block_mmad_qbmm_mx.h`（本提交最大单文件改动，hif4 支持）

按 hunk 说明：

1. **scale 类型与 layout C0 参数化（+6）**
   ```cpp
   using ScaleAType = MxScaleType<AType>;   // HIF4→hif4_scale，MXFP→fp8_e8m0_t
   using ScaleBType = MxScaleType<BType>;
   using ScaleType  = MxScaleType<AType>;
   static constexpr uint64_t SCALE_C0_ = GetScaleC0<AType>(); // HIF4=1，MXFP=2
   ```
   **为什么**：hif4 的 scale 是每 64 个元素一个 `hif4_scale`，其 scale layout 的 C0（64 元素单元内 scale 数）与 MXFP（每 32 元素一个 e8m0，C0=2）不同；把所有 scale 相关类型/常量统一走 `MxScaleType/GetScaleC0`，避免散落的 `fp8_e8m0_t` 硬编码。
2. **`IsFp4` → `Is4BitType` 全量替换（5 处：sizeShift/C0_SIZE/AlignC0/两处 L1 offset 计算）**
   **为什么**：hif4 与 fp4 一样是 4bit 打包（2 元素/字节、64 对齐），这些分支语义完全一致；用 `Is4BitType = IsFp4 || IsHif4` 统一，避免在每处再 `|| IsHif4`。
3. **`ScaleL1OneBufferBytes()` 新增（+10）**：
   ```cpp
   if constexpr (IS_HIF4) return rows * MxScaleKLen<AType>(k) * sizeof(ScaleType);
   else                  return rows * MxScaleKLen<AType>(k);
   ```
   **为什么**：原先 L1 scale buffer 字节数用 `((Align64(scaleKL1)>>... ) << MXFP_MULTI_BASE_SHIFT)`（隐含 e8m0=1B）。hif4 的 scale 元素 `sizeof(hif4_scale)` 为 1B 但**每 64 元素一个**（K 方向数量减半、元素宽度相同），公式必须换；集中到 helper 后 3 个调用点一致。
4. **`MxScaleKLen` / `MxScaleKE8m0Len` 替换原 `(Align64(x)>>6)<<1` 表达式（6 处）**
   **为什么**：原表达式只对 MXFP 成立（`ceil(k/64)*2 ≈ Align64(k)/64*2`）；hif4 需要 `ceil(k/64)`；`MxScaleKE8m0Len` 额外解决「hif4 scale 在 L0 scale 单位（e8m0 粒度）上按 4 个 e8m0 占用」的对齐问题（hif4 一个 64 元素组的 scale 占 4 个 e8m0 槽位）。
5. **L0 scale 基址 `l0Offset >> 4` → `l0Offset / AscendC::Te::get_scale_divisor<AType>()`（2 处）**
   **为什么**：L0 scale 地址单位随数据类型变化（MXFP 为 2 的幂可直接移位；hif4 不再是），改用工具链提供的 `get_scale_divisor<AType>()` 计算，避免对 9201 的 L0 scale 步长做错误假设。**评审点**：该 API 需 devkit 提供（与 PR!497 一致，编不过会立刻报错）。
6. **mem_ptr 类型 `AscendC::fp8_e8m0_t` → `ScaleType`（3 处）**
   **为什么**：hif4_scale 与 e8m0 不同类型，L1/L0 上的 scale tensor 元素类型必须匹配，否则 layout/拷贝按错误元素尺寸计算。

### 1.6 `include/blaze/gemm/block/block_scheduler_qbmm.h`

**改动：`IsFp4` → `Is4BitType`（3 处）**

```cpp
if constexpr (Is4BitType<AType>() && TRANS_A)  singleCoreMSplit = (singleCoreMSplit + 1) & ~1;
if constexpr (Is4BitType<AType>() && !TRANS_B) singleCoreNSplit = (singleCoreNSplit + 1) & ~1;
... WeightNz 分支 Align64/Align32 选择
```

- **为什么**：4bit 数据（fp4/hif4）沿 M/N 拆分时要求偶数对齐、WeightNz 时需要 64 对齐；hif4 与 fp4 的打包粒度相同，统一判定即可复用。

### 1.7 `include/blaze/gemm/kernel/kernel_qbmm_mx_without_batch.h`

**改动：hif4 支持 + 4bit 语义替换 + scale 切片坐标右移（+28/-16）**

- `using ScaleType = MxScaleType<AType>;`、成员 `scaleAGmAddr_/scaleBGmAddr_` 类型换 `ScaleType`：同 1.5，hif4 的 scale 不是 e8m0。
- `static_assert` 增加 `IsHif4<AType>() && IsHif4<BType>()` 组合（报错文案补 hifloat4x2_t）：该 kernel 模板在 9201 上会被 hif4 实例化，断言白名单需放行。
- `C0_SIZE = Is4BitType<AType>() ? C0_SIZE_B4 : C0_SIZE_B8`：hif4 也走 4bit 的 C0。
- `SetBL2Cache`：`IsFp4<BType>() ? 0xff : 0x7f` → `Is4BitType<BType>() ? 0xff : 0x7f`，注释同步改「4bit(FP4/HIF4)」：4bit B 的行步长要求 256B cache line 对齐（0xff 掩码），hif4 相同。
- **scale 切片坐标右移（核心精度改动）**：
  ```cpp
  int64_t scaleAPos = mPos; if constexpr (IS_HIF4 && TRANS_A)  scaleAPos = mPos >> 1;
  int64_t scaleBPos = nPos; if constexpr (IS_HIF4 && !TRANS_B) scaleBPos = nPos >> 1;
  gmBlockScaleA.slice(make_coord(scaleAPos, kPos), ...) / gmBlockScaleB.slice(make_coord(kPos, scaleBPos), ...)
  ```
  **为什么**：hif4 的 scale 在 **M/N 方向按 2 个位置共用 1 个 scale 元素**存放（内存布局约定），因此当该方向是「非分型轴」（A 转置 / B 非转置）时，切片起始坐标要除 2。A/B 分型方向由 layout 决定，所以分别用 `TRANS_A`、`!TRANS_B` 条件。
- `scaleKLen = MxScaleKLen<AType>(k)`：K 方向 scale 数改为 hif4 的 64 粒度（原 `ceil(k/32)*2`）。

### 1.8 `include/blaze/gemm/kernel/kernel_qbmm_streamk.h`

- 与 1.7 同构的改动：ScaleType 别名/成员类型、static_assert、`C0_SIZE`、`SetBL2Cache` 4bit 掩码、`scaleKLen = MxScaleKLen`、以及单核切片（singleCoreCoord）下 scaleA/scaleB 坐标右移。
- **为什么**：StreamK 也要支持 hif4（同一 promo：GMM/QGMM 的 MX 族模板统一适配 hif4，避免只修一条路径）。

### 1.9 `include/blaze/gemm/kernel/kernel_tqbmm.h`（TQBMM 830+ 行 kernel，关键文件）

1. **`#include "blaze/gemm/utils/sync.h"`（+1）**：迁移跨核同步到 `Blaze::Gemm::Sync`（见 1.13），替代 `common_utils.h` 的旧同步函数。
2. **scale 类型/尺度常量参数化（+8）**：
   ```cpp
   using ScaleAType = typename BlockMmad::ScaleAType;
   using ScaleBType = typename BlockMmad::ScaleBType;
   static constexpr bool IS_HIF4_TYPE = IsHif4<AType>() && IsHif4<BType>();
   static_assert(IS_HIF4_TYPE || <原 MX 白名单>, ...);          // 放行 hif4 组合
   static_assert(!IS_HIF4_TYPE || is_one_of_v<CType, bf16, half>, // hif4 仅支持 bf16/fp16 输出
   ```
   **为什么**：模板白名单 + 输出类型约束；`ScaleAType/ScaleBType` 从 BlockMmad 取（单点定义）。
3. **`MakeBatchLayout<..., ScaleAType, ...>`**：GM scaleA tensor 的元素类型跟随 hif4。
4. **`SetBL2Cache(..., Is4BitType<BType>() ? 0xff : 0x7f, gmB)`**：4bit B（fp4/hif4）使用 256B cache line 对齐掩码。
5. **hif4 scaleB 切片坐标右移（+6，精度关键）**：
   ```cpp
   int64_t scaleBPos = task.nPos;
   if constexpr (IS_HIF4_TYPE && !TRANS_B) { scaleBPos = scaleBPos >> 1; }
   ```
   **为什么**：与 QBMM MX kernel 同族的布局约定——hif4 scale 在 N 方向 2 位置共用 1 个元素；TQBMM 的 B 可取 [0,1,2]（nd，`!TRANS_B`）或 [0,2,1]（转置），仅非转置时需要右移。这里是**本文件里最需要真机数值验证的改动**（与 QBMM 不同，TQBMM 有 batch/permX1 组合）。
6. **`SCALE_C0 = BlockMmad::SCALE_C0_`（+1）**：scale layout 的 C0 随 hif4/MX 变化，从 block 侧取（MXFP=2，HIF4=1）。
7. **`scaleKLen_`（+3）**：
   ```cpp
   scaleKLen_ = IsHif4<AType>() ? CeilDiv(k_, HIF4_DIVISOR_SIZE)                 // 每 64 一个
                                : CeilDiv(k_, MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE; // 每 32 一个
   ```
   **为什么**：GM scale 的 K 方向坐标步长（layoutScaleA/B、slice 都用它）。
8. **`scaleAGmAddr_/scaleBGmAddr_` 类型 → `ScaleAType/ScaleBType`（2 处）**：指针类型必须匹配元素类型。
9. **MIX 路径 5 处同步调用迁移（+5/-5）**：
   ```cpp
   WaitForVector()  → Sync::WaitForVector(MIX_AIV_SYNC_AIC_FLAG, true)
   NotifyVector()   → Sync::NotifyVector(MIX_AIC_SYNC_AIV_FLAG, true)
   WaitForCube()    → Sync::WaitForCube()
   NotifyCube()     → Sync::NotifyCube()
   ```
   **为什么**：旧 `Blaze::Gemm::NotifyVector/WaitForVector` 是 `common_utils.h` 中的 **Deprecated** 实现：内部无条件发/等两个 flag（id 与 id+16）。960 为 1:1 只有一个 AIV，`id+16` 永远没有对端，**AIC 会挂死在等 flag 17**。`Sync::` 版本把镜像 flag 限定在 `__NPU_ARCH__==3510` 且内核机制按 1:1/1:2 自动选择（见 1.13），语义与 `kernel_qbmm_mix.h` 对齐。

### 1.10 `include/blaze/gemm/tile/arch35/copy_gm_to_l1.h`

**改动：3 处 `if constexpr (asc::te::current_arch_version == v3510)` → `if constexpr (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)`**

- **为什么**：① 语义：9201 与 3510 一样需要 `set_mte2_nz_para`（ND2NZ/DN2NZ 的 4 个 stride 用寄存器传递）的 MTE2 搬入方式；② 编译：`asc::te::current_arch_version` 在该 devkit 上不能作为非类型模板实参使用（对齐 refactor 分支 `84a34b9` 的结论），改宏后 host/混合编译也安全。
- **评审点**：只加了 9201 没加 9202（与整体 960pr 未闭环一致）；未来启用 9202 时此处要补。

### 1.11 `include/blaze/gemm/tile/arch35/pad_mx_kl1.h`

**改动：`IsMxFp4()` 在 9201/9202 下把 `hifloat4x2_t` 也视为 4bit 类型（+5）**

```cpp
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    return is_one_of_v<type, fp4x2_e1m2_t, fp4x2_e2m1_t, hifloat4x2_t>;
#else
    return is_one_of_v<type, fp4x2_e1m2_t, fp4x2_e2m1_t>;
#endif
```

- **为什么**：该函数决定 K-L1 方向的 scale 补齐方式（4bit 数据类型为 64 粒度）；hif4 需要同样分支。`#if` 门控是因为 `hifloat4x2_t` 类型只在 960 工具链存在，其他平台直接引用会编译失败——用「旧平台不引用该类型」保证兼容。

### 1.12 `include/blaze/gemm/utils/common_utils.h`

**改动 1：新增 hif4 常量与类型别名（+11）**

```cpp
constexpr uint64_t HIF4_DIVISOR_SIZE = 64UL;      // 每 64 元素一个 scale
constexpr uint16_t HIF4_MULTI_BASE_SHIFT = 0;     // hif4 无 ×2（MXFP 是 ×2）
constexpr uint64_t HIF4_SCALE_C0 = 1UL;           // 64 元素单元内 1 个 scale
#if __NPU_ARCH__ in {9201,9202}
using Hif4ScaleType = AscendC::hif4_scale;
#else
using Hif4ScaleType = AscendC::fp8_e8m0_t;        // 旧工具链占位（hif4 不会被实例化）
#endif
```

- **为什么**：集中定义 hif4 与 MXFP 的差异常量；占位别名确保旧平台包含该头不报错（模板只在 hif4 实例化时才碰真类型）。

**改动 2：新增 6 个 hif4/MX 判据与换算 helper（+40）**

| 名字 | 作用 | 为什么需要 |
|---|---|---|
| `IsHif4<T>()` | 判定 hif4（9201/9202 外恒 false） | `hifloat4x2_t` 类型门控；旧平台安全 |
| `Is4BitType<T>()` | `IsFp4 \|\| IsHif4` | 统一 4bit 打包语义（sizeShift、64 对齐、cache line） |
| `MxScaleType<T>` | hif4→`Hif4ScaleType`，否则 `fp8_e8m0_t` | scale 元素类型统一出口 |
| `ScaleC0Of/GetScaleC0<T>()` | hif4=1，MXFP=2 | scale layout C0 |
| `ScaleMultiBaseShiftOf<T>()` | hif4=0，MXFP=1 | 原 `<<MXFP_MULTI_BASE_SHIFT` 的抽象 |
| `MxScaleKLen<T>(k)` | hif4=`ceil(k/64)`；MXFP=`Align64(k)/64*2` | K 方向 scale 数（GM/L1/L0 通用） |
| `MxScaleKE8m0Len<T>(k)` | hif4=`MxScaleKLen*4`；MXFP=同值 | hif4 的 L0 scale 按 e8m0 槽位对齐 |

**改动 3：Deprecated 同步函数注释更新（+1/-1）**：把「支持 isMixCV1V2 和 NpuArch 模板参数」改为「支持 isMixCV1V2 参数并按架构（`__NPU_ARCH__`）门控」，保证文档与实际实现一致（新实现已去掉 NpuArch 参数）。

### 1.13 `include/blaze/gemm/utils/sync.h`（跨核同步核心修复）

**改动 1：删除 `NPU_ARCH_950/960` 占位常量（-3）**：它们是旧方案（模板参数传 arch 数值）的遗留，新方案不再需要。

**改动 2：新增「松耦合 MIX」判定与模式解析（+25）**

```cpp
#if (__MIX_CORE_AIC_RATION__ == 1) || (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
constexpr bool IS_LOOSE_COUPLED_MIX = true;
#else
constexpr bool IS_LOOSE_COUPLED_MIX = false;
#endif

template <uint16_t Mode>
struct ResolveMode {
    static constexpr uint16_t value =
        (IS_LOOSE_COUPLED_MIX && Mode == SYNC_MODE_INTRA) ? SYNC_MODE_BLOCK : Mode;
};
```

- **为什么（本提交最重要的正确性修复）**：
  - 960 的 MIX 内核以 `MIX_AIC_1_1` 启动（`__MIX_CORE_AIC_RATION__==1`），此时 AIC/AIV 为**松耦合**（loose coupled）：CANN 自身实现里 1:1 分支**不用** `set_intra_block/wait_intra_block`（紧耦合 intra，是 1:2 专用），而用 ffts 跨核（`ffts_cross_core_sync(GetffstMsg(0x02))` + `wait_flag_dev`）。旧代码默认 `SYNC_MODE_INTRA`，在 9201 上会等不到对端而**挂死**。
  - `ResolveMode` 把「调用方请求 INTRA」在松耦合 MIX 下自动改判为 `SYNC_MODE_BLOCK`（即 ffts），显式请求 BLOCK/INTER 的保持不变；用编译期宏判定（`__MIX_CORE_AIC_RATION__` 或 `__NPU_ARCH__==9201/9202`），不依赖 `asc::te::current_arch_version`（该符号在目标 devkit 不能作模板实参，会导致编译错误）。
  - 判定条件与 CANN 自身完全对齐：`dav_3510 SyncAllImpl` 对 1:1 就是 ffts + `wait_flag_dev`。

**改动 3：`NotifyVector/WaitForVector` 去掉 `NpuArch` 模板参数；镜像 flag 只留在 3510（+18/-12）**

```cpp
template <uint16_t Mode = SYNC_MODE_INTRA, pipe_t Pipe = PIPE_FIX>
__aicore__ inline void NotifyVector(uint16_t id = MIX_AIC_SYNC_AIV_FLAG, bool isMixCV1V2 = false)
{
    detail::Arrive<detail::ResolveMode<Mode>::value, Pipe>(id);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if (isMixCV1V2) { detail::Arrive<detail::ResolveMode<Mode>::value, Pipe>(id + MIX_FLAG_ID_MAX); }
#else
    (void)isMixCV1V2;
#endif
}
```

- **为什么**：① 去掉 `NpuArch = asc::te::current_arch_version` 模板参数——该符号在目标 devkit 不能作非类型模板实参（编译错误），改 `#if __NPU_ARCH__` 预处理器门控后 host/UT/混合编译都安全；② `+MIX_FLAG_ID_MAX(16)` 镜像 flag 是 3510 的 1:2 形态（两个 AIV 各一个 flag）；960 只有 1 个 AIV，发/等镜像 flag 必然挂死，故只在 3510 保留；非 3510 显式 `(void)isMixCV1V2` 消告警。
- **评审点**：9201 上同步点比原来少一半（无镜像），属正向；如后续 3510 出现 1:1 形态（理论上会走 `__MIX_CORE_AIC_RATION__==1` 自动改 ffts）无需再改。

**改动 4：`NotifyCube/WaitForCube` 走 `ResolveMode`（+2/-2）**：AIV→AIC 方向同样需要 1:1 下改用 ffts，否则同样挂死。默认 Pipe=PIPE_V 不变。

---

## 第 2 章 ops-nn @ 5580bae6d（host tiling / kernel / 配置）

### 2.1 `cmake/third_party/ops-tensor.cmake`

```diff
-set(OPTENSOR_TAG_ID cbdc8cdc...)   +set(OPTENSOR_TAG_ID bd79df7c...)
-  set(OPTENSOR_GIT_URL "…cann/ops-tensor.git")   +  "…huangkejie1647/ops-tensor.git"（两处）
```

- **为什么**：pin 更新到包含第 1 章全部修复的 ops-tensor v121 head；fork URL 是为了让 CI/本地能拉到该 fork 专有 commit。
- **评审点（重要）**：**fork URL 是本地调试遗留**，上游合入前必须改回 `cann/ops-tensor`（并把 pin 换成上游可见的 commit/tag），否则评审会被打回。

### 2.2 共享框架（matmul_v3 / batch_matmul_v3 / qbmmv3 / cube_util）

1. **`matmul_v3_platform_common.h`：`AdvancedNpuArch` 增加 `DAV_9201`（+1/-1）**
   **为什么**：`IsAdvancedSocVersion()` 决定走「advanced 框架」（MM_REGISTER 注册的 asw tiling）。TBMM/TQBMM 的 960dt tiling 注册在 advanced 框架里，9201 不加入该列表会挂到 legacy tiling，行为不一致。
2. **`matmul_v3_tiling_helper.cpp`：新增 `CalL1TilingDav9201` 钩子 + `ResetBaseFuncMap[{DAV_9201}]=ResetBaseDav3510`（+8）**
   - `CalL1TilingDav9201` 目前直接转 `CalL1TilingDefault`，注释写明「64 核形态暂与 3510 默认策略一致，后续按需细分」——**为什么**：给 9201 一个独立入口，未来差异化调优不动 3510。
   - ResetBase 复用 3510 的 `baseM=256, singleCoreM=baseM`——9201 的基本块形态与 3510 相同（差异在 epilogue/CV 侧）。
3. **`matmul_v3_base_tiling_advanced.h`（3 处）**
   - `AdjustOpTiling`：`if (args_.hasBias && npuArch != DAV_9201)` 才做 `baseN=min(max(btSize,256),baseN)`。
     **为什么**：该 clamp 是 3510 上 bias 经 BT（bias table）时的限制；9201 的 fixpipe 1v1 路径不需要（且会把 baseN 压小影响性能）。**评审点**：影响所有 advanced 框架算子，建议补注释说明 9201 例外原因，或收窄到 TQBMM/TBMM 特化。
   - `SetDisableL2cache`：9201 直接返回默认 cache 模式（不主动关 L2）。
     **为什么**：9201 上原判断逻辑（按 128B 对齐与否决定 disable）不适用/无收益；保持 L2 打开对 B 重载友好（性能正向）。**评审点**：同上，共享框架改动需要说明。
   - `dtypeMap_` 增加 `{DT_HIFLOAT4, matmul_tiling::DataType::DT_HIFLOAT4}`。
     **为什么**：`InitTCubeTilingData` 用该 map 调 HostApi tiling，缺 hifp4 会 `std::out_of_range`（此前 hifp4 tiling 报错的根因）。
4. **`cube_util.h`：`IsNpuArch3510Series()` 纳入 `DAV_9201`（+1/-1）**
   **为什么**：该函数是各 matmul aclnn 用来判断「是否支持 weightNZ / 3510 系列行为」的开关；960dt 需要放行（TBMM weightNZ 等）。**评审点（重要）**：命名与语义不符（“3510Series” 含 9201），且**一改全局生效**，所有调用该 helper 的 aclnn 算子都会解锁 9201——需确认是刻意放开；建议改名/加注释，并同步 9202。
5. **`batch_matmul_v3_tiling_strategy.h`、`quant_batch_matmul_v3_tiling_strategy.h`：仅换行格式（+4/-4、+5/-5）**
   **为什么**：无功能变化（纯 code style 折行）。**评审点**：属「多余修改」，可拆出或回退以缩小 diff。
6. **`quant_batch_matmul_inplace_add_def.cpp`（+50 行改动）**
   - `METADEF_VERSION_NUM >= 90300000` → `>= 90200000`：让 960DT 的 def 配置在当前 9.2 元数据版本也生成（否则整段被 `#if` 裁掉）。
   - 从 960DT 配置里**删除 `DT_HIFLOAT4` 列**（x1/x2/scale/输出全部从 6 列降为 5 列）：QBMM-InplaceAdd 不支持 hif4，删掉避免声明了却走不通。
   **评审点**：版本门限下调需确认 9.2 元数据真的兼容该配置内容。
7. **`quant_batch_matmul_v3_base.h`：补文件尾换行（+1/-1）**：纯格式（消除 no newline at EOF）。

### 2.3 TBMM（`transpose_batch_mat_mul`）

1. **`CMakeLists.txt`：arch35 kernel 增加 `ascend960dt`（+1/-1）**：960dt 上编译 blaze tensor 内核。
2. **`asw_tiling.cpp`：`MM_REGISTER_TILING_TEMPLATE(..., DAV_9201, BASE)`（+1）**：注册 9201 的 asw tiling 到 advanced 框架。
3. **`tiling_strategy.h`：`{DAV_9201, {BASE}}`（+1）**：让 registry 在 9201 找到该 tiling（否则空优先级直接失败）。
4. **`def.cpp`：`AddConfig("ascend960dt")`（+1）**：960dt 的 AICore 配置与 950/350 共用一份（AIC_ONLY、fp16/bf16/fp32/int8 组合）。
5. **`aclnn_transpose_batch_mat_mul.cpp`（+132/-…，**重点 review**）**
   - 新增 `<algorithm>/<vector>` 头：组合表用 `std::equal`。
   - **dtype 白名单从 7 个独立 initializer_list 重构为「组合表」**（ND 20 组 / WEIGHTNZ 12 组，`{x1,x2,scale,out}`，scale 可为 `DT_UNDEFINED` 占位）。
     **为什么**：原实现是多列表交叉校验（且有一处旧逻辑用 `X1_SCALE_SUPPORT_LIST` 去查 x1，语义绕）；重构后每个合法组合显式可读、报错信息能带完整组合。**等价性核对结论**：新旧接受集合一致（ND：fp16/bf16/fp32 × 输出 fp32/fp16/bf16/int8，scale int64/uint64 仅限 fp16 输入；WEIGHTNZ：fp16/bf16 × fp16/bf16/int8 输出，scale 仅 fp16 输入）。**评审点**：这是与本适配无关的大重构，建议拆独立 commit；运行期构造 `std::vector` 可改 `std::array`+`constexpr`（微优化）。
   - `isWeightNz` 提前计算；`npuArch` 提前获取：避免重复调用平台接口。
   - 支持性判断 `(npuArch != DAV_2201) && !IsNpuArch3510Series()` 合并为一条：`IsNpuArch3510Series()` 已含 9201（见 2.2.4）。
   - DAV_2201 的 x1/out dtype 相等约束保留（只在 weightNZ 下）。
   - `cubeMathType == -1` 的报错文案改为 "DAV_3510 or DAV_9201 architecture"：9201 现在也走这条限制（与 3510 行为对齐）。
6. **配置资产（新增文件）**：
   - `config/ascend960dt|ascend960pr/transpose_batch_mat_mul_binary.json`（各 771 行、9 个 bin）：TBMM 960 的二进制编译清单（permX1/permX2/batchSplit 组合 × fp16/bf16/fp32/int8）。
   - `transpose_batch_mat_mul_simplified_key.ini`（各 13 行）：`[TransposeBatchMatMul] default=0`，声明该算子用默认 simplified key 模式（文件头为平台通用说明模板）。
   - **评审点**：960pr 的配置已加入但 960pr（DAV_9202）尚未在任何 compute_units/tiling 注册中启用 → **当前是「有配置无能力」状态**；要么补齐成对开关，要么先撤/注释。

### 2.4 TQBMM（`transpose_quant_batch_mat_mul`）

#### 2.4.1 构建与注册

- **`CMakeLists.txt`：`COMPUTE_UNITS` 增加 `ascend960dt`（+1/-1）**：960dt 编译 arch35 kernel（保留 `-DENABLE_CV_COMM_VIA_SSBUF=true`，该宏在 1:1 下被 kernel 侧条件排除、实际不生效——见评审点）。
- **`asw_tiling.cpp`：注册 `DAV_9201`（+1）**、**`tiling_strategy.h`：`{DAV_9201, {BASE}}`（+1）**：同 TBMM 原因（advanced 框架可调度到 9201）。
- **`scripts/kernel/binary_config/ascendc_config.json`（+2/-2）**：TBMM/TQBMM 的 `compute_units` 增加 `ascend960dt`（TQBMM 同时给 960dt 加了 `--cce-no-dcache-flush -DENABLE_CV_COMM_VIA_SSBUF=true`）；**为什么**：让 960dt 真正参与 kernel 二进制构建。
- **`scripts/util/ascendc_impl_build.py`（+2）**：dtype 映射增加 `hifloat4→(DT_HIFLOAT4, hifloat4x2_t)`、`hifloat4_scale→(DT_HIFLOAT4_SCALE, hif4_scale)`；**为什么**：构建脚本要把 def 里的 ge dtype 翻译成 kernel 编译宏 `DTYPE_X1/DTYPE_X2_SCALE` 对应的 C 类型。

#### 2.4.2 Kernel TPL 与入口

1. **`tiling_key_public.h`（+3/-1）**：`TRANSPOSE_QUANT_BATCH_MAT_MUL_HIFP4 = 4`；`TQBMMPrecisionMode` 增加 `PRECISION_MODE_HIFP4`。**为什么**：tiling key 的 precision 维度需要 hifp4 枚举值（host/kernel 共用）。
2. **`tiling_key.h`（+23/-3）**
   - 新增宏门控：
     ```cpp
     #if __NPU_ARCH__ == 9201 || 9202
     #define TQBMM_MIX_AIC_KERNEL_TYPE ASCENDC_TPL_MIX_AIC_1_1
     #else
     #define TQBMM_MIX_AIC_KERNEL_TYPE ASCENDC_TPL_MIX_AIC_1_2
     #endif
     ```
     **为什么**：FP8 MIX 内核在 1:1 硬件上必须以 MIX_AIC_1_1 启动（否则按 1:2 启动会等待不存在的第二个 AIV）；3510 保持 1_2。
   - PRECISION_MODE 枚举增加 `HIFP4`；FP8 条目改用 `TQBMM_MIX_AIC_KERNEL_TYPE`。
   - 新增 **HIFP4 + TENSOR_LEVEL** 条目（`AIC_ONLY`、permX1=1_0_2、permX2=0_1_2/0_2_1、batch_split=false），用 `#if (!defined(__CCE_AICORE__)) || (__NPU_ARCH__==9201/9202)` 门控。
     **为什么**：v121 上 hifp4 走 tensor（blaze）实现（本 PR 分支另存 CMCT/BASIC 实现）；门控是兼容旧工具链（hif4 类型不存在）。
3. **`transpose_quant_batch_mat_mul.cpp`（+9/-3）**
   - `isHifp4` 判定加 `__NPU_ARCH__==9201/9202` 门控（否则 `__hif4x2`/`hif4_scale` 类型在旧工具链不存在）；`isHifp8 = !isHifp4 && ...`、`isFp8 = !...&&!isHifp4...` 排除干扰。
   - 分发：`(isMxfp8 || isMxfp4 || isHifp4)` 进 `TQBMM_MX_BLAZE_IMPL_CLASS`。**为什么**：hif4 的 tensor 实现挂在 MX 模板族（`TqbmmMxTensorApiKernel`），复用同一 wrapper。
4. **`asw_kernel_advanced.h`（+18/-2，advanced/MatmulImpl 路径）**
   - `AIC_SYNC_AIV_MODE`：9201/9202 → 2（ffts），否则 4（intra）。
   - `CV_RATIO`：9201/9202 → 1，否则 2。
   - `WaitForVector/NotifyVector`：9201/9202 下不再发/等 `+FLAG_ID_MAX` 镜像 flag（1:1 无第二子块）。
   - `DequantCompute/CopyDataFromGm2Ub`：`CeilDiv(singleCoreM, 2)` → `CeilDiv(singleCoreM, CV_RATIO)`。
   **为什么**：该文件是「高级(MatmulImpl)」实现，当前 TQBMM 在 9201 只走 TENSOR_LEVEL（此路径不实例化），属**一致性/防御性适配**：保证一旦启用 advanced 路径或该文件被复用，1:1 语义也是对的。**评审点**：如果确认永不用，可考虑不加（或用注释标明“暂未启用”）。
5. **`mm_extension_interface/tqbmm_copy_cube_out.h` + `tqbmm_custom_mm_policy.h`（+14/-4、+3/-1）**
   - 新增 `TQBMM_CV_1V1`、`TQBMM_DEFAULT_FIXPIPE_MODE`（9201/9202→SINGLE_DST_MODE，否则 DUAL_DST_SPLIT_M），policy 的 `CopyCubeOut` 改用该默认值。
   - `if constexpr (FIXPIPE_MODE == DUAL_DST_SPLIT_M)` → `!TQBMM_CV_1V1 && ...`（3 处：baseHeight 偶对齐、UB dst offset、`SetMcgShfMode`）。
   **为什么**：同 2.4.2.4，1:1 下不能走 dual-dst split-M 的 fixpipe 组包逻辑（与 1.4 内核侧同因）。

#### 2.4.3 Host tiling（asw / advanced）

1. **`asw_tiling.cpp`（+83/-28）**
   - `DoOpTiling`：`isHIFP4_` 分支——`baseK = 128B*2`（hif4 用 256B 的 K 基础块，因为每元素 4bit，256 元素 = 128B）、`precisionMode_=HIFP4`、`CalL1Tiling()`。
     **为什么**：hif4 的 K 方向尺度是 64 元素/scale 组，baseK 需取 128B 对齐的 2 倍（=256 元素）才能整除 scale 组。
   - FP8 分支插入 `CapBaseMForDequantUb()`（详见 2.4.3.2）。
   - `IsCapable`：`aivToAicRatio = (npuArch==DAV_3510) ? 2 : 1`，按比例校验 `aivNum == aicNum * ratio`。
     **为什么**：9201 为 1:1，若仍要求 aivNum==aicNum*2 会直接判不可用；同时 3510 行为不变。**评审点**：表达式对「非 3510 非 9201」的 arch 也会取 1（当前该 tiling 只在 3510/9201 注册，可接受；未来新增 arch 需审视）。
   - `CapBaseMForDequantUb()`（新增函数，逐行解释）：
     ```cpp
     if (npuArch != DAV_9201 && npuArch != DAV_9202) return;   // 只对 960 生效，3510 不变
     ```
     预算公式逐项（与 `BlockEpilogueDequant::SetupUbLayout` 一致）：
     | 项 | 计算 | 为什么 |
     |---|---|---|
     | L0C 区 | `baseM * align(baseN, 8) * 4B` | fp32 L0C 整块 fixpipe 落 UB（960 1v1 单 AIV 全量） |
     | x2Scale | `align(baseN*4, 32)` | 每 N 列 fp32 |
     | x1Scale | `align(baseM*4, 32)` | 每 M 行 fp32 |
     | bias | `align(baseN*4, 32)`（有 bias 时） | 运行期 dtype 可能 bf16/fp16/fp32，统一按 4B 保守估计（最多让 baseM 略小，安全方向） |
     | out | `2 * align(ceil(baseM/fp32OutTimes)*align(baseN, 32/ySize)*ySize, 32)` | 双 buffer 输出（ping-pong）；`fp32OutTimes`：fp32 输出 4、fp16/bf16 输出 2（fp32 中间结果按 4:1 压缩进输出元素） |
     ```cpp
     while (baseM > 16) { if (总占用 <= ubSize) break; baseM -= 16; }
     singleCoreM = baseM;   // 维持 ResetBaseDav3510 的 singleCoreM==baseM 不变量
     ```
     **为什么**：预算不够就按 16 粒度降 baseM（256→…→最低 16）；`singleCoreM=baseM` 是保持与 ResetBase 一致（原来就相等，这里只是收敛后同步），不引入额外 M 切分。
     **评审点（性能）**：仅在预算溢出时生效；代价是 M 块数增加（256→160 约 1.6×）→ B L1 重载/任务数增加。默认 `bMustHitL2=1` 时 B 多命中 L2，实际影响通常小于理论值；建议上板对比 256→160 前后 perf。
   - `CalL1Tiling()`：`isHalfByteData = isMXFP4_ || isHIFP4_`（A/B 的 L1 字节数按 4bit 折半）；`baseScaleK = isHIFP4_ ? ceil(baseK/64) : align(ceil(baseK/32),2)`；`hasMXScale` 增加 `isHIFP4_`。
     **为什么**：hif4 的 L1 空间模型与 mx 相同但 scale 粒度是 64。
   - `GetDepthA1B1`：`(isMXFP4_ || isHIFP4_) ? ((baseK+1)>>1) : ...`：4bit 的 K 字节数折半（保持 512B 的 depth 对齐约束）。
   - `GetTilingDataProcess()`：`isMxScale = x1Scale 存在且 dtype 为 E8M0 或 HIFLOAT4_SCALE`；`mxTypePara` 的 scale-factor 打包只在 E8M0 下做（hif4 只置默认 min 值）。
     **为什么**：hif4 的 scale 也是「块缩放」类，需要走 mxTypePara 初始化路径；但 scaleFactor 机制（MXFP8 特有的 offset 打包）对 hif4 不适用。**评审点**：hif4 下 `mxTypePara` 置默认值是否被 kernel 正确忽略，建议在用例中覆盖。
2. **`asw_tiling.h`（+2）**：声明 `CapBaseMForDequantUb()`、成员 `isHIFP4_`。
3. **`tiling_advanced.cpp/.h`（+53/+6，advanced 框架的合法性校验）**
   - `TQBMMGetShapeMKN/TQBMMCheckPerm/TQBMMGetShape/IsValidDtype` 增加 `isHIFP4` 形参并透传：hifp4 的 K 需 64 对齐（`kA % 64 == 0`）、permX2 允许 `[0,2,1]`、dtype 白名单增加两行 `{H4,H4,H4_SCALE,H4_SCALE,fp16/bf16}`。
     **为什么**：与 MXFP8 同类的宽松规则套用到 hifp4（hif4 无 fixed k=512/n=128 限制）。
   - 新增 `CheckHifp4ScaleShape()`：x1Scale = `[m, b, numGroup, 1]`、x2Scale = `[b, numGroup, n, 1]`、`numGroup = ceil(k/64)`；`CheckScale` 在 `isHIFP4_` 时优先走它。
     **为什么**：hifp4 scale 的 4D 布局与 MX 相同但组大小是 64（MX 是 32×2 打包），单独校验避免误用 MX 规则。
   - `CheckArgs()` 设置 `isHIFP4_`（`IsHIFP4(x1,x2,x1Scale,x2Scale)`）。
4. **`common.h`（+13）**：`HIF4_GROUP_SIZE = 64`；`IsHIFP4(x1,x2,x1Scale,x2Scale)`（4 个 desc 全非空且 dtype 匹配）。**为什么**：host 侧 hifp4 判定唯一出口（asw/advanced 两处共用）。

#### 2.4.4 def / infershape / proto / aclnn / golden

1. **`def.cpp`（+53/-36）**
   - x1/x2 的 DataType 列表各追加 2 行 `DT_HIFLOAT4`（对应 hif4 的 fp16/bf16 输出两种组合），Format/UnknownShapeFormat 同步补列。
   - x1_scale/x2_scale 列表补 `DT_HIFLOAT4_SCALE`（2 列），输出 y 补 `fp16/bf16` 两列。
   - `AddConfig("ascend960dt")`。
   **为什么**：def 是算子支持矩阵的声明源，缺列会让 hifp4 组合在图编译/校验阶段被拒。
   **格式说明**：该文件的长列表采用「列数 = 支持组合数」的对齐写法，新增列后整体重排——diff 大但每行均为「同一列表补项」，逐项含义如上。
2. **`infershape.cpp`（+15/-3）**：新增 `IsHIFP4(dtypeX1,dtypeX2)`；`CheckDtypeValid` 在 MX 判定后加 HIFP4 分支（跳过 FP8 输入检查），scale 检查加 `HIFP4_SCALE` 分支。
   **为什么**：此前 hifp4 输入会掉进 FP8 分支被误拒（「only supports FLOAT8_E4M3FN/FLOAT8_E5M2」）；这是 hifp4 图模式打通的必需修复。
3. **`proto.h`（+6/-6）**：注释补 hifloat4；`REG_OP` 的 x1/x2 `TensorType` 增加 `DT_HIFLOAT4`，x1_scale/x2_scale 增加 `DT_HIFLOAT4_SCALE`。**为什么**：GE 算子原型（图编译）需与 def 声明一致。
4. **`aclnn_transpose_quant_batch_mat_mul.cpp`（+111/-160）**
   - dtype 白名单重构为组合表 `X_SCALE_DTYPE_SUPPORT_LIST`（9 组：FP8×4、MXFP8、MXFP4、HIFP8（x1Scale 可选，两行）、HIFP4）；`CheckDtypeValid` 改为先做 `INT64→UINT64` 归一（原逻辑保留），再用 `std::equal` 匹配组合。
     **为什么**：原实现按「MX/非 MX/HIFP8」三分支各自查表，逻辑重复且 hifp4 插不进去；组合表把「scale 省略」表达为 `DT_UNDEFINED` 占位，可读且易扩展。**等价性**：旧规则（FP8:scale float；HIFP8:scale u64/int64 且 x1Scale 可空；MX:scale e8m0）全部保留。
   - 新增 `IsHIFP4(x1,x2,x1Scale,x2Scale)`（4 输入，非空 + dtype 匹配）。
   - `CheckPermValid/CheckShapeValid/CheckScaleValid/CheckScalex1Valid/CheckScalex2Valid` 全链路增加 `isHIFP4` 透传：
     - permX2 允许 `[0,2,1]`；
     - K 需 64 对齐；
     - `numGroup = ceil(k/64)`，x1Scale `[m,b,numGroup,1]`、x2Scale `[b,numGroup,n,1]`。
   - `CheckParams`：平台报错文案 "DAV_3510 or DAV_9201"。
   **评审点**：与 def/infershape/tiling 三处的 hifp4 校验规则需保持一致（形状/组大小/对齐），建议交叉核对一次。
5. **`tests/assets/tqbmm_kernel_golden.py`（+25/-5，TTK golden）**
   - `_is_mxfp8_mode` 支持 `group_size>0` 直接判 MX（golden 的 tiling 侧 group_size 参数）；额外用 4D scale 形状（最后一维 2）识别 MX 打包布局。
   - `_e8m0_to_float` 对已是浮点的输入直接返回（测试框架可能给 fp32 scale）。
   - `_kernel_compute`：hifp8 识别增加「scale 为 uint64/int64」路径（原只按 x1 dtype 含 hifloat8 判定）。
   **为什么**：让 golden 在 mx/hifp8（以及 hifp4 的 4D scale 形态）下选对参考实现，消除测试误报。**评审点**：golden 属测试资产，需与内核实现同步评审。
6. **配置资产（新增）**
   - `config/ascend960dt|960pr/transpose_quant_batch_mat_mul_binary.json`（各 3130 行）：共 31 个 bin = **16 个 FP8**（E5M2/E4M3 组合 × 布局 × 输出 fp16/bf16）+ **4 个 MXFP8** + **4 个 MXFP4** + **5 个 HIFP8** + **2 个 HIFP4**（fp16/bf16 输出）；与 kernel TPL/def 的 precision 组合一一对应。示例：
     - FP8：`..._FP8_E5M2_FP8_E5M2_FP16_FP32_FP32_FP16`
     - MXFP8：`..._FP8_E4M3FN_FP8_E4M3FN_FP32_FP8_E8M0_FP8_E8M0_FP16`
     - HIFP4：`..._HIFP4_HIFP4_FP32_HIFP4_SCALE_HIFP4_SCALE_FP16`（simplified_key `diy,2/2/2/2/2/2/42/42/0/43/43/1`）
   - `..._simplified_key.ini`（各 13 行）：`[TransposeQuantBatchMatMul] default=0`（与 TBMM 同格式）。
   - **评审点**：960pr 配置同样属于「先行加入、能力未闭环」，见 2.3.6 的说明。

---

## 第 3 章 评审关注点汇总

### 3.1 多余修改（建议拆分/回退）

| # | 位置 | 说明 |
|---|---|---|
| 1 | `cmake/third_party/ops-tensor.cmake` | fetch URL 指向个人 fork，上游前必须改回 `cann/ops-tensor`（pin 同步换上游 commit） |
| 2 | TBMM/TQBMM aclnn dtype 校验重构 | 与 960 适配无关的等价重构（ND/WEIGHTNZ 组合表），建议拆独立提交 |
| 3 | `batch_matmul_v3/qbmmv3 tiling_strategy.h` | 仅折行格式化 |
| 4 | `quant_batch_matmul_v3_base.h` | 仅补文件尾换行 |
| 5 | 960pr 的 4+2 个配置资产 | 960pr 未闭环（无 compute_units/DAV_9202 注册），建议成对补齐或先撤 |
| 6 | TQBMM 960dt 编译选项保留 `-DENABLE_CV_COMM_VIA_SSBUF=true` | 1:1 下该宏被 kernel 条件排除、实际不生效，可留可删（删更干净） |

### 3.2 格式/写法

| # | 位置 | 说明 |
|---|---|---|
| 1 | ops-tensor `sync.h:92` | 147 列超长 `#if` 条件行，建议拆行/定义独立宏 |
| 2 | `block_mmad_a8w8_mix.h` | 单目的/dual-dst 两分支的 `make_copy+with+copy` 样板重复，可提公共 |
| 3 | TQBMM `asw_tiling.cpp:259/260`（125 列）、`tqbmm.cpp:97`（129 列） | 超长行 |
| 4 | aclnn 组合表 | `std::vector<std::vector>` 可改 `static const std::array`（避免静态初始化期堆分配） |
| 5 | 正面示例 | `ResetBaseDav3510/CalL1TilingDav9201` 挂表 + 注释、`CapBaseMForDequantUb` 与 kernel 公式互引注释，建议保持这种写法 |

### 3.3 共享框架特例（需要补充说明）

| 位置 | 现状 | 建议 |
|---|---|---|
| `matmul_v3_base_tiling_advanced.h::AdjustOpTiling` | 9201 跳过 bias→baseN clamp | 补注释解释 9201 例外的原因 |
| 同上 `SetDisableL2cache` | 9201 直接返回默认 | 同上 |
| `cube_util.h::IsNpuArch3510Series` | 名字含 "3510Series" 但纳入 9201；全局生效 | 改名（如 `IsNpuArch3510Or9201`）/加注释；960pr 启用时同步 9202 |

### 3.4 fixpipe 1v1 / CV 1:1 的性能影响分析

结论：**均为正确性导向，未引入明显性能回退；唯一可量化成本是 FP8 dequant 的 baseM 收敛，且仅在 UB 预算溢出时触发。**

| 改动 | 影响面 | 性能判断 |
|---|---|---|
| 单目的 L0C→UB（1.4） | 9201/9202 FP8 MIX | 中性偏正向：1v1 硬件本就只有 1 个 AIV，dual-dst 不成立；少一半 fixpipe 描述符 |
| epilogue `CV_RATIO=1`（1.1） | 9201/9202 dequant epilogue | 中性偏正向：单核工作量不变（核数减半），去掉 sub-block `+16` 镜像 flag、跨核握手次数减半 |
| TPL `MIX_AIC_1_1`（2.4.2.2） | 9201/9202 FP8 MIX | 正向：匹配硬件 1:1，避免按 1:2 启动时的无效等待 |
| intra→ffts 同步（1.13） | 9201/9202 全部 MIX | 中性：单次同步延迟相当；9201 同步点更少 |
| **`CapBaseMForDequantUb`（2.4.3.1）** | 9201/9202 FP8 dequant | **唯一成本项**：预算溢出才降 baseM（16 步进）→ M 块数 ↑（256→160 约 1.6×）→ B L1 重载/任务数增加；`bMustHitL2=1` 时 B 多命中 L2，实际影响小于理论值。建议上板对比 256→160 前后 perf |
| `AdjustOpTiling` 跳过 clamp / `SetDisableL2cache` 早退（2.2.3） | 9201 advanced 框架 | 正向：保持更大 baseN、保持 L2 打开 |
| UB 预算断言（1.1 改动 2） | 全部 | 无运行期成本（初始化期一次比较） |

### 3.5 其它风险与待办

1. **hifp4 tensor 实现（v121）与 CMCT 实现（PR 分支）并存**：v121 现状是 TENSOR_LEVEL（本提交）；`add_tqbmm_960_hifp4_cmct`（MR !12033）改为 CMCT/BASIC_LEVEL。**两者会冲突/覆盖**，合并顺序需明确；合并 CMCT 时需要同步替换：TPL 条目（HIFP4: TENSOR→BASIC）、kernel cpp 分发、`asw_tiling` 的 `apiLevel_`。
2. **hifp4 的 scale 坐标右移（1.7/1.9）与布局假设**必须做真机数值回归（覆盖 PERM_X2=0/1、batch>1、K 非 64 对齐的尾块）。
3. **`get_scale_divisor<AType>()`（1.5）**依赖 devkit API；若编译报错需与工具链确认。
4. **CMakeLists/tiling 各处只加了 9201 未加 9202**（TLP/门控/策略/compute_units 等）：与「960pr 暂不做」一致，建议在代码注释/任务列表里显式记录这些锚点，避免 9202 启用时漏改。
5. 本次适配对应的验证建议清单：
   - FP8 MIX：多 block（每核 ≥2 block）跑通不挂死（验证 ffts 同步）；
   - FP8 dequant：baseM 收敛前后（256/160）数值一致 + perf 对比；
   - hifp8/hifp4/mxfp8/mxfp4 与 3510 输出一致性回归；
   - TBMM：960dt 各 perm/输出 dtype 组合 + weightNZ + cubeMathType 校验行为。

---

## 附：变更一览（文件 → 一句话原因）

**ops-tensor（bd79df7）**

| 文件 | 一句话 |
|---|---|
| `block_epilogue_dequant.h` | CV_RATIO=1 门控 + UB 预算兜底 |
| `block_epilogue_finalize_routing.h` | 常量下沉匿名 namespace（清理） |
| `epilogue/tile/compute.h`、`gemm/tile/compute.h`、`gemm/tile/datamove.h` | arch35 tile 头放宽到 9201 |
| `block_mmad_a8w8_mix.h` | L0C→UB 单目的（1v1） |
| `block_mmad_qbmm_mx.h` | hif4 scale 类型/数量/偏移全面参数化 |
| `block_scheduler_qbmm.h` | 4bit 对齐判定统一 |
| `kernel_qbmm_mx_without_batch.h`、`kernel_qbmm_streamk.h` | QBMM MX hif4 支持 + scale 坐标右移 |
| `kernel_tqbmm.h` | Scale 类型化 + hif4 scaleB 右移 + Sync:: 迁移 |
| `copy_gm_to_l1.h` | MTE2_NZ_PARA 门控改 `__NPU_ARCH__` |
| `pad_mx_kl1.h` | hif4 按 4bit 参与 K-L1 补齐 |
| `common_utils.h` | hif4 常量/判据/换算 helpers |
| `sync.h` | 松耦合 MIX 自动改 ffts；去 current_arch_version；镜像 flag 限 3510 |

**ops-nn（5580bae6d）**

| 文件 | 一句话 |
|---|---|
| `ops-tensor.cmake` | pin 更新（+fork URL 待还原） |
| `matmul_v3_platform_common.h` | advanced 框架纳入 9201 |
| `matmul_v3_tiling_helper.cpp` | 9201 复用 3510 的 ResetBase/CalL1Tiling 钩子 |
| `matmul_v3_base_tiling_advanced.h` | 9201 bias/L2 特例 + dtypeMap hifp4 |
| `cube_util.h` | `IsNpuArch3510Series` 纳入 9201 |
| `qbmmia_def.cpp` | 960DT 配置门限下调 + 去掉不支持的 hifp4 |
| TBMM：CMake/注册/策略/def/aclnn/json/ini | TBMM 960dt 打通（aclnn combo 重构待拆分） |
| TQBMM：CMake/TPL/cpp/kernel adv 路径/asw 高级 tiling/def/infershape/proto/aclnn/golden/json/ini | TQBMM 960dt + hifp4（tensor 实现）打通，含 UB 预算收敛与 1:1 语义 |
| `ascendc_config.json` / `ascendc_impl_build.py` | 960dt 构建开关 + hifloat4 dtype 映射 |

---

> 文档生成于 2026-10-16，对应 ops-nn `5580bae6d` / ops-tensor `bd79df7`。建议评审时配合两个提交的 `git show` 全文与第 3.4/3.5 节的验证清单执行。
