# ForeachAsin 算子性能问题分析（gitcode issue #43）

- **分析对象**：`[性能问题][ForeachAsin] ForeachAsin 算子存在性能问题(单case失败)` #43。判据为 `gpu/npu ≥ 0.185`，35 条性能用例中 **4 条单 case 不达标**：`L0_004`、`L0_029`、`L0_bound_021`、`L0_038`（附件 `单case失败用例集/结果行_ForeachAsin_geir.csv`）。
- **数据来源**：issue 附件 5 个 CSV（性能失败用例集 18.7 KB、性能用例集 275 KB、性能结果行 112 KB、单 case 失败用例集 18.7 KB、单 case 失败结果行 8.2 KB），共 **35 条**有 gpu/npu 结果；复现命令、golden、cann/ttk `20261030` 均取自 issue 正文。
- **代码基线**：`ops-nn` master（HEAD `6befb233b6`）。`foreach_asin` 的 arch35（950）kernel 自 `282cb583d6`（**CANNBot 新增 foreach 系列 950 实现**）引入后**未改动**；tiling 后续只有 `c710376161`（校验补齐/空列表对齐）、`ae63f26f8d`（GetPlatformInfoFallback）、`30da3abee9`（y shape 严格校验）三次非性能改动，`perCoreElements/needCoreNum` 计算逻辑保持不变（`foreach_asin_tiling_arch35.cpp:235-243`）。
- **分析环境限制**：本机无 NPU（无 `npu-smi`、无 `/usr/local/Ascend`、无 `/dev/davinci*`、无 `ttk`），无法现场采集 msprof。文中"实测"数据全部来自 issue 附件，"推断/模型"数据由代码 + 硬件参数 + 附件拟合得出并逐项标注，下板复采项见 §7。

---

## 0. 结论摘要（可直接贴回 issue）

1. **4 条不达标分成两类，根因完全不同，必须分别修：**

   | 类别 | 用例 | 现象 | 根因 |
   |---|---|---|---|
   | **A. 超小 tensor 列表**（3 条） | `L0_004`（107 个 1 元素 fp16）、`L0_029`（104 个 1 元素 fp32）、`L0_bound_021`（19 个 1 元素 fp32） | 数据量只有 19~107 个元素（< 0.5 KB），却要 15.3~71.8 µs；**100% 是固定开销** | tiling 用 `perCoreElements = max(1024, …)` 算核数 → `needCoreNum = ceil(total/1024)` = **1**，只下发 **1 个核**，该核再**逐 tensor 串行**发起 `VF_CALL`，每个 tensor 一次约 **0.645 µs** 的串行冷访存+启动代价 |
   | **B. 大数据量单 case**（1 条） | `L0_038`（13 个 tensor / 15,215,577 元素 bf16） | npu 227.3 µs vs 上限 202.7 µs，只差 **1.12×** | kernel 每线程每次只搬 **1 个元素**、512 线程、无循环展开 → 访存并发（MLP）只有 512/核，元素吞吐被锁死在 **67 G elem/s（1.27 elem/cycle/核）**，bf16 只跑出 **268 GB/s = HBM 的 16.8%**；而该次 GPU 跑到 1623 GB/s |

2. **小列表的定量模型（4 条 ≤256 元素的用例，R² = 1.000）：**

   ```
   npu_us = 2.68 + 0.645 × tensor个数 N
   ```

   实测：N=1→3.04 µs，N=1(420 元素)→3.33 µs，N=2→3.81 µs，N=19→15.30 µs，N=104→69.64 µs，N=107→71.83 µs。
   其中 **2.68 µs 是 kernel 启动基线**，**0.645 µs / tensor 是"逐 tensor 串行 VF + 一次冷 GM 往返"**。N=107 的 71.83 µs 里，**数据本身只需要 0.002 µs**。

3. **大数据量的定量规律（29 条 ≥4M 元素用例：fp16 9 / bf16 7 / fp32 13）：NPU 元素吞吐与 dtype 完全无关，字节带宽随位宽线性增长。**

   | dtype | 用例数 | 元素吞吐 | 实测带宽 | elem/cycle/核 | 占 1.6 TB/s |
   |---|---|---|---|---|---|
   | fp16 | 9 | 67.2 G elem/s | 268.7 GB/s | 1.27 | **16.8 %** |
   | bf16 | 7 | 67.3 G elem/s | 269.3 GB/s | 1.27 | **16.8 %** |
   | fp32 | 13 | 61.6 G elem/s | 492.9 GB/s | 1.17 | 30.8 % |

   所以瓶颈**不是 HBM 带宽**，而是"每线程单元素标量访存 + 单核 512 个未完成访存"导致的**访存延迟受限**。

4. **由此推出一个系统性风险线（对 issue 很关键）：** 2 字节 dtype 的 NPU 带宽 268 GB/s 恰好卡在阈值下沿，只要 **GPU 侧带宽 ≥ 268 / 0.185 = 1449 GB/s，该用例必然不达标**。`L0_038` 的 GPU 跑到 1623 GB/s，正是踩线的第一条；其余 **16 条通过的 2 字节用例**（2 字节用例共 18 条）GPU 带宽集中在 **575~658 GB/s**、最高仅 658 GB/s（`bound_025`），只是"还没撞线"，**不是"已经优化好"**。

5. **修复路径（仓库内均有现成范式，无需新框架）：**
   - **P1（解决 A 类 3 条）**：小列表路由——(a) 全部 tensor ≤1 元素时用 **packed-scalar**（一个 lane 负责一个 tensor，一次 VF 打完整张列表），(b) 一般小列表用 **tensor-owned**（按 tensor 而不是按元素分核，每核只发 1~几次 VF）。两者的**现成实现**就在同仓 `foreach_expm1/op_kernel/arch35/foreach_expm1_packed_scalar_simt.h` 与 `foreach_expm1_small_list_simt.h`（对应 cann/ops-nn#8335，提交 `6dd561acad`），只需放宽它的路由阈值（expm1 要求 N≥32，而 asin 的 `bound_021` 只有 N=19 也会失败）。预期 3 条 → **3.3~5.3 µs**，余量 1.8~3.2 倍。
   - **P0（解决 B 类 1 条）**：SIMT 主循环每线程 **U=4 个独立元素**（MLP 512→2048），并为小元素数保留标量尾巴。预期 `L0_038` 227 µs → **92 µs**（U=2 也够：152 µs），相对上限 202.7 µs 有 2.2 倍余量。
   - **P2（二期，根治 2 字节吞吐）**：迁到仓库已有的 **flat RegBase SIMD 框架**（`foreach_utils/op_kernel/arch35/foreach_flat_unary_regbase.h` + `foreach_unary_regbase_common.h`，`foreach_add_list` 已在用，提交 `ddbf5f943a`），MTE2→UB→Vector→MTE3 天然按 HBM 设计，`L0_038` 理论下限 38 µs。**但必须注意：flat 框架解决不了 A 类小列表**（它的 `MIN_CORE_WORK_BYTES=4096` 同样会把 107 元素钳到 1 核、且每个 2 字节 tensor 仍要一次 `DataCopyPad`），所以 P1 与 P0/P2 是正交的，不能互相替代。

6. **同族风险**：`foreach_abs/acos/atan/cos/cosh/exp/erf/erfc/log/log2/log10/log1p/neg/reciprocal/sigmoid/sign/sin/sinh/sqrt/tan/tanh/round_off_number/…` 等 **30+ 个一/二元 SIMT 算子**仍是同一模板（`THREAD_NUM=512`、单元素/线程、按总元素分核、`MIN_PER_CORE=1024` 钳核数）。issue 只报 ForeachAsin，属于该类算子的**共性问题的第二个暴露点**（#45 ForeachSign 是第一个）。建议按"公共模板整改"统一排期。

---

## 1. 判定口径与 4 条不达标用例

由附件列 `带宽折算（单case）` 恒为 **0.185** 可还原判据：

```
gpu/npu ≥ 0.185   →  通过；等价于  npu_time ≤ gpu_time × 5.405
```

附件同时给出 `带宽折算（均值）= 0.556`，但 issue 日志写明"有 gpu/npu 性能结果的用例共 35 条，未超过 200 条，不进行均值判断"，因此**只看单 case 判据**。

### 4 条不达标用例（实测值取自附件）

| 用例 | dtype | tensor 数 N | 元素数 | 单 tensor 最大 | npu µs | gpu µs | gpu/npu | 阈值 | 达标上限 µs | 需提速 | 类别 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `ForeachAsin_L0_004` | fp16 | 107 | 107 | 1 | 71.83 | 2.00 | 0.028 | 0.185 | 10.8 | **6.64×** | A |
| `ForeachAsin_L0_029` | fp32 | 104 | 104 | 1 | 69.64 | 1.78 | 0.026 | 0.185 | 9.6 | **7.24×** | A |
| `ForeachAsin_L0_bound_021` | fp32 | 19 | 19 | 1 | 15.30 | 1.54 | 0.101 | 0.185 | 8.3 | **1.84×** | A |
| `ForeachAsin_L0_038` | bf16 | 13 | 15,215,577 | 8,683,626 | 227.31 | 37.50 | 0.165 | 0.185 | 202.7 | **1.12×** | B |

> 三条 A 类用例的共同特征：**每个 tensor 都恰好 1 个元素**（`()` 0 维标量 tensor），总数据量 19~107 个元素，数据搬运时间可忽略；耗时全部来自"tensor 个数 × 固定单价"。附件中另外 3 条 N≤2 的用例（`bound_019`/`bound_017`/`empty_015`）因为 N 太小、总价 < 8 µs 而侥幸通过，是同一问题的"未越界样本"。
>
> 平台列（核数 32 / 频率 1650 MHz / 带宽 1.6 TB/s / 算力 486T）与 **Ascend950PR（DAV_3510）** 规格一致；该列为平台属性，**不代表实际下发 blockDim**。

---

## 2. 数据证据

### 2.1 大数据量：元素吞吐与 dtype 无关 → 瓶颈在"每元素一次标量访存"

取 4M 元素以上的用例按 dtype 分组（排除启动开销干扰）：

| dtype | 每元素读写 | 实测带宽 | **元素吞吐** | 元素/cycle/核 | 占 1.6 TB/s | 用例数 |
|---|---|---|---|---|---|---|
| fp16 | 4 B | 268.7 GB/s | **67.2 G/s** | 1.27 | 16.8 % | 9 |
| bf16 | 4 B | 269.3 GB/s | **67.3 G/s** | 1.27 | 16.8 % | 7 |
| fp32 | 8 B | 492.9 GB/s | **61.6 G/s** | 1.17 | 30.8 % | 13 |

**读法：** 三种 dtype 的元素吞吐几乎相同（61.6~67.3 G elem/s，离散度 <10%），字节带宽却按位宽 1:2 拉开。若是 **HBM 带宽受限**，应当看到"各 dtype 带宽都接近 1.6 TB/s、元素吞吐按位宽反比差 2 倍"；若是 **DCache 半行放大受限**，应看到"各 dtype 带宽落在同一量级"。两者都没有出现，说明瓶颈在**指令/延迟侧**：每个元素都要独立地付一次地址计算、一次 load、一次 store，而每线程只有 1 个未完成访存。

**延迟模型（与实测吻合）：**
- 单核并发元素数 = `THREAD_NUM(512) × 每线程未完成元素数(1)` = **512**；
- 实测 1.27 elem/cycle/核 ⇒ 隐含平均访存延迟 ≈ `512 / 1.27 ≈ 403 cycle ≈ 244 ns`（HBM 典型量级）；
- 950PR 每核 HBM 份额 = 1.6 TB/s ÷ 32 = 50 GB/s ≈ 30 B/cycle/核，而当前只用到 `1.27 × 4 B ≈ 5.1 B/cycle/核`（约 **17%**）。

→ 结论：**latency-bound，且 MLP 严重不足**。把每核并发元素数从 512 提到 2048~4096，即可近似线性提升，直到撞上 HBM 或指令吞吐上限。

### 2.2 小数据量：npu = 2.68 + 0.645 × N（R² = 1.000）

| N（tensor 数） | 总元素 | 实测 npu µs | npu/N µs |
|---|---|---|---|
| 1（`bound_019`） | 1 | 3.04 | 3.04（含启动） |
| 1（`bound_017`） | 420 | 3.33 | 3.33（含启动） |
| 2（`empty_015`） | 675 | 3.81 | 1.91（含启动） |
| 19（`bound_021`） | 19 | 15.30 | 0.806 |
| 104（`L0_029`） | 104 | 69.64 | 0.670 |
| 107（`L0_004`） | 107 | 71.83 | 0.671 |

对其中 4 条 ≤256 元素的用例（N = 1 / 19 / 104 / 107）拟合：`npu = 2.68 + 0.645 N`（R² = 1.000），残差 ≤ 0.36 µs；把另外两条"小但非标量"的用例（N=1/420 元素 → 3.33 µs、N=2/675 元素 → 3.81 µs，模型值 3.33 / 3.97 µs）一并代入也吻合。把该模型回代全部 35 条用例（数据项按 §2.1 的元素速率计），最大偏差 **±20%**、绝大多数在 ±8% 以内，说明"启动 + 每 tensor 固定单价 + 元素吞吐"这一分解成立。

**0.645 µs / tensor 的构成（推断，需 msprof 确认）：**
1. 一次 `VF_CALL`（512 线程 = 16 warp）的启动/排空成本；
2. 一次**冷 GM 读**（该 tensor 只有 1 个元素，必然 miss）≈ 244 ns，且它与下一次 VF 之间**完全串行**；
3. 一次 `ListTensorDesc::GetDataPtr` 的指针查表（首 tensor 冷、后续多命中 DCache）。

**关键点：**这 0.645 µs 是**串行依赖链**（指针查表 → 数据 load → store → 下一 tensor），不是纯发射开销。所以只要把多个 tensor 放进**同一次 VF**（各 lane 各管一个 tensor），这些冷访存就会**并发**发生，单价立刻塌缩成"一次延迟"，这正是 `foreach_expm1` packed-scalar 路由的收益来源。

### 2.3 2 字节 dtype 的"风险线"：GPU 带宽 ≥ 1449 GB/s 必挂

```
NPU 2B 带宽 268 GB/s ÷ 阈值 0.185 = 1449 GB/s
```

即：**任何 fp16/bf16 用例，只要 GPU 侧跑到 1449 GB/s 以上，NPU 必然不达标**——与 tensor 数、元素分布无关。
`L0_038` 的 GPU 实测 **1623 GB/s**（61 MB / 37.5 µs），正好越过这条线；其余 2 字节用例 GPU 带宽在 575~658 GB/s，离风险线还有 2.2 倍空间。**所以 31 条"达标"里有 28 条 2 字节用例只是采样运气好，一旦 GPU 基线提升（或换了 GPU 实现）就会集体翻红。**

对照 fp32：493 GB/s = 30.8% HBM > 18.5%，永久余量 1.66 倍，即使 GPU 跑满也不会挂。**这就是为什么 4 条失败里只有 1 条是带宽类，且恰好是 bf16。**

### 2.4 与 GPU 的差距来源

GPU 侧典型实现是 `multi_tensor_apply` 单 kernel + 每线程 16B 向量化 load/store，2 字节 dtype 能跑到 600 GB/s（多数用例）~1.6 TB/s（`L0_038`，接近其 HBM 上限）。NPU 侧的差距**不是"硬件带宽 1.6 vs 2.4 TB/s"**，而是 **NPU 只跑出自身 16.8% 的带宽**。

---

## 3. 代码走查

### 3.1 路径确认（950 走 arch35 SIMT）

`foreach_asin/op_kernel/CMakeLists.txt`：

```cmake
add_kernel_sources(COMPUTE_UNITS ascend910b ascend910_93 kirinx90 kirin9030)   # → op_kernel/foreach_asin.cpp（arch22，ND + Vector）
add_kernel_sources(KERNEL_SRC arch35/foreach_asin.cpp COMPUTE_UNITS ascend950 ascend350)  # → arch35，SIMT
```

host 侧同理（`op_host/CMakeLists.txt`：`ascend950/ascend350 → arch35`）。因此 950PR 上跑的是后文分析的 SIMT kernel；`op_kernel/foreach_asin.cpp` 的 `ForeachTriangle + Asin<half,false>`（MTE2→UB→Vector→MTE3）是 910B 路径，与本问题无关，但它是**现成的正确范式参考**（说明 asin 在 Vector 侧本来就有实现）。

### 3.2 缺陷一：`needCoreNum` 被 `MIN_PER_CORE_ELEMENTS` 钳到 1（A 类根因）

`op_host/arch35/foreach_asin_tiling_arch35.cpp:236-243`：

```cpp
if (tilingData->totalElements == 0) {
    tilingData->perCoreElements = MIN_PER_CORE_ELEMENTS;   // 1024
    tilingData->needCoreNum = 1;
} else {
    tilingData->perCoreElements = std::max(MIN_PER_CORE_ELEMENTS,
                                           (tilingData->totalElements + maxCoreNum - 1) / maxCoreNum);
    tilingData->perCoreElements = ((tilingData->perCoreElements + ALIGN_SIZE - 1) / ALIGN_SIZE) * ALIGN_SIZE;
    tilingData->needCoreNum = (tilingData->totalElements + tilingData->perCoreElements - 1) / tilingData->perCoreElements;
}
```

按公式复算 3 条 A 类用例的**实际下发 blockDim**：

| 用例 | totalElements | perCoreElements | **needCoreNum（=blockDim）** | 每核串行 VF 次数 |
|---|---|---|---|---|
| `L0_004` | 107 | 1024 | **1 / 32** | 107 |
| `L0_029` | 104 | 1024 | **1 / 32** | 104 |
| `L0_bound_021` | 19 | 1024 | **1 / 32** | 19 |

也就是说：**32 个核里有 31 个根本没被启动，全部 tensor 挤在 1 个核上串行处理。** tiling 的切分维度是"扁平元素空间"，而这类列表的并行度根本不在元素空间，而在 **tensor 空间**——这是设计层面的错配。

### 3.3 缺陷二：逐 tensor 串行 `VF_CALL`（A 类放大器）

`foreach_asin_simt.h:96-121`：

```cpp
for (int32_t t = 0; t < tilingData->tensorNum; t++) {
    int64_t tensorStart = tilingData->tensorCumulativeOffset[t];
    int64_t tensorEnd   = tilingData->tensorCumulativeOffset[t + 1];
    int64_t segStart = (coreStart > tensorStart) ? coreStart : tensorStart;
    int64_t segEnd   = (coreEnd   < tensorEnd)   ? coreEnd   : tensorEnd;
    if (segStart >= segEnd) { continue; }                 // 空 tensor / 无交集 → 跳过
    __gm__ T* xAddr = xList.GetDataPtr<T>(t);              // 指针查表（GM）
    __gm__ T* yAddr = yList.GetDataPtr<T>(t);
    Simt::VF_CALL<ForeachAsinSimtKernel<T>>(Simt::Dim3(THREAD_NUM), localStart, localEnd, xAddr, yAddr);
}
```

- 每个有数据的 tensor 一次 `VF_CALL`，**严格串行**；
- tensor 之间没有任何并行：即使 blockDim 给到 32，只要 `perCoreElements=1024`，第 0 号核就覆盖了全部元素，其余核 `continue` 空转；
- 每次 VF 内 512 线程只有 `localEnd-localStart` 个线程有活干，1 元素 tensor 时 **511/512 线程空转**。

### 3.4 缺陷三：单元素标量访存 + 无展开 + 64 位索引（B 类根因）

`foreach_asin_simt.h:31, 64-70`：

```cpp
constexpr uint32_t THREAD_NUM = 512;
for (int64_t i = localStart + static_cast<int64_t>(Simt::GetThreadIdx()); i < localEnd;
     i += static_cast<int64_t>(Simt::GetThreadNum())) {
    T val = xAddr[i];                       // 每线程每次 1 个 2/4B 标量 load
    yAddr[i] = ComputeAsin<T>(val);         // 1 个标量 store
}
```

1. **MLP = 512/核**：循环体内只有 1 个未完成 load，无展开、无预取，16 warp/核覆盖不了 ~400 cycle 的 GM 延迟；
2. **64 位索引**：`int64_t` 的比较/加法都是双字指令，寄存器压力大——同族 `foreach_neg`/`foreach_sub_scalar` 虽然敢设 1024 线程，但同样是 `uint64_t` 索引；`foreach_asin` 只设 512，说明线程数是被"每线程的寄存器占用"卡的。改成 32 位索引后才有余量评估上 1024 线程；
3. **2 字节 dtype 半行访问**：一个 warp 32 lane × 2 B = **64 B**，只覆盖 DCache 128 B line 的一半，相邻 warp 是否恰好拼成整行取决于调度；
4. **类型提升额外开销**：fp16/bf16 每元素都要 `__half2float/__bfloat162float → asinf → 回转`，3 次转换指令。

### 3.5 已正确处理、不需要改的部分

- **空列表 / 全空 tensor**：`tensorNum == 0` 走了独立分支（`foreach_asin_tiling_arch35.cpp:199-213`，`needCoreNum=1`，kernel 立即 return）；`totalElements == 0` 且 `tensorNum>0` 时 `perCoreElements=1024`、`needCoreNum=1`，kernel 在 `coreStart >= totalElements` 处 return，**不发起任何 VF**。附件里 `empty_013`（117 tensor/116 非空）、`empty_014`（16 tensor/15 非空）都正常通过，说明空 tensor 的跳过逻辑（`segStart >= segEnd → continue`）是正确的。
- **统一 tiling（按总元素分核 + `tensorCumulativeOffset` 前缀和）**：这一点比 #45 ForeachSign 的"按最大 tensor 分核"先进，已经避免了"最大 tensor 决定核数"的塌缩；**A 类的核数塌缩是 `MIN_PER_CORE_ELEMENTS` 的下限造成的，与 #45 的成因不同**。
- **tiling key**：只按 dtype 分 3 支（FP32/FP16/BF16），没有调度模式维度，因此新增小列表路由需要扩 tiling key（见 §5 风险项）。

---

## 4. 不达标用例逐条定量

| 用例 | 主导瓶颈 | 现状 | 上限 | 数据本身需要 | 固定开销 | 单靠 P1（小列表路由） | 单靠 P0（MLP=4） | P0+P1 |
|---|---|---|---|---|---|---|---|---|
| `L0_004` fp16 107×1 | tensor 数 × 串行 VF | 71.83 µs | 10.8 | 0.002 µs | **71.8 µs（100%）** | **packed：3.3 µs ✅** / tensor-owned：5.3 µs ✅ | 71.8 µs ❌ | **3.3~5.3 µs ✅** |
| `L0_029` fp32 104×1 | 同上 | 69.64 µs | 9.6 | 0.002 µs | **69.6 µs（100%）** | **packed：3.3 µs ✅** / tensor-owned：5.3 µs ✅ | 69.6 µs ❌ | **3.3~5.3 µs ✅** |
| `bound_021` fp32 19×1 | 同上 | 15.30 µs | 8.3 | 0.0003 µs | **15.3 µs（100%）** | packed/tensor-owned：**3.3 µs ✅** | 15.3 µs ❌ | **3.3 µs ✅** |
| `L0_038` bf16 15.2M/13 | 元素吞吐（268 GB/s） | 227.31 µs | 202.7 | 226 µs @67 G/s（HBM 下限 38 µs） | 1.3 µs（0.6%） | ~227 µs ❌ | U=2：**152 µs ✅** / U=4：**92 µs ✅** | **92 µs ✅** |

> P1 预测口径：`2.68 µs 启动 + ceil(N/32) × 0.645 µs`（tensor-owned：每核 `ceil(N/32)` 次串行 VF；packed：整表一次 VF，单价塌缩为 1 次冷延迟 + 1 次启动）。
> P0 预测口径：`2.68 + 0.645N + total/(67.3 G × eff(U))`，`eff(2)=1.6, eff(4)=2.8`（按 60% 的线性放大效率保守取值）；`L0_038` 达标只需元素速率 **≥ 79.4 G/s（1.18×）**，U=2 就有 1.33 倍余量，U=4 有 2.2 倍余量，HBM 理论下限 38 µs。

---

## 5. 优化方案

### 5.1 P1（必做，解决 A 类 3 条）：小列表路由

**这组改动不是新设计，而是把同仓 `foreach_expm1` 的三路由方案移植并放宽阈值。** 参考实现：
- `foreach/foreach_expm1/op_kernel/arch35/foreach_expm1_packed_scalar_simt.h`（85 行，整表一次 VF，lane↔tensor）
- `foreach/foreach_expm1/op_kernel/arch35/foreach_expm1_small_list_simt.h`（95 行，核↔tensor，每核 1~几次 VF）
- `foreach/foreach_expm1/op_host/arch35/foreach_expm1_tiling_arch35.cpp`（路由条件与 blockDim）
- 来源 commit `6dd561acad`（`fix/foreach-expm1-a5-issues`，关联 cann/ops-nn#8335，2026-11-09 合入）

**路由设计（建议直接采用，并对 asin 放宽 expm1 的 N 下限）：**

```cpp
// tiling（foreach_asin_tiling_arch35.cpp，替换 §3.2 的第 5 步）
constexpr int64_t SMALL_LIST_ELEMENTS = 65536;   // 小列表元素上限，可按实测调整
constexpr uint32_t PACKED_THREADS     = 32;      // 与 expm1 对齐；也可用 128/256

int64_t nonempty = 0; bool scalarList = true;
for (int32_t i = 0; i < tensorNum; i++) {
    int64_t n = tilingData->tensorCumulativeOffset[i+1] - tilingData->tensorCumulativeOffset[i];
    nonempty += (n > 0); scalarList = scalarList && (n <= 1);
}

if (totalElements == 0) {                       // 全空：保持现状
    perCoreElements = MIN_PER_CORE_ELEMENTS; needCoreNum = 1;            key = DTYPE;
} else if (scalarList) {                        // 路由①：全是标量 tensor（107×1 这条线）
    needCoreNum = std::min<int64_t>(maxCoreNum, CeilDiv(nonempty, PACKED_THREADS));
    key = PACKED_DTYPE;                          // 注意去掉 expm1 的 tensorNum>=32 限制
} else if (totalElements <= SMALL_LIST_ELEMENTS) {  // 路由②：一般小列表（bound_021 这类）
    needCoreNum = std::min<int64_t>(maxCoreNum, nonempty);
    key = SMALL_DTYPE;
} else {                                        // 大列表：现状 + P0
    perCoreElements = align32(std::max(MIN_PER_CORE_ELEMENTS, CeilDiv(totalElements, maxCoreNum)));
    needCoreNum = CeilDiv(totalElements, perCoreElements);
    key = DTYPE;
}
context->SetBlockDim(needCoreNum);
```

**kernel（新增两个 Process 分支，当前 `foreach_asin_simt.h:73-125` 的 `Process` 保留为大数据分支）：**

```cpp
// 路由①：packed-scalar。一个 lane 负责一个 1 元素 tensor，整表一次 VF。
template <typename T>
__simt_callee__ inline __gm__ T* SimtGetTensorAddr(GM_ADDR list, int64_t idx)  // 同 expm1: 指针数组在 GM
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(list);
    __gm__ uint64_t* ptr = dataAddr + (*dataAddr >> 3);
    return reinterpret_cast<__gm__ T*>(*(ptr + idx));
}

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(PACKED_THREADS) inline void PackedScalarKernel(
    int32_t firstTensor, int32_t tensorCount, GM_ADDR xList, GM_ADDR yList)
{
    int32_t t = firstTensor + static_cast<int32_t>(Simt::GetThreadIdx());
    if (t < tensorCount) {
        __gm__ T* x = SimtGetTensorAddr<T>(xList, t);
        __gm__ T* y = SimtGetTensorAddr<T>(yList, t);
        y[0] = ComputeAsin<T>(x[0]);     // 每个 lane 只处理自己那一个 1 元素 tensor
    }
}

// 路由②：tensor-owned。核 t 负责 tensor 集合 {t, t+blockDim, ...}，每 tensor 1 次 VF。
for (int32_t t = GetBlockIdx(); t < tilingData->tensorNum; t += GetBlockNum()) {
    int64_t n = tilingData->tensorCumulativeOffset[t + 1] - tilingData->tensorCumulativeOffset[t];
    if (n <= 0) { continue; }
    VF_CALL<ForeachAsinSimtKernel<T>>(Dim3(THREAD_NUM), 0, n,
                                      xList.GetDataPtr<T>(t), yList.GetDataPtr<T>(t));
}
```

要点：
- **路由①的收益来源是"并发"**：107 个 tensor 的指针查表 + 数据 load 分布到 107 个 lane 上，一次性并发发出，成本 = 1 次启动 + 1 次延迟 ≈ 3.3 µs，与 N 基本无关；
- **路由②按 tensor 分核**，核数与 `nonempty` 挂钩，不再被 `MIN_PER_CORE_ELEMENTS` 钳到 1；每核只碰 `ceil(N/32)` 个 tensor，串行 VF 次数从 107 降到 4；
- 两个路由都保留"空 tensor 跳过"，不回退 §3.5 的正确行为；
- **阈值不能照抄 expm1**：expm1 的 packed 路由要求 `tensorNum ≥ 32`，而 `bound_021` 只有 19 个 tensor、上限 8.3 µs 也必须达标（1 核 19 次 VF = 15.3 µs）。asin 侧应把 packed 路由的 N 下限去掉（只要 `nonempty == totalElements` 且全为 1 元素即可），或让路由②覆盖 N<32 的情形。

**风险：**
- **tiling key 从 2 bit 扩到 ≥3 bit**：`foreach_asin_tiling_key.h` 目前是 `ASCENDC_TPL_UINT_DECL(dtype, 2, …)` 仅 3 个取值；新增 SMALL/PACKED 共 6 个值需改成 `(schMode, 12, …)`（参考 expm1 的写法），并同步 `ASCENDC_TPL_SEL`；
- **UT 会变**：`tests/ut/op_host/arch35/test_foreach_asin_tiling.cpp:88/146/204` 断言 `tilingKey == GET_TPL_TILING_KEY(FOREACH_ASIN_TPL_DTYPE_*)`，小 shape 用例会落到新 key → 必须补 UT（建议加"107 个 `()` tensor"、"19 个 `()` tensor"、"混合 1/大 shape"三类期望：blockDim 与 key）；
- **`PackedScalarKernel` 的地址取值必须先校空 tensor**：路由①已保证 `nonempty == tensorNum`，否则 lane 会拿到非法地址；若列表是"1 元素 + 空 tensor"混合，应落到路由②；
- `GetDataPtr` 换成裸指针查表后，需回归 `256 tensor 上限` 与 `tensorNum` 截断行为。

### 5.2 P0（必做，解决 B 类 `L0_038`）：SIMT 主循环提升 MLP

**改动 1：每线程 U=4 个相互独立的元素（推荐"跨步 4 块"，每块内部 warp 访问仍连续、不打散合并访存）：**

```cpp
constexpr uint32_t THREAD_NUM = 512;
constexpr uint32_t UNROLL     = 4;

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void ForeachAsinSimtKernel(
    int64_t localStart, int64_t localEnd, __gm__ T* xAddr, __gm__ T* yAddr)
{
    const int64_t tid  = localStart + static_cast<int64_t>(Simt::GetThreadIdx());
    const int64_t step = static_cast<int64_t>(Simt::GetThreadNum());
    const int64_t tail = localEnd - 3 * step;            // 不足 4 块时 tail 为负，主循环自然不进入
    int64_t i = tid;
    for (; i < tail; i += UNROLL * step) {
        T v0 = xAddr[i];  T v1 = xAddr[i + step];
        T v2 = xAddr[i + 2*step];  T v3 = xAddr[i + 3*step];     // 4 个独立 load 先发
        yAddr[i] = ComputeAsin<T>(v0);  yAddr[i + step] = ComputeAsin<T>(v1);
        yAddr[i + 2*step] = ComputeAsin<T>(v2);  yAddr[i + 3*step] = ComputeAsin<T>(v3);
    }
    for (; i < localEnd; i += step) {                        // 尾部标量，无分支发散
        T val = xAddr[i];  yAddr[i] = ComputeAsin<T>(val);
    }
}
```

要点：
- 4 条 load 地址无依赖，编译器可并行发射，**每核未完成访存 512 → 2048**，对 244 ns 延迟即可把元素吞吐抬到 ~4 elem/cycle/核（≈200 G elem/s）；
- 用 `i + k*step` 的跨步块（而非"每线程连续 4 元素"），保证**每条 load 指令的 32 lane 仍然连续**，不会退化成 4 元素步长的散访存；
- 越界判断放在尾部标量循环，主循环无分支发散；
- 语义不变（含 NaN/±1 边界，`asinf` 调用路径不变），**不涉及精度**。

**改动 2（可叠加，风险中等）：32 位索引。** `elemCount ≤ INT32_MAX` 时用 `int32_t` 索引（模板化 `IDX_T`），可省掉双字地址运算；配合 `THREAD_NUM=1024` 可把并发再翻倍（`1024×4=4096`）。需实测确认无寄存器 spill；若 spill 就退回 `512×UNROLL=4`（并发同为 2048）。

**预期**：`L0_038` 227 µs → **92 µs**（U=4）/ **152 µs**（U=2），相对上限 202.7 µs 余量 2.2 倍 / 1.33 倍。
**风险**：寄存器压力（4 个 T 值 + 4 个地址 + fp16 提升到 float 的临时值）；建议先 U=2 上线观察，再 U=4。

### 5.3 P2（二期，根治 2 字节吞吐）：迁到 flat RegBase SIMD 框架

仓库里已有一套**按 HBM 带宽设计**的 TensorList 传输框架，`foreach_add_list` 已完全迁过去（提交 `ddbf5f943a` "ForeachAddList性能优化"）：

- `foreach_utils/op_host/foreach_flat_regbase_tiling.h`：扁平元素空间 + 每核 `tensorStart/End` + `tensorStartOffset/EndOffset` + UB tile 大小（`tileElems`）；
- `foreach_utils/op_kernel/arch35/foreach_flat_unary_regbase.h`：`FlatUnaryKernel` = 双缓冲 `TQue` + `DataCopyPad` 搬运 + 只接收 `LocalTensor` 的 `ComputePolicy`；
- `foreach_utils/op_kernel/arch35/foreach_unary_regbase_common.h`：`UnaryApplyKernel<T, Tiling, Operation>`（注释明确"shared by the Ascend950 Foreach unary operators"，但目前**零调用方**，属于已铺好未启用的地基）。

迁 asin 只需提供一个 `AsinOperation::Apply<T>(RegTensor&, RegTensor&, MaskReg)` 策略 + 用 `ForeachFlatRegbaseTiling::Build<1>` + `ForeachFlatRegbaseValidation::ValidateHomogeneous<1>`（`foreach_cos/log10/sinh/reciprocal/pow_scalar` 已引入该 validator）。

**必须先确认的可行性项**：仓库里没有任何 `Reg::Asin` 的用法（`Asin<T,false>` 只出现在 arch22 的 Vector 路径），因此 regbase 侧是否有 asin 向量指令/内建**需要查 CANN 头文件确认**；若没有，要么自写多项式近似（需与 golden 对齐精度），要么这条路线降级为"P0 的 SIMT 展开方案长期保留"。

**注意（重要）**：flat 框架**只解决 B 类，不解决 A 类**——
- 它的 `MIN_CORE_WORK_BYTES = 4096`（`foreach_flat_regbase_tiling.h:31`）同样会把 107 元素钳到 1 核（`coreCount = ceil(107 / 2048) = 1`）；
- 它的 dispatcher 仍然**每 tensor 一次 `DataCopyPad`**，2 字节 tensor 每次 DMA 仍有独立的 issue + EnQue/DeQue 同步成本，107 次堆叠大概率仍在 20 µs 量级。
所以 **A 类必须走 §5.1 的 packed/tensor-owned 路由**，不能指望换框架自动解决。

### 5.4 方案对比

| 方案 | 改动面 | 预期 `L0_004/029` | 预期 `bound_021` | 预期 `L0_038` | 风险 | 建议 |
|---|---|---|---|---|---|---|
| **P1 packed-scalar** | kernel +h、tiling 路由、tiling key | **3.3 µs ✅（3.2×余量）** | **3.3 µs ✅** | 不变 | 中（key 扩展/UT） | **立即做** |
| P1 tensor-owned | 同上（少一次 key） | 5.3 µs ✅（1.8×） | 3.3 µs ✅ | 不变 | 低 | 与 packed 同时做（覆盖混合小列表） |
| **P0 U=4 展开** | 1 个 kernel 函数 | 不变 | 不变 | **92 µs ✅（2.2×）** | 低（寄存器） | **立即做** |
| P0+ 32 位索引/1024 线程 | kernel + 少量 tiling | 不变 | 不变 | 70~90 µs ✅ | 中（spill） | 观察后做 |
| P2 flat RegBase | 新 tiling/kernel/构建路由 | 不变（需 P1 兜底） | 不变 | **~38~50 µs ✅** | 高（asin 向量实现待确认） | 二期 |

### 5.5 同族影响（建议同步排期）

同一"单元素/线程 + 512 线程 + `MIN_PER_CORE=1024` 分核 + 逐 tensor VF"模板的算子，至少包括：

```
foreach_abs  foreach_acos  foreach_atan  foreach_cos   foreach_cosh  foreach_erf   foreach_erfc
foreach_exp  foreach_log   foreach_log2  foreach_log10 foreach_log1p foreach_neg   foreach_reciprocal
foreach_sigmoid foreach_sign foreach_sin foreach_sinh  foreach_sqrt foreach_tan   foreach_tanh
foreach_round_off_number foreach_pow_list foreach_mul_list foreach_maximum_list foreach_minimum_list …
```

- 其中 `foreach_expm1` 已按 #8335 落地三路由（可作为唯一参考模板）；
- `foreach_cos/log10/sinh/reciprocal/pow_scalar` 已引入 flat validator，但 kernel 仍是旧 SIMT 模板；
- **建议做法**：把 `packed-scalar / small-list / big-list` 三路由抽成 **`foreach_utils` 的公共 SIMT runner**（每个算子只传 `Compute` 策略），避免 30 个算子逐个复制。否则 CI 会按 #45 → #43 的顺序逐个报出来。

---

## 6. 预期收益汇总（按模型推算，需上板确认）

| 用例 | 现状 npu | 上限 | P0+P1 预期 | 预期 gpu/npu | 结论 |
|---|---|---|---|---|---|
| `L0_004` fp16 107×1 | 71.83 µs | 10.8 | **3.3 µs（packed）/ 5.3 µs（tensor-owned）** | 0.61 / 0.38 | 达标，余量 2~3.2× |
| `L0_029` fp32 104×1 | 69.64 µs | 9.6 | **3.3 µs / 5.3 µs** | 0.54 / 0.34 | 达标，余量 1.8~2.9× |
| `bound_021` fp32 19×1 | 15.30 µs | 8.3 | **3.3 µs** | 0.47 | 达标，余量 2.5× |
| `L0_038` bf16 15.2M/13 | 227.31 µs | 202.7 | **92 µs（U=4）/ 152 µs（U=2）** | 0.41 / 0.25 | 达标，余量 1.33~2.2× |

同时应复核 **31 条已通过用例不回退**，重点关注 2 字节大用例（它们当前 `gpu/npu` 0.40~0.46，一旦 P0 让带宽从 268 → 660 GB/s，`gpu/npu` 会升到 1.0 以上，等于把 §2.3 的风险线从 1449 GB/s 推到 3500+ GB/s，彻底解除系统性风险）。

**收益的二次效应**：P0 不只是为了过 `L0_038`（它只差 1.12×）。**2.5 倍的带宽提升（268 → ~660 GB/s）会把"风险线"从 GPU 1449 GB/s 抬到 3500 GB/s 以上，等于一次性关掉这一类“GPU 一快就红”的隐患**——这是比单条用例更重要的收益。

---

## 7. 验证计划（需在有 NPU 的环境执行）

本环境无 NPU/CANN，以下为待执行项：

1. **定向复现**（baseline 与优化后各跑 3 次，取中位数）：

   ```bash
   python3 -m ttk geir -i 失败用例集_ForeachAsin_geir_性能失败.csv \
     --plugin /home/CI/golden/ForeachAsin/ --device-whitelist=0 -c --xpu-perf --dl=1 \
     -t ForeachAsin_L0_004
   # L0_029 / L0_bound_021 / L0_038 同理；全量：
   python3 -m ttk geir -i 性能用例集_ForeachAsin_geir.csv \
     --plugin /home/CI/golden/ForeachAsin/ --device-whitelist=0 -c --xpu-perf --dl=1
   ```

2. **profiling 定位（确认两条根因假设）**：`msprof` 采集 `L0_004` 与 `L0_038`：
   - `L0_004`：确认 **blockDim = 1**（`op_summary` 的 block dim 列）+ kernel duration ≈ 72 µs；应能直接看到"核数 1、耗时随 tensor 数线性"；
   - 若发现 71.8 µs 里有显著 **host 侧**（aclnn TensorList 构建/校验）时间，则 P1 之后还需评估 host 成本（本报告未展开，属二级问题）；
   - `L0_038`：确认 AI Core 侧为主，采样 warp stall reason（预期 `long scoreboard / memory latency` 为主）；P0 后应观察到 stall 下降、MMA/MTE 吞吐上升、带宽 268 → 600+ GB/s。

3. **单元/系统测试**：
   - `tests/ut/op_host/arch35/test_foreach_asin_tiling.cpp`：新增 3 类用例期望（107×`()` → packed key，blockDim = ceil(107/32) = 4；19×`()` → packed key 且 blockDim = 1（19 < 32），或走 small 路由时 blockDim = 19；混合大小列表 → small key），并把现有 `tilingKey` 断言按新 key 表更新；
   - `tests/ut/op_host/arch22/test_foreach_asin_tiling.cpp`（910B 路径不应受影响，回归确认）；
   - `tests/st/aclnnForeachAsin` + `tests/ut/op_kernel/test_foreach_asin.cpp`：覆盖 0 元素 tensor、`()` 标量、混合 shape、256 tensor 上限、NaN/±1 边界。

4. **验收标准**：4 条单 case 达标（`gpu/npu ≥ 0.185`）+ 35 条性能集无回退 + UT/ST 全绿 + 910B 路径无变化。

---

## 8. 附录：35 条性能用例全量数据

> 数据来源：`性能结果行_ForeachAsin.csv`、`单case失败结果行_ForeachAsin.csv`（issue 附件），按 npu 耗时升序。用例名省略 `ForeachAsin_` 前缀。NPU/GPU 带宽按 `元素数 × 2 × sizeof(dtype) / 时间` 计算（读写各一次）。


| 用例 | dtype | N | 元素数 | 单 tensor 最大 | npu µs | gpu µs | NPU 元素速率 G/s | NPU 带宽 GB/s | GPU 带宽 GB/s | gpu/npu | 判定 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bound_019 | float32 | 1 | 1 | 1 | 3.04 | 1.48 | 0.0 | 0.0 | 0.0 | 0.488 | 达标 |
| bound_017 | float16 | 1 | 420 | 420 | 3.33 | 1.38 | 0.1 | 0.5 | 1.2 | 0.414 | 达标 |
| empty_015 | float32 | 2 | 675 | 675 | 3.81 | 1.55 | 0.2 | 1.4 | 3.5 | 0.407 | 达标 |
| bound_021 | float32 | 19 | 19 | 1 | 15.30 | 1.54 | 0.0 | 0.0 | 0.1 | 0.101 | **不达标** |
| 029 | float32 | 104 | 104 | 1 | 69.64 | 1.78 | 0.0 | 0.0 | 0.5 | 0.026 | **不达标** |
| 004 | float16 | 107 | 107 | 1 | 71.83 | 2.00 | 0.0 | 0.0 | 0.2 | 0.028 | **不达标** |
| 038 | bfloat16 | 13 | 15,215,577 | 8,683,626 | 227.31 | 37.50 | 66.9 | 267.7 | 1623.0 | 0.165 | **不达标** |
| bound_018 | float32 | 1 | 21,288,960 | 21,288,960 | 326.79 | 269.00 | 65.1 | 521.2 | 633.1 | 0.823 | 达标 |
| 032 | float32 | 21 | 23,768,457 | 6,222,744 | 376.90 | 307.00 | 63.1 | 504.5 | 619.4 | 0.815 | 达标 |
| 028 | float32 | 116 | 25,761,100 | 1,874,161 | 414.08 | 364.00 | 62.2 | 497.7 | 566.2 | 0.879 | 达标 |
| bound_022 | float32 | 93 | 28,984,556 | 2,560,000 | 466.95 | 387.00 | 62.1 | 496.6 | 599.2 | 0.829 | 达标 |
| 026 | float32 | 42 | 29,880,135 | 5,153,632 | 478.13 | 380.00 | 62.5 | 499.9 | 629.1 | 0.795 | 达标 |
| bound_020 | float32 | 128 | 33,236,744 | 1,874,880 | 534.58 | 440.00 | 62.2 | 497.4 | 604.3 | 0.823 | 达标 |
| 007 | float16 | 86 | 37,134,472 | 5,545,233 | 552.90 | 249.00 | 67.2 | 268.7 | 596.5 | 0.450 | 达标 |
| 009 | float32 | 76 | 39,029,822 | 3,133,728 | 635.74 | 550.00 | 61.4 | 491.1 | 567.7 | 0.865 | 达标 |
| 010 | bfloat16 | 106 | 46,643,711 | 3,984,288 | 691.13 | 289.00 | 67.5 | 270.0 | 645.6 | 0.418 | 达标 |
| 034 | bfloat16 | 74 | 48,425,523 | 6,436,343 | 719.27 | 321.00 | 67.3 | 269.3 | 603.4 | 0.446 | 达标 |
| 011 | float32 | 38 | 48,186,342 | 9,953,280 | 784.21 | 616.00 | 61.4 | 491.6 | 625.8 | 0.786 | 达标 |
| 027 | float32 | 35 | 50,339,929 | 6,901,129 | 819.94 | 693.00 | 61.4 | 491.2 | 581.1 | 0.845 | 达标 |
| bound_023 | float16 | 92 | 57,981,786 | 4,879,681 | 862.44 | 376.00 | 67.2 | 268.9 | 616.8 | 0.436 | 达标 |
| 031 | float32 | 91 | 54,834,022 | 2,653,641 | 890.07 | 764.00 | 61.6 | 492.9 | 574.2 | 0.858 | 达标 |
| 036 | float16 | 60 | 60,248,119 | 7,962,624 | 893.10 | 380.00 | 67.5 | 269.8 | 634.2 | 0.425 | 达标 |
| 037 | float16 | 78 | 68,242,392 | 6,128,487 | 1013.74 | 457.00 | 67.3 | 269.3 | 597.3 | 0.451 | 达标 |
| 006 | float16 | 43 | 77,495,537 | 11,235,904 | 1147.86 | 484.00 | 67.5 | 270.1 | 640.5 | 0.422 | 达标 |
| 008 | float16 | 114 | 78,313,122 | 4,100,625 | 1168.08 | 515.00 | 67.0 | 268.2 | 608.3 | 0.441 | 达标 |
| empty_013 | bfloat16 | 117 | 80,296,484 | 4,129,024 | 1192.80 | 522.00 | 67.3 | 269.3 | 615.3 | 0.438 | 达标 |
| 033 | float32 | 127 | 84,513,574 | 1,902,298 | 1374.04 | 1190.00 | 61.5 | 492.1 | 568.2 | 0.866 | 达标 |
| 005 | bfloat16 | 20 | 94,724,323 | 24,159,191 | 1407.15 | 636.00 | 67.3 | 269.3 | 595.8 | 0.452 | 达标 |
| 003 | bfloat16 | 111 | 97,244,747 | 4,351,396 | 1451.62 | 619.00 | 67.0 | 268.0 | 628.4 | 0.426 | 达标 |
| empty_014 | float32 | 16 | 96,238,785 | 15,099,494 | 1588.40 | 1360.00 | 60.6 | 484.7 | 566.1 | 0.856 | 达标 |
| 035 | float16 | 67 | 116,052,139 | 7,209,225 | 1728.49 | 771.00 | 67.1 | 268.6 | 602.1 | 0.446 | 达标 |
| 001 | float32 | 69 | 122,065,730 | 31,799,040 | 1993.83 | 1530.00 | 61.2 | 489.8 | 638.3 | 0.767 | 达标 |
| 002 | float16 | 108 | 144,809,546 | 26,078,976 | 2162.64 | 898.00 | 67.0 | 267.8 | 645.0 | 0.415 | 达标 |
| bound_025 | float16 | 46 | 218,679,022 | 93,555,000 | 3266.47 | 1330.00 | 66.9 | 267.8 | 657.7 | 0.407 | 达标 |
| bound_024 | bfloat16 | 57 | 260,319,668 | 68,302,080 | 3880.95 | 1810.00 | 67.1 | 268.3 | 575.3 | 0.466 | 达标 |


> 说明：`tensor 数 N` 与 `元素数` 取自 `性能用例集_ForeachAsin_geir.csv` 的 `input_shapes`（`()` 按 0 维标量 tensor 计 1 个元素）；`npu µs`/`gpu µs`/`gpu/npu`/`带宽折算（单case）` 取自结果行 CSV。

---

## 9. 关键结论的一句话版本

**ForeachAsin 在 950 上的 4 条不达标是两类独立缺陷叠加：3 条小列表 case（19~107 个 1 元素 tensor）被 tiling 的 `MIN_PER_CORE_ELEMENTS=1024` 钳成"1 个核串行发 107 次 VF"，成本按 `2.68 µs + 0.645 µs × tensor 数` 线性增长（数据本身只需 0.002 µs）；1 条大数据 case 因 SIMT kernel 每线程只搬 1 个元素、512 线程无展开，元素吞吐被锁死在 67 G elem/s，bf16 只跑出 268 GB/s（HBM 的 16.8%），恰好被 GPU 1623 GB/s 的采样撞破 `268/0.185=1449 GB/s` 的风险线。修法一是在 tiling/kernel 加 packed-scalar 与 tensor-owned 两条小列表路由（同仓 `foreach_expm1` 已有现成实现，提交 `6dd561acad`，只需放宽其 N≥32 的门槛），二是在 SIMT 主循环做 U=4 展开把 MLP 从 512 提到 2048；两者合入后 4 条用例分别落到 3.3/3.3/3.3/92 µs，全部达标且余量 ≥1.8 倍，同时把 2 字节 dtype 的系统性风险线从 1449 GB/s 抬到 3500+ GB/s。**

---

## 10. 本分支实施说明（`perf/foreach-asin-small-list`）

本分支采用"统一 tiling + 小段单 VF + 大段 U 展开"的方案（参考同仓
`perf/foreach-sign-arch35-mlp-tiling-rebased`，按 asin 的数学链把 U 从 8 降到 4），一次性覆盖 A/B 两类问题。
原 `3b64aa57e6` 中的 packed-scalar / tensor-owned 两个小列表 kernel 已删除，tiling key 回到 3 个 dtype 分支。

### 10.1 实现与报告方案的对应关系

| 报告条目 | 本分支实现 | 说明 |
|---|---|---|
| §5.1 P1 小列表 | tiling 按 `totalElements` 统一分核：`perCoreElements = ceil(total/AIV)`（仅当 ≥32 时对齐），`needCoreNum = ceil(total/perCore)`，新增 `lastCoreElements`；不再有 1024 下限 | 107 个 1 元素 tensor → perCore=4、27 个 block；19 个 → perCore=1、19 个 block；不再被钳成 1 核 |
| §5.1 P1 小段单 VF | kernel 对 `coreEnd-coreStart ≤ FLAT_SEG_MAX_ELEMENTS(8)` 的 tiny 核区间只发一个 flat VF；每线程用 `tensorCumulativeOffset` 前缀表二分定位自己的 tensor | 每 block 的 VF 启动次数由 `tensorNum` 降为 1；空 tensor 由"取满足 start≤flat 的最大下标"自然跳过 |
| §5.2 P0 提升 MLP | 大段（>8）逐 tensor 发 VF，每线程 `UNROLL_COUNT=4` 个独立 load 后统一计算/写回，`THREAD_NUM=512` | MLP = 512×4 = 2048；保留 64 regs/线程；尾部标量循环覆盖不足 4 块的部分 |
| tiling key | `schMode` 位宽 2，3 个 dtype key（FLOAT/FLOAT16/BF16） | 小列表与大列表共用同一 key，靠核区间长度在 kernel 内分流 |

### 10.2 线程数/分段取值

| 项 | 取值 | 理由 |
|---|---|---|
| THREAD_NUM | 512 | 保持基线；U=4 后单核并发 2048，避免 2048 线程的 16 regs/线程约束 |
| UNROLL_COUNT | 4 | `asinf` 比 sign 重，U=8 寄存器风险大；U=4 已满足 `L0_038` 的 1.18× 需求 |
| FLAT_SEG_MAX_ELEMENTS | 8 | 保守取值：只让 per-core≤8 元素的标量/极小列表走 flat，覆盖 107×1/104×1/19×1；medium/large 段直接走逐 tensor，避免每元素查表开销 |

### 10.3 预期收益

| 用例 | 现状 | 本分支预期 | 依据 |
|---|---|---|---|
| `L0_004` fp16 107×1 | 71.83 µs | **≈3.3 µs** | perCore=4 → 27 个 block，每 block 1 个 flat VF |
| `L0_029` fp32 104×1 | 69.64 µs | **≈3.3 µs** | perCore=4 → 26 个 block，同上 |
| `L0_bound_021` fp32 19×1 | 15.30 µs | **≈3.3 µs** | perCore=1 → 19 个 block，同上 |
| `L0_038` bf16 15.2M/13 | 227.31 µs | **≈92 µs** | perCore≈475K > 8 → 逐 tensor VF，U=4 ⇒ MLP 2048 |

### 10.4 已验证项与待上板项

1. 已通过 `build.sh --opkernel --soc=ascend950 --ops=foreach_asin` 构建（3 个 dtype binary）。
2. 已用 `-fstack-usage` 检查：`ForeachAsinFlatSegSimt<T>` 与 `ForeachAsinTensorSegSimt<T>` 的 SIMT entry 栈用量均为 0（fp32/fp16/bf16，U=4@512），无寄存器 spill。
3. 待上板：4 条失败用例 + 35 条性能用例回归（命令见 §7）；重点确认 `L0_038` 的 U=4 收益与 1 元素列表的 flat VF 启动成本。
4. UT：arch35 tiling UT（`--ophost -u --soc=ascend950`）已补单 tensor 的 `perCoreElements/needCoreNum/lastCoreElements` 断言并通过；多 tensor 用例（19×`()`、107×`()`）受 TilingContextFaker 多实例支持限制暂未接入，建议后续在 ST/GEIR 侧覆盖。
5. 精度：flat/逐 tensor 两条路径共用同一个 `ComputeAsin<T>`（fp16/bf16 提升到 fp32），语义与基线一致；回归 `tests/st/aclnnForeachAsin`。
