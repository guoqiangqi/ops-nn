# ND->ZN int4 分形转换：310P 不支持接口查证归档

> 归档日期：2026-08-13（初版）/ 2026-08-15（更新：kernel 内软件转换已实现并通过精度验证）
> 适用芯片：Ascend 310P（NPU Arch 200x / dav_m200 / `__CCE_AICORE__ == 200` / `__NPU_ARCH__ == 2002`）
> 背景算子：`quant_batch_matmul_v4`（A8W4 MSD，int4b_t 权重）
>
> **2026-08-15 状态更新**："必须 host 侧预排布"的结论已被推翻——见文末
> **§8 kernel 内软件转换（已验证）**：x2 现在可以 ND 格式直入 kernel，
> ND→I4ZN 转换由 `QuantBatchMatmulV4W4TransPre` 预处理在 kernel 内完成
> （workspace 中转 + 每核私有副本），精度验证 tensor(True)（与 host 预排布
> 基线逐字节等价）。§1-§7 的硬件接口查证结论仍然有效（DMA/加载类引擎
> 确实做不了 int4 分形内转置，软件标量转置是唯一路线）。

## 1. 问题背景

310P 上 `quant_batch_matmul_v4` 的 x2（int4 权重）在**非全 1 权重**时输出全错（全 1 权重回归通过）。

**根因**：L1 中 x2 按 N-major 组装（每 32B 块 = 64 个 int4 的 N 连续），而 **L0B 期望 ZN（K-major）分形布局**——即 fractal 内 64 个 K 连续。全 1 权重对转置不变，掩盖了布局错误；非全 1 权重暴露了 NZ→ZN 缺失。

**核心矛盾**：310P 的 int4 数据搬运接口**不支持在分形内做 NZ→ZN 转换**，必须由软件（Python 侧预排布）完成。

## 2. 关键硬件事实（L0B int4 fractal 几何）

来源：CANN 8.5.0 官方文档（Data Layout Formats）：

- int4b_t 的 L0B fractal = **K0=64 × N0=16，512 字节**（公式：`32B/sizeof(Datatype) × 16`，4-bit 时 `32/0.5 = 64`）
- fractal 内元素 **column-major（N-shape）**——每个 N 列内 64 个 K 连续
- 即内存连续方向是 K：fractal 起始字节的 nibble 序列 = `[W[0,n], W[1,n], W[2,n], ...]`（K 方向相邻），每 2 个 nibble 打包 1 字节（lo=偶 K，hi=奇 K）
- 配套参考：asc-devkit 文档 "B4 输入数据类型的 fractalShape 为 [16, 64]"

## 3. 不支持接口查证清单（证据链）

以下接口在 310P（dav_m200）上**均不能实现 int4 分形内 NZ→ZN 转换**：

### 3.1 `LoadData2D`（L1→L0B）int4 分支硬编码 transpose=0

**证据**：`dav_m200/kernel_operator_mm_impl.h` 的 `LoadData2DL12L0BCal`：

```cpp
if constexpr (IsSameType<T, int4b_t>::value) {
    load_cbuf_to_cb_s4((__cb__ void *)dst, (__cbuf__ void *)src,
        loadDataParam.startIndex, loadDataParam.repeatTimes,
        loadDataParam.srcStride, loadDataParam.dstGap,
        loadDataParam.sid, 0, inc);   // ← transpose 参数固定 0
}
```

int4b_t 分支的 transpose 参数**被硬编码为 0**，无论 `LoadData2DParams.ifTranspose` 传什么都不会做转置。

### 3.2 `load_cbuf_to_cb_s4` 的 transpose 参数仅对 b16 有效

**证据**：CANN 官方 API 文档（load_cbuf_to_cb 系列）：

> "这条接口在完成搬运时可以通过 transpose 参数实现简单的分形矩阵转置，**但仅对 b16 类型有效**。如果数据类型为 b4、b8、b32 需要转置，请参考 load_cbuf_to_cb_transpose 接口。"

即 `load_cbuf_to_cb_s4(..., transpose=1, ...)` 对 int4 是无效的（transpose 被忽略）。

### 3.3 `load_cbuf_to_cb_transpose_s4`（int4 专用转置）编译失败

**证据**：在 310P 上调用 `load_cbuf_to_cb_transpose_s4` 编译报错：

```
does not support the given target feature
```

该内建**仅存在于 V3510 架构**（`npu_arch_3510`），310P（dav_m200）不支持。

### 3.4 `LoadDataWithTranspose` 在 dav_m200 为 NOT_SUPPORT

**证据**：CANN API 支持矩阵——`LoadDataWithTranspose` 在 dav_m200 上报告 `ASCENDC_REPORT_NOT_SUPPORT`（NOT_SUPPORT），仅其他架构支持。

### 3.5 实验验证：强制 transpose=1 导致 kernel hang

**实验**（方案 A）：在 v200.h 的 x2 加载点绕过 `LoadData2D`，直接调用：

```cpp
load_cbuf_to_cb_s4((__cb__ void*)l0b.GetPhyAddr(), (__cbuf__ void*)x2L1.GetPhyAddr(),
    0, static_cast<uint8_t>(x2Fractals), 1, 0, 0, 1, inc);  // transpose=1
```

- **编译通过**（9 参形式）
- **运行时 kernel hang**：aicore timeout（`rtDeviceSynchronizeWithTimeout`，错误码 507014），输出停在 x2 加载后约 7 分钟无进展
- **结论**：310P 的 s4 `load_cbuf_to_cb` 转置路径不可用（MTE1 传输未完成/非法配置挂起），与 3.1/3.2 的硬编码/仅 b16 结论一致

### 3.6 `npu_convert_weight_to_int4pack` 不是 ZN 布局

**证据**：torch_npu 文档——`npu_convert_weight_to_int4pack` 输出为 ND 语义的**线性打包**（`[k, n/8]` int32，每 int32 承载 8 个 int4，N-adjacent），**不是** L0B 期望的 ZN fractal 布局。因此不能直接复用它作为 ZN 输入。

### 3.7 相关坑：310P DataCopy `blockLen>8` 截断

**证据**：实测 310P 上 DataCopy 的 `blockLen>8`（每 burst 超过 8×32B=256B）会被**静默截断到 8 个 32B 块**。所有 GM→L1/UB 搬运必须用 `blockLen=1, blockCount=连续块数` 的模式。

### 3.8 `DataCopyPad`（DataCopy/LoadData 系列卷积搬运接口）banned on V200

**证据**：v200.h 中 `IsDataCopyPadSupport()` 在 V200（310P）返回 false：

```cpp
__aicore__ inline constexpr bool IsDataCopyPadSupport()
{
#if defined(TARGET_HAS_DATACOPYPAD)
    return true;
#else
    return false;  // V200 (310P): DataCopyPad is banned
#endif
}
```

`DataCopyPad`（DataCopy 系列的 pad 搬运接口，常用于带 pad 的行/块搬运）在 310P **被禁用**。`DataCopyPadCustom` 是替代实现（对齐数据走普通 DataCopy，非对齐尾部逐行拷贝 + 消费者 mask），但其 **transpose/pad 语义无法在 int4 分形内转换上使用**——替代实现只解决"搬运 + 尾部处理"，不做 NZ→ZN 重排。

**佐证**：vllm-ascend 310P kernel 注释同样确认 "No Fixpipe or DataCopyCO12Dst on dav_m200"——`DataCopyCO12Dst`（Fixpipe 相关的 L0C→GM 搬运）在 dav_m200 不存在，L0C 结果只能通过 `DataCopy`（L0C→UB→GM）搬运。

## 4. 最终方案：Python 侧 ND→I4ZN 预排布

既然硬件/库层无法做 int4 分形内转换，**改为在数据进入 kernel 前由 Python 侧完成 ZN 排布**：

### 4.1 布局定义（I4ZN）

```
GM x2 = [KF][NG] 512B fractals，KF=K/64，NG=N/16
fractal(kf,ng) 内 = [16 N-row][32 k_byte]，K-adjacent 打包
每 k_byte：lo = W[2k]（偶 K），hi = W[2k+1]（奇 K）
```

### 4.2 Python 转换（参考 `convert_weight_nd_to_i4zn.py`）

```python
# x2: [K, N] int32（值 -8..7）→ I4ZN
nib = (x2 & 0x0F).reshape(KF, 64, NG, 16).permute(0, 2, 3, 1)  # [kf, ng, n16, k64]
packed = (nib[..., 1] << 4) | nib[..., 0]                        # K-adjacent
# flat bytes → int32 [K, N/8]（与 int4pack 同 shape 契约）
```

### 4.3 kernel 侧配合

- x2 的 GM→L1 改为**按 I4ZN 布局的 2D strided DataCopy**（`blockLen=1` 规避 blockLen>8 截断）
- L1→L0B 保持**线性 `LoadData2D`**（transpose=0 恰好正确，因为 L1 已是 ZN）
- `x2Offset` 重定义为 fractal 基址字节偏移（N 分块并入 `ngStart`，K 分块并入 `kfStart`）

### 4.4 验证结果

- L0C 高行/低行与 Python 参考**完全匹配**（含 loopK=0/1 两组）
- 单核 + 多核（8 核）全参数测试 `tensor(True)`

## 5. 结论与经验教训

1. **310P 的 int4（s4）搬运接口在设计上就不支持分形内转置**——`load_cbuf_to_cb_s4` transpose 仅 b16、`load_cbuf_to_cb_transpose_s4` 仅 3510、`LoadDataWithTranspose` NOT_SUPPORT。这是**硬件能力边界**，不是用法问题。
2. **int4 权重做 ZN 预排布必须放在 Python/host 侧**，kernel 只做线性搬运。这也是 vllm-ascend 等 310P 生产实现的做法（host 侧 preprocess）。
3. **踩坑路径**：先尝试 `LoadData2D`（transpose 参数无效）→ 再试 `load_cbuf_to_cb_s4(transpose=1)`（hang）→ 查 `load_cbuf_to_cb_transpose_s4`（编译失败）→ 查 `LoadDataWithTranspose`（NOT_SUPPORT）→ 试 `DataCopyPad`（310P banned，且其 transpose/pad 语义也不做 int4 分形内转换）→ **确认硬件不支持后转向 host 侧预排布**。遇到"接口存在但行为异常"时应先查官方支持矩阵和架构差异，避免在死路上反复尝试。
4. **310P 特有搬运限制**：`blockLen>8` 截断（256B）、无 Fixpipe、无 DataCopyCO12Dst——所有搬运参数需按 `blockLen=1` 模式设计。
5. **调试辅助**：310P 的 `DumpTensor` 的 dump_size 头字段不可信，以打印的数据值为准；`GetValue`+PRINTF 比 DumpTensor 可靠（DumpTensor 偶发被吞）。

## 6. 后续探索方向（未完成/待深入）

当前方案（Python 侧预排布 + kernel 线性搬运）已验证可用，但以下方向**尚未深入**，可作为后续探索的线索：

### 6.1 查证 `load_cbuf_to_cb_s4` 的底层实现

- 当前结论基于：官方文档（transpose 仅 b16 有效）+ dav_m200 的 `LoadData2DL12L0BCal` 硬编码 transpose=0 + 实验（强制 transpose=1 导致 hang）。
- **未完成**：`load_cbuf_to_cb_s4` 本身在 dav_m200 是编译器内建（`clang_builtin_alias(__builtin_cce_load_cbuf_to_cb_s4)`），其底层汇编/微码实现未读到。**后续可尝试**：
  - 在 bisheng 编译器安装目录（`cce_aicore_intrinsics.h`）反查 `__builtin_cce_load_cbuf_to_cb_s4` 的声明与参数语义
  - 搜索 CANN 的 asm/微码实现（`load_cbuf_to_cb_s4` 对应的硬件指令），确认 int4 的转置标志位是否存在但被驱动层屏蔽
  - 对比 dav_m200 vs dav_3510 的 `load_cbuf_to_cb_s4` 底层差异（3510 的 `load_cbuf_to_cb_transpose_s4` 能编译，说明两架构的 s4 转置微码路径不同）

### 6.2 确认是否有更底层接口可做 int4 分形转换

- 已知**不行**的：`LoadData2D`（transpose 硬编码 0）、`load_cbuf_to_cb_s4(transpose=1)`（hang）、`load_cbuf_to_cb_transpose_s4`（编译失败）、`LoadDataWithTranspose`（NOT_SUPPORT）、`DataCopyPad`（banned）。
- **未验证**的方向：
  - **`load_cbuf_to_cb_transpose`（非 s4 变体）**：官方文档提到 b4/b8/b32 转置"请参考 load_cbuf_to_cb_transpose 接口"——该接口是否接受 int4b_t 数据类型、在 dav_m200 上是否真的支持，**尚未实测**（当前只确认了 `load_cbuf_to_cb_transpose_s4` 编译失败，非 s4 泛型变体未尝试）。
  - **MTE2 的 `DataCopy` 带 `transpose` 参数变体**（GM→UB/L1 时转置）：310P 的 MTE2 是否有硬件转置能力（类似 A2/A3 的 GM→UB transpose DataCopy），未验证。
  - **`DataCopyPad` 的底层 `DataCopyPadCustom` 替代**：只验证了搬运+尾部处理，未尝试在其内部叠加转置语义。

### 6.3 探索方式建议

- 优先读 **dav_m200 的编译器内建头 + 微码反汇编**，确认 s4 转置的硬件支持边界（比反复试接口更高效）。
- 用 **最小实验**（单 fractal、单列）验证候选接口，避免在全量 kernel 上试错。
- 若确认存在更底层可用接口，可考虑把"Python 侧预排布"改为"kernel 内搬运时转置"，减少 host 侧预处理开销——但需权衡 310P 的搬运带宽与流水复杂度。

## 7. 参考文件

| 文件 | 说明 |
|---|---|
| `docs/convert_weight_nd_to_i4zn.py`（grouped_matmul 下） | ND→I4ZN 转换参考实现 |
| `docs/convert_weight_nd_to_zn.py`（grouped_matmul 下） | ND→ZN 转换参考实现 |
| CANN 8.5.0 Data Layout Formats 文档 | L0B fractal 几何（K0=64×N0=16） |
| CANN API 文档（load_cbuf_to_cb 系列） | transpose 仅 b16 有效 |
| `dav_m200/kernel_operator_mm_impl.h` | LoadData2D int4 硬编码 transpose=0 |
| `vllm-ascend` 310P kernel | 310P int4 预排布 + PIPE_ALL 流水模式 |

## 8. kernel 内软件转换（2026-08-15，已验证通过）

### 8.1 实现方案

硬件/库层做不了 int4 分形内转置（§2-§3 查证结论不变），但**软件可以做**：
新增预处理 `QuantBatchMatmulV4W4TransPre`（`op_kernel/quant_batch_matmul_v4_w4trans.h`），
在 x1 预处理之后、`SyncAll` 之前运行，把 ND int4 x2 逐窗转成 I4ZN 写入 workspace，
主计算 `MMCompute` 的 x2 基址切到 workspace（GM→L1→L0B 链路与布局契约零改动）。

```
x2 GM (ND int4 [K,N])
  │ MTE2: 64行×32B 窗口搬运 (blockLen=1)
  ▼
UB: 标量 nibble 转置 (GetValue/SetValue<int32_t>, 纯 bit 重排, 无符号数学)
  ▼
MTE3: 512B 分形 → GM workspace (I4ZN 布局, 与原 host 预排布契约逐字节一致)
  ▼
MMCompute 读 workspace (x2ZnGlobal_) — cube 路径不动
```

- 窗口 = 64 k 行 × 32B（恰为 4 个相邻 ng 分形的源数据），每窗 ~1.5k 标量操作；
- 约束（tiling `IsCapable` 新增，310P ND 场景）：`K%64==0 && N%64==0`；
- workspace：mmOut 槽位后追加 `coreNum * K*N/2` 字节（每核私有副本，见 8.3）。

### 8.2 本轮新查证的 310P 事实（增量于 §3/§6）

| # | 事实 | 证据 |
|---|---|---|
| 1 | `vgather`/`vscatter` 在 dav_m200 **存在**（元素级 UB gather/scatter，int16/int32/half/float，offset 表在 UB） | CANN 9.0 `impl/basic_api/dav_m200/kernel_operator_vec_gather_impl.h` |
| 2 | `vtranspose`（UB→UB uint16 粒度转置内建）、`v4dtrans`（NCHW↔NHWC）、`DataCopyUB2UB` 存在 | `kernel_operator_vec_transpose_impl.h`（几何未文档化，未实测） |
| 3 | 向量 `ShiftLeft`/`ShiftRight` 全档 **NOT_SUPPORT**（nibble 提取须走 half 域乘法技巧，见 x1 预处理） | `kernel_operator_vec_binary_scalar_impl.h` |
| 4 | **`SetFlag/WaitFlag<MTE2_S>` 事件对挂死**（507014 aicore timeout）；MTE2→标量 的可靠同步是 `PipeBarrier<PIPE_MTE2>` + `PipeBarrier<PIPE_ALL>`（arch20 标量 kernel 同款范式） | 实测：事件版 hang，barrier 版通过 |
| 5 | **跨核 MTE workspace 一致性陷阱**：core A 用 MTE3 写 workspace 后，core B 的 MTE2（GM→L1）可能读到**陈旧字节**；同地址的标量 GM 读（`GetValue<int32_t>`）却是正确的。实测表现为：只有"读取 core 0 所写窗口"的 nIdx 出错（cols 512-575），读取 core 1-7 所写数据全部正确，且完全确定复现 | §8.3 的二分实验 |
| 6 | `DumpTensor` 在本环境（vendor 包部署 + 无 dump 配置）触发 `rtsLaunchKernelWithHostArgs` 107000（blockDim=0 的收集内核启动失败），探针不可用 | plog 实录 |
| 7 | `AscendC::PRINTF` 不支持 `%08x`（原样打印格式串），`%x`/`%u`/`%d` 可用；计算密集区的探针 printf 会被吞（SyncAll 前的安静窗口内可靠）；**每次调用哪怕几行 printf 也会引入数十 ms 固定开销**（sys 环形缓冲同步），性能测试前必须去净 | 实测 |
| 8 | **`vgather` 的 offset 表条目单位是字节（不是元素）**：条目值 8r 实际取到 `src_int32[2r]`（8r 字节 = 2r 个 int32）；对 half gather 同样按字节填（元素数×2）。API 头文件未标注，纯靠板上自检探针定标（模式化数据 + 打印 lane 映射） | §8.6 向量化期间实测 |

### 8.3 每核私有 zn 副本（关键修正）

最初实现按窗口条带分割到 8 核（转换者≠消费者），出现 §8.5#5 的陈旧读：
core 4 消费 ng32-39，其中 core 1 写的 ng36-39 全对、core 0 写的 ng32-35 全错，
而 zn 内容经 core 0/core 4 双方标量回读均与 Python 参考逐字节一致——问题只出在
消费端的 MTE2 DMA 读路径。**修正：每个核把整份权重转换进自己的 zn 区域**
（`znOffset + coreIdx * K*N/2`），cube 路径读本核副本（写者=读者），问题消失。
代价是 workspace ×8 与全量重复转换（正确性优先；后续可收敛为
"按消费块分配写入者"或探索 L2 刷洗原语）。

### 8.4 验证结果（compare_w4a8_msd.py，310P3 / CANN 9.0.0，8 核）

| 场景 | x2 输入 | 结果 |
|---|---|---|
| M=1, K=512, N=1024 | **ND int4（kernel 内转换）** | **tensor(True)**，max diff 2.0（3/3 次确定复现） |
| M=1, K=512, N=1024 | host I4ZN（基线，原路径） | tensor(True)，max diff 2.0 —— 两者**逐字节等价** |
| M=1, K=1024, N=1024 | ND int4 | tensor(True)，max diff 4.0（大 K fp16 累积，阈值内） |
| M=2, K=512, N=1024 | ND int4 | tensor(False) —— **基线同样失败**（既有内核 M>1 局限，非本转换引入；历史验证范围为 M=1） |

### 8.5 后续方向

1. ~~向量化标量转置~~ 已完成（§8.6）；下一档优化候选：`vtranspose`（UB→UB
   uint16 转置，几何未文档化）可能替代列 gather 链。
2. **M>1 场景**：主 kernel 的多 token 路径（VectorCompute 行交错回读）为既有
   待修项，与 ND→ZN 转换无关。
3. **N>1024 场景**：`MMCompute` 的 x2 GM→L1 单次 `blockCount = ngCount*16` 在
   baseN≥256（N≥2048）时达到 256+，触发 aicore 异常 507015——主算子既有 MTE
   burst 限制，与转换无关，待单独修复。
4. **跨核 MTE 可见性根因**：值得用最小双核探针（core0 MTE3 写 → core4 MTE2 读）
   单独归档，确认是 die 间 L2 非一致还是写回时序，并评估 `SetL2CacheHint` /
   刷洗原语是否可绕过。

### 8.6 性能优化记录（2026-08-17，M=1/N=1024，µs/call，100 次均值）

| K | v0 标量+每核全量 | v1 +按消费块分配 | v2 +vgather 向量化 | 累计提升 |
|---|---|---|---|---|
| 512 | 2880 | 702 | **272** | 10.6× |
| 1024 | 5675 | 1396 | **532** | 10.7× |
| 2048 | 11337 | 2786 | **1055** | 10.7× |
| 4096 | 22702 | 5566 | **2097** | 10.8× |

- **v1（4.1×）**：`Process` 复刻主算子的 block→core 映射，每核只转换并写入
  自己将消费的 ng 窗口（写者=读者性质不变）。
- **v2（再 2.6×）**：标量内层换成 vgather 流水线（offset 表每核构建一次）：
  列 gather（int32，字节偏移表）→ `And(0x0F0F)`+`Cast(int8→half)` 取 lo /
  `Cast+Muls(1/16)+Adds(-0.46875)+Cast` 取 hi（half 域 floor，x1 预处理同款）
  → lo 符号修正 `t-16·floor(t/8)`（-0.4375 技巧）→ half 列 gather（按 k）
  → `Cast(half→int4b_t)` 自动配对打包（lo=偶 k）。
- 精度全程 tensor(True)（与 host 预排布基线等价）；瓶颈已转移到主计算流水
  （K=512 时转换残余 ≈ 百 µs 量级，剩余为 Mmad/VDEQ16 主路径）。
- 供参照：被替代的 host 侧 I4ZN 预排布每次需 ~16-46ms（CPU permute+H2D，
  python 实现）——静态权重场景摊销为一次，但动态权重场景下 kernel 内转换
  （<3ms @K=4096）反而占优。

## 9. NZ 输入实验：x2 以 FRACTAL_NZ 直入，kernel 内 NZ→ZN（2026-08-19，已上板）

### 9.1 动机与设计

W4Trans 的 GM 读取侧在 ND 输入下是 32B 粒度的 gather（V8 已合并到 64B 突发，
行间隔 rowBytes）。把输入契约改为标准 CANN FRACTAL_NZ（int4 L1 分形
16k×64n=512B，网格 (N/64, K/16) 列主序，N 相邻 nibble 打包——CPU 侧
`nd_to_nzpack` 预排布，见 compare_w4a8_msd.py）后有一个关键性质：

**转换窗口 (kf, w) = 4 个连续 km 分形（nm=w, km=4kf..4kf+3）= 一段线性 2KB，
字节内容与 ND 窗口的 2KB 逐字节相同**（NZ 分形行持有的正是 ND 行跨度里那
64 个 N 相邻 nibble；CPU 上对全部 eval shape 的每个 (kf, w) 验证过）。

因此 kernel 侧**只改 LoadBatch 的 GM 寻址**（W4TransPre "V9"）：每窗口一条
{64, 1, srcStride=0, dstStride=pw-1} 描述符线性读 2KB，靠 dstStride 落回
V8 的 [chunk][k][pw*32B] 槽几何；抽取/转置/Cast/MTE3/双缓冲全链 bit 级不动。
stride 从 DRAM 侧（src）挪到了 UB 侧（dst）。

### 9.2 实验结果（A/B 同机同卡 dev1 背靠背，msprof op_summary Task Duration
中位数 ×2 遍（正反序各一），每 trial 前大矩阵刷 L2；ND=A 旧 kernel+ND 打包，
NZ=B 新 kernel+NZ 打包）

| shape | A(ND) best µs | B(NZ) best µs | Δ |
|---|---|---|---|
| T1 M1 K512 N1024 | 20.7 | 18.0 | **-13%** |
| G2 M2 K256 N512 | 14.7 | 11.6 | **-21%** |
| G1 M1 K1024 N2048 | 45.9 | 45.1 | -2% |
| T2 M1 K4096 N4096 | 274.4 | 280.2 | +2.1% |
| T3 M4 K4096 N4096 | 276.0 | 283.0 | +2.5% |

（第一遍冷进程上小 shape 差距更大：T1 -34% / G2 -45%；两遍方向一致。）

- **精度**：5 shape 全部 bit-exact（A/B 输出 torch.equal True，含 M=4 与
  K=N=4096）；compare_w4a8_msd.py 对 CPU golden 在 K=512/1024/2048/4096
  全部 tensor(True)。交叉反证：A kernel 喂 NZ 字节 → tensor(False)。
- **结论**：小/中 shape（转换占比高）NZ 输入明确收益；大 K（4096）轻微
  退步。机制：NZ 把单窗口读变线性 2KB，但批内 8 窗在 GM 上相隔 K1*512
  （K=4096 时 128KB）散布，聚合计 DRAM 行缓冲/预取不如 ND 的"64 行 × 64B
  密集覆盖一段 128KB"；且描述符数 cnt vs ceil(cnt/2)、UB 侧 32B 隔行写。
- **后续方向**（若要吃下大 K）：按 nm 条带连续化批组织——同 w 下 kf 相邻的
  窗口在 NZ 里是相邻 2KB，kf 最内层迭代可整条带线性流式读；代价是 MTE3 的
  zn 写从连续变跨 kf 行（stride NG*512），需同步改 ConvertBatch 的写出
  （超出本轮"其余代码不变"的范围）。
- **工程注记**：实验态下 310P W4Trans 路径的 format=ND 入口实际消费 NZ 字节
  （宿主元数据未动）；compare_w4a8_msd.py 用 W4A8_X2_FORMAT=nd|nz 切换
  两种打包做 A/B。另外一个坑：vendor 包必须用 **shell 前缀** 环境变量加载
  （python 内改 LD_LIBRARY_PATH 对 dlopen 无效，会误路由到内置 aclnn 的
  TransData 路径报 561103）。
