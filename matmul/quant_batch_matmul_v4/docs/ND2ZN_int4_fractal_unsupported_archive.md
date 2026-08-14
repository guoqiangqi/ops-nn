# ND->ZN int4 分形转换：310P 不支持接口查证归档

> 归档日期：2026-08-13
> 适用芯片：Ascend 310P（NPU Arch 200x / dav_m200 / `__CCE_AICORE__ == 200` / `__NPU_ARCH__ == 2002`）
> 背景算子：`quant_batch_matmul_v4`（A8W4 MSD，int4b_t 权重）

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
