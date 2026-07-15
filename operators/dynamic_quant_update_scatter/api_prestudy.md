# API 预研报告

## 预研范围与证据

- 目标平台：Ascend950，`__NPU_ARCH__ == 3510`，RegBase/MicroAPI（`AscendC::MicroAPI` 是 `AscendC::Reg` 的别名）。
- Kernel 文件：
  - `quant/dynamic_quant_update_scatter/op_kernel/arch35/dynamic_quant_update_scatter.cpp`
  - `quant/dynamic_quant_update_scatter/op_kernel/arch35/dynamic_quant_update_scatter_regbase.h`
  - `quant/dynamic_quant_update_scatter/op_kernel/arch35/dynamic_quant_update_scatter_tiling_data.h`
- 当前环境未提供 `ascendc-docs-search` skill。本报告以本机 CANN 9.1.0 官方接口头文件和 DAV_3510 实现头文件为准，主要证据为：
  - `asc/include/basic_api/kernel_operator_data_copy_intf.h`
  - `asc/include/basic_api/kernel_struct_data_copy.h`
  - `asc/include/basic_api/kernel_tpipe.h`
  - `asc/include/basic_api/reg_compute/kernel_reg_compute_*_intf.h`
  - `asc/impl/basic_api/dav_3510/kernel_*_impl.h`
  - `asc/impl/basic_api/utils/kernel_utils_constants.h`
  - `asc/impl/basic_api/utils/kernel_utils_mode.h`
- 只详细预研代码实际调用的核心 API；核心清单外但直接影响尾块、同步或精度的 API 在末节归档。

## 数据搬运

### DataCopyPad

- 函数签名（本实现使用的 DAV_3510 重载）：

```cpp
template <typename T, PaddingMode mode = PaddingMode::Normal>
void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                 const DataCopyExtParams& dataCopyParams,
                 const DataCopyPadExtParams<T>& padParams);

template <typename T, PaddingMode mode = PaddingMode::Normal>
void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
                 const DataCopyExtParams& dataCopyParams);
```

- 返回值：`void`。GM 到 UB 走 MTE2；UB 到 GM 走 MTE3。
- 对齐要求：该增强接口按字节搬运，`blockLen` 不要求是 32 字节倍数，适用于本实现的尾块和 4 字节 scale 写回。UB 队列/TBuf 本身仍按 32 字节分配和对齐；GM 到 UB 时，本实现把 FP16/BF16 尾部右补齐到 32 字节块，避免后续对齐向量读取越界。
- 参数单位：`DataCopyExtParams::blockCount` 为 `uint16_t`；`blockLen` 为字节数；DAV_3510 上 `srcStride/dstStride` 为 `int64_t`。GM 到 UB 时 GM 侧 stride 单位为字节、UB 侧 normal-mode stride 单位为 32 字节；UB 到 GM 时 UB 侧 stride 单位为 32 字节、GM 侧 stride 单位为字节。本实现所有 stride 均为 0。
- Padding：`leftPadding/rightPadding` 是元素个数且字段类型为 `uint8_t`；`isPad=true` 时使用 `paddingValue`。本实现 `rightPadding` 最大为一个 32 字节块内的元素数减 1，即 FP16/BF16 下最大 15，字段范围充足。
- 参数范围：DAV_3510 实现要求 GM 到 UB 的 `srcStride >= -blockLen`、UB 侧 `dstStride` 在 `[0, 65535]`；UB 到 GM 的 UB 侧 `srcStride` 在 `[0, 65535]`、GM 侧 `dstStride >= 0`。本实现均传 0。
- 同步机制：GM 到 UB 的调用后必须通过对应输入队列 `EnQue`，计算侧通过 `DeQue` 等待 MTE2 完成；普通输出通过 VECOUT 队列的 `EnQue/DeQue` 建立 Vector 到 MTE3 依赖。scale 使用 TBuf，代码显式以 `V_MTE3` 的 `SetFlag/WaitFlag` 同步后再发起 MTE3，并以 `MTE3_V` 同步写回完成后对该 TBuf 的再次向量访问。
- repeat/block 限制：本实现固定 `blockCount=1`，不存在 `repeatTimes > 255` 风险；单次 `blockLen` 来自 `count * sizeof(T)`，必须不超过已分配 LocalTensor 和对应 GM 区间。
- 代码中的使用位置：`dynamic_quant_update_scatter_regbase.h:127`、`:131`（GM 到 UB），`:248`、`:318`（UB 到 GM）。

### MicroAPI::DataCopy

- 函数签名（本实现使用的 RegBase 重载）：

```cpp
template <typename T = DefaultType, LoadDist dist = LoadDist::DIST_NORM, typename U>
void DataCopy(U& dstReg, __ubuf__ T* srcAddr);

template <typename T = DefaultType, StoreDist dist = StoreDist::DIST_NORM, typename U>
void DataCopy(__ubuf__ T* dstAddr, U& srcReg, MaskReg& mask);
```

- 返回值：`void`；这是 UB 与向量寄存器之间的一次 RegBase load/store，不是 GM DMA `DataCopy`，没有 `DataCopyParams` 和 `repeatTimes` 参数。
- 数据宽度：DAV_3510 `VECTOR_REG_WIDTH` 为 256 字节；本实现以 FP32 lane 计数，每个循环处理 `256 / sizeof(float) = 64` 个有效元素，尾轮由 B32 mask 控制。
- 本实现的分布模式：
  - `DIST_BRC_B32`：从 UB 读取一个 FP32 标量并广播到寄存器，用于当前最大值和量化乘数。
  - `DIST_UNPACK_B16`：读取 FP16/BF16 并展开到适合 B16 到 FP32 Cast 的寄存器布局。
  - `DIST_PACK4_B32`：按 B32 lane mask 将 INT8 结果打包写入 UB。
- 对齐要求：本地接口把该重载归类为 aligned load/store，但本地资料未确认 `DIST_BRC_B32`、`DIST_UNPACK_B16`、`DIST_PACK4_B32` 各自独立的最小地址对齐数值。本实现的队列/TBuf 基址由 `InitBuffer` 以 32 字节对齐分配，批量地址增量为 64 个元素（FP16/BF16 为 128 字节、INT8 为 64 字节）；`DIST_BRC_B32` 地址至少保持 FP32 元素对齐。
- Mask：store 显式接收 `MaskReg`；最后一轮必须使用有效元素 mask，避免向 LocalTensor 有效区之外写入。本实现由 `UpdateMask<float>(remaining)` 生成并递减 `remaining`。
- 同步机制：输入 UB 必须在对应队列 `DeQue` 后读取，输出 UB 必须在向量 store 完成后 `EnQue`，再由 CopyOut `DeQue`；MicroAPI 调用本身不替代队列同步。
- 代码中的使用位置：`dynamic_quant_update_scatter_regbase.h:180`、`:185`、`:189`、`:225`、`:284`、`:289`、`:293`、`:302`。

## 内存管理

### InitBuffer

- 函数签名：

```cpp
template <class T>
bool TPipe::InitBuffer(T& que, uint8_t num, uint32_t len);

template <TPosition pos>
bool TPipe::InitBuffer(TBuf<pos>& buf, uint32_t len);
```

- 参数/返回值：`len` 单位为字节且必须大于 0；队列的 `num` 必须大于 0。返回 `bool` 表示初始化结果。
- 对齐：DAV_3510 实现会把每个 `len` 向上取整到 32 字节。
- UB 容量：DAV_3510 官方常量 `TOTAL_UB_SIZE` 为 `248 * 1024` 字节。所有队列和 TBuf 的取整后总量必须落在可用 UB 内；否则初始化断言失败。
- 本实现的占用（令 `D = innerLoopEle`，FP16/BF16 均为 2 字节，`BUFFER_NUM=1`）：
  - 无 smooth scales：`Align32(2D) + Align32(D) + 32` 字节。
  - 有 smooth scales：`2 * Align32(2D) + Align32(D) + 32` 字节。
- 生命周期：应在任何 `AllocTensor/Get` 之前完成一次初始化；初始化后的队列深度为 1，因此同一队列的上一块必须完成 `DeQue/FreeTensor` 后才能安全复用。
- 代码中的使用位置：`dynamic_quant_update_scatter_regbase.h:47-52`。

### AllocTensor

- 函数签名：`template <typename T> LocalTensor<T> TQue::AllocTensor();`
- 返回值：从已初始化队列取得一个 `LocalTensor<T>`；DAV_3510 接口标记为 `__sync_noalias__`。
- 配对要求：每次成功分配都必须在消费完成后调用同一队列的 `FreeTensor`；不能跨队列释放，也不能在 `FreeTensor` 后继续访问。
- 深度限制：本实现队列深度为 1，单个路径中不能在未释放前再次从同一队列分配。
- 代码中的使用位置：`dynamic_quant_update_scatter_regbase.h:122`、`:130`、`:261`。

### FreeTensor

- 函数签名：`template <typename T> void TQue::FreeTensor(LocalTensor<T>& tensor);`
- 返回值：`void`。
- 配对要求：与产生该 tensor 的 `AllocTensor` 一一配对，且应在该 tensor 对应的 DMA/Vector 消费已经通过队列同步完成后调用。
- 本实现配对：updates 分配于 `:122`，在第一遍 `:203` 或第二遍 `:308` 释放；smooth 分配于 `:130`，在 `:205` 或 `:310` 释放；output 分配于 `:261`，在 CopyOut 的 `:319` 释放。
- 代码中的使用位置：`dynamic_quant_update_scatter_regbase.h:203`、`:205`、`:308`、`:310`、`:319`。

### EnQue

- 函数签名：`template <typename T> bool TQue::EnQue(const LocalTensor<T>& tensor);`
- 返回值：`bool`，并把 tensor 发布给队列消费者。
- 同步规则：输入路径中应在 MTE2 `DataCopyPad` 之后调用，使后续 `DeQue` 等待数据就绪；输出路径中应在 Vector 写入后调用，使 MTE3 消费端获得正确依赖。
- 配对规则：每次 `EnQue` 应有同一队列上的一次 `DeQue`，顺序必须保持 FIFO；不能发布尚未填充完的 tensor。
- 代码中的使用位置：`dynamic_quant_update_scatter_regbase.h:128`、`:132`、`:307`。

### DeQue

- 函数签名：`template <typename T> LocalTensor<T> TQue::DeQue();`
- 返回值：取出已发布且依赖满足的 `LocalTensor<T>`。
- 同步规则：输入队列的 `DeQue` 是 MTE2 到 Vector 的等待点；输出队列的 `DeQue` 是 Vector 到 MTE3 的等待点。取出后仍需在最后一次使用结束时 `FreeTensor`。
- 配对规则：不能在没有对应 `EnQue` 时调用；条件编译的 smooth 队列必须在生产和消费两侧使用相同的 `HasSmoothScales` 条件。
- 代码中的使用位置：`dynamic_quant_update_scatter_regbase.h:154`、`:157`、`:256`、`:259`、`:316`。

## 向量计算

### Mul

- 函数签名：

```cpp
template <typename T = DefaultType,
          MaskMergeMode mode = MaskMergeMode::ZEROING, typename U>
void Mul(U& dstReg, U& srcReg0, U& srcReg1, MaskReg& mask);
```

- 返回值：`void`。
- 类型/模式限制：DAV_3510 支持 FP32，且当前实现对普通 `RegTensor<float>` 使用 `ZEROING` mask 模式；被 mask 屏蔽的 lane 写 0。
- repeat 限制：MicroAPI 单次处理一个 256 字节寄存器，不接收 `repeatTimes`；本实现用外层 `uint16_t loop` 分块，每轮至多 64 个 FP32 lane。
- 精度：updates/smooth scales 先 Cast 到 FP32，再执行 smooth 乘法和量化乘法，避免以 FP16/BF16 作为中间累乘精度。
- 代码中的使用位置：`dynamic_quant_update_scatter_regbase.h:192`、`:296`、`:298`。

### Abs

- 函数签名：`template <typename T = DefaultType, MaskMergeMode mode = ZEROING, typename U> void Abs(U& dstReg, U& srcReg, MaskReg& mask);`
- 返回值：`void`。
- 类型/模式限制：DAV_3510 本地实现支持 FP32；本实现使用默认 `ZEROING`，被 mask 屏蔽的尾 lane 写 0。
- 精度：输入已经从 FP16/BF16 提升为 FP32，绝对值结果保持 FP32，随后参与 amax 计算。
- repeat 限制：无 `repeatTimes` 参数，单次处理一个寄存器。
- 代码中的使用位置：`dynamic_quant_update_scatter_regbase.h:194`。

### Max

- 函数签名：`template <typename T = DefaultType, MaskMergeMode mode = ZEROING, typename U> void Max(U& dstReg, U& srcReg0, U& srcReg1, MaskReg& mask);`
- 返回值：`void`。
- 类型/模式限制：DAV_3510 本地实现支持 FP32，支持 `ZEROING` 和 `MERGING`；本实现使用默认 `ZEROING`。
- 使用约束：累计 amax 时以 all mask 合并当前 `absValue` 与历史 `maxValue`；前一步 `Abs` 的无效尾 lane 已被 zeroing。FinalizeScale 中用于 FP32 的 `max(amax, epsilon)`。
- repeat 限制：无 `repeatTimes` 参数，单次处理一个寄存器。
- 代码中的使用位置：`dynamic_quant_update_scatter_regbase.h:195`、`:227`。

### Div

- 函数签名：

```cpp
template <typename T = DefaultType,
          auto mode = MaskMergeMode::ZEROING, typename U>
void Div(U& dstReg, U& srcReg0, U& srcReg1, MaskReg& mask);
```

- 返回值：`void`。
- 模式限制：`mode` 可为 `MaskMergeMode` 或 `const DivSpecificMode*`。DAV_3510 仅支持 `ZEROING`；当 `precisionMode=true` 时仅支持 `float` 和 `complex64`。本实现是 FP32，配置 `{ZEROING, true, INTRINSIC}`，满足类型限制。
- 除零约束：API 本身不提供业务除零保护；调用方必须保证分母非零。本实现先以 `Max(maxValue, 1.0e-12f)` 得到 `clampedMax`，再计算 `127 / clampedMax`。
- repeat 限制：无 `repeatTimes` 参数；单次处理一个寄存器。本实现对整寄存器广播标量执行一次除法。
- 精度：启用 `precisionMode=true`，量化乘数以 FP32 计算并保存到 FP32 TBuf。
- 代码中的使用位置：`dynamic_quant_update_scatter_regbase.h:230`。

### Cast

- 函数签名：

```cpp
template <typename T = DefaultType, typename U = DefaultType,
          const CastTrait& trait = castTrait, typename S, typename V>
void Cast(S& dstReg, V& srcReg, MaskReg& mask);
```

- 返回值：`void`。
- Trait：`CastTrait` 包含 `RegLayout`、`SatMode`、`MaskMergeMode`、`RoundMode`；必须与源/目的类型对匹配。DAV_3510 对本实现涉及的 FP16/BF16/FP32/INT16/INT8 类型对均有实现。
- 本实现的转换链及 RoundMode：
  - FP16/BF16 到 FP32：`RoundMode::UNKNOWN`，转换不做窄化舍入；mask 为 `ZEROING`。
  - FP32 到 INT16：`CAST_RINT`（接口枚举注释为 round），`NO_SAT`。
  - INT16 到 FP16：`CAST_ROUND`（away-zero），`SatMode::UNKNOWN`。
  - FP16 到 INT8：`CAST_TRUNC`（to-zero），`NO_SAT`。
- 饱和约束：两次整数目标转换使用 `NO_SAT`，调用方必须把数值限制在目标类型可表示范围内。本实现按绝对最大值生成乘数，正常有限输入的目标范围为 `[-127, 127]`；INT16 到 FP16 对该范围内整数可精确表示。
- Mask：所有转换使用当前有效元素 mask 和 `ZEROING`，尾 lane 不保留旧寄存器值。
- repeat 限制：无 `repeatTimes` 参数；每次转换一个寄存器，由外层循环覆盖整 tile。
- 代码中的使用位置：`dynamic_quant_update_scatter_regbase.h:187`、`:191`、`:291`、`:295`、`:299-301`；traits 定义于 `:326-336`。

## 归约操作

### ReduceMax

- 函数签名：

```cpp
template <typename T = DefaultType,
          MaskMergeMode mode = MaskMergeMode::ZEROING, typename U>
void ReduceMax(U& dstReg, U srcReg, MaskReg mask);
```

- 返回值：`void`，归约结果写入目标 `RegTensor`。
- 类型/模式限制：DAV_3510 支持 `float`，且 `ReduceMax` 只支持 `MaskMergeMode::ZEROING`。
- Shape/宽度：一次归约一个 256 字节寄存器；本实现以 FP32 归约 64 lane。有效数据已通过 `UpdateMask` 和 zeroing 写入寄存器，随后使用 all mask 对寄存器归约。
- 精度约束：updates 和 smooth scales 均先提升到 FP32；绝对值、分 tile 最大值、跨 tile 累计最大值和最终 scale 全部使用 FP32。跨 tile 累计值保存在 `scaleBuffer_` 的 FP32 标量中，不经过 FP16/BF16 累加器。
- 同步：归约结果经 `DataCopyUnAlign` 写入 UB 后，必须以 `LocalMemBar<VEC_STORE, VEC_LOAD>` 保证下一次 Vector load 读取到新值；向 MTE3 输出时另需 Vector/MTE3 event，同一屏障不能替代跨 pipe event。
- repeat 限制：无 `repeatTimes` 参数；外层 tile 循环覆盖任意长 D。
- 代码中的使用位置：`dynamic_quant_update_scatter_regbase.h:197`。

## 同步

### SetFlag / WaitFlag

- 函数签名：

```cpp
template <HardEvent event>
void SetFlag(int32_t eventID);

template <HardEvent event>
void WaitFlag(int32_t eventID);
```

- 返回值：`void`。
- 配对规则：同一硬事件方向和同一 `eventID` 的 `SetFlag`、`WaitFlag` 必须配对；`SetFlag` 发布生产 pipe 完成条件，`WaitFlag` 阻塞消费 pipe，不能用反向事件替代。
- Event ID：本实现通过 `TPipe::FetchEventID(HardEvent)` 取得 `TEventID`。`FetchEventID` 的并发可用数量上限在本地资料中未确认；本实现每次顺序使用一个 `V_MTE3` 和一个 `MTE3_V` event。
- 本实现顺序：先以 `V_MTE3` 等待 Vector 对 `scaleBuffer_` 的写入完成，再执行 `DataCopyPad`；随后以 `MTE3_V` 等待 MTE3 读取该 TBuf 完成，之后才允许下一段 Vector 重用它。
- 代码中的使用位置：`dynamic_quant_update_scatter_regbase.h:244-251`。

## 未匹配 API（代码中使用但不在核心清单中的）

- `MicroAPI::CreateMask<float, ALL>`：创建覆盖一个 FP32 寄存器全部 64 lane 的 mask；用于初始化、广播标量计算和寄存器归约（`:143`、`:177`、`:222`）。
- `MicroAPI::UpdateMask<float>`：根据 `remaining` 生成当前 FP32 lane mask，并以 post-update 语义递减 `remaining`；DAV_3510 支持 B8/B16/B32/B64（`:184`、`:288`）。
- `MicroAPI::Duplicate`：把标量广播到寄存器；本实现用于 0、epsilon 和 127，使用显式 mask（`:145`、`:226`、`:229`）。
- `MicroAPI::Muls`：FP32 寄存器乘标量；本实现计算输出 scale `amax / 127`（`:228`）。
- `MicroAPI::DataCopyUnAlign` / `DataCopyUnAlignPost`：将少量寄存器元素非对齐写入 UB；store 序列必须以同一 `UnalignReg` 调用 `DataCopyUnAlignPost` 收尾。本实现三组调用均配对（`:146-147`、`:198-199`、`:231-236`）。
- `MicroAPI::LocalMemBar<VEC_STORE, VEC_LOAD>`：仅保证本地内存 Vector store 到后续 Vector load 的可见性，不替代 MTE2/MTE3 队列或 event 同步（`:148`、`:200`、`:237`）。
- `GetTPipePtr()->FetchEventID`：取得 `V_MTE3`/`MTE3_V` 硬事件 ID，供上节 `SetFlag/WaitFlag` 使用（`:244`、`:249`）。
- `GlobalTensor::SetGlobalBuffer`：签名为 `void SetGlobalBuffer(__gm__ T* buffer, uint64_t bufferSize)`，把 GM 地址和可访问元素数绑定到 tensor；传入元素数必须覆盖所有后续偏移（`:37-43`）。
- `GlobalTensor::GetValue`：签名为 `T GetValue(uint64_t offset) const`，是 scalar pipe 的逐元素 GM 读取；本实现只读取每个 scatter group 的 1 个或 2 个 index，offset 必须小于 `indexElements`（`:109-113`）。
- `TBuf::Get<T>`：从已初始化的 TBuf 取得 typed `LocalTensor<T>`，不会像队列一样自动建立跨 pipe 同步（`:138`、`:159`、`:211`、`:243`、`:262`）。
- `LocalTensor::GetPhyAddr`：取得 LocalTensor 的物理 UB 地址供 MicroAPI 使用；地址生命周期受原 LocalTensor/TBuf 管理，释放后不可继续使用（`:139`、`:161`、`:164`、`:166`、`:212`、`:264`、`:267`、`:269-270`）。
- `GetBlockIdx`：返回当前 block/core 索引；本实现随后与 tiling 的 `coreNum` 比较，超出有效核数时提前返回（`:36`、`:57-59`）。
