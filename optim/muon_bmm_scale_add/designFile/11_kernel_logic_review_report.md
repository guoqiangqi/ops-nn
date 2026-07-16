# MuonBmmScaleAdd Kernel 逻辑审查与模拟测试报告

## 1. 文档目的

本文记录对当前 `MuonBmmScaleAdd` Arch35 Kernel 的专项逻辑审查，重点检查：

- AIC/AIV CrossCore 同步是否存在 flag 映射错误、Set/Wait 不配平或 End drain 缺失；
- L1、L0A、L0B、L0C 和 AIV 本地空间的地址范围是否正确；
- M/N/K tail、MMAD 物理对齐和 padding 是否会引入无效累加；
- `LocalTensor`、地址、stride 和循环变量是否存在单位错误或窄化；
- 当前编译和 UT 实际覆盖了哪些路径，哪些结论仍必须通过板端验证。

审查结论：当前 Kernel 存在 3 个 P0 阻断问题和 2 个 P1 高风险问题，不能作为数值和同步已经正确的实现交付。普通核内 `HardEvent` 账本未发现“Wait 前没有 Set”的低级配对错误，主要同步问题是 AIV1 的 CrossCore 物理 flag ID 映射错误。

## 2. 验证范围与证据类型

### 2.1 代码快照

```text
工作区：/home/r00957730/ops-nn
基线提交：e5c8bf0dba4c
审查时间：2026-07-16 12:17:19 UTC
```

本报告基于审查时的当前工作区，包括尚未提交的修改。后续代码发生变化后，应重新核对本文中的行号和模拟结果。

### 2.2 验证方法


| 类型             | 方法                                                 | 能证明的内容                                | 不能证明的内容                    |
| ---------------- | ---------------------------------------------------- | ------------------------------------------- | --------------------------------- |
| 源码静态审查     | 检查 Kernel 控制流、地址、类型和 Set/Wait 路径       | 明确的地址别名、类型截断、分支遗漏          | 真实指令时序和板端性能            |
| SDK/参考实现对照 | 对照本机 CANN 9.1 DAV3510 实现和仓库 MIX 1:2 算子    | 平台 API 参数单位、典型 flag 路由方式       | 目标板所有固件版本的最终行为      |
| 静态模拟         | 在 Host 上对 token、地址范围、padding 和整数回绕建模 | 给定代码语义下的确定性失败条件              | 真实 NPU 数值输出和超时日志       |
| 当前 CMake/UT    | 编译当前 opkernel target，并运行现有 Kernel UT       | 当前源码可完成该 target 编译，ABI UT 可运行 | Kernel 数值、同步、越界和板端执行 |

本文中的“模拟结果”均为隔离后的静态模型结果，不冒充 CPU Kernel 仿真或 NPU 板端实测。每个模拟暂时排除其他阻断问题，避免 CrossCore 死锁或 L1 覆盖掩盖被测问题。

## 3. 问题汇总


| ID   | 级别     | 问题                                            | 主要代码位置                                                                                 | 影响                                   |
| ---- | -------- | ----------------------------------------------- | -------------------------------------------------------------------------------------------- | -------------------------------------- |
| F-01 | P0       | AIV1 在 AIV 侧再次使用`base + 16`               | `muon_bmm_scale_add_sync.h:23-26,35-45,76-83`                                                | AIV1 等待/设置错误 flag，可能死锁      |
| F-02 | P0       | A/B 的 L1 静态地址都从 offset 0 开始            | `muon_bmm_scale_add_cube_compute.h:80-102,157-158`                                           | B 搬运覆盖 A，正常 shape 也可能算错    |
| F-03 | P0       | L0 只装载到 K 的 16 对齐，MMAD 却计算到 64 对齐 | `muon_bmm_scale_add_cube_compute.h:107-130`、`muon_bmm_scale_add_cube_compute_tools.h:27-34` | K tail 读取未初始化/残留值             |
| F-04 | P1       | `LocalTensor` 第三个参数把字节数当成元素数      | `muon_bmm_scale_add_cube_compute.h:157-162`、`muon_bmm_scale_add_vec_compute.h:127-129`      | Tensor 元数据扩大 2/4 倍，超过物理容量 |
| F-05 | P1       | `uint64_t` K/N 被内层 `uint32_t` 变量或参数截断 | `muon_bmm_scale_add_cube_compute.h:32-35`、`muon_bmm_scale_add_vec_compute.h:15-49`          | 大 K 回绕死循环，大 N stride 错误      |
| V-01 | 验证缺口 | 当前 Kernel UT 只检查 Tiling ABI                | `tests/ut/op_kernel/arch35/test_muon_bmm_scale_add.cpp:4-15`                                 | 编译和 1/1 UT 通过不能证明 Kernel 正确 |

## 4. F-01：AIV1 CrossCore flag 映射错误

### 4.1 当前代码位置

`op_kernel/arch35/muon_bmm_scale_add_sync.h:23-26`：

```cpp
static constexpr uint32_t READY_AIV0 = 3;
static constexpr uint32_t READY_AIV1 = READY_AIV0 + 16;
static constexpr uint32_t CONSUMED_AIV0 = 2;
static constexpr uint32_t CONSUMED_AIV1 = CONSUMED_AIV0 + 16;
```

`op_kernel/arch35/muon_bmm_scale_add_sync.h:35-45` 中，AIV 的 `WaitReady()` 和 `SetConsumed()` 也通过 `ReadyId(channel)`、`ConsumedId(channel)` 选择上述 ID。`CurrentAivChannel()` 在 `:76` 根据 `GetSubBlockIdx()` 令 AIV1 选择 channel 1，因此 AIV1 实际等待 ID 19、设置 ID 18。

调用顺序位于 `op_kernel/arch35/muon_bmm_scale_add_basic_block.h:33-44`：

```text
AIC: WaitConsumed -> Cube/Fixpipe -> SetReady(0) -> SetReady(1)
AIV: WaitReady(channel) -> Vec -> SetConsumed(channel) -> Store
```

### 4.2 SDK 与仓库参考证据

本机 SDK：

```text
/usr/local/Ascend/cann-9.1.0-beta.3/x86_64-linux/asc/impl/basic_api/
  dav_3510/kernel_operator_sync_impl.h:198-210
```

DAV3510 MIX 1:2 的内部流程为：

```text
AIC 等待 AIV: base 和 base + 16
AIC 通知 AIV: base 和 base + 16
AIV 通知 AIC: 两个 AIV 都使用本地 base
AIV 等待 AIC: 两个 AIV 都使用本地 base
```

同文件 `:709-750` 显示 mode 4 直接把调用者传入的 `flagId` 交给 `set_intra_block`/`wait_intra_block`，不会在 AIV 侧自动把 19 归一化为 3。

仓库参考 `matmul/dual_level_quant_batch_matmul/op_kernel/arch35/dual_level_quant_batch_matmul_basic_block.h` 也采用相同模式：

- AIC 在 `:148-156` 使用 `2/18` 和 `3/19`；
- AIV 在 `:181-184` 始终只使用本地 `3` 和 `2`。

关键点是：AIC 侧的 `+16` 是选择第二个 AIV 的路由偏移；AIV1 已经处于自己的本地 flag 空间，不能再使用 `+16`。AIC 使用 19、AIV1 使用 3 才是同一条逻辑通道。数值相同并不是配对条件，端点映射才是配对条件。

### 4.3 静态模拟

模拟输入：

```text
localTaskCount = 1
M = 2, N = 16, K = 64
AIV0 subBlockIdx = 0
AIV1 subBlockIdx = 1
```

模型事件：

```text
AIC SetReady(0), ID 3  -> AIV0 本地 ID 3 置位
AIC SetReady(1), ID 19 -> AIV1 本地 ID 3 置位

AIV0 WaitReady(0) -> 等待本地 ID 3  -> MATCH
AIV1 WaitReady(1) -> 等待本地 ID 19 -> MISMATCH

AIV0 SetConsumed(0) -> 设置本地 ID 2  -> MATCH
AIV1 SetConsumed(1) -> 设置本地 ID 18 -> MISMATCH，期望本地 ID 2
```

实际执行的 Host 映射模型输出：

```text
AIV0: current ready wait=3,  expected local=3, match=True
AIV1: current ready wait=19, expected local=3, match=False
AIV0: current consumed set=2,  expected local=2, match=True
AIV1: current consumed set=18, expected local=2, match=False
```

预期后果：

```text
AIV0 WAIT_READY: PASS
AIV1 WAIT_READY: TIMEOUT/BLOCK
AIC DrainLastConsumed: TIMEOUT/BLOCK
Kernel: 无法正常结束
```

AIV1 即使是空 M 分片也必须完成 ready/consumed 握手，因此不能通过 `M=1` 等 shape 避开该问题。

### 4.4 次数账本与地址账本的区别

CrossCore 的抽象次数本身是配平的：


| 每个 logical core 的 task 数 T | ready Set/Wait | consumed Set/Wait |
| -----------------------------: | -------------: | ----------------: |
|                              0 |            0/0 |               0/0 |
|                              1 |            1/1 |               1/1 |
|                              2 |            2/2 |               2/2 |
|                             16 |          16/16 |             16/16 |
|                             17 |          17/17 |             17/17 |

当前失败原因不是次数少一次，而是 AIV1 的同一次 Set/Wait 落在错误的物理 ID 上。

### 4.5 修正和验收方向

- AIC 侧继续使用 base/base+16 寻址 AIV0/AIV1；
- 两个 AIV 的 `WaitReady` 都使用本地 ready base 3；
- 两个 AIV 的 `SetConsumed` 都使用本地 consumed base 2；
- 使用同步微型 Kernel 覆盖 `T=0/1/2/15/16/17/31/32`、空 AIV1、连续 launch 和多 stream；
- 以 timeout、`Set=Wait=T`、End 无残留作为验收条件。

## 5. F-02：A/B 的 L1 地址完全重叠

### 5.1 当前代码位置

`op_kernel/arch35/muon_bmm_scale_add_cube_compute.h:157-158`：

```cpp
AscendC::LocalTensor<Bf16> aL1_{AscendC::TPosition::A1, 0, A_STAGE_ELEM * sizeof(Bf16)};
AscendC::LocalTensor<Bf16> bL1_{AscendC::TPosition::B1, 0, B_STAGE_ELEM * sizeof(Bf16)};
```

两者第二个构造参数均为 0。`CopyGmToL1()` 在同文件 `:80-102` 中先把 x1 写入 `aL1`，再把 x2 写入 `bL1`。

SDK `kernel_event.h:368-380` 明确将 `TPosition::A1` 和 `TPosition::B1` 都映射到 `Hardware::L1`。它们不是两块独立物理内存，只是同一 L1 上的不同逻辑用途。

满 tile 时：

```text
A_STAGE_ELEM = 256 * 128 = 32768 BF16 = 64 KiB
B_STAGE_ELEM = 128 * 256 = 32768 BF16 = 64 KiB

当前 A 实际范围：[L1 + 0, L1 + 64 KiB)
当前 B 实际范围：[L1 + 0, L1 + 64 KiB)
重叠范围：       64 KiB
```

代码中的容量断言只检查 `A+B <= 512 KiB`，没有检查两个区间是否互斥，因此无法发现该别名。

### 5.2 地址覆盖模拟

满 tile 字节哨兵模型：

```text
1. 将 A 的 64 KiB 范围全部写为 0xA1；
2. 按当前地址将 B 的 64 KiB 范围全部写为 0xB1；
3. 统计 A/B 哨兵剩余数量。
```

实际模型输出：

```text
current overlap=65536, A bytes preserved=0, B bytes preserved=65536
partitioned overlap=0, A bytes preserved=65536, B bytes preserved=65536
```

数值隔离模型：

```text
B=1, M=16, N=16, K=64
x1 全部为 1
x2 全部为 2
bias=0, alpha=1, beta=nullptr
```

使用常数输入可以排除 A/B NZ 布局差异。B 搬运覆盖 A 后，MMAD 的 A/B 操作数模型都变为 2：

```text
Reference = 64 * 1 * 2 = 128
Current   = 64 * 2 * 2 = 256
Absolute error = 128
Result: FAIL
```

这是地址和数据流模型，不是板端数值结果；但两个物理区间重叠是由当前地址声明确定的。

### 5.3 修正和验收方向

- 给 A/B 定义互斥的 L1 byte offset，例如 B 从 0 开始、A 从 B 的 64 KiB 末尾开始；
- `LocalTensor` 第二个参数仍按字节表示，第三个参数按元素数表示；
- 编译期同时断言 A/B 区间不重叠且区间末尾不超过真实 L1 容量；
- 在修正 CrossCore 和 K tail 后，用常数 A/B、随机 A/B 和 canary 检查完整 L1 生命周期。

## 6. F-03：K tail 未补零

### 6.1 当前代码路径

`op_kernel/arch35/muon_bmm_scale_add_cube_compute.h:113-130`：

```cpp
aParams.kStep = Ops::Base::CeilAlign(kSize, 16U) / 16U;
bParams.mStep = Ops::Base::CeilAlign(kSize, 16U) / 16U;
```

L1->L0 只装载到 K 的 16 对齐范围。随后 `op_kernel/arch35/muon_bmm_scale_add_cube_compute_tools.h:30` 使用：

```cpp
mmadParams.k = Ops::Base::CeilAlign(params.kSize, 64U);
```

因此一个 L0 tail 的三个尺寸为：

```text
kValid  = 实际 K tail
kLoaded = ceil(kValid / 16) * 16
kMmad   = ceil(kValid / 64) * 64
未被本次 LoadData 覆盖的范围 = [kLoaded, kMmad)
```

当前代码没有在 LoadData 前清零完整 L0 stage，也没有清零 `[kLoaded,kMmad)`。即使 GM->L1 ND2NZ 能保证自己的 16 对齐 padding 为 0，也不能证明 L0 中剩余到 64 的区域为 0。

设计文档 `05_kernel_implementation.md:372-376` 已明确要求 K padding 必须为 0，搬运 API 不能完整补零时应先清零物理目标。Host 还在 `op_host/op_tiling/arch35/muon_bmm_scale_add_tiling.cpp:33,412` 写入 `cubeKAlign=32`，而 Kernel 实际固定使用 64 且没有读取该字段，Host/Kernel 契约也不一致。

### 6.2 毒值模拟

模型采用对当前实现最有利的假设：

```text
有效 A*B 乘积 = 1
ND2NZ/LoadData 覆盖的 16 对齐 padding = 0
本次 LoadData 未覆盖的旧 L0 位置预填毒值，使 A*B 乘积 = 1
```

实际模型输出：


| 总 K | Reference | 模拟 Current | 未覆盖 K 位置 | 误差 |
| ---: | --------: | -----------: | ------------: | ---: |
|    1 |         1 |           49 |            48 |   48 |
|   63 |        63 |           63 |             0 |    0 |
|   64 |        64 |           64 |             0 |    0 |
|   65 |        65 |          113 |            48 |   48 |
|  127 |       127 |          127 |             0 |    0 |
|  128 |       128 |          128 |             0 |    0 |
|  129 |       129 |          177 |            48 |   48 |

以 `K=65` 为例：

```text
第一个 L0 块：l0K=64，贡献 64
第二个 L0 块：l0K=1
LoadData 确定前 16 个位置，其中 1 个有效、15 个为 0
MMAD 计算 64 个位置，额外读取 48 个旧位置

Reference = 64 + 1 = 65
Current   = 64 + 1 + 48 = 113
Result: FAIL
```

毒值具体数值在真实设备上是不确定的；模拟的目的不是预测板端会输出 113，而是证明当前结果依赖本次未写入的 L0 内容。

### 6.3 修正和验收方向

- 优先确认 BF16 MMAD 在目标平台允许的真实 K 参数和对齐要求；
- 如果 MMAD 必须使用 K=64 的物理块，则每次 tail Load 前显式清零完整 A2/B2 stage，再覆盖有效矩形；
- 不得只依赖 L1 的 16 对齐 padding；
- 覆盖 `K=1/15/16/17/31/32/33/48/49/63/64/65/127/128/129`；
- 使用非零 canary 预填 L1/L0，验证 padding 全为 0，避免“初始内存恰好为 0”造成假通过。

## 7. F-04：LocalTensor tileSize 单位错误

### 7.1 SDK 参数语义

本机 SDK：

```text
/usr/local/Ascend/cann-9.1.0-beta.3/x86_64-linux/asc/impl/basic_api/
  kernel_tensor_impl.h:974-1007,1013-1016
```

`LocalTensor<T>(pos, addr, tileSize)` 的第二个参数 `addr` 是 byte offset，第三个参数 `tileSize` 是元素数。SDK 内部执行：

```cpp
dataLen = tileSize * sizeof(T);
```

当前代码却在第三个参数中再次乘 `sizeof(T)`，或者直接把 KiB 字节数作为元素数传入。

### 7.2 静态容量换算

错误位置：

- `op_kernel/arch35/muon_bmm_scale_add_cube_compute.h:157-162`；
- `op_kernel/arch35/muon_bmm_scale_add_vec_compute.h:127-129`。


| Tensor         | 设计实际范围 | 当前传入的 tileSize | SDK 得到的 dataLen | 放大倍数 |
| -------------- | -----------: | ------------------: | -----------------: | -------: |
| `aL1/bL1`      |       64 KiB |       65536 个 BF16 |            128 KiB |       2x |
| `aL0/bL0`      |       64 KiB |       65536 个 BF16 |            128 KiB |       2x |
| `cL0`          |      256 KiB |      262144 个 FP32 |           1024 KiB |       4x |
| `aivAcc/accUb` |      128 KiB |      131072 个 FP32 |            512 KiB |       4x |
| `biasUb/outUb` |       64 KiB |       65536 个 BF16 |            128 KiB |       2x |

`outUb` 边界模型：

```text
offset             = 192 KiB = 196608
期望结束地址       = 192 KiB + 64 KiB  = 256 KiB
当前元数据结束地址 = 192 KiB + 128 KiB = 320 KiB
AIV 本地空间上限   = 256 KiB
Result: metadata range exceeds local memory by 64 KiB
```

`cL0` 模型：

```text
expected bytes = 262144
passed tileSize = 262144 FP32 elements
SDK dataLen = 262144 * 4 = 1048576 bytes
physical L0C contract = 262144 bytes
```

静态构造的 `LocalTensor` 是地址视图，不会因为 dataLen 变大就自动执行一次越界搬运；当前大部分指令还显式传入了尺寸参数。因此该问题不能单独作为“板端一定已经写越界”的证据。但它会造成以下确定问题：

- CPU Debug 构造边界检查应失败；
- Tensor 自身的大小元数据与物理范围不一致；
- 基于 `GetSize()`、切片、reinterpret 或 API 边界检查的后续代码会得到错误范围；
- 现有 UT 没有实例化计算类，因此没有触发 SDK 构造检查。

### 7.3 修正和验收方向

- 第三个参数统一传元素数，例如 `cL0` 传 `256*256`、FP32 acc 传 `128*256`；
- 第二个地址参数继续按字节设置，例如 `outUb` 仍从 `192*1024` 开始；
- 增加编译期区间末尾断言和 CPU Debug 构造测试；
- 用 guard/canary 检查 `[0,128)`、`[128,192)`、`[192,256)` KiB 三段是否互不覆盖。

## 8. F-05：K/N 的 32 位窄化

### 8.1 K 循环回绕

TilingData 中 `k` 是 `uint64_t`，但 `op_kernel/arch35/muon_bmm_scale_add_cube_compute.h:32-35,58` 使用 `uint32_t kOffset` 和 `uint32_t kSize`：

```cpp
uint32_t kOffset = 0;
while (kOffset < tiling_->k) {
    const uint32_t kSize = Min(...);
    ...
    kOffset += kSize;
}
```

模型输入：

```text
K = 2^32 + 1 = 4294967297
kL1Tile = 128
```

边界模型输出：

```text
kOffset before = 4294967168
kOffset + 128  = 4294967296
uint32 result  = 0
0 < 4294967297 = true
Result: loop restarts from K offset 0 and cannot terminate
```

### 8.2 N stride 截断

`op_kernel/arch35/muon_bmm_scale_add_vec_compute.h:15-17,37-39` 的两个 `MuonDataCopyPad2D` helper 都用 `uint32_t` 接收 `srcInnerLength/dstInnerLength`，但调用处 `:79,105` 传入的是 `uint64_t tiling_->n`。

模型输入：

```text
N = 2^32 + 256 = 4294967552
task.nSize = 256
BF16 element size = 2
```

模型输出：

```text
uint32(N) = 256

正确 srcStride = (4294967552 - 256) * 2 = 8589934592 bytes
当前 srcStride = (256 - 256) * 2          = 0 bytes

正确下一行起点 = element 4294967552
当前下一行起点 = element 256
Result: 第 2 行开始读取/写入错误行
```

Host Tiling 在 `op_host/op_tiling/arch35/muon_bmm_scale_add_tiling.cpp:247-262` 检查了 `uint64_t` 字节数乘法是否溢出，但没有限制 `k/n <= UINT32_MAX`，因此不能依赖 Host 自动拒绝这些 shape。即使底层 API 的 stride 字段更宽，当前 helper 已在赋值前完成了窄化。

### 8.3 修正和验收方向

- 如果算子不支持超过 32 位的 K/N，在 Host Tiling 明确拦截并输出日志；
- 如果需要支持，则内层 offset/stride 使用足够宽的类型，并在写入硬件 API 字段前检查字段上限；
- 增加 `UINT32_MAX-1/UINT32_MAX/UINT32_MAX+1` 边界负向用例；
- 不能只检查 tensor 总字节数不溢出 `uint64_t`。

## 9. 核内 HardEvent 与生命周期检查

### 9.1 Cube 账本

代码位置：

- L1 free：`muon_bmm_scale_add_cube_compute.h:23,35,57,65`；
- L0 stage free：`:24-26,42,53,66-68`；
- MTE1->M：`:44-45`，逐次 Set/Wait；
- MTE2->MTE1：`:103-104`，逐次 Set/Wait。

对 K=1/65/129 的 token 模型结果：


|   K | L1 Set/Wait | L0 stage0 Set/Wait | L0 stage1 Set/Wait |
| --: | ----------: | -----------------: | -----------------: |
|   1 |         2/2 |                2/2 |                1/1 |
|  65 |         2/2 |                2/2 |                2/2 |
| 129 |         3/3 |                3/3 |                2/2 |

规则为：L1 有 q 个 K-L1 chunk 时 Set/Wait 都是 `q+1`；每个 L0 stage 被使用 u 次时 Set/Wait 都是 `u+1`。额外的 1 来自 Init 初始 token 和 End drain。

### 9.2 Vec 账本

代码位置：

- V->MTE2：`muon_bmm_scale_add_vec_compute.h:62,78,90,112`；
- MTE3->V：`:63,71,73,106,111`；
- MTE2->V：`:80-81`，逐次 Set/Wait；
- V->MTE3：`:91-92`，逐次 Set/Wait。

模型结果：


| task 模式         | V_MTE2 Set/Wait | MTE3_V Set/Wait |
| ----------------- | --------------: | --------------: |
| full              |             2/2 |             2/2 |
| empty             |             1/1 |             2/2 |
| full, empty, full |             3/3 |             4/4 |

空分片在消费 `MTE3_V` 后会立即归还该 token，且仍参与 CrossCore 握手，因此没有发现空分片跳过本地 Set 的路径。

### 9.3 MMAD/Fixpipe

`muon_bmm_scale_add_cube_compute_tools.h:33` 对最后一个 MMAD 使用 `unitFlag=3`，中间累加使用 2；Fixpipe 在 `:47` 使用 `unitFlag=3`。仓库 `dual_level_quant_batch_matmul` 也采用相同的 MMAD/Fixpipe unitFlag 衔接方式。

因此，当前没有显式 `SetFlag<M_FIX>/WaitFlag<M_FIX>` 不能单独判定为“缺少同步”。从静态时序上未发现一个明确的 `WaitFlag` 前没有任何初始或前序 `SetFlag`。但单 L0C 的 MMAD/Fixpipe/下一 task 覆盖仍应按设计要求通过板端 canary 和流水压力测试闭环。

### 9.4 本节结论

```text
普通 HardEvent 次数：静态配平
CrossCore 抽象次数：静态配平
CrossCore AIV1 物理 ID：不配对，见 F-01
```

## 10. 已执行的构建与 UT

### 10.1 编译命令

```bash
cmake --build build \
  --target opkernel_muon_bmm_scale_add nn_op_kernel_ut_ascend950pr_9599 \
  -j4
```

结果：

```text
[100%] Built target opkernel_muon_bmm_scale_add
[100%] Built target nn_op_kernel_ut_ascend950pr_9599
Result: PASS
```

该结果只能证明当前 CMake target 的源码和模板可以编译，编译器不会识别 A1/B1 的业务地址别名，也不会执行 K-tail 数值路径。

### 10.2 Kernel UT 命令

```bash
./build/tests/ut/op_kernel/nn_op_kernel_ut_ascend950pr_9599 \
  --gtest_filter='MuonBmmScaleAddKernel.*'
```

结果：

```text
[ RUN      ] MuonBmmScaleAddKernel.TilingAbiIsStable
[       OK ] MuonBmmScaleAddKernel.TilingAbiIsStable
[==========] 1 test from 1 test suite ran
[  PASSED  ] 1 test
Result: PASS (1/1)
```

测试源码 `tests/ut/op_kernel/arch35/test_muon_bmm_scale_add.cpp:4-15` 明确只检查：

```text
sizeof(MuonBmmScaleAddTilingData) % 8 == 0
alignof(MuonBmmScaleAddTilingData) == 8
```

它没有调用 `controller.Process()`，也没有实例化并执行 Cube/Vec/Sync 路径，所以 1/1 PASS 不覆盖 F-01 到 F-05。执行过程中还出现了 gcov 时间戳和 `BUILD_PATH` 环境提示，但没有导致该 ABI 用例失败。

### 10.3 当前 ST 状态

`tests/st/aclnnMuonBmmScaleAdd/executor_aclnnMuonBmmScaleAdd.py:13-18` 当前只打印 JSON case 文件路径，没有创建 tensor、调用 aclnn 或比较 golden，因此不属于可执行数值 ST。

环境中存在 `/dev/davinci0`，但没有可用的 `npu-smi` 命令，当前仓库也没有能直接执行该算子的板端 ST harness。本次没有取得真实 NPU 数值、timeout 或 mssanitizer 结果。

## 11. 建议板端验证矩阵

开启运行日志：

```bash
export ASCEND_SLOG_PRINT_TO_STDOUT=1
export ASCEND_GLOBAL_LOG_LEVEL=0
```

按以下顺序验证，避免前一个问题掩盖后一个问题：


| 顺序 | 目标                  | 最小用例                           | 通过条件                              |
| ---: | --------------------- | ---------------------------------- | ------------------------------------- |
|    1 | CrossCore 微型 Kernel | T=0/1/2/16/17，含 AIV1 empty       | 无 timeout，Set/Wait=T，End 无残留    |
|    2 | L1 A/B 分区           | `M=N=16,K=64`，A=1、B=2            | 每个输出为 128，canary 不被覆盖       |
|    3 | K tail 补零           | K=1/63/64/65/127/128/129           | 非零 poison 下与 FP32 golden 一致     |
|    4 | LocalTensor 边界      | CPU Debug + 本地 guard             | 构造不报越界，三段 UB guard 完整      |
|    5 | M/N 联合 tail         | M=1/2/149/150/151，N=1/255/256/257 | 两个 AIV 行区间无遗漏/重叠，GM 不越界 |
|    6 | 多 task 压力          | T=31/32/33，连续 launch、多 stream | 无死锁、残留 token 或偶发误差         |
|    7 | 大维度负向            | K/N 在 UINT32 边界附近             | 不支持时由 Host 明确拒绝并打印原因    |

## 12. 修复优先级与最终结论

建议修复顺序：

1. 修正 AIV 侧 CrossCore base ID，先解除潜在死锁；
2. 重新划分 A/B L1 物理区间；
3. 明确 BF16 MMAD K 对齐并完成 K-tail 零填充；
4. 统一 `LocalTensor` 的 byte offset/element count 单位；
5. 为 K/N 的硬件字段增加宽度检查或 Host 上限拦截；
6. 增加真实 Cube/Vec/Sync UT 和板端 aclnn ST 后，再判断 Kernel 是否可交付。

当前可确认的结论：

```text
编译：通过
现有 Kernel ABI UT：通过 1/1
普通 HardEvent 静态账本：配平
CrossCore AIV1 flag 映射：错误
L1 A/B 地址：重叠
K tail padding：未闭环
LocalTensor size 元数据：错误
大 K/N：存在 32 位截断
真实板端数值/同步：未执行
```
