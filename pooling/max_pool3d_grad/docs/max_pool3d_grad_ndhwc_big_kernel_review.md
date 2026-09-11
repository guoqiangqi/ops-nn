# MaxPool3dGrad NDHWC BigKernel 代码复查清单

> 第二轮复查日期：2026-09-07（kernel 逐行 + tiling 交叉核对）
> 复查范围：`op_kernel/arch35/max_pool3d_grad_ndhwc_big_kernel.h`（918 行）、`op_host/arch35/max_pool3d_grad_ndhwc_big_kernel_tiling.{h,cpp}`、`pool_grad_common/op_host/arch35/pool3d_grad_ndhwc_small_kernel_tiling.cpp`（共享公式）
> 用途：修改前待办清单，按序处理后勾选

## 1. 复查总结论

第一轮 4 个 P0 已修复 3.5 个（P0-2 / P0-3 / P0-4 ✓，P1-1 被新 PStart/PEnd 语义彻底解决）。第二轮新发现 **2 个 P0**（P0-5 / P0-6），第三轮处理（09-07 下午）已全部核实并修复，另核实 **P0-1 在 commit 3396a756c 已修**（本文档写于该提交前，状态过期），并新发现 **P0-7：NDHWC small 模板会接收 big 模板拒收的 shape，但统一类里小 kernel 路径已删、分发上这些 key 仍路由到大 kernel 类** → 小 tiling 喂大 kernel，P0-1 的溢出以另一形态复活。已改为无条件拒收回落 SIMT。

第四轮（同日晚）：以库内已上线池化算子为参照逐条交叉验证 MicroAPI 用法，新发现并修复 **P0-8：前向暂存布局为 [w][cDim_] 紧凑排布，扫描用 LoadAlign 读 w*cDim_ 任意偏移**——C 非 16(fp16)/8(fp32) 倍数时地址非 32B 对齐。参照 max_pool_v3_nhwc_big_kernel 的成熟写法改为按位对齐暂存（[w][cAligned]），扫描改三参 LoadAlign + AddrReg(w, cAligned)。同时确认尾部整寄存器越界读落在 UB_RESERVED_SIZE(5120B) 保留区内且被 mask 屏蔽，无害（v3 同机制：预算先扣 vRegSize）。

与设计文档（`max_pool3d_grad_ndhwc_bigkernel_design.md`）的关系：实际实现为"循环内融合"路线（argmax 留 UB 直通 scatter，无 workspace、无 SyncAll），优于文档的两阶段方案；以本文为准。

## 2. 已修复确认（本轮验证通过，勿回退）

| 原编号 | 内容 | 位置 | 验证要点 |
|---|---|---|---|
| P0-2 | cOutputAligned_ 赋值 | kernel :298-299 | 按 ubBlock 对齐，与 host `CeilAlign(cOutputInner, block)` 同口径 |
| P0-3 | rebase 公式 | kernel :866-894 | cLaneReg 先存通道（:870）；d·yPlaneD / h·yPlaneHw / w·cAligned 三乘法齐全，`+cLane` 收尾 |
| P0-4 | 绕过 SearchBestTiling | tiling :114-143 | 大模板自实现 DoOpTiling：整 DHWC per tile、outers=1、nOutputOuter=nX、isCheckRange=0 |
| P1-1 | pad>0 尾窗丢失 | kernel :334-353 | PStart/PEnd 改为"覆盖输入区间的窗口范围"语义（数学已验算，含 k=1、负数截断、pad 全窗外排除）；argmax 恒 ∈ [0,dX) ⊆ tile，无需 clip |
| P2-1 | hwPlane gate 的 cAligned | tiling :106-111 | 改用 inputData.cX |

本轮同时核对无误的项：CalcKernelSize 窗口裁剪；CopyInGrad / BackwardCompute / CopyOut 三处的 UB 布局（[d][h][w][cAligned]）与 GM 偏移口径一致；gather 偏移按元素计、u16 打包前提成立（gradBuf ≤ 65535 元素 ↔ MAX_INPUT_ELEMENTS）；in-place cast（fp32→fp16 同 buffer）安全；窗口必装得下 UB（inputBufferSize = kv·cAligned）。

## 3. P0 —— 必修（当前跑不对）

### P0-5【已修 ✓】concW>1 时批内散射竞争，丢梯度

- **位置**：kernel :818-821（concW 计算）、:896-904（批内 Gather+Add+Scatter）
- **机理**：一个 batch 打包 `concW = vlT1_/C` 个相邻 W 窗口。overlap（k>s，即门控放行的唯一场景）下相邻 W 窗口共享重叠区，**两个窗口对同一通道的 argmax 落在同一输入位置是常态**。同 (argmax, channel) 的两条 lane 在**同一条 DataCopyScatter 指令内**写同一地址——无序竞争，后写覆盖先写，丢一份 grad。
- **辨析**：跨 batch 的累加依赖 LocalMemBar（:896）+ RMW，是安全的；**只有批内重复偏移不安全**。
- **修法**：phase-1 一行修复——`isOverlap 时强制 concW = 1`（kernel :800 处）。性能损失留到 phase-2 再做批内去重/按目标位置分桶。
- **自测锚点**：k=2/s=1、C=32（concW=4）、构造相邻两窗 argmax 重合的输入，比对 golden。

### P0-6【已修 ✓】块调度数学错误

- **位置**：tiling :135-138（host 公式）+ kernel :226（每核循环次数）
- **机理**：`normalCoreProcessNum = totalBlocks / coreNum_` 向下取整：
  - `nX < 40`：normal=0 → usedCoreNum=tail，但每核循环次数 = normal = 0 → **什么都不算，输出全空**；
  - `nX=65`：normal=1、used=40 → 仅处理 tile 0~39，**tile 40~64 无人处理**。
- **修法**：host 改标准公式
  ```cpp
  split.normalCoreProcessNum = Ops::Base::CeilDiv(totalBlocks, coreNum_);
  split.usedCoreNum = Ops::Base::CeilDiv(totalBlocks, split.normalCoreProcessNum);
  split.tailCoreProcessNum = totalBlocks - split.normalCoreProcessNum * (split.usedCoreNum - 1);
  ```
  kernel Init（:226）改
  ```cpp
  curCoreProcessNum_ = (blockIdx_ == tilingData_.base.usedCoreNum - 1) ? tilingData_.base.tailCoreProcessNum
                                                                       : tilingData_.base.normalCoreProcessNum;
  ```
- **自测锚点**：nX=1（单核）、nX=39、nX=41、nX=65 各验证 BlockDim 与块覆盖数（totalTiles = Σ每核处理数）。

### P0-1【已修 ✓·3396a756c，本文档该节状态过期】argmaxBufferSize 少乘 C → UB 越界写

- **位置**：`pool3d_grad_ndhwc_small_kernel_tiling.cpp:44-45`（共享 `DoBufferCalculate`，本轮未改动；big 模板 DoOpTiling :134 照常调用）
- **机理**：公式无 C 因子；kernel 每窗口写 C 个 argmax（ForwardBigKernel :476-478 + ComputeSingleArgmax :751），BackwardCompute 按 `窗口·cCnt+通道` 读（:859-865）。整 tile 下需要 `窗口数·cX·indexBytes`，实际只分配 `dX·hX·wX·indexBytes` → **最多 128 倍溢出**。
- **修法**：共享函数 big 分支（或 big 模板在 :134 后覆写）：
  ```cpp
  splitData.argmaxBufferSize = splitData.nOutputInner * winD * winH * winW *
                               inputData->cX * baseData.indexBytes;
  // winD/H/W = PEnd−PStart 同口径的窗口数（pad=0 时 ≈ dGrad·hGrad·wGrad）
  ```
- **注意**：改后 `totalBufferSize` 的 UB 校验自动变严 ✓；IsMeetUBSize 的 fp16 分支还有 `gradBufferSize ≤ 65535·bytes` 约束，argmax 建议加同款上限检查。

## 4. P1 —— 健壮性

### P0-8【第四轮新发现·已修 ✓】前向暂存紧凑布局 + LoadAlign 任意偏移

- **位置**：kernel CopyInMultiRows_3D / CopyInSingleRow_3D / ComputeSingleArgmax 扫描
- **机理**：暂存为 [w][cDim_] 紧凑（仅行尾补齐），扫描 `LoadAlign(xReg, base + w*cDim_ + c0)`。库内所有已上线 kernel（v3/bigc/NCDHW 大 kernel）的 LoadAlign 地址全部块对齐；任意元素偏移一律用 Reg::Gather 或对齐暂存。C%16≠0(fp16) 时前向读错位。
- **修法**：对齐 max_pool_v3_nhwc_big_kernel.h:198-229（按位分块拷贝）与 :405-408（三参 LoadAlign+AddrReg）：CopyIn 改 blocks=curKW(C 通道块, srcStride=0, 默认 PaddingMode 逐块落对齐槽位) + loop1=curKH + loop2=curD；扫描行距改 curKW*cAlignedC，`CreateAddrReg<T>(w, cAlignedC)` + 三参 LoadAlign。host 预算 inputBufferSize=kv*cAligned 本就按此布局设计，无需改动。
- **验证**：UT 增 C=40 fp16 用例（cAligned=48），28/28 通过；全 dtype 二进制编译通过。

### P1-2【已修 ✓·采用比报告建议更简的方案】argmax = -1 哨兵无防护 → 负偏移写穿 UB

- **位置**：kernel :869-894（rebase 与散射，无 am≥0 检查）
- **机理**：窗口全为 `-inf` 时 GT/NE 都不命中，argmax 停在初值 -1（ForwardBigKernel :458-460）；rebase 后 `relReg = -1`，散射偏移为负 → **写到 y tile 之前的 UB**。扫描范围内的窗口必非全 pad（PStart/PEnd 已排除），但 -inf 是合法输入。
- **修法**：gather argmax 后 `Compare<LT>(negMask, amReg, zeroReg)`，将 negMask 取反并入 scatter/gather 的 mask（或对 am 做 `Max(am, 0)` + 对应 grad 置 0 的等价处理）。

## 5. P2 —— 卫生问题（第三轮已逐条核实均为真，除 #1 外统一推迟到 golden 验证后清理，见 §7 顺序）

| # | 位置 | 问题 | 处理 |
|---|---|---|---|
| 1 | tiling :66-67, :140-141 | `std::printf("[DBG]...")` 调试残留 | **owner 明确要求保留**，不删 |
| 2 | kernel :180-193 | 14 个从 NCDHW 抄来未用的 pad 偏移成员（dInputActualPad_ 等） | 删除 |
| 3 | kernel :119, :231 | helpBuf_（5120B）从未使用 | 删除 |
| 4 | kernel :115, :223 | argmaxGm_ 绑 origY 全程未用（orig_y 数学上不需要） | 删除 |
| 5 | kernel :353-358 | Forward() 内 argmaxAddr 死变量 | 删除 |
| 6 | kernel :53-57 | GATHER_* 四常量未用 | 删除 |
| 7 | kernel :326-327 | isPad_ 赋值后未用 | 删除 |
| 8 | kernel :602-658 | SplitKernelProcess 三级切窗阶梯不可达（窗口必装得下 UB） | 本期保留可接受，加注释说明；或删 |
| 9 | kernel :44-46, :204-205, :445 | 重复 include | 去重 |
| 10 | kernel :133, :61 | loopNum_、MERGE_BUF_ALIGN 未用 | 删除 |
| 11 | 模板参数 | IS_CHECK_RANGE 收了未用 | 评估去留 |
| 12 | tiling :83-88 | IsCapable 设 split 与 DoOpTiling 重复 | 删（DoOpTiling 是权威） |
| 13 | kernel :873-881 | inHwReg/inWReg 重复 Duplicate 同值 | 顺手清 |
| 14 | kernel :328-329 | vlT1_/vlT2_ 硬编码 256B 向量字长 | 换平台接口 |

## 6. Tiling UT 复查（tests/ut/op_host/arch35/test_max_pool3d_grad_ndhwc_big_tiling.cpp）

框架用法正确（compile info 类型 / IO 数 / 形状顺序 / attr / key 公式 ✓）。必改项：

| # | 问题 | 处理 |
|---|---|---|
| 1 | 两用例 shape 过不了 UB 门控（outBuf=512KB >> availableUb=191488）→ 落 SIMT → key 断言失败 | 换可行 shape（见下） |
| 2 | N=1 用例当前必失败 = P0-6 所致 | 修完 P0-6 后补回 N=1 小 shape 用例 |
| 3 | `[DBG-UT]` 打印 + GetTilingTemplates 枚举段（:99-108） | 删除 |
| 4 | SetPlatformRes("version",...) 两次调用后者覆盖（:96-97） | 合并 |
| 5 | case2 用 "SAME"（pad≠0）——pad 语义已被新 PStart/PEnd 支持，可保留，但补一条 pad=0 对照 | 保留+补 |
| 6 | 缺负用例：non-overlap(k=s=2)、C>128、kv<128、kv≥4096 → 期望 SIMT key | 补 4 条 |
| 7 | CMakeLists GLOB 是否递归收录 arch35/ | 编译验证 |

**P0-6 修复后的可行用例（含 N=1）：**

```cpp
// 用例 A（单核路径, P0-6 修复后）: N=1
xShape={1,4,4,4,32}, yShape={1,1,1,1,32}, ksize={1,4,4,4,1}, strides={1,1,1,1,1}, "CALCULATED", pads=0
// 用例 B（多核均分）: N=64
xShape={64,4,4,4,32}, yShape={64,1,1,1,32}, 同上 attr   // 64 块 → 32 核, 断言全成立
// 用例 C（P0-5 锚点用 kernel 侧 golden 验证, 非 tiling UT）
```

## 7. 验证计划（按序执行）

1. 修 P0-5 → P0-6 → P0-1 → P1-2（都是小改）
2. UT 用例 A/B 过 tiling 断言
3. CPU 仿真 golden：N=1, C=1 与 C=32（concW 路径）、k=2/s=1 pad=0；argmax 区 DumpTensor 核对"每窗口 C 个值连续"布局
4. P0-5 锚点：构造相邻窗 argmax 重合的输入，确认无丢梯度
5. 回归 4 条拒绝路径（UT 负用例 6）
6. 全绿后清理第 5 节 P2 → 提交评审

## 8. 修改记录

| 日期 | 修改项 | 状态 |
|---|---|---|
| 09-07 | P0-2 / P0-3 / P0-4 / P1-1 / P2-1 | ✅ 已修并验证 |
| 09-07 | P0-1 argmaxBufferSize ×C | ✅ 3396a756c 已修（含 grad 覆盖口径修正），本文档第二轮状态过期 |
| 09-07 下午 | P0-5 concW=1（kernel 侧按 k>s 判定 overlap） | ✅ 已修 |
| 09-07 下午 | P0-6 块调度 CeilDiv 方案（host+kernel 两侧，kernel 增尾核处理） | ✅ 已修，UT 增覆盖断言 normal·(used-1)+tail==nX |
| 09-07 下午 | P1-2 argmax≥0 防护 | ✅ 已修：argmax 缓冲初值 -1→0；idxReg 初值 -1→curOriginIndex（全 -inf 窗口 argmax=窗口首元素，与 PyTorch 首次出现语义一致，优于报告的 mask/钳位方案） |
| 09-07 下午 | P0-7【新发现】NDHWC small 模板接收 big 拒收的 shape（如 kv<128），其 key 分发到只剩大 kernel 路径的统一类，小 tiling 喂大 kernel | ✅ 已修：small IsCapable 无条件拒收回落 SIMT（负例 UT 验证 kv<128 → SIMT key） |
| 09-07 晚 | P0-8【第四轮新发现】前向紧凑暂存 + LoadAlign 任意偏移（C 非块倍数时读错位） | ✅ 已修：对齐 v3 按位对齐暂存 + 三参 LoadAlign，UT 增 C=40 用例 |
| | P2 2-14 | ☐ 已核实为真，推迟到 golden 后（#1 debug 日志按 owner 要求保留） |
| 09-07 下午 | UT 必改 1-7（第 6 节） | ✅ 1 过期已修 / 2 ✅ 覆盖断言+N=64 / 3 按要求保留 / 4 ✅ 合并 / 5 已满足 / 6 ✅ 补 4 条负例 / 7 编译已验证 |
| | 验证计划 3-5（golden / 回归） | ☐ 无仿真器，待硬件环境 |

### API 交叉验证结论（第四轮，对照库内已上线算子）

| 假设 | 参照（已上线） | 结论 |
|---|---|---|
| u16 Cast+Pack→Gather→UnPack→Cast（fp16 gather） | max_pool_grad_with_argmax_base_common.h:117-126 | 逐字符一致 ✓ |
| Reg::Div 逐 lane 整除 / Arange 分解 lane | max_pool_grad_with_argmax_nhwc_kernel_common.h:38,193-207 | 同款 ✓ |
| UpdateMask 按 T 元素计数, V_REG_SIZE=256 | bigc kernel computeSizeT2 / v3 repeatElm | 同口径 ✓ |
| Compare<T> mask → Select int32（跨 dtype） | pool_big_kernel_utils.h:146-148 | 同款 ✓ |
| 三参 LoadAlign + AddrReg 块对齐偏移 | max_pool_v3_nhwc_big_kernel.h:405-408 | 修复后同款 ✓ |
| DataCopyPad 逐块对齐暂存 + loop1/loop2 嵌套 | v3 CopyInMultiRows / nhwc_kernel_common.h:476-482 | 修复后同款 ✓ |
| 尾部整寄存器越界读 | v3 ubAvailable 扣 vRegSize + outUbSize+vRegSize | 我方 UB_RESERVED_SIZE=5120B 覆盖，mask 屏蔽 ✓ |

### 遗留风险（待 golden 验证）

- 端到端数值正确性（无硬件/仿真器，所有验证为静态推理 + UT 结构断言 + 库内模式比对）
- NaN 输入下 argmax 取最后出现位置（PyTorch 为首次出现），继承自 NCDHW 实现的既有口径
- 建议 golden 覆盖：C=33/C=40/C=64/C=128/C=200 × fp16/fp32 × pad=0/SAME

## 9. 第五轮复查（2026-09-07）——DataCopyPad 模式语义验证 + 新发现 P0-9

> 本节自带完整证据链（文件:行号），供其他 AI / 评审者独立复核。

### 9.1 第三轮 P0-7 被推翻：P0-8 修复正确 ✓

第三轮曾质疑"`CopyInMultiRows_3D` 的 `dstStride=0` 与 Compute 按 `w·cAlignedC` 寻址不一致"。本轮用库内生产代码定死 API 语义后**收回该质疑**：

**API 语义结论（经生产用例交叉证实）：**
- **默认 PaddingMode(Normal)**：每个 block 落到**下一个 32B 对齐槽位**（块长非 32B 倍数时自动补齐到块对齐），`dstStride` 在其上追加 32B 倍数的额外间隔。本算子场景下 `(cAligned−cDim)·sizeof/32` 恒为 0（fp16 最大 gap 30B、fp32 28B，均 < 32B），dstStride 实际恒 0
- **PaddingMode::Compact**：块**紧凑**排布（无对齐间隙），槽 w 位于 `w·blockLenElems`

**生产证据：**
| 结论 | 参照（已上线，可直接打开核对） |
|---|---|
| Normal + dstStride=0 → 逐 W 槽 32B 对齐 | `max_pool_v3/op_kernel/arch35/max_pool_v3_nhwc_big_kernel.h:220-224`（blockCount=kW、blockLen=channel、dstStride=0、默认模式），其 compute :419-420 按 `CreateAddrReg(j, channelAlign_)` 读 |
| Compact → 紧凑槽位 | 同文件 :231-249 `CopyInMultiRowsContiguous` 用 Compact 暂存，对应 gather compute :452/:478 按 `channelStride = channel·repeatElm`（紧凑）读——Compact 与紧凑偏移**成对出现** |

据此：`CopyInMultiRows_3D`（默认模式 + dstStride=0）与 `ComputeSingleArgmax`（AddrReg 按 cAlignedC）**配套一致**，与 v3 大 C 路径逐项同款。第三轮 P0-7 不成立。

### 9.2【第五轮新发现】P0-9：CopyInGrad 用 Compact，但 gather 偏移按对齐槽位算 → C 非 32 对齐时 grads 读错位

- **位置**：kernel `CopyInGrad`（:407）`DataCopyPad<T, PaddingMode::Compact>` + `BackwardCompute` grads gather（:845-849）
- **机理**：Compact → grads 槽位紧凑，槽 w 在 `w·cDim_`；但 gather 偏移 = `seg·cOutputAligned_ + channel`（gradBase 同）。C 非 32B 对齐时（fp16 C=40：槽在 `w·80B`、读在 `w·96B`）**读错位**。C=16/32/64/128 对齐时两者相等，现有 UT 全部测不出（且 UT 是 tiling 层的，kernel 未执行——见"遗留风险"）
- **库内规律**：Compact 只与"紧凑偏移的 Gather compute"成对使用（v3 小 C 路径）；"对齐槽位暂存 + 对齐偏移 gather"一律用默认模式——见 `pool_grad_common/op_kernel/arch35/max_pool_grad_with_argmax_nhwc_kernel_common.h:489-507`（grads/argmax 暂存：默认 DataCopyPad + gap dstStride，正是本文档第四轮引用的参照文件）
- **修法**：删去 `CopyInGrad` 的显式 `PaddingMode::Compact` 模板参数，改用默认 Normal——一行改动，与生产参照完全对齐；dstStride 公式可保留（恒 0，无害）
- **验证要求**：修后必须补 **kernel 执行级**（CPU 仿真）C=40 用例——tiling UT 无法发现本类问题

### 9.3 给复核 AI 的断言清单（如与库内代码不符请指出）

1. `DataCopyPad` 默认模板参数为 `PaddingMode::Normal`（头文件声明：`kernel_operator_data_copy_intf.h`，见 CANN 9.1.0 aarch64 include；枚举 `enum class PaddingMode { Normal=0, Compact }`）
2. Normal 模式逐块对齐落槽、Compact 紧凑排布——依据 9.1 表中 v3 两分支的 staging/compute 配对关系（这是用"上线算子在非对齐 C 下数值正确"反推的，非官方文档原文；如官方文档另有明文，以文档为准）
3. `CopyInGrad` 当前为 Compact，且 `BackwardCompute` 偏移按 `cOutputAligned_`——两者配对错误
4. P1-3（cover 公式 `dGradCover=(dOutputInner−1)/dStride+1` 在 pad>0 且 2p>k−1 时小于真实输出数，反例 dX=20,k=6,s=2,p=3：真实 11 vs cover 10）**截至本轮仍未修**，op 侧 `DoBufferCalculate` 与 big tiling `splitData2HwPlaneBytes` 两处都需改为 `inputData->dGrad/hGrad/wGrad`
5. P2 状态：owner 要求保留 tiling 内 printf（§5 #1）；其余死代码未清

### 9.4 本轮待办更新（第五轮已全部处理，2026-09-07 14:30）

| 项 | 状态 |
|---|---|
| P0-9 CopyInGrad Compact → 默认 Normal | ✅ 已修（删显式模板参数，一行） |
| P1-3 cover ×2 处换 inputData->dGrad/hGrad/wGrad | ✅ 已修（DoBufferCalculate big 分支 + splitData2HwPlaneBytes）；实为 P0 级：pad≥s+1 时 cover 低估 → argmaxBufferSize 不足 → UB 溢出 |
| P0-10【第六轮新发现·P0-8 引入】CopyInMultiRows_3D loop1SrcStride 误用间隙语义 | ✅ 已修：loop-mode stride 是迭代起点间距（v3:212 用整行 wInDim·C 反推），h 行 stride 由 (wOutput−curKW)·C 改回 wOutput·C；k<wX 且 hIdx≥1 时旧值读错位 |
| UT | ✅ 增 pad=3/s=2 用例（断言 argmaxBufferSize==dGrad³·C·4，旧公式 8192≠16000 可测出）；29/29 通过，全 dtype 二进制编译通过 |
| C=40 kernel 执行级仿真用例（CPU golden，非 tiling UT） | ☐ 无仿真器 |
| P2 清理（§5 #2-#14） | ☐（上轮遗留） |

### 9.5 第六轮补充证据（P0-9/P0-10/P1-3 的实现层定案）

- **Normal/Compact 语义**（dav_3510/kernel_operator_data_copy_impl.h:71-78）：Normal 每块落 32B 对齐槽（dst advance = AlignUp(dstStride·32B + burst, 32B)）；Compact 紧凑排布（advance = burst）且 dstStride 被忽略 → CopyInGrad 的 (cAligned−cDim)·sizeof/32 恒 0 补偿在 Compact 下无效，P0-9 成立；默认模板参数确为 Normal（kernel_operator_data_copy_intf.h:364）
- **loop-mode stride 语义**：ext.srcStride 为块后间隙（GM→UB advance = srcStride + burst，同文件 :67），loop1/2Stride 为迭代起点间距——v3 CopyInMultiRows:212 loop1SrcStride=wInDim·C（整行）+ 块=curkW 相邻，反推唯一自洽解释；P0-10 据此定案
- **CopyOut 核对无恙**：默认 Normal 的 UB 侧块距自动对齐到 cAligned（DivCeil(burst,32)·32），与 [w][cAligned] 暂存一致；ext.dstStride=(wOutput−wActual)·C 在 big 全平面 tile 下恒 0

## 10. 第六轮（2026-09-07）——ST 现场首次失败：偏移塌缩指纹 + Reg::Move 嫌疑

> 用例：max_pool3d_grad_1，x=(4,8,8,8,16)，k=8/s=7 VALID，fp16，key=513 ✓，BlockDim=4 ✓
> 结果：DYN_GOLD = 99.79248046875%，68 个 diff，**STATUS: FAIL**
> 本节证据链完整，供其他 AI 独立复核。

### 10.1 排除 stale build（一度误判，已纠正）

- 第一次 ST：tiling data 中 `argmaxBufferSize=512` = 旧公式 `(dX−1)/s+1=2/维 → 2³·16·4`，当时判断为旧二进制
- 重编译重装后第二次 ST：`gradBufferSize=32, argmaxBufferSize=64` = 新公式 `inputData->dGrad(=1)·cX·indexBytes` ✓ → **P1-3 修复已生效，stale 排除**
- 关键事实：两次运行的**输入数据不同**（第一次 grads/x/y 全 (-1,1)；第二次 x/y (-100,100)、grads (-1,1)），diff 数**完全相同（68）** → 确定性结构 bug，与数据无关

### 10.2 失败指纹（核心证据）

输出 32768 元素，68 diff = 4×17，**每个 N 严格"16 缺 + 1 多"**：
- 16 缺 = 该 N 唯一输出位的全部 16 个 channel 的 grads 都不在 golden 的 argmax 位置（golden argmax 位置散布于 w=0..20 等，非聚集）
- 1 多 = 写在各 N tile 的**第一个元素**（flat idx 0 / 8192 / 16384 / 24576，即 tile 内偏移恰好为 0）
- 只剩 1 个幸存值 → 16 条 lane 写同一地址发生批内竞争（DataCopyScatter 重复偏移无序覆盖）

**逻辑推导**：所有 lane 的散射偏移 `w·cAligned + h·yPlaneHw + d·yPlaneD + cLane` 塌缩为 0，要求同时满足：
1. 前向 argmax = 窗口原点 (0,0,0) 对所有 channel（否则 d/h/w 项会散开）
2. 后向 cLane = 0 对所有 lane（否则通道项会散开）

**旁证（排除"部分正确"）**：缺失数恰为 16/N —— 若有任何 grad 落对，缺失数 < 16。golden 中 channel 4/8 的 argmax 恰好 = 原点（golden 在 idx 4/8 期望非零）——若仅前向坏而 cLane 正常，这两 channel 会碰巧写对、diff 应为 ~28/N 而非 17/N。故 **cLane 必然也塌缩**。
注意：输出大部分为 0，"什么都不写"也能得 99.80% —— 99.79% 无意义，实际散射 0/64 正确。

### 10.3 头号嫌疑：`Reg::Move(cLaneReg, relReg, maskI32)`（kernel BackwardCompute :875 附近）

- **旁证**：已核对全部生产参照（`max_pool_v3_nhwc_big_kernel.h`、`max_pool_grad_with_argmax_nhwc_kernel_common.h`、NCDHW small kernel）——**无一处使用 `Reg::Move`**；它是 backward 中唯一的"非生产原语"
- **假说**：若 Move 为广播/scalar 语义（将 relReg[0]=lane0 的通道号 0 拷给全部 lane）→ cLane 恒 0，与指纹吻合
- **修改建议（无条件执行，消掉嫌疑）**：
  ```cpp
  // 原：
  Reg::Sub(relReg, laneIdxReg, segIncReg, maskI32);   // rel = lane % cCnt = 通道号
  // （grads gather、argmax gather 使用 relReg）
  Reg::Move(cLaneReg, relReg, maskI32);               // ← 嫌疑
  Reg::Sub(relReg, amReg, baseReg, maskI32);          // relReg 被覆盖
  // 改为：
  Reg::Sub(cLaneReg, laneIdxReg, segIncReg, maskI32); // 通道号直接进 cLaneReg
  // （两次 gather 改用 cLaneReg）
  Reg::Sub(relReg, amReg, baseReg, maskI32);          // relReg 只服务于 am 分解
  ```

### 10.4 次级嫌疑与二分实验

| # | 实验 | 判读 |
|---|---|---|
| 1 | `Forward()` 末尾 `DumpTensor(argmaxBuff_.Get<INDEX_T>(), "argmax", ...)`，看 N=0 前 16 值 | 互不相同且在 [0,512)、与 torch indices 一致 → 前向 ✓，bug 在 BackwardCompute；全 0（原点）→ 前向扫描/staged 数据问题 |
| 2 | 把 `laneIdxReg` 经 DataCopyScatter 写入 scratch UB 后 Dump | 全 0 → `Reg::Arange`/`Reg::Div` 链塌缩；0..15 ✓ → 排除 |
| 3 | 检查 staged 窗口数据（前向 CopyIn 后） | 若所有 (d,h,w) 位置同值 → LoadAlign/AddrReg 链或 CopyIn 布局问题（会使 argmax=原点） |

次级嫌疑排序：`Reg::Arange` 是否真产生 0..mk-1（v3 同款用法且上线，概率低）→ 前向 `CreateAddrReg`+三参 `LoadAlign`（第四轮已对齐 v3 :405-408，概率低）→ `Reg::Move`（无生产先例，概率最高）。

### 10.5 给复核 AI 的断言清单

1. 68 diff = 4 N × (1 多 + 16 缺)，"1 多"位于各 N tile 偏移 0 —— 依据两次不同随机数据下 diff 数相同，判定为确定性偏移塌缩
2. 由"缺失恰为 16/N"及 golden 中 channel 4/8 argmax=原点的事实，推出 cLane 与前向 argmax **同时**塌缩；若你认为单靠 cLane 塌缩或单靠 argmax 塌缩也能产生 17/N 的指纹，请给出反例推导
3. `Reg::Move` 在库内生产 pooling kernel 中无使用先例（可 grep `ops-nn/pooling/**/op_kernel` 验证）——若你在库内找到 Move 的生产用法及其语义文档，请修正 10.3 的假说
4. 重编译已确认生效（buffer 32/64），排除 stale；如你认为仍有构建链路问题（如 kernel 二进制与 host 不同步），请指出验证方法
5. 当前最大开放问题：**前向 argmax 是否正确**——10.4 实验 1 的 DumpTensor 是下一步最快路径；若你能从代码静态推导出前向必错/必对，请给出推理

### 10.6 待办

| 项 | 状态 |
|---|---|
| Reg::Move 消除（10.3 改法） | ☐ |
| DumpTensor argmax 二分（10.4 实验 1） | ☐ |
| laneIdx 链验证（10.4 实验 2，视需要） | ☐ |
| 修复后重跑 case 1 + 补 C=40/pad 用例 | ☐ |


## 11. 库内模式对照表（方法论资产：改任何环节前先查此表，库里有就不许自创）

> 教训：P0-11(mask dtype)、P0-13(u16 Pack 破坏源/LoadAlign) 的答案全部在库内已有算子里躺着，
> 自创写法累计消耗了 6 轮真机调试。此后原则：**要实现啥功能，先去库里找同型实现直接抄，抄不到才设计**。

| 环节 | 库内参照（已上线，可直接打开核对） | 本 kernel 位置 |
|---|---|---|
| 前向窗口扫描读连续通道 | `max_pool_v3_nhwc_big_kernel.h:419-420`（srcAddr+CreateAddrReg+LoadAlign） | ComputeSingleArgmax |
| 前向逐元素取max | v3 用 `Reg::Max(res, vd0, res, p0)`；带 argmax 的 fill-vl 归约用 `pool_big_kernel_utils.h ReduceMaxWithIndex` | Compare/Select 链已改 computeType 域（P0-23，§12.3），真机 ST PASS ✓ |
| fp16→fp32 域转换 | `ReduceMaxWithIndex` 全程 fp32 域；Cast 用 allMaskU32（`base_common.h:126`） | 同款 ✓（P0-23 起：DataCopy+UnPack+Cast 链，backward 同款） |
| argmax 写回 UB | `utils.h CalcRealIndex/DuplicateNegInf` 的 StoreUnAlign+Post 两段式 | 同款 ✓ |
| 反向 lane 分解 | `nhwc_kernel_common.h:193-207 GenInitial3DIndices`（Arange→Div→Muls→Sub） | 同款 ✓ |
| 反向 gather argmax | `base_common.h:131-133 GetContinuousInput`（int32 dst + u32 index + UpdateMask<int32_t>） | 同款 ✓ |
| 反向读连续 grad 行 | **v3 `ComputeSingleNorm` 的 LoadAlign 整读**（连续通道勿走 gather） | 同款 ✓（P0-13 教训：u16 Cast/Pack/UnPack gather 链会破坏跨序列存活的寄存器） |
| 重分解 am→y偏移 | `nhwc_kernel_common.h IndexConvNhwc`（Div/Muls/Sub 链，输入全 int32+maskI32） | 同款 ✓ |
| gather+Add+scatter 累加 | `base_common.h:101-108 GradientAcc`（float 全 b32 mask：UpdateMask<int32_t> 同编码） | 同款 ✓ |
| fp16 任意偏移 gather（非连续时） | `base_common.h:117-126`（u16 Pack 三件套，**且 index 寄存器必须计算后立即消费**） | phase-2 恢复 concW>1 时抄 |
| DataCopyPad 按位对齐暂存 | v3 `CopyInMultiRows`（blocks=C通道块+loop1=H+loop2=D，默认 Normal 模式） | 同款 ✓ |
| 尾部整寄存器越界 | v3 `ubAvailable 扣 vRegSize`；本算子 UB_RESERVED_SIZE=5120B 覆盖 | 已核 ✓ |
| dump/调试 | DumpTensor（`kernel_operator_dump_tensor_intf.h`），不可置于循环内（hoist 限制） | 探针 101/102/103/107 |

## 12. 第七~十一轮（2026-09-07/08）——真机排错闭环 P0-14→P0-23：前向 argmax 根因终获 ST PASS

### 12.1 轮次总览（细节见 git log，此处只留结论）

| 轮 | 项 | 结论 |
|---|---|---|
| 7 | P0-14 循环不变 gather 基址 | 反向简化提速 |
| 8 | P0-16 backward 按 `avg_pool3_d_grad_ndhwc_kernel.h` 逐行重写 | GetConCurrentInput/ComputeOutDHWIndex/GradientAcc 式内联 scatter；散射数学两次真机验证 100% |
| 9 | P0-19 VEC_ERROR 根因 | `LocalMemBar` 必须在 `__VEC_SCOPE__` 内、scatter 前 |
| 10 | P0-20/21/22 三连 | Cast<half,float> 偶 lane 抽取→回退 fp16 比较；mask 统一 int32；LoadAlign 弃 AddrReg 改指针折叠（AddrReg 的 stride 是 lane 间距） |
| 11 | **P0-23（§12.2）** | **前向比较链 lane 粒度失配 → 全链改 computeType 域 → ST PASS** |

### 12.2 P0-23 根因（决定性证据：am[c] = am[c-8] − 1）

主 case（x=(4,8,8,8,16), ksize=8³, stride=7, VALID, fp16，单窗口全覆盖）P0-22 后 dump 102：

```
am = [13, 8, 2, 3, 4, 10, 1, 1, 12, 7, 1, 2, 3, 9, 0, 0]
```

对 c=8..15 逐 lane 验证：**am[c] = am[c-8] − 1 八 lane 全中**（13→12, 8→7, 2→1, 3→2, 4→3, 10→9, 1→0, 1→0）。巧合概率 ≈ 16⁻⁸。

机理（唯一同时解释该指纹与 P0-21 期 ours[c]=golden[2c] 的模型）：

1. `Compare<half>` 的结果谓词按**半密度**打包：bit i = 每个 32 位 lane 的低半 = 偶元素 2i 的比较结果（与 P0-20 Cast 偶 lane 抽取同源）；
2. `Select<int32_t>` 按 bit-per-32 位 lane 消费同一谓词 → **lane c 的索引被 channel 2c 的比较驱动**（c=0..7：am[c]=golden[2c]）；
3. c=8..15 的谓词 bit 对应 xReg 元素 16..31 = **下一 w 位置的 channel 0..15** → am[c] = 相应 argmax − 1，指纹全中；
4. 由指纹反推的 golden 预言：golden[0,2,4,...,14] = [13,8,2,3,4,10,1,1]（ST PASS 隐式证实）。

结论：b16 域比较结果谓词与 b32 域 Select 存在固有 2× lane 偏斜，**b16 域比较链永远丢奇数通道**，必须升 b32 域。P0-21 的 mask 修复是真红鲱鱼——偏斜在 Compare 输出打包，与 mask 无关。

### 12.3 修复（逐条对照库内/本文件已上线写法）

`ComputeSingleArgmax` 全链改 computeType(float) 域：

- 读入展宽：逐字抄 backward 已真机验证链 `Reg::DataCopy → Reg::UnPack(u32,u16) → Reg::Cast<computeType,T,ndhwcCastTraitValueToFloat>`（backward :861-864 同款；库内同型：`pool_big_kernel_utils.h LoadOneTensor` 的 DIST_UNPACK_B16+Cast）；
- 比较/选择：`Compare<computeType,NE/GT>` + `MaskXor`（shipped NCDHW ComputeSingleArgmax :298-302 同款）+ max/idx 双 `Select` —— 谓词与 Select 同为 b32 bit-per-lane，**偏斜在构造上不可能**；
- mask 全部 `CreateMask<computeType,ALL>`（shipped NCDHW 同款）；c0 步进改 64 float lane；
- MERGE 分支同步 float 域：maxVal 缓冲改 `Get<float>`，`InitMergeBuffer` 改写 float −inf；lastIdx 改 `LoadUnAlign(vc)`（顺带修复旧"只装 lane0"缺陷）；
- 删除 w0/w1 xReg 探针（使命完成：两参 LoadAlign=顺序 vlds 已由指纹本身证明）。

**ST 结果：主 case 精度 PASS（2026-09-08）。**

### 12.4 dav_3510 向量原语实证坑账（真机+源码双证，长期资产）

| # | 原语行为 | 证据 | 规避 |
|---|---|---|---|
| 1 | `Cast<float,half>` 单寄存器 = 偶 lane 抽取 | P0-20 真机 | 展宽必须先 UnPack（或 LoadDist::DIST_UNPACK_B16 装载） |
| 2 | `Compare<half>` 结果谓词半密度打包（bit i=偶元素 2i） | P0-23 指纹 am[c]=am[c-8]−1 | 比较链全程 b32 域 |
| 3 | `UpdateMask<half>(16)` 仅激活寄存器一半 | P0-21 真机 | per-lane 掩码一律 `UpdateMask<int32_t/float>` |
| 4 | `CreateAddrReg(idx,stride)` 丢弃 idx；stride=lane 间距 | P0-22 真机+源码 | 位置偏移折叠进指针，用两参 LoadAlign |
| 5 | 两参 `LoadAlign(dst,src)` = `vlds NORM` 顺序读 | P0-23 指纹反推 | lane i = src[i] ✓ |
| 6 | `LocalMemBar` 在 `__VEC_SCOPE__` 外 → VEC_ERROR | P0-19 真机 | 移入 scope 内 scatter 前 |
| 7 | DumpTensor 改原子/ctrl 态且不可入标量循环 | P0-11 期 | hoist 出循环 |

### 12.5 待办更新（2026-09-08 广谱全过后更新）

| 项 | 状态 |
|---|---|
| 主 case ST PASS | ✓ 2026-09-08 |
| 广谱 case（v1 + v2_extra 全矩阵） | ✓ 2026-09-08 全 pass（P0-24 后含 C=100/128；覆盖 C=8~128 / fp16/fp32/bf16 / N=1~64 / VALID/SAME/CALCULATED/纯back-pad / 非方核 / kv≤4096 / 多窗口≤1331） |
| 探针 101/102/103/105/107 清理 | ✓ 全部移除（[DBG] host 日志按约定保留） |
| review 文档终稿 | 收尾中（§12/§13 已闭环，剩最终校对） |

## 13. 第十二轮（2026-09-08）——广谱 ST 结果：fp16 grads gather 的 64-lane 上限（C−64 定律）

### 13.1 广谱 ST 结果总览（v2_extra 16 条 + v1）

- **PASS（14/16）**：24(N=40)/25(N=41 尾核)/26(C=64)/29(kv=128)/30(kv=1331)/31(fp32 大窗)/32(非对称 k+s 多输出)/33(s=k−1)/35(back-pad only)/36(fp32 C=12)/37(bf16)/38(SAME s=2)/39(N=64)——大 kernel 的多核/尾核/非对齐 C/重 pad/back-pad/大窗口/bf16/SAME 全链路 ✓
- **FAIL（2/16）**：
  - case 27（C=100，k=(6,6,4)）：36 diff
  - case 28（C=128，k=(5,5,6)）：64 diff
- ⚠️ case 35 的 compare log **缺 Precision 行**（其余用例均有）——需确认是 pass 还是比较环节异常
- ⚠️ **case 25/26 的 compare 段实际比较的是 `dyn_op_max_pool3d_grad_24`**（框架 kernel 名缓存/冲突）——_25（N=41 尾核）与 _26（C=64 边界）**从未被真正比较过**，"26 卡边界 0 diff"不能作为 C−64 定律的边界证据，需重跑核实

### 13.2 根因定律：diff 数 = max(0, C − 64)，缺失通道恰为 channel ≥ 64

对 27/28 的 diff RealIndex 逐个做 `c = idx mod C, am = idx div C` 反解：

| 用例 | C | diff 数 | 缺失通道集合 |
|---|---|---|---|
| 27 | 100 | 36 | **恰好 64~99** |
| 28 | 128 | 64 | **恰好 64~127**（一个不多、一个不少） |
| 26 | 64 | 0 | —（正好卡在边界） |

且 27/28 的所有 diff 均为 `Expected=100 / Actual=0`——**零 extra**。三个特征合起来的唯一自洽解释：

1. **前向 argmax 正确**（若有错会出现写错位置的 extra，实测零 extra；结构性原因：前向 c0 循环 P0-23 起已按 64 float lane 分块，C>64 天然正确）
2. **argmax gather（u32 偏移）、rebase、DataCopyScatter（u32/maskF32）对全部 lane 正常**
3. **反向单批 `mk = C` lanes 超出 b32 域 64-lane 物理上限**：grad 读是连续 `DataCopy(128 halves) + UnPack(u32←u16) + Cast`（P0-16 链，**不是 u16 gather**——u16 gather 链 P0-13 已删）；`UnPack` 只能把 256B 寄存器**低 64 个 half** 展宽成 64 个 b32 lane，且 `UpdateMask<int32_t>(>64)`/gather/scatter 都只有 64 条物理 lane → channel ≥64 的 grads "无声消失"（与"零 extra、纯缺失、缺失恰为 [64,C)"的指纹完全吻合）

铁证 = **前向/反向不对称**：同一套 64-lane 原语，前向分块（对）、反向不分块（丢 c≥64）。与 §12.4 坑账 #3（`UpdateMask<half>` 仅激活半寄存器）同族：**dav_3510 上 b32 域单批有效 lane 上限为 64（一个 256B 寄存器）**。

坑账 #8：**b32 域单批 per-lane 操作（UnPack 展宽/掩码/gather/scatter）有效 lane ≤ 64；C>64 的通道维必须分块**（fp16 与 fp32 同构受限——fp32 连续 `DataCopy` 一次也只装 64 个 float，**fp32 C>64 同样需要分块**，现有 fp32 用例最大 C=16 故未暴露）。

### 13.3 修复：fp16/bf16 路径按 64 lane 分块（concW==1，overlap-only）

```cpp
// BackwardCompute 内层（concW==1 时 seg 恒 0）:  557a6732f 已实现
constexpr int32_t BATCH_LANE_CAP = 64;   // b32 域单批 lane 上限（实测+构造性）
for (int32_t cBase = 0; cBase < cCnt; cBase += cCap) {   // cCap = 64/concW
    cChunk = min(cCnt - cBase, cCap);
    mk = conc * cChunk;                                    // ≤ 64 ✓
    __VEC_SCOPE__ {
        // seg 分解模数改 cChunk；cLane = lane%cChunk + cBase（全局通道号）
        // grads：连续 DataCopy(gradAddr + gradBase + cBase)（fp16 走 UnPack+Cast，**不是 u16 gather**）
        // argmax 槽位 = seg*cCnt + cLane + amBase；散射偏移用全局 cLane ✓
    }
}
```

- C ≤ 64 时单块（cChunk=cCnt），行为与修复前**完全一致**（0-7/24-39 已过用例零回归风险）
- fp32 同样分块（fp32 连续 load 单寄存器也只有 64 lane）；fp32 C=128 用例可作回归补充
- 非重叠 `concW>1`（phase-2 不可达）：cCap=64/concW 兜底，但 conc>1 的 grads 跨窗连续读本身有对齐前提，留 TODO
- 修后回归：case 27/28 diff 应归零；**case 25/26 因 compare 段比的是 _24，需单独重跑**

### 13.4 待办更新（2026-09-08 收尾）

| 项 | 状态 |
|---|---|
| 13.3 分块修复 | ✓ 557a6732f（fp16/fp32 同走 cBase 分块；C≤64 单块行为不变） |
| case 27/28 重跑归零 | ✓ 全 pass（含重跑核实的 _25/_26/_35） |
| 补 fp32 C=128 用例 | ☐ 可选（fp32 已同构分块，逻辑上与 fp16 同证；留待 case 集扩充） |
| 坑账 #8 补录 | ✓ §13.2（修正版：上限在 b32 域/UnPack，非 u16 gather） |

### 13.5 遗留清单（phase-2，不阻塞交付）

1. **CopyInGrad 潜在缺陷**：`dstStride=(cOutputAligned_-cDim_)*sizeof(T)/32B` 只在 (cAligned−cDim_)·sizeof(T) 为 32B 整数倍时可表达；**多窗口 + C 非 16 对齐**（如 C=33/40）时暂存行距与 backward 的 cOutputAligned 步进不符——当前 case 集未覆盖该组合（非对齐 C 均单窗口），扩 case 前须修
2. Split/MERGE 路径（SplitKernelProcess）：phase-1 gate 保证窗口整装（NoSplit 恒真），MERGE 分支为死代码，保持与 NCDHW 参照同构待 phase-2 激活
3. 非重叠 concW>1 backward（P0-5 关闭）：分块后 cCap=64/concW 已兜底对齐前提，激活时按 §11 表抄 u16 gather 三件套
4. helpBuf_（5120B）：探针全清后仅余分配（兼作读越界缓冲垫），phase-2 性能优化时一并处置
5. 性能优化整体移交同事（本版 correctness-first）

## 14. 阶段 A 性能优化实施记录（2026-09-08/09，分支 opt）

### 14.1 已交付优化（全部真机验证）

| # | 优化 | 提交 | 收益 |
|---|---|---|---|
| A1/A2 | 整图驻留：tiling 覆写 inputBufferSize 为整图字节（双缓冲+merge 装得下才启用），kernel 等值判定驻留，ForwardWholeTile 每 n 一次整图 DMA | 6729e6cbf/60e240fe4 | MTE 流量 ↓ (k/s)³（最高 27×）；逐窗 DataCopyPad+PipeBarrier 标量开销全消 |
| A4 | 扫描比较链数据留 T 域 + 谓词 MaskUnPack 升 b32 密度 | d9f71374d | 每元素省 UnPack+Cast 两条（-22%），fp16 c0 单轮 |
| 收尾 | 单窗路径 Reg::Max（v3 同款）+ H 行基点外提（免逐元素 Duplicate 全平索引）；删全部 [DBG] printf/P0 叙事注释；tiling 去 BISECT kill switch | dc7c7ba67 | -1 条/元素 + 交付卫生 |

### 14.2 路径矩阵（交付形态）

| 路径 | 触发 | 覆盖 case |
|---|---|---|
| 驻留单窗 | N==1 且单 n/核 且整图装得下 | _0~_6/_15/_26/_29~_38/_42~_62 大部分 |
| 逐窗回退 | N>1（P0-26 门控）或整图超 UB | _1/_7/_24/_25/_39/_51、_10(16³) |
| SIMT | C>vR/2、kv<128 或 ≥4096、非 overlap | 18 条 gate 边界 case |

### 14.3 P0-26~34 排错指纹归档（全实证）

| 项 | 指纹 | 根因/处置 |
|---|---|---|
| P0-25 单缓冲赛跑 | N>1 首 n 对后续错、tile 前部 100 换位 | 驻留路径必须双缓冲（PipeBarrier 不兜 VEC 读完成） |
| P0-26 N>1 驻留 | 双缓冲仍挂（_1/_24/_25） | **根因未闭环**，安全门：N==1 才驻留 |
| P0-27 A4 回归 | C>64 全挂（_11/27/28/41） | b16 域 c0 步长须 min(vlT,64)——int32 索引路径 lane 上限 64 |
| P0-28 bisheng 崩溃 | exit 139 可复现，与指令无关 | RegTensor& 跨函数传参触发前端 SEGV——改为函数内生成消费 |
| P0-29 A3 wFactor | _32 count=128 丢 lane | wFactor 按索引域 64 算（v3 同款 repeatElm） |
| P0-31/32 | _4/_33(32)/_32(6400) 组内窗塌缩 | count<64 部分激活谓词 + 4 窗打包 lane 语义均未证——门控收紧 |
| P0-33 bf16 | _49(800) 同塌缩 | bf16 过 u16 gather 三件套失败 |
| P0-34 | _55(3200)/_58(8) fp16 C32 wF2 满组塌缩；尾组窗正确 | **A3 从未真机通过**（此前证据 _9=SIMT/_4=单窗系误读）——整体关闭，死代码保留 |

### 14.4 坑账增补（#9~#11）

| # | 原语行为 | 证据 |
|---|---|---|
| 9 | b16 数据域扫描的通道分块上限由 int32 索引 lane 数（64）决定，非 vlT(128) | P0-27（C=128 fp16 丢通道 64..127） |
| 10 | RegTensor& 不得跨函数传参（bisheng 前端 SEGV，exit 139 可复现） | P0-28 四刀二分 |
| 11 | u16 gather 三件套（Cast+Pack+Gather）多窗打包 lane 语义：fp16-2窗外全形态塌缩（4窗/bf16/2窗fp16均实证失败） | P0-31/32/33/34 |

### 14.5 遗留（phase-2）

1. **A3 多窗打包根因闭环**：探针方案——dump patLocal/idxReg 定位塌缩在模式生成段还是存储段；若 Gather<b16> 语义问题，改法现成（gather 后 UnPack+Cast，backward 同款）。收益：C≤32 多窗扫描 ÷2~4
2. **P0-26（N>1 驻留）根因**：三个假设待验，需 N=2 最小复现 + probe
3. 13.5 原有 5 项不变
4. **perf 采数**：SIMT vs 驻留单窗 ms 对比（交付口径：不低于库内 3D 标杆 pool_3d_big_kernel_ndhwc + 整图 DMA 增量）

### 14.6 交付状态

- 61/61 case 全绿（含 7 条分支覆盖补齐 + 8 条边界覆盖补齐）
- UT 29/29；binary build SUCCESS；探针/printf/P0 叙事注释全部清零
- case 集：`max_pool3d_grad_st_cases_final.csv`（61 条，git 跟踪）
- 基线分支：`feat/max-pool3d-grad-ndhwc-big-kernel-baseline`（全 pass 纯正确性版）
- 优化分支：`feat/max-pool3d-grad-ndhwc-big-kernel-opt`（本版）

### 14.7 大 shape 补充验证（2026-09-09 收官）

**包络边界实证**：phase-1 整平面驻留设计（y tile = D·H·W·C·4B 驻 UB）限制输入 ~15 万元素；
112×112/224×224 级视频 shape 全撞 totalBufferSize 门（y tile 16~200MB）掉 SIMT——属设计边界
非缺陷，覆盖需 phase-2（HW 切分/多核）。

**包络内最大化 6 case（63-68，全部 BIG + ST PASS）**：

| case | shape | 最大化维度 | 窗口数 |
|---|---|---|---|
| 63 | (1,8,14,14,8) k=6³ s=1 | 矩形窗口数冠军 | 243 |
| 64 | (1,11,11,11,16) k=6³ s=1 | C=16 立方 | 216 |
| 65 | (1,24,8,8,16) k=(8,4,4) s=2 | D 维深时序 | 81 |
| 66 | (8,10,10,10,16) k=6³ s=1 | N=8 批量 | 125/n |
| 67 | (1,10,10,10,16) fp32 | fp32 大窗 | 125 |
| 68 | (1,7,7,7,64) k=(5,5,6) | C=64 满 lane | 18 |

**附带结论**：243 窗 case 验证了 maxCount 门内 SplitKernelProcess 仍为死代码（单窗口
≤ maxCount），MERGE 分支零覆盖状态不变（§13.5-2 遗留）。

### 14.8 最终交付状态（更新）

- **67/67 case 全绿**（SIMT 边界 18 + 大 kernel 49：含 6 条包络内大 shape）
- 提交：`d36184c5a`（case 集）← `ac79b1060`（§14 文档）← `1e5d37882`（A3 关闭）

### 14.9 A3 复活（2026-09-09 追记，P0-35）

**两刀闭环**（探针驱动）：

| 刀 | 探针证据 | 根因 | 修复 |
|---|---|---|---|
| d28a8635e | 111/112 全零（Arage/Div 手搓链） | 寄存器域 Arange/Div 模式生成在本上下文产出全零 | 换 shipped `GenGatherIndexTwoDim` 写 helpBuf + `LoadAlign` 装载（v3 small_c 生产同款） |
| ebd714cd9 | gen 修好后 117 仍全零 → v3 实验 PASS | **`UpdateMask<T-b16>(count)` 掩码失效**（坑账 #3 第三次） | `CreateMask<T, ALL>`（满组 count==64 恰为满寄存器，与单窗已验证路径一致） |

修复后 A3 路径 **100% shipped 写法**；67/67 全绿（含 fp16 C=32 满组 A3 的全部 case）。

**当前 A3 门控**：fp16 + VALID + 满组（wFactor*C==64，即 C=32 wF=2）。未开放：bf16/fp32
（P0-33/34 期在旧掩码下的失败需用新掩码复测）、C=16 wF=4（P0-32 旧失败同理）——
若复测通过则门控逐步放开，每档一轮 ST。

### 14.10 坑账 #12（增补）

| # | 原语行为 | 证据 |
|---|---|---|
| 12 | **b16 域 per-lane `UpdateMask<T>(count)` 掩码在打包路径全面失效**（count=64 满组亦然）；满组一律 `CreateMask<T, ALL>`，或 int32 域 UpdateMask | P0-35：同代码仅换掩码 _58 FAIL→PASS；与坑账 #3（半寄存器激活）同族但更广 |

### 14.11 更新遗留

- ~~A3 多窗打包根因闭环~~ ✓（本节）→ 剩余：门控扩展复测（bf16/fp32/C=16）、滑窗、P0-26、多核、perf 采数

### 14.12 P0-36 门控扩展全量通过（2026-09-09 终稿）

| 档 | 变更 | 验证 case | 结果 |
|---|---|---|---|
| 1 | +bf16 | 49/62/58 回归 | ✓ |
| 2 | +fp32（dtype 门控移除，全 dtype 开放） | 69（新增 fp32 C=32 满组首验）/50/67 | ✓ |

**A3 最终门控**：VALID + 满组（wFactor*C == 64，即 C=32 wF=2）——dtype 全开放。
坑账 #11 中 bf16/fp32 的失败结论修正为"坏掩码时代假象"（P0-33/34 的失败均在
UpdateMask 时代，CreateMask 后全部通过）。剩 C=16（wF=4）档未开——P0-32 的 4 窗
失败同样属坏掩码时代，但 wF=4 时 count==64 仍是满组，CreateMask 复测预期可过，
留 phase-2 或继续扩（一行门控）。

最终交付：**68/68 case 全绿**；A3 覆盖 C=32 全 dtype 多窗满组。

### 14.13 P0-36 档 3：C=16（wFactor=4）通过——A3 门控全开放（终）

C=16 全家（32/33/42 满组+尾组混合、4 回退）全绿。P0-32 的 4 窗塌缩确认为坏掩码假象。

**A3 最终门控**（收敛）：`VALID && (wFactorRaw * C == 64) && (wArgmax >= 2)`，尾组逐窗回退。
覆盖：C∈{16,32} 全 dtype 多窗满组；收益 C=16 扫描 ÷4、C=32 ÷2。

### 14.14 交付终态（最终）

- **68/68 case 全绿**（含 69 fp32 C32 新增）
- 路径：驻留+A3（C16/32 多窗满组）／驻留单窗（C=64/pad/尾组）／逐窗（N>1/超UB）／SIMT
- 性能兑现（相对 baseline）：整图 DMA（MTE ↓(k/s)³ 最高 27×）+ 逐窗标量消除 + A4 T域扫描
  -22%/元素 + **A3 多窗 ÷2~4**——全部叠加于 N=1 多窗 case
- 坑账 12 条（#12 新增：b16 UpdateMask 打包路径失效，CreateMask<ALL> 强制）
- P0-26（N>1 驻留）、滑窗复用、多核、perf 采数 → phase-2

### 14.15 终局：70/70 全绿，A3 全组合闭环（2026-09-09 最终提交）

case 70（C=8 wF=8 八窗满组）/71（fp32 C=16 wF=4 满组）通过——A3 在**所有合法
(C∈{8,16,32}, dtype, wFactor) 组合**上真机闭环，包括此前风险最高的 8 窗打包。

**验证矩阵终态：70/70 case**。大 kernel 阶段全部工作完成：
- 正确性：全 dtype/路径/pad/N/边界，含 gate 两侧
- 性能：整图 DMA + 标量消除 + A4 + A3（÷2~8 by C 档），N=1 多窗全 dtype 覆盖
- 资产：坑账 12 条、§11 对照表、P0-26~36 完整指纹链

phase-2 移交不变：perf 采数 / P0-26 / 滑窗 / 多核 / MERGE 激活。

## 15. P0-38：C 轴 tile——cX > vReg/bytes 不再回退 SIMT（2026-09-11）

### 15.1 方案：输出侧 C 切块（复用既有五级分解），非 v3 SPLIT_C

用户需求：C>128（fp16）能否 big kernel。分析结论：**argmax/scatter 逐通道独立，
tile 间零交互**，故选输出 tiling 而非 v3 式 kernel 内 SPLIT_C（SplitChannelProcess
需要 kernel 内改搬运粒度；输出 tiling 只动 tiling 层，寄存器路径零改动）：

- tiling：`chunk = min(cX, vReg/bytes)`（fp16/bf16=128，fp32=64）；
  `cOutputInner=chunk, cOutputOuter=ceil(cX/chunk), cOutputTail=余数`；
  `totalBlocks = nX × cOutputOuter` —— N→C→D→H→W 五级分解与 ScalarCompute
  均为既有设施，kernel 入口零改动。
- **cX ≤ chunk 时 cOutputOuter==1，与历史行为逐字节一致**（含 P0-37 待验
  case 11/27/28/40/41 的单 tile 配置不受影响）。
- 尾 tile（cOutputTail < chunk）驻留等值判定失败（wholeTileBytes 按 tile 实际
  cOutputAligned_ 计算，更小）→ 自动回退已验证的逐窗路径，正确不驻留。

### 15.2 kernel 侧语义拆分：cDim_（GM）vs cOutputActual_（UB）

- `cDim_` 保持全量 C：仅用于 GM 编址/跨距（CopyInGrad/CopyOut/CopyInMultiRows_3D
  的 GM src/dst stride、CalcKernelSize 的 curInOffset、tileInOffset）。
- 全部 UB 布局改用 tile 本地量：窗口暂存行距 `cOutputAligned_`、argmax 行距
  `cOutputActual_`、grad 缓存行距 `cOutputAligned_`、y tile 行距 `cOutputAligned_`、
  A3 模式生成维度 `cOutputActual_`、反向 `cCnt = cOutputActual_`。
- 搬运 stride 单位（dav_3510 `CopyGmToUbufAlignV2/CopyUbufToGmAlignV2` 定论，
  坑账新增依据）：**DataCopyPad GM 侧=字节，UB 侧=32B 块**（`align32(blockLen)+
  stride×32`；cOutputAligned_*bytes == align32(cOutputActual_*bytes) 恒成立，
  故 UB 侧 dstStride 恒 0 可行）；LoopMode 双侧=字节。分块搬运新增
  `srcStride = (cDim_-cOutputActual_)*bytes`（GM 侧行内跳过其余通道）。
- 整图驻留判定从 Init 移到 ScalarCompute（需本 tile 实际 C）；merge/池容量按
  chunk 计（`tilingData_.cOutputInner`），与 tiling 侧 wholeTotalSize 口径一致。

### 15.3 tiling 侧改动

- IsCapable：删除 `cX <= cLimit` 拒绝条件（kv 门与 overlap 门不变）；
  IsCapable/DoOpTiling 均先设 `split.cOutputInner = chunk` 再 DoBufferCalculate。
- `argmaxBufferSize` 公式 `inputData->cX → splitData.cOutputInner`（布局
  [windows][cChunk]；原 cX 仅在 cOutputOuter==1 时等值——**此为必改点**，
  否则 C=256 时 argmax buffer 按 256 通道申请直接翻倍）。
- `splitData2HwPlaneBytes` 改按 chunk（grad 用 cAligned，index 用原值）。
- 修正历史笔误：`inputData.inputBytes` 字段不存在（未编译过的提交引入），
  改 `ndhwcBase->GetBaseData().inputBytes`。
- DoBufferCalculate/SetTilingData 的 `useBigKernel/isBigKernel` 条件去掉
  cX 项（C 任意，仅看 kv ≥ 128）。

### 15.4 UB 边界（新 case 形状依据，UT 平台 availableUb=191488）

y tile（fp32 累加×双缓冲）为主约束：`DHW × cAlignedChunk × 4B × 2 ≤ 191488`
→ fp16 C=256 时 DHW ≤ ~185。故选 (1,5,5,7)（DHW=175，k=(5,5,7) kv=175）：
outputBufferSize=89600，backwardSize=180224，wholeTotalSize=180224 ✓。
注意 `nOutputInner==1`（每 block 单 n）——y/grad buffer 与 N 无关，N 只扩
block 数：N>1 × C-tile 可行（如 (2,5,5,7,256)→4 blocks），只是 N>1 驻留门
关闭走逐窗路径（P0-26 安全门，正确性不受影响）。

### 15.5 验证状态

- **UT：17 case 全绿**（本 suite；全文件 37/37），其中 C-tile 8 case + 单 tile 回归 2 case。
  每个 case 钉死 kernel 消费的**全部 tiling 字段**：cOutputInner/Outer/Tail、
  totalBlocks=nX×cOuter、argmaxBufferSize=[windows][chunk]×4、inputBufferSize
  （含驻留覆写值=DHW×cAlignedChunk×bytes）、gradBufferSize、outputBufferSize——
  手工推演表逐一吻合（fp16/bf16 chunk=128、fp32 chunk=64；cAligned 16/8 对齐）。
  回归 case（C=128 单 tile / C=100 cAligned=112）验证 cX≤chunk 时与历史配置
  **逐字节一致**。tiling 侧出包前已穷尽验证；后续仅 kernel 侧可用 -d 迭代。
- 关键不变量（已证）：wholeTotalSize ≤ 逐窗 totalBufferSize 恒成立
  （wholeFwd=4×DHW×cAligned < bwd=8×DHW×cAligned+2×grad），故 IsCapable 通过
  ⟹ DoOpTiling 驻留覆写后 totalBufferSize 必 ≤ availableUb，无越界窗口。
- kernel 编译：ascend950 三 dtype bisheng 编译通过（单文件 ~1200 行）。
- **ST 待验（明日）**：case 72(fp16 C=256 双满 tile 驻留)/73(bf16 C=192 满尾
  混合)/74(fp32 C=128→64×2)/75(fp16 C=300 尾 44 非 16 对齐——grad/y 行距
  padding 路径)/76(fp16 C=256+front-pad+stride2 双窗)/77(fp16 C=256×N=2
  四 block 逐窗)。
- 注意：P0-37 的 case 40（fp32 C=128）在 cLimit 修正为 64 后本应回 SIMT，
  P0-38 使其走 64×2 双 tile 路径（与 case 74 同构）；case 41（bf16 C=128）
  仍为单 tile（chunk=128）。
- 风险声明：满 tile (C=128) 的寄存器路径与 P0-37 待验 case 11/27/28 同构——
  若 P0-37 case 失败，本批 case 同因失败；反之亦然（同一闭环）。

### 15.6 遗留

- N>1 × C-tile 走逐窗路径（P0-26 驻留门），若 P0-26 闭环可自然升级为驻留；
- A3 在尾 tile C∈{8,16,32,64} 时可用（模式按 cOutputActual_ 生成），未加 ST case；
- perf：C-tile 使 argmax/grad/y 缓存 ÷(cX/chunk)，MTE 流量不变（每 tile 只搬
  自己的通道切片），寄存器扫描次数不变（总量摊到 tile）；多出 (cX/chunk−1) 次
  整图/逐窗循环的标量开销，预期远小于 SIMT 回退。

### 15.7 ST 终态：全绿（2026-09-11 闭环）

- 插曲：首次上机六个新 case 全落 SIMT——指纹为旧门拒绝（`cX=256 > 128`），
  根因是**部署错包**；安装正确包后全部转大 kernel 并 PASS。
- **case 72–77 全部 PASS**（fp16 C=256 双满 tile 驻留 / bf16 C=192 满尾混合 /
  fp32 C=128 64×2 / fp16 C=300 尾 44 非 16 对齐 / C=256+front-pad+stride2 /
  C=256×N=2 四 block 逐窗）——C 轴 tile 三层风险（tile 机制 / chunk=128 寄存器
  / 尾 tile 对齐+pad+N>1 组合）全部真机闭环。
- P0-37 待验 case 11/27/28/40/41 同批通过（满 tile C=128 与 C=100 同一闭环）。
- **验证矩阵终态：76/76 case**（0–77 编号，历史缺口 14/44）。C>128 场景不再
  回退 SIMT，设计书分支①覆盖扩展至任意 C（受 UB 上限约束，超大 shape 仍按
  totalBufferSize 门自然回退）。

### 15.8 覆盖缺口收口（2026-09-11 复盘补充，case 78–82）

有限样例集只能证明"覆盖内正确"。复盘组合矩阵后补 5 条收口已知缺口：

| case | shape | 补的缺口 | totalBuf |
|---|---|---|---|
| 78 | (32,5,5,7,256) fp16 | **多 loop × C-tile**：totalBlocks=64>40 → normalCore=2，同核两 loop 切换 cAxisGradOffset_（0→128），驻留门关闭走逐窗 | 180224 |
| 79 | (1,4,5,9,160) fp16 k=(4,5,7) VALID | **A3 在尾 tile**（§15.6 挂账项）：满 tile C=128 驻留单窗 + 尾 tile C=32 A3 wF=2 满组 + 尾组(1窗)单窗回退——一 case 三路径 | 187392 |
| 80 | (1,5,5,7,300) fp16 k=(5,5,6) s2 pad1 | **尾 tile 非对齐 × pad 裁剪窗**组合（75 是 VALID，76 是满 tile） | 181248 |
| 81 | (1,1,12,12,32) fp16 k=(1,12,12) | **curKD=1 薄层边界**（既有 case 全 kD≥2）+ k=i 精确驻留 | 37248 |
| 82 | (1,5,5,7,100) fp32 | **fp32 尾 tile**（chunk=64→64+36，cAligned=40，blockLen=144B 非 32B 对齐路径）| 90368 |

**range 结论：不需要变**。理由：(1) kernel 与 golden 消费相同 dtype 位型，
range 只改变被比较的数值，不影响比较语义；(2) (-100,100) 跨零已覆盖全负窗
（-inf 初值路径）；(3) grads (-1,1) 最坏累加 ~216 窗 × 1 = ±216 远离 fp16 上限，
fp32 累加 + RINT 使两侧输出近位等价，0.001 容差已被 76/76 实证。

**已知不可达语义（记录为限制）**：NaN/±inf——range 生成器无法注入。kernel 的
NaN 路径（nanMask = x≠x 异或强制更新）从未上硅验证；若 ST 框架支持特殊值
注入可补一条，否则在交付说明中声明"NaN 语义未验证"。

**验证矩阵终态：81 case**（0–82 编号，历史缺口 14/44）。

### 15.9 极值/空 tensor 调研与 inf 用例（2026-09-11，case 83–86）

**调研结论**：
- 框架侧：ttk 新格式有一等极值支持（`bnd_*_edge_inf` 用例族、`inf_or_nan`
  开关、三元组 range）；stc 旧格式（本 op 用）库内无先例——inf 用例采用
  **range 溢出注入法**：x 取 (65000, 66000) 等 range，fp16 cast 时 >65504
  的值自然溢出为 +inf（生成器若做 clamp 则退化普通有限值用例，需现场确认
  生成器行为；若框架支持 inf 字面量/开关可直接替换 range 写法）。
- 空 tensor：pooling 族无任何算子做 0 维 ST 用例；本 op 的 CheckInputShape
  对 dim=0 **报错拒绝**（tiling base，全模板共用，先于模板分发）——算子级
  既有行为，不由 big-kernel 分支变更；若 SE 要求空进空出需另立算子级需求。
- 其他极值：x 只参与比较不参与算术，subnormal/near-max 有限值与普通值
  比较语义同型（同 dtype 位型），无需专门用例；grads 保持 (-1,1) 有限，
  y 输出有限，0.001 容差不受 inf 用例影响。

**inf 用例（shape (1,6,6,8,32) k=(4,6,6) VALID，9 窗、驻留+A3(wF=2)+尾组单窗）**：

| case | x range | 语义验证点 |
|---|---|---|
| 83 | (65000, 66000) | **混合 +inf/有限**：首个 +inf 胜出（GT 严格比较，后续 inf 不更新）——前向/A3/反向三路径的 inf 位型穿透 |
| 84 | (70000, 80000) | **全 +inf**：argmax=窗口原点（首现语义） |
| 85 | (-80000, -70000) | **全 -inf**：argmax=原点（ST guide §112 记录的语义首次上硅验证） |
| 86 fp32 | (3.3e+38, 3.45e+38) | fp32 域混合 +inf（免 Cast 路径，与 b16 域分别覆盖） |

**仍开放**：NaN 注入（多 NaN 窗的 argmax 归属——kernel 现为"最后 NaN 更新"
（nanMask 恒真），golden 若为首个 NaN 则需 kernel 侧 -d 修；注入机制待框架确认）。
**验证矩阵终态：85 case**。

### 15.10 极值终态：85/85 全绿（2026-09-11 闭环）

case 83–86 全 PASS：混合 +inf/全 +inf/全 -inf/fp32 混合——inf 位型在
驻留/A3/逐窗三路径的穿透、argmax 首现语义（GT 严格比较）、全 -inf 窗取
原点（ST guide §112 挂账语义首次上硅）全部真机闭环。range 溢出注入法
确认有效（生成器不做 clamp）。

**验证矩阵终态：85/85**。正确性主张升级为："除 NaN 注入外，设计范围内
全组合（dtype × C × N × pad/stride × 路径 × 极值 inf）真机验证通过"。
NaN 语义（kernel=最后 NaN 更新 vs golden=首现）为唯一记录在案的开放项，
修复路径 kernel 侧 -d。

## 16. P0-26 破案关闭（2026-09-11，三个月悬案终结）

**根因**：`ForwardWholeTile` 的 n 偏移 `nOffset = globalN × inHw` 少乘 `dOutput`
（inHw=H×W）——N==1 时 nOffset 恒 0 隐形；N>1 驻留时 core k 从 flat=`k×H×W` 处
读 x（应为 `k×D×H×W`），argmax 扫错平面。与 CalcKernelSize 的正确写法
（×D×H×W）一行之差，A1/A2 驻留上线日起潜伏。

**指纹解码**（case 87 (2,6,6,6,32)，diff 58/13824=99.5804% 精确吻合）：
- 全部 diff ≥ 6912（n=1 区）——n=0 完美
- 值集合 {0,100} 互换 = 值对位置错（F-p 指纹 → argmax 错位）
- 58 = 2×29：29/32 通道 argmax 移位，3 通道碰巧不变

**排查方法论复盘**：首测即中——三档 N 对照矩阵里 case 87（单 loop）失败，
当场证伪头号假设 H1/H1'（跨 loop TBufPool 竞争）；单 loop 多核也错 + 指纹
是位置错非数据污染 → 直指前向读址而非同步。TBufPool Reset 归零交替状态的
源码分析仍成立（真实风险留档），但不是本案元凶。

**修复**：一行 `× dOutput`。三档 N∈{2,8,64}×20 全绿。

**红利**：驻留门整体删除（N==1/单 loop 两条件移除，ScalarCompute 仅保留
inputBufferSize==wholeTileBytes 等值判定）——N>1 全量升级整图驻留
（MTE ↓(k/s)³ 扩展到多 batch）；P0-39 多核前向的前置雷区排掉。
**验证矩阵 86 case**（新增 case 87 (N=2) 常驻）。
