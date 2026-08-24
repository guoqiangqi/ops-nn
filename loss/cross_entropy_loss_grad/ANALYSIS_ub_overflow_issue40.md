# cross_entropy_loss_grad UB 越界问题分析报告（issue #40）

## 结论速览

| 问题 | 结论 |
|------|------|
| **① CANN 包中该算子代码日期** | 对应 ops-nn 提交 **`d600582bf`（2026-06-04，"revise kernel compile options"）** 的状态；有效时间窗为 **2026-06-04 ～ 2026-07-06**（下一笔 `format cpp` 之前） |
| **② 导致 UB 越界的提交** | **`2f541bc3e`（2025-12-21，"代码同步"）** —— 该提交落地了 arch35(ascend950/regbase) 的 weight_not_none kernel 实现，其 UB 缓冲分配量超出 host tiling 的每列预算 `bufferNum`，在大 col + weight + label_smoothing 场景导致 UB 越界。根因公式最早可追溯到 init(`e11fe07f38`, 2025-09-28) 的 host tiling，但当时 kernel 为空壳、bug 尚不能触发 |

---

## 一、环境与对象

- CANN 包：`cann-9.0.0-beta.2`
- CANN kernel 路径：`opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/cross_entropy_loss_grad/arch35/`
- ops-nn 仓：`gitcode.com/cann/ops-nn`（upstream，已 fetch 到最新 `22294b34b`）
- 算子目录：`loss/cross_entropy_loss_grad/`（kernel: `op_kernel/arch35/`，host: `op_host/`）
- 目标架构：arch35 = ascend950 / DAV RegBase

> 说明：CANN 包只发布 kernel 头文件源码，host tiling 仅有编译产物；因此版本比对以 arch35 kernel 头文件为准。

## 二、问题①：CANN 包代码日期

对 CANN 包 arch35 目录下 6 个 kernel 头文件与 ops-nn 各历史提交逐一做「忽略空白/空行」diff，结果一致：

| 文件 | =2f541bc3e(12-21) | =d600582bf(06-04) | =5db915191(07-06 format) | =5efcc72bb(08-14 rename) |
|------|:--:|:--:|:--:|:--:|
| base.h | 0 | **0** | 169 | 190 |
| full_load.h | 0 | **0** | 160 | 254 |
| weight_not_none.h | 2 | **0** | 136 | 178 |
| weight_none.h | 0 | **0** | 46 | 46 |
| tiling_key.h | 0 | **0** | 28 | 28 |
| tiling_data.h | 0 | **0** | 0 | — |

- CANN 包 kernel 与 `d600582bf`（2026-06-04）**完全一致**（忽略格式）。
- 与 `5db915191`（2026-07-06 "format cpp"）**不一致** → CANN 包代码在该 clang-format 提交**之前**。
- arch35 kernel 的提交序列：init(2025-09-28) → 代码同步(2025-12-21) → 裸指令整改(2026-02-06) → **revise compile options(2026-06-04)** → format cpp(2026-07-06) → rename APIs(2026-08-14)。`d600582bf` 是 CANN 快照前最后一次实质性 kernel 变更。

**⇒ CANN 包该算子代码 = 2026-06-04（`d600582bf`）状态，时间窗 2026-06-04 ～ 2026-07-06。**

## 三、问题②：UB 越界根因与引入提交

### 3.1 复现用例执行路径

用例 `celossgrad_test00`：`reduction=sum, ignore_index=-100, label_smoothing=0.3`，log_prob=(452,22769)、target=(452,)、weight=(22769,) 非空、fp32/int32、ND。

- weight 非空 → 走 **weight_not_none** 分支。
- col=22769（fp32）：full-load 需 ≈3×22784×4B ≈ 273KB ≫ UB，`CELossGradInnerCoreFullLoad()` 返回 false（`finalN<1`）。
- 回退到 **`CELossGradCoreSplitInfo()`（MODE_0，列切分）**，且命中 `weightTensor!=null && labelSmooth>0` 的「二分」子分支 —— 正是本用例路径。

### 3.2 根因：host tiling 每列预算 `bufferNum` 与 kernel 实际 UB 占用不匹配

host `cross_entropy_loss_grad_tiling_arch35.cpp` 中（BUFFER_NUM=1）：

```cpp
// weight 非空、label_smoothing>0 时的每列字节预算
bufferNum = labelSmooth > 0 ? WEIGHT_SPLIT_BUFFER + targetSize : WEIGHT_SPLIT_BUFFER; // WEIGHT_SPLIT_BUFFER=16
colLoopNum = FloorDiv(availableUB, bufferNum);          // 每次可载入的列数
alignColLoopNum = FloorAlign(colLoopNum, 128);          // kernel 按此分配列向缓冲
```

`bufferNum` 语义是「每个列元素占用的 UB 字节数」，`WEIGHT_SPLIT_BUFFER=16` 仅对应 4 个 fp32 列向缓冲；`+targetSize` 是一个与行数相关的**固定字节量**（量纲不符，且量级过小），无法覆盖 smooth 分支新增的列向缓冲。

而 kernel（`op_kernel/arch35/cross_entropy_loss_grad_weight_not_none.h`）在 weight+smooth 路径实际分配的**列向缓冲**（尺寸 `bufferSize≈alignColLoopNum`）为：

```cpp
InitBuffer(inQueWeight_, BUFFER_NUM, bufferSize*4);           // +1
InitBuffer(fp32Buf4,               bufferSize*4);            // +1
InitBuffer(fp32Buf6,               bufferSize*4);            // +1（smooth）
InitBuffer(fp32Buf7,               bufferSize*nNum*4);       // +nNum（随行数放大）
InitBuffer(smoothSumBuf, (bufferSize + cacheStart)*4);      // +1，且额外 cacheStart
```

叠加 base.h 中的 `inQueLogProb_`、`outQueXGrad_` 等，列向缓冲总量远超 `bufferNum` 预算（16+targetSize）所假设的量。

**⇒ `bufferNum` 低估每列真实占用 → `colLoopNum/alignColLoopNum` 被算得过大 → kernel 按 `alignColLoopNum` 分配的 UB 缓冲超出物理 UB → UB 越界。** col 越大（22769）该路径越容易触发。

### 3.3 引入提交定位（git blame，已忽略 format 提交 `5db915191a`）

- host `bufferNum` 公式（line 266）：`e11fe07f38`（init，2025-09-28）—— 但 init 时 `weight_not_none.h` 仅 1 行空壳，bug 无法触发。
- kernel 越界缓冲（`fp32Buf7`×nNum、`smoothSumBuf`+cacheStart 等，lines 117-127）：**`2f541bc3e`（2025-12-21，"代码同步"）** —— 该提交把 arch35 regbase kernel 实现填充落地，缓冲分配开始超出 tiling 预算。

**⇒ 使 bug 真正成立并可触发的提交为 `2f541bc3e`（2025-12-21，"代码同步"）**；host 侧的预算公式缺陷在 init 即已埋下。CANN 包快照（2026-06-04）已包含此 bug；其后至今仅有 `format cpp`(2026-07-06，纯格式) 与 `rename APIs`(2026-08-14，`__local_mem__`→`__ubuf__`、`DataCopy`→`Load/StoreAlign` 机械改名) 两笔，均无功能性改动，不影响该 bug。

## 四、修复方向（供后续）

在 host `CELossGradCoreSplitInfo()` 的 weight+smooth 分支，将 `bufferNum` 修正为与 kernel 实际列向缓冲数量一致的每列字节数（计入 `fp32Buf4/fp32Buf6/fp32Buf7(×nNum)/smoothSumBuf` 及 `cacheStart`），或反向收紧 kernel 的 UB 分配，使二者一致，避免 `alignColLoopNum` 过大。

## 五、方法学备注

- git 数据以 upstream/master（`22294b34b`）为准，已 `git fetch upstream master`。
- 版本比对采用 `diff -w -B`（忽略空白与空行），规避 clang-format 干扰。
- blame 使用 `--ignore-rev 5db915191a` 穿透纯格式提交，还原逻辑真实来源。
