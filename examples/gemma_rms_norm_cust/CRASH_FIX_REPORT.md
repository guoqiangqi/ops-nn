# gemma_rms_norm_cust 崩溃修复报告（ACL 507035）

> 记录范围：自启动 whitebox 大批量用例验证以来发现的问题、根因与修复措施。
> 平台：Ascend950PR / arch35 / regbase（真实 NPU 上板）。
> 编写日期：2026-05-31。
> 取信原则：**根因与修复仅记录已实测确认者**；未独立复核的，只记录问题现象。

---

## 0. 起点：大批量验证暴露的问题

此前 `verify/RESULT.md` 的 8-case 验证全 PASS，被当作算子正确。
启动 whitebox 大批量验证（`tests/whitebox/`，130 用例 = 125 runnable + 5 error）后，
在真实 NPU 上发现：

- **50 / 125 个 runnable 用例 device 崩溃（ACL 507035，AICORE 执行异常）。**
- 原 8-case 全 PASS 是**假绿**：其用例 R∈{16,32}（lane 对齐且极小、单块），
  恰好同时避开了后述全部崩溃触发条件。

这一假绿模式在后续修复过程中**重复出现两次**（见 §1），是本次记录的核心教训。

---

## 1. 验证方法层面的问题（已实测确认）

### P1. msprof 全量回归不可用于快速验证
`tests/whitebox/profiling/run_profiling.py` 对每个用例单独启动一次 `msprof op`
（每个 300s 超时），数百用例 + 个别用例挂死 msprof，导致**一次跑 50 分钟仍无结果**。
- **措施（已确认有效）**：改用 `profile_harness` 直跑（秒级、可靠抓崩溃）：
  `./build/profile_harness <dtype> <x_csv> <gamma_csv> <eps> 1`，
  返回码非 0 或输出含 `ACL error 507035` 即崩溃。msprof 仅用于性能采集，不用于崩溃验证。

### P2. 部署 / 加载路径坑（已实测确认）
- custom op kernel 实际从 `$ASCEND_OPP_PATH/vendors/<vendor>/`（即 `.../opp/vendors/`）加载，
  **不是** `$ASCEND_HOME_PATH/vendors/`。
- `profile_harness` 的 DT_RPATH 链接 `vendors/custom_nn/op_api/lib/libcust_opapi.so`，
  曾出现「改了代码但 harness 仍加载旧 kernel」。
- **措施（已确认有效）**：每次编译后部署到全部 4 个 vendor 目录，并以 **md5 跨树校验** device 端 `.o` 确已更新，再上板。

### P3. 单块小 R 用例会掩盖崩溃（假绿根源，已实测确认）
两次「修复完成」均因验证用例为单块小 R 而假绿：
- 第一次：原 8-case（R∈{16,32}）。
- 第二次：M2 首版修复后，仅验 fp32 单块小 R，漏掉「fp32 逼近 rChunk 容量」「fp32 多块」「bf16 ≥10 块」三类，再次假绿。
- **措施（已确认有效）**：验证矩阵必须覆盖
  ①非 lane 对齐 R；②单块逼近 rChunk 容量；③多块（rLoopCnt≥2）；④大分块数（rLoopCnt≥10）；⑤各 dtype。

---

## 2. 已实测确认的根因与修复

下列三项的崩溃现象、根因方向、修复后效果均经**本人上板独立复跑确认**（profile_harness 直跑）。

### M1. 非 32B 对齐的搬运 count → 非法 UB 访存
- **现象（确认）**：fp32 在 `R % 8 ≠ 0`、bf16 在 `R % 16 ≠ 0` 时 device 崩溃（507035）。
  上板二分铁证：fp32 R=376 PASS / R=377 CRASH，二者 reduce 调用完全相同 → 崩溃在 reduce 上游。
- **根因（确认）**：`CopyInXChunkRaw` 的 `DataCopyPad`（已 isPad 补零到 32B）之后，
  紧随的简单三参 `DataCopy(xCast, raw, rLen)`（fp32）/ 四参 `Cast(..., rLen)`（b16）
  直接用了原始 `rLen`。该接口要求 count 按 32B lane（fp32=8 / b16=16）对齐，
  非对齐 count 触发非法 UB 访存。涉及 x、gamma(rTotal)、输出 Cast 三处同源。
- **修复（确认有效）**：上述三处 count 改为 `CeilAlign(cnt, lane)`。
  DataCopyPad 已补零、buffer 容量 ≫ 对齐后 count，故多算尾段恒 0 且不越界。
  改动文件：`op_kernel/arch35/gemma_rms_norm_cust_impl.h`
  （`CastXRawToFp32`、`ComputeGammaEff`、`BroadcastWriteOut` 输出 Cast）。
- **上板复核**：fp32 R=377 / R=376、bf16 R=17 → 修复后全 PASS。

> **旁注（M1 机制订正，本人独立上板 canary 实测）**：上面"简单三参 `DataCopy` 非对齐 count → 非法访存崩溃"的表述**不准确**。隔离探针（`/tmp/align_probe2/probe.cpp`，raw-ACL 上板，N=512 buffer 内、非破坏性、未碰 gemma 源码）逐 primitive 实测写入范围：
> - 简单三参 `DataCopy(dst,src,count)`：非对齐 count **向下截断到 32B（FLOOR8）**，count=100→写 96、count=130→写 128，**不崩**（与官方《基础数据搬运》表 2 一致）。
> - 高阶 `Adds`(VF) 与低阶 `asc_vf_call`（`rep=ceil(count/64)` 掩码尾迭代）：均写**精确 count**（firstSentinel==count），`rep` 满 VL 次迭代但尾迭代 `StoreAlign` 带 `UpdateMask(remaining)` 掩码，**不越界、不向上补齐**。
>
> 故 507035 的真凶**不是 count 非对齐本身**，而是：
> 1. **`Reg::StoreAlign` 目标基址非 32B 对齐**——`ClearChunkExtensionVf` 的 `extStart=rLen` 在 `rLen%8≠0` 时基址落非 32B 边界 → 非法向量存（即 `vf_functors.h:198` 那条 M1 注释，**属地址对齐问题，非 count 问题**）；
> 2. 截断尾段残值流向下游 + 写窗右端 `floorStart+ceil(winLanes/64)*64` 在 `rLen%64≠0` 时超槽容量（如 392→6792>6784）越界（M2 注释）。
>
> **为何 `CeilAlign(count)` 修法仍有效**：`DataCopyPad` 已把尾段补零、buffer 容量 ≫ 对齐后 count，对齐 count 后既消除截断残值、又使后续 `StoreAlign` 基址/写窗落回对齐边界——**对症的是"32B 地址对齐 + 槽容量余量"，而非"补够 count"**。补齐 count 顺带把基址也对齐了才生效。

### A. fp32 UB 预算无余量 → reduce 路径越界
- **现象（确认）**：fp32 单块 R≤6144 PASS、**R≥6656 CRASH**（rChunk=6784，逼近槽顶约 2×VL 即崩）；
  且 fp32 任意多块（满块 rLen=6784 落在崩溃区）全崩。上板二分：6144 PASS / 6656 CRASH。
- **根因（确认）**：`Init` 的 11 个 InitBuffer 槽（多数 = perBufElems×4）近乎贴满单核 UB，
  fp32 槽全宽 4B 占用最大、余量最小，reduce 在输入逼近 rChunk 时越界。
  （bf16 槽部分半宽，余量更大，故 bf16 容量本身不触发——见 B。）
  *注：崩溃发生在 reduce 相关路径、且与 UB 余量直接相关，此点经「缩小 perBufElems 即消除崩溃」实测闭环确认；字节级的具体越界点不在本人独立验证范围内。*
- **修复（确认有效）**：`kPerBufElemsFp32` 6784 → **5632**（=88×64），
  10 槽×5632×4 + CACHE(16384) = 241664B，留约 20KB 余量。
  改动文件：`tiling_struct.h:58`、`tiling/gemma_rms_norm_cust_tiling.h:68`、
  `tiling/gemma_rms_norm_cust_tiling.cpp`、`kernel.h:49`(static_assert)。
- **上板复核**：fp32 R=6656 / 6784 / 13568 / 40704 / 61056 / 68000 → 修复后全 PASS。

### B. gamma 多块越槽
- **现象（确认）**：bf16 在 rLoopCntTotal 从 9 块（R=50112，PASS）→ 10 块（R=55680，CRASH）时崩溃；
  57344 / 65536 同崩。bf16 单块满块（R=5568）不崩，证明非容量问题。
- **根因（确认）**：gamma 原按 `rTotal` 一次性写入 GAMMA_RAW/GAMMA_EFF（容量仅 perBufElems），
  且 broadcast 阶段以 `gammaEffBase + rIdx*rChunk` 索引，rIdx≥1 即越槽。
- **修复（确认有效）**：新增 `LoadGammaEffChunk(rIdx, rLen)`，gamma 改为在 broadcast 阶段
  **按 R-chunk 加载**到 GAMMA_EFF 槽 offset 0（每块 rLen≤perBufElems，槽内偏移恒 0）。
  改动文件：`op_kernel/arch35/gemma_rms_norm_cust_impl.h`（新增 `LoadGammaEffChunk`，
  旧 `CopyInGamma`/`ComputeGammaEff` 一次性路径退化）。
- **上板复核**：bf16 R=55680 / 57344 / 65536 → 修复后全 PASS。

---

## 3. 已实测确认的根因与修复（续）

### C. 多块配对尾块数值错误（崩溃以外的正确性问题，已独立复核）
- **现象（确认）**：修掉 M1/A/B 的崩溃后，部分**多块**用例 rstd 数值偏差大（FAIL）。
  developer 报告的 pre-fix 偏差：fp32 [4,13568] rstd_err≈0.42、fp32 [4,61056]≈0.013、bf16 大块≈0.017。
- **根因（确认）**：bisection Phase A 配对尾块为末块时，
  `[rAlignPair, rAlign(mergeCnt))` 段残值被错累加进 reduce 结果（污染 mean(x²) → rstd）。
- **修复（确认有效）**：merge 前两 slot 零延拓到 mergeCnt 的 64 对齐。
  改动文件：`op_kernel/arch35/gemma_rms_norm_cust_impl.h`（merge 路径）。
- **本人独立复核**：自行生成 5 个多块 golden 用例（fp32 [4,13568] rLoopCnt=3、
  fp32 [4,61056]=11、bf16 [4,55680]=10、bf16 [4,65536]=12、fp16 [4,16384]），
  上板跑 device 输出后，用**自写的严格比对脚本**（rstd 用严格绝对阈值、不做 ULP 放宽；
  y 同时透明报告原始 max_abs_err 与 1-ULP 违例数）独立核对：
  - rstd_max：fp32 [4,13568] **1.2e-7**（pre-fix 0.42）、fp32 [4,61056] **2.4e-7**（pre-fix 0.013）、
    bf16 [4,65536] **2.4e-7**（pre-fix 0.017）、其余均 ≤2.4e-7，全部处 fp32 舍入噪声量级，
    远低于各 dtype 严格阈值（fp32 1e-5 / fp16 1e-3 / bf16 5e-3）。
  - y：全部用例 1-ULP 违例数 = 0；case3 bf16 y_max=1.56e-2、case4 fp16 y_max=1.95e-3
    均为存储精度单 ULP 舍入（非误差）。
  - **5/5 PASS**。C 的数值修复经本人独立复核确认成立。

---

## 4. 根因 A 修复的副作用：fp32 最大 R 上限下降（已实测确认 + 决策）

### 4.1 为什么算子有 `R ≤ 16 × rChunk` 这条硬限制
该限制不是经验阈值，而是 **reduce 二分缓存树 + 固定缓存 buffer** 推导出的硬约束：

1. **分块**：R 大到单块 UB 装不下时，按 `rLoopCntTotal = ceil(R/rChunk)` 切块逐块 reduce。
2. **二分归并**：多块部分和用二分树逐层归并，树层数
   `cacheCount = ceil(log2(rLoopCntTotal)) + 1`（`tiling.h:266 ComputeCacheCount`）。
3. **固定缓存**：树的中间结果存在一块**静态分配、按最多 5 层设计**的 16KB 缓存里
   （`kCacheBufUbSize = 16384`，`tiling.h:43`；`kCacheCountMax = 5`，`tiling.h:74`）。
4. **推出上限**：host 校验 `cacheCount > 5` 即拒绝（`tiling.cpp:602`，落 `kErrCacheCountOverflow` → 561002）。
   `cacheCount ≤ 5 ⇒ ceil(log2(rLoopCnt)) ≤ 4 ⇒ rLoopCnt ≤ 16 ⇒ R ≤ 16 × rChunk`。

**为什么不扩大缓存以支持更多层**：UB 共 248KB，根因 A 修复后 10 工作槽 + 16KB 缓存已占 241664B、
仅余 20KB（§2-A）。加深二分树需扩大该缓存，但已无 UB 空间——R 上限与单块容量被这块 16KB 固定缓存锁死。

### 4.2 副作用：rChunk 缩小 → 最大 R 跟着下降
根因 A 把 `kPerBufElemsFp32`（同时就是 fp32 的 rChunk）由 6784 改到 5632，单块容量变小，
`16 × rChunk` 这个 R 上限随之下降：

| | rChunk(fp32) | 最大支持 R = 16×rChunk |
|---|---|---|
| 修复前 | 6784 | 108544 |
| 修复后（根因 A） | 5632 | **90112** |

- **上板二分确认（profile_harness 直跑）**：fp32 R=90112(=16×5632) PASS；R=96256 / R=108544 → host 拒绝 561002。
- 即 **(90112, 108544] 区间的 fp32 大 R 用例，由"可跑"变为"host 拒绝"**。这是根因 A 用"减小单块容量换 UB 余量"
  必然连带的代价，非新增 bug。

### 4.3 决策：保留现状，修改用例预期（不重做 tiling）
- **结论**：接受 fp32 最大 R = 90112 的现状，**不**为抬高 R 上限而重做 UB 预算 / 二分树（那属 tiling 重新设计）。
- **配套**：R 落在 (90112, 108544] 的 fp32 用例（按旧 rChunk=6784 设计、R%6784==0 的大 R 用例）
  其预期应从"运行通过"改为"host 拒绝 561002"，与既有 error 用例 124（R=131072 → 561002）同性质。
- 该决策仅影响**用例预期判定**，不改 kernel / tiling 代码。

---

## 5. 退化 epsilon 行为：契约外但三方实测闭环（test_device 解析 bug + 修复）

### 5.1 契约层面：eps 取值域无任何明确定义
翻查后确认 eps 的合法取值域（≤0 / inf / nan 行为）在三处**均无契约定义**：
- 算子文档 `docs/aclnnGemmaRmsNormCust.md` §4/§5：epsilon 取值域列全为 `-`，无范围约束；
- cust host（`op_host/gemma_rms_norm_cust_def.cpp:36` `Attr("epsilon").Float(1e-6f)`、
  `op_host/.../tiling.cpp:92`）：只取默认值 1e-6 与指针，**无任何 min/max/退化值拦截**；
- 官方 CANN TBE（`.../tbe/impl/ops_nn/dynamic/gemma_rms_norm.py`）：eps 为 `OPTION_ATTR_FLOAT`，
  仅类型检查、原样透传，无域校验；
- torch `F.rms_norm` 的 eps 同为 `Optional[float]`，文档不限定取值域。
唯一相关的是 cust 文档两条 **ASSUMPTION**（业务假设 ≥1e-6 + host 不拦截、走 IEEE-754），属假设非契约。
**结论**：退化 eps 是契约外/未定义行为，事实标准（torch + TBE 透传 + 本算子 golden）一致为 **IEEE-754 直通**。

### 5.2 验证工具 bug：test_device eps 解析（已实测确认 + 修复）
- **现象（确认）**：epsilon_sweep 的 eps=inf / nan 用例此前"device 与 golden 发散"。
- **根因（确认）**：`verify/test_device.cpp` ParseMeta 用 `iss >> m.eps`（istringstream>>double），
  C++11+ 下对 "inf"/"nan" token **解析失败并把值置 0**。故 device 实际是用 eps=0 在跑，
  与 golden（真用 inf/nan）比对当然不一致——是**验证工具解析 bug，非 device 行为**。
  （profile_harness 用 `strtod`，不受影响。）
- **修复（已落源码）**：`test_device.cpp` EPS 分支改为先读 token 再 `std::strtod`，正确解析 inf/nan/-1.0。

### 5.3 修复后三方实测（device / golden / torch，eps 正确下发）
fp32 [1024,1024] normal，上板复跑：

| eps | device vs golden | 备注 |
|---|---|---|
| 0.0 | y max_abs_err **1.9e-6**(<1e-5)、rstd 1.8e-7 | PASS |
| +inf | **逐位相同**，max_abs_err=0，rstd 全 0、y 全 0 | 解析修复后假发散消失 |
| nan | **逐位相同**，device 全 nan = golden 全 nan | 同上 |
| -1.0 | nan 位置 device==golden==**torch**=519168（对应 507/1024 行 mean(x²)<1）| 见下 |

- **eps=-1 三方互证**：nan 结构 device / golden / torch 完全一致；残留有限值 max_abs_err=4.5e-2
  仅出现在 mean(x²)≈1 的奇点行（rstd=1/sqrt(≈0) 被放大，**mean 误差仅 2.3e-5**），
  是 `1/sqrt` 在奇点的条件数放大，三方同式直算，**非 bug**。
- **决策（用例预期）**：125(eps=0)/127(eps=inf) → 正常数值比对 PASS；128(eps=nan) → nan 结构逐位匹配；
  126(eps=-1) → nan/inf 结构逐位匹配 + 有限值相对/ULP 容差（奇点放大不算 FAIL）。
  已落 `tests/whitebox/cases.json`（新增 `check_mode` 字段 + 三方实测证据 `_desc`）。

---

## 6. 验证工具 rank-1 scalar-rstd bug（与根因 B 无关，已实测确认 + 修复）

> 命名提示：此处是 **test_device 验证工具** 的 rank-1 处理 bug，与 §2-B（kernel 的 gamma 多块越槽）同名不同物。

- **现象（确认）**：rank-1 用例（ci 0 fp32[768]、ci 6 bf16[3072]、ci 100 fp32[1]）在 test_device 上 507035 崩溃。
- **根因（确认）**：rank-1 x 配 rank-1 gamma → `n_prefix = rank - g_rank = 0` → **rstd 是 rank-0 scalar**（r_shape 为空）。
  `CreateDeviceTensor`（`verify/test_device.cpp:142`）原以 `if (shape.empty() || 含0维) numel = 0`，
  把"空 shape(scalar，应 numel=1)"误同"空 tensor(含 0 维，numel=0)"，导致 rstd 不分配 device buffer（r_dev=nullptr），
  kernel 往 null 写 rstd → 507035。**是验证工具 bug，非 kernel 缺陷**（profile_harness 对空 shape 保留 numel=1，rank-1 上板正常）。
- **修复（已落源码）**：去掉 `shape.empty() ||` 条件，仅"含 0 维"才置 numel=0；scalar rstd 保留 numel=1、分配 4B buffer。
- **上板复核**：修复后 3 例全部 OK 运行（r_bytes 0→4），device 与 golden **逐位精确匹配**
  （y_max_abs_err=0、rstd_err=0，含 fp32/bf16/[1] 单元素），3/3 PASS。证明 kernel 处理 rank-1 本就正确。

---

## 7. R=0 空 reduce 的 rstd：kernel 槽位错配 + golden 取值错（已上板独立复核确认）

> 触发形态：reduce 维为 0（如 x=[4,0]/gamma=[0]）。whitebox 大批量验证暴露：device rstd 既非 golden 值、也非 kernel 意图值，两个 R=0 用例还互不相同。

### 7.1 正确语义：四方共识 R=0 → rstd=NaN
空 reduce 的 rstd 在算子文档/契约中**无定义**（同退化 eps）。但事实标准四方一致为 **NaN**：

| 来源 | R=0 时 mean(x²) / rstd |
|---|---|
| reduce 蒸馏知识（`distillate_reduce` 01-reduce-semantics §3.0 / 09 §11，mean 例外）| `mean=0/0=NaN` → rstd=NaN |
| torch `F.rms_norm` + 手算 `mean(dim).rsqrt` | mean(空)=NaN → rstd=NaN；y 空(numel=0) |
| numpy `mean(空)` | NaN（与 reduce 知识"与 numpy 一致"吻合）|
| 本 kernel EMPTY_R 分支**意图** | 写 `__builtin_nanf`（即 NaN）|

torch 实测（`/tmp/torch_r0_probe.py`）：x=[4,0]/[8,0]，`mean(x²)` over empty dim = NaN，`rstd=NaN`，y.shape 保留 0 维、numel=0。

### 7.2 两个独立的 bug（修复前现象）
| | ci112 x=[4,0] | ci113 x=[8,0] | 应为 |
|---|---|---|---|
| device 实测 | rstd=[0,0,0,0] | rstd=[1.0031446×8] | NaN |
| golden 计算 | 1/sqrt(eps)=999.99994 | 同 | NaN |

- **Bug-1（kernel 槽位错配，结构性 + 上板确认）**：EMPTY_R 退化分支（`op_kernel/arch35/gemma_rms_norm_cust_impl.h` ProcessOneA）把 NaN `Duplicate` 写到 `Slot::OUTBUF_RSTD`(=10)，但紧随的 `CopyOutRstd` 读的是 `Slot::RSTD_FP32`(=7)——两个不同槽（枚举见 `..._struct.h:89/92`）。意图的 NaN 写到了无人读的槽，搬到 GM 的是 `RSTD_FP32` 槽的**残留/未初始化**值（故 ci112=0、ci113=残留 1.0031，两用例互不相同正是"读未初始化槽"的特征）。
  触发链已确认：x=[4,0] → `n=rank−g_rank=1`、内层 `xShape[1]=0` → `DetectEmpty` 返回 `kEmptyR`（`tiling/gemma_rms_norm_cust_tiling.cpp:377`）→ `td.isEmptyR=1`（:578）→ 命中该分支。
- **Bug-2（golden 取值错）**：`verify/gemma_rms_norm_golden.py` 对 R=0 取 `mean_sq=0` → rstd=1/sqrt(eps)。即使修掉 Bug-1，拿旧 golden 比仍会 FAIL。

> 旁证（为何 reduce 自身没暴露 Bug-1）：`distillate_reduce/ISSUES.md:143` 记 reduce 的 aclnn 对 R=0 走 host-only 短路（kernel 未跑），其 EMPTY_R NaN 路径"尚未经 device 验证"；gemma 的 aclnn 真跑了 kernel，才把槽位错配暴露出来。

### 7.3 修复 + 上板复核（本人独立读取 device 字节确认）
- **Bug-1 修复**：EMPTY_R 分支改为写 `Slot::RSTD_FP32`（与 CopyOutRstd 读取槽位一致）。改动文件 `gemma_rms_norm_cust_impl.h`（ProcessOneA EMPTY_R 分支）。
- **Bug-2 修复**：golden R=0 改为 `mean_sq=NaN` → rstd=NaN。改动文件 `verify/gemma_rms_norm_golden.py`。
- **上板复核**：重编译 kernel + 部署全 4 vendor 树（md5 跨树校验 `518f` 槽 `afdd51cb…`→`bd6744d2…`，确认非 ccache 假绿）+ NPU 实跑 test_device。**本人原样读取 device 输出字节**：
  - ci112 rstd_dev=[NaN×4]、ci113 rstd_dev=[NaN×8]，位模式全为标准 NaN `0x7fc00000`；
  - 与修复后 golden **逐位一致**（`0x7fc00000`）；y 空(numel=0) 符合预期。
  - **2/2 PASS**。两处修复均经本人上板独立复核确认。

### 7.4 配套用例预期
`tests/whitebox/cases.json` 中 R=0 用例（**ci114** fp32 `[4,0]` / **ci115** bf16 `[8,0]`，注意 ci112/113 是 empty_A 而非 empty_R）预期 rstd 由原值改为 **NaN 结构逐位匹配**（check_mode 同退化 eps 的 `nan_inf_structure`），y 为空。

---

## 8. R1：host/kernel bisectionPos 公式分歧（已 host UT 复核；非上板项）

### 8.1 问题（另一 agent 提出，本人独立复核确认为真）
host 与 kernel 对 bisection 中点用了**不同公式**：

| 侧 | 位置 | 旧公式 | 非 2 幂 rLoopCnt 取值（rLoopCnt=3 / 6） |
|---|---|---|---|
| host | `tiling.cpp:604`（旧） | `rLoopCntTotal / 2` | 1 / 3 |
| kernel | `impl.h:375` | `FindNearestPower2(rLoopCntTotal)`（floor 到 ≤v 最大 2 幂） | 2 / 4 |

两者在 rLoopCntTotal 非 2 幂时几何分歧。

### 8.2 为何不是上板 live bug
- kernel **完全忽略** host 下发的 `td_->bisectionPos`（op_kernel/ 全目录 0 处读取），Init 时本地 `FindNearestPower2` 重算（impl.h:378-381）。
- 故 device 自洽——host 字段在 device 端是**死字段**，错值不影响实跑。
- C 的非 2 幂上板用例（rLoopCnt=3 / 11）此前已 PASS，印证 device 不依赖 host 值。
- 结论：**潜伏地雷 + UT 完整性缺口**（host UT 在校验一个 device 不读的死公式），非现网正确性 bug。

### 8.3 cacheCount（X2）为何不一并对齐
host `ComputeCacheCount = CeilLog2(rLoopCntTotal)+1` 是**承重的 reject 门限**（>kCacheCountMax=5 ⇒ rLoopCnt>16 拒绝，即 §4 的 R≤16×rChunk 决策），刻意比 kernel 实际树深 `CalLog2(FindNearestPower2)+1` 保守。若对齐则门限放宽到 rLoopCnt≥32，反转 §4 决策并破坏错误用例 124（期望 561002）。**故 cacheCount 维持现状，仅文档化。**

### 8.4 修复（仅 bisectionPos/bisectionTail）
- `tiling.cpp:607-609`：`/2` → `FindNearestPower2`；`bisectionTail = rLoopCntTotal - bisectionPos`（clamp ≥0）。
- `tiling.h`：新增 host `FindNearestPower2`（与 kernel floor 语义逐位一致）+ 注释说明 kernel 忽略 host 值；`ComputeCacheCount` 注释补充其为保守 reject 门限（非 device 树深）。
- `design/04-tiling.md §3.1`：公式更新 + ⚠ 注。

### 8.5 fix-A 顺带暴露的陈旧用例
fix-A 把 fp32 `rChunk` 6784→5632，导致 `test_tiling_e2e` 的 `Case_MultiChunk_Bisection`（`x=(4,20000)`）的 `rLoopCntTotal` 由 3 静默变 4（2 的幂、bisectionTail=0，不再触发 Phase A 配对，测试目的失效）。改 shape 为 `(4,15000)`（ceil(15000/5632)=3，真非 2 幂）恢复测试意图。

### 8.6 复核
host-only，无需上板（device 行为不变）。`test_tiling_e2e` **10/10 PASS**：rLoopCntTotal=3、cacheCount=3（host 门限保留）、bisectionPos=2（FindNearestPower2，旧 1）、bisectionTail=1。

---

## 9. 当前状态

- **崩溃矩阵：本人上板独立复跑 30/30 PASS**（含全部旧崩溃点：fp32 6656/多块、bf16 ≥10 块、
  M1 非对齐、各 dtype 隐藏维 512/4096/8192/16384），无回归。
- **M1 / A / B：已修复 + 已独立验证（崩溃消除）。**
- **C（多块数值正确性）：已修复 + 已独立复核**（5 个多块用例自写严格脚本比对，
  rstd 全部回落到 fp32 舍入噪声量级、5/5 PASS）。
- **至此 M1 / A / B / C 四项根因的修复均经本人上板独立复核确认，无单方报告遗留项。**
- **根因 A 副作用（fp32 最大 R 108544→90112）：已实测确认，决策为保留现状 + 修改用例预期（见 §4）。**
- **退化 eps（≤0/inf/nan）：契约外，事实标准 IEEE-754 直通；test_device 解析 bug 已修，修复后 device 与 golden/torch 三方一致（见 §5）。**
- **rank-1 scalar-rstd：test_device 验证工具 bug（非 kernel），已修；修复后 rank-1 上板 device 与 golden 逐位精确匹配 3/3 PASS（见 §6）。**
- **R=0 空 reduce：kernel 槽位错配（NaN 写错槽）+ golden 取值错（1/sqrt(eps) 应为 NaN）双 bug 已修；四方共识 R=0→rstd=NaN，修复后 ci114/115 上板 device 与 golden 逐位一致（0x7fc00000）2/2 PASS（见 §7）。**
- **R1（host/kernel bisectionPos 公式分歧）：潜伏地雷非 live bug（kernel 忽略 host 死字段，本地 FindNearestPower2 重算）；host 已对齐 kernel 公式（仅 bisectionPos/Tail，cacheCount 保留为 §4 保守门限）；host UT 10/10 PASS，无需上板（见 §8）。**

---

*全程无 git 操作。本报告仅记录，不含提交动作。*
