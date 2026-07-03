# SigmoidCrossEntropyWithLogitsGrad 条款级代码检视报告

- 检视模式：C++ 安全检视（全量交付件）
- 代码侧别：混合（Kernel 侧 + Tiling/Host 侧）
- 规范来源：cpp-secure.md / ascendc-api.md / ascendc-perf.md / ascendc-topk.md
- 目标平台：Ascend950（arch35），双通路 ACLNN + GEIR
- 检视文件：op_host(def/tiling)、op_kernel(apt/dag/struct/tiling_data)、op_api(L0/L2)、op_graph(proto)

---

## 统计汇总

| 定级 | 数量 |
|------|------|
| 严重（必须修复） | 4 |
| 一般 | 5 |
| 建议 | 5 |

置信度分布：HIGH 8 项、MED 4 项、LOW 2 项。

**结论（先给）：存在必须修复项（4 项严重问题）。** 其中 GM 偏移 int32 溢出、totalLength uint32 截断、DataCopy 非 32 字节对齐、FP16 未按约定升 FP32，均会导致静默的数据/精度错误，在合入正式 ops-nn 内置目录前必须修复。

---

## 一、严重问题（HIGH，必须修复）

### [严重-1] GM 偏移量使用 int32_t，大张量下整数溢出

- 定级：严重　置信度：HIGH
- 规范：TOPK-8「gm 内存偏移或大小必须用 int64 表示」/ cpp-secure 2.1
- 位置：`op_kernel/arch35/sigmoid_cross_entropy_with_logits_grad_dag.h:70-80`、`:89`、`:94-96`、`:211-214`

```cpp
70:  int32_t loopCount = totalLength_ / tileNum_;
71:  for (int32_t i = 0; i < loopCount; i++) {
72:      CopyIn(i * tileNum_, tileNum_);            // i*tileNum_ 以 int32 计算并传入 int32 offset
...
89:  __aicore__ inline void CopyIn(int32_t offset, int32_t len)
94:      AscendC::DataCopy(predictLocal, predictGm_[offset], len);
211: __aicore__ inline void CopyOut(int32_t offset, int32_t len)
214:     AscendC::DataCopy(gradientGm_[offset], outLocal, len);
```

- 证据链：`offset`/`loopCount`/`len` 均为 `int32_t`。`i * tileNum_` 中 `tileNum_` 为 `uint32_t`，乘积以 32 位计算后赋给 int32 参数。元素总数达到约 2.1e9 时溢出为负值，`predictGm_[offset]`/`gradientGm_[offset]` 访问非法地址。
- 工具验证（g++ -std=c++17 实测）：totalLength=3e9、tileNum=256 时 `int32 offset=-1294967552`，真实值 `2999999744`，**overflow=YES**。
- 修复建议：偏移相关变量全部改用 `int64_t`（`loopCount`、`offset`、循环变量 `i`），并将 `CopyIn/CopyOut` 的 `offset` 形参改为 `int64_t`；乘法首个操作数显式转 `int64_t`：`CopyIn(static_cast<int64_t>(i) * tileNum_, len)`。

---

### [严重-2] totalLength 采用 uint32_t，元素数超过 4G 被截断

- 定级：严重　置信度：HIGH
- 规范：TOPK-8 / cpp-secure 2.1
- 位置：`op_kernel/arch35/sigmoid_cross_entropy_with_logits_grad_tiling_data.h:17`；`op_host/arch35/..._arch35_tiling.cpp:40-43`、`:72`

```cpp
// tiling_data.h
17:  uint32_t totalLength = 0;
// tiling.cpp
40:  int64_t totalElements = 1;
41:  for (...) totalElements *= predictShape.GetDim(i);
72:  tilingData->totalLength = static_cast<uint32_t>(totalElements);   // int64 → uint32 截断
```

- 证据链：Host 侧用 `int64_t totalElements` 正确累乘，但写入 TilingData 时强转 `uint32_t`。元素数 > UINT32_MAX（约 4.29e9）时截断，Kernel 拿到错误的小值 → 少算、越界或输出错乱。
- 工具验证：totalElements=5e9 时 uint32 截断为 `705032704`，**truncated=YES**。
- 修复建议：`totalLength` 字段改为 `uint64_t`（或 `int64_t`），Kernel `Init` 及成员 `totalLength_` 同步改 64 位；配合 [严重-1] 一并整改偏移链路。

---

### [严重-3] DataCopy 未保证 32 字节对齐（主循环 + 尾块，输入与输出）

- 定级：严重　置信度：HIGH
- 规范：ascendc-api API-3「DataCopy/DataCopyPad 对齐要求」/ ascendc-perf PERF-7「尾块处理」
- 位置：`op_kernel/arch35/..._dag.h:94-96`、`:102`、`:107`、`:214`；尾块来源 `:76-81`

```cpp
94:  AscendC::DataCopy(predictLocal, predictGm_[offset], len);
95:  AscendC::DataCopy(targetLocal, targetGm_[offset], len);
96:  AscendC::DataCopy(doutLocal, doutGm_[offset], len);
...
214: AscendC::DataCopy(gradientGm_[offset], outLocal, len);
// Process()
76:  int32_t remainder = totalLength_ % tileNum_;
77:  if (remainder > 0) { CopyIn(loopCount * tileNum_, remainder); ... CopyOut(..., remainder); }
```

- 证据链：`DataCopy` 要求 `len * sizeof(T)` 为 32 字节对齐。`tileNum_ = min(256, total)`，非满 256 时（如 total=100）主循环 `len=100`，half 下 200 字节，非 32 对齐；尾块 `remainder = total % tileNum_` 为任意值，几乎必然非对齐。
  - 输入侧：非对齐 DataCopy 读 GM 数据错误（API-3 明确「非对齐会导致数据错误」）。
  - 输出侧：`DataCopy(gradientGm_[offset], outLocal, len)` 以 32 字节粒度写回，尾块会向后溢出写入相邻 GM，破坏相邻输出内存（越界写）。
- 修复建议：统一改用 `DataCopyPad` + `DataCopyExtParams`（`blockLen = len * sizeof(T)`，单位字节），自动处理非对齐；或保证 `tileNum_` 与尾块搬运长度按 dtype 对齐并对最后一块用 padParams 处理有效元素数。

---

### [严重-4] FP16 路径未按 fp16→fp32→fp16 约定，直接以 FP16 计算 sigmoid/exp

- 定级：严重　置信度：HIGH
- 规范：ascendc-perf PREC-3「FP16 中间精度保护」/ TOPK-6「nan/inf 特殊值」；与需求「exp/sigmoid 大值溢出」直接相关
- 位置：`op_kernel/arch35/..._dag.h:119-131`、`:183-193`

```cpp
119: if constexpr (std::is_same_v<T, bfloat16_t>) {
         // 仅 bf16 升 fp32
124:     AscendC::Cast(predictF, predictT, CAST_NONE, len); ...
127:     ComputeCore<float>(...);
129: } else {
130:     ComputeCore<T>(predictT, targetT, doutT, outT, len);   // fp16 直接用 half 计算！
131: }
// Sigmoid: 1/(1+exp(-x))
189: Muls(output, input, -1.0f, len); Exp(output,...); Adds(...,1.0f); Reciprocal(...);
```

- 证据链：`if constexpr` 只对 `bfloat16_t` 升 FP32；`float16`（half）落入 `else`，`ComputeCore<half>` 全程以 FP16 计算 Sigmoid/Exp/Mul。设计约定为「FP16/BF16→FP32→FP16/BF16」，此处 fp16 违反约定。FP16 动态范围小（max ≈ 65504），`exp(-x)` 在 x < -11 即溢出为 inf，`1/(1+inf)` 退化；累乘也放大精度损失，导致大值输入下 gradient 精度不达标甚至 inf/nan。
- 修复建议：将 `if constexpr` 条件改为「T 非 float 即升 FP32」（half 与 bf16 同走 FP32 中间路径），即 `if constexpr (!std::is_same_v<T, float>)`，`ComputeCore<float>` 统一处理 half/bf16。

---

## 二、一般问题（MED）

### [一般-1] Cast(float→bf16) 使用 CAST_NONE，下变换舍入模式不当

- 定级：一般　置信度：MED
- 规范：ascendc-api API-9「Cast RoundMode 正确性」
- 位置：`op_kernel/arch35/..._dag.h:128`

```cpp
128: AscendC::Cast(outT, outF, AscendC::RoundMode::CAST_NONE, len);  // float → bf16 收窄
```

- 证据链：float→bf16 属收窄转换，API-9 要求收窄使用带舍入的模式（如 `CAST_RINT`/`CAST_ROUND`），`CAST_NONE` 用于无需舍入的展宽（half→float）。收窄用 CAST_NONE 会产生截断误差。
- 备注：修复 [严重-4] 后 fp16 也会新增 float→half 的 Cast，同样需用带舍入模式。建议调用 `/ascendc-docs-search` 确认 bf16 收窄推荐的具体 RoundMode 后统一改正。
- 修复建议：float→bf16/half 的回写 Cast 使用 `CAST_RINT`（或文档推荐的收窄舍入模式）。

### [一般-2] 广播语义在 kernel/aclnn 未落地，dout/weight/pos_weight 可广播但按等 shape 读取

- 定级：一般　置信度：MED
- 规范：cpp-secure 4.2「内存操作长度校验」/ 1.2「内存安全」
- 位置：`op_graph/..._proto.h:32-37`（声明可广播）；`op_api/aclnn_...cpp:112-125`（仅校验可广播，不做 BroadcastTo）；`op_kernel/..._dag.h:38-47`（按 totalLength 全量读取）

- 证据链：proto 与 aclnn CheckShape 允许 `dout`/`weight`/`pos_weight` 与 predict 满足广播关系（形状可小于 predict），但 aclnn Stub 未调用广播算子，Kernel 对所有 GM 以相同 `totalLength` 和相同 `offset` 逐元素读取。若实际传入可广播但非等 shape 的张量，Kernel 会越界读 `doutGm_`/`weightGm_`/`posWeightGm_`。
- 修复建议：二选一——(a) 在 aclnn 层对 dout/weight/pos_weight 显式 `BroadcastTo(predict.shape)` 后再下发；(b) 收紧原型/校验为「必须与 predict 等 shape」。需与 PyTorch 竞品语义对齐后决定。

### [一般-3] 仅单核执行（SetBlockDim(1)）且每 tile 仅 256 元素

- 定级：一般　置信度：HIGH
- 规范：ascendc-perf TIL-1「多核负载均衡」/ PERF-5「单次搬运量」
- 位置：`op_host/arch35/..._tiling.cpp:81`、`:73`；`op_kernel/..._dag.h:70`

```cpp
73:  tilingData->tileNum = min(256, max(1, totalElements));  // 每 tile 最多 256 元素
81:  context->SetBlockDim(1);                                // 固定单核
```

- 证据链：全算子固定跑在 1 个 AI Core，且每次迭代仅处理 ≤256 元素（half 512B、float 1KB，远小于建议的 16KB 单次搬运量）。CompileInfo 中的 `coreNum`/`ubSize` 也未被使用。大张量吞吐极差。属正式内置算子的性能硬伤。
- 修复建议：按 `coreNum` 做多核切分（每核处理 `totalLength/coreNum` 段，处理余数），并按 UB 容量放大每 tile 元素数至 ≥16KB/dtype。

### [一般-4] 临时 Buffer 别名复用脆弱（bf16 + posWeight 路径）

- 定级：一般　置信度：MED
- 规范：cpp-secure 1.2「内存安全」（可维护性/易错）
- 位置：`op_kernel/arch35/..._dag.h:120-123`、`:153`、`:169`、`:202-203`

- 证据链：bf16 路径把 `predictF` 放在 `tmpBufA_`；随后 `pwF`（:153）、`weightF`（:169）、`ComputePosWeight` 内 `tmpB`（:203）均再次 `tmpBufA_.Get<float>()`，多处复用同一 TBuf。经逐行追踪当前执行顺序下结果正确（复用前原数据已消费），但任何计算顺序调整都会引入静默数据踩踏。
- 修复建议：为 posWeight/weight 的 FP32 中转与 `ComputePosWeight` 的临时量使用独立 TBuf，或明确注释各 TBuf 的生命周期与复用约束。

### [一般-5] mean 缩放用 float 计算 1/N，大 N 精度下降

- 定级：一般　置信度：MED
- 规范：cpp-secure 1.1（缩窄/范围）/ 数值精度
- 位置：`op_host/arch35/..._tiling.cpp:68`

```cpp
68: float scale = isMean ? (1.0f / std::max(1.0f, static_cast<float>(totalElements))) : 1.0f;
```

- 证据链：`totalElements`（int64）转 float 后取倒数。float 尾数 24 位，N > 2^24（约 1.6e7）时 N 本身已不能精确表示，`1/N` 误差随 N 增大。除零已由 `std::max(1.0f, ...)` 保护（PASS）。
- 修复建议：用 double 计算 `1.0/N` 再转 float 存入 `scale`；对元素数极大场景评估是否需要 Kernel 端以 FP32 累计后统一缩放。

---

## 三、建议问题（LOW / 一致性）

### [建议-1] struct.h 的 SigmoidBceGradTiling 为死代码且与实际 TilingData 不一致
- 位置：`op_kernel/arch35/..._struct.h:18-26`
- 说明：Kernel 入口实际使用 `SigmoidCrossEntropyWithLogitsGradTilingData`（tiling_data.h）。`SigmoidBceGradTiling`（含 `placeholder[8]`）无处引用，字段布局也与实际不一致，易误导。建议删除或统一。

### [建议-2] tiling_data.h 的 isMean 字段 Kernel 未使用
- 位置：`op_kernel/arch35/..._tiling_data.h:21`；`op_kernel/..._apt.cpp:27-29`
- 说明：`scale` 已编码 mean 语义，`isMean` 在 Kernel 未被读取，属冗余字段。建议移除或在 Kernel 中显式使用其一。

### [建议-3] L0 接口 reduction 属性传参不一致
- 位置：`op_api/sigmoid_cross_entropy_with_logits_grad.cpp:35` vs `:44`
- 说明：`INFER_SHAPE(...OP_ATTR(reduction.c_str()))` 传 `const char*`，而 `ADD_TO_LAUNCHER_LIST_AICORE(...OP_ATTR(reduction))` 传 `std::string`。建议核对框架对 String 属性的期望类型并统一（通常与 IR String 对应传 `reduction.c_str()`）。

### [建议-4] Tiling 未对输入 shape 维度做合法性校验
- 位置：`op_host/arch35/..._tiling.cpp:40-43`
- 规范：cpp-secure 4.1 / TOPK-7
- 说明：`totalElements` 累乘前未校验 `GetDim(i)` 非负、DimNum 合理。虽 GetDim 返回 int64 且累乘在 int64 内，但缺少对异常 shape 的早退保护。建议补 shape 维度范围校验。

### [建议-5] 每 tile 固定 256 元素导致 DoubleBuffer 收益有限
- 位置：`op_kernel/arch35/..._dag.h:18,50-59`
- 说明：BUFFER_NUM=2 已启用双缓冲（PERF-3 PASS），但 tile 仅 256 元素、单核，双缓冲收益被小搬运量抵消。随 [一般-3] 一并优化 tile 大小后收益才显现。

---

## 四、通过项（明确说明）

- 原型/接口一致性：`_def.cpp`（Input/Output/Attr）、`proto.h`(REG_OP)、`aclnn` 签名与 `op_api` L0 签名参数顺序/类型一致，dtype 集合（fp16/bf16/fp32）一致——**PASS**。
- opFile.value = `sigmoid_cross_entropy_with_logits_grad_apt` 与 kernel 入口文件 `..._apt.cpp` 及核函数名 `sigmoid_cross_entropy_with_logits_grad` 一致——**PASS**。
- 迁移项 IsRegbase 分支：`GetDtypeSupportList()` 对 `Ascend910B/910_93/IsRegbase()` 返回含 bf16 列表，Ascend950（RegBase）被覆盖——**PASS**。
- ACLNN_API 符号可见性：`aclnn_...h` 定义 `ACLNN_API __attribute__((visibility("default")))` 并标注两个 L2 接口——**PASS**。
- 变量命名无芯片后缀：Kernel/L0/L2 变量无 `_950`/`_arch35` 硬编码后缀（目录名 arch35 为工程约定）——**PASS**。
- Host 侧指针判空：tiling.cpp 对 `predictShapePtr`/`predictDesc`/`attrs`/`reductionStr`/`tilingData` 均判空后使用（:37,46,60,62,71）；aclnn `CheckNotNull`/`CheckReduction` 完整——**PASS**（cpp-secure 3.5 / TOPK-1）。
- 属性获取类型：`GetAttrPointer<char>` 对应 IR String——**PASS**（TOPK-5）。
- AllocTensor/FreeTensor 配对：predict/target/dout/out 及可选 weight/posWeight 各分支均配对释放——**PASS**（API-6）。
- 流水线同步：CopyIn EnQue → Compute DeQue → CopyOut，同步点完整——**PASS**（PREC-1）。
- 成员变量初始化：`Init()` 初始化全部 5 个成员及 GlobalTensor——**PASS**（cpp-secure 3.1）。
- 除零保护：mean 缩放 `std::max(1.0f, ...)`；Kernel 无裸除法——**PASS**（cpp-secure 2.3）。

---

## 五、最终结论

**存在必须修复项。** 合入 ops-nn 正式内置目录前，必须修复以下 4 项严重问题：

1. GM 偏移 int32 溢出（dag.h 偏移链路改 int64）
2. totalLength uint32 截断（TilingData/Kernel 改 64 位）
3. DataCopy 非 32 字节对齐（改用 DataCopyPad 处理主循环与尾块，输出侧尤其存在越界写风险）
4. FP16 未升 FP32 计算（half 与 bf16 统一走 FP32 中间路径，避免 exp/sigmoid 精度损失与溢出）

其中问题 1、2、3（输出侧）涉及越界访问与静默数据错误，问题 4 直接影响 fp16 精度达标，风险等级最高。一般问题中的「广播语义未落地」和「单核+小 tile」建议在功能/性能验收前一并处理。
