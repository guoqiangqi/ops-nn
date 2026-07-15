# 代码检视报告 — ApplyAdamWithAmsgrad (arch35 / ascend950)

## 检视概览
- 算子：ApplyAdamWithAmsgrad（TF ref 风格优化器，11 输入 / 1 输出 var，m/v/vhat inplace 写回输入 GM）
- 代码文件（8 个源文件）：
  - op_graph/apply_adam_with_amsgrad_proto.h
  - op_host/apply_adam_with_amsgrad_def.cpp
  - op_host/apply_adam_with_amsgrad_infershape.cpp
  - op_host/arch35/apply_adam_with_amsgrad_tiling_arch35.cpp
  - op_kernel/apply_adam_with_amsgrad.cpp
  - op_kernel/arch35/apply_adam_with_amsgrad_kernel.h
  - op_kernel/arch35/apply_adam_with_amsgrad_tiling_data.h
  - op_kernel/arch35/apply_adam_with_amsgrad_tiling_key.h
- 代码侧别：混合（Kernel + Tiling/Host）
- 检视文档：cpp-secure、cpp-general、ascendc-topk、ascendc-api、ascendc-perf（5 文件）
- 检视规模：15 组 / 约 60 条条例，分 3 波并行派发
- 参考同族：apply_adam_with_amsgrad_v2（数学孪生）、apply_adadelta（结构孪生）

## 检视统计
| 状态 | 条例数 | 说明 |
|------|------|------|
| PASS | ~57 | 全部红线（数值/内存/输入/API/同步）通过 |
| FAIL（发现问题）| 0 | 无 HIGH 置信度违规 |
| SUSPICIOUS（需关注）| 3 | 1 MED + 2 LOW，均非阻塞 |

**结论：无 FAIL 红线问题，可交付。** 3 条 SUSPICIOUS 中 2 条继承自已合入的 V2 黄金模板（非本次回归），1 条为已修复的日志语法。

---

## 需关注（MED 置信度）

### [TOPK-6] nan/inf/±0 特殊值 — 除零路径未守卫（~65%）
- **问题描述**：`op_kernel/arch35/apply_adam_with_amsgrad_kernel.h:238-241`，`var_t = var - lr_t*m_t / (sqrt(vhat_t) + epsilon)`。若外部传入 `epsilon=0` 且首步 `vhat=v=0` → `sqrt(vhat_t)+epsilon = 0` → `Div` 除零 → inf/NaN，经 `Sub` 传播污染 var 输出。tiling 侧 `ReadScalars` 只读值不校验 `epsilon>0`。
- **代码片段**（apply_adam_with_amsgrad_kernel.h:236-242）：
  ```cpp
  // var_t = var - (lr_t * m_t) / (sqrt(vhat_t) + epsilon)
  // 先乘 lr_t 再除：lr_t≈1e-3 先缩小 m_t 量级，避免 m_t 接近上限时中间除法溢出 inf
  Sqrt(tmpA_, vhatF_, currentNum);
  Adds(tmpA_, tmpA_, epsilon_, currentNum);   // 除数 = sqrt(vhat_t) + epsilon，可能为 0
  Muls(tmpB_, mF_, lrT_, currentNum);
  Div(tmpB_, tmpB_, tmpA_, currentNum);       // ← epsilon=0 且 vhat_t=0 时除零
  Sub(varF_, varF_, tmpB_, currentNum);
  ```
- **判定依据**：是否违规取决于「epsilon=0 是否属合法输入」——契约上 epsilon 为正的数值稳定项。**同族已合入的 apply_adam_with_amsgrad_v2 kernel 有逐字相同的除法结构、同样不守卫 epsilon**（该算子已过 CI 上库），说明这是本族既定契约。故定为 SUSPICIOUS 而非 FAIL。
- **修复建议**（可选，与 V2 保持一致则不改）：若要加固，在 proto/README 显式声明 `epsilon>0` 契约，或 tiling 侧 `OP_CHECK_IF(epsilon<=0)` 校验。**建议与 V2 模板保持一致，不单独加固**，避免同族行为分叉。

---

## 疑似（LOW 置信度）

### [PERF-3] Double Buffer 未启用（~50%，已文档化取舍）
- **问题描述**：`kernel.h:47` `BUFFER_NUM = 1`（single_buffer），9 个 TQue 单缓冲，CopyIn→Compute→CopyOut 三段无跨迭代流水重叠。
- **判定依据**：性能建议非红线。**V2 模板同为 single_buffer**；UB 预算已达 `64*ubLength_` 字节，双缓冲需队列部分翻倍并重算 ubFactor。属已知性能取舍，头文件注释明确标注。
- **修复建议**：如吞吐敏感可评估 `BUFFER_NUM=2` + 下调 ubFactor；否则维持与 V2 一致。

### [SEC-11.4] 日志英语语法（LOW，已修复）
- **问题描述**：`tiling_arch35.cpp:121` `"only float32 supported"` 缺系动词。
- **状态**：**已修复** → `"only float32 is supported"`。

### [TIL-3 观察项] fp32-only 下升精度 TBuf 冗余（<30%，非违规）
- **问题描述**：fp32-only（T=float）下 `LoadAndUpcast` 的 `Adds(+0.0f)` 为同型拷贝，5 个 fp32 升精度 TBuf 与 5 个 VECIN 内容重复，多占 ~20B/elem。
- **判定依据**：为后续 fp16/bf16 多 dtype 扩展预留的前向兼容设计，已在 UB 预算内（88.9% 占用不溢出），文档化取舍，非资源不足。维持 PASS。

---

## 重点关注项验证结论（用户指定）

| 关注点 | 结论 |
|--------|------|
| kernel in-place 写回 m/v/vhat 到输入 GM | ✅ 正确。同迭代内 CopyIn 读入全部完成 → 计算 → CopyOut 写回，队列同步保证读写无别名冲突（对齐 adadelta 模式） |
| EnQue/DeQue 同步配对 | ✅ 9 对逐队列闭合（5 入 CopyIn↔LoadAndUpcast，4 出 DowncastAndStore↔CopyOut），AllocTensor/FreeTensor 9↔9 |
| DataCopyPad 对齐 | ✅ blockLen=currentNum*sizeof(T) 字节单位正确、srcStride/dstStride=0；UB 侧 AllocTensor 天然 32B 对齐，GM 侧非对齐由 DataCopyPad 处理 |
| 除零/溢出保护 | ✅ lr_t 分母有 `denom==0→1` 守卫；整型除法除数均为校验过的 coreNum/编译期常量；⚠️ 仅 Div 除数 epsilon=0 边界见 TOPK-6（同 V2 契约） |
| host tiling 空 tensor/dtype 校验 | ✅ totalNum==0 → blockFactor=ubFactor=0 + kernel Process 提前 return；dtype!=DT_FLOAT 及 m/v/vhat/grad 异构 dtype 均 GRAPH_FAILED |
| UB 容量 | ✅ 分母 bytesPerElem=72 > 实际 64，恒留 ~11% 余量，永不溢出；ubFactor 上限 ~3640 << DataCopyPad blockLen 上限 524287 |

## 通过条例（摘要）
SEC-1.1/1.2/1.3/2.1/2.2/2.3/3.1/3.3/3.4/3.5/4.1/4.2/5.1/5.2/8.3/9.1/11.1/11.2、
TOPK-1/2/3/4/5/7/8/9/10、API-1/2/3/6/7/8/9/10、PERF-1/2/4/5/6/7、PREC-1/3、TIL-1/2/3、CG-1.1/4.2/8.1/10.6/15.5 等全部 PASS。
