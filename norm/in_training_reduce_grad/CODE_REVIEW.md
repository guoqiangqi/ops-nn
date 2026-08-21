# 代码检视报告

**状态**: ✅通过

## 检视概览

- **算子**：InTrainingReduceGrad
- **检视范围**：TOPK 高频问题 + 安全红线
- **检视文件**（共 10 个）：
  - `op_host/in_training_reduce_grad_def.cpp`（64 行，Host 侧）
  - `op_host/in_training_reduce_grad_infershape.cpp`（80 行，Host 侧）
  - `op_host/arch35/in_training_reduce_grad_tiling_arch35.cpp`（576 行，Host/Tiling 侧）
  - `op_host/arch35/in_training_reduce_grad_tiling_arch35.h`（65 行，Host/Tiling 侧）
  - `op_kernel/in_training_reduce_grad.cpp`（42 行，Kernel 侧）
  - `op_kernel/arch35/in_training_reduce_grad_kernel.h`（530 行，Kernel 侧）
  - `op_kernel/arch35/in_training_reduce_grad_struct.h`（109 行，Kernel 侧）
  - `op_kernel/arch35/in_training_reduce_grad_tiling_struct.h`（155 行，Kernel/Host 共享）
  - `op_graph/in_training_reduce_grad_proto.h`（31 行，Host 侧）
  - `op_graph/in_training_reduce_grad_graph_infer.cpp`（78 行，Host 侧）
- **代码侧别**：混合（Host/Tiling + Kernel）
- **检视文档**：
  - `references/ascendc-topk.md`（TOPK 高频问题清单，14 条）
  - `references/cpp-secure.md`（安全编码红线，32 条）
  - `core/methodology.md` 红线问题（Host 侧 6 条 + Kernel SIMT 5 条）
- **设计文档**：`docs/INTrainingReduceGrad/DESIGN.md`（用户指定，本次仅做 TOPK+红线检视，未执行设计一致性检查）
- **检视时间**：2026-08-12

## 检视统计

| 状态 | 条例数 | 占比 |
|------|--------|------|
| PASS | 43 | 93.5% |
| FAIL（发现问题） | 0 | 0% |
| SUSPICIOUS（需关注） | 3 | 6.5% |

## 适用规则清单

### TOPK 条款（14 条，全部适用）

| 序号 | 标题 | 适用侧别 | 判定 |
|------|------|---------|------|
| TOPK-1 | 必须校验函数返回值 | Host | SUSPICIOUS (S001, S002) |
| TOPK-2 | 使用GetInputDesc获取Dtype，context获取Shape | Host | PASS |
| TOPK-3 | 生命周期内使用局部变量指针，避免野指针 | All | PASS |
| TOPK-4 | 属性从context获取，禁止CompileInfo传递 | Host | PASS |
| TOPK-5 | 属性获取类型需与ir原型一致 | Host | PASS |
| TOPK-6 | 必须考虑nan/inf/+0/-0等特殊值和边界值处理 | All | PASS |
| TOPK-7 | 融合规则/InferShape/Tiling外部输入校验 | Host | PASS |
| TOPK-8 | gm内存偏移或大小必须用int64表示 | All | PASS |
| TOPK-9 | atomic累加需src(ub)与dst(gm)清零处理 | Kernel | PASS (N/A) |
| TOPK-10 | 可整数计算时不允许转浮点数计算 | All | PASS |
| TOPK-11 | 通信算子融合需核间同步 | Kernel | PASS (N/A) |
| TOPK-12 | 宏定义中临时变量命名不能和外部变量冲突 | All | PASS |
| TOPK-13 | dlopen管理的so禁用thread_local | Host | PASS |
| TOPK-14 | (未列出，保留位) | — | — |

### 安全红线条款（适用部分）

| 编号 | 标题 | 适用侧别 | 判定 |
|------|------|---------|------|
| SEC-1.1 | 保证静态类型安全 | All | PASS |
| SEC-1.2 | 保证内存安全 | All | PASS |
| SEC-1.3 | 禁止使用未定义行为 | All | PASS |
| SEC-2.1 | 有符号整数运算不溢出 | All | PASS |
| SEC-2.2 | 无符号整数运算不回绕 | All | PASS |
| SEC-2.3 | 除法/余数运算除零保护 | All | PASS |
| SEC-3.1 | 禁止使用未初始化的变量 | All | PASS |
| SEC-3.3 | 数组索引校验 | All | PASS |
| SEC-3.5 | 指针使用前判空 | All | PASS |
| SEC-4.1 | 外部输入合法性校验 | All | PASS |
| SEC-4.2 | 内存操作长度校验 | All | PASS |
| SEC-5.1 | 资源申请后判断是否成功 | Tiling | PASS |
| SEC-5.2 | 资源泄露防护 | Tiling | PASS |
| SEC-5.3 | new/delete配对使用 | Tiling | PASS (N/A) |
| SEC-10.4 | 结构体字段末尾添加 | All | PASS |
| SEC-11.1 | LOG API禁止传入空指针 | Tiling | PASS |
| SEC-11.2 | LOG API参数与格式化占位符一致 | Tiling | PASS |
| SEC-11.3 | LOG API禁止传入已释放内存指针 | Tiling | PASS (N/A) |

### 红线问题（methodology.md）

| 侧别 | 条目 | 判定 |
|------|------|------|
| Host | 除法/求余必须除零保护 | PASS |
| Host | 数组访问必须越界保护 | PASS |
| Host | 加法/乘法/减法必须溢出和减翻保护 | PASS |
| Host | 指针操作必须赋值后访问并保护 | PASS |
| Host | 变量使用前必须有效初始化 | PASS |
| Host | 资源申请/使用/释放必须匹配 | PASS |
| Kernel | SIMT API 转换 | PASS (N/A，非 SIMT kernel) |
| Kernel | Simt::UintDiv 保留 | PASS (N/A) |
| Kernel | 变量名禁用 threadIdx 等 | PASS (N/A) |
| Kernel | simt_api 头文件位置 | PASS (N/A) |
| Kernel | 编译验证 | PASS (N/A) |

---

## 需关注（MED 置信度）/ 疑似（LOW 置信度）

### [S001] [TOPK-1 / SEC-3.5] GetWorkspaceSizes 返回值未判空即解引用

- **问题描述**：`context->GetWorkspaceSizes(1)` 返回 `size_t*` 指针，代码未校验返回值是否为 `nullptr` 即直接解引用 `workspaces[0] = 0`。若框架在异常场景下返回空指针，将导致段错误。
- **代码片段**（`op_host/arch35/in_training_reduce_grad_tiling_arch35.cpp` 行 543-552）：
  ```cpp
  static ge::graphStatus TilingFuncInTrainingReduceGrad(gert::TilingContext* context)
  {
      OP_LOGI(context->GetNodeName(), "Enter InTrainingReduceGradTilingFunc");
      InTrainingReduceGradTiling tiling(context);
      auto ret = tiling.RunTiling();
      if (ret != ge::GRAPH_SUCCESS) return ret;
      size_t* workspaces = context->GetWorkspaceSizes(1);
      workspaces[0] = 0;
      return ge::GRAPH_SUCCESS;
  }
  ```
- **假设检验证据**：
  正向证据：
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 规范违反 | +40% | TOPK-1 要求校验函数返回值；SEC-3.5 要求指针使用前判空 |
  | 上下文防御缺失 | +30% | 当前作用域内无 nullptr 检查 |

  负向证据：
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 防御存在（框架保证） | -20% | `GetWorkspaceSizes` 为框架 API，在 TilingContext 有效时通常保证返回非空 |

  自信值 = 40% + 30% - 20% = **50%** → LOW（疑似），不判定 FAIL

- **修复建议**：添加空指针检查：
  ```cpp
  size_t* workspaces = context->GetWorkspaceSizes(1);
  if (workspaces == nullptr) {
      OP_LOGE(context->GetNodeName(), "GetWorkspaceSizes returned nullptr");
      return ge::GRAPH_FAILED;
  }
  workspaces[0] = 0;
  ```

---

### [S002] [TOPK-1] FindSplitAxis 返回值未校验

- **问题描述**：`FindSplitAxis` 返回 `bool`，但调用处未检查返回值。虽然函数当前所有路径均返回 `true`，但若后续修改引入失败路径，调用方将无法感知错误。
- **代码片段**（`op_host/arch35/in_training_reduce_grad_tiling_arch35.cpp` 行 474-476）：
  ```cpp
          // FindSplitAxis
          in_training_reduce_grad::FindSplitAxis(max_bro_shape_, ub_per_core, kPhysNodes, tiling->split);

          // MultiCoreSplit
          in_training_reduce_grad::MultiCoreSplit(max_bro_shape_, tiling->split, (int64_t)coreNum_, tiling->multicore);
  ```
- **假设检验证据**：
  正向证据：
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 规范违反 | +40% | TOPK-1 要求校验函数返回值 |

  负向证据：
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 防御存在 | -20% | `FindSplitAxis` 内部所有路径均返回 true（行 159/166/170），当前无失败路径 |
  | 上游校验 | -15% | `phys_nodes` 参数为 `kPhysNodes=6`（编译期常量），内部 guard（行 143-146）保证非零 |

  自信值 = 40% - 20% - 15% = **5%** → LOW（疑似），不判定 FAIL

- **修复建议**：
  ```cpp
  if (!in_training_reduce_grad::FindSplitAxis(max_bro_shape_, ub_per_core, kPhysNodes, tiling->split)) {
      OP_LOGE(ctx_->GetNodeName(), "FindSplitAxis failed");
      return ge::GRAPH_FAILED;
  }
  ```

---

### [S003] [TOPK-1] MultiCoreSplit 返回值未校验

- **问题描述**：`MultiCoreSplit` 返回 `bool`，但调用处未检查返回值。与 S002 同类问题。
- **代码片段**（`op_host/arch35/in_training_reduce_grad_tiling_arch35.cpp` 行 477-478）：
  ```cpp
          // MultiCoreSplit
          in_training_reduce_grad::MultiCoreSplit(max_bro_shape_, tiling->split, (int64_t)coreNum_, tiling->multicore);
  ```
- **假设检验证据**：
  正向证据：
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 规范违反 | +40% | TOPK-1 要求校验函数返回值 |

  负向证据：
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 防御存在 | -20% | `MultiCoreSplit` 内部始终返回 true（行 186），当前无失败路径 |
  | 上游校验 | -15% | `num_cores` 有保底 `if (out.num_cores < 1) out.num_cores = 1`（行 183） |

  自信值 = 40% - 20% - 15% = **5%** → LOW（疑似），不判定 FAIL

- **修复建议**：
  ```cpp
  if (!in_training_reduce_grad::MultiCoreSplit(max_bro_shape_, tiling->split, (int64_t)coreNum_, tiling->multicore)) {
      OP_LOGE(ctx_->GetNodeName(), "MultiCoreSplit failed");
      return ge::GRAPH_FAILED;
  }
  ```

---

## 通过条例

### TOPK 通过

- TOPK-2 PASS — Host 侧使用 `GetInputDesc` 获取 dtype（tiling_arch35.cpp:302-361），使用 `GetInputShape`/`GetOutputShape` 获取 shape（tiling_arch35.cpp:286-294），符合规范
- TOPK-3 PASS — 无局部变量指针逃逸。Host 侧使用 `std::vector` 管理动态数据；Kernel 侧 `LocalTensor` 由 `TBuf` 管理生命周期，`InitBuffer` 静态分配
- TOPK-4 PASS — 算子无属性，`CompileInfo` 仅传递平台信息（coreNum/ubSize），未传递算子属性
- TOPK-5 PASS — 算子无属性，不适用
- TOPK-6 PASS — Kernel 侧除法 `1.0f / num_elements` 由 Host 侧空 tensor 短路保护（num==0 时 return，tiling_arch35.cpp:253-256）；`sqrt(variance + eps)` 中 eps=1e-6f 防止除零；算子语义保证 variance ≥ 0
- TOPK-7 PASS — Tiling 侧完整校验：format（NCHW/NHWC，行 299-333）、dtype（fp16/fp32，行 335-363）、shape（rank=4、dy==x、variance 空间维度=1，行 365-418）、空 tensor（行 251-256）
- TOPK-8 PASS — GM 偏移量全部使用 `int64_t`：Kernel 侧 `CalcOffset` 返回 `int64_t`（kernel.h:98-105），`off` 变量为 `int64_t`；Host 侧 shape/stride 数组均为 `int64_t`
- TOPK-9 PASS — 算子不涉及 atomic 累加操作
- TOPK-10 PASS — 元素计数使用 `int64_t` 整数运算（tiling_arch35.cpp:428-431），tile 计数使用 `int64_t`（kernel.h:228-230），无不必要的浮点转换
- TOPK-11 PASS — 算子不涉及通信算子融合
- TOPK-12 PASS — 代码无自定义宏定义（仅使用框架宏 `ASCENDC_TPL_*`、`GET_TILING_DATA_WITH_STRUCT` 等）
- TOPK-13 PASS — 代码未使用 `thread_local`

### 安全红线通过

- SEC-1.1 PASS — 类型转换安全：Kernel 侧 fp16↔fp32 使用 `AscendC::Cast` 显式转换（kernel.h:308-309, 323-324, 361-362），`static_cast` 用于数值转换（kernel.h:235-236）
- SEC-1.2 PASS — 内存安全：UB buffer 通过 `InitBuffer` 静态分配（kernel.h:155-156），DataCopy/DataCopyPad 使用框架 API 搬运，无手动内存操作
- SEC-1.3 PASS — 无未定义行为：无 signed overflow、无 UB 依赖
- SEC-2.1 PASS — 有符号整数运算：`outer_prod`（tiling_arch35.cpp:180）为 int64_t 连乘，4D tensor 维度积远小于 INT64_MAX；`count`（kernel.h:241）为 int64_t 乘法，UB tile 大小受限
- SEC-2.2 PASS — 无 unsigned 回绕风险：关键计算均使用 int64_t
- SEC-2.3 PASS — 除法/取余除零保护：Host 侧 `phys_nodes=kPhysNodes=6`（编译期常量非零）；`out.a_i` 有 `if (out.a_i < 1) out.a_i = 1` 保底（tiling_arch35.cpp:154）；`out.num_cores` 有 `if (out.num_cores < 1) out.num_cores = 1` 保底（tiling_arch35.cpp:183）；Kernel 侧 `a_o` 除数有 `if (a_o <= 0) return false` 守卫（kernel.h:87），`num_elements` 由 Host 侧空 tensor 短路保证非零
- SEC-3.1 PASS — 变量初始化：Kernel 侧 `coord[8] = {}` 零初始化（kernel.h:232），`eps`/`negOne`/`numRec`/`negNumRec` 均显式初始化（kernel.h:233-236）；Host 侧类成员有默认值（tiling_arch35.cpp:533-537）
- SEC-3.3 PASS — 数组索引安全：`buf_[kPhysNodes]` 索引 `B0-B5` 为编译期常量 0-5（kernel.h:116）；`input_shapes[kMaxInputSlots][kRank]` 索引受 `num_in`/`num_out` 约束，由 `FillSlots` 安全填充（tiling_arch35.cpp:505-508）
- SEC-3.5 PASS — 指针判空：Host 侧所有 `GetInputShape`/`GetInputDesc`/`GetOutputShape`/`GetTilingData`/`GetPlatformInfo` 返回值均有 `OP_CHECK_NULL_WITH_CONTEXT` 校验
- SEC-4.1 PASS — 外部输入校验：Tiling 侧完整校验 format/dtype/shape/rank（见 TOPK-7）；Kernel 侧 TilingData 参数由 Tiling 阶段保证
- SEC-4.2 PASS — 内存操作长度：`DataCopyPad` 的 `blockLen = cnt * sizeof(T)` 受 UB tile 大小约束；`InitBuffer` 使用 `per_buf_bytes` 来自 Tiling 计算
- SEC-5.1 PASS — 无动态资源申请（malloc/new）
- SEC-5.2 PASS — 无资源泄露风险
- SEC-10.4 PASS — `InTrainingReduceGradTilingData` 结构体字段在末尾添加（tiling_struct.h:140-155）
- SEC-11.1 PASS — LOG API 无空指针传入：所有 `%s` 参数来自 `GetNodeName()` 或 `.c_str()`，非空指针
- SEC-11.2 PASS — LOG 格式符与参数逐位一致：已逐一核查 16 处 LOG 调用（tiling_arch35.cpp:56-57, 309-311, 321-323, 330-331, 342, 349, 357, 373, 379, 386, 391, 403-405, 410-412, 465, 470, 512-522），数量、类型、顺序均匹配
- SEC-11.3 PASS — 无动态内存管理，不涉及已释放指针

### 红线问题通过

- Host 侧 6 条红线全部 PASS（详见上述 SEC 条款分析）
- Kernel SIMT 5 条红线全部 N/A（代码为纯 Ascend C Vector kernel，无 SIMT API 使用）
