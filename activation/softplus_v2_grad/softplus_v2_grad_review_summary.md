# 代码检视报告

## 检视概览
- 算子：softplus_v2_grad
- 代码文件：13 个源文件（op_graph/ + op_host/ + op_kernel/）
- 代码侧别：混合（Kernel + Tiling + Host API）
- 检视文档：ascendc-api.md, ascendc-perf.md, ascendc-topk.md, cpp-general.md, cpp-secure.md, regbase-review-checks.md
- 总条例数：115 条
- 检视时间：2026-07-01

## 检视统计
| 状态 | 条例数 | 占比 |
|------|------|------|
| PASS | 112 | 97.4% |
| FAIL（发现问题）| 3 | 2.6% |
| SUSPICIOUS（需关注）| 1 | 0.9% |

## 发现问题（HIGH 置信度）

### [SEC-11.2] LOG 格式符与参数类型不匹配

- **问题描述**：Tiling 日志中 `int64_t` 类型使用 `%ld` 而非规则要求的 `%lld`，`uint64_t` 类型使用 `%lu` 而非规则要求的 `%llu`。规则速查表明确将 `%ld`/`%lu` 列为 int64_t/uint64_t 常见错误用法，后果为"截断为 32 位，后续参数错位"。

- **代码片段**（op_host/arch35/softplus_v2_grad_tiling_arch35.cpp 行 248-249）：
  ```cpp
  OP_LOGI(ctx_->GetNodeName(), "GetShapeInfo done rank %ld dtype %ld ub %lu core %lu",
      rank_, dtype_size_, compileInfo->ubSize, compileInfo->coreNum);
  ```
  `rank_`(int64_t)→%ld, `dtype_size_`(int64_t)→%ld, `ubSize`(uint64_t)→%lu, `coreNum`(uint64_t)→%lu。共 4 处类型不匹配。

- **代码片段**（op_host/arch35/softplus_v2_grad_tiling_arch35.cpp 行 334-345）：
  ```cpp
  OP_LOGI(ctx_->GetNodeName(), "TilingData: per_buf_bytes=%ld rank=%ld->R=%d "
          "max_bro_shape=%s "
          "split(axis=%ld a_i=%ld a_o=%ld a_i_tail=%ld) "
          "multi(cores=%ld tiles=%ld main=%ld core_tail=%ld) num_in=%ld num_out=%ld "
          "beta=%f threshold=%f",
          tiling->per_buf_bytes, rank_, (int)R,
          Arr2String(tiling->max_bro_shape, R).c_str(),
          tiling->split.axis, tiling->split.a_i, tiling->split.a_o, tiling->split.a_i_tail,
          tiling->multicore.num_cores, tiling->multicore.total_tiles,
          tiling->multicore.tiles_main, tiling->multicore.cores_tail,
          num_in, num_out,
          (double)tiling->beta, (double)tiling->threshold);
  ```
  12 个 `int64_t` 参数使用 `%ld`（per_buf_bytes, rank_, split.axis, split.a_i, split.a_o, split.a_i_tail, multicore.num_cores, multicore.total_tiles, multicore.tiles_main, multicore.cores_tail, num_in, num_out），均应为 `%lld`。

- **代码片段**（op_host/arch35/softplus_v2_grad_tiling_arch35.cpp 行 347-354）：
  ```cpp
  for (int64_t i = 0; i < num_in; i++)
      OP_LOGI(ctx_->GetNodeName(), "TilingData input[%ld]: shape=%s stride=%s",
              i, Arr2String(tiling->input_shapes[i], R).c_str(),
                 Arr2String(tiling->input_strides[i], R).c_str());
  for (int64_t i = 0; i < num_out; i++)
      OP_LOGI(ctx_->GetNodeName(), "TilingData output[%ld]: shape=%s stride=%s",
              i, Arr2String(tiling->output_shapes[i], R).c_str(),
                 Arr2String(tiling->output_strides[i], R).c_str());
  ```
  循环变量 `i`(int64_t) 使用 `%ld`，应为 `%lld`。

- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | +40% | 规则速查表明确 int64_t→%lld, uint64_t→%llu，代码使用 %ld/%lu |
| 上下文防御缺失 | +30% | 无编译期格式字符串校验（无 `__attribute__((format(printf,...)))` 或 `PRId64` 宏） |
| 领域关联 | +10% | Tiling 日志输出场景，匹配 SEC-11.2 检视领域 |

负向证据：无

自信值 = 40% + 30% + 10% = 80% ≥ 70% → 判定违规

- **修复建议**：将所有 `int64_t` 类型对应的 `%ld` 改为 `%lld`，`uint64_t` 类型对应的 `%lu` 改为 `%llu`。或者使用 `<cinttypes>` 中的 `PRId64`/`PRIu64` 宏。

---

### [SEC-3.5] 标量参数未做空指针校验

- **问题描述**：`aclnnSoftplusBackwardGetWorkspaceSize` 对 `beta` 和 `threshold` 两个 `aclScalar*` 参数未做空指针校验即直接解引用（调用 `ToFloat()`）。虽然 `CheckParams` 函数已对三个 tensor 参数（gradOutput/self/gradInput）做了空指针/类型/shape 全面校验，但遗漏了两个标量参数，形成防御不对称。该函数为公开 API 入口，`beta`/`threshold` 直接来自外部调用者。

- **代码片段**（op_host/op_api/aclnn_softplus_backward.cpp 行 103-158）：
  ```cpp
  static aclnnStatus CheckParams(const aclTensor *gradOutput, const aclTensor *self,
                                  const aclTensor *gradInput) {
      CHECK_RET(CheckNotNull(gradOutput, self, gradInput), ACLNN_ERR_PARAM_NULLPTR);
      CHECK_RET(CheckDtypeValid(gradOutput, self, gradInput), ACLNN_ERR_PARAM_INVALID);
      CHECK_RET(CheckShape(gradOutput, self, gradInput), ACLNN_ERR_PARAM_INVALID);
      return ACLNN_SUCCESS;
  }

  // ... 中间调用 ...

      auto ret = CheckParams(gradOutput, self, gradInput);  // 仅校验 tensor
      CHECK_RET(ret == ACLNN_SUCCESS, ret);

      // 后续直接使用 beta/threshold，无空指针检验：
      float betaVal = beta->ToFloat();           // 行157: beta 未判空
      float thresholdVal = threshold->ToFloat(); // 行158: threshold 未判空
  ```

- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | +40% | SEC-3.5 要求指针解引用前必须判空 |
| 上下文防御缺失 | +30% | CheckParams 校验了 tensor 却遗漏了 scalar，防御不对称 |
| 调用链风险 | +15% | 该函数为公开 API 入口，参数直接来自外部调用者 |

负向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 框架惯例 | -15% | aclScalar 通常由 aclCreateScalar 创建，实践中极少为 null |

自信值 = 40% + 30% + 15% + (-15%) = 70% ≥ 70% → 判定违规

- **修复建议**：在 `aclnnSoftplusBackwardGetWorkspaceSize` 中，于使用 `beta`/`threshold` 之前增加判空：
  ```cpp
  CHECK_RET(beta != nullptr, ACLNN_ERR_PARAM_NULLPTR);
  CHECK_RET(threshold != nullptr, ACLNN_ERR_PARAM_NULLPTR);
  ```
  或扩展 `CheckParams` 签名将 `beta`/`threshold` 一并校验。

---

### [GEN-1.3] 注释掉的调试代码未清理

- **问题描述**：Kernel 文件中存在注释掉的调试代码，包含 `GetValue` 和 `AscendC::printf` 调用。规则要求清理冗余/调试代码，避免误读和潜在维护风险。

- **代码片段**（op_kernel/arch35/softplus_v2_grad_kernel.h 行 317-318）：
  ```cpp
          // AscendC::printf("[DBG FP16 CopyIn] raw[0]=%f\n",
          //     (float)buf_[UB_TEMP].Get<T>().GetValue(0));

          // S1b: Cast UB_TEMP(fp16)→UB_GRAD_O_FP32(fp32), CAST_NONE（扩精度）
          AscendC::Cast(buf_[UB_GRAD_O_FP32].template Get<float>(),
                        buf_[UB_TEMP].template Get<T>(),
                        AscendC::RoundMode::CAST_NONE, count);
  ```

- **代码片段**（op_kernel/arch35/softplus_v2_grad_kernel.h 行 327-331）：
  ```cpp
          // DEBUG: verify bf16->fp32 Cast output (enable for bf16 debugging only)
          // if constexpr (!std::is_same_v<T, half> && !std::is_same_v<T, float>) {
          //     AscendC::printf("[DBG BF16 Cast] after S1b: UB_GRAD_O_FP32[0]=%f\n",
          //         buf_[UB_GRAD_O_FP32].Get<float>().GetValue(0));
          // }
  ```

- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | +40% | GEN-1.3 明确要求清理冗余/调试代码，两处注释掉的调试代码共 7 行 |
| 维护风险 | +30% | 注释掉的 GetValue 和 printf 表明该段曾用于调试，后续可能误导维护者 |
| 上下文加固 | +10% | GetValue 已被 API-1 禁止用作计算逻辑（调试用途可接受，但应在调通后删除） |

负向证据：无

自信值 = 40% + 30% + 10% = 80% ≥ 70% → 判定违规

- **修复建议**：删除行 317-318 和 327-331 的注释调试代码块。如需保留调试入口，使用条件编译宏（如 `#ifdef SOFTPLUS_V2_GRAD_DEBUG`）显式控制。

---

## 需关注（MED 置信度）

### [GEN-7.1] C 风格类型转换

- **问题描述**：Tiling 代码中大量使用 C 风格类型转换 `(int64_t)`、`(int)`、`(double)`，违反"使用 C++ 类型转换（static_cast 等）"规则。共涉及 17 处。

- **代码片段**（op_host/arch35/softplus_v2_grad_tiling_arch35.cpp 行 62-73）：
  ```cpp
  int64_t num_inputs  = (int64_t)input_shapes.size();
  int64_t num_outputs = (int64_t)output_shapes.size();
  int64_t max_rank = 0;
  for (auto& s : input_shapes)
      max_rank = std::max(max_rank, (int64_t)s.size());
  for (auto& s : output_shapes)
      max_rank = std::max(max_rank, (int64_t)s.size());
  // ...
  p.assign(max_rank - (int64_t)s.size(), 1);
  ```

- **其他位置**：行 115, 153, 165, 245 `(int64_t)max_bro_shape.size()`；行 267 `(int64_t)compileInfo->ubSize`；行 272 `(int64_t)compileInfo->coreNum`；行 277-278 `(int64_t)normal_*_shapes_.size()`；行 339 `(int)R`；行 345 `(double)tiling->beta`, `(double)tiling->threshold`。

- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | +40% | GEN-7.1 要求使用 static_cast<> 等 C++ 类型转换，17 处 C 风格转换 |
| 上下文防御缺失 | +30% | 无统一类型转换辅助函数封装 |

负向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 防御存在 | -20% | `reinterpret_cast` 已用于 CompileInfo 获取（CANN 框架标准模式），表明开发者了解 C++ 转换语法 |

自信值 = 40% + 30% + (-20%) = 50% < 70% → 标记为 SUSPICIOUS

- **修复建议**：将所有 C 风格转换替换为 C++ 等价形式：`(int64_t)expr` → `static_cast<int64_t>(expr)`, `(int)R` → `static_cast<int>(R)`, `(double)x` → `static_cast<double>(x)`。

---

## 通过条例

```
[API-1] PASS
[API-2] PASS
[API-3] PASS
[API-4] PASS
[API-6] PASS
[API-7] PASS
[API-8] PASS
[API-9] PASS
[API-10] PASS
[API-12] PASS
[PERF-1] PASS
[PERF-2] PASS
[PERF-3] PASS
[PERF-4] PASS
[PERF-5] PASS
[PERF-6] PASS
[PERF-7] PASS
[PREC-1] PASS
[PREC-3] PASS
[TIL-1] PASS
[TIL-2] PASS
[TIL-3] PASS
[RB-1] PASS
[RB-2] PASS
[RB-3] PASS
[RB-4] PASS
[RB-5] PASS
[topk-1] PASS
[topk-2] PASS
[topk-3] PASS
[topk-4] PASS
[topk-5] PASS
[topk-6] PASS
[topk-7] PASS
[topk-8] PASS
[topk-9] PASS
[topk-10] PASS
[topk-11] PASS
[topk-12] PASS
[topk-13] PASS
[SEC-1.1] PASS
[SEC-1.2] PASS
[SEC-1.3] PASS
[SEC-2.1] PASS
[SEC-2.2] PASS
[SEC-2.3] PASS
[SEC-3.1] PASS
[SEC-3.2] PASS
[SEC-3.3] PASS
[SEC-3.4] PASS
[SEC-3.5] PASS
[SEC-3.6] PASS
[SEC-4.1] PASS
[SEC-4.2] PASS
[SEC-5.1] PASS
[SEC-5.2] PASS
[SEC-5.3] PASS
[SEC-5.4] PASS
[SEC-8.1] PASS
[SEC-8.2] PASS
[SEC-8.3] PASS
[SEC-9.1] PASS
[SEC-10.1] PASS
[SEC-10.2] PASS
[SEC-10.3] PASS
[SEC-10.4] PASS
[SEC-10.5] PASS
[SEC-11.1] PASS
[SEC-11.3] PASS
[SEC-11.4] PASS
[GEN-1.1] PASS
[GEN-2.2] PASS
[GEN-2.3] PASS
[GEN-2.4] PASS
[GEN-2.5] PASS
[GEN-2.6] PASS
[GEN-3.1] PASS
[GEN-3.2] PASS
[GEN-4.2] PASS
[GEN-4.3] PASS
[GEN-5.2] PASS
[GEN-5.3] PASS
[GEN-6.1] PASS
[GEN-6.2] PASS
[GEN-8.1] PASS
[GEN-9.1] PASS
[GEN-10.2] PASS
[GEN-10.3] PASS
[GEN-10.4] PASS
[GEN-10.5] PASS
[GEN-10.6] PASS
[GEN-11.1] PASS
[GEN-12.1] PASS
[GEN-13.1] PASS
[GEN-13.2] PASS
[GEN-13.3] PASS
[GEN-14.1] PASS
[GEN-14.2] PASS
[GEN-14.3] PASS
[GEN-14.4] PASS
[GEN-15.1] PASS
[GEN-15.2] PASS
[GEN-15.3] PASS
[GEN-15.4] PASS
[GEN-15.5] PASS
[GEN-15.6] PASS
[GEN-15.7] PASS
```
