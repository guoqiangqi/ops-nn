# 代码检视报告

## 检视概览
- 代码文件：
  1. `matmul/mat_mul_v3/op_graph/fusion_pass/matmul_biasadd_fusion_pass.cpp`
  2. `matmul/mat_mul_v3/op_graph/fusion_pass/matmul_biasadd_fusion_pass.h`
  3. `matmul/mat_mul_v3/tests/ut/op_graph/test_matmul_biasadd_fusion_pass.cpp`
- 代码侧别：其他（图融合 Pass 侧 / op_graph/fusion_pass）
- 检视文档：ascendc-topk.md, cpp-secure.md
- 总条例数：29
- 设计文档来源：
  - `matmul/mat_mul_v3/README.md`
  - `matmul/mat_mul_v3/docs/aclnnAddmm&aclnnInplaceAddmm.md`
  - `matmul/mat_mul_v3/docs/aclnnAddmmWeightNz.md`
- 检视时间：2026-08-28

## 检视统计
| 状态 | 条例数 | 占比 |
|------|------|------|
| PASS | 28 | 96.6% |
| FAIL（发现问题）| 1 | 3.4% |
| SUSPICIOUS（需关注）| 0 | 0% |

## 设计一致性检查
- 文档来源：`README.md`, `aclnnAddmm&aclnnInplaceAddmm.md`, `aclnnAddmmWeightNz.md`
- 总体评级：**一致**

| 策略 | 维度 | 设计期望 | 实现实际 | 判定 |
|------|------|---------|---------|------|
| S1 | 架构匹配 | bias 内嵌 MatMul，融合 Pass 架构（C=op(A)@op(B)+bias） | PatternFusionPass 三阶段模式（Patterns/MeetRequirements/Replacement），融合后生成 MatMul(has_bias=true) 节点，bias 作为第 3 输入 | ✅ |
| S2 | 分支覆盖 | 覆盖 4 种 MatMul 类型 × 3 种 Add 模式 = 12 种 pattern | BuildAllBiasAddPatterns 构建 12 个 pattern（行285-307），全分支覆盖 | ✅ |
| S3 | API清单 | aclnn 级 API（aclnnAddmm/aclnnInplaceAddmm/aclnnAddmmWeightNz） | 图操作 API（EsGraphBuilder/CompliantNodeBuilder/REG_FUSION_PASS），不同抽象层级 | N/A |
| S4 | 数据流追踪 | x1,x2→MatMul→Add/BiasAdd→output 融合为 x1,x2,bias→MatMul(has_bias)→output | Pattern 匹配 + Replacement 创建新 MatMul 节点 + InferShape 保证 shape 正确 | ✅ |
| S5 | 参数语义 | has_bias=true 标记 bias 内嵌 MatMul；transpose/adj/offset_x 属性正确迁移 | SetAttr(kAttrHasBias, true)（行394）；CopyMatMulAttrs 按类型选择属性名（行366-395） | ✅ |
| S6 | 伪代码映射 | 头注释融合示意图（x1 x2 bias → MatMul(has_bias) → output） | Pattern（行259-283）+ Replacement（行472-484）逻辑与示意图一致 | ✅ |
| S7 | 约束合规 | bias 为 1D、维度匹配、版本门控、防重复融合 | CheckAddDtype（行140-143）+ ValidateFusionPreconditions（行197-216）+ IsTargetVersion（行58-66） | ✅ |

### 其他发现
- **死代码**：`HasOffsetWInput`（`matmul_biasadd_fusion_pass.cpp:107-110`）已定义但全文未调用，为残留代码，建议清理。
- **结构性摘要偏差**：`code_summary.md` 描述的是 `matmul_reshape_biasadd_fusion_pass.cpp` 的结构（含 Run/CommitFusion 等函数），而非目标文件 `matmul_biasadd_fusion_pass.cpp`（Pattern-based 架构）。行号和函数清单不完全适用，但不影响检视结论。

## 发现问题（HIGH 置信度）

### [TOPK-1] 必须校验函数返回值

- **问题描述**：`matmul_biasadd_fusion_pass.cpp` 中 4 处调用返回 `graphStatus` 的框架 API（`GetOutputDesc`、`UpdateOutputDesc`、`GetInputDesc`、`SetAttr`）后未校验返回值。同文件内其他位置（行133, 135, 355, 357, 359, 361 等）对相同 API 使用了 `FUSION_PASS_CHECK` 校验，说明这些 API 确实可能失败，此处遗漏了校验。若 API 调用失败，后续基于无效 `TensorDesc` 或未设置的属性操作可能导致融合结果不正确。

---

#### 违规 1：`GetOutputDesc` 和 `UpdateOutputDesc` 返回值未校验

- **代码片段**（`matmul/mat_mul_v3/op_graph/fusion_pass/matmul_biasadd_fusion_pass.cpp` 行 309-323）：
  ```cpp
  EsTensorHolder CreateReplaceInput(EsGraphBuilder& builder, int64_t idx, const char* name, const TensorDesc& srcDesc)
  {
      auto input = builder.CreateInput(idx, name, srcDesc.GetDataType(), srcDesc.GetFormat(),
                                       srcDesc.GetShape().GetDims());
      GNode inputNode = *input.GetProducer();
      TensorDesc desc;
      inputNode.GetOutputDesc(0, desc);        // 行315: 返回值未校验
      desc.SetDataType(srcDesc.GetDataType());
      desc.SetFormat(srcDesc.GetFormat());
      desc.SetShape(srcDesc.GetShape());
      desc.SetOriginShape(srcDesc.GetShape());
      desc.SetOriginFormat(srcDesc.GetFormat());
      inputNode.UpdateOutputDesc(0, desc);      // 行321: 返回值未校验
      return input;
  }
  ```

- **假设检验证据**：

  正向证据：
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 规范违反 | +40% | `GetOutputDesc` 返回 `graphStatus`，同文件行361 以 `FUSION_PASS_CHECK` 校验同一 API，此处未校验 |
  | 上下文防御缺失 | +30% | 无任何防御，`desc` 立即用于后续 Set 操作 |
  | 数据流风险 | +15% | 若 `GetOutputDesc` 失败，`desc` 状态未知，后续 Set 和 `UpdateOutputDesc` 基于无效数据 |
  | 领域关联 | +10% | Host 侧融合 Pass 代码，命中 TOPK-1 `[适用: Host]` |

  负向证据：无

  自信值 = 95% ≥ 70% → 判定违规

- **修复建议**：
  ```cpp
  FUSION_PASS_CHECK(inputNode.GetOutputDesc(0, desc) != GRAPH_SUCCESS,
                    OPS_LOG_E(kPassName, "Get output desc failed for idx %lld.", idx),
                    return EsTensorHolder(nullptr));
  // ... Set operations ...
  FUSION_PASS_CHECK(inputNode.UpdateOutputDesc(0, desc) != GRAPH_SUCCESS,
                    OPS_LOG_E(kPassName, "Update output desc failed for idx %lld.", idx),
                    return EsTensorHolder(nullptr));
  ```

---

#### 违规 2：`GetInputDesc` 返回值未校验

- **代码片段**（`matmul/mat_mul_v3/op_graph/fusion_pass/matmul_biasadd_fusion_pass.cpp` 行 325-339）：
  ```cpp
  Status InferShape(const GraphUniqPtr& replaceGraph, const std::vector<SubgraphInput>& subgraphInputs)
  {
      std::vector<ge::Shape> inputShapes;
      for (const auto& subgraphInput : subgraphInputs) {
          const auto& allInputs = subgraphInput.GetAllInputs();
          if (allInputs.empty()) {
              continue;
          }
          auto matchNode = allInputs[0];
          TensorDesc tensorDesc;
          matchNode.node.GetInputDesc(matchNode.index, tensorDesc);  // 行335: 返回值未校验
          inputShapes.emplace_back(tensorDesc.GetShape());
      }
      return GeUtils::InferShape(*replaceGraph, inputShapes);
  }
  ```

- **假设检验证据**：

  正向证据：
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 规范违反 | +40% | `GetInputDesc` 返回 `graphStatus`，同文件行133, 135, 355, 357, 359 均以 `FUSION_PASS_CHECK` 校验，此处未校验 |
  | 上下文防御缺失 | +30% | 无防御，`tensorDesc` 立即用于 `GetShape()` |
  | 数据流风险 | +15% | 若失败，无效 shape 传入 `GeUtils::InferShape`，导致整个替换子图形状推导错误 |
  | 领域关联 | +10% | Host 侧融合 Pass 代码 |

  负向证据：无

  自信值 = 95% ≥ 70% → 判定违规

- **修复建议**：
  ```cpp
  if (matchNode.node.GetInputDesc(matchNode.index, tensorDesc) != GRAPH_SUCCESS) {
      OPS_LOG_W(kPassName, "Get input desc failed, skip this input.");
      continue;
  }
  inputShapes.emplace_back(tensorDesc.GetShape());
  ```

---

#### 违规 3：`SetAttr` 返回值未校验（4 处）

- **代码片段**（`matmul/mat_mul_v3/op_graph/fusion_pass/matmul_biasadd_fusion_pass.cpp` 行 366-395）：
  ```cpp
  void CopyMatMulAttrs(const GNode& matchedMatmulNode, GNode& newMatmulNode, const AscendString& targetOpTypeStr)
  {
      bool isBatch = IsBatchOpType(targetOpTypeStr);
      const char* transAttr1 = isBatch ? kAttrAdjX1 : kAttrTransposeX1;
      const char* transAttr2 = isBatch ? kAttrAdjX2 : kAttrTransposeX2;

      bool transX1 = false;
      bool transX2 = false;
      if (matchedMatmulNode.GetAttr(transAttr1, transX1) != GRAPH_SUCCESS) {
          OPS_LOG_D(kPassName, "Get %s attr failed, use default false.", transAttr1);
          transX1 = false;
      }
      if (matchedMatmulNode.GetAttr(transAttr2, transX2) != GRAPH_SUCCESS) {
          OPS_LOG_D(kPassName, "Get %s attr failed, use default false.", transAttr2);
          transX2 = false;
      }
      newMatmulNode.SetAttr(transAttr1, transX1);    // 行382: 返回值未校验
      newMatmulNode.SetAttr(transAttr2, transX2);    // 行383: 返回值未校验

      int64_t offsetX = 0;
      if (matchedMatmulNode.GetAttr(kAttrOffsetX, offsetX) == GRAPH_SUCCESS) {
          newMatmulNode.SetAttr(kAttrOffsetX, offsetX);  // 行387: 返回值未校验
          OPS_LOG_D(kPassName, "Copy offset_x = %lld to new node.", static_cast<long long>(offsetX));
      }

      CopyOtherAttrs(matchedMatmulNode, newMatmulNode, kPassName);

      bool hasBias = true;
      newMatmulNode.SetAttr(kAttrHasBias, hasBias);     // 行394: 返回值未校验（核心属性）
  }
  ```

- **假设检验证据**：

  正向证据：
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 规范违反 | +40% | `SetAttr` 返回 `graphStatus`，4 处均未校验 |
  | 上下文防御缺失 | +30% | 无防御代码 |
  | 领域关联 | +10% | Host 侧融合 Pass，`has_bias` 属性是融合核心标记，若设置失败则融合无效 |

  负向证据：无

  自信值 = 80% ≥ 70% → 判定违规

- **修复建议**：至少对 `kAttrHasBias` 的 `SetAttr`（行394）添加校验，因其为融合核心属性：
  ```cpp
  FUSION_PASS_CHECK(newMatmulNode.SetAttr(kAttrHasBias, hasBias) != GRAPH_SUCCESS,
                    OPS_LOG_E(kPassName, "Set has_bias attr failed."), );
  ```

---

#### 违规 4：`UpdateOutputDesc` 返回值未校验

- **代码片段**（`matmul/mat_mul_v3/op_graph/fusion_pass/matmul_biasadd_fusion_pass.cpp` 行 476-488）：
  ```cpp
      auto rMatMul = CreateMatMulLikeNode(builder, targetOpTypeStr.GetString(), rX1, rX2, rBias, nullptr);
      GNode newMatmulNode = *rMatMul.GetProducer();

      CopyMatMulAttrs(matchedMatmulNode, newMatmulNode, targetOpTypeStr);
      newMatmulNode.UpdateOutputDesc(0, outputDesc);  // 行480: 返回值未校验

      OPS_LOG_I(kPassName, "Created new matmul node with bias, type=%s.", targetOpTypeStr.GetString());

      GraphUniqPtr replaceGraph = builder.BuildAndReset({rMatMul});
      FUSION_PASS_CHECK(InferShape(replaceGraph, subgraphInputs) != SUCCESS, OPS_LOG_E(kPassName, "InferShape failed."),
                        return nullptr);
      return replaceGraph;
  ```

- **假设检验证据**：

  正向证据：
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 规范违反 | +40% | `UpdateOutputDesc` 返回 `graphStatus`，未校验 |
  | 上下文防御缺失 | +30% | 无防御代码 |
  | 数据流风险 | +15% | 若失败，新 MatMul 节点输出 desc 不正确，直接影响替换子图正确性 |
  | 领域关联 | +10% | Host 侧融合 Pass 代码 |

  负向证据：无

  自信值 = 95% ≥ 70% → 判定违规

- **修复建议**：
  ```cpp
  FUSION_PASS_CHECK(newMatmulNode.UpdateOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
                    OPS_LOG_E(kPassName, "Update output desc failed."), return nullptr);
  ```

## 通过条例

- TOPK-1（FAIL，见上方）
- TOPK-2 {使用GetInputDesc获取Dtype}
- TOPK-3 {局部变量指针生命周期避免野指针}
- TOPK-4 {属性从context获取禁止CompileInfo传递}
- TOPK-5 {属性获取类型需与ir原型一致}
- TOPK-6 {nan/inf/特殊值边界处理}
- TOPK-7 {融合规则/InferShape/Tiling外部输入校验}
- TOPK-8 {gm内存偏移必须int64}
- TOPK-10 {可整数计算时不转浮点}
- TOPK-12 {宏定义临时变量命名不冲突}
- TOPK-13 {dlopen管理的so禁用thread_local}
- SEC-1.1 {保证静态类型安全}
- SEC-1.2 {保证内存安全}
- SEC-1.3 {禁止使用未定义行为}
- SEC-2.1 {有符号整数运算不溢出}
- SEC-2.2 {无符号整数运算不回绕}
- SEC-2.3 {除法/余数运算除零保护}
- SEC-3.1 {禁止使用未初始化变量}
- SEC-3.3 {数组索引校验}
- SEC-3.4 {禁止sizeof指针}
- SEC-3.5 {指针使用前判空}
- SEC-4.1 {外部输入合法性校验}
- SEC-4.2 {内存操作长度校验}
- SEC-9.1 {禁止逐位操作非trivially copyable对象}
- SEC-10.3 {敏感信息使用后清零}
- SEC-10.4 {结构体字段末尾添加}
- SEC-10.5 {接口变更考虑兼容性}
