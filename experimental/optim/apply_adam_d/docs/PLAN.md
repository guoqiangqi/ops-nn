# ApplyAdamD 迭代执行计划（ascend910b SoC 扩展）

> 算子特性：简单多输入 Elementwise + 标量参数 + 单一 tiling 策略（元素总数多核切分 + UB 切分）+ 6 个 TilingKey（3 dtype × useNesterov）。
> 鉴于结构简单，采用**压缩的三迭代**安排：迭代一以 1 个主线 TilingKey 打通端到端骨架并并行穿刺其余 dtype/nesterov 分支与边界；迭代二整合全 6 TilingKey；迭代三收口边界/极值/全覆盖。保留清晰的「穿刺 → 整合 → 全覆盖」结构，可被工作流三迭代承接。
>
> 真值源：dtype/shape/invariant/boundary/tolerance 取 `docs/spec.yaml`；设计细节见 `docs/DESIGN.md`。

---

## 迭代一穿刺列表（骨架 + 并行穿刺）

> 主线选主要 dtype fp16（社区阈值中档、最常用），打通 def→infershape→tiling→kernel→出二进制→单核计算全链路；穿刺并行验证迭代二/三需要的其余 dtype、nesterov 分支、构建注册与边界。

| 任务类型 | TilingKey (D_T, USE_NESTEROV) | Dtype | Memory Strategy | 验证目标 |
|---------|-------------------------------|-------|-----------------|---------|
| 主线 | K(C_DT_FLOAT16, 0) | float16 | 多核切分 + UB 切分 + 双缓冲；Cast-up→FP32→Cast-down(RINT) | 全链路打通：def/infershape/tiling/proto + kernel(CopyIn/Compute/CopyOut) + 标量 GM 读 + lr_t 标量计算；出 910b 二进制 |
| 穿刺1 | K(C_DT_FLOAT, 0) | float32 | 同上，reinterpret 无 Cast | FP32 路径（无 Cast）正确；UB 预算 bytePerElem=64 验证 |
| 穿刺2 | K(C_DT_BF16, 0) | bfloat16 | 同主线（Cast-up/down） | **bf16 在 910b 的 Cast 全链路 smoke**（DESIGN §3.6 标 ⚠ 重点）；ToFloat 标量读 |
| 穿刺3 | K(C_DT_FLOAT16, 1) | float16 | 同主线 + nesterov 分支 | `if constexpr(USE_NESTEROV==1)` numerator = m_new*beta1+(1-beta1)*grad 分支正确；TilingKey 选择 use_nesterov attr 链路 |
| 穿刺4（工程） | 构建/注册 | — | CMakeLists(aclnn_exclude) + ascendc_config ascend910b 增补 + auto_sync/PipeBarrier 策略 | 解 DESIGN §5.1 HIGH 风险：OpType 共用 + auto_sync 冲突；确认 910b 出二进制路径 |

**并行要求**：主线 + 穿刺1 + 穿刺2 + 穿刺3 + 穿刺4 必须同一次响应发起（穿刺验证各自独立的实现假设，结果回灌迭代二/三）。

**穿刺验证口径**：每个穿刺以「能编译 + 单核小 shape（如 [2,3]）跑通 + 与 numpy golden（FP32 计算后转回）比对达 spec 阈值」为通过；bf16 穿刺额外确认 Cast 数值无异常。

---

## 迭代二整合目标

整合全 6 个 TilingKey 组合为单套模板化实现：

```
K(C_DT_FLOAT16, 0)  K(C_DT_FLOAT16, 1)
K(C_DT_BF16,    0)  K(C_DT_BF16,    1)
K(C_DT_FLOAT,   0)  K(C_DT_FLOAT,   1)
```

- 统一 `template<typename T, int USE_NESTEROV> class ApplyAdamD`，`if constexpr(IS_FP16)` 分 FP32/Cast 路径，`if constexpr(USE_NESTEROV)` 分 numerator 分支。
- tiling `SelectTilingKey` 覆盖 3 dtype × 2 nesterov 的 `ASCENDC_TPL_SEL_PARAM`。
- 复用迭代一穿刺成功的代码（FP32/bf16 Cast、nesterov 分支、构建注册）。

## 迭代二穿刺列表（验证迭代三的边界/极值收口）

| 任务类型 | 验证目标 | TilingKey/输入 | 说明 |
|---------|---------|----------------|------|
| 穿刺1 | 空 Tensor | 任一 dtype，var=[0] | totalNum=0 → tiling usedCoreNum=1/blockLength=0 → kernel Process 早退，输出空（spec boundary `空 Tensor`） |
| 穿刺2 | rank 退化 | 任一 dtype，var=[]（rank0）/ [1] | EnsureNotScalar 视作 [1]；标量张量逐元素正确（spec boundary `rank=0`/`rank1`） |
| 穿刺3 | 多 loop 大 shape | fp16，var > ubFactor（如 [4096] / 高 rank [2,3,4,5]） | Process 多 loop + 尾块 DataCopyPad 非对齐尾处理正确（spec boundary `高 rank`） |
| 穿刺4 | 极值传播 | fp32，grad 含 NaN / 全 0 / eps=1e-12 | NaN 经 m_new/v_new/var_new 对应位置传播；全 0/极小 eps 结果有限（spec extreme_inputs 4 case） |

## 迭代三全覆盖目标

> 整合迭代二穿刺结果 → 全功能覆盖。

| 覆盖维度 | 内容 | 说明 |
|---------|------|------|
| 全 dtype | float16, bfloat16, float32 | 3 dtype × 2 nesterov = 6 TilingKey 全通过 spec 阈值（fp32 1.22e-4 / fp16 9.77e-4 / bf16 7.81e-3，max_relative） |
| 全分支 | useNesterov ∈ {false, true} | 两分支分母均用更新后 v_new |
| 边界 case | 空 Tensor[0]、rank0[]、rank1[1]、rank2、高 rank[2,3,4,5] | 对齐 spec.boundary_conditions 5 case |
| 极值 case | grad 全 0、epsilon 极小(1e-12)、(1-beta1_power) 近 1、grad 含 NaN 传播 | 对齐 spec.extreme_inputs 4 case |
| 确定性 | 相同输入 bitwise 可复现 | 纯 Elementwise 无 Reduce/原子累加 |
| 性能（软目标） | 端到端 kernel ≤ 0.6× builtin 基线 | REQUIREMENTS §7，非门禁，验收阶段 msprof/ATK 实测上报 |

---

## 穿刺结果判定

| 状态 | 处理 |
|------|------|
| ✅ 成功（编译通过 + 小 shape 跑通 + 达 spec 阈值） | 复用代码进入下一迭代整合 |
| ⚠️ 部分成功（编译过但精度/分支偏差） | 参考逻辑，下一迭代修正后整合 |
| ❌ 失败（编译/运行/数值不通） | 下一迭代重做该路径；若为 bf16 Cast 或 auto_sync 工程类阻塞，优先回溯 DESIGN §5 风险应对 |

---

## 关键依赖与移交

- **移交 1.4 测试设计**：修正 `optim/apply_adam_d/tests/assets/golden.py` 第 69 行 nesterov 分支 `v_hat`→`v_new`（DESIGN §5.3）；测试阈值取 spec.numerical_tolerance（社区标准）。
- **依赖确认（迭代一穿刺4）**：ascendc_config.json ApplyAdamD 的 ascend910b 编译单元 + auto_sync/compile_options（不带 arch35 的 atvoss 选项）。
