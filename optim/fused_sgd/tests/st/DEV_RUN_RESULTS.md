# FusedSgd ST 开发期执行结果（迭代 1 · B 轨道）

> 环境：开发机（无 NPU），Mock 模式（`-DUSE_MOCK=ON`）。
> 目的：验证 ST 测试工程可编译 + CPU golden 自测通过 + 框架用例流程正确。
> Real 模式 NPU 端到端精度验证在「汇合验证」阶段（A1-Main RegBase kernel 就绪后）执行。

## 1. 执行命令

```bash
cd optim/fused_sgd/tests/st
bash run.sh --mock
```

## 2. 编译结果

- CMake 配置：PASS（`-DUSE_MOCK=ON`，定义 `USE_MOCK_ACLNN`）
- 编译：PASS（生成 `build-mock/test_aclnn_fused_sgd`）

## 3. CPU Golden 自测结果（对照 A2/A3 7 步公式，逐步核对）

| 用例 | 覆盖公式步骤 | 结果 |
|------|-------------|------|
| 测试 1 基础 SGD 无动量 | Step6 θ'=θ-lr·g；grads 回写不变 | PASS |
| 测试 2 梯度缩放回写 | Step1 g̃=g/s + Step7 grads 回写 g̃ | PASS |
| 测试 3 权重衰减 | Step3 ḡ=g+wd·θ | PASS |
| 测试 4 最大化 | Step2 ĝ=-g̃ | PASS |
| 测试 5 动量首步 | Step4 v=ḡ（isFirstStep）+ Step5 g_final=v | PASS |
| 测试 6 动量非首步 Nesterov | Step4 v=μ·v+(1-d)·ḡ + Step5 g_final=ḡ+μ·v | PASS |
| 测试 7 全零输入 | extreme：params 不变、动量为 0 | PASS |
| 测试 8 NaN 传播 | extreme：NaN 逐元素传播 | PASS |
| 测试 9 fp16 cast 稳定 | 低精度 fp32 中间计算 + CAST_RINT 回写 | PASS |
| 测试 10 bf16 cast 稳定 | 低精度 fp32 中间计算 + CAST_RINT 回写 | PASS |

**汇总：CPU Golden 自测 ALL PASS（10/10）**

> golden 逻辑逐行对照权威基线 `op_kernel/fused_sgd_f32.h`（A2/A3 高阶 API 实现）与 UT 参考 `tests/ut/op_kernel/sgd_data/gen_data.py`：
> - grad_scale 以 `g * (1/s)` 应用（与 kernel `Muls(inv)` 一致）；
> - grads 回写仅在缩放生效时写缩放后梯度 g̃；
> - 动量在 Nesterov combine 前写回 GM（Step4→Step5 顺序一致）；
> - 无动量分支动量透传、g_final=ḡ。

## 4. ST 框架用例结果（Mock 模式，golden 自比对 + 空 tensor 分支）

| 用例总计 | 通过 | 失败 |
|---------|------|------|
| 15 | 15 | 0 |

覆盖：fp32/fp16/bf16 dtype 矩阵、无动量/maximize/nesterov/阻尼非首步分支、
rank=0 `[]` 三 dtype、空 tensor `[0]` 三 dtype（returns_empty）、全零输入、TensorList 长度=3。

## 5. 验收结论（B 轨道范围）

- [x] ST 测试工程可编译（Mock 模式）
- [x] CPU golden 自测通过（10/10，逐步对照 A2/A3 7 步公式）
- [x] 框架用例流程正确（15/15）
- [x] 黑盒执行清单产出（`BLACKBOX_CHECKLIST.md`）
- [x] 开发期执行结果产出（本文件）
- [ ] Real 模式 NPU 端到端精度验证 → 汇合验证阶段（依赖 A1-Main RegBase kernel）
