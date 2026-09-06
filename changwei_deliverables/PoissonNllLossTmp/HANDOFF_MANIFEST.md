# PoissonNllLoss arch35 转测交付件清单

> 存放于**公共交付件根** `/home/zl/op_handoff/PoissonNllLoss/`(仓外,所有算子归拢于此)
> 代码仓: `/home/zl/ops-nn/loss/poisson_nll_loss/` (ops-nn，仅 ascend950/arch35)
> 2026-07-15 重构：由 DAG 范式改为手写 elementwise + 两阶段确定性归约（详见 DESIGN.md 顶部说明）。

| # | 交付件 | 路径 | 说明 |
|---|--------|------|------|
| 1 | 需求文档 | `REQUIREMENTS.md` | 功能/IO/dtype/shape/attr/约束，对齐 A2 TBE（含非广播说明） |
| 2 | 开发设计文档 | `DESIGN.md` | 手写 KernelPoissonNllLoss + 两阶段确定性归约实现设计 |
| 3 | spec.yaml | `spec.yaml` | L0 数学契约（shape 非广播、确定性） |
| 4 | golden | `04_golden/golden.py`（源 `tests/assets/golden.py`） | `__golden__` dict + numpy 参考，对标 A2 TBE 公式 + torch |
| 5a | 功能泛化结果 | `05_测试结果/功能泛化/` | 1016 case，功能100%判据=REAL_FAIL=0 |
| 5b | 性能结果 | `05_测试结果/性能/` | vs A100-PCIE-40GB，G/N 折算 |
| 5c | 精度结果 | `05_测试结果/精度/` | 二进制一致，容差 fp32/fp16=1e-4/1e-3 |

## 算子概况

- **功能**: Poisson 负对数似然损失，对标 A2 TBE (`canndev/.../poisson_nll_loss.py`) 与 `torch.nn.PoissonNLLLoss`
- **A2 只有 TBE 实现，无 AscendC**；本算子是 arch35(Ascend950) 首个 AscendC 实现
- **支持范围**（对齐 A2）: dtype=float16/float32；**input 与 target 必须同 shape 同 dtype（非广播）**；
  attr: log_input(bool)/full(bool)/eps(float,≠0)/reduction(none/sum/mean)
- **非广播说明**: A2 TBE 入口 `operator.eq(shape_input, shape_target)` 硬校验 shape 相等（不等即 raise），
  compute 层 `tbe.broadcast` 因此为恒等死代码；A5 保持同契约，infershape 显式校验 shape 相等，不等返回 GRAPH_FAILED。
- **实现范式**: 手写 `KernelPoissonNllLoss`（高层 API Exp/Ln/Mul/Sub/Compare/Select）；
  reduction/log_input/full/eps 为 tilingData 运行时字段；编译期 tiling key 仅 dtype × BUFFER_MODE（4 key）。
- **归约**: reduction=sum/mean 走两阶段确定性归约（各核 fp32 部分和写独占 32B workspace 块 → SyncAll → block0 固定序求和），**无 SetAtomicAdd**，bitwise 可复现。

## 进度

**已完成（全部收尾，2026-07-16）**
- ⓪ 需求分析（REQUIREMENTS.md，已对齐非广播）
- ⓪' 方案设计（DESIGN.md，已由 DAG 重构为手写范式）
- ① 写算子: op_graph(proto) / op_host(def+infershape+arch35 tiling) / op_kernel(手写 poisson_nll_loss.h + tiling_key.h + tiling_def.h + poisson_nll_loss.cpp)
- ①' infershape 补 input/target shape-equal 健壮性校验 + tiling 补 eps==0 校验（对齐 A2 raise；A5 独有文件，不影响 A2）
- ② 交付物: examples/arch35(aclnn+geir) / tests/assets/golden.py / UT(op_host infershape 7 + tiling 11 + op_kernel 8 = host 18 + kernel 8)
- ③ 代码检视（含交叉验证，修正了 reduce 路径误标 SetAtomicAdd）
- ④ 出包安装 + 新鲜度三查 + smoke 3/3 PASS
- ⑥ 抽检 3/3 PASS（--binary=release）
- ⑧ full 全泛化 **1016 case，1016/1016 PASS，REAL_FAIL=0**（4 tiling key 覆盖均衡 0:268/256:248/257:248/1:252），功能 xlsx 已出并归档
- ⑨ 性能: 200 case，GPU 竞品(A100 native poisson_nll_loss)已采集，**NPU 侧 200/200 PASS，G/N 折算 xlsx 已出（同带宽归一化 scaled 均值 9.4、200/200 不掉队，判定达标 PASS）**
- ⑩ 精度: 二进制一致 100%（1016 case，dyn/bin 均 100%，REAL_FAIL=0），精度 xlsx 已出并归档
- ⑪ infershape 改动后**已重新出包重装（部署=源码，新鲜度铁律满足）**；部署态负例抽验：eps==0 被 tiling 拒绝 ✅（shape-equal 校验由 host UT 覆盖，TTK kernel 模式不经 GE 图编译故到不了 infershape 层）

**待完成**
- ⑪ 上库/转测前自检（cleancode/OAT）+ 交付件终检（本清单已过内容准确性核查）

## 关键文件结构（代码仓，重构后）

```
loss/poisson_nll_loss/
├── CMakeLists.txt
├── op_graph/{poisson_nll_loss_proto.h, CMakeLists}
├── op_host/
│   ├── poisson_nll_loss_def.cpp              # 2 dtype × FORMAT_ND, 4 attr
│   ├── poisson_nll_loss_infershape.cpp       # shape-equal 校验 + none→input shape / sum·mean→标量
│   └── arch35/{tiling.cpp(注册), tiling.h(CompileInfo 空), tiling_arch35.cpp/.h}
├── op_kernel/
│   ├── CMakeLists.txt                        # add_kernel_sources ascend950
│   ├── poisson_nll_loss.cpp                  # 手写入口 template<D_T_X,BUFFER_MODE>
│   └── arch35/{poisson_nll_loss.h(KernelPoissonNllLoss), tiling_key.h, tiling_def.h}
│   （已删除 dag.h —— 旧 12 DAG）
├── examples/arch35/test_{aclnn,geir}_*.cpp
├── tests/
│   ├── assets/golden.py
│   ├── ut/op_host/{test_*_infershape.cpp, arch35/test_*_tiling.cpp}
│   ├── ut/op_kernel/test_*.cpp
│   ├── whitebox/          # 泛化用例生成器 + 结果 + 功能/性能/精度 xlsx
│   └── perf/              # 200 性能 case + GPU 竞品脚本 + G/N 折算
└── docs/aclnnPoissonNllLoss.md
```

## 备注
- 参考模板: `activation/bnll`(手写 elementwise) / `norm/euclidean_norm`(多核 workspace 归约) / `loss/smooth_l1_loss_v2`(shape-equal 校验 + tiling UT 范本)
- A2 TBE: `/home/zl/canndev/ops/built-in/tbe/impl/poisson_nll_loss.py`
- 旧 DAG 方案文档备份（已移出交付目录，归档于代码仓）: `ops-nn/loss/poisson_nll_loss/docs/handoff_bak_dag_0715/{DESIGN.md.bak_dag_0715, HANDOFF_MANIFEST.md.bak_dag_0715}`
