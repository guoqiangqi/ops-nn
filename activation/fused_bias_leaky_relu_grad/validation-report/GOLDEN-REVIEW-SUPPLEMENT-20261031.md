# FusedBiasLeakyReluGrad Golden 检视补充（2026-10-31）

针对「竞品是谁、为什么不用竞品写、golden 对不对、检视有没有提」四项，实测与资料核对结论如下。Golden 本体未改动（验证不修改被测/交付件），本文件只记录发现。

## 1. 竞品

- 需求来源：MMCV `FusedBiasLeakyReLU` 的**反向**梯度（REQUIREMENTS §1、§21），StyleGAN2/3 训练路径。
- 框架侧对标：MMCV `fused_bias_leakyrelu`、PyTorch `leaky_relu_backward`（REQUIREMENTS §13 勾选「框架 API」）；TensorFlow 侧为 `LeakyReluGrad` + `BiasAddGrad` 分立算子组合（`需求分析/research/opensource/tensorflow/golden.py` 说明）。
- 需求分析阶段已按 CANN / MMCV / PyTorch / TensorFlow 各写一份参考 golden（Longtail 副本 `../golden/research/`）。
- 语义一致性口径：`features > 0` 严格大于，`features == 0` 归负半轴，「与 MMCV / TensorFlow / PyTorch 行为一致」（REQUIREMENTS §219）。
- 调用面：主路径为图模式 + torchair GE raw op，aclnn 作底层接口（REQUIREMENTS §41）；torch_npu 单算子与 torch.compile 未勾选。

## 2. 为什么 golden 不用竞品 API 写

- `spec.yaml` `math_semantics.reference_oracle`：`framework: numpy`、`api: numpy.where`、**`absent: true`**，治理说明「No single torch/numpy API implements this fused operation; correctness is verified via formula evaluation and invariants」。即三合一反向没有单一对应竞品 API，只能按公式＋不变式判定；TEST.md §4.1 同口径。
- **交付件内部口径冲突（资料缺陷）**：`REQUIREMENTS` §105 写「精度标杆: PyTorch CPU float64 计算结果作为 golden 基准」，而实际交付的 `cpu_golden.py` 用 numpy 且**无条件在 FP32 计算并强制回 FP32**。两处说法不一致，需资料侧裁定：若以 torch fp64 为标杆，golden 的最终 `.astype(np.float32)` 与 fp32 中间精度就不该保留。

## 3. golden 写得对不对（本机实测）

正确的部分：

- 公式与运算顺序：`coef = where(features > 0, 1.0, negative_slope)` → `tmp = y_grad * coef` → `x_grad = tmp * scale`，与 `spec.formula`、`TEST.md` §4.1 及内核 VF 链（`fused_bias_leaky_relu_grad_kernel.h` 的 Compare/Select/Mul/Muls）一致；`negative_slope`/`scale` 在 tiling 结构中即 `float`，golden 以 `np.float32` 常量参与运算与之匹配。
- 升精度策略与实现一致：内核 fp16 路径先 `AscendC::Cast` 到 `float` 再算（`kernel.h` 343/351/356 行），golden 同样「先升 FP32 再计算」。fp16 随机样本 4096 元素下，golden 输出与「fp32 计算路径」逐元素偏差 **0**。
- 边界：`features` 为 `+0.0`、`-0.0`、`NaN` 时均取 `negative_slope` 分支（实测 2.0×0.25×1.0 = 0.5），符合严格大于与 spec 口径。
- bf16 解码：`_bf16_to_f32`（`<<16`）在小端 uint16/void 载体上实测正确（`0x3f80/0xc000/0x3f00 → 1.0/-2.0/0.5`）。

问题（三项，均建议按缺陷处理）：

1. **fp64 被降精度**：`cpu_golden.py:84` 无条件 `return x_grad.astype(np.float32)`，fp64 输入实测返回 `float32`、与 fp64 参考偏差 2.4e-08。风险登记为 `G6-PROMOTE-FusedBiasLeakyReluGrad`（证据行 65–68、75、81、84）。当前 OpDef/README 不实现 fp64，但 `spec.yaml` 仍把 float64 列入 `dtype_set`，一旦按 spec 生成 fp64 正向用例，golden 自身不可信。
2. **aclnn 通路没有注册 golden**：`__golden__` 只有 `"kernel"` 键（第 48–52 行），无 `aclnn`/`e2e`。TTK 在 aclnn 模式下会告警 `Golden data generation method for [aclnnFusedBiasLeakyReluGrad] is not registered!`。也就是说：即便算子补出 aclnn API，现有 657 条 aclnn 用例仍**没有比对参考**，aclnn 通路要能用必须同时补 aclnn 注册（或 `__spec__`）。
3. **bf16 分支从未被执行验证**：`_is_bf16` 依赖 `dtype.kind == "V" and itemsize == 2` 的载体形态，若 loader 传的是 `uint16` 等非 void 形态则判假、按整数参与运算；而现有 aclnn/kernel 套件里 **0 条 bf16 用例**（评审 `DTYPE.BFLOAT16` 记 GAP），该分支无任何执行证据。
   附带更正：文件内的 `ThirdPartyImpl` 类**不被 TTK 调用**——全仓检索 TTK 代码无 `ThirdPartyImpl` 引用，TTK 只按 `__golden__` 的 `kernel`/`aclnn`/`e2e` 键取 golden（见第 5 节）。它只是插件自带的自研参考代码：实测对 fp16/fp32 可按原 dtype 计算，对 bf16 载体直接 `TypeError: can't convert np.ndarray of type numpy.void`，不能当成三方通路。

## 5. 三方（竞品）比对本机跑不了，且交付件的三方不是 TTK 三方通路

- TTK 的三方是 **XPU 远端专用**：`--compare cross_check`、`--golden-mode XPU`、`--dump xpu` 都要求 `remote.endpoints`，而 `ttk/config/default.yaml:22` 注明「endpoints 默认不启用 —— 必须显式配置」（写入 yaml 或 `--config`），没有本地执行后端；拿不到三方产物时按 `GOLDEN_FAILURE`/FAIL 或告警跳过处理（`framework_api/worker.py:1197-1204`）。
- 本机条件：`torch 2.10.0+cpu`，`cuda.is_available()=False`、NPU 不可用，且无任何 `ttk.conf.yaml`；`--dump xpu` 在未配远端时只是 warning 跳过。**结论：本环境无法执行三方比对**，属未验证范围，不得写成已通过。
- 交付件的《精度报告（三方）》走的是另一条路：`gpu_golden.py` 消费 NPU dump 输入、在 GPU 上用 PyTorch 计算并写 `.npy`＋manifest，再与 NPU 结果比对（产物路径 `tests/reports/new_precision/gpu_run/...`），属手工两段式流程，只覆盖 100 例 fp16/fp32，无 bf16。
- 要复现真三方需同时具备 NPU 侧与 GPU/torch 远端（配置 `remote.endpoints`）；在此之前，三方结论只能引用交付件历史报告，本机不可复算。

## 4. 检视意见里提了吗

- **上一轮提过（部分）**：`issues/ALL_OPERATOR_ISSUE_PATTERN_FINDINGS.md` 登记 `G6-PROMOTE-FusedBiasLeakyReluGrad`（CONDITIONAL_GOLDEN_RISK，附 cpu_golden 行级证据）与 `DESIGN-FUSED-DTYPE`（spec dtype_set 与 OpDef 冲突）；资料清单 `materials-manifest.md` 二、3 也把两者列为「已登记风险」。
- **本轮 st-review 有漏项**：只在 `dtype:F1/F2` 提了 dtype 资料冲突，未把 fp64 降精度、aclnn 未注册、bf16 无验证写成发现；`ST.SCENARIO.OUTPUT.ORACLE` 对 aclnn 判 **COVERED**（理由只核对了参数顺序与公式），属误判——该接口既无公开 API 也无注册 golden，应为 DEFECT/GAP。补评时应更正该项结论，并把上面三项纳入发现列表。
- 本轮为只读评审，未改动 Golden 与用例原件；上述结论待补评或算子侧修复后复核。
