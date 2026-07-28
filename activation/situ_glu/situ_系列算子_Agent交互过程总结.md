# situ 系列算子 Agent 交互过程总结

> 整理时间：2026-07-28（更新：2026-07-28 性能测试阶段）
> 源文档（按交互顺序）：
> 1. `situ_glu算子开发.md` — 前向算子开发 + 多平台支持
> 2. `situ_glu_torch_extension_adaptation.md` — torch_extension 接口适配
> 3. `situ_glu_grad_derivation.md` — 反向梯度公式推导
> 4. `situ_glu_grad_class_merge_cast_fix_and_pytest_hang_investigation.md` — 类合并 + Cast 修复 + pytest 卡死排查
> 5. `situ_glu-bf16-cast-roundmode-fix.md` — Ascend950 上 bf16 Cast 轮转模式修复
> 6. `situ_glu_grad_copyout_bugfix_and_large_shape_test_coverage.md` — CopyOut 梯度写反修复 + 大 Shape 测试覆盖扩展
> 7. （交互式 session，无独立源文档）— 正反向网络用例性能对比测试脚本生成与报告输出

---
## 0. 体会
1、situ正反向算子属于纯vector算子，且有类似算子可参考，纯古法编程预计2周开发+1周测试；agent辅助开发+测试 3天，能满足模型侧满足联调和POC的使用需求；

2、预计后续代码检视修改和性能优化还需要2-3天

3、agent辅助能做到人不写一行代码，目前用交互的形式比较灵活，能及时发现问题，但是需要全程监督和修改。放任agent运行经常会生成跑偏，需要人对要生成的东西足够熟悉和了解。

## 1. 算子概述

### 1.1 数学定义

**SiTU** = Si(gmoid) + T(anh) + U(nified) 激活函数：

$$situ(x) = \beta \cdot \tanh\left(\frac{x}{\beta}\right) \cdot \sigma(x)$$

- $\beta$ 越大 → tanh 接近线性 → 退化为 `sigmoid(x) * x`（类 SiLU/Swish）
- $\beta$ 越小 → tanh 更早饱和 → 更强非线性

**SituGlu** = SiTU + GLU（Gated Linear Unit）：

$$y = situ(\text{gate}) \cdot \text{up}'$$

其中 `linear_beta > 0` 时对 up 路径施加有界化：$\text{up}' = \text{linear\_beta} \cdot \tanh(\text{up}/\text{linear\_beta})$；否则 up 直接透传。

| 变体 | gate 激活 | 公式 |
|---|---|---|
| SwiGLU | SiLU | $silu(gate) \cdot up$ |
| GeGLU | GELU | $gelu(gate) \cdot up$ |
| ReGLU | ReLU | $relu(gate) \cdot up$ |
| **SituGlu** | SiTU | $\beta \cdot \tanh(\frac{gate}{\beta}) \cdot \sigma(gate) \cdot up'$ |

SituGlu 独特点：`linear_beta > 0` 时对 up 路径施加 `linear_beta * tanh(up/linear_beta)` 有界化，其他变体通常 up 直接透传。

### 1.2 命名讨论结论

命名为 **`situ_glu`**（而非 `situ`）：
- 函数做的是 GLU（切分 gate/up → 激活 gate → 乘 up），不是纯 SiTU 激活
- 命名惯例：SwiGLU = SiLU+GLU、GeGLU = GELU+GLU、ReGLU = ReLU+GLU → SituGlu = SiTU+GLU
- 与 CANN 算子名 `SituGlu`、aclnn 接口 `aclnnSituGlu` 对齐

### 1.3 算子接口

**前向：**
```
aclnnSituGluGetWorkspaceSize(x, dim, beta, linear_beta, activate_left, y, wsSize, executor)
aclnnSituGlu(workspace, wsSize, executor, stream)
```
- 输入 `x`（float32/float16/bfloat16 张量，dim 维须偶数）
- 输出 `y`（与 x 同 dtype，dim 维减半）
- 属性：`dim`(int,-1)、`beta`(float,1.0)、`linear_beta`(float,0.0)、`activate_left`(bool,true)

**反向：**
```
aclnnSituGluBackwardGetWorkspaceSize(grad_y, x, dim, beta, linear_beta, activate_left, grad_x, wsSize, executor)
aclnnSituGluBackward(workspace, wsSize, executor, stream)
```
- `grad_y` shape `[..., h]`，`x` shape `[..., 2h]`，`grad_x` shape 与 x 一致

**Python（torch_extension）：**
```python
torch.ops.cann_ops_nn.situ_glu(x, *, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True) -> Tensor
```

### 1.4 支持平台

| 平台 | SOC | 架构 | 编译 | 运行验证 |
|---|---|---|---|---|
| A2 | ascend910b | 2201 | ✓ | ✓（多轮精度验证通过）|
| A3 | ascend910_93 | 2201 | ✓ | 无 A3 硬件 |
| A5 | ascend950 | 3510 (DAV_3510/RegBase) | ✓ | bf16 Cast 问题已修复后通过 |

三 SOC 共用同一高层 kernel（无 arch35 分支），靠 `AddConfig` + `IsCapable` + binary config 区分。

### 1.5 反向梯度公式

**中间量：**
$$t = \tanh\left(\frac{\text{gate}}{\beta}\right), \quad s = \sigma(\text{gate}), \quad \text{situ\_a} = \beta \cdot t \cdot s$$
$$t_u = \tanh\left(\frac{\text{up}}{\text{linear\_beta}}\right) \quad (\text{仅当 linear\_beta} > 0)$$

**梯度：**
$$\text{grad\_situ\_a} = \text{grad\_y} \cdot \text{up}', \quad \text{grad\_up'} = \text{grad\_y} \cdot \text{situ\_a}$$
$$\text{grad\_gate} = \text{grad\_situ\_a} \cdot s \cdot \left[ (1 - t^2) + \beta \cdot t \cdot (1 - s) \right]$$
$$\text{grad\_up} = \begin{cases} \text{grad\_up'} \cdot (1 - t_u^2) & \text{if linear\_beta} > 0 \\ \text{grad\_up'} & \text{if linear\_beta} \leq 0 \end{cases}$$

按 `activate_left` 将 `grad_gate`、`grad_up` 拼接为 `grad_x`。

---

## 2. Agent 交互过程

### 2.1 阶段一：前向算子开发（situ_glu算子开发.md）

**用户请求**：基于 `/opt/gjw/situ/situ.py` 实现激活算子 situ_glu，放在 ops-nn/activation 目录下。

**Agent 执行**：
1. 读 situ.py 源码 + 探查目录（发现目标目录实际名为 `activation`）
2. 在 `ops-nn/activation/` 下选 `clipped_swiglu`（GLU + 标量参数，最接近）作模板，研读全套文件
3. `npu-smi info` 确认本机为 910B3（ascend910b），首版面向 ascend910b
4. 调研 API：确认 `Tanh(dst, src, count)` 可用（参考 rnn/lstm）
5. 建目录结构，编写 16 个文件：
   - `op_graph/situ_glu_proto.h`、`op_graph/CMakeLists.txt`、`op_graph/fusion_pass/.gitkeep`
   - `op_host/situ_glu_def.cpp`（OpDef：x→y，attr dim/beta/linear_beta/activate_left）
   - `op_host/situ_glu_infershape.cpp`（y[dim] = x[dim]/2）
   - `op_host/situ_glu_tiling.h` / `situ_glu_tiling.cpp`（TilingBaseClass，long-H/short-H 双分支）
   - `op_host/CMakeLists.txt`、`op_host/config/ascend910b/situ_glu_binary.json`
   - `op_kernel/situ_glu.hpp`（kernel 实现，float-only，前后切分）
   - `op_kernel/situ_glu.cpp`（kernel 入口）
   - `CMakeLists.txt`、`tests/assets/golden.py`、`docs/aclnnSituGlu.md`、`README.md`、`examples/test_aclnn_situ_glu.cpp`
6. 首次构建：host/opgraph/opapi 通过，kernel 编译失败
7. **修复**：平台无标量除法 `Divs`，改用 `Muls(dst, src, 1.0f/beta, n)` 乘倒数。重建成功
8. 打包装机、上板验证（5 组用例对比 numpy golden，max abs 全部 < 2e-6 ✓）

**用户请求**：配置支持 A2/A3/A5

**Agent 执行**：
1. 确认平台映射：A2=ascend910b（已支持）、A3=ascend910_93（缺 AddConfig + binary config）、A5=ascend950（全缺）
2. 调研两条路径：arch35/RegBase MicroAPI 路径（复杂风险高） vs plain AddConfig 高层 API 路径（squared_relu 已用此模式）
3. 加载 `ascendc-regbase-best-practice` skill，查 API 白名单确认 `Tanh/Exp/Div/Muls/Adds/Divs` 在 RegBase kernel-side 可用
4. 选方案 2（最简、已验证模式）：3 处改动 + 文档
   - `situ_glu_def.cpp`：新增 `AddConfig("ascend910_93")`、`AddConfig("ascend950")`
   - `situ_glu_tiling.cpp`：`IsCapable` 增加 `ASCEND950`
   - 新增 ascend910_93、ascend950 两个 binary config
5. 各 SOC 单独编译验证全部通过（A2 运行通过，A3/A5 无硬件仅编译验证）
6. **记录构建系统问题**：`build.sh --soc=A,B,C` 多 SoC 一次性打包存在已知缺陷，规避方式为单 SoC 逐个打包

### 2.2 阶段二：torch_extension 接口适配（situ_glu_torch_extension_adaptation.md）

**用户请求**：将已有 situ_glu 算子适配到 torch_extension 接口（cann_ops_nn 包）

**Agent 执行**：
1. 调研 torch_extension 机制：`OpBuilder` JIT 编译 C++ 源码注册 schema + Meta + PrivateUse1；`ACLNN_CMD` 宏自动 `at::Tensor → aclTensor*` 转换
2. 参考已有实现 `swiglu_group`、`swiglu_group_quant` 的结构
3. 创建 7 个文件：
   - `csrc/activation/situ_glu.cpp`：CheckNpuTensor、GetSituGluOutputShape、situ_glu 函数、PYBIND11_MODULE
   - `ops/activation/situ_glu/situ_glu.py`：schema 定义、SituGluOpBuilder、register_meta、PrivateUse1 impl
   - `ops/activation/situ_glu/graph_convert_situ_glu.py`：GE 转换注册
   - `__init__.py`、`situ_glu.md`、`tests/test_situ_glu.py`（14 个用例）、`tests/conftest.py`
4. 修改 2 个文件：`ops/activation/__init__.py`（新增导出）、`tests/utils/__init__.py`（修复 broken import）
5. **命名讨论**：用户提问应叫 `situ` 还是 `situglu`，结论 `situ_glu`（GLU 语义 + 命名惯例 + CANN 对齐）
6. 测试修复 3 个问题：
   - utils 包导入失败（删除不存在的 `from .metrics import calculate_metrics`）
   - 测试文件缺 import（添加 `import torch_npu` / `import cann_ops_nn`）
   - dim=0 多维 shape tiling 失败（测试中移除该用例；记录为 SituGlu tiling 已知限制）
7. 最终结果：14 passed

### 2.3 阶段三：反向梯度公式推导（situ_glu_grad_derivation.md）

**用户请求**：推导 situ_glu 反向梯度公式（用于实现 situ_glu_grad 算子）

**Agent 执行**：纯数学推导，无代码变更
1. 回顾前向计算：切分、situ_a 公式、up' 公式（linear_beta 分支）
2. 重算前向中间量 t、s、situ_a、up'
3. 应用乘积法则：`grad_situ_a = grad_y * up'`，`grad_up' = grad_y * situ_a`
4. 推导 situ_a 对 gate 的梯度（链式法则 + tanh/sigmoid 导数）：
   $$\text{grad\_gate} = \text{grad\_situ\_a} \cdot s \cdot \left[ (1 - t^2) + \beta \cdot t \cdot (1 - s) \right]$$
5. 推导 up' 对 up 的梯度（linear_beta > 0 / ≤ 0 两种情形）
6. 组装 grad_x（按 activate_left 拼接）
7. 给出完整公式汇总 + 算子接口设计（参考 glu_grad）+ 等价 Python 代码

### 2.4 阶段四：类合并 + Cast 修复 + pytest 卡死排查（situ_glu_grad_class_merge_cast_fix_and_pytest_hang_investigation.md）

**用户请求**：situ_glu 和 situ_glu_grad 两个算子存在两个问题：Cast 逻辑错误（平台判断应改为类型判断）、类重复（Base 和 BaseMixed 应合并）

**Agent 执行**：
1. **修复 Cast 逻辑**：将 `#if __CCE_AICORE__ == 220` 平台条件编译改为 `if constexpr (SituIsBf16<T>::value)` 类型判断
   - 新增 `SituIsBf16<T>` type trait（两个 hpp 各自定义，避免跨文件依赖）
   - bf16 用 `CAST_RINT`，其他用 `CAST_NONE`
2. **类合并**：合并 `SituGluBase` + `SituGluBaseMixed<T>` → 单一模板类 `SituGluBase<T>`（grad 同理）
   - `static constexpr bool kIsFp32 = std::is_same<T, float>::value` 区分路径
   - Init 用 `if constexpr (!kIsFp32)` 条件分配 float 缓冲区
   - Compute 用 `if constexpr (kIsFp32)` 分支：fp32 原生路径 vs cast 路径
   - 公共计算逻辑提取到 `SituCore` / `GradCore` 私有方法
3. **首次编译错误修复**：`xLocal[gateOff]` 返回临时值无法绑定到非 const 左值引用 → 将 `SituCore`/`GradCore` 参数从 `LocalTensor<float>&` 改为 `LocalTensor<float>`（按值，轻量 handle）
4. **GradCore buffer 复用设计**：gateF 同时作 gate 输入和 gradGateOut 输出（安全因为读写在时间上不重叠）
5. **构建验证**：编译通过 + 安装
6. **精度验证**：编写 C++ 全量测试 `test_situ_glu_all_dtypes.cpp`，24 用例（3 dtype × 4 参数 × 前向/后向）全部 PASSED
   - fp32 max_diff: 3.58e-07 ~ 8.94e-08
   - fp16 max_diff: 4.88e-04 ~ 1.95e-03
   - bf16 max_diff: 1.95e-03 ~ 1.56e-02
7. **用户质疑 "fp32 完全没误差"**：排查发现是 `printf` 格式 `%.6f` 把 ~3.58e-07 显示为 `0.000000`，改为 `%.9e` 科学计数法输出，误差来源为 NPU 硬件指令 vs CPU 实现差异
8. **pytest 卡死排查**：
   - 现象：`pytest tests/test_situ_glu_grad.py -v` 运行到 60% 卡死
   - 定位卡死用例：`test_situ_glu_grad_large_beta[0.5-dtype0-shape3]`
   - 单用例验证通过 → 排除 kernel bug
   - `npu-smi info` 显示 NPU 0 已用 46794MB/65536MB（71%），NPU 1 同样高占用
   - `ps aux` 发现其他用户的 `atk task` 进程占用 NPU 0（46.8GB 显存）
   - 根因：其他进程占用 NPU 0 显存 → pytest 累积显存 → `aclrtMalloc` 阻塞 → 卡死（`--timeout` 信号无法中断驱动调用）
   - 解决：`ASCEND_RT_VISIBLE_DEVICES=2` 指定空闲卡，488 passed
9. 补充 pytest 从中间用例开始执行的方法表

### 2.5 阶段五：Ascend950 bf16 Cast 轮转模式修复（situ_glu-bf16-cast-roundmode-fix.md）

**背景**：此前在 A2 上 bf16 用例全通过，迁移到 Ascend950PR 后 23 个 bf16 用例全部失败（fp16/fp32 通过）

**Agent 执行**：
1. **现象确认**：23 个失败用例全部为 bfloat16（dtype1）；NPU 输出 bf16 结果为垃圾值（1e-8、1e-18 量级），max error 高达 520~628 → 数据损坏非精度误差
2. **定位**：读 kernel 代码发现 float32→T 的 Cast 使用平台条件编译：
   ```cpp
   #if __CCE_AICORE__ == 220
       Cast(yLocal, yF, RoundMode::CAST_RINT, pairNum_);   // A2: 正确
   #else
       Cast(yLocal, yF, RoundMode::CAST_NONE, pairNum_);    // Ascend950: 产生垃圾值
   #endif
   ```
   当前平台 Ascend950PR `__CCE_AICORE__ != 220`，走 `CAST_NONE` 分支
3. **对比同仓库其他算子**：
   - clipped_swiglu：`CAST_RINT`（按 dtype 判断）→ 正确
   - swi_glu (arch35)：`CAST_RINT` → 正确
   - swi_glu/swi_glu_grad (通用)：同样有 `#if == 220` 模式 → 同样有隐患
4. **根因结论**：Ascend950 上 `Cast(float32→bfloat16, CAST_NONE)` 不被正确支持，产生垃圾位模式。`CAST_NONE` 对 fp16 可用但对 bf16 不可用。bf16 应始终用 `CAST_RINT`（四舍五入到最近偶数，与 IEEE 754 默认舍入一致）
5. **修复**：将判断条件从平台判断改为 dtype 判断
   ```cpp
   #if (ORIG_DTYPE_X == DT_BF16)
       Cast(yLocal, yF, RoundMode::CAST_RINT, pairNum_);
   #else
       Cast(yLocal, yF, RoundMode::CAST_NONE, pairNum_);
   #endif
   ```
6. **重新编译安装**：仅 situ_glu，bf16 .o 文件变化（8592→8920 bytes），fp16/fp32 .o 未变
7. **测试结果**：90 passed（修复前 67 passed / 23 failed），耗时 17.38s（修复前 36.24s）
8. **遗留**：swi_glu 和 swi_glu_grad 算子存在相同 `#if == 220` 模式，在 Ascend950 上 bf16 可能也有同样问题

> 注：阶段四与阶段五针对同一 Cast 问题，但阶段四是在 A2 环境合并类时同步修复（用 `SituIsBf16<T>` trait），阶段五是在 Ascend950 环境发现 bf16 垃圾值后用 `ORIG_DTYPE_X == DT_BF16` 宏修复。两者修复点一致（平台判断→类型判断），实现方式不同（trait vs 宏），最终均使 bf16 在所有平台用 `CAST_RINT`。

### 2.6 阶段六：CopyOut 梯度写反修复 + 大 Shape 测试覆盖扩展（situ_glu_grad_copyout_bugfix_and_large_shape_test_coverage.md）

**用户请求**：检查 situ_glu_grad 反向算子实现是否完整，参考 `/opt/gjw/situ` 资料构建测试脚本进行精度验证。

**Agent 执行**：
1. **实现完整性检查**：确认算子工程结构完整（op_graph / op_host / op_kernel / torch_extension / tests / docs 齐全）
2. **发现并修复 Bug 1：kernel CopyOut `activate_left=False` 时梯度写反（核心错误）**
   - 位置：`op_kernel/situ_glu_grad.hpp` — `SituGluGradBase::CopyOut` 和 `SituGluGradBaseMixed<T>::CopyOut`
   - 原因：`activate_left=False` 时 gate 在 x 的后半、up 在前半，但 CopyOut 将 `grad_gate` 写入 GM 前半、`grad_up` 写入后半，正好相反，导致 max error 高达 2.35
   - 修复：新增 `gateGmOff`/`upGmOff` 根据 `activate_left` 区分 GM 偏移：
     ```cpp
     int64_t gateGmOff = (activateLeft_ == 1) ? 0 : dimH_;
     int64_t upGmOff   = (activateLeft_ == 1) ? dimH_ : 0;
     DataCopyPad(gradXGm_[xOffset + gateGmOff], gradXLocal[gateOff], params);
     DataCopyPad(gradXGm_[xOffset + upGmOff],  gradXLocal[upOff],  params);
     ```
   - 同时修复 fp32 kernel (`SituGluGradBase`) 和 fp16/bf16 kernel (`SituGluGradBaseMixed<T>`) 中的同一 bug
3. **发现并修复 Bug 2：测试 `_make_grad_y_low` 生成 grad_y 为 float32（dtype 不匹配）**
   - 位置：`torch_extension/tests/test_situ_glu_grad.py`
   - 原因：`_make_grad_y_low` 的 `dtype` 参数默认 `torch.float32` 且从未被传入，导致 fp16/bf16 测试中 grad_y 为 float32 而 x 为低精度类型，触发 `EZ1001` dtype 不支持错误
   - 修复：改为使用 `x.dtype`：`torch.randn(*y_shape, dtype=torch.float32).to(x.dtype).npu()`
4. **编译安装验证**：`bash build.sh --ops=situ_glu_grad --soc=ascend910b --pkg -j8`，安装后 `113 passed in 42.25s`
5. **大 Shape 测试覆盖扩展**：选定 16 个目标 shape（含 `(1, 4624, 33792)`、`(15908, 3072)` ~ `(27076, 3072)` 等大模型真实场景 shape），替换原有大 shape 测试为 3 个全覆盖测试函数：
   | 测试函数 | 用例数 | 覆盖维度 |
   |---|---|---|
   | `test_situ_glu_grad_large_activate_left` | 96 | 16 shape × 3 dtype × 2 activate_left |
   | `test_situ_glu_grad_large_beta` | 144 | 16 shape × 3 dtype × 3 beta |
   | `test_situ_glu_grad_large_linear_beta` | 144 | 16 shape × 3 dtype × 3 linear_beta |
   - 反向大 shape 小计 384 用例，总用例数 **488**（原 113）
   - 正向 `test_situ_glu.py` 同样扩展，总用例数 **452**（原 78）
   - 新增辅助函数 `LARGE_SHAPES`、`ALL_DTYPES`、`_make_x`、`_make_grad_y_for`
6. **(1, 4624, 33792) shape "卡住"排查**：该 shape 有 156M 元素（fp32 624MB），首次测试疑似 hang
   - 逐步增大 batch 验证：B=1 ✓ → B=4624 ✓（全部通过）
   - 单独计时：create=8.23s（首次 JIT 编译）、kernel=0.53s、CPU ref=1.33s、total=10.77s，max error=0.000001
   - 根因：首次 JIT 编译耗时 ~8s + NPU 资源竞争（其他进程占用 NPU 0），非 kernel bug
7. **Git 提交**：首次 commit 误包含 300MB crash dump 文件 `exception_info.90.1.20260725094328000`，被 GitCode hook 拒绝
   - 修复：`git reset --soft HEAD~1` → `git reset HEAD torch_extension/extra-info/` → `.gitignore` 添加 `torch_extension/extra-info/` → 重新 commit
    - 最终 commit `cc811bda8`，23 文件，2242 insertions

### 2.7 阶段七：正反向网络用例性能对比测试脚本生成与报告输出（交互式 session）

**用户请求**：针对 `torch_extension/tests` 下的 situ_glu 正向和反向网络用例（`test_situ_glu_network.py` / `test_situ_glu_grad_network.py`），生成测试脚本对比自定义算子与 NPU 标杆的性能，输出性能报告。

**Agent 执行**：

1. **探查测试目录与算子实现**
   - 读 `test_situ_glu_network.py`（正向网络用例，16 shape × 3 dtype，固定网络参数 dim=-1/beta=4/linear_beta=25/activate_left=True）和 `test_situ_glu_grad_network.py`（反向网络用例，同 shape/参数）
   - 读 `conftest.py`、`run.sh`、`utils/common.py`、`cann_ops_nn/ops/activation/situ_glu/situ_glu.py`
   - 确认 CPU 参考实现 `situ_glu_cpu` / `situ_glu_backward_cpu` 使用 `torch.tanh`+`torch.sigmoid`+`torch.cat`+`split`+逐元素乘，可在 NPU 张量上执行

2. **加载技能 torch-ops-profiler**：该技能规定 warmup=5/active=5 固定 schedule、双路径对比报告、JSONL 用例格式、`op_statistic.csv` 的 `Total Time(us)` 求和 ÷ active 步数作为指标

3. **环境与算子可用性验证**：
   - `npu-smi info`：910B3 ×8 卡，NPU 0 已用 48GB/65GB
   - 验证 `torch.ops.cann_ops_nn.situ_glu` 正向 OK、`situ_glu_backward` 反向 OK
   - 验证标杆路径（`situ_glu_cpu` / `situ_glu_backward_cpu` 以 NPU 张量运行）OK，输出在 npu:0

4. **创建性能用例 JSONL**（`tests/perf/situ_glu_perf_cases.jsonl`）：
   - 从 16 个网络 shape 中选 6 个代表性 shape（覆盖 3D 大/中、2D 小/中/大/最大）
   - 6 shape × 3 dtype = 18 条用例，共享 forward/backward（backward 从 x 推导 grad_y shape）

5. **编写公共模块** `situ_glu_profiler_common.py`：
   - `load_cases` / `build_inputs`：解析 JSONL，构建 x + grad_y + 参数
   - `forward` / `backward`：双路径分发（custom = `torch.ops.cann_ops_nn.*`，baseline = `situ_glu_cpu` / `situ_glu_backward_cpu` 以 NPU 张量运行）
   - `run_one_profiler_block`：单次 `torch_npu.profiler.profile` 采集，`_ExperimentalConfig(ProfilerLevel.Level1)`，schedule wait=0/warmup=5/active=5/repeat=1
   - `sum_total_time_us`：兼容 BOM 与列名变体的 CSV 解析
   - `render_report_md`：统一对比表 + 全量汇总 + 按 dtype 汇总 + 自动简短分析

6. **编写主脚本** `benchmark_situ_glu_profiler.py`：支持 `--direction forward/backward/both`、`--only-case N`、`--report-md` 等

7. **冒烟测试**：`--only-case 7 --direction forward`，custom=707.7us vs baseline=2828.7us（加速比 ~4.0），验证脚本正确

8. **全量运行与偶发崩溃恢复**：
   - 全量 18 用例 × 2 方向运行，在 case 15（最大 2D shape bfloat16）处偶发崩溃（疑似长时运行内存压力），报告未写出
   - 编写 `aggregate_situ_glu_report.py` 恢复脚本：扫描已落盘 `profiler_trace` 下的 `op_statistic.csv`，重新聚合生成报告
   - 单独补跑 case 15、16、17（`--only-case`），全部成功
   - 最终 72 个 CSV（18 用例 × 2 方向 × 2 路径）完整无缺

9. **f-string 语法修复**：`_build_analysis` 中 `max_r[\"ratio\"]` 在 f-string 表达式部分含反斜杠（Python < 3.12 限制），改为先提取到变量再格式化

10. **最终报告** `situ_glu_torch_npu_profiler_report.md`：

    | 指标 | 值 |
    |---|---|
    | 用例数 | 36（正向 18 + 反向 18）|
    | 整体平均加速比 | 6.046 |
    | 自定义算子更优 | 36 / 36 |
    | 标杆更优 | 0 / 36 |

    | 方向 | 平均加速比 | 自定义更优 |
    |---|---|---|
    | 正向 situ_glu | 4.304 | 18 / 18 |
    | 反向 situ_glu_backward | 7.788 | 18 / 18 |

    | DType | 平均加速比 |
    |---|---|
    | float16 | 7.012 |
    | bfloat16 | 6.817 |
    | float32 | 4.308 |

    关键结论：自定义融合算子在全部 36 组用例中均优于小算子拼接标杆；反向加速比（7.788）高于正向（4.304），因反向标杆需串行更多基础算子；低精度（fp16/bf16）加速比高于 fp32，因融合减少的 HBM 访问量折算收益更大；大 shape 加速比更高，小 shape 因 launch 开销占比高而优势被稀释。

**产物清单**（均在 `torch_extension/tests/perf/`）：
| 文件 | 用途 |
|---|---|
| `situ_glu_perf_cases.jsonl` | 18 条性能用例 |
| `situ_glu_profiler_common.py` | 公共模块（用例解析/profiler/报告渲染）|
| `benchmark_situ_glu_profiler.py` | 主测试脚本 |
| `aggregate_situ_glu_report.py` | 从 CSV 聚合报告（崩溃恢复）|
| `situ_glu_torch_npu_profiler_report.md` | 性能报告 |

---

## 3. 经验总结

### 3.1 算子开发流程经验

1. **模板选择优先**：先在仓库内找最接近的已有算子作模板（situ_glu 选 clipped_swiglu），研读全套文件再动手，能快速对齐仓库约定
2. **平台能力确认**：开发前用 `npu-smi info` 确认设备，用 `ascendc-regbase-best-practice` skill 查 API 白名单确认目标平台 API 可用性
3. **多平台支持选型**：优先选 plain `AddConfig` 高层 API 路径（如 squared_relu 模式），避免低层 RegBase MicroAPI 路径的高复杂度和风险；三 SOC 共用同一高层 kernel 靠 config 区分
4. **构建系统缺陷规避**：`build.sh --soc=A,B,C` 多 SoC 一次性打包有已知缺陷（`ascendc_impl_gen` 不重新生成 dynamic/*.py），按单 SoC 逐个打包规避
5. **标量除法缺失处理**：平台无 `Divs` 标量除法时，改用 `Muls(dst, src, 1.0f/beta, n)` 乘倒数实现

### 3.2 反向算子开发经验

1. **先推导后实现**：反向算子先做完整数学推导（乘积法则 + 链式法则 + 分支情形），形成文档后再编码，避免公式错误
2. **中间量复用**：反向需重算前向中间量 t、s、situ_a、up'，可合理复用 buffer（gateF 同时作输入和输出，安全因为读写在时间上不重叠）
3. **精度验证多 dtype**：C++ 全量测试覆盖 3 dtype × 多参数 × 前向/后向，用纯 C golden reference 做 CPU 对比
4. **CopyOut 偏移必须区分 UB 与 GM**：反向算子 CopyOut 时，`activate_left=False` 会导致 gate/up 在 UB 中的相对位置（前/后半）与在 GM 中的绝对位置不一致。必须用独立的 `gateGmOff`/`upGmOff` 按 `activate_left` 计算 GM 偏移，不能直接套用 UB 偏移。该 bug 表现为 max error 高达 ~2.35（梯度整体写反），且只在 `activate_left=False` 分支触发，`activate_left=True` 用例无法发现
5. **dtype 不匹配触发 EZ1001**：测试辅助函数生成 grad_y 时若硬编码 `torch.float32` 而非 `x.dtype`，在 fp16/bf16 测试中会触发 `EZ1001` dtype 不支持错误。低精度测试的辅助 tensor 必须用 `x.dtype` 或显式 `.to(x.dtype)` 转换

### 3.3 Cast 轮转模式经验（核心教训）

1. **bf16 必须用 `CAST_RINT`**：`Cast(float32→bfloat16, CAST_NONE)` 在非 A2 平台（如 Ascend950）产生垃圾位模式。bf16 应始终用 `CAST_RINT`（IEEE 754 默认舍入），fp16 可用 `CAST_NONE`
2. **按类型判断而非平台判断**：Cast 轮转模式应基于 **dtype**（`SituIsBf16<T>` trait 或 `ORIG_DTYPE_X == DT_BF16` 宏）判断，**不应**基于平台（`__CCE_AICORE__ == 220`）判断。平台判断会导致代码在 A2 上通过但迁移到其他平台时 bf16 静默损坏
3. **同仓库横向对比**：定位 Cast 问题时对比同仓库其他算子（clipped_swiglu 按 dtype 判断正确，swi_glu 通用版按平台判断有隐患），快速确认正确做法
4. **垃圾值 ≠ 精度误差**：max error 高达数百是数据损坏（Cast 轮转模式错误），非精度误差；定位时应区分二者
5. **跨平台迁移必跑 bf16 用例**：在 A2 全通过的算子迁移到 Ascend950 后必须重跑全量 bf16 用例，因为 `CAST_NONE` 对 bf16 的支持是平台相关的

### 3.4 类合并与模板化经验

1. **fp32 与 mixed 路径合并**：用 `static constexpr bool kIsFp32` + `if constexpr` 合并 fp32 原生路径和 cast 路径，消除代码重复（参考 `hard_sigmoid_grad` 的 `kCastNeeded` 常量）
2. **LocalTensor 按值传递**：`SituCore`/`GradCore` 等公共计算函数的 `LocalTensor<float>` 参数应按值传递（非引用），因为 `xLocal[offset]` 返回临时值无法绑定到非 const 左值引用。LocalTensor 是指针大小的轻量 handle，按值传递无性能损失
3. **trait 放各自 hpp**：`SituIsBf16<T>` 等 type trait 在不同 namespace 的 hpp 中各自定义，避免跨文件依赖
4. **fp32 路径不分配额外 buffer**：`if constexpr (!kIsFp32)` 条件分配 float 缓冲区，fp32 路径 UB 占用与原 Base 一致，tiling 代码无需变更
5. **tiling 与 kernel 路径匹配**：宿主 tiling 已区分 fp32/mixed 路径计算 ubMaxPair，kernel 用 `if constexpr` 选择路径，两者必须匹配

### 3.5 测试与调试经验

1. **printf 格式陷阱**：`%.6f` 会把 ~3.58e-07 的微小误差显示为 `0.000000`，造成"完全没误差"的假象。精度验证应用 `%.9e` 科学计数法输出
2. **NPU 误差来源**：fp32 的 1~2 ULP 误差来自 NPU 硬件 `Tanh`/`Exp`/`Div` 指令 vs CPU `tanhf`/`expf`/除法的实现差异，以及 NPU 直接 `Div(a, b)` vs CPU 先 `1/b` 再乘的计算顺序差异
3. **pytest 卡死排查思路**：
   - 单用例验证通过 → 排除代码 bug
   - `npu-smi info` 检查设备显存占用
   - `ps aux` 检查其他进程占用 NPU
   - 根因多为其他进程占用显存 → `aclrtMalloc` 阻塞 → `--timeout` 信号无法中断驱动调用
   - 解决：`ASCEND_RT_VISIBLE_DEVICES=<空闲卡>` 指定空闲卡
4. **pytest 用例选择技巧**：`-k` 关键词过滤、`::test_func[param]` 指定用例、`--co` 列出用例 ID、`--lf` 只跑上次失败、`--timeout=30 -x` 遇失败即停
5. **torch_extension JIT 缓存**：JIT 缓存（`~/.cache/torch_extensions/`）仅缓存 C++ host 代码，kernel binary 从 OPP 路径加载，修改 kernel 后无需清缓存但需重新装机
6. **大 shape "卡住"排查**：超大 shape（如 156M 元素 / 624MB）首次运行疑似 hang，实为首次 JIT 编译耗时（~8s）+ NPU 资源竞争。逐步增大 batch 验证 + 单独计时（create/kernel/CPU ref 分段）可定位为非 kernel bug

### 3.6 torch_extension 适配经验

1. **参考已有实现**：torch_extension 适配优先参考结构相同的已有算子（swiglu_group），对齐 schema/Meta/PrivateUse1/GE 转换的写法
2. **ACLNN_CMD 宏**：自动处理 `at::Tensor → aclTensor*` 转换、workspace 管理、流调度，减少样板代码
3. **broken import 排查**：`tests/utils/__init__.py` 中 `from .metrics import calculate_metrics` 引用不存在的模块，会静默破坏整个 utils 包导入
4. **tiling 已知限制记录**：dim 非 last 维时 `dim2H_` 包含后续维度导致 `CheckY` 不匹配，测试中规避并记录为已知限制

### 3.7 测试覆盖扩展与 Git 提交经验

1. **大 shape 测试用真实场景 shape**：选用大模型实际推理 shape（如 `(1, 4624, 33792)`、`(15908~27076, 3072)`）覆盖 batch × hidden 维度的极端组合，比随机大 shape 更能暴露 tiling 边界问题
2. **参数全覆盖矩阵设计**：大 shape 测试按"16 shape × 3 dtype × N 参数"组合展开（activate_left 2 值 / beta 3 值 / linear_beta 3 值），单函数覆盖一个参数维度，总用例数从 113 扩展到 488，正向 78 扩展到 452
3. **低精度 tensor 构造统一范式**：`_make_x` 用 `torch.randn(..., dtype=torch.float32).to(dtype).npu()`，保证 fp16/bf16 的随机数分布与 fp32 一致（先 fp32 生成再转换），避免直接用低精度 randn 造成的数值范围差异
4. **Git 提交避免大文件**：crash dump 文件（如 `exception_info.*`）可达数百 MB，会被 GitCode hook 拒绝。提交前检查 `git status`，将 `extra-info/` 等运行时产物加入 `.gitignore`；误提交后用 `git reset --soft HEAD~1` + `git reset HEAD <path>` 撤销暂存

### 3.8 性能对比测试经验（torch_npu.profiler）

1. **固定 schedule 不可变**：`torch_npu.profiler` 采集必须 `warmup=5`、`active=5`（技能 torch-ops-profiler 强制约定），`wait=0`、`repeat=1`。指标口径为 `op_statistic.csv` 各算子 `Total Time(us)` 求和 ÷ active 步数（5），即 per-step 平均耗时
2. **双路径对比始终呈现**：即使无标杆等价 API（如 situ_glu 无 `torch.nn.functional.*` 直接对应），也必须实现"小算子拼接"标杆路径（`situ_glu_cpu` / `situ_glu_backward_cpu` 以 NPU 张量运行 `torch.tanh`+`torch.sigmoid`+`torch.cat`+`split`），禁止退化为单路径报告。标杆必须以张量操作为主、在 NPU 上执行，否则 profiler 采集的是 CPU 逻辑而非 NPU 算子
3. **用例从网络测试 shape 选取**：性能用例优先复用已有网络测试中的 shape（`test_situ_glu_network.py` 的 16 个网络 shape），选 6 个代表性 shape（覆盖 3D 大/中、2D 小/中/大/最大）× 3 dtype = 18 条，避免全量 48 条带来的过长运行时间
4. **grad_y 从 x 推导**：backward 用例的 `grad_y` shape 由 `x` 在 `dim` 上减半得到，在 `build_inputs` 中自动计算，无需在 JSONL 中重复定义
5. **偶发崩溃恢复机制**：长时全量运行（18 用例 × 2 方向 × 2 路径 = 72 个 profiler block）可能因内存压力偶发崩溃（非 kernel bug）。应对策略：每个 block 独立落盘 `op_statistic.csv`，编写 `aggregate_situ_glu_report.py` 恢复脚本从已落盘 CSV 重新聚合生成报告，再用 `--only-case N` 补跑缺失用例
6. **`conda run` 包装导致进程被 kill**：`conda run -n env python ...` 在长时运行时可能被 wrapper 误杀（表现为 Killed + ERROR conda.cli），改用 `/root/miniconda3/envs/<env>/bin/python3` 直接调用更稳定
7. **f-string 反斜杠限制**：Python < 3.12 中 f-string 表达式部分不能包含反斜杠（如 `f'{r["ratio"]:.3f}'` 中带转义引号的写法），需先提取到普通变量再格式化
8. **profiler CSV 解析兼容**：`op_statistic.csv` 可能含 BOM 头、列名变体（`Total Time(us)` vs `TotalTime(us)`），解析时需 `utf-8-sig` 编码 + `lstrip("\ufeff")` + 多候选列名匹配
9. **性能结论可从数据自动生成**：报告的"简短分析"部分可根据聚合数据自动推导（整体胜率、正反向对比、dtype 排序、极值用例），避免手写分析遗漏数据
10. **反向加速比高于正向**：融合算子反向加速比（7.788）显著高于正向（4.304），因反向标杆需串行执行更多基础算子（tanh/sigmoid 两次、多次逐元素乘与 cat），融合算子消除的 kernel launch 与中间访存开销更大，这是融合算子反向收益的典型特征
