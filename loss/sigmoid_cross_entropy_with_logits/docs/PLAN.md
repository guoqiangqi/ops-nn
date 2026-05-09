# Sigmoid Cross Entropy With Logits 开发计划

## 需求概述

按照用户明确要求重新开发 sigmoid_cross_entropy_with_logits 算子：
- 使用 regbase VF API（Ascend950）
- Elewise 算子，输入 reshape 为 1 维
- UB 切分为 3 块，开启 Double Buffer
- 文件结构严格按照 swiglu_mx_quant_with_dual_axis 格式

---

## 开发进度

### Phase 1: 工程创建

| 任务 | 状态 | 说明 |
|------|------|------|
| 创建文件结构 | ✅ 完成 | 已在 ops-nn/loss 目录下创建，符合 swiglu 格式 |
| Tiling 结构体 | ✅ 完成 | op_kernel/arch35/sigmoid_cross_entropy_with_logits_tilingdata.h |
| Host Tiling 计算 | ✅ 完成 | op_host/arch35/sigmoid_cross_entropy_with_logits_tiling_arch35.cpp/h |
| Kernel VF 计算 | ✅ 完成 | op_kernel/arch35/sigmoid_cross_entropy_with_logits_regbase.h |
| apt.cpp 入口 | ✅ 完成 | op_kernel/sigmoid_cross_entropy_with_logits_apt.cpp |
| def.cpp 定义 | ✅ 完成 | op_host/sigmoid_cross_entropy_with_logits_def.cpp |
| 测试脚本 | ✅ 完成 | gen_golden.py, verify.py, run.sh |

### Phase 2: 编译测试

| 测试级别 | 状态 | 结果 |
|---------|------|------|
| 编译验证 | ⏳ 待开始 | - |
| Level 0（8-16元素） | ⏳ 待开始 | - |
| Level 1（1K元素） | ⏳ 待开始 | - |
| Level 2（极值/零值） | ⏳ 待开始 | - |
| 非对齐场景 | ⏳ 待开始 | - |

### Phase 3: 性能采集

| 任务 | 状态 | 说明 |
|------|------|------|
| msprof op 采集 | ⏳ 待开始 | NPU 可用时执行 |
| 性能分析 | ⏳ 待开始 | 解析 CSV 数据 |
| 达标判定 | ⏳ 待开始 | 记录到 PLAN.md |

---

## 阶段检查项

### Step A: 空 Kernel 编译

**验收标准**：
- [x] CMakeLists.txt 创建完成（符合 swiglu 格式）
- [x] apt.cpp 入口文件创建完成（包含 REGISTER_TILING_DEFAULT）
- [ ] 空 Kernel 编译通过（需在 ops-nn 项目中编译）

### Step B: Tiling 结构体添加

**验收标准**：
- [x] tilingdata.h 创建完成（包含 7 个字段）
- [x] tiling_arch35.cpp/h 创建完成（多核切分、UB切分计算）
- [ ] 编译通过

### Step C: VF 计算逻辑添加

**验收标准**：
- [x] regbase.h 创建完成（完整的 VF 计算链路）
- [x] VF 计算链路实现完整（包含所有必需 API）
- [x] Double Buffer 开启（bufferNum=2）
- [x] 3 个 UB Buffer（input0Ub, input1Ub, output0Ub）
- [ ] 编译通过

### Step D: 功能测试

**验收标准**：
- [ ] gen_golden.py 创建完成
- [ ] run.sh 创建完成
- [ ] Level 0-2 测试通过
- [ ] 精度验证通过

---

## 测试用例

### Level 0: 基础功能（8-16元素）

- 输入：predict=[0.5, -0.5, 0.0], target=[1, 0, 0.5]
- 验证：基础计算逻辑正确

### Level 1: 典型场景（1K元素）

- 输入：1024 个随机元素（FP16/FP32）
- 验证：大规模数据计算正确

### Level 2: 边界情况

- 极值测试：predict=±10000（大值）
- 零值测试：predict=0, target=0
- 验证：数值稳定性

---

## PyTorch 接入

- [ ] 创建 torch extension 文件
- [ ] 注册到 torch.ops.npu.sigmoid_cross_entropy_with_logits
- [ ] Python 测试通过

---

## 问题记录

（开发过程中遇到的问题将记录在此）

---

## 性能结果

（性能采集完成后填写）

- Task Duration: -
- 主导流水: -
- 达标状态: -

---

## 完成状态

- 状态：⏳ 进行中
- 总分：-
- 最终判定：-