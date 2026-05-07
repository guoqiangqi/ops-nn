# PR 草稿：INTrainingUpdateGrad 算子

## 标题
[WIP][CANNBot] INTrainingUpdateGrad 算子支持Ascend910B AscendC实现

## 描述

### 功能说明
实现 InstanceNorm backward training stage-1 reduce-grad 算子的 AscendC 版本。

**算子功能**：
- 输入：dy (梯度), x (输入), variance (方差), mean (均值)
- 输出：res_gamma (gamma 梯度), res_beta (beta 梯度)
- 计算公式：
  - inv_std = 1 / sqrt(variance + 1e-6)
  - x_norm = (x - mean) * inv_std
  - res_gamma = sum(dy * x_norm)  # 对 H×W 维度求和
  - res_beta = sum(dy)            # 对 H×W 维度求和

**支持的数据类型**：
- dy/x: fp16 或 fp32
- variance/mean: fp32
- res_gamma/res_beta: fp32（输出始终为 fp32）

**目标芯片**：Ascend910B

**交付件**：
- op_kernel/in_training_update_grad.h -- 计算逻辑（Kahan 累加保证精度）
- op_kernel/in_training_update_grad.cpp -- kernel 入口
- op_kernel/in_training_update_grad_tiling_data.h -- tiling 参数结构
- op_kernel/in_training_update_grad_tiling_key.h -- tiling key 定义
- op_host/in_training_update_grad_def.cpp -- 算子定义（2 个 dtype 变体）
- op_host/in_training_update_grad_infershape.cpp -- shape/dtype 推导
- op_host/in_training_update_grad_tiling.cpp -- tiling 策略
- CMakeLists.txt -- 构建配置

### 关联的Issue
Fix #2307

### 测试

**编译验证**：
```bash
bash build.sh --pkg --ops=in_training_update_grad --experimental --soc=ascend910b -j16
```
编译通过，无警告。

**精度验证**：
- 测试点：7 个测试用例（覆盖 fp16/fp32、不同 shape、边界条件）
- 验证方法：与 PyTorch CPU 参考实现对比
- 最大相对误差：≤ 1e-5（fp32）、≤ 1e-3（fp16）
- 测试结果：全部 PASS

**性能验证**：
- 几何平均加速比：~2.7x（相对 torch_npu baseline）
- 测试范围：(N,C,H,W) 从 (2,64,7,7) 到 (64,256,32,32)

### 文档更新
无

### 类型标签
- [x] 新特性
- [ ] Bug修复
- [ ] 性能优化
- [ ] 文档更新
- [ ] 其他

---

## 技术细节

### 并行策略
- 按 (N×C) 行分配到多个 AIV 核
- 每行独立计算，无跨核同步
- 使用 pivot 分配策略平衡负载

### 精度保证
- 内部计算始终使用 fp32（即使输入是 fp16）
- 使用 Kahan 累加算法减少浮点误差
- 分块 ReduceSum（256 元素/块）避免单次 reduce 过大

### 内存优化
- MAX_TILE_SIZE = 4096（约 16KB fp32）
- 每核 UB 预算 < 80KB（910B 总 UB ~192KB）
- 支持尾块零填充处理

### 代码质量
- 通过 -Werror 编译（无警告）
- 遵循 CANN ops-nn 仓库代码规范
- 添加 AI 生成代码声明
