# ApplyAdam 算子开发进度跟踪

## 开发信息
- **算子类型**: apply_adam
- **开发模式**: atvoss Elementwise 模板
- **开始时间**: 2026-03-25
- **状态**: 进行中

## 开发阶段

### 阶段 0/9：理解设计 ✅
- [x] 读取 README.md
- [x] 理解输入输出参数
- [x] 理解计算公式
- [x] 确定实现方案

**设计要点**：
- 非 D 实现算子，原型输出仅 var，m 和 v 隐式更新
- 支持 FLOAT16、BFLOAT16、FLOAT32
- 使用 atvoss Elementwise 模板
- 精度提升：内部计算使用 float32
- TilingKey 模板化

### 阶段 1/9：算子原型定义 ✅
- [x] 编写 op_graph/apply_adam_proto.h

### 阶段 2/9：信息库定义 ✅
- [x] 编写 op_host/apply_adam_def.cpp

### 阶段 3/9：形状推导
- [ ] 编写 op_host/apply_adam_infershape.cpp

### 阶段 4/9：Tiling 实现
- [ ] 编写 op_kernel/arch35/apply_adam_tiling_data.h
- [ ] 编写 op_host/arch35/apply_adam_tiling_arch35.h
- [ ] 编写 op_host/arch35/apply_adam_tiling_arch35.cpp

### 阶段 5/9：Kernel 入口
- [ ] 编写 op_kernel/apply_adam_apt.cpp

### 阶段 6/9：Kernel 实现
- [ ] 编写 op_kernel/arch35/apply_adam_dag.h
- [ ] 编写 op_kernel/arch35/apply_adam_tiling_key.h

### 阶段 7/9：二进制配置
- [ ] 编写 op_host/config/ascend950/apply_adam_binary.json
- [ ] 编写 op_host/config/ascend950/apply_adam_simplified_key.ini

### 阶段 8/9：构建配置
- [ ] 编写各级 CMakeLists.txt
- [ ] 注册到 ascendc_config.json

### 阶段 9/9：单元测试
- [ ] 编写 InferShape 测试
- [ ] 编写 Tiling 测试

## 问题记录
(暂无)

## 修复记录
(暂无)