# Softmax 算子开发进度日志

## 开发历程

### 2026-06-22

#### 11:30 - 完成基础功能实现 ✅

**完成内容**:
1. ✅ **TilingData 数据结构定义** (`op_host/softmax_tiling_data.h`)
   - 定义 batch_size, reduce_size, inner_size 等关键参数
   - 支持 block_dim 和 sample_per_core 动态计算

2. ✅ **Host Tiling 函数实现** (`op_host/softmax_tiling.cpp`)
   - 支持 rank=0 到 rank=8 的维度处理
   - 支持负数索引 (dim < 0)
   - 动态计算最优核数 (block_dim)
   - 完善的错误处理机制

3. ✅ **Kernel 实现** (`op_kernel/arch35/`)
   - `softmax_kernel.h`: 类定义，包含 Init/Process 接口
   - `softmax_kernel.cpp`: 核心算法实现
     - ComputeMaxShift: 流式 ReduceMax 计算
     - ComputeExpSum: 流式 Exp + ReduceSum 计算
     - ComputeNormalize: 归一化计算
   - 支持 double buffering 优化
   - 支持 fp32/fp16/bf16 三种数据类型

4. ✅ **ACLNN 接口实现** (`op_api/softmax_aclnn.cpp`)
   - aclnnSoftmaxGetWorkspaceSize: 工作区大小计算
   - aclnnSoftmax: 执行计算
   - Kernel launch wrappers: fp32/fp16/bf16 三个版本

5. ✅ **构建系统** (`CMakeLists.txt`)
   - 支持 Ascend C 编译
   - 生成共享库 (libsoftmax_host.a, libsoftmax_aclnn.so)
   - 支持测试构建

6. ✅ **单元测试** (`tests/ut/test_softmax.cpp`)
   - 20+ 单元测试用例
   - 覆盖基本功能、边界条件、数据类型、数值稳定性
   - 使用 GTest 框架

7. ✅ **构建和测试脚本**
   - `build.sh`: 自动化构建脚本
   - `run_test.sh`: 测试运行脚本

8. ✅ **项目文档** (`README.md`)
   - 完整的项目说明
   - 构建和使用指南
   - API 文档
   - 技术细节

#### 16:00 - 完成阶段二开发 ✅

**完成内容**:
1. ✅ **Kernel 编译通过** - 所有三个数据类型变体编译成功
   - Softmax_fp32 (fp32)
   - Softmax_fp16 (fp16)
   - Softmax_bf16 (bf16)

2. ✅ **单元测试通过** - 20 个测试用例全部通过
   - 功能测试：基本功能、边界条件
   - 数据类型：fp32/fp16/bf16
   - 数值稳定性：大数值、小数值、零值处理

3. ✅ **安装包生成** - `custom_opp_ubuntu_x86_64.run` 成功创建

#### 技术亮点

1. **流式处理**: 当 reduce_size > UB 容量时自动分块处理
2. **双缓冲**: 使用 2 个 TBuf 实现流水线化数据搬运
3. **数值稳定性**: 使用 max-shift 技巧防止 exp 溢出
4. **多核并行**: 在 outer_size 维度实现核间并行
5. **向量化**: 使用 Ascend C 向量化 API 优化计算性能

#### 下一步计划

**Phase 3: 验收测试**
- [ ] 安装自定义算子包到目标设备
- [ ] 运行 cann-bench 的 20 个测试用例
- [ ] 验证精度：MERE/MARE 达标率 100%
- [ ] 性能基准测试和性能调优（可选）

#### 项目结构

```
softmax/
├── op_host/                    # Host 侧实现
│   ├── softmax_tiling_data.h  # Tiling 数据结构
│   └── softmax_tiling.cpp     # Tiling 计算
├── op_kernel/                  # Kernel 侧实现
│   └── arch35/
│       ├── softmax_kernel.h
│       └── softmax_kernel.cpp
├── op_api/                     # ACLNN 接口
│   ├── softmax_aclnn.h
│   └── softmax_aclnn.cpp
├── tests/                      # 测试代码
│   └── ut/
│       ├── CMakeLists.txt
│       └── test_softmax.cpp
├── CMakeLists.txt              # 构建配置
├── build.sh                    # 构建脚本
├── run_test.sh                 # 测试脚本
└── README.md                   # 项目文档
```

---

## 开发规范

### 代码规范
- 使用 C++17 标准
- 遵循 CANN 官编码规范
- 所有核心函数必须有注释
- 使用有意义的变量名

### 测试规范
- 单元测试覆盖率目标: ≥ 90%
- 集成测试覆盖率目标: ≥ 95%
- 所有测试必须通过才能提交

### 性能规范
- 性能基准: 达到 baseline 的 90% 以上
- 精度要求: 符合 spec.yaml 定义的容差
- 稳定性: 无内存泄漏，无未定义行为

---

## 已知问题

1. **Rank > 8**: 当前实现不支持超过 8 维的输入
2. **Permute**: 当 dim ≠ rank-1 时需要额外的 Permute 操作（后续优化）
3. **空张量**: Rank=0 的空张量处理需要特殊逻辑

---

## 参考资料

- [Ascend C 编程指南](https://www.hiascend.com/document)
- [ACLNN 接口文档](https://www.hiascend.com/document)
- [Softmax 算法详解](https://en.wikipedia.org/wiki/Softmax_function)
- [ops-registry-invoke 工作流](https://gitcode.com/cann/ops-registry-invoke)

---

## 许可证

CANN Open Source Software License Version 1.0

Copyright (c) 2026 Huawei Technologies Co., Ltd.
