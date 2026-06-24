# ops-nn 仓库概览与学习路径

**ops-nn** 是华为 **CANN（Compute Architecture for Neural Networks）** 生态中的 **神经网络算子库**，为 Ascend NPU 提供高性能算子实现。项目版本 9.1.0，主要使用 **C++17 + Ascend C** 编写内核，Python/Bash/CMake 构建辅助。

## 核心架构

仓库按算子类别划分为 14 个顶层目录：

| 目录 | 算子数 | 说明 |
|------|--------|------|
| `activation/` | 75 | ReLU、GELU、Swish 等激活算子 |
| `conv/` | 15 | Conv2D、Conv3D、可变形卷积等 |
| `matmul/` | 31 | 矩阵乘法、量化批量矩阵乘 |
| `norm/` | 67 | LayerNorm、RMSNorm、BatchNorm 等 |
| `pooling/` | 29 | AvgPool、MaxPool、AdaptivePool 等 |
| `loss/` | 35 | CrossEntropy、MSE、L1 等损失函数 |
| `optim/` | 30 | Adam、FTRL、Lamb 等优化器 |
| `foreach/` | 68 | 批量运算（add/mul/div 等） |
| `index/` | 78 | Gather/Scatter 类索引算子 |
| `quant/` | 39 | 量化算子（FP8/MXFP8/MXFP4） |
| `hash/` | 5 | 嵌入哈希表算子 |
| `rnn/` | 8 | RNN/LSTM 类算子 |
| `control/` | 1 | Assert 控制算子 |
| `vfusion/` | 6 | 融合算子 |

## 单算子标准结构（以 `matmul/mat_mul_v3` 为例）

```
mat_mul_v3/
├── op_host/          # 算子定义、InferShape、Tiling策略、aclnn API
├── op_kernel/        # Ascend C 设备侧内核实现
├── op_graph/         # 图模式算子原型 & 融合Pass
├── examples/         # 调用示例（test_aclnn_*.cpp）
├── tests/ut/         # 单元测试（tiling/infershape/kernel/op_api）
├── CMakeLists.txt    # 构建配置
└── README.md         # 算子说明
```

## 关键工具链

- **CANN >= 8.5**（运行时、编译器、GE引擎）
- **Ascend C**（NPU 内核编程语言，`__aicore__` 属性）
- **Bisheng Compiler**（Ascend C 编译器）
- **aclnn**（主机侧 C 语言算子调用接口）
- **GE（Graph Engine）**（图模式融合优化）

## 第三方依赖

| 库 | 版本 | 用途 |
|----|------|------|
| abseil-cpp | 20230802.1 | Google C++ 工具库 |
| googletest | v1.14.0 | 单元测试框架 |
| eigen | 5.0.0 | 线性代数库 |
| nlohmann/json | v3.11.3 | JSON 库 |
| protobuf | v25.1 | Protocol Buffers |

## 支持的 SoC 目标

ascend031, ascend035, ascend310b, ascend310p, ascend910_93, ascend910_55, ascend950, ascend350, ascend910b, ascend910, kirinx90, kirin9030, mc62

## 关键构建命令

| 命令 | 用途 |
|------|------|
| `bash build.sh --pkg --soc=ascend910b` | 全量构建算子包 |
| `bash build.sh --pkg --ops=add_example --soc=ascend910b` | 构建单算子包 |
| `bash build.sh --ophost` | 构建 ophost 库 |
| `bash build.sh --opapi` | 构建 opapi 库 |
| `bash build.sh --opgraph` | 构建 opgraph 库 |
| `bash build.sh -u` | 运行全部单元测试 |
| `bash build.sh --run_example relu eager` | 编译运行算子示例 |
| `bash build.sh --genop=activation/my_op` | 生成算子骨架 |

---

## 推荐学习路径

### 第一阶段：环境搭建与基础概念（1-2 周）

1. **阅读核心文档**
   - `README.md` → 项目全景
   - `docs/QUICKSTART.md` → 快速入门
   - `docs/zh/install/` → 编译安装指南
   - `docs/zh/context/` → 数据类型、格式、量化、aclnn返回码

2. **搭建开发环境**
   - 运行 `install_deps.sh` 安装依赖
   - 确认 CANN 8.5+ 已安装
   - 执行 `bash build.sh --pkg --soc=ascend910b` 完成首次全量编译

3. **理解核心概念**
   - Ascend NPU 架构（AI Core / AI CPU / AI Vector）
   - Tiling 机制（数据分片并行计算）
   - aclnn 调用模型 vs 图模式调用

### 第二阶段：算子架构深入（2-3 周）

4. **解剖一个简单算子**
   - 从 `activation/relu/` 入手，依次阅读：
     - `op_host/relu_def.cpp` → 算子注册与定义
     - `op_host/op_tiling/` → Tiling策略实现
     - `op_host/op_api/aclnnRelu*` → aclnn接口
     - `op_kernel/relu.cpp` → Ascend C 内核

5. **解剖一个复杂算子**
   - `matmul/mat_mul_v3/` — 包含多种 Tiling、多架构内核、融合Pass
   - 理解 `tiling_data.h / tiling_key.h` 的分层设计
   - 对比简单算子与复杂算子的架构差异

6. **学习公共基础设施**
   - `common/inc/` → 共享头文件与工具类
   - `cmake/` → 构建系统模块化设计
   - `scripts/util/` → Python辅助工具（tiling生成、配置解析等）

### 第三阶段：开发实践（2-4 周）

7. **新增算子实践**
   - 阅读 `CONTRIBUTING.md` 了解贡献流程
   - 使用 `bash build.sh --genop=activation/my_op` 生成算子骨架
   - 按标准结构实现：定义 → Tiling → InferShape → Kernel → API → 测试

8. **内核开发专项**
   - `docs/zh/develop/` → AI Core 开发指南
   - 学习 Ascend C 编程模型：`LocalTensor`、`TPipe`、`MatmulType`
   - 使用 CANN Simulator 在无物理NPU环境下开发调试

9. **调试与验证**
   - `docs/zh/debug/` → op_debug_prof 工具、Simulator调试
   - 运行单元测试：`bash build.sh -u --ophost / --opkernel / --opapi`
   - 运行示例：`bash build.sh --run_example relu eager`

### 第四阶段：高级主题（持续深入）

10. **量化算子** → `quant/` 中的 FP8/MXFP8/MXFP4 实现
11. **融合优化** → `op_graph/fusion_pass/` 的图融合Pass设计
12. **PyTorch集成** → `examples/fast_kernel_launch_example/` 的 `<<<>>>` 语法
13. **性能调优** → Tiling策略优化、多SoC适配（910b/950/310p等）
14. **社区参与** → 提交Issue/PR，参与SIG评审流程

## 学习优先级总结

```
基础概念 → 简单算子解剖 → 复杂算子解剖 → 公共基础设施 → 新增算子实践 → 内核开发 → 调试验证 → 高级主题
```

核心要抓住三个关键：**Tiling机制**（数据如何分片）、**Ascend C内核编程**（NPU上如何计算）、**aclnn接口**（主机侧如何调用），这三者贯穿所有算子。
