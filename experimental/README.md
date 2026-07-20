# Experimental Operators

本目录包含处于实验阶段的自定义算子，用于 CANN (Compute Architecture for Neural Networks) 平台。

> **新贡献者请看**：如需向 experimental 目录添加自定义算子，请先阅读 [实验性算子贡献实战指南](../docs/zh/develop/experimental_ops_guide.md)，涵盖目录结构搭建、CMakeLists.txt 配置、op_api 层接入到编译排错的完整流程。

## 目录结构

```
experimental/
├── README.md                    # 本文件
├── activation/                  # 激活函数类算子
├── control/                     # 控制流类算子
├── conv/                        # 卷积类算子
├── foreach/                     # 循环类算子
├── index/                       # 索引类算子
│   ├── gather_elements_v3/      # GatherElements V3 算子
│   └── scatterupdate_v2/        # ScatterUpdate V2 算子
├── loss/                        # 损失函数类算子
├── matmul/                      # 矩阵乘法类算子
├── norm/                        # 归一化类算子
├── optim/                       # 优化器类算子
├── pooling/                     # 池化类算子
├── quant/                       # 量化类算子
├── rnn/                         # 循环神经网络类算子
└── vfusion/                     # 算子融合类
```

## 算子列表

| 算子名称 | 功能描述 | 状态 |
|---------|---------|------|
| gather_elements_v3 | 对输入张量指定维度进行数据聚集 | ✅ 已完成 |
| scatterupdate_v2 | 根据 index 更新输入张量的指定位置 | ✅ 已完成 |

## 贡献新算子

整体流程分为四步，详细说明请参考 [实验性算子贡献实战指南](../docs/zh/develop/experimental_ops_guide.md)，上库要求请参考 [CONTRIBUTING.md](../CONTRIBUTING.md)。

1. **Fork 仓库并创建分支**
   在 GitCode 上 fork `cann/ops-nn`，克隆到本地，创建 `experimental/<分类>/<算子名>/` 目录。

2. **编写算子代码**
   按照 ops-nn 框架要求，完成 op_host（算子定义/Tiling/形状推导）、op_kernel（Ascend C 核函数）和 op_api（ACLNN 接口）三层实现。详细开发指南见 [实验性算子贡献实战指南](../docs/zh/develop/experimental_ops_guide.md)。

3. **配置 CMakeLists.txt**
   核心规则：**`add_modules_sources` 必须放在算子根目录的 CMakeLists.txt 中，不能放在 `op_host/` 子目录下**。因为 ops-nn 框架的 `add_op_subdirectory` 函数会在 `op_host/CMakeLists.txt` 存在时跳过根目录的 CMake。完整配置模板和参数说明见 [实验性算子贡献实战指南](../docs/zh/develop/experimental_ops_guide.md)。

4. **提交 PR**
   推送到个人仓库后在 GitCode 网页创建 PR，base 设为 `cann/ops-nn master`。首次贡献需要签署 CLA。提交流程详见 [CONTRIBUTING.md](../CONTRIBUTING.md)。

### 快速编译

```bash
# 使用 build.sh 脚本编译（推荐）
bash build.sh --experimental --soc=ascend910b --ops=<算子名>
```

## 环境要求

- Atlas A2 训练系列产品 / Atlas A2 推理系列产品（ascend910b）
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品（ascend910_93）
- Ascend 950PR / Ascend 950DT（ascend950）
- CMake >= 3.16
- C++17 编译器（g++ 9.0+ / clang 10.0+）

## 许可证

本项目使用 CANN Open Software License Agreement Version 2.0（CANN 2.0 License），详见 [LICENSE](../LICENSE)。
