# AGENTS.md

本文件面向在本仓库内工作的代码代理，目的是减少误操作并统一基本工作方式。

## 仓库根目录

- 实际仓库根目录是 `/home/code/ops-nn/ops-nn`。
- 外层 `/home/code/ops-nn` 只是包装目录，不要在那里运行 `build.sh` 或 `install_deps.sh`。

## 项目概览

- 本项目是 `ops-nn`，提供 CANN/Ascend 相关神经网络算子实现。
- 主要目录按算子类别划分，例如 `activation/`、`conv/`、`matmul/`、`norm/`、`pooling/`。
- `experimental/` 用于自定义算子。
- `examples/` 放端到端示例。
- `tests/` 放单元测试。
- `docs/` 放项目和算子文档。
- `build.sh` 是统一构建、测试、示例运行和算子生成入口。
- `install_deps.sh` 是依赖安装入口。

## 初始化与环境

- 首先进入仓库根目录：

```bash
cd /home/code/ops-nn/ops-nn
```

- 安装依赖：

```bash
bash install_deps.sh
```

- `build.sh` 会先检查依赖，并且依赖 `gawk`。如果缺少 `gawk`，脚本会直接退出。
- 很多构建和运行流程依赖已安装的 CANN/Ascend 环境；如需真实运行示例或打包，请先确认对应环境变量和工具链已就绪。

## 常用命令

- 查看帮助：

```bash
bash build.sh --help
```

- 构建 run 包：

```bash
bash build.sh --pkg --soc=ascend910b --ops=<op_name> -j16
```

- 运行示例：

```bash
bash build.sh --run_example <op_name> eager
```

- 运行自定义包示例：

```bash
bash build.sh --run_example <op_name> eager cust --vendor_name=<vendor_name>
```

- 创建新算子目录：

```bash
bash build.sh --genop=<op_class>/<op_name>
```

- 运行单元测试：

```bash
bash build.sh -u
```

- 运行指定类别 UT：

```bash
bash build.sh -u --ophost
bash build.sh -u --opgraph
bash build.sh -u --opapi
bash build.sh -u --opkernel
```

## 修改约束

- 仅修改与当前任务直接相关的算子目录、公共模块或文档，不要顺手重构无关类别。
- 新增或修改算子时，优先保持现有目录组织方式：`docs/`、`examples/`、`op_host/`、`op_kernel/`、`op_api/`、`op_graph/`。
- 目录名和算子名通常使用小写下划线风格，新增内容保持一致。
- 如果修改了算子行为、接口、构建入口或示例，补充对应 `README.md` 或 `docs/` 文档。
- 如果改动可验证，优先执行最小必要范围的构建或测试，不要默认全量构建全仓。

## 提交前检查

- 确认命令在仓库根目录执行，而不是外层包装目录。
- 优先验证受影响的单个算子、单个示例或对应测试类别。
- 如果因为环境缺失而无法验证，在结果说明中明确指出缺少的依赖或硬件/软件前提。
