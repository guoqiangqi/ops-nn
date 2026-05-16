# CANNBot 算子仓开发快速入门指南

## 概述

CANNBot 算子仓开发模式适用于**生产级自定义算子开发**场景，通过完整的开发流程生成符合算子仓规范的算子代码，包含 aclnn 接口层、Kernel 实现、UT/ST 测试用例等，适合向算子仓贡献代码、企业级算子开发等场景。

### 与算子直调开发的区别

| 对比维度 | 算子仓开发（本模式） | 算子直调开发 |
|---------|---------------------|-------------|
| 适用场景 | 生产级算子、算子仓贡献 | 快速验证、原型开发、学习研究 |
| 开发内容 | 完整 aclnn 接口 + Kernel + UT/ST 测试用例 | Kernel + Tiling + Host 验证代码 |
| 目录结构 | 算子仓标准目录结构 | 独立工程目录 |
| 验证方式 | aclnn API 调用 + UT/ST 测试 | Host 端直接调用 Kernel |
| 开发周期 | 长（天级） | 短（小时级） |

## 一、环境搭建

### 前置条件

- 本地已安装 Ascend Toolkit（建议版本 ≥ 8.0.RC3，当前测试版本：CANN 9.0.0）
- 已配置 NPU 设备（支持 910B/910_93 等 Ascend 芯片）
- 已安装 opencode CLI 工具
- 已配置 Git 环境、可正常拉取代码

> **版本验证命令**：
> ```bash
> # 查看 NPU-SMI 版本
> npu-smi info
>
> # 查看 CANN 安装路径
> cat ~/Ascend/ascend_cann_install.info
>
> # 查看 opencode 版本
> opencode --version
> ```

### opencode 更新操作步骤（可选）

> 如需更新 opencode 到最新版本，可参考以下操作步骤

```bash
# 1. 更新 opencode 到最新版本
npm update -g opencode

# 2. 清除 npm 缓存（可选，如遇更新问题）
npm cache clean --force

# 3. 验证 opencode 版本
opencode --version
```

### 操作步骤

#### 方式一：项目级安装（推荐）

在项目目录下安装，配置仅对当前项目生效。

```bash
# 1. 克隆 CANNBot 仓库
git clone https://gitcode.com/opencann/skills.git

# 2. 进入算子仓开发示例目录
cd skills/plugins-official/ops-registry-invoke

# 3. 执行初始化脚本（项目级）
bash init.sh project
```

#### 方式二：用户级安装

在用户目录下安装，配置对所有项目生效。

```bash
# 1. 克隆 CANNBot 仓库
git clone https://gitcode.com/opencann/skills.git

# 2. 进入算子仓开发示例目录
cd skills/plugins-official/ops-registry-invoke

# 3. 执行初始化脚本（用户级）
bash init.sh user
```

### 安装内容

init.sh 脚本会完成以下操作：

| 内容 | 项目级路径 | 用户级路径 |
|------|-----------|-----------|
| Skills 技能模块 | `.opencode/skills/` | `~/.config/opencode/skills/` |
| Agents 子代理 | `.opencode/agents/` | `~/.config/opencode/agents/` |
| AGENTS.md | `.opencode/AGENTS.md` | `~/.config/opencode/AGENTS.md` |

### 环境校验

执行完上述步骤后，检查目录结构是否符合以下规范：

**项目级安装**：
```
skills/plugins-official/ops-registry-invoke/
├── .opencode/
│   ├── skills/           # 技能模块
│   │   ├── ascendc-docs-search/
│   │   └── ...
│   ├── agents/           # 子代理
│   │   ├── ascendc-ops-architect/
│   │   ├── ascendc-ops-developer/
│   │   ├── ascendc-ops-tester/
│   │   └── ascendc-ops-reviewer/
│   └── AGENTS.md         # Agent 配置
├── agents/               # 子代理定义
│   ├── ascendc-ops-architect.md
│   ├── ascendc-ops-developer.md
│   ├── ascendc-ops-tester.md
│   └── ascendc-ops-reviewer.md
├── init.sh               # 初始化脚本
├── quickstart.md         # 本文档
├── workflow/             # 流程配置
│   ├── SKILL.md
│   └── resources/
│       ├── task-prompts.md
│       ├── data-flow.md
│       └── error-handling.md
└── AGENTS.md             # Agent 配置
```

## 二、快速上手

### 启动 CANNBot

在初始化完成的目录下执行：

```bash
opencode
```

### 开发算子示例

在交互界面中输入算子开发需求，CANNBot 会自动加载工作流技能并指导开发：

```
基于 AscendC 框架，开发 AddCustom 算子，要求：
1. 适配 Ascend 910B 芯片架构
2. 支持 float16/float32 数据类型
3. 包含完整的算子实现、单元测试用例、性能优化注解
4. 算子目录创建在 ops/add_custom/
```

### 核心工作流

CANNBot 采用分阶段开发工作流，确保算子开发质量：

```
阶段一：需求与设计
    ↓ ⛔CP1确认
阶段二：开发（双轨道并行：算子代码 + ST用例）
    ↓ ⛔CP2确认
阶段三：验收（精度 + 性能）
    ↓ ⚪CP3确认
阶段四：上库（代码检视 + 开发总结）
```

每个阶段完成后才能进入下一阶段，详见 AGENTS.md。

### 产出物示例

算子仓开发模式下，CANNBot 会在指定目录下生成符合规范的完整算子：

```
ops/add_custom/
├── CMakeLists.txt              # 编译配置文件
├── README.md                   # 算子使用说明
├── docs/                       # 设计文档目录
│   ├── LOG.md                  # 开发日志
│   ├── REQUIREMENTS.md         # 需求分析文档
│   ├── DESIGN.md               # 详细设计文档
│   └── TEST.md                 # 测试设计文档
├── op_host/                    # Host 代码层
│   ├── add_custom_def.cpp      # 算子定义
│   ├── add_custom_infershape.cpp # Shape推导
│   └── arch32/                 # 芯片架构适配 (Ascend910B)
├── op_kernel/                  # Kernel 实现层
│   ├── add_custom.h
│   ├── add_custom_arch32.cpp   # Ascend910B Kernel实现
│   └── arch32/                 # 芯片架构适配
│       ├── add_custom_tiling_data.h
│       └── add_custom_tiling_key.h
└── tests/                      # 测试目录
    ├── ut/                     # 单元测试
    │   ├── op_host/
    │   └── op_kernel/
    └── st/                     # 系统测试
        └── testcases/
            ├── L0_test_cases.csv
            └── L1_test_cases.csv
```

## 三、可用技能

| Subagent | 用途 | 触发时机 |
|----------|------|---------|
| `ascendc-ops-architect` | 需求分析、方案设计 | 阶段一 |
| `ascendc-ops-developer` | 算子代码开发、UT 开发 | 阶段二 |
| `ascendc-ops-tester` | ST 用例开发、测试验收 | 阶段二、阶段三 |
| `ascendc-ops-reviewer` | 代码检视 | 阶段四 |
| `ascendc-docs-search` | 文档资源索引 | 查找 API 文档和示例 |
| `ascendc-env-check` | 环境检查 | NPU 设备查询 |

## 四、开发资源

| 资源类型 | 路径 | 说明 |
|---------|------|------|
| Task 调用参数 | `workflow/resources/task-prompts.md` | 各阶段 Subagent 详细调用参数 |
| 数据流说明 | `workflow/resources/data-flow.md` | 各阶段输入输出文件说明 |
| 错误处理指南 | `workflow/resources/error-handling.md` | 各阶段错误类型、回退策略 |

## 五、常见问题

### Q: 如何查看帮助信息？

```bash
bash init.sh --help
```

### Q: 项目级和用户级安装如何选择？

- **项目级**：适合多项目开发，每个项目可以有不同配置
- **用户级**：适合单一项目，全局生效

### Q: 如何更新技能模块？

重新执行 init.sh 即可，脚本会自动覆盖旧版本。

### Q: 算子仓模式和算子直调模式如何选择？

| 场景 | 推荐模式 |
|------|---------|
| 快速验证算法思路 | 算子直调 |
| 学习 Ascend C 编程 | 算子直调 |
| 原型开发和概念验证 | 算子直调 |
| 生产级算子开发 | 算子仓开发 |
| 向算子仓贡献代码 | 算子仓开发 |
| 需要完整测试用例 | 算子仓开发 |

---

## 总结

1. 算子仓模式适合生产级算子开发，包含完整 aclnn 接口和测试用例
2. 环境搭建核心两步：克隆仓库 → 执行 init.sh
3. `opencode` 是核心交互指令
4. 采用分阶段开发工作流，确保开发质量
5. 产出物符合算子仓规范，可直接贡献代码