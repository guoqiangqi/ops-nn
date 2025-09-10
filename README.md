# ops-nn

## Latest News🔥

| 最新动态            | 更新时间   |
|-----------------| ---------- |
| ops-nn项目首次上线。 | 2025-09-30 |

## 概述

本项目是[CANN](https://hiascend.com/software/cann) （Compute Architecture for Neural Networks）算子库中提供神经网络计算能力的高阶算子库，简称ops-nn，涵盖常见的张量matmul、activation、loss计算等操作。
ops-nn在CANN架构中位置如下图所示：

![原理图](docs/figures/architecture.png)

算子库提供丰富且深度优化、硬件亲和的高性能算子，为AI网络在NPU上加速计算奠定基础。算子分为高阶算子、基础算子和算子框架层，自上而下，上层算子运行依赖下层算子。具体来说，高阶算子依赖基础算子，而所有算子都依赖底层框架。

算子库按功能划分为：

- **ops-nn（本项目）**：指神经网络（Neural Network，NN）类算子仓，提供诸如Matmul等算子。
- [ops-cv](https://gitcode.com/cann/ops-cv-dev)：指计算机视觉（Computer Vision）类算子仓，提供诸如GridSample等算子。
- [ops-transformer](https://gitcode.com/cann/ops-transformer-dev)：指transformer类大模型算子仓，提供诸如FlashAttention、MoE（Mixture of Experts）等算子。
- [ops-math](https://gitcode.com/cann/ops-math-dev)：指数学类基础算子仓，提供诸如Add、Abs等算子。
- [ops-base](https://gitcode.com/cann/ops-base-dev)：指算子基础框架仓，提供基础的调度能力（如Tensor创建/释放、workspace复用等）和公共依赖项（如公共头文件、公共结构体、公共调度框架等）。

希望开发者通过学习本项目能掌握aclnn接口、图模式以及主流AI框架（如PyTorch等）调用算子的方法，深入了解算子的开发过程，能在实际业务中开发高性能算子。

## 版本配套说明

- 本项目会创建与CANN软件版本适配的标签并发行，两者的配套关系请参见"[开放项目与CANN版本配套表](https://gitee.com/ascend/cann-community/blob/master/README.md#cannversionmap)"。**需注意，为确保您的源码定制开发顺利进行，请选择配套的CANN版本与GitCode标签源码，使用master分支可能存在版本不匹配风险。**

- 本项目支持的固件驱动版本与配套CANN软件支持的固件驱动版本相同，开发者可通过“[昇腾社区-固件与驱动](https://www.hiascend.com/hardware/firmware-drivers/community?product=2&model=28)”，根据产品型号与CANN软件版本获取配套的固件与驱动。

## 目录结构说明

ops-nn项目的关键目录如下：

```
├── build.sh                       # 项目工程编译脚本
├── cmake                          # 项目工程编译目录
├── CMakeLists.txt
├── common
│   ├── include                    # 项目公共头文件
│   └── src                        # 项目公共接口实现源代码
├── docs                           # 项目内算子使用说明和文档介绍
├── example                        # 使用示例:算子分类目录
│   ├── add_example                # 示例：算子名
│   │   ├── CMakeLists.txt         # 算子编译配置文件，保留原文件即可
│   │   ├── examples               # 算子使用示例
│   │   ├── op_graph               # 算子构图相关目录
│   │   ├── op_host                # 算子信息库、Tiling、InferShape相关实现目录
│   │   ├── op_kernel              # 算子kernel目录
│   │   └── README.md              # 算子说明文档
│   └── CMakeLists.txt             # 算子编译配置文件，保留原文件即可
├── LICENSE
├── loss                     # loss类算子所有交付件，包括算子实现、构图等
│   └── ......
├── matmul                         # matmul类算子所有交付件，包括算子实现、构图等
│   ├── weight_quant_batch_matmul_v2                 # matmul类算子中的weight_quant_batch_matmul_v2算子
│   │   ├── CMakeLists.txt         # 算子编译配置文件
│   │   ├── docs                   # 算子说明文档
│   │   ├── examples               # 算子使用示例
│   │   ├── op_graph               # 算子构图相关目录
│   │   ├── op_host                # 算子信息库、Tiling、InferShape相关实现目录
│   │   │   └── op_api             # 算子aclnn接口实现目录
│   │   ├── op_kernel              # 算子kernel目录
│   │   └── README.md              # 算子说明文档
│   ├── ...
│   └── CMakeLists.txt             # 算子编译配置文件
├── tests                          # 测试用例目录
├── README.md
├── requirements.txt               # 本项目需要的第三方依赖包
└── scripts                        # 脚本目录，包含自定义算子、kernel构建相关配置文件
```

## 环境准备
> 说明：
>
> 本项目支持与CANN 8.3.RC1及之前商发版本的开发套件`Ascend-cann-toolkit_${cann_version}_linux-${arch}.run`配合使用，
> 使用指导请参见CANN 8.3.RC1商发文档中“[版本说明](https://idp.huawei.com/idp-designer-war/design?op=edit&locate=newMode/EDIT/53011869427/zh-cn_BOOKMAP_0000002456008653/ZH-CN_TOPIC_0000002422451490/2)”。

ops-nn项目支持源码编译，进行源码编译前，请根据如下步骤完成相关环境准备。

1. **获取软件包**

   请参见"[开放项目与CANN版本配套表](https://gitee.com/ascend/cann-community/blob/master/README.md#cannversionmap)"获取对应的CANN软件包`Ascend-cann-${package}_${cann_version}_linux-${arch}.run`。
   - \$\{package\}表示待安装的CANN软件包名
   - \$\{cann\_version\}表示CANN包版本号
   - \$\{arch\}表示CPU架构，如aarch64、x86_64

   为确保您的源码定制开发顺利，请选择与CANN版本配套的GitCode分支源码，使用master分支可能存在版本不匹配风险。

2. **安装软件包**

   注意，执行安装命令时，请确保安装用户对软件包具有可执行权限。

   基础环境的搭建请参见《[CANN 软件安装指南](https://www.hiascend.com/document/redirect/CannCommunityInstSoftware)》，按要求完成NPU驱动和固件、`Ascend-cann-${package}_${cann_version}_linux-${arch}.run`软件包的安装。

3. **安装依赖**

   ops-nn源码编译用到的依赖如下，请确保已安装并且满足版本要求。

   - python >= 3.7.0
   - gcc >= 7.3.0
   - cmake >= 3.16.0
   - pigz（可选，安装后可提升打包速度，建议版本 >= 2.8）
   - googletest（仅执行UT时依赖，建议版本 [release-1.11.0](https://github.com/google/googletest/releases/tag/release-1.11.0)）

   - 本项目需要使用的python依赖包，具体参见工程目录中requirements.txt，可通过如下命令一键安装：
     ```bash
     pip3 install -r requirements.txt
     ```

4. **环境变量配置**

    根据实际场景，选择合适的命令。

    ```bash
    # 默认路径安装，以root用户为例（非root用户，将/usr/local替换为${HOME}）
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    # 指定路径安装
    source ${install-path}/ascend-toolkit/set_env.sh
    ```

## 源码下载
开发者可通过如下命令下载本项目源码：
  ```bash
git clone -b ${tag_version} https://gitcode.com/cann/ops-nn-dev.git
  ```
\$\{tag\_version\}请替换为具体的标签名称，本项目与CANN版本配套关系请参见[开放项目与CANN版本配套表](https://gitee.com/ascend/cann-community/blob/master/README.md#cannversionmap)。

## 编译执行
> 说明：
>
> 若基于CANN 8.3.RC1及之前商发版本的开发套件包`Ascend-cann-toolkit_${cann_version}_linux-${arch}.run`进行算子源码定制化修改，请使用“自定义算子包”方式进行编译和安装。

基于CANN软件包`Ascend-cann-${package}_${cann_version}_linux-${arch}.run`进行算子源码定制化修改时，支持使用[自定义算子包](#自定义算子包)和[ops-nn包](#ops-nn包)方式进行编译和安装。

编译方式说明：

- 自定义算子包：选择ops-nn项目中部分算子编译生成的包称为自定义算子包，不改变原始CANN软件包，**挂载优先级更高的自定义算子包**。
- ops-nn包：选择ops-nn完整项目编译生成的包称为ops-nn包，可**完整替换**CANN软件包中对应的部分。

### 自定义算子包

1. **编译自定义算子包。**

    进入本项目根目录，执行如下编译命令：

    ```bash
    # 方式1：编译所有算子
    bash build.sh --package --soc=${soc_version} --vendor_name=${vendor_name}
    # 方式2：编译指定算子，如op1、op2
    bash build.sh --package --soc=${soc_version} --vendor_name=${vendor_name} --ops=${op1,op2,...}
    ```
    - --soc：\$\{soc\_version\}表示NPU型号，可通过`npu-smi info`命令查询，在查询到的“Name”前增加ascend信息，例如“Name”取值为xxxyy，实际配置的soc\_version值为ascendxxxyy。
    - --vendor_name：\$\{vendor\_name\}表示构建自定义算子包包名。
    - --ops（可选）：**仅编译指定算子场景设置(若不设置则默认编译全部算子)**。\$\{op1,op2,...\}表示待编译的算子，多个算子之间使用英文逗号","分隔。

    若提示如下信息，则说明编译成功。
    ```bash
    Self-extractable archive "CANN-ops-nn-${vendor_name}-linux.${arch}.run" successfully created.
    ```
    ${vendor_name}如果没有输入，则默认名为custom，编译成功后，run包存放于项目根目录中的build_out目录下。

2. **安装自定义算子包。**
    ```bash
    ./CANN-ops-nn-${vendor_name}-linux.${arch}.run
    ```

    自定义算子包安装路径为`${ASCEND_HOME_PATH}/opp/vendors`，其中\$\{ASCEND\_HOME\_PATH\}已在[环境准备](#环境准备)章节通过环境变量配置操作完成。

### ops-nn包

1. **编译ops-nn包。**

    进入本项目根目录，执行如下编译命令：

    ```bash
    bash build.sh --package
    ```
    若提示如下信息，则说明编译成功。

    ```bash
    Self-extractable archive "CANN-ops-nn-${cann_version}-linux.${arch}.run" successfully created.
    ```

    编译成功后，run包存放于build_out目录下。

2. **安装ops-nn包。**

    ```bash
    ./CANN-ops-nn-${cann_version}-linux.${arch}.run --full --quiet
    ```

    ops-nn包默认安装路径为：`/usr/local/Ascend`，如需自定义安装路径，可使用"--install-path"参数指定。


## 本地验证
安装完编译生成的包后，可执行UT（Unit Test单元测试用例）验证功能是否正常。

注意，执行UT用例依赖googletest单元测试框架，具体介绍请参见[googletest官网](https://google.github.io/googletest/advanced.html#running-a-subset-of-the-tests)。

这里以单算子UT用例的编译执行为例，快速验证单个算子功能是否正常。

 ```bash
xxx  # 编译单算子的单元测试用例
xxx  # 执行单算子的单元测试用例
 ```


## 相关文档

为方便开发者学习本项目，请先访问[docs目录](docs/README.md)，按需获取对应文档，文档内容包括：

| 文档                                        | 说明                                               |
|-------------------------------------------|--------------------------------------------------|
| [基本概念](docs/README.md#基本概念)               | 介绍项目相关的基础概念和特性，例如术语（包括量化、稀疏等）、算子数据类型或数据格式等。      |
| [算子清单](docs/README.md#算子清单)               | 介绍项目包含的所有算子清单。                                   |
| [算子接口（aclnn）](docs/README.md#算子接口（aclnn）) | 介绍项目包含的所有aclnn前缀的算子API，通过该API可直调算子。              |
| [图融合规则](docs/README.md#图融合规则)             | 介绍项目支持的所有图融合规则。                                  |
| [算子开发指南](docs/README.md#算子开发指南)           | 介绍实现本项目算子的开发流程，包括算子原型定义、Kernel实现、Tiling策略、接口开发等。 |
| [算子调用](docs/README.md#算子调用)               | 介绍不同场景下调用算子的方式，方便您快速在AI业务中应用。                    |
| [算子调试调优](docs/README.md#算子调试调优)           | 介绍算子调试、调优的方法。                                    |
| [参考文档](docs/README.md#参考文档)               | 介绍项目相关的产品手册，例如《应用开发指南》、《算子加速库接口参考》等。             |
| [附录](docs/README.md#附录)                   | 介绍项目中关键的工程脚本或文件、FAQ等，如build.sh参数说明。              |

## 贡献指南

ops-nn项目欢迎广大开发者体验并参与贡献，在参与社区贡献之前。请参见[cann-community](https://gitcode.com/cann/community)了解行为准则，进行CLA协议签署，了解源码仓的贡献流程。

开发者准备本地代码与提交PR时需要重点关注如下几点：

1. 提交PR时，请按照PR模板仔细填写本次PR的业务背景、目的、方案等信息。
2. 若您的修改不是简单的bug修复，而是涉及到新增特性、新增接口、新增配置参数或者修改代码流程等，请务必先通过Issue进行方案讨论，以避免您的代码被拒绝合入。若您不确定本次修改是否可被归为“简单的bug修复”，亦可通过提交Issue进行方案讨论。


开发者贡献本项目的场景分类：

- 算子bug修复

  如果您在本仓库中发现了某些算子Bug，并想对其进行修复，欢迎您在仓库中新建Issue进行反馈和跟踪处理。

  您可以按照[提交Issue/处理Issue任务](https://gitcode.com/cann/community#提交Issue处理Issue任务)指引新建 `Bug-Report|缺陷反馈` 类Issue对Bug进行描述，
  然后在评论框中输入“/assign”或“/assign @yourself”将该Issue分配给您进行处理。

- 算子优化

  如果您对本仓库中某些算子实现有泛化性增强/性能优化思路，并想着手实现这些优化点，欢迎您对算子进行优化贡献。

  您可以按照[提交Issue/处理Issue任务](https://gitcode.com/cann/community#提交Issue处理Issue任务)指引新建 `Requirement|需求建议` 类Issue对优化点进行说明，并提供您的设计方案，
  然后在评论框中输入“/assign”或“/assign @yourself”将该Issue分配给您进行跟踪优化。

- 贡献新算子

  如果您有全新的算子想基于NPU芯片进行设计实现，欢迎您在Issue中提出新的想法和设计。

  您可以按照[提交Issue/处理Issue任务](https://gitcode.com/cann/community#提交Issue处理Issue任务)指引新建 `Requirement|需求建议` 类Issue提供您的新算子说明和设计方案，
  项目成员会与您进行沟通确认，并为您的算子提供一个合适的`contrib`目录分类，您可以将您的新算子贡献到对应分类目录下。

  同时，您需要在提交的Issue中评论“/assign”或“/assign @yourself”，认领该Issue并在后续完成新算子上库。

  新增算子时提交的算子文件通常比较多，您可以参考如下列表检查最小交付件集合，其中`${op_name}`表示您新增的算子名称：
  ```
  ${op_name}                                              # 使用示例:算子分类目录
  ├── add_example
  │   ├── CMakeLists.txt                                  # 算子CMake构建配置文件
  │   ├── examples                                        # 算子使用示例
  │   │   ├── eager_mode                                  # eager_mode用例，即aclnn调用模式
  │   │   │   ├── CMakeLists.txt
  │   │   │   ├── README.md
  │   │   │   ├── run.sh
  │   │   │   └── test_aclnn_${op_name}.cpp
  │   │   └── graph_mode                                  # graph_mode用例，即图调用模式
  │   │       ├── CMakeLists.txt
  │   │       ├── README.md
  │   │       ├── run.sh
  │   │       └── test_geir_${op_name}.cpp
  │   ├── op_graph                                        # 算子构图相关目录
  │   │   ├── ${op_name}_proto.h
  │   │   ├── CMakeLists.txt
  │   │   └── fusion_pass
  │   │       └── CMakeLists.txt
  │   ├── op_host                                         # 算子信息库、Tiling、InferShape相关实现目录
  │   │   ├── ${op_name}_def.cpp                          # 算子信息库定义文件
  │   │   ├── ${op_name}_infershape.cpp                   # 算子InferShape相关实现文件
  │   │   ├── ${op_name}_tiling.cpp                       # 算子Tiling实现文件
  │   │   ├── ${op_name}_tiling.h                         # 算子Tiling头文件
  │   │   ├── CMakeLists.txt                              # 算子CMake构建配置文件
  │   │   └── config                                      # 算子二进制配置文件所有目录
  │   │   │   └── ascend910b                              # 芯片平台划分，此处为Ascend910B
  │   │   │       ├── ${op_name}_binary.json              # 算子二进制配置文件
  │   │   │       └── ${op_name}_simplified_key.ini       # 算子simplified_key配置文件
  │   │   └──op_api                                       # 算子aclnn接口实现目录
  │   ├── op_kernel                                       # 算子kernel目录
  │   │   ├── ${op_name}.cpp                              # 算子kernel实现代码
  │   │   └── ${op_name}.h                                # 算子kernel实现代友头文件
  │   └── README.md                                       # 算子说明介绍文档
  └── CMakeLists.txt                                      # CMake构建配置文件
  ```

- 文档纠错

  如果您在仓库中发现某些算子文档描述错误，欢迎您在仓库中新建Issue进行反馈和修复。

  您可以按照[提交Issue/处理Issue任务](https://gitcode.com/cann/community#提交Issue处理Issue任务)指引新建 `Documentation|文档反馈` 类Issue指出对应文档中的问题，
  然后在评论框中输入“/assign”或“/assign @yourself”将该Issue分配给您纠正对应文档描述。

- 帮助解决他人Issue

  如果社区中他人遇到的问题您有合适的解决方法，欢迎您在Issue中发表评论交流，帮助他人解决问题和痛点，共同优化易用性。

  如果对应Issue需要进行代码修改，您可以在Issue评论框中输入“/assign”或“/assign @yourself”将该Issue分配给您，跟踪协助解决问题。

## 许可证
[CANN Open Software License Agreement Version 1.0](LICENSE)
