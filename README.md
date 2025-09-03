# ops-nn

## Latest News🔥

| 变更说明           | 变更时间       |
|----------------|------------|
| ops-nn仓源码首次开放| 2025-09-30 |

## 概述

本项目是[CANN](https://hiascend.com/software/cann) （Compute Architecture for Neural Networks）算子库中提供神经网络计算能力的高阶算子库，简称ops-nn，涵盖了常见的张量matmul、activation、loss计算等操作。
ops-nn在CANN架构中的位置如下图所示：

![原理图](docs/figures/architecture.png)

算子库提供了丰富的深度优化、硬件亲和的高性能算子，为AI网络在昇腾硬件上加速计算奠定基础。这些算子可分为高阶算子、基础算子和算子框架层，自上而下，上层算子运行依赖下层算子。具体来说，高阶算子依赖基础算子，而所有算子都依赖底层框架。

算子库按功能可划分为：

- **ops-nn（本项目）**：指神经网络（Neural Network，NN）类算子仓，提供诸如Matmul等算子。
- ops-cv：指计算机视觉（Computer Vision）类算子仓，提供诸如GridSample等算子。
- ops-transformer：指transformer类大模型算子仓，提供诸如FlashAttention、MoE（Mixture of Experts）等算子。
- ops-math：指数学类基础算子仓，提供诸如Add、Abs等算子。
- ops-base：指算子基础框架仓，提供基础的调度能力（如Tensor创建/释放、workspace复用等）和公共依赖项（如公共头文件、公共结构体、公共调度框架等）。

通过本项目希望开发者能掌握单算子模式、图模式以及主流AI框架（如PyTorch等）调用算子的方法，深入了解算子的开发过程，在实际业务中开发高性能算子，从而实现模型在NPU上的加速计算。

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
│   │   ├── op_host                # 算子信息库、tiling、infershape相关实现目录
│   │   │   └── op_api             # 算子aclnn接口实现目录
│   │   ├── op_kernel              # 算子kernel目录
│   │   └── README.md              # 算子说明文档
│   └── CMakeLists.txt             # 算子编译配置文件，保留原文件即可
├── LICENSE
├── activation                     # activation类算子所有交付件，包括算子实现、构图等
├── matmul                         # matmul类算子所有交付件，包括算子实现、构图等
│   ├── batch_mat_mul_v3
│   ├── mat_mul_v3                 # matmul类算子中的matmulv3算子
│   │   ├── CMakeLists.txt         # 算子编译配置文件
│   │   ├── docs                   # 算子说明文档
│   │   ├── examples               # 算子使用示例
│   │   ├── op_graph               # 算子构图相关目录
│   │   ├── op_host                # 算子信息库、tiling、infershape相关实现目录
│   │   │   └── op_api             # 算子aclnn接口实现目录
│   │   ├── op_kernel              # 算子kernel目录
│   │   └── README.md              # 算子说明文档
│   ├── ...
│   └── CMakeLists.txt             # 算子编译配置文件
├── README.md                      
└── scripts                        # 脚本目录，包含自定义算子、kernel构建相关配置文件
```

## 环境准备
> 说明：
>
> 本项目支持与CANN 8.3.RC1及之前商发版本的开发套件`Ascend-cann-toolkit_${cann_version}_linux-${arch}.run`配合使用，
> 使用指导请参见CANN 8.3.RC1商发文档中“[版本说明](https://idp.huawei.com/idp-designer-war/design?op=edit&locate=newMode/EDIT/53011869427/zh-cn_BOOKMAP_0000002456008653/ZH-CN_TOPIC_0000002422451490/2)”。

ops-nn项目支持源码编译，进行源码编译前，请根据如下步骤完成相关环境准备。

1. **获取软件包**

   请参见"[开放项目与CANN版本配套表](https://gitee.com/ascend/cann-community/blob/master/README.md#cannversionmap)"获取对应的CANN组合包`Ascend-cann-xxx_<cann_version>_linux-<arch>.run`。

   - 为确保您的源码定制开发顺利进行，请选择配套的CANN版本与GitCode分支源码，使用master分支可能存在版本不匹配的风险。

2. **安装软件包**
   
   注意：**执行安装命令时，请确保安装用户对软件包具有可执行权限**。
   
   请参见《[CANN 软件安装指南](https://www.hiascend.com/document/redirect/CannCommunityInstSoftware)》完成NPU驱动和固件、`Ascend-cann-xxx_<cann_version>_linux-<arch>.run`软件包等安装。

3. **安装依赖**

   ops-nn源码编译用到的依赖如下，请确保已安装并且满足版本要求。

   - python >= 3.7.0

   - gcc >= 7.3.0

   - cmake >= 3.16.0
   
   - pigz >= 2.8
   
   - googletest
   
     可选，仅执行UT时依赖，建议版本 [release-1.11.0](https://github.com/google/googletest/releases/tag/release-1.11.0)
     如下以[googletest源码](https://github.com/google/googletest.git)编译安装为例，安装命令如下：

     ```bash
     mkdir temp && cd temp                # 在googletest源码根目录下创建临时目录并进入
     cmake .. -DCMAKE_CXX_FLAGS="-fPIC -D_GLIBCXX_USE_CXX11_ABI=0"
     make
     make install                         # root用户安装googletest
     # sudo make install                  # 非root用户安装googletest
     ```

   - 本项目需要使用的python依赖包，参见工程目录中requirements.txt文件，通过如下命令，可以一键安装：
     ```
     pip3 install -r requirements.txt
     ```

4. **环境变量配置**

    ```bash
    # 默认路径，以root用户安装为例（非root用户将/usr/local替换为${HOME}即可）
    source /usr/local/Ascend/ascend-xxx/set_env.sh
    # 指定路径安装
    source ${install-path}/ascend-xxx/set_env.sh
    ```

## 源码下载
开发者可通过如下命令下载本项目源码：

  ```bash
git clone -b ${tag_version} https://gitcode.com/cann/ops-nn-dev.git
  ```

${tag_version}请替换为具体的标签名称，本项目与CANN版本的配套关系可参见[开放项目与CANN版本配套表](https://gitee.com/ascend/cann-community/blob/master/README.md#cannversionmap)。


## 编译执行
> 说明：
>
> 若基于CANN 8.3.RC1及之前商发版本的开发套件包`Ascend-cann-toolkit_${cann_version}_linux-${arch}.run`进行算子源码定制化修改，支持使用“自定义算子包”方式进行编译和安装，
> 具体指导请参见CANN 8.3.RC1商发文档中“[版本说明](https://idp.huawei.com/idp-designer-war/design?op=edit&locate=newMode/EDIT/53011869427/zh-cn_BOOKMAP_0000002456008653/ZH-CN_TOPIC_0000002422451490/2)”

基于CANN软件包`Ascend-cann-${package}_${cann_version}_linux-${arch}.run`进行算子源码定制化修改时，支持使用[自定义算子包](https://gitcode.com/cann/ops-nn-dev#自定义算子包编译与安装)和[ops-nn包](https://gitcode.com/cann/ops-nn-dev#ops-nn包编译与安装)方式。

使用场景说明：

- 如需修改包里面部分算子，推荐使用自定义算子包方式
- 如需升级ops-nn仓全量算子，推荐使用ops-nn包方式
### 自定义算子包编译与安装
- 编译所有算子

   进入本项目根目录，执行如下编译命令：

   ```bash
   bash build.sh --package --soc=${soc_version} --vendor_name=customize
   ```
   - ${soc_version}表示NPU型号
   - ${vendor_name}表示构建自定义算子包，当前只支持customize
   - ${op_name1,op_name2}表示需要构建的算子，多个算子之间使用“,”隔开

   其中--soc、 --vendor_name指定至少一个编译参数，若提示如下信息，则说明编译成功。

   ```bash
   Self-extractable archive "custom-ops-nn-${SYSTEM_INFO}.run" successfully created.
   ```
   编译成功后，run包存储于build_out目录下。
- 编译指定算子

   支持编译本项目内单个或多个算子，进入本项目根目录，执行如下编译命令：

   ```bash
   bash build.sh --package --soc=${soc_version} --vendor_name=${vendor_name} --ops=${op_name1,op_name2}
   ```
   - ${soc_version}表示NPU型号
   - ${vendor_name}表示构建自定义算子包，当前只支持customize
   - ${op_name1,op_name2}表示需要构建的算子，多个算子之间使用“,”隔开
  其中--soc、--vendor_name、--ops必须指定至少一个编译参数，若提示如下信息，则说明编译成功。

   ```bash
   Self-extractable archive "custom-ops-nn-${SYSTEM_INFO}.run" successfully created.
   ```
   编译成功后，run包存储于build_out目录下。

- 安装自定义算子包


   ```bash
   ./custom-ops-nn-${SYSTEM_INFO}.run
   ```

   安装完成后，custom包存储于ENV{ASCEND_CUSTOM_PATH}/ascend-toolkit/latest/opp/vendor路径。

### ops-nn包编译与安装 

   进入本项目根目录，执行如下编译命令：

   ```bash
   bash build.sh --package
   ```

   若提示如下信息，则说明编译成功。

   ```bash
   Self-extractable archive "CANN-ops-nn-${SYSTEM_INFO}.run" successfully created.
   ```
   编译成功后，run包存储于build_out目录下。

## 本地验证
安装完编译生成的包后，可执行UT（Unit Test单元测试用例）验证功能是否正常。

注意，执行UT用例依赖googletest单元测试框架，具体介绍请参见[googletest官网](https://google.github.io/googletest/advanced.html#running-a-subset-of-the-tests)。

### 编译执行所有算子UT用例
进入本仓代码根目录，依次执行如下命令：

 ```bash
build.sh --ops_cpp_proto_utest  # 编译所有算子的单元测试用例
xxx # 执行所有算子的单元测试用例
 ```

### 编译执行单算子UT用例

 ```bash
xxx  # 编译单算子的单元测试用例
xxx  # 执行单算子的单元测试用例
 ```

## 相关文档

为方便开发者学习本项目，请先访问[docs目录](docs/README.md)，按需获取对应文档，文档内容包括：

| 内容  |  说明   |
|---------|--------|
|[产品文档](docs/README.md#产品文档)|介绍项目相关的所有产品手册，包括《应用开发指南》、《算子加速库接口参考》等。|
|[基本概念](docs/README.md#基本概念)|介绍项目相关的基础概念和特性，例如术语（包括量化、稀疏等）、算子数据类型或数据格式等。|
|[算子原型](docs/README.md#算子原型)|介绍项目包含的所有算子。|
|[算子接口](docs/README.md#算子接口（aclnn）)|介绍项目包含的所有算子API，即以aclnn为前缀的API。|
|[融合规则](docs/README.md#融合规则)|介绍项目包含的所有算子融合规则。|
|[算子开发示例](docs/README.md#算子开发示例)|介绍实现本项目算子的开发流程，包括算子原型定义、Kernel实现、Tiling策略、接口开发等。|
|[算子调用示例](docs/README.md#算子调用示例)|介绍不同场景下调用本项目算子的方法，方便您快速在AI业务中应用。|

## 贡献指南

ops-nn项目欢迎广大开发者体验并参与贡献，在参与社区贡献之前。请参见[cann-community](https://gitcode.com/cann/community)了解行为准则，进行CLA协议签署，以及参与源码仓贡献的详细流程。

开发者准备本地代码与提交PR时需要重点关注如下几点：

1. 提交PR时，请按照PR模板仔细填写本次PR的业务背景、目的、方案等信息。
2. 若您的修改不是简单的bug修复，而是涉及到新增特性、新增接口、新增配置参数或者修改代码流程等，请务必先通过Issue进行方案讨论，以避免您的代码被拒绝合入。若您不确定本次修改是否可被归为“简单的bug修复”，亦可通过提交Issue进行方案讨论。


## 许可证
[CANN Open Software License Agreement Version 1.0](LICENSE)


