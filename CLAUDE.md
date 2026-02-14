# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

ops-nn 是华为 CANN (Compute Architecture for Neural Networks) 的高阶神经网络算子库，为昇腾 AI 处理器提供高性能算子实现。项目使用 C++17 和 Ascend C 语言开发，配套 CANN 8.5.0 版本。

## 常用命令

### 编译算子包
```bash
# 编译指定算子（以 ascend910b 芯片为例）
bash build.sh --pkg --soc=ascend910b --ops=add_example -j16

# 编译库文件
bash build.sh --ophost      # 编译 ophost 库
bash build.sh --opapi       # 编译 opapi 库
bash build.sh --onnxplugin  # 编译 ONNX 插件
```

### 安装和运行
```bash
# 安装编译好的算子包
./build_out/cann-ops-nn-*linux*.run

# 配置环境变量
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib:${LD_LIBRARY_PATH}

# 运行算子示例
bash build.sh --run_example add_example eager cust --vendor_name=custom
```

### 测试
```bash
# 运行所有单元测试
bash build.sh -u

# 运行特定库的测试
bash build.sh --ophost -u
```

### 支持的芯片架构
- ascend310p, ascend310b, ascend910, ascend910b, ascend910_93, ascend950
- ascend031, ascend035, kirinx90

## 代码架构

### 系统分层

ops-nn 采用分层架构，从上到下依次为：

```
应用层 (Application)
    ↓
API层 (op_api/) - ACLNN API 接口实现
    ↓
Host层 (op_host/) - 算子定义、Tiling、InferShape
    ↓
Kernel层 (op_kernel/) - AI Core 端计算逻辑
    ↓
硬件层 (Hardware) - Ascend AI Core
```

### 算子目录结构

每个标准算子包含四个核心组件：

```
${op_class}/${op_type}/
├── op_host/              # 主机端代码
│   ├── ${op_type}_def.cpp       # 算子信息库
│   ├── ${op_type}_tiling.cpp    # Tiling 实现
│   ├── ${op_type}_infershape.cpp # 形状推断
│   ├── config/                 # 芯片配置目录
│   │   └── ascend950/         # ascend950 芯片配置（芯片隔离）
│   │       ├── ${op_type}_binary.json      # 二进制配置
│   │       └── ${op_type}_simplified_key.ini  # simplified key 配置
│   └── op_api/            # ACLNN API 接口（可选）
├── op_kernel/             # AI Core 端代码
│   ├── ${op_type}.cpp             # Kernel 入口文件
│   └── arch35/             # 架构特定实现
│       ├── ${op_type}_dag.h         # DAG 计算图
│       ├── ${op_type}_tiling_data.h  # Tiling 数据结构
│       └── ${op_type}_tiling_key.h  # Tiling 策略 key
├── op_graph/              # 算子图引擎
│   └── ${op_type}_proto.h # 算子原型定义
├── examples/              # 使用示例（当 op_api 存在时）
├── tests/                 # 测试文件
│   └── ut/
├── docs/                  # 算子文档（可选）
├── README.md
└── CMakeLists.txt
```

### 算子分类目录

- **activation/**: 激活函数（ReLU, Gelu, SwiGLU 等）
- **matmul/**: 矩阵乘法（支持稀疏量化）
- **conv/**: 卷积算子
- **pooling/**: 池化算子
- **norm/**: 归一化算子
- **loss/**: 损失函数
- **control/**: 控制流算子
- **index/**: 索引操作
- **quant/**: 量化算子
- **rnn/**: 循环神经网络算子
- **optim/**: 优化器算子（Adam, FTRL, Adagrad 等，使用 atvoss 模板）

### 关键基础设施目录

- **common/**: 公共头文件和工具
- **cmake/**: CMake 配置文件
- **scripts/**: 构建和工具脚本
- **tests/**: 测试框架
- **experimental/**: 自定义算子存放目录
- **examples/**: 端到端示例（如 add_example）

## 算子实现机制

### 算子信息库

`${op_type}_def.cpp` 又被称为**算子的信息库**。

**作用**：在特定芯片上配置算子支持的输入、输出以及其他特性，并使用 `OP_ADD` 将算子配置注册给对应芯片。

**主要功能**：
1. 为不同芯片配置算子支持的数据类型组合
2. 为不同芯片配置算子支持的输入输出形状组合
3. 通过 `OP_ADD` 宏将配置注册到特定芯片平台

### 算子原型

使用 `REG_OP` 宏进行注册，包含了算子的输入、输出、属性定义，以及对应参数的注释说明

### InferShape 机制

`${op_type}_infershape.cpp` 实现了对原型中定义的输出的 shape 推导。

**InferShape 的作用**：
- 对 `*_proto.h` 里定义的输出进行 shape 推导
- 确定每个输出张量的形状信息

**Elementwise 算子的 InferShape**：
- 对于 Elementwise 计算模式的优化器算子，一般直接将"与输出同名的输入张量的 shape"赋值给"输出张量的 shape"
- 例如：`apply_momentum` 的输出 `var` 与输入 `var` 同名，因此将输入 `var` 的 shape 赋给输出 `var`

**工具函数的使用**：
- 工具函数 `Ops::Base::InferShape4Elewise(context)` 恰好实现了上述功能
- 该函数会自动查找与输出同名的输入，并将其 shape 赋值给输出
- 因此，对于 Elementwise 模式的优化器算子，可以直接调用此工具函数简化实现

**示例**：
```cpp
// apply_momentum_infershape.cpp
#include "op_host/infershape_elewise_util.h"

static ge::graphStatus InferShapeForApplyMomentum(gert::InferShapeContext* context)
{
    OP_LOGD(context, "InferShapeForApplyMomentum begin.");
    ge::graphStatus ret = ge::GRAPH_FAILED;
    ret = Ops::Base::InferShape4Elewise(context);  // 使用工具函数
    OP_CHECK_IF(ret == ge::GRAPH_FAILED,
                OP_LOGE(context, "InferShapeForApplyMomentum failed."),
                return ge::GRAPH_FAILED);
    OP_LOGD(context, "InferShapeForApplyMomentum end");
    return ret;
}
```

### Host 侧工具函数

opbase 代码仓提供了通用的 Host 侧工具函数，位于 `/home/code/opbase/pkg_inc/op_common/op_host/` 和 `/home/code/opbase/src/op_common/op_host/` 目录。

**目录结构**：
```
pkg_inc/op_common/op_host/       # 头文件
├── infershape_elewise_util.h    # InferShape4Elewise 工具函数声明
├── infershape_broadcast_util.h # Broadcast InferShape 工具函数声明
├── infershape_reduce_util.h    # Reduce InferShape 工具函数声明
└── tiling_register.h           # Tiling 注册相关

src/op_common/op_host/         # 实现
├── infershape_elewise_util.cpp # InferShape4Elewise 实现
├── infershape_broadcast_util.cpp
├── infershape_reduce_util.cpp
└── util/                      # 工具函数实现
```

**主要工具函数**：

| 函数 | 头文件 | 功能 |
|------|--------|------|
| `InferShape4Elewise` | `infershape_elewise_util.h` | Elementwise 算子的 InferShape 工具函数 |
| `InferShape4Broadcast` | `infershape_broadcast_util.h` | Broadcast 算子的 InferShape 工具函数 |
| `InferShape4Reduce` | `infershape_reduce_util.h` | Reduce 算子的 InferShape 工具函数 |

**使用方式**：
```cpp
#include "op_host/infershape_elewise_util.h"
using namespace Ops::Base;
ret = InferShape4Elewise(context);
```

### Tiling 机制

Tiling 将大规模计算任务分解为适合硬件执行的小块，是性能优化的关键。

**芯片隔离机制**：
- **ascend950 芯片**：使用 arch35 架构，tiling 和 kernel 代码位于 `op_host/arch35/` 和 `op_kernel/arch35/` 目录
- **其他芯片**（ascend910b, ascend310p 等）：tiling 和 kernel 代码直接位于 `op_host/` 和 `op_kernel/` 目录

`*_tiling.cpp` 文件实现 Tiling 策略。主要有两种实现方式：

#### 1. atvoss 模式

使用 opbase 中定义的 atvoss 模板提供的 tiling 能力。

**特点**：
- tilingdata 结构体直接使用 atvoss 模板定义好的结构体（如 `EleBaseTilingDataV2`）
- 结构体内变量的数值由对应的 atvoss 模板（Elementwise 或 Broadcast）自动计算得到
- atvoss 模板定义的 tilingdata 结构体内**不包含 tilingkey**

**atvoss 模式的分类**：
- **ElementwiseSch**：元素级操作，调用 Elementwise 模板提供的能力完成 tilingdata 的计算
- **BroadcastSch**：广播操作，调用 Broadcast 模板提供的能力完成 tilingdata 的计算

**tilingkey 的处理**：
由于 tilingdata 结构体内不包含 tilingkey，算子开发者可以选择：
- 使用 **TilingKey 模板化**生成 tilingkey
- 或者 **自定义 tilingkey**

**示例**（使用 TilingKey 模板化）：
```cpp
// apply_momentum_tiling.cpp
// 调用 atvoss 模板的 DoTiling 方法
EleBaseTiling eleBaseTiling(tilingContext_);
ret = eleBaseTiling.DoTiling<ApplyMomentumDag<DTYPE_VAR>::OpDag>(tiling_->elewiseTiling);

// 如果使用 TilingKey 模板化，将模板化参数传入 GET_TPL_TILING_KEY 自动生成 tilingkey
tilingKey = GET_TPL_TILING_KEY(tiling_->elewiseTiling.scheMode, tiling_->useNesterov);
tilingContext_->SetTilingKey(tilingKey);

// 设置使用的核数（tilingdata 中包含 blockDim）
uint32_t numBlocks = static_cast<uint32_t>(tiling_->elewiseTiling.blockNum);
tilingContext_->SetBlockDim(numBlocks);
```

#### 2. Pipeline 模式

使用显式的 tiling 调度，手动管理内存的分配和计算。

**特点**：
- tilingdata 结构体的定义和计算需要**自行处理**
- 结构体内是否包含 tilingkey 由开发者**自行决定**
- 是否使用 TilingKey 模板化也由开发者**自行决定**

**实现要点**：
- 获取当前芯片版本的 UB 大小和核数
- 根据算子的计算公式和 UB 内存复用逻辑，计算 UB 内同时能够处理的元素个数
- 在确定 UB 内存放的元素个数后，计算需要多少次 UB 循环来计算所有元素，同时确定最后一次循环需要处理的元素个数
- 将以上得到的结果保存在 tilingdata 结构体内，传递至 kernel 侧

#### 3. 公共部分

无论是 atvoss 模式还是 Pipeline 模式，都有以下公共部分：

**tilingdata 结构体中都包含核数 blockDim**：
- atvoss 模式：由 atvoss 模板自动计算并填充到 `elewiseTiling.blockNum`
- Pipeline 模式：由开发者自行计算并填充

**均使用公共接口设置参数**：
```cpp
// 设置 tilingkey
context->SetTilingKey(tilingKey);
// 设置使用的核数
context->SetBlockDim(blockDim);
```

**工作空间设置**：

在某些算子计算过程中，由于系统实现约束，以及算子计算涉及多核同步、累加等操作无法在某个核内单块 UB 上处理的，需要将数据放在 GM（Global Memory）上实现，那么占用的这一部分 GM 即称为工作空间。

工作空间大小由两部分组成：
- **系统工作空间**（sysWorkspaceSize）：由于 CANN 系统的某些限制条件，必须分配的工作空间大小，应使用 `GetLibApiWorkSpaceSize()` 接口获取，**不应硬编码**
- **用户工作空间**（usrWorkspaceSize，又称为额外工作空间）：完全取决于算子计算逻辑，当算子设计文档中提到"需要使用 xxx 大小的工作空间"时，指的是这一部分工作空间

**标准写法**：
```cpp
// 获取系统工作空间大小（动态获取，不使用硬编码）
auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

// 设置用户工作空间大小（根据算子计算逻辑确定）
size_t usrSize = 0;  // 如果设计文档中未提及工作空间，则为 0

// 通过框架获取 workspace 的指针，GetWorkspaceSizes 入参为所需 workspace 的块数，当前限制使用一块
size_t* currentWorkspace = context->GetWorkspaceSizes(1);
currentWorkspace[0] = usrSize + sysWorkspaceSize;
```

**重要说明**：
- ❌ 错误做法：`const size_t SYS_WORKSPACE = 16777216;`（硬编码）
- ✅ 正确做法：使用 `GetLibApiWorkSpaceSize()` 接口动态获取
- 如果设计文档中未体现工作空间要求，用户工作空间大小设为 0

### TilingKey 模板化

TilingKey 模板化是一种通过模板参数区分不同实现分支的技术，**并非 atvoss 模式或 Pipeline 模式专有**，两种模式都可以使用。

**作用**：
- 通过定义模板参数，可以在编译期生成不同的 kernel 实例
- 在运行时根据不同的条件（如数据类型、计算模式等）选择对应的 kernel 实例
- 实现代码复用，避免为每种情况单独编写 kernel

**实现步骤**：

**步骤 1：定义 TilingKey 模板化参数**

在 `*_tiling_key.h` 文件中定义模板参数。

**示例**（apply_momentum）：
```cpp
// apply_momentum_tiling_key.h
#define TILING_KEY_SEL_0 0
#define TILING_KEY_SEL_1 1
#define BIT_WIDTH 1

ASCENDC_TPL_ARGS_DECL(ApplyMomentum,
    ASCENDC_TPL_UINT_DECL(schMode, BIT_WIDTH, ASCENDC_TPL_UI_LIST, TILING_KEY_SEL_0, TILING_KEY_SEL_1),
    ASCENDC_TPL_UINT_DECL(useNesterov, BIT_WIDTH, ASCENDC_TPL_UI_LIST, TILING_KEY_SEL_0, TILING_KEY_SEL_1)
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, TILING_KEY_SEL_0, TILING_KEY_SEL_1),
        ASCENDC_TPL_UINT_SELECT(useNesterov, ASCENDC_TPL_UI_LIST, TILING_KEY_SEL_0, TILING_KEY_SEL_1)
    )
);
```

**步骤 2：在 Tiling 侧传入模板化参数生成 TilingKey**

在 Tiling 侧调用 `GET_TPL_TILING_KEY` 时传入模板化参数，自动生成 tilingkey。

**示例**（apply_momentum）：
```cpp
// apply_momentum_tiling.cpp - SetTilingData()
// 将模板化参数传入 GET_TPL_TILING_KEY，自动生成 tilingkey
tilingKey = GET_TPL_TILING_KEY(tiling_->elewiseTiling.scheMode, tiling_->useNesterov);
tilingContext_->SetTilingKey(tilingKey);
```

**步骤 3：在 Kernel 侧使用模板参数作为函数模板参数**

将模板化参数作为 kernel 入口函数的模板参数，使用 `if constexpr` 判断执行分支。

**示例**（apply_momentum）：
```cpp
// apply_momentum_apt.cpp
// 模板参数作为函数模板参数
template <uint64_t schMode, uint64_t useNesterov>
__global__ __aicore__ void apply_momentum(...) {
    // 使用 if constexpr 根据模板参数判断执行分支
    if constexpr (static_cast<int>(useNesterov) == 0) {
        // 使用普通 momentum 算法
        ElementwiseSch<schMode, ApplyMomentumOp::ApplyMomentumDag<DTYPE_VAR>::OpDag> sch(...);
        sch.Process();
    } else if constexpr (static_cast<int>(useNesterov) == 1) {
        // 使用 nesterov momentum 算法
        ElementwiseSch<schMode, ApplyMomentumOp::ApplyNesterovMomentumDag<DTYPE_VAR>::OpDag> sch(...);
        sch.Process();
    }
}
```

**常用模板参数类型**：

| 模板参数 | 类型 | 说明 | 示例值 |
|---------|------|------|--------|
| `schMode` | `uint64_t` | 调度模式 | 0, 1 |
| `dataType` | `int32_t` | 数据类型 | 0 (float), 1 (float16), 2 (bfloat16) |
| `useNesterov` | `uint64_t` | 是否使用 Nesterov | 0 (false), 1 (true) |

**优势**：
- ✅ 编译期优化，性能更好
- ✅ 代码复用，减少重复代码
- ✅ 灵活性高，支持多种组合
- ✅ 类型安全，编译时检查

### Kernel 实现

Kernel 使用 Ascend C 语言编写，针对 AI Core 优化。

**精度提升原则**：

当算子计算过程需要提升精度时，应当将 float16 或 bfloat16 类型的输入在算子内部通过 cast 提升到 float32 类型计算，并在计算结束后转回 float16 或 bfloat16 类型输出。这种设计确保了数值稳定性，避免低精度类型在复杂计算中出现精度损失。

**典型场景**：
- 涉及多次连乘、幂运算等容易累积误差的计算
- 需要保证数值稳定性的优化器算子（如 FTRL、Adam 等）

**实现方式**：
- atvoss 模式：在 DAG 计算图中使用 `Vec::Cast` 节点进行类型转换
- Pipeline 模式：在 Kernel 代码中使用显式的类型转换函数

**芯片隔离机制**：
- **ascend950 芯片**：使用 arch35 架构，kernel 代码位于 `op_kernel/arch35/` 目录，包括 DAG 计算图、Tiling 数据结构、Tiling Key 等文件
- **其他芯片**（ascend910b, ascend310p 等）：kernel 代码直接位于 `op_kernel/` 目录

主要有两种实现模式：

1. **atvoss 模式**（如 relu）：使用 `atvoss/util/dag.h` 的图调度器，仅关注算子的计算公式，通过模板提供的 `Vec::Bind` 接口，按照计算公式定义计算图，不感知具体调度。
   ```cpp
   template <typename U, typename T>
   struct GraphRelu {
       using OpCopyIn = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
       using OpResult = Bind<Vec::Relu<T>, OpCopyIn>;
       // ...
   };
   ```

   **自定义计算节点（自定义 Op）**：

   atvoss 模式还支持一种独特的能力：**自定义计算节点**（Custom Op），允许开发者将原本计算图上的多个计算节点合并作为一个自定义的计算节点。

   **关键要点**：

   - **使用 `__CCE_AICORE__` 编译宏**：所有自定义 Op 代码必须在 `#ifdef __CCE_AICORE__` 保护下，确保只在 AI Core 端编译

   - **继承 Vec 操作基类**：自定义 Op 继承自 `Vec::ElemwiseUnaryOP`、`Vec::ElemwiseBinaryOP`、`Vec::ElemwiseTernaryOP` 等，指定输入输出数据类型

   - **使用 `LoadTensor` 加载数据**：通过 `MicroAPI::DataCopy` 和 `MicroAPI::UnPack/Cast` 实现数据加载和类型转换

   - **使用 VF_CALL 调用微指令**：通过 `VF_CALL<CustomFuncName>(...)` 调用底层微指令函数，使用 ascend950 芯片的 regbase 编程能力和微指令 API (`AscendC::MicroAPI`)

   - **在 DAG 中绑定**：通过 `Bind` 将自定义 Op 绑定到计算图，与普通 Vec 操作一样使用

   **示例结构**（apply_momentum）：
   ```cpp
   // 定义自定义 Op，继承 Vec::ElemwiseTernaryOP
   template <typename U, typename T>
   struct CalcAccumOp : public Ops::Base::Vec::ElemwiseTernaryOP<T, U, U, U> {
       __aicore__ inline CalcAccumOp(...) {
           #ifdef __CCE_AICORE__
           // 使用 LoadTensor 加载数据
           LoadOneTensor<U, T>(regAccum, accumAddr, pregUp, sizePerRepeat);

           // 使用 MicroAPI 进行计算
           MicroAPI::Muls(regAccum, regAccum, momentumUp, pregUp);
           MicroAPI::Add(regGrad, regAccum, regGrad, pregUp);

           // 使用 VF_CALL 调用微指令函数
           VF_CALL<CalcAccum<U, T>>(accumAddr, gradAddr, accumResAddr, momentumUp, ...);
           #endif
       }
   };

   // 在 DAG 中使用自定义 Op
   using OpAccumNew = Bind<CalcAccumOp<U, T>, OpCopyInAccum, OpCopyInGrad, Placeholder::In4<U, Placeholder::ScalarAttr<true>>>;
   ```

   **关键技术点**：
   - **编译宏**：`__CCE_AICORE__` - AI Core 端编译控制
   - **数据加载**：`LoadTensor` - 通过 MicroAPI 实现数据加载和类型转换
   - **微指令调用**：`VF_CALL` - 调用底层微指令函数
   - **regbase 编程**：使用 `AscendC::MicroAPI` 命名空间下的接口
   - **物理地址**：通过 `GetPhyAddr()` 获取 Local Tensor 的物理地址

2. **Pipeline 模式**（如 add_example）：使用显式的 pipeline 调度，手动管理数据搬运和计算，搬运和计算之间使用 `Queue` 能力控制调度和同步
   ```cpp
   __aicore__ inline void Compute(int32_t progress) {
       AscendC::LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
       AscendC::LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
       AscendC::LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();
       AscendC::Add(zLocal, xLocal, yLocal, tileLength_);
   };
   ```

### 算子二进制

`${op_type}_binary.json` 文件配置了该算子对外发布的可执行文件，又称为**二进制**或**二进制 kernel**。

**bin_filename**：表示该算子对外发布的二进制的名称，格式为 `${op_type}_32位随机字符串`，其中随机字符串包含数字 0-9 和小写字母。

**发布规则**：
- 该文件中包含几个 `bin_filename`，即表示对外发布几个二进制 kernel
- 当 `${op_type}_simplified_key.ini` 配置为 0 时，一般按照算子支持的输入 dtype 组合发布二进制

**示例**：以 `apply_ftrl` 算子为例
- 该算子支持三种输入 dtype 组合：
  1. 所有输入均为 float32
  2. 所有输入均为 float16
  3. 所有输入均为 bfloat16
- 因此该算子发布了三个二进制 kernel，对应三个 `bin_filename`

### atvoss 模板算子

`/optim` 目录下的优化器算子大多使用 atvoss 模板实现，分为两类：

#### atvoss 模板目录结构

atvoss 模板代码位于外部 **opbase** 代码仓（`/home/code/opbase`），在算子实现时通过 `#include` 引用。

**pkg_inc/op_common/atvoss/** - 头文件目录：
```
atvoss/
├── broadcast/                    # Broadcast 模板（支持广播的操作）
│   ├── broadcast_base_struct.h   # Broadcast 基础数据结构
│   ├── broadcast_sch.h           # BroadcastSch 调度器
│   ├── broadcast_sch_base.h      # BroadcastSch 基类
│   ├── broadcast_tiling.h        # Broadcast Tiling 实现
│   └── ...
├── elewise/                      # Elementwise 模板（元素级操作）
│   ├── elewise_base_struct.h     # Elementwise 基础数据结构
│   ├── elewise_sch.h             # ElementwiseSch 调度器
│   ├── elewise_tiling.h          # Elementwise Tiling 实现
│   └── ...
├── reduce/                       # Reduce 模板（归约操作）
│   ├── reduce_operator.h         # Reduce 操作定义
│   ├── reduce_sch.h              # ReduceSch 调度器
│   ├── reduce_tiling.h           # Reduce Tiling 实现
│   └── ...
└── util/                         # 工具类（DAG 计算图相关）
    ├── dag.h                     # DAG 计算图定义（Bind 模板等）
    ├── vec.h                     # Vec 命名空间（各种操作类）
    ├── placeholder.h             # Placeholder 占位符定义
    ├── elems.h                   # Elems 容器定义
    └── ...
```

#### Elementwise 模板

用于元素级操作，如 `apply_ftrl`, `apply_adagrad_d`, `apply_gradient_descent`

**特点**：
- tiling侧仅实现与算法强相关的类型、形状校验，属性获取等逻辑，具体的UB切分交由 `eleBaseTiling.DoTiling` 实现，同时需要将Dag计算图作为模板参数传入 `eleBaseTiling.DoTiling`
- TilingData结构体直接使用 `EleBaseTilingDataV2` 结构
- 使用 `atvoss/elewise/elewise_sch.h` 中的 `ElementwiseSch`
- Dag图将参数类型作为模板参数传入，算子的输入和输出使用占位符 `Placeholder` 表示。  `Placeholder::Out0<U>`
- Dag图中使用 `using OpXXXX = Bind<option>;` 定义计算过程，其中 `OpXXXX` 表示该节点的名称，`option` 表示该节点对应的计算逻辑
- 张量输入使用 `Vec::CopyIn<U>` ，占位符使用`Placeholder::InX<U>` ，标量输入使用 `Vec::Duplicate<U>` ，占位符使用 `Placeholder::InX<U, Placeholder::ScalarAttr<true>>` 。其中 `U` 为该入参   的类型， `X` 为该参数在实际入参列表中的索引
- 输出使用 `Vec::CopyOut<U>` ，如果为张量，则占位符使用`Placeholder::OutX<U>` ，一般Elementwise模板的输出不为标量。其中 `U` 为该输出参数的类型， `X` 为该参数在实际出参列表中的索引
- 计算过程使用 `Vec::Calculate` ，其中 `Calculate` 为实际计算操作，根据算子的计算公式选择
- **注释组织**：建议在 DAG 计算图中使用注释将计算节点按计算公式的逻辑分组，提高代码可读性和可维护性


**示例结构**：
```cpp
ElementwiseSch<schMode, ApplyFtrlDag<DTYPE_VAR>::OpDag> sch(&(tilingData.elewiseTiling), &pipe);
sch.Init(var, accum, linear, grad, lr, l1, l2, lr_power, var_out, accum, linear);
```

**sch.Init 参数说明**：
- `sch.Init` 函数实现内存初始化功能，需要与 DAG 计算图中的输入、输出个数一一对应
- 对于被隐式更新的参数（如非D实现中的 accum 和 linear），需要同时作为输入和输出参数传入 `sch.Init`，表示同地址更新

#### Broadcast 模板

用于需要广播的操作，如 `adam_apply_one`, `adam_apply_one_with_decay`, `adam_apply_one_with_decay_assign`

**特点**：
- 使用 `atvoss/broadcast/broadcast_sch.h` 中的 `BroadcastSch`
- 所有输入使用 `Vec::CopyInBrc` 支持广播
- Tiling 直接通过参数传递，无需单独结构

#### 接口使用方式

atvoss 模板提供的接口主要通过 `Bind` 宏和 `Vec` 命名空间中的操作来组合计算图。

**基本用法**：
```cpp
using OpXXXX = Bind<Vec::Operation<DataType>, InputNode>;
```
其中 `Operation` 是具体的计算操作（如 `Add`, `Mul`, `Cast` 等），`InputNode` 是输入节点（通常是通过 `Bind` 链接的前一个操作或占位符）。

**实现机制**：

`vec.h` 中定义的 `Vec` 命名空间下的各种操作类（如 `Vec::Add<T>`, `Vec::Mul<T>` 等），其内部实际调用了 `AscendC` 命名空间对应的操作接口。`Vec` 命名空间是对 `AscendC` 原生接口的封装，使其能够在 DAG 计算图中通过 `Bind` 宏进行组合。

**经验积累**：每次探索新的 Vec 接口时，将搜索到的接口约束补充到常用接口部分，为后续开发积累经验。

**接口查找方法**：

当需要使用特定操作但不确定是否存在于 `Vec` 命名空间时，可以：
1. 查看 opbase 仓库中的 `atvoss/util/vec.h` 文件，其中定义了所有可用的接口
2. 参考 ops-nn 项目中其他算子的调用方式来使用接口
3. 当使用新的 Vec 操作时，在 vec.h 中查找到对应接口后，应在网页上自行查找该接口对应的 AscendC 命名空间下接口的使用方式及约束
4. 如果发现该接口存在精度、约束或其他潜在问题（如 Reciprocal 的精度不满足要求），需要询问用户以确定最终实现方案

**示例**：通过查看 `vec.h` 发现 `Vec::Reciprocal<T>` 接口，用于计算倒数。但经查阅 AscendC 文档发现：
- Reciprocal 对于 half/float 类型精度不满足要求（half 不满足双千分之一，float 不满足双万分之一）
- 如需高精度应使用 Div 接口替代
- 因此需要根据算子的精度要求询问用户使用哪种实现

**常用接口**：
- **张量输入**：`Vec::CopyIn<U>` - 从 Global Memory 复制张量数据到 Local Memory
- **标量输入**：`Vec::Duplicate<U>` - 将标量值广播为张量
  - ⚠️ **重要**：`Vec::Duplicate` 在 DAG 图中不仅用于输入，还会将标量**转换为张量节点**。后续通过 `Bind` 组合的节点会继承这个张量属性
  - 示例：`OpCopyInL1 = Bind<Vec::Duplicate<U>, Placeholder::In5>>` 的输出是张量节点，后续 `OpL1Cast = Bind<Vec::Cast<T, U, 0>, OpCopyInL1>` 也是张量节点
  - **经验**：选择 `Vec::Mul<T>` 还是 `Vec::Muls<T>` 时，需要追踪节点类型，而非原始输入类型
- **输出**：`Vec::CopyOut<U>` - 将计算结果从 Local Memory 复制回 Global Memory
- **类型转换**：`Bind<Vec::Cast<T, U, mode>, Op>` - 将 `U` 类型的节点转换为 `T` 类型
  - `mode` 参数：转换模式（0 表示默认模式）
  - 用途：统一计算过程中的数据类型，例如将输入的 `U` 类型转换为计算所需的 `T` 类型
- **张量算术运算**：`Vec::Add<T>`, `Vec::Mul<T>`, `Vec::Sub<T>`, `Vec::Div<T>` - 对两个张量进行加减乘除运算
  - **高精度除法**：`Vec::DivHighPrecision<T>` - 使用 `DIFF_COMPENSATION` 算法的高精度除法，适用于对精度要求更高的除法场景
- **倒数运算**：`Vec::Reciprocal<T>` - 计算张量的倒数（1/x）
  - ⚠️ **精度约束**：half 类型不满足双千分之一精度，float 类型不满足双万分之一精度
  - **高精度场景**：应使用 `Vec::Divs<T>` 实现 `标量/x`，精度更高
  - **低精度场景**：可使用 `Vec::Reciprocal<T>`，性能更好但精度较低
- **标量算术运算**：`Vec::Muls<T>`, `Vec::Adds<T>`, `Vec::Divs<T>`, `Vec::Subs<T>` - 支持张量-标量、标量-张量、标量-标量等多种组合运算
  - 通过接口重载支持不同参数顺序，自动处理标量广播
  - 示例：`Bind<Vec::Muls<T>, OpL1Cast, OpTensor>` 表示 `l1 * 张量`，`Bind<Vec::Muls<T>, OpTensor, OpL1Cast>` 表示 `张量 * l1`
- **幂运算**：`Vec::Power<T>` - 计算张量的幂（乘方）
- **绝对值**：`Vec::Abs<T>` - 计算张量的绝对值
- **比较运算**：`Vec::Compare<CompareType, T>` - 比较两个张量
  - `CompareType`: 比较模式（如 `COMPARE_MODE_LT` 小于, `COMPARE_MODE_GT` 大于）
- **选择运算**：`Vec::Select<SelectType, T>` - 根据条件选择两个输入之一
  - `SelectType`: 选择模式（如 `SELECT_MODE_T_S` 三元选择符）
- **常量生成**：`MAKE_CONST(T, value)` - 创建常量节点

**占位符使用**：
- 输入占位符：`Placeholder::InX<U>` 或 `Placeholder::InX<U, Placeholder::ScalarAttr<true>>`
- 输出占位符：`Placeholder::OutX<U>`

**示例结构**：
```cpp
using OpDag = AdamApplyOneOp::AdamApplyOneCompute<bfloat16_t, float>::OpDag;
BroadcastSch<schMode, OpDag> sch(tiling);
sch.Process(input0, input1, ..., output0, output1, output2);
```

### 优化器算子目录结构

```
optim/
├── adam_apply_one/
├── adam_apply_one_with_decay/
├── adam_apply_one_with_decay_assign/
├── apply_adagrad_d/
├── apply_adam_d/
├── apply_adam_w/
├── apply_adam_w_quant/
├── apply_adam_w_v2/
├── apply_ftrl/              # 重点算子
├── apply_fused_ema_adam/
├── apply_gradient_descent/
└── advance_step/
```

每个 atvoss 模板算子结构（标准模式，参考 apply_momentum）：
```
${op_type}/
├── op_host/
│   ├── ${op_type}_def.cpp
│   ├── ${op_type}_infershape.cpp    # 使用 Ops::Base::InferShape4Elewise 工具函数
│   ├── arch35/                       # ascend950芯片的tiling实现（芯片隔离）
│   │   ├── ${op_type}_tiling.h
│   │   └── ${op_type}_tiling.cpp    # 使用 atvoss 的 EleBaseTiling
│   ├── CMakeLists.txt               # 指定 TILING_DIR 为 arch35
│   └── config/
├── op_kernel/
│   ├── ${op_type}_apt.cpp           # Kernel 入口
│   └── arch35/
│       ├── ${op_type}_dag.h         # DAG 计算图描述
│       ├── ${op_type}_tiling_key.h  # Tiling 策略 key
│       └── ${op_type}_tiling_data.h # Tiling 数据结构
├── op_graph/
│   ├── ${op_type}_proto.h           # 算子原型
│   └── CMakeLists.txt
├── tests/
│   └── ut/
├── examples/ (部分算子有)
├── README.md
└── CMakeLists.txt
```

**重要说明**：
- **tiling 文件位置**：对于 ascend950 芯片，tiling 文件位于 `op_host/arch35/` 子目录，而不是直接在 `op_host/` 目录
- **InferShape 工具函数**：使用 `Ops::Base::InferShape4Elewise(context)` 简化实现
- **CMakeLists.txt 配置**：op_host/CMakeLists.txt 中需要明确指定 `TILING_DIR`

### 算子图引擎

`op_graph/` 目录定义算子在图执行模式下的行为，通过 `*_proto.h` 定义算子原型；通过 fusion_pass 支持算子融合优化。

## 调试和性能分析

### 调试工具

- **printf**: 在 Kernel 中打印标量数据
  ```cpp
  AscendC::PRINTF("Tiling blockLength is %llu\n", blockLength_);
  ```

- **DumpTensor**: Dump 指定 Tensor 内容
  ```cpp
  DumpTensor(zLocal, 0, 128);
  ```

### 性能分析

- **msprof**: 采集算子性能数据
  ```bash
  cd build/
  msprof --application="./test_aclnn_add_example"
  ```

- **CANN Simulator**: 仿真环境调试，支持无硬件场景开发

## 开发流程

### 标准开发流程

#### 1. 开发代码

README 作为设计文档，职责是明确算子的独特需求和设计决策，而不是重复框架性知识。

在新分支的对应目录下创建算子的目录结构，并生成 README。设计要点需要：
- 参考知识库中的算子实现机制
- 参考 README 中的设计要求和约束
- 遵循项目代码规范

**创建算子目录**：

使用 mkdir 手动创建算子目录结构：

```bash
# 创建基础目录结构
mkdir -p ${op_class}/${op_name}/{op_host,op_kernel,op_graph,tests/ut}

# 创建芯片配置目录（以 ascend950 为例）
mkdir -p ${op_class}/${op_name}/op_host/config/ascend950
mkdir -p ${op_class}/${op_name}/op_kernel/arch35
```

**示例**：创建 optim/apply_ftrl_v2 算子目录
```bash
mkdir -p optim/apply_ftrl_v2/{op_host,op_kernel,op_graph,tests/ut}
mkdir -p optim/apply_ftrl_v2/op_host/config/ascend950
mkdir -p optim/apply_ftrl_v2/op_kernel/arch35
```

**开发流程**：
1. 查看标准算子实现作为参考（优化器算子优先参考 apply_momentum 算子）
2. 创建算子目录结构（参考知识库中的算子目录结构）
3. 编写算子原型（op_graph/xxx_proto.h）：参考 canndev 中的原型定义
4. 编写信息库（op_host/xxx_def.cpp）：配置芯片支持的数据类型和输入输出
5. 编写 InferShape（op_host/xxx_infershape.cpp）：对于 Elementwise 算子，将输出 shape 设为与输出同名的输入 shape
6. 编写 Tiling（op_host/arch35/xxx_tiling.cpp 和 xxx_tiling.h）
7. 编写 Kernel 入口（op_kernel/xxx_apt.cpp）
8. 创建配置文件（op_host/config/ascend950/）：
   - xxx_binary.json：配置算子发布的二进制 kernel
   - xxx_simplified_key.ini：配置 simplified key 模式
9. **注册算子到 ascendc_config.json**：在 `scripts/kernel/binary_config/ascendc_config.json` 中添加算子配置
10. **编写 CMakeLists.txt**：参考相同目录结构的已有算子的 CMakeLists.txt 实现
11. 编写测试和示例（可选）

**注册算子到 ascendc_config.json**：

算子开发完成后，需要在 `scripts/kernel/binary_config/ascendc_config.json` 文件中注册算子配置，以便编译系统能够正确识别和编译该算子。

**配置示例**（参考 apply_momentum 和 apply_ftrl）：
```json
{
  "name": "ApplyFtrlV2",
  "compute_units": ["ascend950"],
  "auto_sync": false,
  "compile_options": {
    "ascend950": [
      "--cce-simd-vf-fusion=true",
      "-mllvm -cce-aicore-dcci-before-kernel-end=true"
    ]
  }
}
```

**配置字段说明**：
- `name`：算子名称，必须与 `*_proto.h` 中注册的算子名称一致（如 `ApplyFtrlV2`）
- `compute_units`：支持的芯片列表，ascend950 芯片使用 `["ascend950"]`
- `auto_sync`：是否自动同步，优化器算子一般设置为 `false`
- `compile_options`：编译选项
  - `--cce-simd-vf-fusion=true`：启用 SIMD 向量融合优化
  - `-mllvm -cce-aicore-dcci-before-kernel-end=true`：启用内核结束前的 DCCI 优化

**添加位置**：
- 按字母顺序添加，在 `ApplyFtrl` 后面，`ApplyTopKTopPWithSorted` 前面
- 保持 JSON 格式正确，注意逗号和括号

**CMakeLists.txt 开发要点**：

- **主 CMakeLists.txt** (${op_type}/CMakeLists.txt)：使用标准模板，自动遍历包含 CMakeLists.txt 的子目录
  ```cmake
  message(STATUS "=== Debug: start ops.optim.${op_type}.CMakeLists.txt ")
  file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
  if(NOT ENABLE_TEST AND NOT BENCHMARK)
      list(REMOVE_ITEM CURRENT_DIRS tests)
  endif()
  foreach(SUB_DIR ${CURRENT_DIRS})
      if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
          add_subdirectory(${SUB_DIR})
      endif()
  endforeach()
  ```

- **op_host/CMakeLists.txt**：注册 Host 侧源文件到编译系统
  ```cmake
  message(STATUS "=== Debug: start ops.optim.${op_type}.op_host.CMakeLists.txt ")
  add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE ${op_type} ACLNNTYPE aclnn_inner)
  ```

- **op_graph/CMakeLists.txt**：注册图引擎插件
  ```cmake
  message(STATUS "=== Debug: start ops.optim.${op_type}.op_graph.CMakeLists.txt ")
  add_graph_plugin_sources()
  ```

#### 2. 编译单算子验证

在完成代码开发后，编译单个算子以验证代码正确性：

```bash
# 使用 login shell 编译指定算子（以 ascend950 芯片为例），并监控编译状态
# 关键：使用 bash -l 确保环境变量被正确加载
docker exec -u root -w /home/code/ops-nn 400a181e514d bash -l -c "bash build.sh --jit --soc=ascend950 --ops=apply_ftrl_v2" 2>&1 | grep -E '\[SUCCESS\]|\[ERROR\]|\[FATAL\]|error:' | tail -50
```

**命令说明**：
- `-u root`：以 root 用户执行（避免权限问题）
- `-w /home/code/ops-nn`：指定工作目录
- `bash -l`：使用 login shell，确保 ~/.bashrc 中的环境变量被正确加载
- `--jit`：构建运行包但不包含 kernel bin，用于快速验证
- Docker 容器 ID：`400a181e514d`（预配置的开发环境）
- `grep -E '\[SUCCESS\]|\[ERROR\]|\[FATAL\]|error:'`：监控关键编译状态信息

**编译状态标志**：
- ✅ **编译成功**：`[SUCCESS] Build package success!`
- ❌ **编译失败**：`[ERROR]` 或 `[FATAL]` 或 `error:`

**编译验证要点**：
- 检查监控输出中的状态标志
- 编译成功后验证生成文件：`ls -lh /home/code/ops-nn/build_out/cann-ops-nn-custom-linux.x86_64.run`
- 如有编译错误，根据错误提示修改代码并重新编译

#### 3. 编译项目代码并验证

在验证单个算子可以成功编译后，下一步是编译整个项目代码并安装验证：

**步骤 1：编译整个项目代码**

```bash
# 在 docker 容器内编译整个项目（不指定 --ops 参数）
docker exec -u root -w /home/code/ops-nn 400a181e514d bash -l -c "bash build.sh --jit --soc=ascend950" 2>&1 | grep -E '\[SUCCESS\]|\[ERROR\]|\[FATAL\]|error:' | tail -50
```

**说明**：
- 不指定 `--ops` 参数，编译整个项目
- 期望输出：`[SUCCESS] Build package success!`

**步骤 2：安装生成的包**

```bash
# 在 docker 容器内安装项目包
docker exec -u root -w /home/code/ops-nn/build_out 400a181e514d bash -l -c "./cann-*-ops-nn-*.run --full --quiet --nox11 --install-path=/home/developer/Ascend"
```

**安装参数说明**：
- `--full`：完整安装
- `--quiet`：静默安装，减少输出
- `--nox11`：不安装 X11 依赖
- `--install-path=/home/developer/Ascend`：指定安装路径

**验证要点**：
- 编译成功：检查 `[SUCCESS]` 标志
- 安装成功：无错误信息输出
- 安装后路径：`/home/developer/Ascend/opp/vendors/custom_nn/op_api/lib`

### 优化器算子代码开发过程

**重要**：开发优化器算子时，**优先以标准算子（apply_momentum）为参考**，而非其他算子。标准算子提供了目录结构、代码风格、实现方式的最佳实践。

优化器算子推荐使用 atvoss 模板：

#### ElementwiseSch 算子（如 apply_momentum）
1. 定义 DAG 计算图在 `op_kernel/arch35/${op_type}_dag.h`
2. 创建 Tiling 结构 `op_kernel/arch35/${op_type}_tiling_data.h`
3. 设置模板参数 `op_kernel/arch35/${op_type}_tiling_key.h`
4. 创建 Tiling 头文件 `op_host/arch35/${op_type}_tiling.h`（注意：在 arch35 子目录）
5. 创建 Tiling 实现文件 `op_host/arch35/${op_type}_tiling.cpp`
6. 实现主 Kernel `op_kernel/${op_type}_apt.cpp` 调用 `ElementwiseSch`
7. Host 端使用 `EleBaseTiling` 进行 Tiling
8. **InferShape 使用工具函数** `Ops::Base::InferShape4Elewise(context)`
9. **op_host/CMakeLists.txt 指定 TILING_DIR** 为对应芯片目录（如 arch35）

#### Elementwise 模式 vs Broadcast 模式

**判断标准**：由算子的计算公式和输入形状支持决定

- **Elementwise 模式**：算子的输入仅支持标量和 shape 相同的张量
  - 例如：所有输入张量的 shape 必须完全一致，如 (10, 10)
  - 示例算子：`apply_ftrl`, `apply_adagrad_d`, `apply_gradient_descent`, `apply_ftrl_v2`

- **Broadcast 模式**：算子的输入张量支持可被 broadcast 的 shape
  - 例如：支持输入张量 shape 为 (10, 1) 和 (10, 10) 等可广播的组合
  - 示例算子：`adam_apply_one`, `adam_apply_one_with_decay`, `adam_apply_one_with_decay_assign`

**重要说明**：
1. Elementwise/Broadcast 模式与 D 实现/非D 实现是两个独立的维度，无直接关联。
2. **D实现与非D实现仅为开发过程中的通俗定义，并不是通用定义，不要在原型文件等对外接口中体现**。

#### BroadcastSch 算子（如 adam_apply_one）
1. 定义支持广播的 DAG 计算图
2. 直接使用 `BroadcastSch` 调度器
3. 输入数据使用 `Vec::CopyInBrc`
4. 不需要单独的 Tiling 数据结构

#### 优化器算子的原地更新设计

优化器算子一般为原地更新算子：原型定义中的输出 `var` 与输入 `var` 同名，表示输出与输入同地址。

当优化器算子的计算过程中有多个参数需要被更新时，算子区分为 **D 实现** 和 **非D 实现**：

**非D 实现**（如 `apply_ftrl`）：
- 算子名称不带 `_d` 后缀
- 原型 `*_proto.h` 中定义的输出仅包含 var
- Kernel 入口的 `*_apt.cpp` 文件中，入口函数入参仅包含一个输出，函数内命名为 `var_out` 用于与输入 `var` 区分
- 但在入口函数内部的 `sch.Init` 中要将其他需要更新的参数以原名作为入参传入，表示同地址更新
- Dag 计算图中使用 `CopyOut` 将对应参数搬出

**D 实现**（如 `apply_adagrad_d`）：
- 算子名称带 `_d` 后缀
- 原型 `*_proto.h` 中定义的输出包含所有需要更新的参数
- Kernel 入口的 `*_apt.cpp` 文件中，入口函数入参包含所有输出，函数内命名为 `*_out` 用于与输入区分
- 入口函数内部的 `sch.Init` 中将所有 `*_out` 参数作为入参传入，表示同地址更新
- Dag 计算图中使用 `CopyOut` 将对应参数搬出

#### 优化器算子的参数校验

优化器算子一般为 Elementwise 模板算子，在 tiling 侧调用 atvoss 模板实现 tilingdata 计算之前需要对标量入参和张量入参进行校验，具体校验方式参考 apply_momentum 算子的 tiling 部分

#### 优化器算子开发注意事项

**类名验证**：

在使用 atvoss 模板提供的类时，必须严格验证类名的正确性：

| 正确类名 | 错误类名 | 说明 |
|---------|---------|------|
| `ElewiseBaseTiling` | `EleBaseTiling` | Elementwise Base Tiling 的正确缩写 |
| `BroadcastBaseTiling` | `BrodBaseTiling` | Broadcast Base Tiling 的正确缩写 |

**常见错误原因**：
1. **命名混淆**：错误缩写导致类名不存在，如 `EleBaseTiling`（应该是 `ElewiseBaseTiling`）
2. **参考算子选择不当**：参考了非标准算子（如 apply_ftrl），而非标准参考算子 apply_momentum
3. **缺乏验证**：使用新类或接口时，没有验证其是否存在于对应的命名空间
4. **命名空间掩盖错误**：自定义命名空间可能掩盖类名错误，删除后才暴露问题

**开发规范**：
- ✅ **优先参考标准算子**：apply_momentum 是标准参考算子，应优先参考它而非其他算子
- ✅ **使用新接口前要验证**：在使用 atvoss 模板提供的类时，先检查其是否存在于 `Ops::Base` 命名空间
- ✅ **重构后全面检查**：删除冗余代码或命名空间后，必须对照标准算子进行全面验证
- ✅ **保持代码简洁**：不必要的自定义命名空间会增加出错风险和排查难度

**问题案例**（apply_ftrl_v2 开发过程）：
```
错误代码：EleBaseTiling eleBaseTiling(tilingContext_);
正确代码：ElewiseBaseTiling eleBaseTiling(tilingContext_);
问题原因：类名拼写错误，且在参考 apply_ftrl 算子时引入了不必要的自定义命名空间
解决方案：对照 apply_momentum 标准算子，删除冗余命名空间，修正类名
```

### 重点算子：apply_momentum（标准参考算子）

**apply_momentum** 是优化器算子的标准参考算子，使用完整的 Elementwise 模板体系。该算子的目录结构、代码风格、实现方式为新开发优化器算子提供了最佳实践参考（DAG 计算图除外）。

**算子特性**：
- 支持 Momentum 优化算法
- 输入：var, accum, lr, grad, momentum
- 输出：var
- 非D实现，accum 参数被隐式更新
- 支持多种数据类型：float, float16, bfloat16
- 支持属性：use_nesterov（可选 bool，默认 false）

**目录结构（标准模式）**：
```
apply_momentum/
├── CMakeLists.txt                    # 主配置文件
├── op_graph/
│   ├── CMakeLists.txt                # 图引擎插件配置
│   └── apply_momentum_proto.h        # 算子原型
├── op_host/
│   ├── CMakeLists.txt                # Host侧配置（指定TILING_DIR为arch35）
│   ├── apply_momentum_def.cpp        # 算子信息库
│   ├── apply_momentum_infershape.cpp # InferShape实现（使用工具函数）
│   ├── arch35/                       # ascend950芯片的tiling实现
│   │   ├── apply_momentum_tiling.h   # Tiling头文件
│   │   └── apply_momentum_tiling.cpp # Tiling实现
│   └── config/ascend950/
│       ├── apply_momentum_binary.json
│       └── apply_momentum_simplified_key.ini
└── op_kernel/
    ├── apply_momentum_apt.cpp        # Kernel入口
    └── arch35/
        ├── apply_momentum_dag.h      # DAG计算图
        ├── apply_momentum_tiling_data.h
        └── apply_momentum_tiling_key.h
```

**关键实现要点**：

1. **InferShape 使用工具函数**：
   ```cpp
   // apply_momentum_infershape.cpp
   #include "op_host/infershape_elewise_util.h"

   static ge::graphStatus InferShapeForApplyMomentum(gert::InferShapeContext* context)
   {
       ge::graphStatus ret = Ops::Base::InferShape4Elewise(context);
       // 该工具函数会自动查找与输出同名的输入，
       // 并将输入的shape赋值给输出，适用于Elementwise模式的优化器算子
       return ret;
   }
   ```
   这是优化器算子的标准实现方式，简化了代码。

2. **Tiling 文件位置**：
   - 对于 ascend950 芯片，tiling 文件位于 `op_host/arch35/` 目录
   - op_host/CMakeLists.txt 中需要指定 `TILING_DIR` 为 `arch35`
   - tiling 文件头文件中引用使用相对路径 `../../op_kernel/arch35/xxx.h`

3. **CMakeLists.txt 配置**：
   ```cmake
   # op_host/CMakeLists.txt
   set(SUPPORT_COMPUTE_UNIT "ascend950")
   set(SUPPORT_TILING_DIR "arch35")
   add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}
                       OPTYPE apply_momentum ACLNNTYPE aclnn_exclude
                       COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR}
                       DISABLE_IN_OPP TRUE)
   ```

4. **参数校验**：
   - 使用 map 定义张量索引列表和标量索引列表
   - 提供统一的形状和类型校验方法
   ```cpp
   const static std::map<int32_t, string> TENSOR_INDEX_LIST = {{1, "accum"}, {3, "grad"}};
   const static std::map<int32_t, string> SCALAR_INDEX_LIST = {{2, "lr"}, {4, "momentum"}};
   ```

5. **属性获取**：
   - 实现 `GetAttr()` 方法获取算子属性
   ```cpp
   ge::graphStatus ApplyMomentumRegbaseTiling::GetAttr() {
       auto attrs = tilingContext_->GetAttrs();
       OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, attrs);
       const bool* useNesterovAttr = attrs->GetAttrPointer<bool>(0);
       useNesterov_ = useNesterovAttr != nullptr ? *useNesterovAttr : false;
       return ge::GRAPH_SUCCESS;
   }
   ```

**为什么选择 apply_momentum 作为标准参考**：
- ✅ 目录结构清晰，符合芯片隔离规范
- ✅ 代码风格统一，格式规范
- ✅ 使用工具函数简化实现
- ✅ CMakeLists.txt 配置完整且标准
- ✅ 包含完整的参数校验和属性获取逻辑
- ✅ 为新算子开发提供了可复制的模板

### 模式支持

- **Eager 模式**: 立即执行
- **Graph 模式**: 图执行优化

## 依赖

- **CANN Toolkit**: 核心依赖，必须配套版本
- **Eigen**: 矩阵运算
- **nlohmann/json**: JSON 处理
- **abseil-cpp**: C++ 工具库

## 参考文档

- 快速入门：QUICKSTART.md
- 算子列表：docs/zh/op_list.md
- 开发指南：docs/zh/develop/aicore_develop_guide.md
- 调试指南：docs/zh/debug/op_debug_prof.md
- 环境部署：docs/zh/context/quick_install.md
- atvoss 模板相关：位于外部 opbase 目录，提供 elementwise 和 broadcast 模板能力
