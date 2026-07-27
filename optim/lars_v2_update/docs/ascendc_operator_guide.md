# Ascend C 算子开发入门指南 — 以 lars_v2_update 为例

> 本文档面向 Ascend C 算子开发初学者，以 `ops-nn/optim/lars_v2_update` 算子为完整案例，系统讲解算子的目录结构、每个文件的作用、关键 API、调用方式及运行时执行流程。

---

## 一、算子目录结构总览

```
lars_v2_update/
├── CMakeLists.txt                          # 算子编译入口（告诉构建系统怎么编译）
├── README.md                               # 算子文档（功能、参数、约束、调用方式）
│
├── op_graph/                               # 算子原型注册层（图引擎认识算子的"身份证"）
│   ├── CMakeLists.txt
│   ├── lars_v2_update_proto.h              # REG_OP 注册算子原型
│   └── fusion_pass/
│       └── .geikeep                        # 空占位文件（保留 fusion_pass 目录）
│
├── op_host/                                # Host 侧代码（运行在 CPU 上，负责编译期 + Tiling）
│   ├── lars_v2_update_def.cpp              # 算子定义（输入/输出/属性/芯片配置）
│   ├── lars_v2_update_infershape.cpp       # 形状推导（输出 shape/dtype 怎么从输入推出来）
│   ├── lars_v2_update_tiling.h             # Tiling 公共函数声明
│   ├── lars_v2_update_tiling.cpp           # Tiling 公共函数实现（切分逻辑）
│   └── arch35/                             # 芯片特定 Tiling（Ascend950 = arch35）
│       └── lars_v2_update_tiling_arch35.cpp # TilingFunc 入口（被 runtime 调用）
│
├── op_kernel/                              # Kernel 侧代码（运行在 NPU AI Core 上）
│   ├── CMakeLists.txt
│   └── arch35/                             # 芯片特定 Kernel
│       ├── lars_v2_update.cpp              # Kernel 入口函数（extern "C" __global__）
│       ├── lars_v2_update_kernel.h         # Kernel 核心类（Init/Process/ComputeCoeff）
│       ├── lars_v2_update_tiling_data.h    # TilingData 结构体定义（Host→Kernel 传参）
│       └── lars_v2_update_tiling_key.h     # TilingKey 模板参数定义
│
├── examples/                               # 调用示例
│   └── test_geir_lars_v2_update.cpp        # GE IR 图模式调用示例
│
└── tests/                                  # 单元测试
    ├── CMakeLists.txt
    └── ut/
        ├── CMakeLists.txt
        ├── test_lars_v2_update_tiling.cpp
        ├── test_lars_v2_update_branch4_tiling.cpp
        └── test_lars_v2_update_branch8_tiling.cpp
```

---

## 二、三层架构：算子的"三位一体"

Ascend C 算子由三层组成，对应三个目录：

```
┌─────────────────────────────────────────────────┐
│  op_graph/  原型注册层                            │  ← 算子的"身份证"
│  定义算子叫什么、有几个输入输出、什么类型            │
├─────────────────────────────────────────────────┤
│  op_host/   Host 层                               │  ← 算子的"大脑"
│  定义算子规格、形状推导、Tiling 切分策略            │
├─────────────────────────────────────────────────┤
│  op_kernel/ Kernel 层                             │  ← 算子的"肌肉"
│  在 NPU AI Core 上执行的实际计算逻辑               │
└─────────────────────────────────────────────────┘
```

### 各层职责

| 层 | 目录 | 运行位置 | 核心职责 |
|----|------|---------|---------|
| 原型注册 | `op_graph/` | CPU（编译期） | 声明算子存在，注册输入/输出/属性 |
| Host | `op_host/` | CPU（编译期 + 运行时） | 算子规格、形状推导、Tiling 切分 |
| Kernel | `op_kernel/` | NPU AI Core | 实际计算逻辑 |

---

## 三、逐文件详解

### 3.1 op_graph/lars_v2_update_proto.h — 算子原型

**作用**：向图引擎（GE）注册算子，让 GE 知道"世界上有一个叫 LarsV2Update 的算子"。

```cpp
REG_OP(LarsV2Update)                            // 注册算子，名字为大驼峰
    .INPUT(w, TensorType({DT_FLOAT, DT_FLOAT16}))   // 输入 w，支持 fp32/fp16
    .INPUT(g, TensorType({DT_FLOAT, DT_FLOAT16}))   // 输入 g
    .INPUT(w_square_sum, TensorType({DT_FLOAT}))     // 输入 w_square_sum，仅 fp32
    .INPUT(g_square_sum, TensorType({DT_FLOAT}))
    .INPUT(weight_decay, TensorType({DT_FLOAT}))
    .INPUT(learning_rate, TensorType({DT_FLOAT}))
    .OUTPUT(g_new, TensorType({DT_FLOAT, DT_FLOAT16}))  // 输出 g_new
    .ATTR(hyperpara, Float, 0.001)               // 属性 hyperpara，默认 0.001
    .ATTR(epsilon, Float, 0.00001)
    .ATTR(use_clip, Bool, false)
    .OP_END_FACTORY_REG(LarsV2Update)            // 注册结束
```

**关键 API**：

| API | 作用 |
|-----|------|
| `REG_OP(Name)` | 声明一个算子原型，Name 为大驼峰命名 |
| `.INPUT(name, type)` | 声明一个输入张量，指定名称和支持的数据类型 |
| `.OUTPUT(name, type)` | 声明一个输出张量 |
| `.ATTR(name, type, default)` | 声明一个属性，指定类型和默认值 |
| `.OP_END_FACTORY_REG(Name)` | 结束注册 |

> 这个文件被 `examples/test_geir_lars_v2_update.cpp` 的 `#include "../op_graph/lars_v2_update_proto.h"` 引用，使得示例代码能用 `op::LarsV2Update("name")` 构造算子节点。

---

### 3.2 op_host/lars_v2_update_def.cpp — 算子定义

**作用**：比 proto.h 更详细地定义算子规格——包括 dtype 组合约束、格式、芯片配置等。编译器根据这个文件生成算子信息库。

```cpp
class LarsV2Update : public OpDef {
public:
    explicit LarsV2Update(const char* name) : OpDef(name) {
        // 声明输入 w：必填，支持 fp32/fp16 两种 dtype 组合
        this->Input("w").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})  // 两种 dtype 组合
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});   // 对应的格式

        // ... 其他 5 个输入 ...

        // 声明输出 g_new
        this->Output("g_new").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});

        // 声明 3 个属性
        this->Attr("hyperpara").AttrType(OPTIONAL).Float(0.001f);
        this->Attr("epsilon").AttrType(OPTIONAL).Float(0.00001f);
        this->Attr("use_clip").AttrType(OPTIONAL).Bool(false);

        // AI Core 配置（针对 ascend950 芯片）
        OpAICoreConfig aiCoreConfig;
        aiCoreConfig.DynamicCompileStaticFlag(true)    // 支持动态编译转静态
            .DynamicRankSupportFlag(true)               // 支持动态 rank
            .DynamicShapeSupportFlag(true)              // 支持动态 shape
            .ExtendCfgInfo("opFile.value", "lars_v2_update");  // kernel 文件名
        this->AICore().AddConfig("ascend950", aiCoreConfig);
    }
};

OP_ADD(LarsV2Update);  // 将算子定义注册到全局
```

**关键 API**：

| API | 作用 |
|-----|------|
| `OpDef` | 算子定义基类，继承后定义算子规格 |
| `.ParamType(REQUIRED/OPTIONAL)` | 参数是否必填 |
| `.DataType({dt1, dt2})` | 支持的 dtype 组合（列表位置一一对应） |
| `.Format({fmt1, fmt2})` | 支持的格式 |
| `OpAICoreConfig` | AI Core 编译配置 |
| `.DynamicCompileStaticFlag(true)` | 支持动态编译转静态优化 |
| `.DynamicShapeSupportFlag(true)` | 支持动态 shape |
| `.DynamicRankSupportFlag(true)` | 支持动态 rank |
| `.ExtendCfgInfo("opFile.value", "xxx")` | **关键**：指定 kernel 入口文件名（不含 .cpp 后缀） |
| `AddConfig("ascend950", config)` | 为指定芯片添加配置 |
| `OP_ADD(ClassName)` | 将算子定义注册到全局 |

> **`opFile.value` 的含义**：runtime 根据 `"lars_v2_update"` 去找 `op_kernel/arch35/lars_v2_update.cpp` 编译出的 kernel 二进制。如果这个值写错，运行时会报"找不到 kernel"。

> **dtype 组合的含义**：`DataType({ge::DT_FLOAT, ge::DT_FLOAT16})` 表示支持两种组合。w 和 g 的 dtype 必须相同（同为 fp32 或同为 fp16），因为它们在同一个组合位置。

---

### 3.3 op_host/lars_v2_update_infershape.cpp — 形状推导

**作用**：告诉编译器"输出 g_new 的 shape 和 dtype 是什么"。在构图时，GE 会调用这个函数推导输出 shape，不需要真正执行算子。

```cpp
// 推导输出 shape：g_new.shape = w.shape
static ge::graphStatus InferShape4LarsV2Update(gert::InferShapeContext* context) {
    const gert::Shape* wShape = context->GetInputShape(0);   // 取第 0 个输入（w）的 shape
    gert::Shape* gNewShape = context->GetOutputShape(0);      // 取第 0 个输出的 shape
    if (wShape == nullptr || gNewShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *gNewShape = *wShape;  // 输出 shape = 输入 shape
    return ge::GRAPH_SUCCESS;
}

// 推导输出 dtype：g_new.dtype = w.dtype
static ge::graphStatus InferDataType4LarsV2Update(gert::InferDataTypeContext* context) {
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

// 注册推导函数
IMPL_OP_INFERSHAPE(LarsV2Update)
    .InferShape(InferShape4LarsV2Update)
    .InferDataType(InferDataType4LarsV2Update);
```

**关键 API**：

| API | 作用 |
|-----|------|
| `gert::InferShapeContext*` | 形状推导上下文 |
| `context->GetInputShape(i)` | 获取第 i 个输入的 shape |
| `context->GetOutputShape(i)` | 获取第 i 个输出的 shape（可写） |
| `gert::InferDataTypeContext*` | 数据类型推导上下文 |
| `context->GetInputDataType(i)` | 获取第 i 个输入的 dtype |
| `context->SetOutputDataType(i, dt)` | 设置第 i 个输出的 dtype |
| `IMPL_OP_INFERSHAPE(Name)` | 注册形状推导函数 |

---

### 3.4 op_host/lars_v2_update_tiling.h / .cpp — Tiling 公共逻辑

**作用**：Tiling 是 Ascend C 最核心的概念——把大数据切成小块，适配有限的片上存储（UB，Unified Buffer）。

```
全局内存 (GM/HBM, ~几十GB)
    │  Tiling 切分
    ▼
片上存储 (UB, ~192KB)  ← 一次只能放一小块数据
    │  计算
    ▼
写回 GM
```

**Tiling 公共函数**（在 `tiling.cpp` 中实现，声明在 `tiling.h`）：

| 函数 | 作用 |
|------|------|
| `PadAndSqueeze` | 将所有输入 shape 补齐到相同 rank，去掉全 1 的维度 |
| `CheckBroadcastShape` | 检查广播兼容性 |
| `ComputePerBufBytes` | 计算 UB 中每个 buffer 的字节数 = `(ubSize / 3) & ~31`（32B 对齐） |
| `ComputePerBufElems` | 元素数 = 字节数 / 4 |
| `FindSplitAxis` | 找到 UB 切分轴（从内到外找第一个放不下的轴） |
| `MultiCoreSplit` | 将 tile 分配到多个核 |
| `ChooseTilingKey` | 根据 rank 选 TilingKey（≤4→key4, ≤8→key8） |
| `ResolveAttrs` | 解析属性，带默认值 |
| `ComputeBranch4Tiling` | Branch-4 完整 Tiling 流程（rank≤4） |
| `ComputeBranch8Tiling` | Branch-8 完整 Tiling 流程（4<rank≤8） |

**关键数据结构**：

```cpp
// UB 切分结果
struct SplitResult {
    int64_t axis;       // UB 切分轴
    int64_t a_i;        // 内轴 tile 大小（元素数）
    int64_t a_o;        // 外轴 tile 数
    int64_t a_i_tail;   // 末块大小（元素数）
};

// 多核切分结果
struct MultiCoreResult {
    int64_t num_cores;    // 参与计算的核数
    int64_t total_tiles;  // tile 总数
    int64_t tiles_main;   // 每核主 tile 数
    int64_t cores_tail;   // 多处理一个 tile 的核数
};
```

---

### 3.5 op_host/arch35/lars_v2_update_tiling_arch35.cpp — TilingFunc 入口

**作用**：这是 **runtime 实际调用的 Tiling 函数**。当算子要执行时，GE 先调用这个函数计算 TilingData，然后把 TilingData 传给 kernel。

```cpp
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    OP_LOGI(context->GetNodeName(), "Enter LarsV2UpdateTilingFunc");

    // step 0: 获取平台信息（核数、UB 大小）
    auto platformInfo = context->GetPlatformInfo();
    platform_ascendc::PlatformAscendC plat(platformInfo);
    uint32_t coreNum = plat.GetCoreNumAiv();       // AIV 核数
    uint64_t ubSize = 0;
    plat.GetCoreMemSize(UB, ubSize);                // UB 大小

    // step 1: 收集 6 个输入的 shape + dtype + 属性
    // step 1b: PadAndSqueeze + CheckBroadcastShape
    // step 2: ChooseTilingKey(eff_rank) → key=4 or key=8
    // step 3: FindSplitAxis + MultiCoreSplit + ComputePerBufBytes
    // step 4: 填充 TilingData4 或 TilingData8，设置 key/blockDim/workspace

    // 根据 tilingKey 填充对应结构
    if (tilingKey == 8) {
        TilingData8* td = context->GetTilingData<TilingData8>();
        FillTilingData<8>(td, ...);
    } else {
        TilingData4* td = context->GetTilingData<TilingData4>();
        FillTilingData<4>(td, ...);
    }

    context->SetTilingKey(tilingKey);
    context->SetBlockDim(mc.num_cores);              // 设置核数
    size_t workspaceSize = 16 * 1024 * 1024;          // 16MB workspace
    context->SetWorkspaceSize(workspaceSize);
    return ge::GRAPH_SUCCESS;
}

// 注册 TilingFunc
IMPL_OP_OPTILING(LarsV2Update)
    .Tiling(TilingFunc);
```

**关键 API**：

| API | 作用 |
|-----|------|
| `gert::TilingContext*` | Tiling 上下文，包含输入信息和填充接口 |
| `context->GetPlatformInfo()` | 获取芯片平台信息 |
| `plat.GetCoreNumAiv()` | 获取 AIV（Vector）核数 |
| `plat.GetCoreMemSize(UB, ...)` | 获取 UB 存储大小 |
| `context->GetInputShape(i)` | 获取第 i 个输入的 shape |
| `context->GetInputTensor(i)` | 获取第 i 个输入的 Tensor（含 dtype） |
| `context->GetAttrs()` | 获取属性列表 |
| `context->GetTilingData<T>()` | 获取 TilingData 指针（向其中填数据） |
| `context->SetTilingKey(key)` | 设置 TilingKey（kernel 据此选分支） |
| `context->SetBlockDim(n)` | 设置 Block 维度（即使用几个核） |
| `context->SetWorkspaceSize(n)` | 设置 workspace 大小 |
| `IMPL_OP_OPTILING(Name).Tiling(func)` | 注册 TilingFunc |

---

### 3.6 op_kernel/arch35/lars_v2_update_tiling_data.h — TilingData 结构

**作用**：定义 Host→Kernel 的传参结构。TilingFunc 填充这个结构，Kernel 读取它。

```cpp
template <int64_t kRank>
struct LarsV2UpdateTilingData {
    SplitResult     split;            // UB 切分结果（轴、tile大小）
    MultiCoreResult multicore;        // 多核切分结果（核数、tile分配）
    int64_t         rank;             // 有效 rank
    int64_t         per_buf_bytes;    // 每个 buffer 的字节数
    int64_t         max_bro_shape[kRank];            // 广播后各维大小
    int64_t         num_inputs;       // = 6
    int64_t         num_outputs;      // = 1
    int64_t         input_shapes[6][kRank];          // 各输入补 1 后 shape
    int64_t         input_strides[6][kRank];         // 各输入 GM stride（broadcast 轴=0）
    int64_t         output_shapes[1][kRank];
    int64_t         output_strides[1][kRank];
    float    hyperpara;               // LARS eta，默认 0.001
    float    epsilon;                 // 防除零，默认 1e-5
    int64_t  use_clip;                // 0/1
};

using TilingData4 = LarsV2UpdateTilingData<4>;  // rank≤4 用
using TilingData8 = LarsV2UpdateTilingData<8>;  // rank>4 用
```

> **TilingData 的数据流向**：Host 的 TilingFunc 填充 → 序列化到 GM → Kernel 的入口函数反序列化读取。

---

### 3.7 op_kernel/arch35/lars_v2_update_tiling_key.h — TilingKey 模板

**作用**：定义 TilingKey 如何映射到 kernel 模板参数。TilingKey 是一个整数，告诉 kernel 该实例化哪个模板。

```cpp
ASCENDC_TPL_ARGS_DECL(LarsV2Update,
    ASCENDC_TPL_DATATYPE_DECL(D_T_W, C_DT_FLOAT, C_DT_FLOAT16, ...),  // 数据类型参数
    ASCENDC_TPL_UINT_DECL(RANK, 8, ASCENDC_TPL_UI_LIST, 2, 4, 8)      // rank 参数
);

ASCENDC_TPL_SEL(
    // D_T_W=FP32, RANK=4
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T_W, C_DT_FLOAT),
                         ASCENDC_TPL_UINT_SEL(RANK, ..., 4)),
    // D_T_W=FP32, RANK=8
    // D_T_W=FP16, RANK=4
    // D_T_W=FP16, RANK=8
);
```

> **TilingKey 的作用**：编译器根据 TilingKey 的组合（dtype × rank）预编译多份 kernel 二进制。运行时根据 TilingFunc 设置的 key 选择对应的二进制执行。

---

### 3.8 op_kernel/arch35/lars_v2_update.cpp — Kernel 入口

**作用**：NPU 上执行的入口函数。runtime 调用这个函数执行实际计算。

```cpp
extern "C" __global__ __aicore__ void lars_v2_update(
    GM_ADDR w, GM_ADDR g, GM_ADDR wSquareSum, GM_ADDR gSquareSum,
    GM_ADDR weightDecay, GM_ADDR learningRate,
    GM_ADDR gNew, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();

    // 根据 TilingKey 选择分支
    if (TILING_KEY_IS(4)) {
        GET_TILING_DATA_WITH_STRUCT(TilingData4, tilingData, tiling);
        using T = DTYPE_W;  // build 时注入 float 或 half
        AscendC::TPipe pipe;
        NsLarsV2Update::LarsV2UpdateKernel<T, 4> op(&pipe);
        op.Init(w, g, wSquareSum, gSquareSum, weightDecay, learningRate, gNew, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(8)) {
        GET_TILING_DATA_WITH_STRUCT(TilingData8, tilingData, tiling);
        using T = DTYPE_W;
        AscendC::TPipe pipe;
        NsLarsV2Update::LarsV2UpdateKernel<T, 8> op(&pipe);
        op.Init(...);
        op.Process();
    }
}
```

**关键 API**：

| API | 作用 |
|-----|------|
| `extern "C" __global__ __aicore__` | Kernel 入口函数标记，表示这是一个 NPU kernel 函数 |
| `GM_ADDR` | Global Memory 地址类型（指向 HBM 上的数据） |
| `AscendC::InitSocState()` | 初始化 SoC 状态 |
| `TILING_KEY_IS(n)` | 判断当前 TilingKey 是否为 n |
| `GET_TILING_DATA_WITH_STRUCT` | 从 GM 读取 TilingData 结构体 |
| `AscendC::TPipe` | 管道对象，管理 UB buffer 分配和流水线 |

> **函数名 `lars_v2_update` 的含义**：必须与 `_def.cpp` 中 `opFile.value` 的值完全一致，runtime 据此找到 kernel 入口。

---

### 3.9 op_kernel/arch35/lars_v2_update_kernel.h — Kernel 核心类

**作用**：包含实际计算逻辑。这是算子最核心的文件。

```cpp
template <typename T, int64_t RANK>
class LarsV2UpdateKernel {
public:
    __aicore__ inline LarsV2UpdateKernel(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR w, GM_ADDR g, ..., const LarsV2UpdateTilingData<RANK>* td) {
        td_ = td;
        // 1. 将 GM 地址绑定到 GlobalTensor
        wGm_.SetGlobalBuffer((__gm__ T*)w);
        gGm_.SetGlobalBuffer((__gm__ T*)g);
        gNewGm_.SetGlobalBuffer((__gm__ T*)gNew);
        wssGm_.SetGlobalBuffer((__gm__ float*)wSquareSum);
        // ...
        // 2. 分配 UB buffer（P=3 个计算 buffer + 1 个标量 buffer）
        uint32_t perBuf = static_cast<uint32_t>(td_->per_buf_bytes);
        pipe_->InitBuffer(b0_, perBuf);    // buffer 0: 存放 w
        pipe_->InitBuffer(b1_, perBuf);    // buffer 1: 存放 g → grad_weight
        pipe_->InitBuffer(b2_, perBuf);    // buffer 2: 存放 weight_decay 广播
        pipe_->InitBuffer(scalarBuf_, 512); // 标量计算暂存
    }

    __aicore__ inline void Process() {
        ComputeCoeff();                    // 先算标量 coeff（每核 1 次）
        uint32_t totalTiles = td_->multicore.total_tiles;
        if (totalTiles == 0) { return; }   // 空 tensor

        uint32_t blockIdx = AscendC::GetBlockIdx();  // 当前核编号
        // 计算本核负责的 tile 范围
        uint32_t myStart, myTiles;
        // ... 多核切分逻辑 ...

        for (uint32_t t = 0; t < myTiles; ++t) {
            ProcessTile(myStart + t);      // 逐 tile 计算
        }
    }

private:
    __aicore__ inline void ComputeCoeff() {
        // 读 4 个标量 → UB Vector API 算 coeff
        // 公式: coeff = hyperpara * sqrt(|wss|) / (sqrt(|gss|) + wd*sqrt(|wss|) + epsilon)
        AscendC::Abs(wAbsT, wssT, 1);
        AscendC::Sqrt(wNormT, wAbsT, 1);
        AscendC::Muls(numT, wNormT, td_->hyperpara, 1);
        AscendC::Mul(wdWNT, wNormT, wdT, 1);
        AscendC::Add(denomT, gNormT, wdWNT, 1);
        AscendC::Adds(denomT, denomT, td_->epsilon, 1);
        AscendC::Div(coeffT, numT, denomT, 1);
        if (td_->use_clip) {
            AscendC::Div(coeffT, coeffT, lrT, 1);
            AscendC::Mins(coeffT, coeffT, 1.0f, 1);
            AscendC::Maxs(coeffT, coeffT, 0.0f, 1);
        }
        coeff_ = coeffT.GetValue(0);  // 从 LocalTensor 提取标量
    }

    __aicore__ inline void ProcessTile(uint32_t tileIdx) {
        // 1. CopyInBrc: GM → UB（数据搬运）
        CopyInBrc(wGm_, b0_, offset, count);   // w → B0
        CopyInBrc(gGm_, b1_, offset, count);   // g → B1
        AscendC::Duplicate<float>(b2, weightDecayVal_, cnt);  // wd 标量广播 → B2
        AscendC::PipeBarrier<PIPE_ALL>();        // 同步：MTE2→V

        // 2. MulAddVF:  grad_weight = w * weight_decay + g（Vector 融合计算）
        asc_vf_call<LarsMulAddVF<float>>(b1, b0, b2, cnt);  // B1 = B0*B2 + B1

        // 3. MulsVF:    g_new = grad_weight * coeff（标量乘）
        asc_vf_call<LarsMulsVF<float>>(b0, b1, coeff_, cnt); // B0 = B1 * coeff

        AscendC::PipeBarrier<PIPE_ALL>();        // 同步：V→MTE3

        // 4. CopyOut:   UB → GM（结果写回）
        AscendC::DataCopyPad(gNewGm_[off], b0, cp);

        AscendC::PipeBarrier<PIPE_ALL>();        // 同步：MTE3→MTE2（buffer 复用）
    }
};
```

**关键 API**：

| API | 作用 |
|-----|------|
| `GlobalTensor<T>` | 表示 GM（HBM）上的张量，用于读写全局内存 |
| `LocalTensor<T>` | 表示 UB 上的张量，用于片上计算 |
| `TBuf<VECCALC>` | UB buffer 管理器，分配片上存储 |
| `pipe_->InitBuffer(buf, size)` | 分配指定大小的 UB buffer |
| `SetGlobalBuffer(ptr)` | 将 GM 地址绑定到 GlobalTensor |
| `DataCopyPad(dst, src, params, pad)` | GM↔UB 数据搬运（支持非对齐） |
| `AscendC::Abs/Sqrt/Mul/Add/Div` | 逐元素 Vector 计算API |
| `AscendC::Muls(dst, src, scalar, count)` | 标量乘 |
| `AscendC::Adds(dst, src, scalar, count)` | 标量加 |
| `AscendC::Mins/Maxs` | 标量最小/最大值 |
| `AscendC::Duplicate` | 用标量值填充整个 buffer |
| `AscendC::PipeBarrier<PIPE_ALL>` | 流水线同步屏障（等待所有流水完成） |
| `asc_vf_call<Func>(args...)` | 调用 VF（Vector Function）链，连续计算 |
| `AscendC::GetBlockIdx()` | 获取当前核编号（多核并行时区分不同核） |
| `LocalTensor.GetValue(i)` | 从 LocalTensor 提取标量值到寄存器 |

> **流水线同步**：`PipeBarrier<PIPE_ALL>()` 是最关键的同步原语。数据搬运（MTE2/MTE3）和计算（V）是异步的，必须用屏障保证数据就绪后再计算，计算完成后再写回。

---

## 四、如何调用这个算子

### 4.1 调用方式：GE IR 图模式

lars_v2_update 只支持 GE IR（图模式）调用，不支持 aclnn 直调。调用流程见 `examples/test_geir_lars_v2_update.cpp`：

```
步骤1: GEInitialize()          → 初始化图引擎
步骤2: Graph graph("name")     → 创建计算图
步骤3: op::LarsV2Update("op1") → 创建算子节点
步骤4: ADD_INPUT(...)          → 创建 Data 节点作为输入，连接到算子
步骤5: ADD_OUTPUT(...)         → 设置输出描述
步骤6: graph.SetInputs/Outputs → 设置图的输入输出
步骤7: Session->AddGraph()     → 将图添加到会话
步骤8: Session->RunGraph()     → 执行图
步骤9: 读取输出结果
```

核心调用代码：

```cpp
// 构造算子节点
auto larsV2Update1 = op::LarsV2Update("larsV2Update1");

// 连接输入（6 个输入）
ADD_INPUT(1, w, DT_FLOAT, {2, 2});           // 权重
ADD_INPUT(2, g, DT_FLOAT, {2, 2});           // 梯度
ADD_INPUT(3, w_square_sum, DT_FLOAT, {1});   // 权重平方和
ADD_INPUT(4, g_square_sum, DT_FLOAT, {1});   // 梯度平方和
ADD_INPUT(5, weight_decay, DT_FLOAT, {1});   // 权重衰减
ADD_INPUT(6, learning_rate, DT_FLOAT, {1});  // 学习率

// 设置属性
ADD_INPUT_ATTR(hyperpara, 0.001f);
ADD_INPUT_ATTR(epsilon, 0.00001f);
ADD_INPUT_ATTR(use_clip, false);

// 设置输出
ADD_OUTPUT(0, g_new, DT_FLOAT, {2, 2});

// 执行
session->RunGraph(graph_id, input, output);
```

### 4.2 编译 + 运行命令

```bash
# 1. 编译算子包
cd /workspace/cann/ops-nn
bash build.sh --soc=Ascend950 --pkg --ops=lars_v2_update -j16

# 2. 安装算子包
./build_out/cann-ops-nn-custom_linux-x86_64.run --quiet

# 3. 运行 GE IR 示例
bash build.sh --run_example lars_v2_update graph cust --vendor_name=custom --soc=Ascend950
```

---

## 五、运行时完整执行流程

当调用 `session->RunGraph()` 时，内部发生以下事情：

```
用户代码: session->RunGraph(graph, input, output)
    │
    ▼
┌──────────────────────────────────────────────────────────────────┐
│ 1. 图编译阶段                                                     │
│    │                                                             │
│    │  GE 解析计算图                                               │
│    │  → 调用 InferShape 推导输出 shape                            │
│    │    └─ InferShape4LarsV2Update: g_new.shape = w.shape        │
│    │    └─ InferDataType4LarsV2Update: g_new.dtype = w.dtype     │
│    │                                                             │
│    │  → 调用 TilingFunc 计算 TilingData                           │
│    │    ├─ 获取平台信息（核数、UB 大小）                            │
│    │    ├─ 收集输入 shape/dtype/attrs                             │
│    │    ├─ PadAndSqueeze（shape 归一化）                           │
│    │    ├─ ChooseTilingKey（rank≤4→key4, ≤8→key8）                │
│    │    ├─ FindSplitAxis（UB 切分轴）                              │
│    │    ├─ MultiCoreSplit（多核分配）                              │
│    │    └─ 填充 TilingData4/8 → SetTilingKey/SetBlockDim          │
│    │                                                             │
│    │  → 根据 opFile.value 找到 kernel 二进制                       │
│    │  → 根据 TilingKey 选择对应的模板实例                          │
│    │  → 编译生成可执行的 kernel.o                                  │
│    │                                                             │
├──────────────────────────────────────────────────────────────────┤
│ 2. Kernel 执行阶段（在 NPU AI Core 上）                            │
│    │                                                             │
│    │  入口: lars_v2_update()                                      │
│    │  ├─ TILING_KEY_IS(4)? → 选 TilingData4                      │
│    │  ├─ 创建 LarsV2UpdateKernel<T, 4> 对象                       │
│    │  ├─ Init():                                                 │
│    │  │   ├─ 绑定 GM 地址到 GlobalTensor                          │
│    │  │   └─ 分配 UB buffer（b0/b1/b2/scalarBuf）                 │
│    │  ├─ Process():                                              │
│    │  │   ├─ ComputeCoeff():                                     │
│    │  │   │   ├─ 读 4 个标量 (wss/gss/wd/lr) 从 GM 到 UB          │
│    │  │   │   ├─ Abs → Sqrt 算 ‖w‖ ‖g‖                           │
│    │  │   │   ├─ Muls → Mul → Add → Adds → Div 算 coeff           │
│    │  │   │   └─ (use_clip) Div → Mins → Maxs 裁剪                │
│    │  │   │                                                      │
│    │  │   └─ for tile in my_tiles:                               │
│    │  │       └─ ProcessTile():                                  │
│    │  │           ├─ CopyInBrc: GM→UB (DataCopyPad)              │
│    │  │           │   ├─ w[off:off+count] → B0                   │
│    │  │           │   ├─ g[off:off+count] → B1                   │
│    │  │           │   └─ Duplicate: wd 标量 → B2                 │
│    │  │           ├─ PipeBarrier<PIPE_ALL>()  (MTE2→V 同步)      │
│    │  │           ├─ MulAddVF: B1 = B0*B2 + B1 (grad_weight)     │
│    │  │           ├─ MulsVF:  B0 = B1 * coeff  (g_new)           │
│    │  │           ├─ PipeBarrier<PIPE_ALL>()  (V→MTE3 同步)       │
│    │  │           ├─ CopyOut: B0 → GM (DataCopyPad)              │
│    │  │           └─ PipeBarrier<PIPE_ALL>()  (MTE3→MTE2 同步)    │
│    │  │                                                          │
│    │  └─ 多核并行：每个核处理不同的 tile                            │
│    │                                                             │
├──────────────────────────────────────────────────────────────────┤
│ 3. 结果返回                                                       │
│    Kernel 执行完毕 → output 张量中包含 g_new 结果                   │
│    → RunGraph 返回 → 用户读取 output                              │
└──────────────────────────────────────────────────────────────────┘
```

---

## 六、CMakeLists.txt 的作用

### 6.1 顶层 CMakeLists.txt

```cmake
# 支持的芯片
set(SUPPORT_COMPUTE_UNIT "ascend950")
# Tiling 文件目录
set(SUPPORT_TILING_DIR "arch35")
# 注册算子到构建系统
add_modules_sources(
    HOSTNAME ${OPHOST_NAME}       # Host 库名前缀（由上层 CMake 设定）
    MODE PRIVATE
    DIR ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE lars_v2_update          # 算子名（与 op_name 一致）
    ACLNNTYPE aclnn_exclude        # 不生成 aclnn 接口（仅 GE IR 通路）
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
    TILING_DIR ${SUPPORT_TILING_DIR}
    DISABLE_IN_OPP TRUE            # 不注册到内置 OPP（作为 vendor 算子）
)
```

### 6.2 op_kernel/CMakeLists.txt

```cmake
# 声明 kernel 源文件
add_kernel_sources(
    KERNEL_SRC arch35/lars_v2_update.cpp   # kernel 源文件路径
    COMPUTE_UNITS ascend950                 # 目标芯片
    AUTO_SYNC false                          # 不自动同步（手动管 PipeBarrier）
)
```

### 6.3 op_graph/CMakeLists.txt

```cmake
# 注册图插件源
add_graph_plugin_sources()
```

---

## 七、文件间的依赖关系

```
proto.h  ←──被 def.cpp 继承扩展（OpDef 基于 REG_OP 的声明）
    │         ←──被 example.cpp include 用于构图（op::LarsV2Update）
    │
def.cpp  ←──定义算子规格 → 生成算子信息库（供编译器使用）
    │         ←──opFile.value 指向 kernel 入口文件名
    │
infershape.cpp ←──注册推导函数 → 编译期被 GE 调用
    │
tiling_arch35.cpp ←──include tiling.h
    │                   │
    │              tiling.h/.cpp ←──include tiling_data.h
    │                                │
    │                          tiling_data.h ←──被 kernel.h include
    │                                │
    └──→ runtime 调用 TilingFunc ──→ 填充 TilingData
                                         │
kernel.cpp ←──include kernel.h ──→ 读取 TilingData
    │         include tiling_key.h
    │
    └──→ NPU 执行计算
```

**数据流向总结**：

```
TilingFunc (Host)          Kernel (NPU)
    │                          │
    ├─ 填充 TilingData ──→ GM ──→ 读取 TilingData
    ├─ SetTilingKey ──────→ 选择 kernel 分支
    ├─ SetBlockDim ───────→ 启动 N 个核
    │                          ├─ Init: 绑定 GM 地址 + 分配 UB
    │                          ├─ ComputeCoeff: 算标量 coeff
    │                          └─ ProcessTile: GM→UB→计算→GM
```

---

## 八、核心概念速查表

| 概念 | 含义 | 对应文件/位置 |
|------|------|-------------|
| **REG_OP** | 注册算子原型 | `op_graph/*_proto.h` |
| **OpDef** | 算子定义（详细规格） | `op_host/*_def.cpp` |
| **opFile.value** | 指定 kernel 入口文件名 | `op_host/*_def.cpp` |
| **InferShape** | 输出 shape 推导 | `op_host/*_infershape.cpp` |
| **TilingFunc** | Tiling 切分入口函数 | `op_host/arch35/*_tiling_arch35.cpp` |
| **TilingData** | Host→Kernel 传参结构 | `op_kernel/arch35/*_tiling_data.h` |
| **TilingKey** | 模板选择整数 | `op_kernel/arch35/*_tiling_key.h` |
| **Kernel 入口** | NPU 执行入口函数 | `op_kernel/arch35/*.cpp` |
| **Kernel 类** | 核心计算逻辑 | `op_kernel/arch35/*_kernel.h` |
| **GM_ADDR** | 全局内存地址 | Kernel 入口参数 |
| **GlobalTensor** | GM 张量抽象 | Kernel 类成员 |
| **LocalTensor** | UB 张量抽象 | Kernel 计算中使用 |
| **TBuf** | UB buffer 管理器 | Kernel 类成员 |
| **TPipe** | 管道/流水线管理 | Kernel 入口创建 |
| **PipeBarrier** | 流水线同步屏障 | Kernel 计算中调用 |
| **DataCopyPad** | GM↔UB 数据搬运 | Kernel ProcessTile 中 |
| **asc_vf_call** | 连续 Vector 计算链 | Kernel ProcessTile 中 |

---

## 九、算子数学公式

```
w_norm = sqrt(w_square_sum)                         # 权重 L2 范数
g_norm = sqrt(g_square_sum)                         # 梯度 L2 范数
coeff = (hyperpara * w_norm)                        # 分子
      / (weight_decay * w_norm + g_norm + epsilon)  # 分母

if use_clip:
    coeff = clamp(coeff / learning_rate, 0, 1)      # 裁剪

grad_weight = w * weight_decay + g                  # 权重衰减梯度
g_new = grad_weight * coeff                         # 最终输出
```

---

## 十、总结

开发一个 Ascend C 算子需要编写以下文件：

| 步骤 | 文件 | 做什么 |
|------|------|--------|
| 1 | `op_graph/*_proto.h` | 注册算子原型（声明输入/输出/属性） |
| 2 | `op_host/*_def.cpp` | 定义算子规格（dtype 组合、芯片配置、opFile.value） |
| 3 | `op_host/*_infershape.cpp` | 实现输出 shape/dtype 推导 |
| 4 | `op_host/arch35/*_tiling_arch35.cpp` | 实现 TilingFunc（切分策略） |
| 5 | `op_kernel/arch35/*_tiling_data.h` | 定义 TilingData 结构 |
| 6 | `op_kernel/arch35/*_tiling_key.h` | 定义 TilingKey 模板映射 |
| 7 | `op_kernel/arch35/*.cpp` | 实现 kernel 入口函数 |
| 8 | `op_kernel/arch35/*_kernel.h` | 实现 kernel 核心计算类 |
| 9 | `CMakeLists.txt` | 配置编译规则 |
| 10 | `examples/test_geir_*.cpp` | 编写调用示例 |
| 11 | `README.md` | 编写算子文档 |

**核心记忆点**：

1. `proto.h` = 算子身份证（给 GE 看）
2. `def.cpp` = 算子规格表（给编译器看，含 `opFile.value` 指向 kernel）
3. `infershape.cpp` = 输出推导器（给编译期看）
4. `tiling_arch35.cpp` = 切分策略计算器（给 runtime 看，产出 TilingData）
5. `kernel.cpp` + `kernel.h` = 实际计算（给 NPU 看，消费 TilingData）
6. `tiling_data.h` = Host 与 Kernel 之间的"信封"（TilingData 结构）
7. `opFile.value` = Host 与 Kernel 之间的"暗号"（必须与 kernel 文件名一致）
8. `TilingKey` = 多分支选择的"开关"（运行时选哪个模板实例）
