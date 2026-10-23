# 使用第三方 CATLASS 组件进行算子开发

## 概述

本文介绍如何将 [CATLASS](https://gitcode.com/cann/catlass) 组件引入到算子工程中。CATLASS 提供高性能矩阵乘类算子基础模板，通过复用不同层级的组件，能够实现算子的高效快速开发。

> 阅读本文前，建议先了解 [AI Core 算子开发指南](./aicore_develop_guide.md) 中的算子工程结构、Tiling 与 Kernel 基本概念。

## 算子开发流程

使用 CATLASS 开发算子的典型流程如下：

1. 明确目标架构与布局，选择 CATLASS 的 Arch/DispatchPolicy。
2. 按需扩展自定义组件（Tile/Block/Kernel/Epilogue）。
3. 在 Kernel 中组装 CATLASS 组件并实例化。
4. 设计 TilingKey，把编译期分支（转置、Swizzle 等）编码进模板参数。
5. 在 Host Tiling 中计算并下发 TilingData/TilingKey/Workspace。
6. 在算子 `CMakeLists.txt` 中注册 Kernel 源文件。
7. 编译、安装并使用 aclnn/torch 接口验证。

下面按工程中的实际文件逐项说明。

### 自定义组件扩展

如 CATLASS 现有组件无法满足算子需求，可以在算子工程本地按需扩展相关组件，可在 `op_kernel/` 目录下建立本地 `catlass/` 目录，并尽量保持与官方一致的子目录结构，以 `matmul_emu_split_weight` 为例： 

```text
matmul/matmul_emu_split_weight/op_kernel/arch22/
├── matmul_emu_split_weight.cpp
├── matmul_emu_split_weight_tiling_key.h
└── catlass/
    ├── epilogue/block/block_epilogue_decomposition_gm.hpp     // 补充后处理组件 BlockEpilogueDecompositionGm
    ├── gemm/block/matmul_emu_block_mmad.hpp                   // 为matmul_emu_split_weight 扩展 BlockMmadTla
    ├── gemm/block/matmul_emu_block_mmad_impl.hpp              
    └── gemm/kernel/matmul_decomposition_gm.hpp                // 补充 Kernel：MatmulDecompositionGm
```

这样做目录语义与官方一致，便于对照和复用。通过 `./catlass/...` 引用，避免与官方的 `catlass/...` 混淆。

本地扩展应遵循 CATLASS 的命名空间和宏约定，例如：

```cpp
namespace Catlass::Gemm::Block { ... }
namespace Catlass::Gemm::Kernel { ... }
namespace Catlass::Epilogue::Block { ... }

// Kernel/Block 组件通常重载 operator() 以实现逻辑
CATLASS_DEVICE
void operator()(...) { ... }

CATLASS_HOST_DEVICE
Params(...) { ... }
```

### 算子Kernel 组装

入口需要按架构做条件编译，CATLASS 使用宏 `CATLASS_ARCH` 来以区分不同代际，以算子工程支持 Atlas A2/A3 产品为例：

```cpp
#if (defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220)) || \
    (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201))

#ifndef CATLASS_ARCH
#define CATLASS_ARCH 2201
#endif
```

随后，include 相关头文件，包括 CATLASS 组件以及本地扩展：
```cpp
// 官方 CATLASS 组件
#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"

// 算子本地扩展（相对当前文件）
#include "./catlass/epilogue/block/block_epilogue_decomposition_gm.hpp"
#include "./catlass/gemm/block/matmul_emu_block_mmad.hpp"
#include "./catlass/gemm/kernel/matmul_decomposition_gm.hpp"
```

一个完整的算子 Kernel 的组装过程通常包括：声明相关模板参数 -> 组装 Block 主循环与后处理 -> 组合成 Kernel，以 `matmul_emu_split_weight` 为例：

```cpp

using namespace Catlass;
using namespace tla;

// 声明相关类型与布局
using ArchTag = Arch::AtlasA2;
using ElementA = bfloat16_t;
using ElementB = bfloat16_t;
using ElementC = float;
using LayoutTagC = layout::RowMajor;

// 声明 Tiling 参数
using L1TileShape = Shape<Int<128>, Int<256>, Int<256>>;
using L0TileShape = Shape<Int<128>, Int<256>, Int<64>>;

// ...

// 完成 Kernel 组装
template <class LayoutTagA, class LayoutTagB, int SwizzleDir>
struct Assembly {
    static constexpr bool enableUnitFlag = true;

    using DispatchPolicy = Gemm::MmadPingpong<ArchTag, enableUnitFlag>;

    using TileCopy = Gemm::Tile::PackedTileCopyTla<
        ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB,
        ElementC, LayoutTagC>;

    using BlockMmad = Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1TileShape, L0TileShape,
        ElementA, ElementB, ElementC, void, TileCopy>;

    using BlockScheduler =
        Gemm::Block::GemmIdentityBlockSwizzle<3, SwizzleDir>;

    using BlockEpilogue = Epilogue::Block::BlockEpilogueDecompositionGm<
        ArchTag, Int<128>, Int<256>, ElementC,
        typename BlockMmad::LayoutC, LayoutTagA, LayoutTagB>;

    using Kernel = Gemm::Kernel::MatmulDecompositionGm<
        BlockMmad, BlockEpilogue, BlockScheduler, LayoutTagA, LayoutTagB>;
};
```

布局标签由 TilingKey 的转置参数在编译期选择：

```cpp
using layoutTagA = std::conditional_t<
    aTran, Catlass::layout::ColumnMajor, Catlass::layout::RowMajor>;
using layoutTagB = std::conditional_t<
    bTran, Catlass::layout::ColumnMajor, Catlass::layout::RowMajor>;
```

### TilingKey 与模板实例化

TilingKey 用于把编译期分支编码进模板参数，避免在 Kernel 内做运行期分支判断，例如下面与 A/B 是否转置的相关逻辑：

`op_kernel/arch22/matmul_emu_split_weight_tiling_key.h`：

```cpp
#define MATMUL_EMU_SPLIT_WEIGHT_NO_TRANS 0
#define MATMUL_EMU_SPLIT_WEIGHT_TRANS    1

ASCENDC_TPL_ARGS_DECL(MatmulEmuSplitWeight,
    ASCENDC_TPL_UINT_DECL(API_LEVEL, ASCENDC_TPL_2_BW,
                          ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_DECL(A_TRANS, ASCENDC_TPL_2_BW,
                          ASCENDC_TPL_UI_LIST,
                          MATMUL_EMU_SPLIT_WEIGHT_NO_TRANS,
                          MATMUL_EMU_SPLIT_WEIGHT_TRANS),
    ASCENDC_TPL_UINT_DECL(B_TRANS, ASCENDC_TPL_2_BW,
                          ASCENDC_TPL_UI_LIST,
                          MATMUL_EMU_SPLIT_WEIGHT_NO_TRANS,
                          MATMUL_EMU_SPLIT_WEIGHT_TRANS),
    ASCENDC_TPL_UINT_DECL(SWIZZLE_DIR, ASCENDC_TPL_1_BW,
                          ASCENDC_TPL_UI_LIST, 0, 1));
```

核函数的模板参数应当与 TilingKey 中所注册的保持对应：

```cpp
template <int8_t API_LEVEL, int8_t A_TRANS, int8_t B_TRANS, int8_t SWIZZLE_DIR>
__global__ __aicore__ void matmul_emu_split_weight(
    GM_ADDR x, GM_ADDR wHigh, GM_ADDR wLow, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tilingGm)
{
    // ...
    constexpr bool aTran = (A_TRANS == MATMUL_EMU_SPLIT_WEIGHT_TRANS);
    constexpr bool bTran = (B_TRANS == MATMUL_EMU_SPLIT_WEIGHT_TRANS);
    constexpr int swizzleDir = SWIZZLE_DIR;
    // ...
}
```

在 Host 侧，可以在 Tiling 中设置 TilingKey 和 TilingData，例如：

```cpp
MatmulEmuSplitWeightBaseTilingKey tilingKeyObj;
tilingKeyObj.SetTrans(transX_, transW_);             // host 侧设置与转置有关的TilingData
uint64_t swizzleDir = (m_ > n_) ? 0u : 1u;
tilingKeyObj.SetSwizzle(swizzleDir);                 // Host 侧设置与SWizzle有关的TilingData
tilingKey_ = tilingKeyObj.GetTilingKey();
```

> TilingKey 的设计要与 Kernel 模板参数严格一致，否则会出现“编译出的模板与运行期选择的模板不匹配”的问题。

### 运行时

Kernel 内部通过 `tla::MakeLayout`、`Catlass::GemmCoord` 等组装运行期参数：

```cpp
#define MATMUL_EMU_SPLIT_WEIGHT_DISPATCH(layoutTagA, layoutTagB, swizzleDir)  \
    do {                                                                      \
        using Assembly_ = Assembly<layoutTagA, layoutTagB, swizzleDir>;       \
        using Kernel_ = typename Assembly_::Kernel;                           \
                                                                              \
        auto layoutA = tla::MakeLayout<bfloat16_t, layoutTagA>(m, k);         \
        auto layoutB = tla::MakeLayout<bfloat16_t, layoutTagB>(k, n);         \
        auto layoutC = tla::MakeLayout<float, Catlass::layout::RowMajor>(m, n);\
                                                                              \
        Catlass::GemmCoord problemShape(m, n, k);                             \
        typename Assembly_::BlockEpilogue::Params epilogueParams{             \
            y, layoutC, scale};                                               \
        typename Kernel_::Params params{                                      \
            problemShape, x, layoutA, wHigh, wLow, layoutB, ws0,             \
            epilogueParams};                                                  \
        Kernel_ kernel;                                                       \
        kernel(params);                                                       \
    } while (0)
```

涉及到需要在 GM 上额外申请空间的，通常可以在 Kernel 中实现 `GetWorkspaceSize`，例如：

```cpp
static size_t GetWorkspaceSize(Params const& params)
{
    return 2ul * params.problemShape.m() * params.problemShape.n() * sizeof(float);
}
```

并在Host侧保证预留：

```cpp
static constexpr uint64_t SYS_WORKSPACE_RESERVED = 16UL * 1024UL * 1024UL;
workspaceSize_ = SYS_WORKSPACE_RESERVED +
                 GM_STAGE_BUFFER_NUM * m_ * n_ * DATA_SIZE_FP32;
```

## 工程构建说明

### CMakeLists.txt 配置

开发者通常只需在算子工程下 `CMakeLists.txt` 中注册 Kernel 源文件。CATLASS 的头文件路径由 `ops-nn` 仓的工程统一注入，算子内无需重复配置 `target_include_directories`。

以 `matmul_emu_split_weight` 为例：

```cmake
add_kernel_sources(
    KERNEL_SRC arch22/matmul_emu_split_weight.cpp      // Kernel 入口源文件
    COMPUTE_UNITS ascend910b ascend910_93              // 参与编译的 SoC, 不同架构分别注册，与CATLASS_ARCH 宏对应
    SIMPLIFIED_KEY None
    AUTO_SYNC false
)

add_kernel_sources(
    KERNEL_SRC arch35/matmul_emu_split_weight.cpp
    COMPUTE_UNITS ascend950 ascend350
    AUTO_SYNC false
)
```

> 新增算子目录时，还需在所属分类的 `CMakeLists.txt` 中加入 `add_subdirectory(<op_dir>)`，使算子被工程收录。

### CATLASS 三方引入

CATLASS 的引入由工程统一完成：

1. 工程根目录 `CMakeLists.txt` 通过 `include(cmake/third_party/catlass.cmake)` 引入 CATLASS。
2. `catlass.cmake` 按“同级目录 → `third_party` 缓存 → FetchContent 拉取”的顺序准备源码， CATLASS 版本固定为 [v1.5.0]()。
3. `cmake/variables.cmake` 将 `CATLASS` 指向其 `include` 目录；构建时复制到
   `${CMAKE_BINARY_DIR}/tbe/ascendc/common/catlass/include`，并由
   `scripts/util/ascendc_impl_build.py` 注入 `-I`。
4. 算子工程中可直接 `#include "catlass/..."`、`#include "tla/..."`。

如出于本地调试等的需要，也可已有的 CATLASS 缓存，可在构建时指定：

```bash
bash build.sh --pkg --soc=ascend910b --ops=matmul_emu_split_weight \
  --cann_3rd_lib_path=/path/to/third_party
```
