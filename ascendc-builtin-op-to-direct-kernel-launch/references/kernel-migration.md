# Kernel 侧改造指南

本文档介绍如何将 Kernel 代码从框架自动调度模式改造为 `<<<>>>` 直调模式。

## 1. 核心改造思路

**改造目标**：尽量复用原有 Kernel 代码，核心改造点：
- 移除 `extern "C"` 和 `GM_ADDR tiling` 参数
- 精简 TilingKey 分支（仅保留用户指定的场景）
- 直接传递 TilingData struct
- 添加 `<<<>>>` Kernel Launch 函数

**改造对照表**：

| 原始模式 | 改造后模式 |
|---------|-----------|
| `extern "C" __global__ __aicore__ void kernel(GM_ADDR x, ..., GM_ADDR tiling)` | `__global__ __aicore__ void KernelLaunch_KEY(..., TilingData tilingData)` |
| `TILING_KEY_IS(key)` | `if (tilingKey == key)` |
| `GET_TILING_DATA_WITH_STRUCT(...)` | 直接传 struct 参数 |
| `tilingData->get_xxx()` | `tilingData.xxx` |

---

## 2. Kernel 入口文件选择

**根据芯片架构选择不同的 Kernel 入口文件**：

| 芯片架构 | 入口文件 | 说明 |
|---------|--------|------|
| arch32（910B/910C） | `op_name.cpp` | 默认入口文件 |
| arch35（950） | `op_name_apt.cpp` | 在 `op_name_def.cpp` 的 `config_950` 中通过 `ExtendCfgInfo("opFile.value", "op_name_apt")` 指定 |

> **注意**：本示例实现 910B（arch32），选择 `op_name.cpp`。

---

## 3. 原始 Kernel 入口示例

### 3.1 原始代码（全量分支）

```cpp
// op_kernel/op_name.cpp

extern "C" __global__ __aicore__ void op_name(
    GM_ADDR xGM, GM_ADDR weightScaleGM, GM_ADDR activationScaleGM,
    GM_ADDR biasGM, GM_ADDR quantScaleGM, GM_ADDR quantOffsetGM,
    GM_ADDR groupIndex, GM_ADDR yGM, GM_ADDR scaleGM,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GM_ADDR userspace = GetUserWorkspace(workspace);
    TPipe pipe;
    
    if (TILING_KEY_IS(10000)) {
        GET_TILING_DATA_WITH_STRUCT(SwiGluTilingData, tilingDataIn, tiling);
        const SwiGluTilingData* __restrict__ tilingData = &tilingDataIn;
        
        OpImpl<half, float, int8_t, 1, 1> op;
        op.Init(xGM, weightScaleGM, activationScaleGM, biasGM,
                quantScaleGM, quantOffsetGM, yGM, scaleGM,
                tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(10001)) {
        // ... 另一个分支
    } else if (TILING_KEY_IS(10002)) {
        // ... 另一个分支
    }
    // ... 可能有几十个分支
}
```

### 3.2 原始代码特点

1. **extern "C" 链接规范**：使用 C 语言链接规范
2. **GM_ADDR 参数**：所有参数都是 `GM_ADDR` 类型
3. **TILING_KEY_IS 宏**：使用宏判断 TilingKey
4. **GET_TILING_DATA_WITH_STRUCT 宏**：使用宏从 tiling 指针解析 TilingData
5. **全量分支**：包含所有可能的 TilingKey 分支

---

## 4. 改造后 Kernel 入口示例

### 4.1 改造后代码（精简分支 + 直接传参）

```cpp
// csrc/op_name/ascend910b/op_name.cpp

// 为每个保留的 TilingKey 创建独立的 Kernel Launch 函数
__global__ __aicore__ void OpNameKernelLaunch_STATIC_FLOAT16_X(
    __gm__ uint8_t* xGM,
    __gm__ uint8_t* weightScaleGM,
    __gm__ uint8_t* activationScaleGM,
    __gm__ uint8_t* biasGM,
    __gm__ uint8_t* quantScaleGM,
    __gm__ uint8_t* quantOffsetGM,
    __gm__ uint8_t* yGM,
    __gm__ uint8_t* scaleGM,
    SwiGluTilingData tilingData)  // 直接传 struct，不是 GM_ADDR
{
    AscendC::TPipe pipe;
    OpImpl<half, float, int8_t, 1, 1> op;
    op.Init(xGM, weightScaleGM, activationScaleGM, biasGM,
            quantScaleGM, quantOffsetGM, yGM, scaleGM,
            &tilingData, &pipe);  // 传指针
    op.Process();
}

__global__ __aicore__ void OpNameKernelLaunch_STATIC_FLOAT16_XD(
    __gm__ uint8_t* xGM,
    __gm__ uint8_t* weightScaleGM,
    __gm__ uint8_t* activationScaleGM,
    __gm__ uint8_t* biasGM,
    __gm__ uint8_t* quantScaleGM,
    __gm__ uint8_t* quantOffsetGM,
    __gm__ uint8_t* yGM,
    __gm__ uint8_t* scaleGM,
    SwiGluTilingData tilingData)
{
    AscendC::TPipe pipe;
    OpImpl<half, float, int8_t, 1, 0> op;  // 注意：最后一个模板参数是 0
    op.Init(xGM, weightScaleGM, activationScaleGM, biasGM,
            quantScaleGM, quantOffsetGM, yGM, scaleGM,
            &tilingData, &pipe);
    op.Process();
}
```

### 4.2 改造后代码特点

1. **移除 extern "C"**：不再需要 C 语言链接规范
2. **直接传 struct**：`SwiGluTilingData tilingData` 直接传值，而不是 `GM_ADDR tiling`
3. **每个分支独立函数**：为每个保留的 TilingKey 创建独立的 `__global__` 函数
4. **精简分支**：只保留用户指定的 TilingKey，5. **传指针给 OpImpl**：`&tilingData, &pipe`

### 4.3 TilingKey 精简说明

- 本示例仅支持 float16 输入，对应 `op_name_tiling.cpp` 中的 `STATIC_FLOAT16_X` 和 `STATIC_FLOAT16_XD`
- `op_name.cpp` 中只保留了这两个 TilingKey 分支，其他分支已移除
- 精简后减少编译时间和二进制大小

---

## 5. Kernel 类内部改造

### 5.1 原始代码

```cpp
// op_kernel/op_name_impl.h

template <typename InType, typename CalcType, typename BiasType, typename OutType, int bufferNum, int quantIsOne>
class OpImpl {
public:
    __aicore__ inline void Init(
        __gm__ uint8_t* xGM,
        __gm__ uint8_t* yGM,
        const SwiGluTilingData* __restrict__ tilingData,
        AscendC::TPipe* pipe)
    {
        // 使用 get_xxx() 访问
        rowLen_ = tilingData->get_rowLen();
        colLen_ = tilingData->get_colLen();
        baseRowLen_ = tilingData->get_baseRowLen();
        baseColLen_ = tilingData->get_baseColLen();
        usedCoreNum_ = tilingData->get_usedCoreNum();
        // ...
    }

private:
    int64_t rowLen_;
    int64_t colLen_;
    // ...
};
```

### 5.2 改造后代码

```cpp
// op_kernel/op_name_impl.h - 保持原有实现，仅修改 TilingData 访问方式

template <typename InType, typename CalcType, typename BiasType, typename OutType, int bufferNum, int quantIsOne>
class OpImpl {
public:
    __aicore__ inline void Init(
        __gm__ uint8_t* xGM,
        __gm__ uint8_t* yGM,
        SwiGluTilingData* tilingData,  // 指针类型保持不变
        AscendC::TPipe* pipe)
    {
        // 仅修改这里：get_xxx() → 直接访问成员
        rowLen_ = tilingData->rowLen;      // 原来是: tilingData->get_rowLen()
        colLen_ = tilingData->colLen;      // 原来是: tilingData->get_colLen()
        baseRowLen_ = tilingData->baseRowLen;
        baseColLen_ = tilingData->baseColLen;
        usedCoreNum_ = tilingData->usedCoreNum;
        // ... 其他代码完全不变
    }

    // Process() 等其他方法完全不变

private:
    int64_t rowLen_;
    int64_t colLen_;
    // ...
};
```

---

## 6. NPU 函数中使用 Kernel Launch

```cpp
// csrc/op_name/ascend910b/op_name.cpp

std::tuple<torch::Tensor, torch::Tensor> op_name_npu(
    const torch::Tensor x,
    const c10::optional<torch::Tensor>& weight_scale,
    // ... 其他参数
{
    // ... 参数校验、Tiling 计算
    
    uint64_t tilingKey = 0;
    uint64_t workspaceSize = 0;
    uint64_t blockDim = 0;
    
    SwiGluTilingData tilingData;
    OpNameTiling opTiling(&tilingData);
    bool ret = opTiling.DoTiling(inTensors, inAttrs, outTensors, 
                                  tilingKey, workspaceSize, blockDim);
    TORCH_CHECK(ret, "Tiling failed");
    
    // 分配 Workspace
    void* workspacePtr = nullptr;
    if (workspaceSize > 0) {
        auto aclRet = aclrtMalloc(&workspacePtr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        TORCH_CHECK(aclRet == ACL_SUCCESS, "allocate workspace failed");
    }
    
    // 获取 Stream
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    
    // 获取设备指针
    auto x_ptr = get_first_tensor_address<torch::Tensor>(matched_combo.x, x, false);
    auto weight_scale_ptr = get_first_tensor_address<c10::optional<torch::Tensor>>(
        matched_combo.weight_scale, weight_scale, true);
    auto y_out_ptr = get_first_tensor_address<torch::Tensor>(
        matched_combo.output_y, yOutTensor, false);
    
    // 使用 OpCommand 封装 Kernel Launch（必须！）
    auto acl_call = [=]() mutable -> int {
        if (tilingKey == STATIC_FLOAT16_X) {
            OpNameKernelLaunch_STATIC_FLOAT16_X<<<blockDim, nullptr, stream>>>(
                (uint8_t*)x_ptr,
                (uint8_t*)weight_scale_ptr,
                (uint8_t*)y_out_ptr,
                tilingData);
        } else if (tilingKey == STATIC_FLOAT16_XD) {
            OpNameKernelLaunch_STATIC_FLOAT16_XD<<<blockDim, nullptr, stream>>>(
                (uint8_t*)x_ptr,
                (uint8_t*)weight_scale_ptr,
                (uint8_t*)y_out_ptr,
                tilingData);
        } else {
            if (workspaceSize > 0) {
                aclrtFree(workspacePtr);
            }
            TORCH_CHECK(false, "unsupported tilingKey: %lu", tilingKey);
        }
        return 0;
    };
    
    at_npu::native::OpCommand::RunOpApiV2("OP_NAME", acl_call);
    
    // 释放 Workspace
    if (workspaceSize > 0) {
        aclrtFree(workspacePtr);
    }
    
    return std::make_tuple(yOutTensor, scaleOutTensor);
}
```

---

## 7. 改造检查清单

| 改造项 | 原始 | 改造后 | 状态 |
|-------|------|-------|------|
| Kernel 入口 | `extern "C" __global__ __aicore__ void kernel(..., GM_ADDR tiling)` | `__global__ __aicore__ void KernelLaunch_KEY(..., TilingData tilingData)` | □ |
| TilingKey 分支 | 几十个 `TILING_KEY_IS()` | 精简到用户指定的几个 | □ |
| TilingData 获取 | `GET_TILING_DATA_WITH_STRUCT(...)` | 直接传 struct 参数 | □ |
| TilingData 访问 | `tilingData->get_xxx()` | `tilingData->xxx` | □ |
| Kernel 启动 | 框架自动调度 | `<<<blockDim, nullptr, stream>>>` | □ |
| OpCommand 封装 | 无 | `OpCommand::RunOpApiV2("OP_NAME", acl_call)` | □ |

---

## 8. 注意事项

1. **Kernel 实现文件（.h）保持原样**：根据 TilingKey 选中的 Kernel `.h` 代码（如 `op_kernel/op_name_impl.h`），**不需要修改，不需要裁剪里面的内容，尽量保持原有实现**
   - 直接复制原始 `op_kernel/` 目录下的 `.h` 文件到迁移后的目录
   - 即使只保留部分 TilingKey 分支， Kernel 实现类（`OpImpl`）的代码也不做任何删减
   - 仅修改 TilingData 访问方式：`tilingData->get_xxx()` → `tilingData->xxx`
   - 保持模板参数不变
2. **TilingKey 精简**：仅保留用户指定的分支，减少编译时间和二进制大小
3. **必须使用 OpCommand 封装**：`OpCommand::RunOpApiV2` 是 Kernel Launch 的正确方式
4. **Workspace 管理**：在 `acl_call` lambda 外部分配，执行后释放
5. **日志输出**：开发阶段可使用 `std::cout` 调试，生产环境移除
