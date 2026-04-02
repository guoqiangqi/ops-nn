# MatMulV3 Kernel 拆分修改总结

## 修改概述

按照方案一，成功将 `mat_mul_deterministic_splitk_kernel.h` 和 `mat_mul_unaligned_deterministic_splitk_kernel.h` 中的通用 kernel 拆分成 4 个格式专用的 kernel。

## 修改的文件

### 1. mat_mul_deterministic_splitk_kernel.h

#### 新增内容

##### 1.1 辅助结构体：`DeterministicSplitKComputeParams`
```cpp
template <FIXPIPE_OPT_SELECT FIXPIPE_OPT>
struct DeterministicSplitKComputeParams {
    bool orderNMFlag;
    bool orderFlag;
    bool isL2cacheSplit;
    uint64_t singleSize;
    uint64_t coreSize;
    uint64_t cnt;
    uint64_t mCnt;
    uint64_t nCnt;
    uint64_t alignedSingleCoreM;
    uint64_t alignedM;
    uint64_t alignedN;
    uint64_t vIndex;
    
    __aicore__ inline DeterministicSplitKComputeParams(const TCubeTiling& tiling);
};
```
**作用**：封装公共的参数计算逻辑，减少代码重复。

##### 1.2 AIV 核处理函数：`ProcessDeterministicSplitK_AIV`
```cpp
template <class C_TYPE, FIXPIPE_OPT_SELECT FIXPIPE_OPT>
__aicore__ inline void ProcessDeterministicSplitK_AIV(
    GM_ADDR cGM, GM_ADDR mmGM, const TCubeTiling& tiling,
    const DeterministicSplitKComputeParams<FIXPIPE_OPT>& params,
    TPipe& que, uint8_t enAtomic);
```
**作用**：提取 AIV 核的公共处理逻辑，所有格式共享。

##### 1.3 四个格式专用 Kernel

1. **`MatMulKernelDeterministicSplitK_ND_ND`**：ND + ND 格式专用
   - 直接使用原始的 A_TYPE 和 B_TYPE
   - 无需运行时格式判断

2. **`MatMulKernelDeterministicSplitK_NZ_ND`**：NZ + ND 格式专用
   - A 矩阵转换为 NZ 格式：`using aType = MatmulType<A_TYPE::pos, CubeFormat::NZ, typename A_TYPE::T, A_TYPE::isTrans>;`
   - B 矩阵保持 ND 格式

3. **`MatMulKernelDeterministicSplitK_ND_NZ`**：ND + NZ 格式专用
   - A 矩阵保持 ND 格式
   - B 矩阵转换为 NZ 格式：`using bType = MatmulType<B_TYPE::pos, CubeFormat::NZ, typename B_TYPE::T, B_TYPE::isTrans>;`

4. **`MatMulKernelDeterministicSplitK_NZ_NZ`**：NZ + NZ 格式专用
   - A 和 B 矩阵都转换为 NZ 格式

##### 1.4 保留的通用 Kernel
- 原有的 `MatMulKernelDeterministicSplitK` 保持不变，用于向后兼容
- 内部仍然使用运行时判断选择格式

### 2. mat_mul_unaligned_deterministic_splitk_kernel.h

#### 新增内容

##### 2.1 辅助结构体：`UnAlignedDeterministicSplitKComputeParams`
```cpp
template <FIXPIPE_OPT_SELECT FIXPIPE_OPT>
struct UnAlignedDeterministicSplitKComputeParams {
    // 包含所有 DeterministicSplitKComputeParams 的字段
    uint64_t c0Size;
    uint64_t alignedOriM;
    uint64_t alignedOriN;
    uint64_t alignedKaSize;
    uint64_t alignedKbSize;
    uint64_t originM;
    
    __aicore__ inline UnAlignedDeterministicSplitKComputeParams(const TCubeTiling& tiling, bool transA, bool transB);
};
```
**作用**：UnAligned 版本的参数计算，包含额外的对齐参数。

##### 2.2 AIV 核处理函数：`ProcessUnAlignedDeterministicSplitK_AIV`
```cpp
template <class A_TYPE, class B_TYPE, class C_TYPE, FIXPIPE_OPT_SELECT FIXPIPE_OPT>
__aicore__ inline void ProcessUnAlignedDeterministicSplitK_AIV(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR mmGM, 
    const MatmulTilingData& matmulTilingData,
    const UnAlignedDeterministicSplitKComputeParams<FIXPIPE_OPT>& params,
    TPipe& que, uint8_t enAtomic, GM_ADDR alignedworkspaceGM);
```
**作用**：提取 UnAligned 版本的 AIV 核公共处理逻辑，包含 ND2NZ 转换。

##### 2.3 四个格式专用 UnAligned Kernel

1. **`MatMulUnAlignedKernelDeterministicSplitK_ND_ND`**：ND + ND 格式专用
2. **`MatMulUnAlignedKernelDeterministicSplitK_NZ_ND`**：NZ + ND 格式专用
3. **`MatMulUnAlignedKernelDeterministicSplitK_ND_NZ`**：ND + NZ 格式专用
4. **`MatMulUnAlignedKernelDeterministicSplitK_NZ_NZ`**：NZ + NZ 格式专用

##### 2.4 保留的通用 UnAligned Kernel
- 原有的 `MatMulUnAlignedKernelDeterministicSplitK` 保持不变

## 修改优势

### 1. 性能优化
- **消除运行时判断**：每个格式专用 kernel 在编译时就确定了格式，无需运行时判断
- **编译器优化**：编译器可以对每个格式进行更激进的优化
- **减少分支预测失败**：避免了运行时的 if-else 分支

### 2. 代码质量
- **减少代码重复**：通过辅助结构体和公共函数提取重复逻辑
- **提高可维护性**：每个格式独立，修改一个不影响其他
- **增强可读性**：清晰的函数命名和注释

### 3. 向后兼容
- 保留原有的通用 kernel，确保现有代码不受影响
- 可以逐步迁移到格式专用 kernel

## 使用方法

### 当前状态
- 修改完成后，系统仍然使用原有的通用 kernel
- 格式专用 kernel 已经定义好，但还没有被调用

### 下一步操作
需要在以下文件中添加格式专用 kernel 的调用：

1. **matmul_v3_common.h**
   - 添加新的枚举值（如示例文件所示）

2. **matmul_v3_base_tiling.cpp**
   - 在 `DoTilingKey()` 函数中根据 `isNzA` 和 `isNzB` 设置对应的 FixOpti 值

3. **mat_mul_v3.cpp**
   - 在模板分支中添加新的格式专用 kernel 调用

## 代码统计

### mat_mul_deterministic_splitk_kernel.h
- 新增行数：约 400 行
- 新增函数：6 个（1 个辅助结构体 + 1 个公共函数 + 4 个格式专用 kernel）
- 保留函数：1 个（原有通用 kernel）

### mat_mul_unaligned_deterministic_splitk_kernel.h
- 新增行数：约 500 行
- 新增函数：6 个（1 个辅助结构体 + 1 个公共函数 + 4 个格式专用 kernel）
- 保留函数：1 个（原有通用 kernel）

## 测试建议

### 1. 功能测试
- 测试所有 4 种格式组合（ND+ND, NZ+ND, ND+NZ, NZ+NZ）
- 测试不同的矩阵尺寸
- 测试不同的数据类型（FP16, BF16, FP32）

### 2. 性能测试
- 对比格式专用 kernel 和通用 kernel 的性能
- 测试 L2cache 切分和非切分两种模式
- 测试 AIV 和 AIC 两种核类型

### 3. 兼容性测试
- 确保原有通用 kernel 仍然正常工作
- 验证向后兼容性

## 注意事项

1. **编译时间**：由于增加了模板实例化，编译时间可能会增加
2. **二进制大小**：生成的二进制文件可能会变大
3. **内存占用**：每个格式专用 kernel 都会占用一定的代码空间
4. **测试覆盖**：需要充分测试所有格式组合

## 总结

成功按照方案一将两个 kernel 文件拆分成格式专用的版本，主要特点：

✅ 消除了运行时的格式判断  
✅ 提取了公共逻辑，减少代码重复  
✅ 保持了向后兼容性  
✅ 为后续的性能优化奠定了基础  

现在可以继续进行 tilingKey 机制的修改，使系统能够根据格式选择最优的 kernel。

🎯
