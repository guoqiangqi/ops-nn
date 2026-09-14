# FusedLinearOnlineMaxSum ascend950 移植方案

## 一、现状分析

| 维度 | arch22 (现状) | arch35 (目标) |
|------|--------------|--------------|
| Kernel入口 | `GET_TILING_DATA` | `InitSocState()` + `REGISTER_TILING_DEFAULT` + `GET_TILING_DATA_WITH_STRUCT` |
| 核间同步 | `CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>` | `CrossCoreSetFlag<SYNC_MODE4, PIPE_FIX>` (或 `PIPE_MTE3/MTE1`) |
| 编译选项 | 无特殊选项 | `--cce-no-dcache-flush` `-DENABLE_CV_COMM_VIA_SSBUF=true` |
| Tiling数据 | `BEGIN_TILING_DATA_DEF` 宏定义 | `#pragma pack` 纯struct + `REGISTER_TILING_DEFAULT` |
| MatmulImpl | 可用 | 可用 (quant_batch_matmul_v3 arch35已验证) |
| MIX_AIC_1_2 | 可用 | 可用 (rotate_quant arch35已验证) |
| ASCEND_IS_AIV/AIC | 可用 | 可用 |
| SyncAll/CrossCore | 可用 | 可用 (需SYNC_MODE4) |

## 二、移植策略

分离arch35 kernel入口 + 共享header条件编译。

参考 `fused_mat_mul` 模式：arch22代码不动，新增arch35入口和tiling数据，kernel header通过 `__NPU_ARCH__` 条件编译处理差异。

## 三、改动清单（7项）

### 1. 新增 `op_kernel/arch35/fused_linear_online_max_sum_tiling_data.h`

- 定义 `#pragma pack(push, 8)` 纯struct，字段与arch22的 `FusedLinearOnlineMaxSumTilingData` 一一对应
- 包含 `TCubeTiling mmTiling` 嵌套字段
- 参考: `matmul/fused_mat_mul/op_kernel/arch35/fused_mat_mul_tiling_data.h`

### 2. 新增 `op_kernel/arch35/fused_linear_online_max_sum.cpp`

- arch35 kernel入口：`InitSocState()` -> `REGISTER_TILING_DEFAULT` -> `GET_TILING_DATA_WITH_STRUCT` -> 调用 `FusedLinearOnlineMaxSumOp::Init/Process`
- 参考: `matmul/rotate_quant/op_kernel/arch35/rotate_quant.cpp`

### 3. 修改 `op_kernel/fused_linear_online_max_sum.h`

- SYNC_MODE: 增加 `#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510` 条件，arch35使用 `SYNC_MODE4=4`，arch22保持 `SYNC_MODE2=2`
- Tiling数据访问: arch35 include arch35 tiling data header；arch22保持现状
- MatmulConfig: `matmulCFGUnitFlag` 的 `unitFlag` 参数在arch35下可能需调整，需编译验证
- 影响：约5-10处条件编译，核心计算逻辑不变

### 4. 修改 `CMakeLists.txt`

```cmake
add_kernel_sources(
    KERNEL_SRC arch35/fused_linear_online_max_sum.cpp
    COMPUTE_UNITS ascend950 ascend350
    SIMPLIFIED_KEY 1
    OPTIONS "--cce-no-dcache-flush" "-DENABLE_CV_COMM_VIA_SSBUF=true"
)
```

### 5. 修改 `op_host/fused_linear_online_max_sum_def.cpp`

- 添加 `this->AICore().AddConfig("ascend950", aicore_config);`

### 6. 新增 `op_host/config/ascend950/fused_linear_online_max_sum_binary.json`

- 从 `config/ascend910b/fused_linear_online_max_sum_binary.json` 复制并适配

### 7. 验证 tiling host代码兼容性

- 现有 `fused_linear_online_max_sum_tiling.cpp` 使用 `PlatformAscendC` 获取核数和内存，arch35下应自动返回正确值
- `MatmulApiTiling` 应能生成arch35有效的matmul tiling
- 若arch35 tiling数据struct与arch22布局不一致，需新增arch35 tiling注册代码

## 四、风险点

| 风险 | 影响 | 缓解 |
|------|------|------|
| `SYNC_MODE2`在arch35不工作 | AIC-AIV同步失败 | 条件编译切换为`SYNC_MODE4` |
| `matmulCFGUnitFlag{...,true}` (unitFlag) arch35行为不同 | matmul结果异常 | 编译验证，必要时调整config |
| arch22/arch35 tiling数据内存布局不匹配 | kernel读取tiling数据错误 | 确保struct字段顺序/类型完全一致 |
| `block_mmad_pingpong_without_que.h` 共享代码arch35分支缺失 | CopyOut路径错误 | 需评估是否触发该代码路径(当`__FIXED_POINT_ONLY_CUBE_TO_L0C__`未定义时) |
| `SetAtomicAdd<float>`在arch35无使用先例（REQUIREMENTS §8.2/§9.1 改造项3，P0） | predicted_logits 跨AIV核原子累加结果错误 | 已上板验证：ascend950 ST直调用例（run_ascend950_test.py）predicted_logits_local 精度比对通过（含多核原子累加场景），保留SetAtomicAdd方案；若后续回归异常，按REQUIREMENTS §8.2改用workspace归约/Gather+向量累加替代 |

## 五、验证步骤

1. 编译验证: `bash build.sh --soc=ascend950 --ops=fused_linear_online_max_sum`
2. ST精度验证: 运行 `tests/st/` 下的测试用例
3. UT验证: 确保arch22 UT不受影响

## 六、执行顺序

1. 新增 arch35 tiling data header
2. 新增 arch35 kernel入口cpp
3. 修改共享kernel header (条件编译)
4. 编译验证
5. 修改 CMakeLists.txt
6. 修改 def.cpp 添加 ascend950 config
7. 新增 ascend950 binary.json
8. 验证 tiling host兼容性
9. 全量验证
