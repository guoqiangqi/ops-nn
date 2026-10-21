# INTrainingUpdateGrad 已修复问题清单

> 分支：`updateGrad`（ops-nn-2），基线 `8fb8d3a76`，共 7 笔功能提交 + 1 笔回退
> 行号以当前 HEAD `42dd6e3d5` 为准；文件路径省略前缀 `norm/in_training_update_grad/`

## 一、P1 算子缺陷（上板实证）

### 1. 逐行向量寄存器加载未 32B 对齐，合法输入设备崩溃（原 88% 崩溃率）
- **现象**：`C0*sizeof(T)` 非 32B 倍数且 `reduceR>1` 时 `EZ9999 aivec errcode 340`（VEC 访问 UB 未对齐），kernel/GEIR 双通路复现
- **修改**：
  - `op_kernel/arch35/in_training_update_grad_common.h:33-96` —— 新增 `UB_ALIGN_BYTES`、`RowStrideElems()`（32B 填充行距）、`CopyInRowsPadded()`（逐行 DataCopyPad，目的端按 `CeilAlign(blockLen,32B)` 递进）；`:251-254` AccumulateGroupC0 行偏移 `r*c0` → `r*RowStrideElems(c0,sizeof(T))`
  - `op_kernel/arch35/in_training_update_grad_full_load.h:38,54,98-110` —— `c0Stride_` 成员、缓冲按填充行距分配、非对齐形状逐 D-slice 拷贝（对齐形状保留原单描述符路径）
  - `op_kernel/arch35/in_training_update_grad_stream.h:39,55-56,152-163` —— 同上
  - `op_host/arch35/in_training_update_grad_tiling_arch35.cpp:355,426` —— 容量按 `CeilAlign32(C0*elemSize)` 记账
- **验证**：571 例上板 0 崩溃（原 460+29 例崩溃）

### 2. Kahan 补偿项 inf 中毒，极值输入输出 NaN（golden 为 ±Inf）
- **现象**：运行和饱和 ±Inf 后补偿项 `c=(t-sum)-y=∓Inf` 逃过仅拦 NaN 的旧守卫，下一行 `t=±Inf∓Inf=NaN` 永久污染；L0_028 全量 810/810、L1_048 全量 743225/743225 分歧
- **修改**：`op_kernel/arch35/in_training_update_grad_common.h:226-233,266-268,275-277` —— 守卫扩展为非有限（nan/±inf）清零，有限性以 `(c-c)==0` 判定（inf-inf 与 nan-nan 均为 nan）
- **验证**：fix3 极值/非有限用例 69 PASS / 0 FAIL（修复前 52 例失败）

### 3. 巨方差 rsqrt 次正规清零，rstd=0、res_gamma 输出 0
- **现象**：`var≈FLT_MAX` 时先 `1/var` 后开方，`1/var=2.9e-39` 落入 fp32 次正规（<1.18e-38）被清零；golden=1.55e25 vs npu=0
- **修改**：`op_kernel/arch35/in_training_update_grad_common.h:149-167` —— 种子改为先 `Sqrt(var)` 再取倒数（`[eps, FLT_MAX]` 全程正规）；牛顿残差由 `var*(1/var-rstd²)` 改为直接 `1-var*rstd²`（消除同一 1/var 依赖，该路径会使巨方差 rstd 减半）
- **验证**：同上（69/69 极值用例转好）

### 4. C0>64 输出截断/设备错误（82 例中 79 失败，dump 实证仅前 64 lane 被计算）
- **修改**：`op_host/arch35/in_training_update_grad_tiling_arch35.cpp:54,231-236` —— tiling 共享门 `C0 ≤ MAX_C0_LANES(64)` 受控拒绝；`op_host/in_training_update_grad_infershape.cpp:37,85-88` —— Host 门同源校验
- **验证**：fix2/fix3 全部 `INVALID_TILING` 受控拒绝，无静默错值

### 5. InferShape 拒绝混合未知秩输入，与动态秩声明矛盾（GEIR 33 例误拒，25 例证明输入合法）
- **修改**：`op_host/in_training_update_grad_infershape.cpp:66-77` —— 透传门对 x/variance/mean 补齐 `IsUnknownRank` 判断（原仅 `IsUnknownShape`，不认纯 `[-2]` 秩标记）
- **验证**：fix3 GEIR 无此类失败

## 二、P1 静态代码问题

### 6. uint32 窄化回绕族（维度乘积超 2^32 时偏移/步长回绕）
- **修改**：`op_host/arch35/in_training_update_grad_tiling_arch35.cpp:237-253` —— 逐对商判（`pairFits`，先证因子在界再相乘），覆盖 H*W/D*H*W/N*C1/H*W*C0/N*C1*C0；`op_host/in_training_update_grad_infershape.cpp:97-123` —— Host 门镜像；`:351-356`（tiling）FullLoad 聚合拷贝 srcStride 字节超限降级 Stream
- **验证**：UT `reject_blockLenElem_over_uint32`、`reject_int64_overflowing_dims`（H=W=2^40 旧代码 UB 处）

### 7. uint32 加法回绕残余（组循环/分块循环零执行、输出静默全 0）
- **修改**：`op_kernel/arch35/in_training_update_grad_common.h:58-62` —— `CeilDiv` 内部 uint64 商计算（`a+b-1` 在 numHW→2^32 时回绕）；`op_kernel/arch35/in_training_update_grad_full_load.h:76-79`、`op_kernel/arch35/in_training_update_grad_stream.h:78-81` —— 尾核 `endGroup = startGroup + perCoreGroups_` 改 64 位求和后钳制
- **验证**：推导证明 + 构建通过（触发需 groupNum=2^32-1 边界）

### 8. int64 先乘后比（极端维度下乘积溢出 UB、判定不可靠）
- **修改**：同 #6 的 `pairFits` 逐对商判重构（先判界后相乘），tiling 与 infershape 两侧
- **验证**：UT `reject_int64_overflowing_dims`（2 例见证）

### 9. Host InferShape/InferDataType 校验缺失（非法输入放行至 tiling 才拒）
- **修改**：`op_host/in_training_update_grad_infershape.cpp:66-136` —— 补秩 6、`x==dy`、`variance/mean==(N,1,C1,1,1,C0)`、正性（N/C1/C0>0、D/H/W≥0）、C0≤64、uint32 包络；InferDataType 补 dy∈{fp16,fp32}、x 同 dtype、参数 fp32；unknown rank/-1 动态维保持 variance 透传
- **验证**：UT 新增 5 例拒绝 + 3 例透传/通过

### 10. TilingKey 双份独立维护 + 入口无 else 兜底（漂移即派发失配、静默不执行）
- **修改**：`op_kernel/arch35/in_training_update_grad_tiling_data.h:23-29` —— 三键值迁至共享头（`InTrainingUpdateGradKeys` + distinct `static_assert`）；`op_kernel/in_training_update_grad.cpp:25,37-51` —— 删除 `#define` 三份，改 `Keys::` 同源引用，else 行为显式化（布局未知时保持输出未写）；`op_host/arch35/in_training_update_grad_tiling_arch35.cpp:62-63` —— Host 本地 constexpr 删除，`GetTilingKey` 同源（`:313,383,447`）
- **验证**：构建通过，三 tiling 键派发路径不变

## 三、P2 资料 / 测试资产

### 11. README 输入契约缺失（新约束未文档化）
- **修改**：`README.md:97-100` —— 补 C0≤64、uint32 维度乘积包络、动态 Shape/Rank 行为三条约束
- **验证**：公共校验器 full 模式 PASSED

### 12. README 术语与残留
- **修改**：`README.md:106` —— "图模式"→"GE图模式"；`README.md:29` —— style 属性 `undefined;` 清除

### 13. 设计文档与内核行为不符 + file:line 失配
- **修改**：`docs/in_training_update_grad_design.md:47` —— rsqrt 守卫按实际行为改写（sqrt-first 次序、FLT_MAX 哨兵语义）；`:131` —— Kahan 守卫更新为非有限清罚描述；全文 file:line 按当前源码刷新

### 14. gen_generalization.py 容量公式未随 A 组更新（分流边界偏宽）+ nonfinite 档缺失
- **修改**：`tests/assets/gen_generalization.py:116-117,127-129` —— full_load_fits 同步（32B 填充行距 + rstd/Kahan 补偿）；`:65` —— RMAX 984/1968→980/1961；`:310-321,346-350` —— 新增 DFX nonfinite 档（3 形状×2 dtype，golden 注入钩子可触发）
- **验证**：生成器实测 6 例 `_nonfinite` 用例，边界值 980/1961 校准

### 15. golden.py 悬空引用（出处文档不存在，精度档位策略不可追溯）
- **修改**：`tests/assets/golden.py:25,59,83` —— 三处 `ttk_golden_logic.md` 改自包含描述；`:172,175` —— 两处 "01 §3.3" 改接口调研结论表述

### 16. 3 个 CMakeLists 许可证头不合规（oat-check 阻断提交）
- **修改**：`tests/CMakeLists.txt`、`tests/ut/CMakeLists.txt`、`tests/ut/op_host/CMakeLists.txt`（各文件头 1-9 行）—— 换为仓库标准 CANN 头

### 17. infershape 许可证头笔误（oat-check 阻断）
- **修改**：`op_host/in_training_update_grad_infershape.cpp:5` —— "should not"→"may not"

### 18. 样例 GenOnesData nothrow new 未判空 + 堆缓冲未释放
- **修改**：`examples/test_geir_in_training_update_grad.cpp:77-79`（判空返回 FAILED）、`:85`（`delete[] pData`，Tensor 构造为拷贝语义）

### 19. 3 个交付源文件不符 clang-format
- **修改**：`op_host/arch35/in_training_update_grad_tiling_arch35.cpp`、`op_host/in_training_update_grad_infershape.cpp`、`op_kernel/arch35/in_training_update_grad_common.h` —— `clang-format -i` 整改

## 四、平台适配

### 20. 新增 ascend350 平台支持（ops-cv#1163 模式）
- **修改**：`op_host/CMakeLists.txt:12-13` —— `SUPPORT_COMPUTE_UNIT "ascend950" "ascend350"`；`op_kernel/CMakeLists.txt:12` —— `COMPUTE_UNITS` 同步；`op_host/in_training_update_grad_def.cpp:63` —— `AddConfig("ascend350")`；`op_host/config/ascend350/in_training_update_grad_binary.json`（新增，与 950 同内容，同 dav_3510 架构）
- **验证**：`--soc=ascend350` 二进制（fp16/fp32 两变体）与安装包构建成功；950 回归通过

## 五、已裁定不修改项

| 项 | 裁定 | 依据 |
|---|---|---|
| 9 例 rmse 比值阈值边缘 | **比较标准噪声地板病态，非内核缺陷** | NPU 误差=fp32 1 ULP（L1_372 单元素反解）；rmse 分母夹底量纲错配（分子随 \|golden\| 缩放、分母固定 6.1e-05）；修复归属 TTK cross_check |
| 40 例 dyn+oom 插桩 VEC_ERROR | TTK dyn_op 编译管线问题（同用例 cst/bin/GE te_ 全 PASS，去插桩 PASS） | 移交 TTK/编译器团队 |
| canndev 兼容性基线 | 环境限制（仓库下线） | issue #61/#56 |
| README 产品支持表 | 已回退（`42dd6e3d`），保持原标注 | 用户指示 |
