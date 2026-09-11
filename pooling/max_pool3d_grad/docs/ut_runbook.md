# MaxPool3DGrad UT 运行手册

> 位置：`ops-nn/pooling/max_pool3d_grad`。下次说"跑 UT"直接按此执行，坑都已踩平。

## 一、标准运行流程（三条命令）

```bash
# 1. Configure（UT 模式：必须带这几个 flag，否则 make 找不到目标）
cmake -S . -B build \
  -DENABLE_UT_EXEC=FALSE \
  -DENABLE_TEST=TRUE \
  -DOP_HOST_UT=TRUE \
  -DASCEND_COMPUTE_UNIT=ascend950 \
  -DASCEND_OP_NAME=max_pool3d_grad \
  -DENABLE_BINARY=TRUE \
  -DBUILD_PATH=/mnt/workspace/gitCode/cann/ops-nn/build

# 2. 重建目标（两连，缓存极易骗人，见坑#6）
rm -f build/tests/ut/op_host/nn_op_host_ut
make -C build nn_op_tiling_ut_static_lib -j16 2>&1 | grep -cE "error:"
make -C build nn_op_host_ut -j16 2>&1 | grep -cE "error:"

# 3. 运行
./build/tests/ut/op_host/nn_op_host_ut --gtest_filter="MaxPool3DGradNdhwcBigTiling.*"   # 只跑大 kernel tiling
./build/tests/ut/op_host/nn_op_host_ut                                                    # 全量（当前 22 个）
```

**重要**：每次跑 kernel 二进制构建（`bash build.sh --opkernel ...`）之后，build 目录会被重新
configure，UT 目标会消失，**必须重新执行第 1 步**。反之跑 UT 前也别刚跑过 opkernel。

## 二、二进制/编译验证（与 UT 分开）

```bash
bash build.sh --opkernel --soc=ascend950 --ops=max_pool3d_grad --ccache=on 2>&1 | grep -E "SUCCESS|FAILED"
# 期望两行 SUCCESS：Build libs ophost_nn + Build binary
```

真编译错误常被 `ld.lld: cannot open *.o` 掩盖（FATBIN 阶段的连锁错），真错误要往前翻：
`grep -B10 "Error 1" ... | grep "error:"`，或看 `build/binary/ascend950/bin/build_logs/*.log`。

## 三、已踩过的坑（按出现频率排序）

### 坑 1：CMake reconfigure 丢失（最高频）
- **现象**：`make: *** No rule to make target 'nn_op_host_ut'`
- **原因**：`build.sh --opkernel` 或其他构建流程重新 configure 过 build 目录，UT 开关被关
- **解法**：重跑第一节第 1 步。**不要** `rm -rf` 删 CMake 子目录（会把 build.make 一起删掉，
  之后连 make 目标文件都不存在，必须再 reconfigure 才能救回）

### 坑 2：tiling UT 的 fixture 必须带 version/NpuArch 资源
`max_pool3d_grad` 的所有 tiling 模板（base 继承链 + SIMT）第一道闸门是
`IsRegbaseSocVersion`（只认 `DAV_3510/DAV_5102`）。fixture 必须加：

```cpp
std::map<std::string, std::string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
std::map<std::string, std::string> npuArchInfos = {{"NpuArch", "3510"}};
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuArchInfos);
```
否则所有模板 PARAM_INVALID 轮空，最终 GRAPH_FAILED，且**毫无日志**（这就是当初三次
`GetShapeAttrsInfo enter` 后无声失败的原因）。参考样板：
`pooling/adaptive_avg_pool3d/tests/ut/op_host/arch35/test_adaptive_avg_pool3d_regbase_tiling.cpp:109-136`

### 坑 3：StorageShape 的 storage 维度必须填真实值
```cpp
gert::StorageShape xShape = {{1, 8, 8, 8, 32}, {1, 8, 8, 8, 32}};   // ✅ 两维都填
gert::StorageShape xShape = {{1, 8, 8, 8, 32}, {}};                   // ❌ storage 空 → tiling 读到 1 维
```
（infershape UT 可以只填 origin，tiling UT 读 `GetStorageShape()`，必须填全。）

### 坑 4：UT 里的 shape 数据必须满足 grad 输出公式（base 校验会硬失败）
`CheckInputValid`（tiling_base.cpp:363）按 padding 模式验证 grads 维度，公式：

```
VALID:      out = (x - k + s) / s
SAME:       out = ceil(x / s)
CALCULATED: out = (x + 2*pad - dilation*(k-1) - 1) / s + 1    ← 注意 dilation 项，容易漏算
```
算错的现象：`tiling` 返回 GRAPH_FAILED 且整个 registry 直接终止（第一个模板硬失败会拦住
后面所有模板，`CheckInputValid` 属于硬失败）。对不上时先自己代公式验算 shape。

### 坑 5：registry 的失败语义——只有 PARAM_INVALID 才轮询
`TilingRegistry::DoTilingImpl`（common/inc/op_host/tiling_templates_registry.h:113-121）：
模板返回 `GRAPH_PARAM_INVALID`（IsCapable false）→ 试下一个；返回其他任何值（包括
GRAPH_FAILED）→ **立即终止整个 tiling**。所以：
- tiling 整体失败但想看是哪个模板挂的 → 给各模板的 `GetShapeAttrsInfo`/`IsCapable` 加 printf
- 新模板的公共校验（base GetShapeAttrsInfo）对不该接的格式也会跑（base 不区分格式），
  只有 IsCapable 才拒——所以 base 里的硬失败会**连累所有兄弟模板**

### 坑 6：增量编译缓存骗人（第二高频）
- **现象**：改了 tiling 代码，加了 printf，重跑 UT 打点不出现
- **原因**：`nn_op_tiling_ut_static_lib` 的 .o 没重编（ccache/时间戳判断失误）
- **解法**：`touch` 源文件或删 `build/pooling/.../CMakeFiles/nn_op_tiling_ut_cases_obj.dir`
  （删后必须 reconfigure，见坑 1），再两连 make

### 坑 7：编译器/后端限制（写 kernel 时）
- **`__aicore__` 函数内禁 int64 标量除法**：`GetUintDivMagicAndShift` 内部 `1l` 除法深层内联
  后触发 `Div of bitwidth greater than 32 not supported`（bisheng 后端）。向量除法用原生 b32
  `Reg::Div`；标量除法操作数转 int32
- **VEC 循环变量必须 uint16_t**（ccec 硬约束）
- **`UpdateMask` 要传左值**：先 `uint32_t maskCount = vc;` 再传，不能传右值临时量
- **`DataCopyExtParams.blockCount` 是 uint16_t**：注意 narrowing
- **`Gather/Scatter` 不存在**：正确 API 是 `DataCopyGather/DataCopyScatter`，索引要
  `(Reg::RegTensor<uint32_t>&)` 强转；fp16/bf16 还要 u16 Pack/UnPack（castTraitU32U16）
- **`LoadOneElement/StoreOneElement` 是 BRC 广播语义**（单元素播满寄存器），NDHWC 多通道
  场景必须用 `LoadAlign/StoreUnAlign` 向量读写

### 坑 8：pre-commit 提交链
- commit 静默 rollback 后 `git status` 出现 `MM`：hook auto-fix 与暂存冲突 → 先
  `pre-commit run --files <files>` 让它修完，再 `git add` 再 commit
- **CRLF 陷阱**：`max_pool3d_grad_tiling_base.cpp` 等文件是 CRLF 行尾，python 脚本编辑会
  存成 LF，产生整文件假 diff（500+ 行）。改这类文件前先 `file xxx.cpp` 确认，改完用二进制
  方式恢复行尾
- **codespell**：变量名 h*mp 型会被判成 html 拼写错误（如 hT mp），改名加 Reg 后缀规避

## 四、当前测试资产清单

| 套件 | 文件 | 用例数 | 断言要点 |
|---|---|---|---|
| InferShape | `tests/ut/op_host/test_max_pool3d_grad_infershape.cpp` | 20 | 输出 shape 推导 |
| 大 kernel tiling | `tests/ut/op_host/arch35/test_max_pool3d_grad_ndhwc_big_tiling.cpp` | 2 | tiling 成功、key=513、blockDim>0、D/H/W/C=输入、isBigKernel=1、核间纯 N 切 |
| 调试日志 | tiling_base.cpp + big tiling + UT 内保留的 `[DBG]` printf | - | 定位模板分发链路用，勿删 |

大 kernel tiling UT 的两个用例（造数据时的模板）：
- `big_kernel_overlap_small_c_fp16`: x={1,8,8,8,32}, k=6³, s=2, CALCULATED pads=0, grad={1,2,2,2,32}
- `big_kernel_overlap_stride2_fp16`: x={1,10,10,10,16}, k=6³, s=2, SAME, grad={1,5,5,5,16}

## 五、模板注册现状（IsCapable 拒收会回落 SIMT，是安全兜底）

| 优先级 | 模板 | 接客条件 |
|---|---|---|
| 0 | MaxPool3DGradNCDHWSmallKernelTiling | NCDHW 小 kernel |
| 1 | **MaxPool3DGradNDHWCBigKernelTiling** | NDHWC + cX≤vReg/2 + kv≥128 + 纯 overlap + hw 面 grad+index < UB/2 |
| 2 | MaxPool3DGradNDHWCSmallKernelTiling | NDHWC 小 kernel（大 kernel shape 拒收） |
| 6 | MaxPool3DGradSimtTiling | 兜底 |
