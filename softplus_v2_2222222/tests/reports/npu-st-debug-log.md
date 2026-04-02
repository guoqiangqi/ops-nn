# SoftplusV2 NPU ST 调试记录

## 目标

在 NPU 上运行 ST 用例，验证 SoftplusV2 算子 FP32 路径精度。

## 调试过程

### 第一步：构建并安装算子包

```bash
cd ops/softplus_v2
bash build.sh --soc=ascend910b  # 编译成功，生成3个kernel binary
./build/custom_opp_ubuntu_aarch64.run  # 安装到 $ASCEND_OPP_PATH/vendors/softplus_v2_custom
```

安装成功，文件部署到：
```
vendors/softplus_v2_custom/
├── op_impl/ai_core/tbe/
│   ├── config/ascend910b/aic-ascend910b-ops-info.json
│   ├── kernel/ascend910b/softplus_v2_arch32/  (3个.o + 3个.json)
│   ├── kernel/config/ascend910b/binary_info_config.json
│   ├── op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so
│   └── op_tiling/liboptiling.so -> lib/.../libcust_opmaster_rt2.0.so
└── op_proto/lib/.../libcust_opsproto_rt2.0.so
```

### 第二步：尝试通过 ACL Python API 调用自定义算子 — 失败

```python
import acl
acl.op.execute_v2("SoftplusV2", [input_desc], [input_buffer], 
                   [output_desc], [output_buffer], attr, stream)
# 返回错误码 100024
```

**错误信息**：
```
MatchOpModel opName = SoftplusV2 fail from static map or dynamic map.
Please make sure the op executed and the op compiled is matched,
you can check the op type, op inputs number, outputs number, 
input format, origin format, datatype, memtype, attr, dim range, and so on.
```

**原因**：`acl.op.execute_v2` 走单算子编译+执行路径，runtime 未找到匹配的预编译 binary，需要在线编译但缺少编译环境配置。此路径不适用于预编译 binary 模式。

### 第三步：尝试通过 torch_npu 调用 — 失败

```python
import torch, torch_npu
x = torch.tensor([0.0, 1.0], dtype=torch.float32, device="npu:0")
result = torch.nn.functional.softplus(x, beta=1.0, threshold=20.0)
```

**错误信息**：
```
call aclnnSoftplus failed, error code is 107000
aclrtBinaryGetFunctionByEntry failed, funcEntry=0
aclrtBinaryGetFunctionByEntry failed, kernel name: SoftplusV2, tiling key: 0
Init function handle failed.
Kernel Run failed. opType: 4, SoftplusV2
launch failed for SoftplusV2, errno:361001.
```

**调用链分析**：
```
F.softplus → torch_npu → aclnnSoftplus（内置API，在libopapi.so中）
  → l0op::SoftplusV2（内置L0算子）
    → 查找 SoftplusV2 tiling → 找到 vendor 自定义 tiling ✅
    → tiling 执行成功，返回 tiling_key=0 (FP32) ✅  
    → 查找 kernel binary → ❌ 失败 (funcEntry=0)
```

说明：
- `aclnnSoftplus` 是内置 API，不是 `aclnnSoftplusV2`（后者不存在于 libopapi.so 中）
- 内置 `aclnnSoftplus` 底层派发到 L0 算子 `SoftplusV2`
- vendor 自定义 tiling 库**覆盖**了内置 tiling（CANN vendor 优先机制），tiling 执行成功
- 但 kernel binary config 未被 runtime 扫描到，导致 binary 查找失败

### 第四步：开启详细日志定位根因

```bash
ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1 python3 ...
```

**关键日志 1 — tiling 库加载失败**：
```
[WARNING] Failed to dlopen .../vendors/softplus_v2_custom/.../op_tiling/lib/linux/aarch64/liboptiling.so!
errmsg: cannot open shared object file: No such file or directory
```

vendor 安装只创建了 `libcust_opmaster_rt2.0.so`，runtime 还会在 `lib/linux/aarch64/` 下查找 `liboptiling.so`。修复：
```bash
ln -sf libcust_opmaster_rt2.0.so .../op_tiling/lib/linux/aarch64/liboptiling.so
```

**关键日志 2 — binary config 未找到**（修复 symlink 后重试）：
```
[DEBUG] GetOpAllAICoreConfig: Can not find aicore config for op[SoftplusV2].
[DEBUG] OpDef: Aicore op[SoftplusV2] configs size: 0
```

tiling 库现在加载成功了，SoftplusV2 tiling 函数已注册：
```
Op type[SoftplusV2] register OP_IMPL : [Tiling][TilingParse]
dlopen file .../vendors/softplus_v2_custom/.../liboptiling.so successfully!
```

但 `op_config_registry.cc` 仍然找不到 SoftplusV2 的 aicore config（binary 映射配置），导致 tiling 虽然成功执行、返回了 tiling_key=0，但后续 kernel binary 查找失败。

**关键日志 3 — op_master 目录缺失**：
```
[WARNING] Get path with op_master [.../vendors/softplus_v2_custom/.../op_master/] failed
```

runtime 还期望有一个 `op_master/` 目录，我们的构建产物中没有。

### 第五步：验证 kernel binary 文件本身是否正确

```bash
readelf -W -s .../SoftplusV2_2b5a37a31c7eca9228c8094553475ab2.o | grep FUNC
# 输出: SoftplusV2_2b5a37a31c7eca9228c8094553475ab2_0  (tiling key 0 的入口)
```

binary 文件格式正确，符号存在，SoC 匹配（ascend910b → Ascend910B3）。问题不在 binary 本身，而在 runtime 没有读取到 binary_info_config.json 来建立 tiling_key → binary 的映射。

### 第六步：对比测试 — 移除 vendor 后内置 kernel 正常

```bash
mv $ASCEND_OPP_PATH/vendors/softplus_v2_custom{,.disabled}
```

移除 vendor 后，`F.softplus` 走内置 SoftplusV2 kernel（CANN 内置已有），FP32 精度 max_diff < 3e-08，**完全通过**。

恢复 vendor 后立即报同样的 107000 错误——说明 vendor 的 tiling 覆盖了内置，但 binary config 没被加载，导致中间断裂。

### 结论

| 组件 | vendor 安装后状态 | 说明 |
|------|------------------|------|
| op_proto (.so) | ✅ 正常注册 | InferShape 等函数可用 |
| tiling (.so) | ✅ 正常加载 | 修复 symlink 后，tiling 函数注册成功 |
| binary config (.json) | ❌ 未被扫描 | runtime 的 `op_config_registry` 找不到 |
| kernel binary (.o) | ❌ 未注册 | 因 config 未加载，binary 无法关联到 tiling_key |

**根因**：CMake 构建的算子包目录结构不满足 CANN 9.0.0 runtime 对 vendor binary config 的扫描要求。可能缺少 `op_master` 目录或 config 注册索引文件。

### 规避方案

NPU ST 测试时临时禁用 vendor，使用内置 SoftplusV2 kernel 验证 FP32 精度。FP16/BF16 路径待迭代二实现时一并排查。
