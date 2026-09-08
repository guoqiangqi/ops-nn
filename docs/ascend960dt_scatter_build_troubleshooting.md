# ascend960dt Scatter 算子编译问题排查记录

> 环境：aarch64 Linux，CANN 9.2.0（`/home/developer/Ascend/cann-9.2.0`，source `ascend-toolkit/set_env.sh`）
> 仓库：ops-nn，编译命令：`bash build.sh --soc=ascend960dt --ops=scatter -j64`
> 结论：编译已打通，`[SUCCESS] Build binary success!`

## 0. 背景原理

`--soc=ascend960dt` 的处理链路：

```
build.sh (SOC_TO_ARCH: ascend960dt→9201)
  → build_env.sh (SOC_MAP: Ascend960DT→Ascend960DT_968B7)
    → asc_opc --soc_version=Ascend960DT_968B7
      ├─ ① FE/ini 平台配置检查   ($ASCEND_TOOLKIT_HOME/xxx-linux/data/platform_config/<SoC>.ini)
      ├─ ② libasc_platform.so    (TargetInit soc 白名单 + ASCInitSocSpec，均为编译期固化)
      ├─ ③ python 层检查          (is_c310() 等按 Short_SoC_version 分支)
      └─ ④ ccec 编译器            (按 ini 的 CCEC_AIC_version=dav-920r1-cube 生成指令，
                                   不校验 soc 名字，ccec 名单无 968B7 不影响)
```

---

## 1. 错误一：找不到平台配置 ini

**现象**
```
[ERROR] FE(xxxx,python3) [platform_info.cpp:183] EnsureSocVersionLoaded:
    Failed to load ini file[.../aarch64-linux/data/platform_config/Ascend910_9691.ini].
[ERROR] FE(xxxx,python3) [platform_info.cpp:1160] GetPlatformInfos:
    Cannot find platform_info by SoCVersion Ascend910_9691.
Segmentation fault (core dumped)
```

**根因**：仓库存量映射 `ascend910_96 → Ascend910_9691`，但 CANN 9.2.0 的 `platform_config/` 目录里没有该 ini。

**解决**：复制最接近的 950DT 模板改名，并同步改 ini 内 `SoC_version`：
```bash
cd /home/developer/Ascend/cann-9.2.0
cp aarch64-linux/data/platform_config/Ascend950DT_9591.ini \
   aarch64-linux/data/platform_config/Ascend910_9691.ini
cp aarch64-linux/data/platform_config/Ascend910_9691.ini \
   arm64-linux/data/platform_config/Ascend910_9691.ini
# 两个 ini 内改: SoC_version=Ascend910_9691
```

---

## 2. 错误二：TargetInit soc 白名单不通过

**现象**（ini 补上后出现的新错误）
```
[ERROR] ASCENDCKERNEL(xxxx,python3) [asc_platform_api.cpp:152][TargetInit]
    Check failed: soc_version_info.find(soc_version) != soc_version_info.end(),
    unsupported soc version.
Segmentation fault (core dumped)
```

**根因**：`soc_version_info` 白名单硬编码在
`python/site-packages/asc_op_compile_base/c_api/libasc_platform.so` 里（全 toolkit 仅此一处含 `asc_platform_api.cpp` 符号），名单中没有新 soc 名。

**定位方法**
```bash
# 确认报错符号属于哪个 so
grep -rl "asc_platform_api.cpp" /home/developer/Ascend/cann-9.2.0 --include="*.so*"
# 查看内嵌名单
strings -a libasc_platform.so | grep -E "^Ascend" | sort -u
# 确认 ccec 是否认识该 soc（决定还需不需要 patch ccec）
strings -a tools/ccec_compiler/bin/ccec | grep -E "^Ascend"
```

**解决**：等长二进制替换，借用名单中"能力对等"的芯片名占位。改前必须备份：
```bash
so=/home/developer/Ascend/cann-9.2.0/python/site-packages/asc_op_compile_base/c_api/libasc_platform.so
cp $so $so.bak
python3 -c "
data=open('$so','rb').read()
old=b'<名单内17字节占位名>\x00'
new=b'Ascend960DT_968B7\x00'      # 17字节+1，与 old 等长
assert data.count(old)==1
open('$so','wb').write(data.replace(old,new))
"
```

> ⚠️ 槽位选择有讲究，见错误四。16 字节名字（如 `Ascend950DT_950y`）放不下 17 字节的 `Ascend960DT_968B7`，17 字节槽位有 `Ascend950DT_9582x`、`Ascend950PR_957bx`。

---

## 3. 错误三：KERNEL_TYPE_AIV_ONLY not support

**现象**
```
Exception: current kernel type: KERNEL_TYPE_AIV_ONLY is not support in current core version
```

**根因**：`asc_op_compile_base/asc_op_compiler/ascendc_common_utility.py` 中
`is_c310()` 只认 `Short_SoC_version in ["Ascend950", "Ascend350"]`。9691 实验时 ini 里写的是 `Short_SoC_version=Ascend910_96`，判定不中走到 else 分支直接 raise。

**解决（两种取其一）**
- 方案 A（9691 实验采用）：ini 里 `Short_SoC_version=Ascend950`
- 方案 B（960DT 采用，语义更正确）：改 python 名单，备份后加一项：
```bash
py=/home/developer/Ascend/cann-9.2.0/python/site-packages/asc_op_compile_base/asc_op_compiler/ascendc_common_utility.py
cp $py $py.bak
# is_c310() 中改为:
#   if short_soc_version in ["Ascend950", "Ascend350", "Ascend960DT"]:
```

---

## 4. 错误四：ASCInitSocSpec 失败（patch 槽位选错）

**现象**（960DT 首次 patch 用 `Ascend910PremiumA` 槽位后）
```
RuntimeError: set_current_compile_soc_info() return error.
# 无更具体报错，需开 DEBUG 日志定位
```

**根因**：白名单条目不只是名字，还关联芯片能力参数。`Ascend910PremiumA` 是老 910 入口，不支持 VectorCore，而 Scatter 是 `KERNEL_TYPE_AIV_ONLY`（纯向量算子），`ASCInitSocSpec(soc, "VectorCore", ...)` 初始化失败。

**定位方法**（开启调试日志看完整调用栈）
```bash
export ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1
asc_opc build/tbe/dynamic/scatter_apt.py --main_func=scatter \
  --input_param=build/tbe/config/ascend960dt/scatter/scatter_binary_high_performance.json_0 \
  --soc_version=Ascend960DT_968B7 --output=/tmp/opc_test960 \
  --impl_mode=high_performance,optional --simplified_key_mode=0 --op_mode=dynamic
```

**解决**：改用同家族（950DT，支持 VectorCore）的 17 字节槽位 `Ascend950DT_9582x`：
```bash
cp $so.bak $so    # 先还原，避免叠加 patch
python3 -c "
data=open('$so','rb').read()
old=b'Ascend950DT_9582x\x00'
new=b'Ascend960DT_968B7\x00'
assert data.count(old)==1
open('$so','wb').write(data.replace(old,new))
"
```
**经验**：patch 白名单槽位必须选"能力对等"的芯片名——纯向量算子要选带 VectorCore 的条目（950DT/950PR 家族均可），老 910/Premium 这类条目不行。

---

## 5. 错误五：input_param 路径不存在

**现象**
```
[ERROR] opc.py:500 The input_param: build/tbe/config/ascend910_96/scatter/... is not exist.
```

**根因**：soc 改名为 `ascend960dt` 后重新构建，配置目录已重新生成为 `build/tbe/config/ascend960dt/`，手工验证 asc_opc 时还在用旧路径。

**解决**：手工调试时用当前 soc 对应的新路径。

---

## 6. 最终生效的改动清单（960DT 通路）

### 仓库侧（git 工作区已有）
| 文件 | 改动 |
|------|------|
| `build.sh` | `SUPPORT_COMPUTE_UNIT_SHORT` 加 `ascend960dt`；`SOC_TO_ARCH` 加 `["ascend960dt"]="9201"` |
| `scripts/kernel/binary_script/build_env.sh` | `SOC_MAP` 加 `[Ascend960DT]="Ascend960DT_968B7"` |
| `scripts/kernel/binary_config/ascendc_config.json` | `Scatter.compute_units` 加 `"ascend960dt"` |

### CANN 包侧（`/home/developer/Ascend/cann-9.2.0`）
| 文件 | 改动 | 恢复方式 |
|------|------|----------|
| `python/site-packages/asc_op_compile_base/c_api/libasc_platform.so` | 白名单 `Ascend950DT_9582x\0` → `Ascend960DT_968B7\0`（18 字节等长） | `cp $so.bak $so` |
| `python/site-packages/asc_op_compile_base/asc_op_compiler/ascendc_common_utility.py` | `is_c310()` 名单加 `"Ascend960DT"` | `cp $py.bak $py` |
| ini | 无需改动（包内自带 `Ascend960DT_968B7.ini`，`NpuArch=9201`、`CCEC_AIC_version=dav-920r1-cube`） | — |

> 历史遗留：9691 实验的两个 `Ascend910_9691.ini` 仍在 platform_config 目录，`libasc_platform.so` 已还原为原始版本。

### 验证
```bash
source /home/developer/Ascend/ascend-toolkit/set_env.sh
bash build.sh --soc=ascend960dt --ops=scatter -j64
# 产物: build/binary/ascend960dt/bin/ascend960dt/scatter/  (18 个 .o/.json)
```

---

## 7. 附：排查工具速查

```bash
# so 内嵌字符串（找白名单/版本/路径），-t d 带偏移（patch 定位用）
strings -a -t d libasc_platform.so | grep -E "^Ascend"

# 导出符号 / 依赖
nm -D --defined-only libasc_platform.so
ldd libasc_platform.so

# 确认字符串出现次数与上下文（patch 前必做）
grep -abo "Ascend950DT_9582x" libasc_platform.so

# 单条 asc_opc 调试（复现 build 内部命令）
export ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1

# 三层检查与三类报错对应
#   Failed to load ini file        → ① ini 缺失或 SoC_version 不匹配
#   TargetInit ... unsupported soc → ② libasc_platform.so 白名单
#   KERNEL_TYPE_AIV_ONLY ...       → ③ Short_SoC_version 不在 is_c310()/is_v220() 名单
#   set_current_compile_soc_info() → ②' 槽位能力不匹配（换占位名）
```
