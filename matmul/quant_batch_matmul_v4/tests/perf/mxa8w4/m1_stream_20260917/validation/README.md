# CPU 求解和构建证据

这些文件记录CPU侧的tiling、资源和调度检查，不代表DT设备性能结果。

- `source.patch`：相对记录的update v4提交的生产源码差异。
- `probe.cpp`、`probe_compile_commands.json`、`probe_manifest.json`：CPU探针源码、实际构建命令、完整依赖源码指纹。命令中的绝对路径是原执行环境记录；换机器时需将`final_candidate/source`映射到匹配的ops-nn源码树，将`final_candidate/probe.cpp`映射到本文件，并替换输出目录和CANN安装目录。
- `cpu_validate.py/log`、`cpu_validation.json`、对应`*.jsonl.gz`：583例和38例补充集在PR32/DT32参数下的两版本对照。脚本中的baseline/candidate路径同样是原执行环境记录。
- `m1_capacity_boundaries.tsv`及对应结果：24个单行形状，分别覆盖PR/DT的1倍、2倍L2边界附近；每套平台参数均运行全部24例。断言资源合法、SWAT精确覆盖、AIC/AIV调度一致；cache policy为0/1哨兵或满足`0 < cacheK < K && cacheK % KL1 == 0`。
- `host_build_manifest.json`、`final_host_build.log`：host库依赖闭包重建与复用对象指纹。最终设备包仅替换该host库，kernel与v4一致。

编译probe后，可以用以下参数复现容量边界检查（输出JSONL）：

```bash
PROBE_HBM_BYTES_PER_CYCLE=992 PROBE_L2_BYTES_PER_CYCLE=3200 \
PROBE_CORE_FREQ_GHZ=1.65 PROBE_VECTOR_FREQ_GHZ=1.65 \
  /path/to/probe 32 253952 524288 65536 65536 262144 134217728 \
  /path/to/m1_capacity_boundaries.tsv
```

DT32检查把HBM参数改为2240、最后的L2容量参数改为117440512。其余资源参数保持上述配置；这是记录的目标资源模型，真实DT设备仍应由host读取自身compile info并进行实测。
