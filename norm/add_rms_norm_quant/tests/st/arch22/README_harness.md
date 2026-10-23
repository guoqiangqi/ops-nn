# Legacy tiling 检查报告回归

`ttk_add_rms_norm_quant_legacy_validation.csv` 包含合法控制项、gamma rank 大于 x
以及只提供 zero_points2 而没有 scales2 的非法项。910B 编译期复现命令的关键选项：

```bash
python3 -m ttk kernel -i ttk_add_rms_norm_quant_legacy_validation.csv \
  --plat=Ascend910B2 --co -d=true -b=false --pc=1 --golden-mode Disable
```

需要已安装对应源码、ops-info 和当前受测 tiling 库。`--co` 只进行编译和 tiling，
不会在其他型号的物理设备上执行 910B kernel；不能将此结果称为 910B 上板通过。

合法控制项应取得有效 tiling；两个非法项应返回 `OPTILING_FAILURE` / `INVALID_TILING`，
且不能卡住。编译期模式的 `COMPILE_ONLY` 只表示未执行精度测试；还须检查具体
`dyn_compile_s`、tiling 状态及日志，不能把被终止的卡死用例当作通过。
