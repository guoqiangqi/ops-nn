# VB（验证构建）设备侧切 K 证据索引（仓内指针）

> 2.1 v2.1 §5.5 规定：设备侧切 K 的 CP3 证据由 **验证构建（VB）** 承接（总账 5+1）；
> `tests/st/arch35/coresplit_inject/` 的 INJ 注入 harness 仅为 optional/deprecated，不作为证据。
> 原始采集归档位于工作区临时目录 `tmp/vb_archive/`（不入库），完整记录见
> `3.4-联调报告.md` v5.0 §2（VB-0~VB-7）。本文件只保留仓内可引用的用例索引。

## 用例与覆盖

### VB-CG1-fp16

- 期望：`enable=1 kSplit=18 rounds=1 usedCore=36 tailBlocks=2 sliceCout=240 wspOffset=0 wspK=9,437,184`
- 覆盖：U 相位解码、单轮行段归约、barrier、写 y 行段、尾片/末块。
- 断言：V-a~V-f。

### VB-CG1-bf16

- 几何同 `VB-CG1-fp16`；覆盖 bf16 索引/存储路径。

### VB-CG1b-fp16

- 期望：`kSplit=9 tailBlocks=4 sliceCout=464 wspK=9,437,184`
- 覆盖：U 多块切分与归约。

### VB-U1B-fp16

- 期望：`kSplit=3 tailBlocks=12 sliceCout=1376 enableSplitK=0 sliceK=12384<=32768 wspK=9,437,184`
- 覆盖：`enableSplitK=0` 子路径 + `sliceK<=32768` 门后切 K。
- 限制：VB-6 恢复 `KSPLIT_AI_MIN=282` 后该 shape 因基线 splitK 原生缺陷 LAUNCH FAILED（报告已登记）。

### VB-U2B-fp16

- 期望：`kSplit=2 usedCore=32 tailBlocks=16 sliceCout=2048 wspK=8,388,608`
- 覆盖：非满核切 K。
- 限制：同 `VB-U1B-fp16`。

### VB-M-fp16

- 参数：`realM=300`、`lane5 rowCnt=20`、`readCnt=56`、`chunkM=56`、`kSplit=3`、`wspK=11,059,200`
- 覆盖：M 尾块（`rowCnt < chunkM`）的行段认领/读段/写回，含末 lane 非整块。
- 断言：V-a~V-f。
- 证据：3.4-联调报告 v5.0 §2（VB-0~VB-7）。

## INJ-MIX

- INJ 注入（`INJ-1..5`）为 optional/deprecated：I-a/c/e/f PASS、I-b/I-d FAIL（NaN）；
  根因是 MIX kernel 直调未成对调度 AIV 归约且仅补 8 字段不足以驱动最终 kernel。
- carrier 正常：`enable=0` 直调输出与产品逐字节一致。
