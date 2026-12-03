# CosineEmbeddingLoss arch35 ST 补充用例

## 执行范围

`ttk_kernel_cosine_embedding_loss_st.csv` 经过 Kernel 入口。连续二维用例包含小于单向量的宽度 63、恰为一个向量的宽度 64、宽度 70 的单 tile 尾块和宽度 65537 的多 tile 尾块。读取实际 tiling key、fastPath 与 featureTile 核对命中情况。标准 FP32 向量一次处理 64 个元素。对多 tile 用例，实际设备的 UB 容量决定切分轮数。广播下界用例同时覆盖 x1 秩为 1、广播后秩为 2 和特征维长度为 1。

三个大广播归约用例的最终 loss 都包含 1048576 个元素，实际输入张量小于该规模。常量用例以全正值避免进入异号的零损失捷径。特征广播用例使 x1 的特征轴步长为 0，两个输入分别有独立输出轴，x2 独立轴长度分别为 16 和该快路径的上限 256。分别记录 Tiling 的路径选择、Kernel 前置条件和实测路径。

`ttk_geir_cosine_embedding_loss_st.csv` 含 4 条对应缺省属性的正例与 2 条未知维/未知秩的动态编译候选。用相同输入对比图执行结果。动态描述符行需要核对 GE 实际调用的算子实现、编译和 RunGraph 状态。若要证明同一图与 Session 接受不同实参，单独在同一个图 ID 上运行多个实例形状并保存结果。

算子注册的输入格式为 ND。验证格式时，记录框架是否转换格式及进入算子的实际格式。输出描述符由 InferShape、InferDataType 和注册决定。用框架图验证和算子负向用例分别记录拒绝阶段。超出推荐区间的有限 margin 是功能用例。

## 建议运行命令

从使用稳定 CANN 环境和已安装算子包的 ops-test-kit 工作目录执行。令 ST_DIR 为本文件目录，GOLDEN 为本算子 tests/assets/golden.py 的绝对路径。

```bash
python3 -m ttk kernel -i "$ST_DIR/ttk_kernel_cosine_embedding_loss_st.csv" \
  --plugin "$GOLDEN" --run=1 --dl=0
python3 -m ttk geir -i "$ST_DIR/ttk_geir_cosine_embedding_loss_st.csv" \
  --plugin "$GOLDEN" --run=1 --dl=0
```
