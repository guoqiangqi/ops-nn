# aclnnAdaptiveMaxPool2D 参数说明

## 基本信息

- **算子名称**：aclnnAdaptiveMaxPool2D
- **目标产品系列**：Ascend 950PR/Ascend 950DT
- **功能说明**：对输入信号（由多个输入通道组成的特征图）进行二维自适应最大池化操作。给定目标输出空间大小 (H_out, W_out)，将任意大小的输入特征图转换为固定大小的输出特征图，同时输出每个最大值在输入 H_in x W_in 平面上的展平索引。对每个输出位置 (oh, ow)，计算窗口边界 startH=floor(oh*H_in/H_out), endH=ceil((oh+1)*H_in/H_out), startW=floor(ow*W_in/W_out), endW=ceil((ow+1)*W_in/W_out)，然后在窗口内求最大值及其展平索引 h*W_in+w。输出大小可以大于、小于或等于输入大小。

## 参数列表

| 参数名 | 类型 | 输入/输出 | 必选/可选 | 维度/长度 | 数据格式 | 数据类型 | 取值范围 | 空tensor | 非连续 | 补充说明 |
|--------|------|-----------|-----------|-----------|----------|----------|----------|----------|--------|----------|
| input | aclTensor | 输入 | 必选 | 3-4维 | ND | FLOAT16、BFLOAT16、FLOAT32 | 依赖具体数据类型 | 不支持 | 支持 | 3维时shape为(C, H_in, W_in)，4维时shape为(N, C, H_in, W_in)；H_in >= 1, W_in >= 1（未检测到可选信号，默认必选） |
| outputSize | aclIntArray | 输入 | 必选 | 长度固定为2 | - | INT64 | 两个值必须为正整数(> 0)；支持H_out和W_out大于、小于或等于H_in和W_in | - | - | outputSize[0]=H_out, outputSize[1]=W_out；决定output和indices的空间维度（未检测到可选信号，默认必选） |
| indicesDtype | int64_t | 输入 | 必选 | - | - | - | ACL_INT32 或 ACL_INT64 | - | - | 指定输出indices的数据类型；当H_in*W_in可能超过INT32_MAX时建议使用ACL_INT64 |
| output | aclTensor | 输出 | 必选 | 3-4维 | ND | FLOAT16、BFLOAT16、FLOAT32 | 不适用（输出参数） | 不支持 | 支持 | 数据类型必须与input一致（推断自错误码：output数据类型与预期不匹配时报错）；shape计算规则：3维时shape为(C, H_out, W_out)，4维时shape为(N, C, H_out, W_out)，其中batch和channel维度与input一致，空间维度由outputSize决定 |
| indices | aclTensor | 输出 | 必选 | 3-4维 | ND | INT32、INT64 | 不适用（输出参数） | 不支持 | 支持 | 数据类型必须与indicesDtype参数指定的类型一致（推断自错误码：indices数据类型与预期不匹配时报错）；shape与output一致；索引值为H_in*W_in平面的展平索引，值域[0, H_in*W_in - 1]；当窗口内存在多个相同最大值时，允许返回任意一个最大值位置的索引 |
