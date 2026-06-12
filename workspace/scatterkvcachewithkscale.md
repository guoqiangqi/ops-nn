需求说明
#1 算子原型
REG_OP(ScatterKvCacheWithKScale)
    .INPUT(key, "T")
    .INPUT(value, "T")
    .INPUT(key_cache, "T")
    .INPUT(value_cache, "T")
    .INPUT(slot_mapping, TensorType::IndexNumberType())
    .INPUT(key_scale, "FP32")
    .INPUT(key_scale_cache, "FP32")
    .OUTPUT(key_cache, "T")
    .OUTPUT(value_cache, "T")
    .OUTPUT(k_scale_cache, "FP32")
    .ATTR(cache_layout, String, "BNBD")
    .DATATYPE(T, TensorType({ DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN}))
    .OP_END_FACTORY_REG(ScatterKvCacheWithKScale)

#2 shape约束
 key:[batch*seq_len, num_head, k_head_size]
 value: [batch*seq_len, num_head, v_head_size]
 keyCache: [num_blocks, num_head, block_size, k_head_size]
 valueCache: [num_blocks, num_head, block_size, v_head_size]
 slotMapping: [batch*seq_len]
 keyScale: [batch*seq_len, num_head]
 keyCacheScale: [num_blocks, num_head, block_size, 1]

#3 计算公式
def ScatterKvCacheWithScale(key, value, key_cache, value_cache, slot_mapping, key_scale, key_cache_scale)
    num_tokens = key.shape[0]
    num_head = key.shape[1]
    k_head_size = key.shape[2]
    v_head_size = value.shape[2]

    num_blocks = key_cache.shape[0]
    block_size =  key_cache.shape[2]
    
    for i in range(num_tokens):
        block_idx = slot_mapping[i] // block_size
        block_offset = slot_mapping[i] % block_size
        for j in range(num_head):
            key_cache[block_idx][j][block_offset][:] = key[i][j][:]
            value_cache[block_idx][j][block_offset][:] = value[i][j][:]
            key_cache_scale[block_idx][j][block_offset][0] = key_scale[i][j]

#4 实现思路
场景1---特化场景，k_head_size等于v_head_size
启动两个vf： 
    vf1处理key 和 value
    vf2处理keyScale
伪代码:
vf1： num_token * num_head * k_head_size去开线程，保证尾轴被分在连续的线程处理，可以进行内存合并，性能好
kvcache
for i in range (num_token * num_head * k_head_size):
    slotI = i / num_head * k_head_size
    headI = (i - slotI * num_head * k_head_size) / k_head_size
    sizeI = i - slotI * num_head * k_head_size - headI * k_head_size
    block_idx = slot_mapping[slotI] // block_size
    block_offset = slot_mapping[slotI] % block_size
    key_cache(block_idx * keycacheStride0 + headI * keyCacheStride1 + block_offset * keyCacheStride2 + sizeI) = key(slotI * keyStride0 + headI * keyStride1 + sizeI)
    value_cache(block_idx * valuecacheStride0 + headI * valueCacheStride1 + block_offset * valueCacheStride2 + sizeI) = value(slotI * valueStride0 + headI * valueStride1 + sizeI)

vf2： num_token * num_head 去开线程，保证尾轴被分在连续的线程处理，可以进行内存合并，性能好
keyScale
for i in range (num_token * num_head):
    slotI = I / num_head
    headI = i - slogI * num_head
    block_idx = slot_mapping[slotI] // block_size
    block_offset = slot_mapping[slotI] % block_size
    key_cache_scale(block_idx * keyScaleCacheStride0 + headI * keyScaleCacheStride1 + block_offset *keyScaleCacheStride2) = key_scale(slotI * keyScaleStride0 + headI * keyScaleStride1)
场景2--泛化场景
启动3个vf
    vf1处理key  num_token * num_head * k_head_size去开线程，保证尾轴被分在连续的线程处理，可以进行内存合并，性能好
    vf2处理value num_token * num_head * v_head_size去开线程，保证尾轴被分在连续的线程处理，可以进行内存合并，性能好
    vf3处理keyScale

#5 注意事项
1、slotMapping内的数值索引了在cache中的位置，因此其输入值域要小于num_blocks*block_size
2、kernel内要处理索引越界场景，越界的直接continue
3、输入和输出同名的是inpalce算子，表示这个输出复用输入内存
4、这个算子是纯访存算子，若kernel不知此fp8格式，那么kernel模板可用同位宽的整形读和写数据
5、tiling内要校验dtype和shape
6、算子要支持非连续(最后1维连续，其他维度不连续，需要在tiling获取stride，传入kernel)，stride和shape的获取可以参考/workspace/code_repo/ops-nn/index/gather_elements/op_host/arch35/gather_elements_no_contiguous_tiling.cpp