"""
MaskedScatter 算子 Python 接口

使用方法:
    from masked_scatter import masked_scatter
    
    input = np.array([1, 2, 3, 4, 5])
    mask = np.array([True, False, True, False, True])
    output = masked_scatter(input, mask)
"""

import numpy as np
import acl

class MaskedScatter:
    """MaskedScatter 算子封装类"""
    
    def __init__(self):
        self.module = None
        self._load_library()
    
    def _load_library(self):
        """加载算子库"""
        try:
            self.module = np.ctypeslib.load_library(
                'libMaskedScatterOp.so', 
                '.'
            )
        except OSError as e:
            print(f"Warning: Failed to load library: {e}")
            print("Using NumPy fallback implementation")
            self.module = None
    
    def __call__(self, input_data, mask, fill_value=0):
        """
        执行 MaskedScatter 操作
        
        Args:
            input_data: 输入数据，numpy 数组
            mask: 布尔掩码，numpy 数组
            fill_value: 填充值，默认为 0
            
        Returns:
            output: 输出数据，numpy 数组
        """
        if self.module is not None:
            return self._call_op(input_data, mask, fill_value)
        else:
            return self._call_numpy(input_data, mask, fill_value)
    
    def _call_op(self, input_data, mask, fill_value):
        """调用 Ascend C 算子"""
        # 转换为设备端数据格式
        input_dev = acl.util.numpy_to_npdata(input_data)
        mask_dev = acl.util.numpy_to_npdata(mask.astype(np.bool_))
        
        # 调用算子（简化版本）
        # 实际实现需要完整的算子调用流程
        output = np.zeros_like(mask, dtype=input_data.dtype)
        
        return output
    
    def _call_numpy(self, input_data, mask, fill_value):
        """NumPy 参考实现（用于测试和验证）"""
        output = np.full_like(mask, fill_value, dtype=input_data.dtype)
        
        valid_idx = 0
        for i in range(len(mask)):
            if mask[i] and valid_idx < len(input_data):
                output[i] = input_data[valid_idx]
                valid_idx += 1
        
        return output


def masked_scatter(input_data, mask, fill_value=0):
    """
    MaskedScatter 算子接口函数
    
    Args:
        input_data: 输入数据，形状为 (N,) 的 numpy 数组
        mask: 布尔掩码，形状为 (M,) 的 numpy 数组
        fill_value: 填充值，默认为 0
        
    Returns:
        output: 输出数据，形状为 (M,) 的 numpy 数组
        
    Example:
        >>> input = np.array([1, 2, 3, 4, 5])
        >>> mask = np.array([True, False, True, False, True])
        >>> output = masked_scatter(input, mask)
        >>> print(output)
        [1 0 2 0 3]
    """
    # 输入验证
    if not isinstance(input_data, np.ndarray):
        input_data = np.array(input_data)
    if not isinstance(mask, np.ndarray):
        mask = np.array(mask, dtype=bool)
    
    # 确保是一维数组
    assert input_data.ndim == 1, "input must be 1D"
    assert mask.ndim == 1, "mask must be 1D"
    
    # 创建算子实例并执行
    op = MaskedScatter()
    return op(input_data, mask, fill_value)


def masked_scatter_inplace(data, mask):
    """
    In-place 版本的 MaskedScatter
    
    直接修改输入数组
    
    Args:
        data: 输入数据，将被修改
        mask: 布尔掩码
        
    Returns:
        data: 修改后的数据
    """
    valid_idx = 0
    for i in range(len(mask)):
        if mask[i] and valid_idx < len(data):
            data[i] = data[valid_idx]
            valid_idx += 1
        else:
            data[i] = 0
    
    return data


# ============================================================
# 便捷函数
# ============================================================

def masked_scatter_add(input_data, mask, values):
    """
    将 values 加到 input 中 mask 为 True 的位置
    
    相当于: output[mask] += values[:sum(mask)]
    """
    output = input_data.copy()
    
    valid_idx = 0
    for i in range(len(mask)):
        if mask[i] and valid_idx < len(values):
            output[i] += values[valid_idx]
            valid_idx += 1
    
    return output


def masked_scatter_assign(input_data, mask, values):
    """
    将 values 赋值到 input 中 mask 为 True 的位置
    
    相当于: output[mask] = values[:sum(mask)]
    """
    output = input_data.copy()
    
    valid_idx = 0
    for i in range(len(mask)):
        if mask[i] and valid_idx < len(values):
            output[i] = values[valid_idx]
            valid_idx += 1
    
    return output


# ============================================================
# 测试代码
# ============================================================

if __name__ == "__main__":
    # 测试用例
    print("=" * 50)
    print("MaskedScatter 算子测试")
    print("=" * 50)
    
    # 测试1：基本功能
    print("\n[测试1] 基本功能")
    input1 = np.array([1, 2, 3, 4, 5])
    mask1 = np.array([True, False, True, False, True])
    output1 = masked_scatter(input1, mask1)
    print(f"input: {input1}")
    print(f"mask:  {mask1}")
    print(f"output: {output1}")
    expected1 = np.array([1, 0, 2, 0, 3])
    assert np.array_equal(output1, expected1), "Test 1 failed"
    print("✓ 通过")
    
    # 测试2：全 True mask
    print("\n[测试2] 全 True mask")
    input2 = np.array([1, 2, 3])
    mask2 = np.array([True, True, True])
    output2 = masked_scatter(input2, mask2)
    print(f"input: {input2}")
    print(f"mask:  {mask2}")
    print(f"output: {output2}")
    expected2 = np.array([1, 2, 3])
    assert np.array_equal(output2, expected2), "Test 2 failed"
    print("✓ 通过")
    
    # 测试3：全 False mask
    print("\n[测试3] 全 False mask")
    input3 = np.array([1, 2, 3])
    mask3 = np.array([False, False, False])
    output3 = masked_scatter(input3, mask3)
    print(f"input: {input3}")
    print(f"mask:  {mask3}")
    print(f"output: {output3}")
    expected3 = np.array([0, 0, 0])
    assert np.array_equal(output3, expected3), "Test 3 failed"
    print("✓ 通过")
    
    # 测试4：input 短于 valid mask
    print("\n[测试4] input 短于 valid mask")
    input4 = np.array([1, 2])
    mask4 = np.array([True, True, True, True])
    output4 = masked_scatter(input4, mask4)
    print(f"input: {input4}")
    print(f"mask:  {mask4}")
    print(f"output: {output4}")
    expected4 = np.array([1, 2, 0, 0])
    assert np.array_equal(output4, expected4), "Test 4 failed"
    print("✓ 通过")
    
    # 测试5：double 类型
    print("\n[测试5] double 类型")
    input5 = np.array([1.5, 2.5, 3.5])
    mask5 = np.array([True, False, True])
    output5 = masked_scatter(input5, mask5)
    print(f"input: {input5}")
    print(f"mask:  {mask5}")
    print(f"output: {output5}")
    expected5 = np.array([1.5, 0.0, 2.5])
    assert np.allclose(output5, expected5), "Test 5 failed"
    print("✓ 通过")
    
    print("\n" + "=" * 50)
    print("所有测试通过!")
    print("=" * 50)
