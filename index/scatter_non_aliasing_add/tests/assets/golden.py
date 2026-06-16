"""
Golden script for scatter_non_aliasing_add operator.

ScatterND Non-Aliasing Add: copy x to y, then scatter-add updates into y
at positions specified by indices.

This implementation follows the golden function defined in SE document section 6.
"""

import numpy as np


def golden_scatter_non_aliasing_add(x, indices, updates, **kwargs):
    """
    ScatterND Non-Aliasing Add 的 Golden 实现。

    参数:
        x: numpy.ndarray, 输入数据张量
        indices: numpy.ndarray, 多维索引张量，shape[-1] <= rank(x)
        updates: numpy.ndarray, 更新值张量，shape = indices.shape[:-1] + x.shape[indices.shape[-1]:]

    返回:
        y: numpy.ndarray, 输出张量，shape == x.shape
    """
    y = x.copy()

    K = indices.shape[-1]  # 索引维度
    indices_front_shape = indices.shape[:-1]  # indices 的前 N-1 维

    # 将 indices 的前 N-1 维展平，方便遍历
    indices_flat = indices.reshape(-1, K)  # shape: (num_indices, K)
    updates_flat = updates.reshape(-1, *x.shape[K:])  # shape: (num_indices, *x.shape[K:])

    for i in range(indices_flat.shape[0]):
        idx = tuple(indices_flat[i])  # K 维索引元组
        y[idx] = y[idx] + updates_flat[i]

    return y


# TTK plugin scanner 通过 AST 扫描此字典注册 golden 函数
__golden__ = {
    "kernel": {
        "scatter_non_aliasing_add": "golden_scatter_non_aliasing_add"
    }
}


if __name__ == "__main__":
    # 基本功能验证
    print("=== scatter_non_aliasing_add golden verification ===")

    # 示例1：基本 scatter non-aliasing add
    x = np.zeros((4, 4, 4), dtype=np.float32)
    indices = np.array([[0, 1], [2, 3]], dtype=np.int32)  # shape=(2, 2), K=2
    updates = np.ones((2, 4), dtype=np.float32)  # shape=(2, 4)

    y = golden_scatter_non_aliasing_add(x, indices, updates)
    print(f"Example 1: x.shape={x.shape}, indices.shape={indices.shape}, updates.shape={updates.shape}")
    print(f"  y[0,1,:] = {y[0, 1, :]} (expected [1,1,1,1])")
    print(f"  y[2,3,:] = {y[2, 3, :]} (expected [1,1,1,1])")
    assert np.allclose(y[0, 1, :], [1, 1, 1, 1]), "Example 1 failed at y[0,1,:]"
    assert np.allclose(y[2, 3, :], [1, 1, 1, 1]), "Example 1 failed at y[2,3,:]"
    print("  PASSED")

    # 示例2：K == rank(x) 的情况（每个 index 指向单个元素）
    x2 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    indices2 = np.array([[1], [3]], dtype=np.int32)  # shape=(2, 1), K=1
    updates2 = np.array([10.0, 20.0], dtype=np.float32)  # shape=(2,)

    y2 = golden_scatter_non_aliasing_add(x2, indices2, updates2)
    print(f"Example 2: x={x2}, indices={indices2.flatten()}, updates={updates2}")
    print(f"  y = {y2} (expected [1.0, 12.0, 3.0, 24.0])")
    assert np.allclose(y2, [1.0, 12.0, 3.0, 24.0]), "Example 2 failed"
    print("  PASSED")

    # 示例3：float16 精度
    x3 = np.zeros((4, 4), dtype=np.float16)
    indices3 = np.array([[0], [2]], dtype=np.int64)
    updates3 = np.ones((2, 4), dtype=np.float16)

    y3 = golden_scatter_non_aliasing_add(x3, indices3, updates3)
    print(f"Example 3 (float16): y[0,:] = {y3[0, :]} (expected [1,1,1,1])")
    assert np.allclose(y3[0, :], [1, 1, 1, 1]), "Example 3 failed"
    print("  PASSED")

    # 示例4：int32 数据类型
    x4 = np.zeros((3, 4), dtype=np.int32)
    indices4 = np.array([[0], [1]], dtype=np.int32)
    updates4 = np.array([[10, 20, 30, 40], [50, 60, 70, 80]], dtype=np.int32)

    y4 = golden_scatter_non_aliasing_add(x4, indices4, updates4)
    print(f"Example 4 (int32): y[0,:] = {y4[0, :]} (expected [10,20,30,40])")
    assert np.array_equal(y4[0, :], [10, 20, 30, 40]), "Example 4 failed"
    print("  PASSED")

    # 示例5：空 tensor
    x5 = np.zeros((0, 10), dtype=np.float32)
    indices5 = np.zeros((0, 1), dtype=np.int32)
    updates5 = np.zeros((0, 10), dtype=np.float32)

    y5 = golden_scatter_non_aliasing_add(x5, indices5, updates5)
    print(f"Example 5 (empty tensor): y.shape = {y5.shape} (expected (0, 10))")
    assert y5.shape == (0, 10), "Example 5 failed"
    print("  PASSED")

    print("\n=== All golden verification tests PASSED ===")
