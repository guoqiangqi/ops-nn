datacopy_api = '''
API Name: DataCopy
API Description: Aligned data movement between GlobalTensor and LocalTensor.
Typical Use:
  - GM -> UB in copyin
  - UB -> GM in copyout
Prototype:
```cpp
AscendC::DataCopy(dstTensor, srcTensor, count)
```
Notes:
  - Prefer this path when transfer bytes are 32B-aligned.
'''

datacopy_pad_api = '''
API Name: DataCopyPad
API Description: Data movement for non-32B-aligned transfer sizes.
Prototype:
```cpp
AscendC::DataCopyPad(dstGlobal, srcLocal, dataCopyParams)
AscendC::DataCopyPad(dstLocal, srcGlobal, dataCopyParams, padParams)
```
DataCopyParams (common contiguous case):
  - blockCount = 1
  - blockLen = count * sizeof(T)
  - srcStride = 0
  - dstStride = 0
PadParams:
  - Usually `{false, 0, 0, 0}` when no pad fill is needed.
Notes:
  - For GM -> UB, use the overload with `padParams`.
  - For UB -> GM, use the overload without `padParams`.
'''

datacopy_multicopy_api = '''
API Name: DataCopy (Multi-Dim)
API Description: Multi-dimensional GM -> UB transfer with programmable stride/shape.
Function Prototype:
```cpp
template <typename T, uint8_t dim, const MultiCopyConfig &config>
__aicore__ inline void DataCopy(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                const MultiCopyParams<T, dim>& params)
```
Core Types:
```cpp
struct MultiCopyConfig {
    static constexpr uint16_t unsetPad = 0xffff;
    bool isNearestValueMode = false;
    uint16_t loopLpSize = unsetPad;
    uint16_t loopRpSize = unsetPad;
    bool ascOptimize = false;
};

template <typename T, uint8_t dim>
struct MultiCopyParams {
    MultiCopyLoopInfo<dim> loopInfo;
    T constantValue;
};
```
Key Loop Fields:
  - loopSrcStride[dim]
  - loopDstStride[dim]
  - loopSize[dim]
  - loopLpSize[dim]
  - loopRpSize[dim]
'''

transdata_to_5hd_api = '''
API Name: TransDataTo5HD
API Description: Local (UB -> UB) layout transform for 5HD-friendly arrangement.
Typical Use:
  - Apply after compute in small_r pipelines before copyout.
Usage Shape:
```cpp
TransDataTo5HDParams params;
AscendC::TransDataTo5HD(dstLocalList, srcLocalList, params);
```
Notes:
  - Source/destination tensor lists and `params` are generated from tiling.
'''

datacopy_lowering_rules = '''
Rule A: tl.load
  - Lower to `AscendC::DataCopy` for aligned transfer.
  - In nonaligned pass, lower to `AscendC::DataCopyPad` when bytes are not 32B-aligned.

Rule B: tl.store
  - Lower to `AscendC::DataCopy` for aligned transfer.
  - In nonaligned pass, lower to `AscendC::DataCopyPad` when bytes are not 32B-aligned.

Rule C: tl.load_and_transpose (small_r template)
  - Lower to multi-dim `DataCopy<T, 2, config>(dstLocal, srcGlobal, params)`.
  - Canonical parameterization from softmax_v2 ar_small_r:
      loopSrcStride[0] = 1
      loopSrcStride[1] = src_cols
      loopDstStride[0] = dst_row_stride
      loopDstStride[1] = 1
      loopSize[0] = src_cols
      loopSize[1] = src_rows
      constantValue = fill_value
  - Semantic effect: move (src_rows, src_cols) and place as transposed local layout.

Rule D: tl.transpose_to_5hd
  - Lower to `AscendC::TransDataTo5HD(...)`.
  - Build `TransDataTo5HDParams` + local tensor lists from tiling-time shape factors.
'''

tl_datacopy_group_mappings = {
    'tl.load': 'datacopy_basic',
    'tl.store': 'datacopy_basic',
    'tl.load_and_transpose': 'datacopy_multicopy',
    'tl.transpose_to_5hd': 'datacopy_transpose_to_5hd'
}

group_datacopy_mappings = {
    'datacopy_basic': datacopy_api,
    'datacopy_pad': datacopy_pad_api,
    'datacopy_multicopy': datacopy_multicopy_api,
    'datacopy_transpose_to_5hd': transdata_to_5hd_api,
    'datacopy_rules': datacopy_lowering_rules
}
