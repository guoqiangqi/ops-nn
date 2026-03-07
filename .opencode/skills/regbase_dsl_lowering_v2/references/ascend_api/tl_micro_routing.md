micro_unary_api = '''
API Name: Ln, Exp, Sqrt, Rsqrt, Abs, Reciprocal, Relu, Tanh, Sin, Erf
API Description: MicroAPI unary ops on RegTensor. Each op works on a fixed register length `GetVRegSize()`. Active lanes are controlled by `MaskReg`.
Function Prototype:
```cpp
__simd_callee__ inline void Ln(U& dstReg, U& srcReg, MaskReg& mask)
```
'''

micro_reduce_api = '''
API Name: ReduceSum, ReduceMax, ReduceMin
API Description: MicroAPI reduction ops on RegTensor. Each op works on a fixed register length `GetVRegSize()`. Active lanes are controlled by `MaskReg`.
Parameter List:
  - dstReg: Destination RegTensor
  - srcReg: Source RegTensor
  - mask: Active lane mask
Notes:
  - For ReduceMax/ReduceMin, dstReg and srcReg must be the same type.
Function Prototype:
```cpp
__simd_callee__ inline void ReduceSum(U& dstReg, U& srcReg, MaskReg& mask)
```
'''

micro_binary_api = '''
API Name: Add, Sub, Mul, Div, Max, Min
API Description: MicroAPI binary ops on RegTensor. Each op works on a fixed register length `GetVRegSize()`. Active lanes are controlled by `MaskReg`.
Function Prototype:
```cpp
__simd_callee__ inline void Add(U& dstReg, U& src0Reg, U& src1Reg, MaskReg& mask)
```
'''

micro_binary_scalar_api = '''
API Name: Muls, Adds, Maxs, Mins, ClampMin, ClampMax
API Description: MicroAPI scalar ops on RegTensor. Each op works on a fixed register length `GetVRegSize()`. Active lanes are controlled by `MaskReg`.
Function Prototype:
```cpp
__simd_callee__ inline void Muls(U& dstReg, U& srcReg, float scalar, MaskReg& mask)
```
'''

micro_gather_api = '''
API Name: Gather (MicroAPI)
API Description: Gather using RegTensor operands under VFCompute.
Parameter List:
  - dstReg: Destination RegTensor
  - srcReg: Source RegTensor
  - indexReg: Index RegTensor
Function Prototype:
```cpp
__simd_callee__ inline void Gather(U& dstReg, U& srcReg, U& indexReg, MaskReg& mask)
```
'''

micro_compare_api = '''
API Name: Compare (MicroAPI)
API Description: Compare two RegTensors and write result to MaskReg.
Function Prototype:
```cpp
template<typename T = DefaultType, CMPMODE mode = CMPMODE::EQ, typename U>
__simd_callee__ inline void Compare(MaskReg& dst, U& srcReg0, U& srcReg1, MaskReg& mask)
```
'''

micro_compare_scalar_api = '''
API Name: CompareScalar (MicroAPI)
API Description: Compare RegTensor with scalar and write result to MaskReg.
Function Prototype:
```cpp
template<typename T = DefaultType, CMPMODE mode = CMPMODE::EQ, typename U>
__simd_callee__ inline void CompareScalar(MaskReg& dst, U& srcReg, T scalar, MaskReg& mask)
```
'''

micro_select_api = '''
API Name: Select (MicroAPI)
API Description: Select between two RegTensors under mask.
Function Prototype:
```cpp
template<typename T = DefaultType, typename U>
__simd_callee__ inline void Select(U& dstReg, U& srcReg0, U& srcReg1, MaskReg& mask)
```
'''

micro_dup_api = '''
API Name: Duplicate (MicroAPI)
API Description: Duplicate scalar into RegTensor lanes.
Parameter List:
  - dstReg: Destination RegTensor
  - scalar: Scalar value
Function Prototype:
```cpp
__simd_callee__ inline void Duplicate(U& dstReg, T scalar)
```
'''

micro_datacopy_api = '''
API Name: DataCopy (MicroAPI)
API Description: Reg <-> local memory movement in VFCompute. Use MicroAPI DataCopy inside `__VEC_SCOPE__`.
Function Prototypes:
```cpp
__simd_callee__ inline void DataCopy(U& dstReg, __local_mem__ T* srcPtr)
__simd_callee__ inline void DataCopy(__local_mem__ T* dstPtr, U& srcReg, MaskReg& mask)
```
'''

micro_mask_api = '''
API Name: UpdateMask
API Description: Generate mask for active lanes in RegTensor ops. Consumes the remaining element count and updates it internally.
Function Prototype:
```cpp
inline MaskReg UpdateMask<T>(uint32_t &count)
```
Example:
```cpp
AscendC::MicroAPI::MaskReg pMask;
uint32_t sreg = count;
pMask = AscendC::MicroAPI::UpdateMask<float>(sreg);
```
'''

tensor_getvalue_note = '''
Note: GetValue is a tensor method (LocalTensor/GlobalTensor), not a micro-instruction.
Use LocalTensor.GetValue(...) / GlobalTensor.GetValue(...) outside VFCompute when needed.
'''

tl_micro_group_mappings = {
    'tl.micro.reduce_sum': 'micro_reduce',
    'tl.micro.reduce_max': 'micro_reduce',
    'tl.micro.reduce_min': 'micro_reduce',
    'tl.micro.vln': 'micro_unary',
    'tl.micro.vexp': 'micro_unary',
    'tl.micro.vsqrt': 'micro_unary',
    'tl.micro.vrsqrt': 'micro_unary',
    'tl.micro.vabs': 'micro_unary',
    'tl.micro.vreciprocal': 'micro_unary',
    'tl.micro.vrelu': 'micro_unary',
    'tl.micro.vtanh': 'micro_unary',
    'tl.micro.vsin': 'micro_unary',
    'tl.micro.verf': 'micro_unary',
    'tl.micro.vadd': 'micro_binary',
    'tl.micro.vsub': 'micro_binary',
    'tl.micro.vmul': 'micro_binary',
    'tl.micro.vdiv': 'micro_binary',
    'tl.micro.vmax': 'micro_binary',
    'tl.micro.vmin': 'micro_binary',
    'tl.micro.vmul_scalar': 'micro_binary_scalar',
    'tl.micro.vadd_scalar': 'micro_binary_scalar',
    'tl.micro.vsub_scalar': 'micro_binary_scalar',
    'tl.micro.vmax_scalar': 'micro_binary_scalar',
    'tl.micro.vclamp_max': 'micro_binary_scalar',
    'tl.micro.vclamp_min': 'micro_binary_scalar',
    'tl.micro.gather': 'micro_gather',
    'tl.micro.compare': 'micro_compare',
    'tl.micro.compare_scalar': 'micro_compare_scalar',
    'tl.micro.select': 'micro_select',
    'tl.micro.dup': 'micro_dup',
    'tl.micro.duplicate': 'micro_dup',
    'tl.micro.load2reg': 'micro_datacopy',
    'tl.micro.storefromreg': 'micro_datacopy'
}

group_micro_mappings = {
    'micro_reduce': micro_reduce_api,
    'micro_unary': micro_unary_api,
    'micro_binary': micro_binary_api,
    'micro_binary_scalar': micro_binary_scalar_api,
    'micro_gather': micro_gather_api,
    'micro_compare': micro_compare_api,
    'micro_compare_scalar': micro_compare_scalar_api,
    'micro_select': micro_select_api,
    'micro_dup': micro_dup_api,
    'micro_datacopy': micro_datacopy_api,
    'micro_mask': micro_mask_api,
    'tensor_getvalue': tensor_getvalue_note
}
