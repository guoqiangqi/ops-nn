ascend_dsl_knowledge='''
### Ascend DSL Specification 

The Ascend DSL program consists of two parts:

1. **Host Function** — performs Core Partitioning + Tiling Strategy
2. **Kernel Function** — performs UB Allocation + Computation Logic

================================================================================
### 1. HOST FUNCTION REQUIREMENTS

--------------------------------------------------------------------------------
#### 1.1 Core Partitioning (Host)
Define how the workload is divided among hardware cores.

Requirements:
- Define `n_cores`
- Compute per-core workload:
    - `rows_per_core = rows // n_cores`
    - or other equivalent tile assignments
- Should state whether inter-core synchronization is required (typically none)

--------------------------------------------------------------------------------
#### 1.2 Tiling Strategy (Host)
Define how global tensors are partitioned to fit UB/L1 memory.

Requirements:
- Explicitly define tiling parameters (`tile_length`, `block_M`, `block_K`, …)
- Explain UB/L1 usage constraints that motivate tile size
- Tiling Strategy section is required even if the entire row fits in UB.

--------------------------------------------------------------------------------
#### Host Launch Rule
The host must launch the kernel using:

    kernel_name[n_cores](args...)

================================================================================
### 2. KERNEL FUNCTION REQUIREMENTS
The kernel performs all on-chip computation.

--------------------------------------------------------------------------------
#### 2.1 Allocate UB / L1 Buffers (Kernel)
All on-chip temporary buffers must be allocated here.

Allowed APIs:
- `tl.alloc_ub(size, dtype=...)`
- `tl.alloc_l1(shape, dtype=...)`

Rules:
- All UB buffers must be explicitly declared
- No alias constructs; if two roles share one buffer, simply reuse the variable name
- A UB buffer used in a copyin or copyout operation is dedicated to that data transfer.

Examples:
- `x_ub    = tl.alloc_ub(tile_length, dtype=tl.float32)`
- `out_ub = tl.alloc_ub(tile_length, dtype=tl.float32)`

--------------------------------------------------------------------------------
#### 2.2 Computation Logic (Kernel)
The kernel must explicitly load → compute → store, using **one or more** copyin / compute / copyout blocks.
In arch35, compute blocks may contain `tl.VFCompute()` context. VFCompute consist of three steps:
i. move data from UB to registers
ii. perform computation in registers
iii. move data from registers back to UB

Multiple blocks are allowed:
- Multiple `with tl.copyin():`
- Multiple `with tl.compute():`
- Multiple `with tl.copyout():`

##### A. Copy-In Block  
    with tl.copyin():
        tl.load(global_ptr + offsets, ub_buf)

    # small_r / layout-transform copyin
    with tl.copyin():
        tl.load_and_transpose(
            dst_ub,
            src_ptr,
            src_rows,
            src_cols,
            dst_row_stride,
            fill_value=0.0
        )

Rules:
- All global → UB loads must be inside `tl.copyin()`
- `tl.load` is used for contiguous GM → UB copy.
- `tl.load_and_transpose` is used for GM → UB 2D copy with layout transform (e.g., (A, R) -> (R, A)).

##### B. Compute Block  
    with tl.compute():
        # step1: ub获取以及循环参数等计算
        loop = elements_count // VECTOR_LENGTH
        # Unaligned情况需要有tail处理
        with tl.VFCompute():
            # step2: 申明寄存器
            vregX = tl.micro.create_reg(dtype=tl.micro.float32)
            vregY = tl.micro.create_reg(dtype=tl.micro.float32)
            vregZ = tl.micro.create_reg(dtype=tl.micro.float32)
            # step3: 主循环计算
            for i in range(loop):
                # 搬入寄存器
                tl.micro.load2reg(vregX, x[i * VECTOR_LENGTH])
                tl.micro.load2reg(vregY, y[i * VECTOR_LENGTH])
                # 计算
                tl.micro.vadd(vregZ, vregX, vregY)
                # 存回UB
                tl.micro.storefromreg(z[i * VECTOR_LENGTH], vregZ)

###### Supported Compute APIs

Note:
- In aligned main-loop examples, `mask` can be omitted and defaults to `MASK_ALL`.

-------------------------
Group 1: VFCompute DataCopy
-------------------------
API Names:
- create_reg
- load2reg
- storefromreg

Parameters:
- create_reg(dtype=...)
- load2reg(dst_reg, src_ub_slice)
- storefromreg(dst_ub_slice, src_reg, mask=None)

Rules:
- `create_reg` declares vector register containers used in `tl.VFCompute()`.
- `load2reg` copies data from UB to reg (output reg, input UB).
- `storefromreg` copies data from reg to UB (output UB, input reg).
- If `mask` is omitted, default is `MASK_ALL`.

Example:
    vregX = tl.micro.create_reg(dtype=tl.micro.float32)
    tl.micro.load2reg(vregX, x[i * VECTOR_LENGTH])
    tl.micro.storefromreg(z[i * VECTOR_LENGTH], vregX)

-------------------------
Group 2: Reduction Ops
-------------------------
API Names:
- reduce_sum
- reduce_max
- reduce_min

Parameters:
- dst_reg
- src_reg
- mask (optional, default = MASK_ALL)

Rules:
- Reduction ops in regbase VFCompute do not use `shared_ub`.
- `mask` is the active lane count participating in reduction.

Example:
    tl.micro.reduce_sum(vregOut, vregX)

-------------------------
Group 3: VF Unary Element-wise Ops
-------------------------
API Names:
- vexp, vsqrt, vrsqrt, vabs, vreciprocal
- vtanh, vsin, vln, verf

Parameters:
- dst_reg
- src_reg
- mask (optional, default = MASK_ALL)

Example:
    tl.micro.vexp(vregOut, vregX)

-------------------------
Group 4: VF Binary Element-wise Ops (Reg-Reg)
-------------------------
API Names:
- vadd, vsub, vmul, vdiv, vmax, vmin

Parameters:
- dst_reg
- src_reg1
- src_reg2
- mask (optional, default = MASK_ALL)

Example:
    tl.micro.vadd(vregZ, vregX, vregY)

-------------------------
Group 5: VF Binary Element-wise Ops (Reg-Scalar)
-------------------------
API Names:
- vadd_scalar, vsub_scalar, vmul_scalar
- vdiv_scalar, vmax_scalar
- vclamp_max, vclamp_min

Parameters:
- dst_reg
- src_reg
- scalar_value
- mask (optional, default = MASK_ALL)

Example:
    tl.micro.vdiv_scalar(vregOut, vregX, scalar)

-------------------------
Group 6: Scalar Extraction
-------------------------
API Name:
- extract_scalar(can't used in VFCompute)

Parameters:
- ub buffer or global pointer
- index

Rules:
- Used to convert a single element into a scalar value.
- Scalars may be used in subsequent compute ops.

Examples:
    scalar = tl.extract_scalar(ub, 0)
    scalar = tl.extract_scalar(global_ptr, index)

-------------------------
Group 7: Duplicate (Fill)
-------------------------
API Name:
- duplicate

Description:
- Fills a UB buffer with a scalar value.

Parameters:
- dst_ub
- scalar_value
- count (optional, default = len(dst_ub))

Example:
    tl.duplicate(dst_ub, 0.0, count=len(dst_ub))

-------------------------
Group 8: Local Layout Transform
-------------------------
API Name:
- transpose_to_5hd

Description:
- Transpose/reorder data layout between UB tensors for 5HD-friendly storage
  before copyout. This is a local (UB -> UB) transform abstraction.

Parameters:
- dst_ub
- src_ub
- rows
- cols
- r_tile_base (optional)

Rules:
- `transpose_to_5hd` is an abstract DSL API for local layout transform.

Example:
    tl.transpose_to_5hd(y_ub, tmp_ub, rows=cur_tile_a0_len, cols=r_aligned)

##### C. Copy-Out Block  
    with tl.copyout():
        tl.store(global_ptr + offsets, ub_buf)

Rules:
- All UB → global stores must be inside a `tl.copyout()` block
- `tl.store` is the unified DSL copyout API.

--------------------------------------------------------------------------------

================================================================================
### General Rules
- DSL is descriptive, not executable; natural-language comments are required
- Host handles global planning; Kernel handles on-chip execution
- All compute ops write to their output buffer; none return values
'''
