import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def diag_kernel(
    input_ptr,
    output_ptr,
    n,
    diagonal,
    elements_per_core,
    tile_rows,
    inner_loops,
):
    """
    Kernel for creating diagonal matrix from 1D input.
    
    Args:
        input_ptr: Pointer to 1D input tensor of size n
        output_ptr: Pointer to 2D output tensor of size n x n
        n: Size of input tensor (output is n x n)
        diagonal: Diagonal offset (0 = main diagonal, positive = upper, negative = lower)
        elements_per_core: Number of elements processed per core
        tile_rows: Number of rows processed per tile
        inner_loops: Number of loop iterations per core
    """
    pid = tl.program_id(0)
    core_start = pid * elements_per_core
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)

    # ------------------------------------------------------------
    # UB Buffers
    # ------------------------------------------------------------
    x_ub = tl.alloc_ub(tile_rows, dtype=tl.float32)  # Input buffer
    out_row_ub = tl.alloc_ub(n, dtype=tl.float32)    # Output row buffer
    zero_ub = tl.alloc_ub(1, dtype=tl.float32)       # Zero scalar buffer

    # Initialize zero buffer
    with tl.compute():
        with tl.VFCompute():
            vreg_zero = tl.micro.create_reg(dtype=tl.micro.float32)
            tl.micro.duplicate(vreg_zero, 0.0)
            tl.micro.storefromreg(zero_ub[0], vreg_zero)

    # ------------------------------------------------------------
    # Tile loop - process input elements in tiles
    # ------------------------------------------------------------
    for i in range(inner_loops):
        tile_start = core_start + i * tile_rows
        
        # Load input tile
        with tl.copyin():
            input_offsets = tile_start + tl.arange(0, tile_rows)
            tl.load(input_ptr + input_offsets, x_ub)
        
        # Process each element in the tile
        for j in range(tile_rows):
            global_idx = tile_start + j
            if global_idx < n:
                # Calculate output position for this diagonal element
                # For diagonal=0: element at input[i] goes to output[i][i]
                row_idx = global_idx
                col_idx = global_idx + diagonal
                
                # Check if column index is valid
                if 0 <= col_idx < n:
                    # Initialize output row with zeros
                    tl.duplicate(out_row_ub, 0.0, count=n)
                    
                    # Place input element at diagonal position
                    with tl.compute():
                        with tl.VFCompute():
                            vreg_val = tl.micro.create_reg(dtype=tl.micro.float32)
                            tl.micro.load2reg(vreg_val, x_ub[j])
                            tl.micro.storefromreg(out_row_ub[col_idx], vreg_val)
                    
                    # Store output row
                    with tl.copyout():
                        row_offset = row_idx * n
                        output_offsets = row_offset + tl.arange(0, n)
                        tl.store(output_ptr + output_offsets, out_row_ub)


def diag_host(x: torch.Tensor, output: torch.Tensor, diagonal: int = 0):
    """
    Host function for creating diagonal matrix from 1D input.
    
    Args:
        x: 1D input tensor of size n
        output: 2D output tensor of size n x n (pre-allocated)
        diagonal: Diagonal offset (0 = main diagonal)
    """
    n = x.numel()
    
    # Initialize output to zeros first
    output.fill_(0.0)
    
    # ------------------------------------------------------------
    # Core Partitioning
    # ------------------------------------------------------------
    n_cores = min(16, n)  # Use at most 16 cores, or fewer for small tensors
    elements_per_core = (n + n_cores - 1) // n_cores  # Ceiling division
    
    # ------------------------------------------------------------
    # Tiling Strategy
    # ------------------------------------------------------------
    # Process input in small tiles to fit in UB memory
    tile_rows = min(32, elements_per_core)  # Process 32 rows at a time
    inner_loops = (elements_per_core + tile_rows - 1) // tile_rows
    
    # ------------------------------------------------------------
    # Launch kernel
    # ------------------------------------------------------------
    diag_kernel[n_cores](
        x,
        output,
        n,
        diagonal,
        elements_per_core,
        tile_rows,
        inner_loops,
    )
