import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def softmax_v2_ar_small_r_kernel(
    x_ptr,
    y_ptr,
    total_a0_len,
    total_r_len,
    total_tiles,
    tiles_per_core,
    tile_a0_len,
    tile_a0_tail,
    r_aligned,
):
    """
    SoftmaxV2 ArSmallR kernel implementation (A5/regbase style).

    适用条件:
    - a0_ == 1 (A0 维度为 1)
    - r_ <= DATA_BLOCK_COUNT (r_ <= 16)
    - UB sufficient for tiling

    Kernel structure:
    1. CopyInAndTransPose: transpose (a0, r) -> (r, a0) with double buffering
    2. CalcMaxSubExp: compute max(x), x - max, exp(x)
    3. CalcReduceSum: reduce sum along R axis
    4. CalcOutput: divide by sum, cast to output dtype
    5. CalcTranspose: transpose back (r, a0) -> (a0, r) with 5HD format
    6. CopyOutY: write result to GM
    """

    pid = tl.program_id(0)
    begin_idx = pid * tiles_per_core
    end_idx = min(begin_idx + tiles_per_core, total_tiles)

    # VEC_LEN = register width (bytes) / element size (bytes)
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)

    # ------------------------------------------------------------
    # UB Buffers
    # ------------------------------------------------------------
    # x_ub: input buffer (after transpose from (a0, r) to (r, a0))
    # y_ub: output buffer (before 5HD transpose)
    # tmp_ub: temporary buffer for exp results
    # sum_ub: reduced sum per a0 element
    xShapeLen = tile_a0_len * r_aligned
    x_ub = tl.alloc_ub(xShapeLen, dtype=tl.float32)
    y_ub = tl.alloc_ub(xShapeLen, dtype=tl.float32)
    tmp_ub = tl.alloc_ub(xShapeLen, dtype=tl.float32)
    sum_ub = tl.alloc_ub(tile_a0_len, dtype=tl.float32)

    # ------------------------------------------------------------
    # Tile loop (each core processes its assigned tiles)
    # ------------------------------------------------------------
    for cur_idx in range(begin_idx, end_idx):
        # Determine current tile length
        if cur_idx == (total_tiles - 1):
            cur_tile_a0_len = tile_a0_tail
        else:
            cur_tile_a0_len = tile_a0_len

        # Calculate GM offsets
        x_offset = cur_idx * tile_a0_len * total_r_len

        # --------------------------------------------------------
        # COPYIN & TRANSPOSE (CopyInAndTransPose)
        # --------------------------------------------------------
        # Load from GM and transpose (a0, r) -> (r, a0)
        with tl.copyin():
            # Use load_and_transpose for 2D copy with layout transform
            # Source: (cur_tile_a0_len, total_r_len) in GM
            # Destination: (total_r_len, cur_tile_a0_len) in UB
            tl.load_and_transpose(
                x_ub,
                x_ptr + x_offset,
                cur_tile_a0_len,  # src_rows
                total_r_len,      # src_cols
                tile_a0_len,      # dst_row_stride (pitch in UB)
                fill_value=0.0    # fill padding if any
            )

        # --------------------------------------------------------
        # COMPUTE: Max-Sub-Exp (CalcMaxSubExp)
        # --------------------------------------------------------
        with tl.compute():
            # Loop over a0 dimension in vector-width chunks
            a_loop_times = (cur_tile_a0_len + VEC_LEN - 1) // VEC_LEN

            with tl.VFCompute():
                # Vector registers
                vreg_x = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_tmp = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_max = tl.micro.create_reg(dtype=tl.micro.float32)

                # Loop over a0 chunks
                for j in range(a_loop_times):
                    # Calculate mask for current chunk
                    chunk_start = j * VEC_LEN
                    remaining = cur_tile_a0_len - chunk_start
                    count = remaining if remaining < VEC_LEN else VEC_LEN

                    # Initialize max to -inf for this chunk
                    tl.micro.duplicate(vreg_max, float("-inf"))

                    # Reduce max across R dimension (for this a0 chunk)
                    for i in range(total_r_len):
                        offset = chunk_start + i * tile_a0_len
                        tl.micro.load2reg(vreg_x, x_ub[offset])
                        tl.micro.reduce_max(vreg_tmp, vreg_x)
                        tl.micro.vmax(vreg_max, vreg_max, vreg_tmp)

                    # Broadcast max and compute exp(x - max)
                    for i in range(total_r_len):
                        offset = chunk_start + i * tile_a0_len
                        tl.micro.load2reg(vreg_x, x_ub[offset])
                        tl.micro.vsub(vreg_x, vreg_x, vreg_max)
                        tl.micro.vexp(vreg_x, vreg_x)
                        # Store to both tmp and y_ub (original keeps two copies)
                        tl.micro.storefromreg(tmp_ub[offset], vreg_x)
                        tl.micro.storefromreg(y_ub[offset], vreg_x)

        # --------------------------------------------------------
        # COMPUTE: Reduce Sum (CalcReduceSum)
        # --------------------------------------------------------
        # Reduce along R axis: (R, A0) -> (A0,)
        # Original AscendC: ReduceSum<float, Pattern::Reduce::RA, true>
        # This is NOT in VFCompute - use high-level reducesum API
        with tl.compute():
            # srcShape for RA pattern: [R_dim, A0_dim]
            src_shape = [total_r_len, cur_tile_a0_len]
            # Reduce along R axis (axis=0 in RA pattern)
            tl.reduce_sum(sum_ub, tmp_ub, src_shape, axis=0)

        # --------------------------------------------------------
        # COMPUTE: Output Calc (CalcOutput)
        # --------------------------------------------------------
        # Divide by sum and cast to output dtype
        with tl.compute():
            a_loop_times = (cur_tile_a0_len + VEC_LEN - 1) // VEC_LEN

            with tl.VFCompute():
                vreg_exp = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_sum = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_out = tl.micro.create_reg(dtype=tl.micro.float32)

                for j in range(a_loop_times):
                    chunk_start = j * VEC_LEN
                    remaining = cur_tile_a0_len - chunk_start
                    count = remaining if remaining < VEC_LEN else VEC_LEN

                    # Load sum for this chunk
                    tl.micro.load2reg(vreg_sum, sum_ub[chunk_start])

                    # Normalize each R element by the sum
                    for i in range(total_r_len):
                        offset = chunk_start + i * tile_a0_len
                        tl.micro.load2reg(vreg_exp, y_ub[offset])
                        tl.micro.vdiv(vreg_out, vreg_exp, vreg_sum)
                        tl.micro.storefromreg(y_ub[offset], vreg_out)

        # --------------------------------------------------------
        # COMPUTE: Transpose (CalcTranspose)
        # --------------------------------------------------------
        # Transpose back (R, A0) -> (A0, R) with 5HD format conversion
        with tl.compute():
            # Local layout transform before copyout
            tl.transpose_to_5hd(
                tmp_ub,  # dst
                y_ub,    # src
                rows=cur_tile_a0_len,
                cols=r_aligned,
                r_tile_base=8  # for FP32 output (DATA_BLOCK_COUNT / 2)
            )

        # --------------------------------------------------------
        # COPYOUT (CopyOutY)
        # --------------------------------------------------------
        with tl.copyout():
            offsets = x_offset + tl.arange(0, cur_tile_a0_len * total_r_len)
            tl.store(y_ptr + offsets, tmp_ub)


def softmax_v2_ar_small_r_host(
    x: torch.Tensor,
    y: torch.Tensor,
    axes: list = [-1],
    half_to_float: bool = False,
):
    """
    SoftmaxV2 ArSmallR host implementation (A5/regbase style).

    Tiling strategy derived from:
    - op_host/arch35/softmax_v2_tiling.h
    - op_host/arch35/softmax_v2_ar_small_r_tiling.cpp
    """

    # Extract shape information
    x_shape = x.shape
    x_ndim = len(x.shape)

    # Merge axes to get (a1_, r_, a0_) format
    # For AR small R template: a0_ == 1, so shape is (a1_, r_)
    # After transpose: (r_, a1_) where a1_ becomes a0New

    # Calculate merged dimensions based on axes
    # Assuming axes = [-1] (default softmax on last dimension)
    r_ = x_shape[-1]  # R轴大小
    a1_ = 1
    for i in range(x_ndim - 1):
        a1_ *= x_shape[i]
    a0_ = 1

    # Constants (from softmax_v2_tiling.h)
    DATA_BLOCK_COUNT = 16
    CONST_TWO = 2
    FLOAT32_BYTES = 4
    DOUBLE_BUFFER = 2

    # Get data type sizes
    x_dtype_size = x.element_size()
    y_dtype_size = y.element_size()

    # Platform values
    vl_fp32 = GetVRegSize() // sizeof(tl.float32)  # FP32 vector length
    ub_size = 256 * 1024  # UB size: 256KB
    block_dim = 32  # AICore core count

    # Determine if output is float
    is_float_output = (y.dtype == torch.float32)

    # ========== Tiling Strategy ==========

    # Step 1: 转置成(r_, a1_)
    a0_new = a1_

    # Step 2: 计算基础块大小
    a0_tile_base = vl_fp32  # 计算过程中均按FP32处理

    if is_float_output:
        r_tile_base = DATA_BLOCK_COUNT // CONST_TWO  # 8 for FP32
    else:
        r_tile_base = DATA_BLOCK_COUNT  # 16 for FP16

    # Step 3: 计算r对齐长度
    r_aligned = ((r_ + r_tile_base - 1) // r_tile_base) * r_tile_base

    # Step 4: 计算r方向的数据大小（包括输入、临时、输出缓冲区）
    r_factor = r_aligned * (
        x_dtype_size * DOUBLE_BUFFER
        + y_dtype_size * DOUBLE_BUFFER
        + FLOAT32_BYTES * DOUBLE_BUFFER
    )

    # Step 5: 计算最大支持的a0基础块个数
    a0_tile_num_max = ub_size // (a0_tile_base * (r_factor + FLOAT32_BYTES))

    # 检查UB是否足够
    if a0_tile_num_max < 1:
        raise RuntimeError(
            f"UB insufficient for tiling. "
            f"merged shape is ({a1_}, {r_}, {a0_}), ub size: {ub_size}B, "
            f"a0TileBase: {a0_tile_base}, a0TileNumMax: {a0_tile_num_max}"
        )

    # Step 6: 计算实际的a0分块参数
    a0_tile_num_tmp = (a0_new + a0_tile_base - 1) // a0_tile_base
    a0_tile_num = min(a0_tile_num_max, a0_tile_num_tmp)
    tile_a0_len = a0_tile_num * a0_tile_base
    a0_outer = (a0_new + tile_a0_len - 1) // tile_a0_len
    tile_a0_tail = a0_new - tile_a0_len * (a0_outer - 1)

    # Step 7: 按核均分
    tiles_per_core = (a0_outer + block_dim - 1) // block_dim
    used_core_nums = (a0_outer + tiles_per_core - 1) // tiles_per_core

    # ========== Core Partitioning ==========
    n_cores = used_core_nums

    # ========== Launch Rule ==========
    softmax_v2_ar_small_r_kernel[n_cores](
        x,
        y,
        a0_new,      # total_a0_len (transposed from a1_)
        r_,          # total_r_len
        a0_outer,    # total_tiles
        tiles_per_core,
        tile_a0_len,
        tile_a0_tail,
        r_aligned,
    )

    return y
