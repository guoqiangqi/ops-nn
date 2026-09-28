from pathlib import Path
r=Path('/home/s00940320/mxa8w4_gemv_20260917/gemv_general')
p=r/'src/block_mmad_weight_prologue_mx.h';s=p.read_text()
a=s.index('        // Experimental MX GEMV:');b=s.index('\n    }',a)
s=s[:a]+'''        // GEMV retains the existing W4 producer and SWAT tile schedule. K64
        // alignment keeps all MMAD input lanes valid without an A-tail fill.
        gemv_ = IsWeightNz<LayoutB>::value && !IsTrans<LayoutA>::value &&
                !hasBias_ && mL1Len_ == 1U && kSize_ % 64U == 0U;
        gemvK_ = (CanSplitNForK256() || CanMergeK128Steps()) ? 256U : kL0Size_;
''' +s[b:]
s=s.replace('tensorScaleAL1.data().get() + scaleKOffset * 4U','tensorScaleAL1.data().get() + GemvScaleOffset(scaleKOffset)')
a=s.index('            asc_copy_gm2l1_align((__cbuf__ int8_t*)tensorScaleAL1.data().get(),');b=s.index('\n        } else {',a)
s=s[:a]+'''            // One scale row per effective MMAD K step. Each row starts on
            // 32B, including K256 (8 valid scale bytes) and the final short row.
            const uint64_t cols = gemvK_ / MX_GROUP_SIZE;
            const uint64_t stride = Align32(cols);
            const uint64_t rows = scaleWindowCols / cols;
            auto dst = (__cbuf__ int8_t*)tensorScaleAL1.data().get();
            auto src = (__gm__ int8_t*)gmBlockScaleA.data().get();
            if (rows != 0U) {
                asc_copy_gm2l1_align(dst, src, rows, cols, 0U, stride - cols,
                    false, 0U, cols, stride);
            }
            const uint64_t tail = scaleWindowCols % cols;
            if (tail != 0U) {
                asc_copy_gm2l1_align(dst + rows * stride, src + rows * cols,
                    1U, tail, 0U, Align32(tail) - tail, false, 0U, 0U, 0U);
            }''' +s[b:]
s=s.replace('    bool gemv_{false};','    bool gemv_{false};\n    uint64_t gemvK_{0};')
needle='    template <typename TensorScaleAL1, typename TensorScaleBL1>\n    __aicore__ inline void CopyScaleL1ToL0'
s=s.replace(needle,'''    __aicore__ inline uint64_t GemvScaleOffset(uint64_t scaleColumn) const
    {
        const uint64_t cols = gemvK_ / MX_GROUP_SIZE;
        return (scaleColumn / cols) * Align32(cols);
    }

'''+needle)
p.write_text(s)
q=next((r/'package').glob('**/blaze/gemm/block/'+p.name));q.write_text(s)
f=r/'rebuild.py';f.write_text(f.read_text().replace('/home/s00940320/mxa8w4_gemv_20260917/gemv',str(r)))
